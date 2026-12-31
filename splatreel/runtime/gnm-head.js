// Browser equivalent of Landmarks and splats in human/track.py. The 729
// samples retain GLR order. No triangles or connectivity enter the fit.
import { modelBytes, selectModels } from "./model-files.js";
import { refitPose } from "./refit.js";
import { gnmCamera } from "./gnm.js";

const count = 729, stride = 32;
const median = values => values.sort()[count >> 1];

async function geometry(files) {
    const file = files instanceof File ? files : (await selectModels(files)).find(f => f.name === "geometry.npz");
    if (file?.name !== "geometry.npz") throw new Error("Select geometry.npz for a landmark head");
    // The exact SHA-256 is checked before any inflation. These are the six
    // raw DEFLATE ranges in this one pinned NPZ, each containing a 128-byte
    // NPY header and a C-order float32 matrix. No general ZIP/NPY parser.
    const archive = await modelBytes(file);
    async function read(start, bytes, length) {
        const stream = new Blob([archive.subarray(start, start + bytes)]).stream();
        const raw = await new Response(stream.pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer();
        if (raw.byteLength !== 128 + length * 4) throw new Error("Invalid GNM basis size");
        const view = new DataView(raw, 128);
        const values = new Float32Array(length);
        for (let i = 0; i < length; ++i) values[i] = view.getFloat32(4 * i, true);
        return values;
    }
    const [template, joints, jointBasis, weights, identity, expression] = await Promise.all([
        read(1966, 8145, count * 3), read(10171, 121, 12),
        read(10357, 7869, 253 * 12), read(18287, 1781, count * 4),
        read(20136, 1387307, 253 * count * 3), read(1407513, 1069956, 383 * count * 3),
    ]);
    return { template, joints, jointBasis, weights, identity, expression };
}

// Keep the fourth smallest non-self distance so duplicate markers cannot
// collapse the footprint. Compute once per opened model.
function footprints(template) {
    const scale = new Float32Array(count * 3);
    const best = new Float64Array(4);
    for (let i = 0; i < template.length; i += 3) {
        best.fill(Infinity);
        for (let j = 0; j < template.length; j += 3) {
            if (i === j) continue;
            const d = (template[i] - template[j]) ** 2 + (template[i + 1] - template[j + 1]) ** 2 +
                (template[i + 2] - template[j + 2]) ** 2;
            if (d >= best[3]) continue;
            let k = 3;
            while (k > 0 && d < best[k - 1]) {
                best[k] = best[k - 1];
                --k;
            }
            best[k] = d;
        }
        const r = Math.max(0.0008, Math.min(0.012, 0.45 * Math.sqrt(best[3])));
        scale[i] = scale[i + 1] = r;
        scale[i + 2] = r * 0.4;
    }
    return scale;
}

function blend(basis, coefficients, width) {
    const out = new Float64Array(width);
    for (let i = 0; i < coefficients.length; ++i) {
        const weight = coefficients[i], start = i * width;
        for (let j = 0; j < width; ++j) out[j] += weight * basis[start + j];
    }
    return out;
}

function shape(g, face) {
    const joints = blend(g.jointBasis, face.identity, 12);
    for (let i = 0; i < 12; ++i) joints[i] += g.joints[i];
    return { joints, neutral: blend(g.identity, face.identity, count * 3) };
}

function pose(g, face, { joints, neutral }) {
    const local = blend(g.expression, face.expression, count * 3);
    for (let i = 0; i < local.length; ++i) local[i] += neutral[i] + g.template[i];
    const axes = new Float64Array(face.rotations), moved = new Float64Array(12);
    for (let i = 0; i < 3; ++i) moved[i] = joints[i] + face.translation[i];
    // Compose each child rotation and pivot in its parent's camera space.
    for (let child = 1; child < 4; ++child) {
        const parent = child === 1 ? 0 : 1;
        for (let r = 0; r < 3; ++r) {
            const a = parent * 9 + r * 3, b = child * 9 + r * 3;
            moved[3 * child + r] = moved[3 * parent + r];
            for (let k = 0; k < 3; ++k) {
                moved[3 * child + r] += axes[a + k] * (joints[3 * child + k] - joints[3 * parent + k]);
            }
            for (let c = 0; c < 3; ++c) {
                const i = child * 9 + c, rot = face.rotations;
                axes[b + c] = axes[a] * rot[i] + axes[a + 1] * rot[i + 3] + axes[a + 2] * rot[i + 6];
            }
        }
    }
    const xyz = new Float64Array(local.length);
    for (let i = 0; i < count; i++) {
        for (let j = 0; j < 4; ++j) {
            const w = g.weights[i * 4 + j];
            if (!w) continue;
            for (let r = 0; r < 3; ++r) {
                const a = 9 * j + 3 * r;
                let value = moved[3 * j + r];
                for (let k = 0; k < 3; ++k) value += axes[a + k] * (local[3 * i + k] - joints[3 * j + k]);
                xyz[3 * i + r] += w * value;
            }
        }
    }
    return { xyz, head: axes.subarray(9, 18) };
}

// Solve one translation against observed rays after fixing the neutral
// shape. Weighted centering eliminates the two transverse offsets.
function align(xyz, points, camera, confidence) {
    let sum = 0, mx = 0, my = 0, ox = 0, oy = 0, spread = 0, dot = 0;
    for (let i = 0; i < count; ++i) {
        const x = (points[i * 2] - camera[2]) / camera[0];
        const y = (points[i * 2 + 1] - camera[5]) / camera[4];
        const w = confidence[i], z = xyz[i * 3 + 2];
        const a = x * z - xyz[i * 3], b = y * z - xyz[i * 3 + 1];
        sum += w;
        mx += w * x;
        my += w * y;
        ox += w * a;
        oy += w * b;
        dot += w * (x * a + y * b);
        spread += w * (x * x + y * y);
    }
    const dz = ((mx * ox + my * oy) / sum - dot) /
        Math.max(spread - (mx * mx + my * my) / sum, 1e-8 * sum);
    for (let i = 0; i < xyz.length; i += 3) {
        xyz[i] += (ox + mx * dz) / sum;
        xyz[i + 1] += (oy + my * dz) / sum;
        xyz[i + 2] += dz;
    }
}

// Reproject and combine geometry with the observed pixels at the model's
// depth. Use the median uncorrected residual to reject implausible fits.
function project(xyz, camera, observations, weights, tolerance, minDepth) {
    const xy = new Float32Array(count * 2), residual = new Float64Array(count);
    for (let i = 0; i < count; ++i) {
        const z = xyz[3 * i + 2];
        if (!(z > 0 && z >= minDepth && Number.isFinite(z))) return null;
        for (let k = 0; k < 2; ++k) {
            const p = 2 * i + k, q = 3 * i + k;
            const f = camera[4 * k], center = camera[3 * k + 2];
            const predicted = xyz[q] / z * f + center;
            const error = observations[p] - predicted;
            residual[i] += error * error;
            xy[p] = predicted + (weights ? weights[i] * error : 0);
            if (!Number.isFinite(xy[p])) return null;
            if (weights) xyz[q] = (xy[p] - center) * z / f;
        }
    }
    return median(residual) <= tolerance ** 2 ? xy : null;
}

function calibrate(bytes, xyz, xy, head, camera, tolerance) {
    if (!(bytes instanceof Uint8Array) || bytes.length !== count * stride) {
        throw new Error("Expected a 729-record landmark .splat");
    }
    const ref = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    const points = new Float32Array(count * 3), scales = new Float32Array(count * 3);
    const ratios = new Float64Array(count);
    for (let i = 0; i < count; ++i) {
        for (let k = 0; k < 3; ++k) {
            points[3 * i + k] = ref.getFloat32(i * stride + k * 4, true);
            scales[3 * i + k] = ref.getFloat32(i * stride + k * 4 + 12, true);
        }
        ratios[i] = points[i * 3 + 2] / xyz[i * 3 + 2];
    }
    const uv = project(points, camera, xy, null, tolerance, 0);
    if (!uv || !points.every(Number.isFinite) || !scales.every(v => v > 0 && Number.isFinite(v))) {
        throw new Error("Invalid or misaligned landmark reference");
    }
    const ratio = median(ratios), delta = new Float64Array(points.length);
    for (let i = 0; i < points.length; i += 3) {
        for (let k = 0; k < 3; ++k) {
            const d = points[i + k] - xyz[i + k] * ratio;
            for (let j = 0; j < 3; ++j) delta[i + j] += d * head[3 * k + j];
        }
    }
    return { points, uv, scales, ratio, delta };
}

function fitFace(g, face, camera, scale, anchor, reference) {
    const { points, sigma } = face;
    const basis = anchor ?? shape(g, face);
    const { xyz, head } = pose(g, face, basis);
    const weights = new Float64Array(count);
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    for (let i = 0; i < count; ++i) {
        weights[i] = 1 / (1 + ((sigma?.[i] ?? 0.01) / (anchor ? 0.0125 : 0.01)) ** 2);
        left = Math.min(left, points[2 * i]);
        right = Math.max(right, points[2 * i]);
        top = Math.min(top, points[2 * i + 1]);
        bottom = Math.max(bottom, points[2 * i + 1]);
    }
    if (anchor) align(xyz, points, camera, weights);
    const tolerance = 0.08 * Math.max(right - left, bottom - top);
    let xy = project(xyz, camera, points, weights, tolerance, 0.03);
    if (!xy) return null;
    if (reference != null) {
        const ref = calibrate(reference, xyz, xy, head, camera, tolerance);
        basis.reference = ref;
        return { basis, xyz: ref.points, xy: ref.uv, scale: ref.scales };
    }
    if (anchor?.reference) {
        const { ratio, delta, scales } = anchor.reference;
        scale = scales;
        for (let i = 0; i < xyz.length; i += 3) {
            for (let k = 0; k < 3; ++k) {
                xyz[i + k] *= ratio;
                for (let j = 0; j < 3; ++j) xyz[i + k] += delta[i + j] * head[3 * k + j];
            }
        }
        // Keep the original projection where image confidence is high.
        xy = project(xyz, camera, xy, weights, Infinity, 0);
        if (!xy) return null;
    }
    return { basis, xyz, xy, scale };
}

function grid(width, height, camera) {
    const xy = new Float32Array(count * 2), xyz = new Float32Array(count * 3);
    const scale = new Float32Array(count * 3);
    const f32 = Math.fround;
    const size = f32(Math.max(width / camera[0], height / camera[4]));
    const r = f32(f32(f32(0.6) * size) / 27);
    for (let i = 0; i < count; ++i) {
        xy[2 * i] = (i % 27 + 0.5) * width / 27;
        xy[2 * i + 1] = (Math.floor(i / 27) + 0.5) * height / 27;
        xyz[3 * i] = f32(xy[2 * i] - camera[2]) / camera[0];
        xyz[3 * i + 1] = f32(xy[2 * i + 1] - camera[5]) / camera[4];
        xyz[3 * i + 2] = 1;
        scale[3 * i] = scale[3 * i + 1] = r;
        scale[3 * i + 2] = r * f32(0.4);
    }
    return { xyz, xy, scale };
}

// Bilinear sample at each fitted point, using transparent black outside.
function splats({ data, width, height }, { xyz, xy, scale }) {
    const result = new Uint8Array(count * stride), out = new DataView(result.buffer);
    const channels = data.length / (width * height);
    for (let i = 0; i < count; ++i) {
        const dst = i * stride;
        for (let k = 0; k < 3; ++k) {
            const x = Math.fround(xyz[i * 3 + k]), r = Math.fround(scale[i * 3 + k]);
            if (!Number.isFinite(x) || !(r > 0 && Number.isFinite(r))) throw new Error("Invalid landmark geometry");
            out.setFloat32(dst + k * 4, x, true);
            out.setFloat32(dst + k * 4 + 12, r, true);
        }
        const x = Math.floor(xy[2 * i]), y = Math.floor(xy[2 * i + 1]);
        const fx = xy[2 * i] - x, fy = xy[2 * i + 1] - y;
        const color = [0, 0, 0, 0];
        for (let j = 0; j < 4; ++j) {
            const u = x + (j & 1), v = y + (j >> 1);
            if (u < 0 || u >= width || v < 0 || v >= height) continue;
            const w = (j & 1 ? fx : 1 - fx) * (j & 2 ? fy : 1 - fy);
            const src = (v * width + u) * channels;
            for (let c = 0; c < 4; ++c) color[c] += w * (c < channels ? data[src + c] : 255);
        }
        for (let c = 0; c < 4; ++c) result[dst + 24 + c] = Math.round(color[c]);
        result.set([255, 128, 128, 128], dst + 28);
    }
    return result;
}

/** Compile the optional reduced landmark basis once per local model. */
export async function openHead(files) {
    const g = await geometry(files), scale = footprints(g.template);
    let anchor, last, fallback = false, recovered = false;
    function reset() {
        anchor = last = null;
        fallback = recovered = false;
    }
    // One uninterrupted, unanchored track. Estimate a common neutral shape
    // from all valid observations. Walk back only as far as the current
    // rays agree with that shape. Keep no image data in the plan.
    function plan(faces, start, end) {
        const identity = new Float64Array(253);
        let first = -1, observations = 0;
        for (let i = start; i < end; ++i) {
            const face = faces[i];
            if (!face?.valid) continue;
            if (first < 0) first = i;
            for (let j = 0; j < identity.length; ++j) identity[j] += face.identity[j];
            ++observations;
        }
        if (!observations) return null;
        const basis = shape(g, { identity: Float32Array.from(identity, x => x/observations) });
        let direct;
        for (; first < end; ++first) {
            const face = faces[first];
            if (face?.valid && (direct = fitFace(g, face, face.camera, scale, basis))) break;
        }
        if (!direct) return null;
        let apply = first, seed = null, xyz = direct.xyz;
        for (let i = first-1; i >= start; --i) {
            const pose = refitPose(xyz, faces[i], faces[i].camera);
            if (!pose) break;
            const probe = pose.xyz.slice();
            if (!project(probe, faces[i].camera, faces[i].points, pose.weights, pose.tolerance, .03)) break;
            apply = i;
            seed = xyz;
            xyz = pose.xyz;
        }
        return { basis, seed, apply, first, observations };
    }
    function fit(image, face, { camera = face?.camera ?? gnmCamera(image.width, image.height),
        keyframe = false, reference, shot, lockFirst = false } = {}) {
        const { width, height, data } = image;
        if (![width, height].every(n => Number.isInteger(n) && n > 0 && n <= 4096) ||
            !(data instanceof Uint8Array || data instanceof Uint8ClampedArray) ||
            ![3, 4].includes(data.length / (width * height))) throw new RangeError("Invalid RGB(A) frame");
        if (camera.length !== 9 || !camera.every(Number.isFinite) || camera[0] <= 0 || camera[4] <= 0) {
            throw new RangeError("Invalid camera");
        }
        if (face?.valid && (face.points?.length !== count * 2 || face.identity?.length !== 253 ||
            face.expression?.length !== 383 || face.rotations?.length !== 36 ||
            face.translation?.length !== 3 || (face.sigma != null && face.sigma.length !== count))) {
            throw new RangeError("Invalid GNM head parameters");
        }
        const key = keyframe || reference != null;
        if (key || face?.fresh) reset();
        if (shot && !key) {
            anchor = shot.basis;
            last = shot.seed ? {xyz: shot.seed, scale} : null;
        }
        recovered = false;
        let frame = face?.valid ? fitFace(g, face, camera, scale, anchor, reference) : null;
        if (frame) {
            last = {xyz:frame.xyz,scale:frame.scale};
        } else if (last && face && !key) {
            const pose = refitPose(last.xyz,face,camera);
            if (pose) {
                const xyz = pose.xyz.slice();
                const xy = project(xyz,camera,face.points,pose.weights,pose.tolerance,.03);
                if (xy) {
                    last.xyz = pose.xyz;
                    frame = {xyz,xy,scale:last.scale};
                    recovered = true;
                }
            }
        }
        if (!frame) {
            reset();
            if (key) throw new Error("Cannot anchor without a usable head fit");
        }
        const records = splats(image, frame ?? grid(width, height, camera));
        if (key || (lockFirst && frame?.basis && !anchor)) anchor = frame.basis;
        fallback = !frame;
        return records;
    }
    return { reset, fit, plan, get recovered() { return recovered; }, get fallback() { return fallback; } };
}
