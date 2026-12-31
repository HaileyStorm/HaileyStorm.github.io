// Local GNM Head v4 Lite inference. Camera, crop and quality conventions from
// GNM Tracker contributors' predict.py (Apache-2.0, see ../NOTICE.md).
// This JS implementation uses the fixed-size YuNet ONNX input, one tracked
// face and bilinear RGB crops. It never loads the optional geometry model.
import { modelBytes, selectModels } from "./model-files.js";

const count = 729;
const tile = 448;
const detectorSide = 640;

function vector(input, length) {
    if (input?.length !== length) throw new RangeError(`Expected ${length} GNM values`);
    const result = new Float32Array(input);
    if (!result.every(Number.isFinite)) throw new RangeError("Non-finite GNM values");
    return result;
}

export function gnmCamera(width, height, diagonalFov = 60) {
    if (!(width > 0 && height > 0 && diagonalFov > 0 && diagonalFov < 180)) {
        throw new RangeError("Invalid camera parameters");
    }
    const f = Math.hypot(width, height) / (2 * Math.tan(diagonalFov * Math.PI / 360));
    return vector([f, 0, width / 2, 0, f, height / 2, 0, 0, 1], 9);
}

function imageBytes({ width, height, data }) {
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
        width < 1 || height < 1 || width * height > 64 * 1024 * 1024 ||
        !(data instanceof Uint8Array || data instanceof Uint8ClampedArray) ||
        ![3, 4].includes(data.length / (width * height))) {
        throw new RangeError("Expected an RGB or RGBA image of at most 64 megapixels");
    }
    return { width, height, data };
}

// Top-left pixel centers, RGB interleaved. Alpha is not an input channel.
function crop({ width, height, data }, w, h, x, y, dx, dy) {
    const channels = data.length / (width * height);
    const out = new Uint8Array(w * h * 3);
    for (let j = 0; j < h; ++j) {
        const sy = y + j * dy;
        if (sy < -0.5 || sy >= height - 0.5) continue;
        const iy = Math.max(0, Math.floor(sy));
        const fy = Math.max(0, sy - iy);
        const next = iy + 1 < height ? width * channels : 0;
        for (let i = 0; i < w; ++i) {
            const sx = x + i * dx;
            if (sx < -0.5 || sx >= width - 0.5) continue;
            const ix = Math.max(0, Math.floor(sx));
            const fx = Math.max(0, sx - ix);
            const a = (iy * width + ix) * channels;
            const b = a + (ix + 1 < width ? channels : 0);
            for (let k = 0; k < 3; ++k) {
                const top = (1 - fx) * data[a + k] + fx * data[b + k];
                const bottom = (1 - fx) * data[a + next + k] + fx * data[b + next + k];
                out[(j * w + i) * 3 + k] = Math.round((1 - fy) * top + fy * bottom);
            }
        }
    }
    return out;
}

async function run(session, inputs, read) {
    let outputs;
    try {
        outputs = await session.run(inputs);
        return read(outputs);
    } finally {
        for (const tensor of Object.values(inputs)) tensor.dispose();
        for (const tensor of Object.values(outputs ?? {})) tensor.dispose();
    }
}

function overlap(a, b) {
    const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
    const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
    if (w <= 0 || h <= 0) return 0;
    return w * h / (a.w * a.h + b.w * b.h - w * h);
}

function faceBox(outputs, scale) {
    const candidates = [];
    for (const step of [8, 16, 32]) {
        const columns = detectorSide / step;
        const cls = outputs[`cls_${step}`].data;
        const obj = outputs[`obj_${step}`].data;
        const boxes = outputs[`bbox_${step}`].data;
        for (let i = 0; i < columns * columns; ++i) {
            const score = Math.sqrt(cls[i] * obj[i]);
            if (!(score >= 0.7)) continue;
            const w = Math.exp(boxes[4 * i + 2]) * step;
            const h = Math.exp(boxes[4 * i + 3]) * step;
            const x = (i % columns + boxes[4 * i]) * step - w / 2;
            const y = (Math.floor(i / columns) + boxes[4 * i + 1]) * step - h / 2;
            if ([x, y, w, h, score].every(Number.isFinite)) candidates.push({ x, y, w, h, score });
        }
    }
    const faces = [];
    for (const box of candidates.sort((a, b) => b.score - a.score)) {
        if (!faces.some(face => overlap(box, face) > 0.3)) faces.push(box);
    }
    if (!faces.length) return null;
    const rank = f => f.w * f.h * f.score;
    const { x, y, w, h } = faces.reduce((a, b) => rank(a) > rank(b) ? a : b);
    return [x / scale, (y - 0.12 * h) / scale, w / scale, 1.12 * h / scale];
}

async function detect(ort, session, image) {
    const scale = detectorSide / Math.max(image.width, image.height);
    const w = Math.max(1, Math.round(image.width * scale));
    const h = Math.max(1, Math.round(image.height * scale));
    const dx = image.width / w, dy = image.height / h;
    const rgb = crop(image, w, h, (dx - 1) / 2, (dy - 1) / 2, dx, dy);
    const plane = detectorSide ** 2;
    const bgr = new Float32Array(3 * plane);
    for (let i = 0; i < w * h; i++) {
        const j = Math.floor(i / w) * detectorSide + i % w;
        for (let k = 0; k < 3; k++) bgr[j + k * plane] = rgb[i * 3 + 2 - k];
    }
    const input = new ort.Tensor("float32", bgr, [1, 3, detectorSide, detectorSide]);
    return run(session, { input }, outputs => faceBox(outputs, scale));
}

async function locate(ort, session, image, box) {
    const [x, y, w, h] = box;
    if (!(w > 0 && h > 0)) return null;
    // Stabilize the feedback crop across kernels without quantizing points.
    const side = 1.2 * Math.max(w, h);
    if (side < 1 || !Number.isFinite(side)) return null;
    const quantum = Math.max(0.5, Math.round(side/256));
    const snap = value => Math.round(value/quantum)*quantum;
    const size = snap(side);
    const left = snap(x + (w - side) / 2), top = snap(y + (h - side) / 2);
    const step = size / tile;
    const rgb = crop(image, tile, tile, left, top, step, step);
    const input = new ort.Tensor("uint8", rgb, [1, tile, tile, 3]);
    return run(session, { image: input }, outputs => {
        const points = vector(outputs.landmarks_pixel.data, 2 * count);
        const sigma = vector(outputs.landmarks_variances.data, count);
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, inside = 0;
        for (let i = 0; i < count; ++i) {
            const px = points[i * 2] = left + points[i * 2] * step;
            const py = points[i * 2 + 1] = top + points[i * 2 + 1] * step;
            sigma[i] = Math.sqrt(Math.max(sigma[i], 0)) / tile;
            minX = Math.min(minX, px);
            minY = Math.min(minY, py);
            maxX = Math.max(maxX, px);
            maxY = Math.max(maxY, py);
            if (px >= 0 && px < image.width && py >= 0 && py < image.height) inside++;
        }
        return { points, sigma, inside, box: [minX, minY, maxX - minX, maxY - minY] };
    });
}

// ort is an explicitly supplied local onnxruntime-web module. This code never
// chooses a model URL or changes the application's ORT environment settings.
export async function openGnm(ort, files, { provider = "wasm" } = {}) {
    if (!["wasm", "webgpu"].includes(provider)) throw new Error("Expected wasm or webgpu");
    const local = await selectModels(files);
    const file = name => local.find(f => f.name === name);
    if (!file("params.onnx")) throw new Error("Select params.onnx to track a face");
    const full = file("landmarks.onnx"), half = file("landmarks_fp16.onnx");
    const glr = full ?? half;
    const executionProviders = provider === "wasm" ? ["wasm"] : ["webgpu", "wasm"];
    const sessions = [];
    async function create(graph) {
        // Keep the small detector and parameter head on the CPU. On short
        // sequences their WebGPU setup and transfers dominate the actual work.
        const session = await ort.InferenceSession.create(await modelBytes(graph), {
            executionProviders: graph === glr ? executionProviders : ["wasm"],
        });
        sessions.push(session);
        return session;
    }
    const release = () => Promise.all(sessions.map(session => session.release()));
    let params, landmarks, detector;
    try {
        params = await create(file("params.onnx"));
        if (glr) {
            landmarks = await create(glr);
            if (file("face_detector.onnx")) detector = await create(file("face_detector.onnx"));
        }
    } catch (error) {
        await release();
        throw error;
    }

    function estimate(input, matrix, deviations) {
        const points = vector(input, count * 2);
        const camera = vector(matrix, 9);
        const sigma = deviations == null ? null : vector(deviations, count);
        if (camera[0] <= 0 || camera[4] <= 0 || camera[8] !== 1 || sigma?.some(x => x < 0)) {
            throw new RangeError("Invalid GNM camera or uncertainty");
        }
        // ORT's optional proxy worker transfers its input buffers. Keep the
        // image-space result and intrinsics independent of those transfers.
        return run(params, {
            points: new ort.Tensor("float32", points.slice(), [1, count, 2]),
            camera_to_image: new ort.Tensor("float32", camera.slice(), [1, 3, 3]),
        }, out => {
            if (out.valid.data[0] !== 1) return null;
            return {
                valid: true, points, sigma, camera,
                expression: vector(out["expression.coefficients"].data, 383),
                identity: vector(out["identity.coefficients"].data, 253),
                rotations: vector(out["rotations.rotmats"].data, 36),
                translation: vector(out["translation.camera"].data, 3),
            };
        });
    }

    let previous;
    async function track(frame, { box, camera, keepLandmarks = false } = {}) {
        if (!landmarks) throw new Error("Image tracking requires a landmarks model");
        const image = imageBytes(frame);
        const old = previous;
        previous = null;
        if (box) box = vector(box, 4);
        else if (old?.width === image.width && old.height === image.height) box = old.box;
        else if (detector) box = await detect(ort, detector, image);
        else throw new Error("Supply a face box or face_detector.onnx");
        let fresh = box !== old?.box;
        let result;
        while (box) {
            if (fresh) {
                const initial = await locate(ort, landmarks, image, box);
                if (!initial) return null;
                box = initial.box;
            }
            const candidate = await locate(ort, landmarks, image, box);
            if (candidate && Math.max(candidate.box[2], candidate.box[3]) >= 48 &&
                candidate.inside >= count * 0.35 && candidate.sigma.slice().sort()[count >> 1] <= 0.018) {
                result = candidate;
                break;
            }
            // A stale crop can miss the first frame after an edit. Try
            // detection once on the same image, never on a supplied box.
            if (fresh || !detector) return null;
            fresh = true;
            box = await detect(ort, detector, image);
        }
        if (!result) return null;
        camera ??= gnmCamera(image.width, image.height);
        const output = await estimate(result.points, camera, result.sigma);
        // The 2D tracker can survive a side view even when the parameter
        // estimator explicitly rejects its 3D output. Discard that pose.
        if (!output && !keepLandmarks) return null;
        previous = { box: result.box, width: image.width, height: image.height };
        return output ? { ...output, fresh }
            : { valid:false, points:result.points, sigma:result.sigma, camera, fresh };
    }

    // Keep crop history in frame order and release sessions after in-flight
    // work, even if the last estimate failed.
    let queue = Promise.resolve(), closed = false;
    function sequence(operation) {
        if (closed) return Promise.reject(new Error("GNM tracker closed"));
        const result = queue.then(operation);
        queue = result.catch(() => {});
        return result;
    }
    return {
        landmarks: glr?.name ?? null,
        automatic: !!detector,
        track: (...args) => sequence(() => track(...args)),
        estimate: (...args) => sequence(() => estimate(...args)),
        reset: () => sequence(() => { previous = null; }),
        close() {
            if (!closed) {
                closed = true;
                queue = queue.then(release);
            }
            return queue;
        },
    };
}
