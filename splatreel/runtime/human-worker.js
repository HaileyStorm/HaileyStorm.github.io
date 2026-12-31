// One local run owns this worker. The producer sends a single frame on
// demand. Tracking, fitting and packet encoding stay off the page thread.
import init, { fit_human, fit_portrait, fit_scene, ReelDecoder } from "./pkg/reel_wasm.js";
import { openReel } from "./reel.js";
import { gnmCamera, openGnm } from "./gnm.js";

const empty = new Uint8Array();
const noPoints = new Float32Array();

async function runtime(provider, threads) {
    if (provider === "webgpu" && !navigator.gpu) {
        throw new Error("WebGPU is unavailable in this worker. Select CPU tracking.");
    }
    let ort;
    try {
        ort = provider === "webgpu" ? await import("./ort/ort.webgpu.min.js")
            : await import("./ort/ort.wasm.min.js");
    } catch {
        throw new Error("Missing local ONNX Runtime. Run web/install-ort.sh or remove the model selection.");
    }
    // The static host can serve ES modules under a .js suffix. Name both
    // artifacts explicitly so the unmodified runtime can find its loader.
    const prefix = provider === "webgpu" ? "ort-wasm-simd-threaded.asyncify" : "ort-wasm-simd-threaded";
    ort.env.wasm.wasmPaths = {
        mjs: new URL(`./ort/${prefix}.js`,import.meta.url).href,
        wasm: new URL(`./ort/${prefix}.wasm`,import.meta.url).href,
    };
    ort.env.wasm.numThreads = crossOriginIsolated ? threads : 1;
    if (provider === "webgpu") {
        const adapter = await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
        if (!adapter) throw new Error("No WebGPU adapter available. Select CPU tracking.");
        ort.env.webgpu.adapter = adapter;
    }
    return ort;
}

function triples(face) {
    if (!face) return noPoints;
    const n = face.points.length / 2, points = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
        points[3*i] = face.points[2*i];
        points[3*i+1] = face.points[2*i+1];
        points[3*i+2] = face.sigma?.[i] ?? 0;
    }
    return points;
}

async function guideFor(file, { width, height, fpsNum, stride }) {
    if (!file) return { at: () => undefined };
    const head = stride === 32;
    if (!/\.sreel$/i.test(file.name)) {
        if (head ? !/\.splat$/i.test(file.name) || file.size !== 729*32 :
            !/\.raw$/i.test(file.name) || !file.size || file.size % 16 || file.size > 16*1024**2) {
            throw new Error(head ? "Expected a 729-point .splat head or a 32-byte SplatReel clip."
                : "Expected registered .raw data or a 16-byte SplatReel clip.");
        }
        const bytes = new Uint8Array(await file.arrayBuffer());
        return { at: tick => !head || !tick ? bytes : undefined, starts: tick => !tick };
    }
    const clip = new ReelDecoder(new Uint8Array(await file.arrayBuffer()));
    const [s,w,h,num,den] = clip.options();
    const rows = clip.index(), single = rows.length === 10;
    if (s !== stride || w !== width || h !== height || (!single && num !== fpsNum * den)) {
        clip.free();
        throw new Error("Reference must match output dimensions, record type and sample rate.");
    }
    let index = -1, records;
    return {
        starts: tick => single ? !tick : rows[10 * clip.find(tick)] === tick,
        at(tick) {
            const i = single ? 0 : clip.find(tick);
            if (index === i) return head ? undefined : records;
            index = i;
            records = clip.decode(i);
            return records;
        },
        close: () => clip.free(),
    };
}

let deliver;
function sample(index, analysis = false) {
    return new Promise(resolve => {
        deliver = resolve;
        self.postMessage({sample: index, analysis});
    });
}

async function run({ options, count, files = [], reference, provider, workers, texture,
                     scene=false, sampleDepth=false, maskFiles, depthFiles, box, trackBox=false,
                     shape = "frame", codec = "human" }) {
    await init();
    const { width, height, stride } = options;
    const camera = gnmCamera(width, height);
    if(sampleDepth) camera[0]=camera[4]=Math.min(width,height)*10/6.6;
    const lens = [camera[0], camera[4], camera[2], camera[5]];
    let tracker, pool, guide, vision, focusMap, depthMap, fixed;
    let tracked = 0, refitted = 0, locked = false, raw = 0, acquired = false, fallback = 0, previousFallback = false;
    const sparse = stride === 32 && !scene;
    const faceModel = files.some(f=>f.name==="params.onnx");
    if (sparse && !faceModel) throw new Error("Load GNM Lite models for a 3D face track.");
    if (trackBox && !box) throw new Error("Draw the subject box first.");
    if (scene && stride!==32) throw new Error("Scene fitting requires 32-byte drawings.");
    if (maskFiles?.length || depthFiles?.length) {
        const { openMaps } = await import("./maps.js");
        focusMap=openMaps(maskFiles,count,width,height);
        depthMap=openMaps(depthFiles,count,width,height,true);
    }
    if (box) {
        const [left,top,right,bottom]=box;
        if (!box.every(Number.isInteger) || !(0<=left && left<right && right<=width &&
            0<=top && top<bottom && bottom<=height)) throw new Error("Invalid subject box.");
        if (!trackBox) {
            fixed=new Uint8Array(width*height);
            for (let y=top;y<bottom;++y) fixed.fill(255,y*width+left,y*width+right);
        }
    }
    const estimate = scene && !depthMap && !sampleDepth;
    let lost=0;
    try {
        guide = await guideFor(reference, scene ? {...options,stride:16} : options);
        if (faceModel || trackBox || estimate) {
            const ort = await runtime(provider,Math.min(8,navigator.hardwareConcurrency || 1));
            if (faceModel) {
                tracker = await openGnm(ort,files,{provider});
                if (!tracker.landmarks) throw new Error("Select a landmarks model together with params.onnx.");
            }
            if (trackBox || estimate) {
                const {openVision}=await import("./vision.js");
                vision=await openVision(ort,files,{provider,tracking:trackBox,depth:estimate});
            }
        }
        const head = sparse ? await (await import("./gnm-head.js")).openHead(files) : null;
        let following = false;
        async function observe(image) {
            const box = tracker && !tracker.automatic && !following ? [0,0,width,height] : undefined;
            const face = await tracker?.track(image, { camera, box, keepLandmarks:true });
            following = !!face;
            return face;
        }
        const faces = head && shape === "shot" ? [] : null;
        const starts = new Map();
        if (faces) {
            let start = 0, manual = false;
            for (let i = 0; i <= count; ++i) {
                const face = i < count ? await observe((await sample(i,true)).image) : null;
                const key = i < count && guide.starts?.(i);
                if (!face || face.fresh || key) {
                    if (i > start && !manual) {
                        const plan = head.plan(faces,start,i);
                        if (plan) starts.set(plan.apply,plan);
                    }
                    start = face ? i : i+1;
                    manual = !!key;
                }
                if (i < count) faces.push(face);
            }
        }
        const webgpu = codec === "webgpu";
        pool = await openReel(undefined, { workers, webgpu });
        async function* frames() {
            for (let i = 0; i < count; ++i) {
                const {image,depth:sourceDepth} = await sample(i);
                const face = faces ? faces[i] : await observe(image);
                if (faces) faces[i] = null;
                const next = !!face;
                if (next) tracked++;
                let cut = !i || acquired !== next || !!face?.fresh;
                if (cut) { head?.reset(); locked = false; }
                const ref = guide.at(i);
                const lockFirst = shape === "first" && !locked;
                let records;
                if (head) {
                    records=head.fit(image, face ?? null, { camera, lockFirst, reference:ref, shot:starts.get(i) });
                    if (texture) records = fit_portrait(width,height,image.data,records,lens);
                    if (head.fallback) { fallback++; locked = false; }
                    else if (!head.recovered && (ref || lockFirst)) { locked = true; cut = true; }
                    if (head.recovered) refitted++;
                    cut ||= head.fallback !== previousFallback;
                    previousFallback = head.fallback;
                } else {
                    const focus=trackBox ? await vision.mask(image,i ? null : box) :
                        focusMap ? await focusMap(i) : fixed ?? empty;
                    if (trackBox && !focus.includes(255)) ++lost;
                    if (scene) {
                        const depth=sampleDepth ? sourceDepth : depthMap ? await depthMap(i) : await vision.estimate(image);
                        records=fit_scene(width,height,image.data,depth,lens,triples(face),ref ?? empty,focus);
                    } else {
                        records=fit_human(width,height,image.data,triples(face),ref ?? empty,focus);
                    }
                }
                acquired = next;
                raw += records.length;
                yield { frame: i, hold: 1, cut, lens, records };
            }
            self.postMessage({packing: true});
        }
        const bytes = await pool.encodeStream(options, frames(), {profile: webgpu ? "ordered" : codec});
        self.postMessage({ bytes, tracked, raw, fallback, refitted, lost, shots:starts.size }, [bytes.buffer]);
    } finally {
        pool?.close();
        guide?.close?.();
        await vision?.close();
        await tracker?.close();
    }
}

self.onmessage = ({data}) => {
    if (data.image) {
        const resolve = deliver;
        deliver = null;
        resolve(data);
    } else {
        run(data).catch(error => self.postMessage({error: String(error?.message ?? error)}));
    }
};
