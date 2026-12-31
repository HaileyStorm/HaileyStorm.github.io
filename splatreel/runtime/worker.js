// One mutable decoder and, if requested, one reusable device per worker.
// Wait for mapped outputs before admitting another job on the same worker.
import init, { ReelDecoder, ReelEncoder, ReelJoiner } from "./pkg/reel_wasm.js";

const port = globalThis.postMessage ? globalThis : (await import("node:worker_threads")).parentPort;
let decoder, gpu, memory;

async function encode({ op, options, drawings, field }) {
    const encoder = new ReelEncoder(...options);
    try {
        for (const { records, frame, hold, cut, lens } of drawings) {
            encoder.add(records, frame, hold, cut, lens);
        }
        if (op === "learn") return encoder.learn_field();
        if (op === "best") return field ? encoder.finish_best_with_field(field) : encoder.finish_best();
        if (op === "human") return field ? encoder.finish_human_with_field(field) : encoder.finish_human();
        if (op === "ordered") return gpu ? await gpu.encode(encoder) : encoder.finish_ordered();
        return field ? encoder.finish_with_field(field) : encoder.finish();
    } finally {
        encoder.free();
    }
}

function join(parts) {
    const joiner = new ReelJoiner();
    try {
        for (const part of parts) joiner.add(part);
        return joiner.finish();
    } finally {
        joiner.free();
    }
}

async function handle(request) {
    const { op, id } = request;
    try {
        if (op === "open") {
            ({ memory } = await init({ module_or_path: request.module }));
            if (request.bytes) decoder = new ReelDecoder(request.bytes);
            if (request.webgpu) {
                const { ReelGpu } = await import("./gpu.js");
                gpu = await ReelGpu.create();
            }
            const device = gpu && { ...gpu.adapterInfo, setupMs: gpu.setupMs };
            if (decoder && request.metadata) {
                const options = decoder.options(), rows = decoder.index();
                port.postMessage({ id, value: { options, rows, device } }, [options.buffer, rows.buffer]);
            } else {
                port.postMessage({ id, value: { device } });
            }
        } else if (op === "decode") {
            const { start, end } = request;
            if (gpu && decoder.has_ordered(start, end)) {
                const frames = await gpu.decode(decoder, start, end);
                // Many views may share the same readback allocation.
                port.postMessage({ id, value: frames, stats: gpu.last },
                    [...new Set(frames.map(frame => frame.buffer))]);
            } else {
                const frames = [];
                for (let i = start; i < end; ++i) {
                    const size = decoder.raw_bytes(i, i+1);
                    const ptr = decoder.decode_ptr(i);
                    // Copy once directly from the checked cache, before
                    // another decode can move the buffer or grow memory.
                    frames.push(new Uint8Array(memory.buffer, ptr, size).slice());
                }
                port.postMessage({ id, value: frames }, frames.map(frame => frame.buffer));
            }
        } else {
            const value = op === "join" ? join(request.parts) : await encode(request);
            if (op === "learn") {
                // Return the temporary input buffers by transfer. The pool can
                // now hand each group to its encoder without a second copy.
                const records = request.drawings.map(d => d.records);
                port.postMessage({ id, value: { field: value, records } },
                    [value.buffer, ...records.map(r => r.buffer)]);
            } else {
                port.postMessage({ id, value, stats: op === "ordered" && gpu?.last }, [value.buffer]);
            }
        }
    } catch (error) {
        port.postMessage({ id, error: String(error), fatal: error instanceof WebAssembly.RuntimeError });
    }
}

port.onmessageerror = () => port.postMessage({ fatal: true, error: "Invalid SplatReel worker request" });
let queue = Promise.resolve();
port.onmessage = event => { queue = queue.then(() => handle(event.data)); };
