// WebGPU backend for SplatReel Ordered packets. The same Rust planner, framing,
// Zstd and CRC checks serve CUDA and Wasm. No GPU access on module import.
import { ReelGpuBatch, initSync, reel_crc_tables } from "./pkg/reel_wasm.js";

const maxBytes = 64 << 20, maxJobs = 4096;
const tileSize = 512, maxTiles = maxJobs + maxBytes / (16 * tileSize);

// Extend the public eight-word jobs with tile offsets. Only independent
// drawings can be referenced. No shader can address a different batch.
function schedule(jobs, input) {
    if (!input.length || input.length > maxBytes ||
        !(jobs instanceof Uint32Array) || !jobs.length || jobs.length % 8 || jobs.length > maxJobs * 8) {
        throw new RangeError("Invalid SplatReel GPU batch");
    }
    const table = new Uint32Array(jobs.length / 8 * 10);
    const owners = new Uint32Array(Math.ceil(input.length / (16 * tileSize)) + jobs.length / 8);
    const keys = new Map();
    let pos = 0, tiles = 0, ordered = 0, width = 0, restore = false;
    for (let i = 0; i < jobs.length / 8; i++) {
        const [start, n, key, k, pred, time, stride, raw] = jobs.subarray(i * 8, i * 8 + 8);
        const base = keys.get(key);
        if (start !== pos || !n || n > 1 << 20 || (stride !== 16 && stride !== 32) ||
            (stride === 16 && (pred | time) >>> 16) || raw > 1 || (raw && (pred || time)) ||
            (time ? base === undefined || table[base + 1] !== k || table[base + 6] !== stride / 4 : key || k)) {
            throw new RangeError("Invalid SplatReel GPU job " + i);
        }
        const words = stride / 4;
        table.set([start / 4, n, key / 4, k, pred, time, words, raw, tiles, time ? table[base + 8] : 0], i * 10);
        if (!time) keys.set(start, i * 10);
        const end = tiles + Math.ceil(n / tileSize);
        owners.fill(i, tiles, end);
        tiles = end;
        pos += n * stride;
        width = Math.max(width, words);
        ordered += 1 - raw;
        if (time || (pred && n > tileSize)) restore = true;
    }
    if (pos !== input.length) throw new RangeError("SplatReel GPU buffer length mismatch");
    return { table, owners: owners.subarray(0, tiles), width, restore, ordered };
}

// Use only the memory that owns this batch. The view is made just for
// writeBuffer (or a synchronous copy for a CPU-only batch). No Wasm call or
// await may intervene because WebAssembly memory growth detaches old views.
function batchSource(batch) {
    if (!(batch instanceof ReelGpuBatch)) throw new TypeError("Expected the same SplatReel Wasm module");
    const { memory } = initSync();
    const length = batch.input_len(), ptr = batch.input_ptr();
    return { length, read: () => new Uint8Array(memory.buffer, ptr, length) };
}

async function shaderSource(name = "./gpu.wgsl") {
    const response = await fetch(new URL(name, import.meta.url));
    if (!response.ok) throw new Error("SplatReel WGSL HTTP " + response.status);
    return response.text();
}

/** One reusable WebGPU context. Await each operation before the next one. */
export class ReelGpu {
    #device;
    #ownsDevice;
    #layout;
    #pipelines;
    #buffers = [];
    #group;
    #queries;
    #resolved;
    #verify;
    #tables;
    #busy = false;

    static async create({ device } = {}) {
        const started = performance.now();
        const gpu = new ReelGpu();
        const code = await shaderSource();
        let adapter;
        if (!device) {
            adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: "high-performance" });
            if (!adapter) throw new Error("SplatReel needs a WebGPU adapter in a secure context");
            const requiredFeatures = adapter.features.has("timestamp-query") ? ["timestamp-query"] : [];
            device = await adapter.requestDevice({ requiredFeatures });
            gpu.#ownsDevice = true;
        }
        gpu.#device = device;
        try {
            const info = device.adapterInfo ?? adapter?.info;
            gpu.adapterInfo = { vendor: info?.vendor, architecture: info?.architecture,
                device: info?.device, description: info?.description, isFallbackAdapter: info?.isFallbackAdapter ?? adapter?.isFallbackAdapter };
            const entries = ["storage", "storage", "read-only-storage", "read-only-storage", "storage"]
                .map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } }));
            gpu.#layout = device.createBindGroupLayout({ entries });
            const layout = device.createPipelineLayout({ bindGroupLayouts: [gpu.#layout] });
            const module = device.createShaderModule({ code, label: "SplatReel Ordered" });
            const infoLog = await module.getCompilationInfo();
            const errors = infoLog.messages.filter(m => m.type === "error");
            if (errors.length) {
                throw new Error(errors.map(m => `SplatReel WGSL ${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
            }
            gpu.#pipelines = await Promise.all(["forward", "inverse", "scanTiles", "restore"]
                .map(entryPoint => device.createComputePipelineAsync({ layout, compute: { module, entryPoint } })));
            if (device.features.has("timestamp-query")) {
                gpu.#queries = device.createQuerySet({ type: "timestamp", count: 2 });
                gpu.#resolved = device.createBuffer({
                    size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
                });
            }
            gpu.setupMs = performance.now() - started;
            return gpu;
        } catch (error) {
            gpu.destroy();
            throw error;
        }
    }

    #allocate(bytes) {
        if (this.#buffers[0]?.size >= bytes) return;
        for (const b of this.#buffers) b.destroy();
        const capacity = 2 ** Math.ceil(Math.log2(bytes));
        const { STORAGE, COPY_SRC, COPY_DST, MAP_READ, VERTEX } = GPUBufferUsage;
        const sizes = [capacity, capacity, maxJobs * 40, maxTiles * 4, maxTiles * 32, capacity + 16];
        const usages = [STORAGE | COPY_DST | COPY_SRC | VERTEX, STORAGE | COPY_SRC | VERTEX,
            STORAGE | COPY_DST, STORAGE | COPY_DST, STORAGE | COPY_SRC, COPY_DST | MAP_READ];
        this.#buffers = sizes.map((size, i) => this.#device.createBuffer({ size, usage: usages[i] }));
        this.#group = this.#device.createBindGroup({
            layout: this.#layout,
            entries: this.#buffers.slice(0, 5).map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
    }

    async #prepareVerification() {
        if (this.#verify) return;
        const module = this.#device.createShaderModule({ code: await shaderSource("./verify.wgsl") });
        const pipeline = await this.#device.createComputePipelineAsync({
            layout: "auto", compute: { module, entryPoint: "verify" },
        });
        const tables = reel_crc_tables();
        this.#tables = this.#device.createBuffer({ size: tables.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.#device.queue.writeBuffer(this.#tables, 0, tables);
        this.#verify = pipeline;
    }

    async #run(action) {
        if (!this.#device || this.#busy) throw new Error("SplatReel GPU is closed or busy");
        this.#busy = true;
        const start = performance.now();
        const stats = { ordered: 0, fallback: 0, dispatches: 0, bytes: 0, uploadMs: 0,
            waitMs: 0, readbackMs: 0, deviceMs: this.#queries ? 0 : null, transformMs: 0 };
        this.last = null;
        try {
            const result = await action(stats);
            if (!stats.dispatches) stats.deviceMs = null;
            this.last = { ...stats, totalMs: performance.now() - start };
            return result;
        } finally {
            this.#busy = false;
        }
    }

    async #dispatch(jobs, input, inverse, stats, consume, resident = false) {
        const start = performance.now();
        const { table, owners, width, restore, ordered } = schedule(jobs, input);
        stats.ordered += ordered;
        stats.fallback += jobs.length / 8 - ordered;
        if (!ordered && !resident) {
            const raw = input.read().slice();
            return consume ? consume(raw, true) : raw;
        }
        const device = this.#device, size = input.length;
        const finalPass = inverse && restore;
        const returned = resident ? 8 * Math.ceil(owners.length / 2) : size;
        let errors, readback, resultBuffer;
        device.pushErrorScope("validation");
        try {
            this.#allocate(size);
            const [data, scratch, descriptors, tiles] = this.#buffers;
            readback = this.#buffers[5];
            const upload = performance.now();
            device.queue.writeBuffer(descriptors, 0, table);
            device.queue.writeBuffer(tiles, 0, owners);
            device.queue.writeBuffer(data, 0, input.read());
            stats.uploadMs += performance.now() - upload;
            const cmd = device.createCommandEncoder();
            const pass = cmd.beginComputePass(this.#queries ? { timestampWrites: {
                querySet: this.#queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1,
            } } : {});
            pass.setBindGroup(0, this.#group);
            pass.setPipeline(this.#pipelines[inverse ? 1 : 0]);
            pass.dispatchWorkgroups(owners.length, width);
            if (finalPass) {
                pass.setPipeline(this.#pipelines[2]);
                pass.dispatchWorkgroups(jobs.length / 8);
                pass.setPipeline(this.#pipelines[3]);
                pass.dispatchWorkgroups(owners.length, width);
            }
            resultBuffer = finalPass ? data : scratch;
            if (resident) {
                const inputs = [resultBuffer, descriptors, tiles, this.#tables, this.#buffers[4]];
                pass.setPipeline(this.#verify);
                pass.setBindGroup(0, device.createBindGroup({
                    layout: this.#verify.getBindGroupLayout(0),
                    entries: inputs.map((buffer, binding) => ({ binding, resource: {buffer} })),
                }));
                pass.dispatchWorkgroups(owners.length);
            }
            pass.end();
            cmd.copyBufferToBuffer(resident ? this.#buffers[4] : resultBuffer, 0, readback, 0,
                resident ? owners.byteLength : size);
            if (this.#queries) {
                cmd.resolveQuerySet(this.#queries, 0, 2, this.#resolved, 0);
                cmd.copyBufferToBuffer(this.#resolved, 0, readback, returned, 16);
            }
            device.queue.submit([cmd.finish()]);
        } finally {
            errors = device.popErrorScope();
        }
        const wait = performance.now();
        try {
            const [error] = await Promise.all([errors, readback.mapAsync(GPUMapMode.READ, 0, returned + 16)]);
            if (error) throw new Error(error.message);
            const mapped = performance.now();
            stats.waitMs += mapped - wait;
            const buffer = readback.getMappedRange(0, returned + 16);
            const view = resident ? new Uint32Array(buffer, 0, owners.length) : new Uint8Array(buffer, 0, size);
            const result = consume ? null : view.slice();
            if (this.#queries) {
                const [a, b] = new BigUint64Array(buffer, returned, 2);
                if (b < a) stats.deviceMs = null;
                else if (stats.deviceMs !== null) stats.deviceMs += Number(b - a) / 1e6;
            }
            stats.bytes += size;
            stats.dispatches += (finalPass ? 3 : 1) + Number(resident);
            stats.readbackMs += performance.now() - mapped;
            stats.transformMs += performance.now() - start;
            // Compress or verify straight from mapped bytes. Only outputs
            // that outlive the mapping need a copy.
            return consume ? consume(view, false, resultBuffer) : result;
        } finally {
            readback.unmap();
        }
    }

    /** Low-level byte transform. See reel::device for the job layout. */
    async transform(jobs, input, inverse) {
        if (!(input instanceof Uint8Array) || typeof inverse !== "boolean") {
            throw new TypeError("Expected Uint8Array and boolean direction");
        }
        const source = { length: input.byteLength, read: () => input };
        return this.#run(stats => this.#dispatch(jobs, source, inverse, stats));
    }

    /** Encode a populated Wasm ReelEncoder using the ordered profile. */
    encode(encoder) {
        return this.#run(async stats => {
            const n = encoder.len();
            if (!n) throw new RangeError("No SplatReel drawings");
            const writer = encoder.gpu_writer();
            try {
                for (let i = 0; i < n;) {
                    const batch = encoder.gpu_batch(i);
                    try {
                        await this.#dispatch(batch.jobs(), batchSource(batch), false, stats,
                            planes => writer.append(batch, planes));
                        i = batch.end();
                    } finally {
                        batch.free();
                    }
                }
            } catch (error) {
                writer.free();
                throw error;
            }
            return writer.finish(); // consumes the writer
        });
    }

    /** Decode a half-open range into owned bytes or caller-provided storage. */
    decode(decoder, first, end, { into } = {}) {
        return this.#run(async stats => {
            if (!Number.isInteger(first) || !Number.isInteger(end) || first < 0 ||
                first > end || end > 1_000_000) throw new RangeError("Invalid SplatReel GPU range");
            const bytes = decoder.raw_bytes(first, end);
            if (into !== undefined && (!(into instanceof Uint8Array) || into.buffer.detached ||
                into.buffer === initSync().memory.buffer || into.byteLength < bytes)) {
                throw new RangeError("Expected independent SplatReel output storage of at least " + bytes + " bytes");
            }
            const frames = [];
            let written = 0;
            for (let i = first; i < end;) {
                const batch = decoder.gpu_batch(i, end);
                try {
                    const jobs = batch.jobs();
                    const raw = await this.#dispatch(jobs, batchSource(batch), true, stats, (output, owned) => {
                        // Validate the entire batch, then exclude extra anchors
                        // before writing any bytes to caller-visible storage.
                        const requested = output.subarray(batch.verify(output));
                        if (owned && !into) return requested;
                        const t = performance.now();
                        const records = into ? into.subarray(written, written + requested.length) : requested.slice();
                        if (into) {
                            records.set(requested);
                            written += records.length;
                        }
                        if (!owned) {
                            const elapsed = performance.now() - t;
                            stats.readbackMs += elapsed;
                            stats.transformMs += elapsed;
                        }
                        return records;
                    });
                    let offset = 0;
                    const next = batch.end();
                    for (let j = jobs.length - (next - i) * 8; j < jobs.length; j += 8) {
                        const bytes = jobs[j + 1] * jobs[j + 6];
                        frames.push(raw.subarray(offset, offset + bytes));
                        offset += bytes;
                    }
                    i = next;
                } finally {
                    batch.free();
                }
            }
            return frames;
        });
    }

    /**
     * Call visit(buffer, first, spans, device) for each verified batch. Spans give
     * byte offsets and sizes in a STORAGE | VERTEX | COPY_SRC buffer on the
     * supplied device. Submit all commands before the callback resolves.
     * The next batch reuses the buffer. Only tile CRCs return to the CPU.
     */
    visitDevice(decoder, first, end, visit) {
        return this.#run(async stats => {
            if (!Number.isInteger(first) || !Number.isInteger(end) || first < 0 ||
                first > end || end > 1_000_000 || typeof visit !== "function") {
                throw new RangeError("Invalid SplatReel GPU visit");
            }
            if (first === end) { decoder.raw_bytes(first, end); return; }
            await this.#prepareVerification();
            for (let i = first; i < end;) {
                const batch = decoder.gpu_batch(i, end);
                try {
                    const jobs = batch.jobs(), next = batch.end();
                    const buffer = await this.#dispatch(jobs, batchSource(batch), true, stats,
                        (sums, _, result) => { batch.verify_tiles(sums); return result; }, true);
                    const spans = [];
                    for (let j = jobs.length - (next - i) * 8; j < jobs.length; j += 8) {
                        spans.push({ offset: jobs[j], size: jobs[j+1] * jobs[j+6] });
                    }
                    await visit(buffer, i, spans, this.#device);
                    i = next;
                } finally {
                    batch.free();
                }
            }
        });
    }

    destroy() {
        if (this.#busy) throw new Error("SplatReel GPU is busy");
        if (!this.#device) return;
        for (const b of this.#buffers) b.destroy();
        this.#queries?.destroy();
        this.#resolved?.destroy();
        this.#tables?.destroy();
        if (this.#ownsDevice) this.#device.destroy();
        this.#device = null;
    }
}
