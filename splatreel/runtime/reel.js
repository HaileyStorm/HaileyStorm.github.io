// An ES module worker pool for browser and Node. No DOM, bundler, shared
// memory, cross-origin isolation or pthread runtime is required.
const node = typeof process !== "undefined" && !!process.versions?.node;
const wasmUrl = new URL("./pkg/reel_wasm_bg.wasm", import.meta.url);
const row = 10; // ReelDecoder.index() words per drawing
const MiB = 1024 * 1024;
const maxBatchRows = 4096; // Also bound transfer lists for very small drawings.

async function compile() {
    if (node && wasmUrl.protocol === "file:") {
        const { readFile } = await import("node:fs/promises");
        return WebAssembly.compile(await readFile(wasmUrl));
    }
    const response = await fetch(wasmUrl);
    if (!response.ok) throw new Error(`SplatReel Wasm HTTP ${response.status}`);
    return response.headers.get("content-type") === "application/wasm"
        ? WebAssembly.compileStreaming(response)
        : WebAssembly.compile(await response.arrayBuffer());
}

function uint(value, name, max = 0xffffffff) {
    if (!Number.isInteger(value) || value < 0 || value > max) {
        throw new RangeError(`Invalid SplatReel ${name}`);
    }
    return value;
}

function bytes(value) {
    if (value instanceof ArrayBuffer) return new Uint8Array(value);
    if (!(value instanceof Uint8Array)) throw new TypeError("Expected SplatReel bytes");
    return value;
}

function sharedField(part) {
    const header = new DataView(part.buffer, part.byteOffset, part.byteLength);
    const start = 40 + 64 * header.getUint32(4, true);
    return part.subarray(start, start + header.getUint32(32, true));
}

class Channel {
    #worker;
    #pending = new Map();
    #next = 0;
    #closed;

    constructor(Worker, fail) {
        const options = { type: "module" };
        if (node && process.execArgv.some(arg => /^--input-type(=|$)/.test(arg))) {
            // An eval/stdin caller may specify --input-type. Node rejects
            // that flag when loading a file-backed worker.
            options.execArgv = process.execArgv.filter((arg, i, args) =>
                !arg.startsWith("--input-type=") && arg !== "--input-type" && args[i - 1] !== "--input-type");
        }
        const worker = new Worker(new URL("./worker.js", import.meta.url), options);
        this.#worker = worker;
        const receive = ({ id, value, error, fatal, stats }) => {
            if (stats) this.last = stats;
            if (fatal) return fail(new Error(error));
            const call = this.#pending.get(id);
            if (!call) return;
            this.#pending.delete(id);
            if (error !== undefined) call.reject(new Error(error));
            else call.resolve(value);
        };
        if (node) {
            worker.on("message", receive);
            worker.on("messageerror", fail);
            worker.on("error", fail);
            worker.on("exit", code => {
                if (!this.#closed) fail(new Error(`SplatReel worker exited with status ${code}`));
            });
        } else {
            worker.onmessage = event => receive(event.data);
            worker.onmessageerror = () => fail(new Error("Invalid SplatReel worker response"));
            worker.onerror = event => fail(new Error(event.message || "SplatReel worker failed"));
        }
    }

    call(request, transfer = []) {
        if (this.#closed) return Promise.reject(this.#closed);
        return new Promise((resolve, reject) => {
            const id = this.#next++;
            this.#pending.set(id, { resolve, reject });
            try {
                this.#worker.postMessage({ ...request, id }, transfer);
            } catch (error) {
                this.#pending.delete(id);
                reject(error);
            }
        });
    }

    close(reason = new Error("SplatReel pool closed")) {
        if (this.#closed) return;
        this.#closed = reason;
        this.#worker.terminate();
        for (const { reject } of this.#pending.values()) reject(reason);
        this.#pending.clear();
    }
}

// Queue at most one batch per worker for this operation. Wait for the other
// callbacks to finish before reporting an error to the caller.
async function distribute(channels, jobs, work) {
    let next = 0, failed = false, error;
    await Promise.all(channels.map(async channel => {
        while (!failed && next < jobs.length) {
            try {
                await work(channel, jobs[next++]);
            } catch (cause) {
                if (!failed) error = cause;
                failed = true;
            }
        }
    }));
    if (failed) throw error;
}

// Group by raw bytes as drawing costs can vary substantially within a clip.
// Prefer key boundaries, but split an oversized group to bound working memory.
function batches(start, end, workers, size, independent, limit) {
    let total = 0;
    for (let i = start; i < end; ++i) total += size(i);
    const goal = workers === 1 ? limit : Math.max(64 * 1024, Math.ceil(total / (workers * 4)));
    const jobs = [];
    for (let i = start; i < end;) {
        const first = i;
        let length = size(i++);
        while (i < end && i - first < maxBatchRows && length + size(i) <= limit &&
               !(length >= goal && independent(i))) {
            length += size(i++);
        }
        jobs.push({ start: first, end: i, length, index: jobs.length });
    }
    return jobs.sort((a, b) => b.length - a.length);
}

class ReelPool {
    #channels;
    #rows;
    #lens;

    constructor(channels, opened) {
        const metadata = opened[0];
        this.devices = Object.freeze(opened.map(r => r.device).filter(Boolean));
        this.#channels = channels;
        this.#rows = metadata?.rows ?? new Uint32Array();
        this.#lens = new Float32Array(this.#rows.buffer);
        if (metadata.options) {
            const [stride, width, height, fpsNum, fpsDen, group] = metadata.options;
            this.options = Object.freeze({ stride, width, height, fpsNum, fpsDen, group });
        }
    }

    // Most recent device batch on each worker, for profiling.
    get gpuStats() { return this.#channels.map(channel => channel.last); }

    get length() { return this.#rows.length / row; }

    entry(index) {
        const p = row * uint(index, "index", this.length - 1);
        const r = this.#rows;
        return {
            frame: r[p], hold: r[p + 1], count: r[p + 2],
            key: r[p + 3], cut: r[p + 3] === index,
            coding: r[p + 4], crc: r[p + 5], lens: this.#lens.slice(p + 6, p + 10),
        };
    }

    // The validated directory is local. Seeking a hold costs no worker trip.
    find(tick) {
        uint(tick, "tick");
        let lo = 0, hi = this.length;
        while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (this.#rows[mid * row] <= tick) lo = mid + 1;
            else hi = mid;
        }
        const p = (lo - 1) * row;
        if (lo === 0 || tick - this.#rows[p] >= this.#rows[p + 1]) {
            throw new RangeError("Outside SplatReel timeline");
        }
        return lo - 1;
    }

    async decode(index) {
        const p = row * uint(index, "index", this.length - 1);
        // Requests for the same anchor reach the same cache. Use high bits so
        // a group length divisible by the pool size still spreads across it.
        const hash = Math.imul(this.#rows[p + 3], 0x9e3779b1) >>> 0;
        const channel = this.#channels[Math.floor(hash * this.#channels.length / 2 ** 32)];
        const [frame] = await channel.call({ op: "decode", start: index, end: index + 1 });
        return frame;
    }

    async visit(start, end, visit) {
        uint(end, "range end", this.length);
        uint(start, "range start", end);
        const jobs = batches(start, end, this.#channels.length,
            i => this.#rows[row * i + 2] * this.options.stride,
            i => this.#rows[row * i + 3] === i, (this.devices.length ? 16 : 4) * MiB);
        await distribute(this.#channels, jobs, async (channel, { start, end }) => {
            const frames = await channel.call({ op: "decode", start, end });
            for (let j = 0; j < frames.length; ++j) await visit(start + j, frames[j]);
        });
    }

    async read(start = 0, end = this.length) {
        const frames = [];
        await this.visit(start, end, (i, frame) => { frames[i - start] = frame; });
        return frames;
    }

    async encode(options, drawings, settings = {}) {
        const file = await this.#encode(options, drawings, settings, false);
        if (settings.profile === "best" && settings.field == null && sharedField(file).length) {
            const alt = await this.#encode(options, drawings, {...settings, field:new Uint8Array()}, false);
            if (alt.length < file.length) return alt;
        }
        return file;
    }

    async #encode(options, drawings, { batchBytes = 64 * MiB, profile = "adaptive", field }, owned) {
        if (!["adaptive", "ordered", "human", "best"].includes(profile)) throw new RangeError("Invalid SplatReel profile");
        if (field != null) {
            field = bytes(field);
            if (field.length > 32 * MiB || (field.length && profile === "ordered")) {
                throw new RangeError("Invalid shared SplatReel field");
            }
        }
        const op = profile === "adaptive" ? "encode" : profile;
        const { stride, width, height, fpsNum, fpsDen, group } = options;
        const args = [stride, width, height, fpsNum, fpsDen, group].map(x => uint(x, "option"));
        if (!Array.isArray(drawings) || !drawings.length || drawings.length > 1_000_000) {
            throw new RangeError("Invalid SplatReel drawing count");
        }
        if (!uint(batchBytes, "batch size")) throw new RangeError("Empty SplatReel batch");
        // One job must fit an ordered device dispatch, even when a caller
        // offers a larger budget. Keep every profile on the same keys.
        batchBytes = Math.min(batchBytes, 64 * MiB);
        let anchor = 0;
        const input = drawings.map(({ records, frame, hold, cut = false, lens = [0, 0, 0, 0] }, i) => {
            uint(frame, "frame");
            uint(hold, "hold");
            records = bytes(records);
            if (records.length > 32 * MiB) throw new RangeError("Oversized SplatReel drawing");
            if (typeof cut !== "boolean" || lens.length !== 4 || !Array.from(lens).every(Number.isFinite)) {
                throw new TypeError("Invalid SplatReel metadata");
            }
            if (cut || i - anchor >= group) anchor = i;
            return { records, frame, hold, cut: i === anchor, lens: Float32Array.from(lens) };
        });
        const primary = this.#channels[0];
        const jobs = batches(0, input.length, this.#channels.length,
            i => input[i].records.length, i => input[i].cut, batchBytes);
        // Copy just the view once, even for aliased slices of a much larger
        // buffer. Only these temporary copies change hands between workers.
        const send = (channel, op, drawings, field, copy = drawings.length) => {
            if (!owned) {
                for (let i = 0; i < copy; i++) drawings[i].records = new Uint8Array(drawings[i].records);
            }
            return channel.call({ op, options: args, drawings, field }, drawings.map(d => d.records.buffer));
        };
        // Even a lone worker needs an explicit field while comparing
        // windows. Only the caller knows how many parts will share it.
        if (jobs.length === 1 && !(profile === "best" && stride === 16 && field == null)) {
            return send(primary, op, input, field);
        }
        // The field stores the last geometry observed at each site. For
        // large clips learn on a bounded suffix instead of buffering the
        // complete sequence in a single Wasm worker.
        let learnedFrom = input.length;
        if (field == null && profile !== "ordered" && stride === 16 && input.length >= 3) {
            let size = 0;
            let first = input.length;
            while (first && input.length - first < maxBatchRows &&
                   size + input[first - 1].records.length <= batchBytes) {
                size += input[--first].records.length;
            }
            if (first + 3 <= input.length) {
                const learned = await send(primary, "learn", input.slice(first));
                field = learned.field;
                learnedFrom = first;
                for (let i = first; i < input.length; ++i) input[i].records = learned.records[i-first];
            }
        }
        field ??= new Uint8Array();
        const parts = [];
        await distribute(this.#channels, jobs, async (channel, { start, end, index }) => {
            const copy = Math.max(0, Math.min(end, learnedFrom) - start);
            parts[index] = await send(channel, op, input.slice(start, end), field, copy);
        });
        if (parts.length === 1) return parts[0];
        return primary.call({ op: "join", parts }, parts.map(part => part.buffer));
    }

    // Consume a (possibly asynchronous) source with backpressure. Keep one
    // window of fitted records plus encoded parts. Every following window
    // reuses the first window's field, so one SplatReel header can cover them all.
    async encodeStream(options, source, { batchBytes = 64 * MiB, profile = "adaptive" } = {}) {
        if (!uint(batchBytes, "batch size", 64 * MiB)) throw new RangeError("Empty SplatReel batch");
        let parts = [];
        const alternatives = [];
        let rows = [], length = 0, field, count = 0;
        const flush = async () => {
            const compare = profile === "best" && options.stride === 16 && field?.length !== 0;
            const part = await this.#encode(options, rows, { batchBytes, profile, field }, !compare);
            field ??= sharedField(part).slice();
            if (compare && field.length) {
                alternatives.push(await this.#encode(options, rows,
                    { batchBytes, profile, field: new Uint8Array() }, true));
            }
            parts.push(part);
            rows = [];
            length = 0;
        };
        for await (const drawing of source) {
            if (++count > 1_000_000) throw new RangeError("Too many SplatReel drawings");
            const records = bytes(drawing.records);
            const size = records.length;
            if (size > 32 * MiB) throw new RangeError("Oversized SplatReel drawing");
            if (rows.length && (length + size > batchBytes || rows.length === maxBatchRows)) await flush();
            // The producer can refill its storage as soon as we ask for the
            // next drawing. Transfer this private snapshot once per window.
            const { frame, hold, cut, lens } = drawing;
            rows.push({ frame, hold, cut, lens: lens === undefined ? undefined : Array.from(lens),
                records: new Uint8Array(records) });
            length += size;
        }
        if (!count) throw new RangeError("No SplatReel drawings");
        if (rows.length) await flush();
        if (alternatives.length) {
            // Joined files have the same directory and only one field.
            const total = rows => rows.reduce((sum, part) => sum + part.length, 0);
            if (total(alternatives) < total(parts) - (parts.length-1)*field.length) parts = alternatives;
        }
        if (parts.length === 1) return parts[0];
        return this.#channels[0].call({ op: "join", parts }, parts.map(part => part.buffer));
    }

    close() {
        for (const channel of this.#channels) channel.close();
    }
}

/**
 * Create a persistent codec pool. Pass a Uint8Array or ArrayBuffer for
 * decoding, or omit it to start an encoder-only pool. Always close the pool.
 */
export async function openReel(source, { workers = 1, module, webgpu = false } = {}) {
    if (typeof webgpu !== "boolean") throw new TypeError("Expected boolean webgpu");
    if (!uint(workers, "worker count", 64)) throw new RangeError("No SplatReel workers");
    const Worker = node ? (await import("node:worker_threads")).Worker : globalThis.Worker;
    const channels = [];
    const fail = error => { for (const channel of channels) channel.close(error); };
    try {
        for (let i = 0; i < workers; ++i) channels.push(new Channel(Worker, fail));
        const compiled = module ?? await compile();
        let input = source == null ? null : bytes(source);
        // Send a narrow view without cloning its entire backing file. Take
        // one snapshot of shared memory so worker copies cannot diverge.
        if (input && (input.length !== input.buffer.byteLength || !(input.buffer instanceof ArrayBuffer))) {
            input = new Uint8Array(input);
        }
        const opened = await Promise.all(channels.map((channel, i) => channel.call({
            op: "open", module: compiled, bytes: input, webgpu, metadata: i === 0,
        })));
        return new ReelPool(channels, opened);
    } catch (error) {
        fail(error);
        throw error;
    }
}
