// GPU playback keeps a small window of checked drawings on the adapter.
// A seek can land between keys. The codec includes any required earlier
// anchor in its dispatch and reports only the requested spans here.
import init, { ReelDecoder } from "./runtime/pkg/reel_wasm.js";
import { ReelGpu } from "./runtime/gpu.js";

const windowSize = 6;
const additive = {srcFactor:"one", dstFactor:"one", operation:"add"};
const over = {srcFactor:"one", dstFactor:"one-minus-src-alpha", operation:"add"};
const config = {moon:0, koi:1, portrait:2};

async function shaders(device, format) {
    const response = await fetch(new URL("./render.wgsl", import.meta.url));
    if (!response.ok) throw new Error("Missing render shader");
    const module = device.createShaderModule({code:await response.text(), label:"SplatReel gallery"});
    const log = await module.getCompilationInfo();
    const error = log.messages.find(m => m.type === "error");
    if (error) throw new Error(`Render shader line ${error.lineNum}: ${error.message}`);
    const layer = blend => device.createRenderPipelineAsync({
        layout:"auto",
        vertex:{module, entryPoint:"splat"},
        fragment:{module, entryPoint:"accumulate", targets:[
            {format:"rgba16float", blend:{color:blend,alpha:blend}},
            {format:"r16float", blend:{color:additive,alpha:additive}},
        ]},
    });
    const [measure, light, paint, composite] = await Promise.all([
        device.createComputePipelineAsync({ layout:"auto", compute:{module,entryPoint:"measure"} }),
        layer(additive), layer(over),
        device.createRenderPipelineAsync({
            layout:"auto", vertex:{module,entryPoint:"triangle"},
            fragment:{module,entryPoint:"finish",targets:[{format}]},
        }),
    ]);
    return {measure, light, paint, composite};
}

export async function createStage(canvas, bytes, clip, id, width) {
    const adapter = await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});
    if (!adapter) throw new Error("No WebGPU adapter available.");
    const device = await adapter.requestDevice();
    const ctx = canvas.getContext("webgpu");
    const height = width / 2;
    const {options} = clip;
    let closed = false, error, active = false, codec, decoder;
    device.lost.then(info => { if (!closed) error = new Error(info.message || "GPU device lost"); });
    device.addEventListener("uncapturederror", event => { error = event.error; });
    function dispose() {
        decoder?.free();
        codec?.destroy();
        ctx?.unconfigure();
        device.destroy();
    }
    try {
        if (!ctx) throw new Error("Cannot create a WebGPU canvas.");
        await init();
        decoder = new ReelDecoder(bytes);
        codec = await ReelGpu.create({device});
        const format = navigator.gpu.getPreferredCanvasFormat();
        const pipelines = await shaders(device, format);
        canvas.width = width;
        canvas.height = height;
        ctx.configure({device,format,alphaMode:"opaque",
            usage:GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
        const texture = format => device.createTexture({format, size:[width,height],
            usage:GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING});
        const color = texture("rgba16float").createView();
        const alpha = texture("r16float").createView();
        const params = device.createBuffer({size:64, usage:GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        const bounds = device.createBuffer({size:16, usage:GPUBufferUsage.STORAGE});
        let capacity = 0;
        for (let i = 0; i < clip.length; i += windowSize) {
            capacity = Math.max(capacity, decoder.raw_bytes(i, Math.min(clip.length, i+windowSize)));
        }
        if (capacity > 32 << 20) throw new Error("Scene exceeds gallery buffer size");
        const records = device.createBuffer({size:capacity,usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
        const bindings = new Map();
        for (const pipe of Object.values(pipelines)) {
            const entries = [{binding:1,resource:{buffer:params}}];
            if (pipe === pipelines.composite) entries.push({binding:4,resource:color},{binding:5,resource:alpha});
            else entries.push({binding:0,resource:{buffer:records}},
                {binding:pipe === pipelines.measure ? 2 : 3,resource:{buffer:bounds}});
            bindings.set(pipe,device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries}));
        }
        const block = new Float32Array(16), words = new Uint32Array(block.buffer);
        block.set([width,height,options.width,options.height]);
        let first = -1;
        const offsets = [];
        const stage = {
            get last() { return codec.last; },
            get adapter() { return codec.adapterInfo; },
            close() {
                if (closed) return;
                closed = true;
                if (!active) dispose();
            },
            async draw(i, mode, turn, valid = () => true, capture) {
                if (active || closed) throw new Error("Gallery renderer is not available");
                active = true;
                try {
                    if (error) throw error;
                    const start = i - i % windowSize;
                    if (first !== start) {
                        let next = 0;
                        await codec.visitDevice(decoder, start, Math.min(clip.length, start+windowSize),
                            (buffer, base, spans) => {
                                const copy = device.createCommandEncoder();
                                for (const [j,span] of spans.entries()) {
                                    copy.copyBufferToBuffer(buffer,span.offset,records,next,span.size);
                                    offsets[base-start+j] = next / 4;
                                    next += span.size;
                                }
                                device.queue.submit([copy.finish()]);
                            });
                        first = start;
                    }
                    if (closed || !valid()) return;
                    const row = clip.entry(i);
                    block.set(row.lens,4);
                    words.set([offsets[i-first],row.count,options.stride/4,config[id]],8);
                    block[12] = turn * Math.PI / 180;
                    block[13] = {render:0,centers:1,depth:2}[mode];
                    device.queue.writeBuffer(params,0,block);
                    const cmd = device.createCommandEncoder();
                    function use(pass, pipe) {
                        pass.setPipeline(pipe);
                        pass.setBindGroup(0,bindings.get(pipe));
                    }
                    const measure = cmd.beginComputePass();
                    use(measure,pipelines.measure);
                    measure.dispatchWorkgroups(1);
                    measure.end();
                    const target = view => ({view,loadOp:"clear",storeOp:"store",clearValue:[0,0,0,0]});
                    const splats = cmd.beginRenderPass({colorAttachments:[target(color),target(alpha)]});
                    use(splats,id === "koi" && mode !== "centers" ? pipelines.paint : pipelines.light);
                    splats.draw(6,row.count * (id === "portrait" ? 3 : 1));
                    splats.end();
                    const output = ctx.getCurrentTexture();
                    const final = cmd.beginRenderPass({colorAttachments:[target(output.createView())]});
                    use(final,pipelines.composite);
                    final.draw(3);
                    final.end();
                    // Snapshot a test frame before presentation discards its texture.
                    capture?.(device,cmd,output);
                    device.queue.submit([cmd.finish()]);
                    await device.queue.onSubmittedWorkDone();
                    if (error) throw error;
                } finally {
                    active = false;
                    if (closed) dispose();
                }
            },
        };
        return stage;
    } catch (err) {
        dispose();
        throw err;
    }
}
