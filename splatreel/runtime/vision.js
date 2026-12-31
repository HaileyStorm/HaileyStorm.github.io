// Optional local guide models. A single fitting worker owns the sessions
// and bounded tracking history. No frames or weights leave the browser.
import { modelBytes } from "./model-files.js";

const mean = [.485, .456, .406], deviation = [.229,.224,.225];
const norms = mean.map((x,c) => Float32Array.from({length:256},(_,i) => (i/255-x)/deviation[c]));

function axis(input, output) {
    const a = new Int32Array(output), b = new Int32Array(output), f = new Float32Array(output);
    for (let i=0;i<output;++i) {
        const t = Math.max(0,(i+.5)*input/output-.5);
        a[i] = t;
        b[i] = Math.min(a[i]+1,input-1);
        f[i] = t-a[i];
    }
    return {a,b,f};
}

// Sample pixel centers, replicate the border and write normalized NCHW.
function pixels({width,height,data}, w,h) {
    const u=axis(width,w), v=axis(height,h), area=w*h;
    const out = new Float32Array(3*area);
    for (let y=0,i=0;y<h;++y) {
        const row=v.a[y]*width, next=v.b[y]*width, dy=v.f[y];
        for (let x=0;x<w;++x,++i) {
            const a=(row+u.a[x])*4, b=(row+u.b[x])*4, c=(next+u.a[x])*4, d=(next+u.b[x])*4;
            const dx=u.f[x];
            for(let k=0;k<3;++k) {
                const top = data[a+k]+(data[b+k]-data[a+k])*dx;
                const bottom = data[c+k]+(data[d+k]-data[c+k])*dx;
                out[k*area+i] = norms[k][Math.round(top+(bottom-top)*dy)];
            }
        }
    }
    return out;
}

function plane(data,w,h,width,height) {
    const u=axis(w,width), v=axis(h,height), out=new Float32Array(width*height);
    for(let y=0,i=0;y<height;++y) {
        const row=v.a[y]*w, next=v.b[y]*w, dy=v.f[y];
        for(let x=0;x<width;++x,++i) {
            const a=u.a[x], b=u.b[x], dx=u.f[x];
            const top=data[row+a]+(data[row+b]-data[row+a])*dx;
            const bottom=data[next+a]+(data[next+b]-data[next+a])*dx;
            out[i]=top+(bottom-top)*dy;
        }
    }
    return out;
}

function margin(logits,w,h) {
    // Three extra pixels around the predicted silhouette keep fine edges
    // and semitransparent features from falling outside the high-detail area.
    const rows = new Uint8Array(w*h), out = new Uint8Array(w*h);
    for(let y=0,i=0;y<h;++y) {
        for(let x=0;x<w;++x,++i) {
            if(logits[i]>0) rows.fill(255,i-Math.min(3,x),i+Math.min(4,w-x));
        }
    }
    for(let y=0;y<h;++y) {
        for(let j=Math.max(0,y-3);j<=Math.min(h-1,y+3);++j) {
            for(let a=y*w,b=j*w,x=0;x<w;++x) out[a+x]|=rows[b+x];
        }
    }
    return out;
}

function embeddings(data) {
    // modelBytes has already verified this exact checkpoint. Only the
    // no-memory and temporal vectors live outside the four ONNX graphs.
    const offset = Number(new DataView(data.buffer).getBigUint64(0,true))+8;
    const header = JSON.parse(new TextDecoder().decode(data.subarray(8,offset)));
    function floats(name) {
        const [a,b] = header[name].data_offsets;
        return new Float32Array(data.buffer.slice(offset+a,offset+b));
    }
    return { empty:floats("no_memory_embedding"), temporal:floats("memory_temporal_positional_encoding") };
}

function transpose(input, rows, cols) {
    const output = new Float32Array(input.length);
    for(let j=0;j<cols;j+=32) {
        for(let i=0;i<rows;++i) {
            for(let k=j;k<j+32;++k) output[k*rows+i]=input[i*cols+k];
        }
    }
    return output;
}

// Include the original prompt first, the last six spatial blocks oldest
// first and up to fifteen object pointers newest first.
function bankInputs(tensor, anchor, history, temporal) {
    const n = Math.min(6,history.length), block = 512*64;
    const memory = new Float32Array((1+n)*block);
    const positions = new Float32Array(memory.length);
    const pointers = new Float32Array((1+history.length)*256);
    for(let i=0;i<=n;++i) {
        const entry = i ? history[history.length-n+i-1] : anchor;
        const slot = (i ? n-i : 6)*64;
        memory.set(entry.mem,i*block);
        for(let k=0;k<block;++k) positions[i*block+k]=entry.pos[k]+temporal[slot+(k&63)];
    }
    pointers.set(anchor.ptr);
    for(let i=0;i<history.length;++i) pointers.set(history[history.length-1-i].ptr,(i+1)*256);
    const tokens = data => tensor(data,[data.length/64,1,64]);
    return {
        spatial_memory:tokens(memory),
        spatial_memory_position_embeddings:tokens(positions),
        pointer_memory:tokens(pointers),
        pointer_memory_position_embeddings:tokens(new Float32Array(pointers.length)),
    };
}

// See human/guides.py for the same inverse-depth mapping. The scale is
// virtual. A separate calibrated map bypasses this entire stage.
function relief(z, image, previous) {
    const {width,height,data} = image;
    const step=Math.max(1,Math.floor(Math.sqrt(z.length/24000)));
    const sample=new Float32Array(Math.ceil(width/step)*Math.ceil(height/step));
    for(let y=0,i=0;y<height;y+=step) for(let x=0;x<width;x+=step) sample[i++]=z[y*width+x];
    sample.sort();
    const lo=sample[Math.round(.01*(sample.length-1))];
    const span=Math.max(1e-5,sample[Math.round(.99*(sample.length-1))]-lo);
    const maps=new Uint16Array(z.length);
    for(let i=0;i<z.length;++i) {
        let d=1200/(1+.5*Math.min(1,Math.max(0,(z[i]-lo)/span)));
        if(!Number.isFinite(d)) throw new Error("Invalid depth model result.");
        if(previous) {
            const p=i*4, c=previous.data;
            const motion=Math.max(Math.abs(data[p]-c[p]),Math.abs(data[p+1]-c[p+1]),Math.abs(data[p+2]-c[p+2]));
            const delta=previous.z[i]-d;
            d+=delta*.8*Math.max(0,1-motion/20)*Math.max(0,1-Math.abs(delta)*.03);
        }
        z[i]=d;
        maps[i]=Math.round(d);
    }
    return maps;
}

export async function openVision(ort, files, {provider="wasm", tracking, depth, resident=true}) {
    const sessions=[];
    const gpu = provider === "webgpu";
    async function bytes(name) {
        const file = files.find(f=>f.name===name);
        if(!file) throw new Error("Missing local model file " + name);
        return modelBytes(file);
    }
    async function open(name, keep=[]) {
        const options = {executionProviders:gpu ? ["webgpu","wasm"] : ["wasm"]};
        if(gpu && resident && keep.length) options.preferredOutputLocation =
            Object.fromEntries(keep.map(key=>[key,"gpu-buffer"]));
        const session=await ort.InferenceSession.create(await bytes(name), options);
        sessions.push(session);
        return session;
    }
    async function close() {
        for(const session of sessions.splice(0)) await session.release();
    }
    let vision, attention, decoder, encoder, depthNet, vectors;
    try {
        if(tracking) {
            vectors = embeddings(await bytes("model.safetensors"));
            vision=await open("vision_encoder.onnx",["feats0","feats1"]);
            attention=await open("memory_attention.onnx");
            decoder=await open("mask_decoder.onnx",["high_res_masks"]);
            encoder=await open("memory_encoder.onnx");
        }
        if(depth) depthNet=await open("model.onnx");
    } catch(error) {
        await close();
        throw error;
    }
    let anchor, position, previous;
    const history=[];
    const tensor=(data,dims)=>new ort.Tensor("float32",data,dims);

    async function mask(image,box) {
        const {width,height} = image;
        const live=[];
        async function run(net, input, names) {
            const result=await net.run(input,names);
            live.push(...Object.values(result));
            return result;
        }
        try {
            if(!box && !anchor) throw new Error("Draw a box on the first frame for EdgeTAM.");
            const keys=["feats0","feats1","feats2"];
            if(box) keys.push("pos2");
            const feat=await run(vision,{pixel_values:tensor(pixels(image,1024,1024),[1,3,1024,1024])},keys);
            const base=feat.feats2.data;
            let points, labels, adjusted;
            if(box) {
                position=transpose(feat.pos2.data,256,4096);
                adjusted=base.slice();
                for(let i=0;i<base.length;++i) adjusted[i]+=vectors.empty[i>>12];
                labels=Int32Array.of(2,3);
                points=Float32Array.from(box,(v,i)=>v*1024/(i%2?height:width));
            } else {
                const att=await run(attention,{
                    current_vision_features:tensor(transpose(base,256,4096),[4096,1,256]),
                    current_vision_position_embeddings:tensor(position,[4096,1,256]),
                    ...bankInputs(tensor,anchor,history,vectors.temporal),
                },["conditioned_features"]);
                adjusted=transpose(att.conditioned_features.data,4096,256);
                labels=Int32Array.of(-1);
                points=new Float32Array(2);
            }
            const result=await run(decoder,{
                feats0:feat.feats0,feats1:feat.feats1,feats2:tensor(adjusted,[1,256,64,64]),
                input_points:tensor(points,[1,1,labels.length,2]),
                input_labels:new ort.Tensor("int32",labels,[1,1,labels.length]),
            },["pred_masks","high_res_masks","object_pointer"]);
            const encoded=await run(encoder,{
                vision_features:feat.feats2,pred_masks_high_res:result.high_res_masks,
                is_mask_from_pts:new ort.Tensor("bool",Uint8Array.of(+!!box),[1]),
            },["memory_tokens","memory_pos_enc"]);
            const entry={ptr:result.object_pointer.data.slice(),mem:encoded.memory_tokens.data.slice(),
                pos:encoded.memory_pos_enc.data.slice()};
            if(box) {
                anchor=entry;
                history.length=0;
            } else {
                history.push(entry);
                if(history.length>15) history.shift();
            }
            return margin(plane(result.pred_masks.data,256,256,width,height),width,height);
        } finally {
            for(const t of live) t.dispose();
        }
    }

    async function estimate(image) {
        const {width,height}=image;
        const scale=Math.min(518/Math.min(width,height),1288/Math.max(width,height));
        const round=x=>Math.max(1,Math.round(x*scale/14))*14;
        const w=round(width), h=round(height);
        const input=tensor(pixels(image,w,h),[1,3,h,w]);
        const {predicted_depth:result}=await depthNet.run({pixel_values:input});
        try {
            const z=plane(result.data,w,h,width,height);
            const values=relief(z,image,previous);
            previous={z,data:image.data};
            return values;
        } finally {
            result.dispose();
        }
    }
    return {mask,estimate,close};
}
