import init, { ReelDecoder } from "./pkg/reel_wasm.js";
import { selectModels, pickModels, restoreModels, forgetModels } from "./model-files.js";
import { drawHead } from "./preview.js";
import { makeSceneView } from "./scene.js";
import { subjectBox } from "./box.js";
import { study } from "./study.js";

const el = id => document.getElementById(id);
const input = el("image").getContext("2d", { willReadFrequently: true });
const output = el("result").getContext("2d");
const sample = { name: "Point study · built-in sample", width: 720, height: 560, length: 2 };
let media = sample, models = [], guide = null, worker, reader, file, playing, lenses;
let previewBytes, previewIndex, renderScene;
const maps={mask:[],depth:[]};
const sceneMode=()=>el("mode").value==="scene";
const useSampleDepth=()=>media===sample && sceneMode() && el("depth-source").value==="sample";
const headMode=()=>["32","portrait"].includes(el("mode").value);
const focusMode=()=>headMode() ? "off" : el("focus").value;
const boxMode=()=>["box","track"].includes(focusMode());
const selected=name=>models.some(f=>f.name===name);
const faceSelected=()=>["params.onnx","landmarks.onnx","landmarks_fp16.onnx","face_detector.onnx","geometry.npz"].some(selected);
const hasLandmarks=()=>selected("landmarks.onnx") || selected("landmarks_fp16.onnx");
const edgeFiles=["vision_encoder.onnx","mask_decoder.onnx","memory_attention.onnx","memory_encoder.onnx","model.safetensors"];
const selection=subjectBox(el("selection"),el("bounds"),()=>{
    if(reader) configure();
    if(selection.read()) status("Subject box set on the first frame.");
    else status("Choose a box inside the source image.",true);
});
let current = 0, count = 24, fps = 12, start = 0, busy = false, view = "source";
let painting = Promise.resolve(), revision = 0;
const views = ["source","compare","fitted"];
const pickers = !!globalThis.showOpenFilePicker;
el("workers").value = Math.max(1, Math.min(6, Math.floor((navigator.hardwareConcurrency || 4)/2)));
el("folder").hidden = !globalThis.showDirectoryPicker;
el("remember").disabled = !pickers && !globalThis.showDirectoryPicker;
if (el("remember").disabled) el("remember").parentElement.hidden = true;

function status(message, error = false) {
    el("status").textContent = message;
    el("status").toggleAttribute("data-error", error);
}
function problem(error) {
    if (error?.name !== "AbortError") status(error?.message || String(error), true);
}
function overlay() {
    selection.display(boxMode() && !busy && !reader && !current && !playing, input.canvas.width,input.canvas.height);
}
function setView(next) {
    view = next;
    el("stage").dataset.view = next;
    el("turn").hidden = next === "source" || reader?.options()[0] !== 32;
    el("fill-row").hidden = !sceneMode() || el("turn").hidden;
    for (const name of views) el(name).setAttribute("aria-pressed", String(name === next));
}
for (const name of views) el(name).onclick = () => setView(name);

function pause() {
    if (playing) cancelAnimationFrame(playing);
    playing = null;
    overlay();
    el("play").title = "Play";
    el("play").setAttribute("aria-label", "Play");
    el("play").querySelector("path").setAttribute("d","M6 3l15 9-15 9z");
}

function controls() {
    el("inputs").disabled = busy;
    el("fit").textContent = worker ? "Cancel" : "Fit and encode";
    el("fit").disabled = busy && !worker;
    el("save").disabled = !file || busy;
    el("compare").disabled = el("fitted").disabled = !reader;
    for (const id of ["back","play","next","cursor"]) el(id).disabled = count < 2 || busy;
    el("progress").hidden = !worker;
    const head=headMode(), scene=sceneMode(), focus=focusMode();
    const depthFiles=scene && el("depth-source").value==="maps";
    const names=[];
    if(faceSelected()) names.push(selected("params.onnx") && hasLandmarks() ? "GNM Lite" : "GNM Lite (incomplete)");
    if(edgeFiles.some(selected)) names.push(edgeFiles.every(selected) ? "EdgeTAM" : "EdgeTAM (incomplete)");
    if(selected("model.onnx")) names.push("Depth Anything");
    el("model-name").textContent = models.length
        ? names.join(" + ") + " · " + models.length + (models.length === 1 ? " file" : " files")
        : "No model selected";
    el("provider-row").hidden = !models.length;
    el("face-row").hidden = head || !faceSelected();
    el("codec-note").hidden = !["ordered","webgpu"].includes(el("codec").value);
    el("clear").hidden = !guide;
    el("required").textContent = head || (scene && el("depth-source").value==="model") || focus==="track" ? "Required" : "Optional";
    el("guides").hidden=head;
    el("guide-label").textContent=scene ? "Depth required" : "Optional";
    el("depth-panel").hidden=!scene;
    el("depth-pick").hidden=!depthFiles;
    el("sample-depth").hidden=el("sample-depth").disabled=media!==sample;
    el("sample-note").hidden=!useSampleDepth();
    el("depth-model-note").hidden=el("depth-source").value!=="model";
    el("mask-pick").hidden=focus!=="maps";
    el("bounds-panel").hidden=!boxMode();
    el("order").hidden=!depthFiles && focus!=="maps";
    el("bounds-note").textContent=focus==="track" ?
        "Drag on the first frame or enter coordinates. EdgeTAM follows one subject." :
        "Drag on the first frame or enter coordinates. The box stays in place.";
    for(const key of ["depth","mask"]) {
        const files=maps[key];
        el("remove-"+key).hidden=!files.length;
        el(key+"-note").textContent=files.length ? (files.length===1 ? files[0].name : files.length+" files") :
            key==="depth" ? "16-bit grayscale PNG or .depth · positive mm" :
                "8-bit grayscale PNG or .mask · white protects detail";
    }
    overlay();
    el("shape-row").hidden = !head;
    el("shape-note").hidden = !head || el("shape").value !== "shot";
    el("fit-note").textContent = el("mode").value === "portrait" ?
        "Project visible detail onto one tracked head. Missed detections use a flat surface." :
        head ? "Track one face. Missed detections use a flat grid." :
        scene ? "Fit the whole visible surface, including people and background." :
        "Keep the whole image. Add face guidance for finer detail.";
    el("guide-note").textContent = guide?.name || (head ?
        "A matching 729-point .splat or timed .sreel track" : "Aligned .raw drawing or timed .sreel clip");
}

function reset() {
    pause();
    revision++;
    reader?.free();
    reader = file = lenses = previewBytes = previewIndex = null;
    renderScene = null;
    const scene=sceneMode();
    el("view-label").textContent=scene ? "Camera shift" : "View angle";
    el("yaw").min=scene ? -5 : -35;
    el("yaw").max=scene ? 5 : 35;
    el("yaw").step=scene ? .1 : 1;
    el("yaw").value=0;
    el("angle").value=scene ? "0%" : "0°";
    setView("source");
    el("stats").hidden = true;
    controls();
}

function wait(media, event) {
    return new Promise((resolve,reject) => {
        const done = e => {
            media.removeEventListener(event,done);
            media.removeEventListener("error",done);
            e.type === event ? resolve() : reject(new Error("Could not read this media format."));
        };
        media.addEventListener(event,done);
        media.addEventListener("error",done);
    });
}

async function load(file) {
    reset();
    busy = true;
    controls();
    status("Opening local file…");
    let next = sample, url;
    try {
        if (file?.type.startsWith("image/")) {
            const image = await createImageBitmap(file);
            next = { name:file.name, image, width:image.width, height:image.height, length:0 };
        } else if (file) {
            const video = document.createElement("video");
            video.muted = video.playsInline = true;
            url = URL.createObjectURL(file);
            const ready = wait(video, "loadeddata");
            video.src = url;
            await ready;
            if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error("Unknown video length.");
            next = { name:file.name, video, width:video.videoWidth, height:video.videoHeight,
                length:video.duration, url };
        }
        if (media.url) URL.revokeObjectURL(media.url);
        media.image?.close();
        media = next;
        if(media===sample) el("depth-source").value="sample";
        else if(el("depth-source").value==="sample") el("depth-source").value="maps";
        maps.depth = [];
        maps.mask = [];
        el("bounds").value="";
        el("demo").hidden = media === sample;
        el("filename").textContent = media.name;
        el("timing").hidden = !media.length;
        for (const id of ["start","duration","fps"]) el(id).disabled = !media.length;
        if (media.length && !el("fps").validity.valid) el("fps").value = 12;
        el("duration").value = media.length ? Math.min(10, media.length) : 1;
        el("start").value = 0;
        el("start").max = Math.max(0,media.length-.001);
        el("duration").max = media.length || 1;
        configure();
        status(media.length > 10 ? "First 10 seconds selected. Adjust the length for a longer clip." : "Ready to fit.");
    } catch (error) {
        if (url && media.url !== url) URL.revokeObjectURL(url);
        problem(error);
    } finally {
        busy = false;
        controls();
    }
}

// Draw only the decoded bytes, using the projection selected for this fit.
function preview(index) {
    if (index !== previewIndex) {
        previewBytes = reader.decode(index);
        previewIndex = index;
    }
    const bytes = previewBytes;
    const { width:w, height:h } = output.canvas;
    if (reader.options()[0] === 16) {
        const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const frame = output.createImageData(w,h);
        const pixels = new Uint32Array(frame.data.buffer);
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength/4);
        for (let p = 0; p < bytes.length; p += 16) {
            const side = bytes[p+8]/20;
            const x = d.getUint16(p,true)/16 - side/2, y = d.getUint16(p+2,true)/16 - side/2;
            const color = words[(p+12)/4];
            for (let j = y; j < Math.min(y+side,h); ++j) pixels.fill(color,j*w+x,j*w+Math.min(x+side,w));
        }
        output.putImageData(frame,0,0);
    } else {
        lenses ??= new Float32Array(reader.index().buffer);
        const lens = lenses.subarray(10*index+6, 10*index+10);
        if(sceneMode()) {
            renderScene ??= makeSceneView(input.canvas.width,input.canvas.height,w,h);
            const rgba=renderScene(bytes,lens,Number(el("yaw").value),el("fill").checked);
            output.putImageData(new ImageData(rgba,w,h),0,0);
        } else {
            drawHead(output, bytes, lens, input.canvas.width, input.canvas.height,
                Number(el("yaw").value)*Math.PI/180, el("mode").value === "portrait");
        }
    }
}

function rotate(angle) {
    el("yaw").value = angle;
    el("angle").value = angle+(sceneMode() ? "%" : "°");
    if (reader) preview(current);
}
el("yaw").oninput = event => rotate(event.target.value);
el("front").onclick = () => rotate(0);
el("fill").onchange = () => rotate(el("yaw").value);

async function draw(index) {
    const {width,height} = input.canvas;
    // Seek to the middle of each output interval. The exact timestamp at
    // zero may have no presented video frame yet, and frame edges can select
    // the preceding frame when rounded to a media time base.
    const first = start + index/fps;
    const last = Math.min(media.length, start + Number(el("duration").value), first + 1/fps);
    const t = media.video ? (first+last)/2 : first;
    if (media.video) {
        const v = media.video;
        if (v.currentTime !== t || v.seeking) {
            const ready = wait(v,"seeked");
            v.currentTime = t;
            await ready;
        }
        if (v !== media.video) return;
        if (v.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
            throw new Error("This video frame could not be decoded.");
        }
    }
    let depth;
    if (media === sample) depth=study(input,t/sample.length,!!worker && useSampleDepth());
    else {
        input.clearRect(0,0,width,height);
        input.drawImage(media.video ?? media.image,0,0,width,height);
    }
    if (reader) preview(index);
    el("time").value = `${index+1} / ${count}`;
    el("cursor").value = current = index;
    overlay();
    return depth;
}

function show(index) {
    const ticket = ++revision;
    const frame = painting.then(() => {
        if (ticket === revision) return draw(index);
    });
    painting = frame.catch(problem);
    return frame;
}
function configure() {
    reset();
    if (media.length && el("start").checkValidity()) {
        const available = Math.max(.001,media.length - Number(el("start").value));
        el("duration").max = available;
        if (Number(el("duration").value) > available) el("duration").value = available;
    }
    if (!el("settings").checkValidity()) return;
    start = Number(el("start").value);
    fps = media.length ? Number(el("fps").value) : 1;
    const seconds = Math.min(media.length-start, Number(el("duration").value));
    count = media.length ? Math.max(1, Math.ceil(seconds*fps - 1e-8)) : 1;
    const scale = Math.min(1, Number(el("maxside").value)/Math.max(media.width,media.height));
    const width = Math.max(1, Math.round(media.width*scale));
    const height = Math.max(1, Math.round(media.height*scale));
    input.canvas.width = width;
    input.canvas.height = height;
    const previewScale = el("mode").value !== "16" ? Math.min(1,1024/Math.max(width,height)) : 1;
    output.canvas.width = Math.max(1,Math.round(width*previewScale));
    output.canvas.height = Math.max(1,Math.round(height*previewScale));
    el("dimensions").value = `${width} × ${height} · ${count} ${count === 1 ? "frame" : "frames"}`;
    el("cursor").max = count-1;
    controls();
    show(0);
}
function step(i) { pause(); show((i+count)%count); }
el("back").onclick = () => step(current-1);
el("next").onclick = () => step(current+1);
el("cursor").oninput = e => step(Number(e.target.value));
el("play").onclick = () => {
    if (playing) return pause();
    el("play").title = "Pause";
    el("play").setAttribute("aria-label","Pause");
    el("play").querySelector("path").setAttribute("d","M6 3h4v18H6zM14 3h4v18h-4z");
    const from = performance.now(), first = current === count-1 ? 0 : current;
    const tick = async now => {
        const i = first + Math.floor(Math.max(0,now-from)*fps/1000);
        if (i >= count) { pause(); return show(count-1); }
        const ticket = playing;
        if (i !== current) await show(i).catch(pause);
        if (ticket === playing) playing = requestAnimationFrame(tick);
    };
    playing = requestAnimationFrame(tick);
};

function upload(button, field, accept) {
    el(button).onclick = () => el(field).click();
    el(field).onchange = async event => {
        const files = [...event.target.files];
        event.target.value = "";
        if (files.length) try { await accept(files); } catch (error) { problem(error); }
    };
}
el("draw-box").onclick=()=>{
    configure();
    el("workspace").scrollIntoView({block:"start"});
    status("Drag a rectangle around the subject on the first frame.");
};
upload("choose","media",([file]) => load(file));
el("demo").onclick = () => load();
upload("choose-guide","guide",([file]) => { guide = file; configure(); status("Reference selected."); });
el("clear").onclick = () => { guide = null; configure(); status("Reference removed."); };
for (const key of ["depth","mask"]) {
    upload("choose-"+key,key,files=>{
        maps[key]=files;
        configure();
        status("Selected "+files.length+" "+key+(files.length===1 ? " map." : " maps."));
    });
    el("remove-"+key).onclick=()=>{
        maps[key]=[];
        configure();
        status("Removed "+key+" maps.");
    };
}
for (const id of ["mode","codec","provider","fps","maxside","duration","start","shape","depth-source","face-enabled","focus"]) {
    el(id).onchange = () => {
        configure();
        status(boxMode() && !selection.read() ? "Draw a subject box on the first frame." : "Ready to fit.");
    };
}

async function setModels(selected, remembered) {
    if (!remembered && !el("forget").hidden) await forgetModels();
    models = selected;
    el("forget").hidden = !models.length;
    el("remember").checked = remembered;
    configure();
    status(remembered ? "Model locations saved in this browser." : "Selected models for this visit.");
}
async function chooseModels(directory) {
    try {
        const remember = el("remember").checked;
        await setModels(await pickModels({directory,remember}),remember);
    } catch (error) { problem(error); }
}
el("folder").onclick = () => chooseModels(true);
upload("files","models",async list => setModels(await selectModels(list),false));
if (pickers) el("files").onclick = () => {
    if (el("remember").checked) return chooseModels(false);
    el("models").click();
};
el("forget").onclick = async () => {
    try {
        await forgetModels();
        models = [];
        el("remember").checked = false;
        el("forget").hidden = true;
        configure();
        status("Model locations forgotten.");
    } catch (error) { problem(error); }
};
el("remember").onchange = async e => {
    try {
        if (!e.target.checked) {
            await forgetModels();
            status("File locations will no longer be remembered.");
        } else if (models.length) {
            status("Select the model files again to remember their locations.");
        }
    } catch (error) { problem(error); }
};

function stop() {
    worker?.terminate();
    worker = null;
    busy = false;
    controls();
}
function fail(error) {
    stop();
    problem(error);
}
el("settings").onsubmit = async event => {
    event.preventDefault();
    if (worker) {
        stop();
        status("Cancelled.");
        return;
    }
    configure();
    if (count > 1_000_000) return problem("Shorten the selection to one million frames or fewer.");
    const head=headMode(), scene=sceneMode(), focus=focusMode();
    const face = head || (faceSelected() && el("face-enabled").checked);
    if (face && (!selected("params.onnx") || !hasLandmarks())) {
        return problem("For face tracking, choose params.onnx and a landmarks model together.");
    }
    if (head && !selected("geometry.npz")) return problem("Include geometry.npz with the face models for a 3D head.");
    const maskFiles=focus==="maps" ? maps.mask : [];
    const depthFiles=scene && el("depth-source").value==="maps" ? maps.depth : [];
    if (focus==="maps" && !maskFiles.length) return problem("Choose detail masks.");
    if (scene && el("depth-source").value==="maps" && !depthFiles.length) return problem("Choose depth maps.");
    if (scene && !useSampleDepth() && !depthFiles.length && !selected("model.onnx")) return problem("Choose the Depth Anything V2 Small model.onnx file.");
    const box=boxMode() ? selection.read() : null;
    if (boxMode() && !box) return problem("Draw a box on the first frame or enter its bounds.");
    if (focus==="track" && !edgeFiles.every(selected)) return problem("Choose the five EdgeTAM files to follow a subject.");
    const files=face ? models : models.filter(f=>f.name!=="params.onnx");
    const options = {stride:el("mode").value === "16" ? 16 : 32, width:input.canvas.width, height:input.canvas.height,
        fpsNum:fps, fpsDen:1, group:12};
    const label = media === sample ? "point-study" : media.name.replace(/\.[^.]+$/,"");
    const shape = head ? el("shape").value : "frame";
    const then = performance.now();
    busy = true;
    try {
        worker = new Worker(new URL("./human-worker.js",import.meta.url), {type:"module"});
    } catch (error) {
        return fail(error);
    }
    const job = worker;
    controls();
    el("progress").removeAttribute("value");
    const module = init().catch(error => { if (job === worker) fail(error); });
    status(models.length ? "Opening local models…" : "Preparing workers…");
    job.onerror = e => { if (job === worker) fail(e.message || "Could not start the fitter."); };
    job.onmessage = async ({data}) => {
        if (job !== worker) return;
        try {
            if (data.error) throw new Error(data.error);
            if (data.packing) return status("Compressing fitted records…");
            if (data.sample != null) {
                const progress = (data.sample+1)/count;
                el("progress").value = shape === "shot" ? (Number(!data.analysis)+progress)/2 : progress;
                status(`${data.analysis ? "Tracking" : "Fitting"} frame ${data.sample+1} of ${count}…`);
                const depth=await show(data.sample);
                if (job !== worker) return;
                const image = input.getImageData(0,0,options.width,options.height);
                job.postMessage({image,depth},depth ? [image.data.buffer, depth.buffer] : [image.data.buffer]);
                return;
            }
            await module;
            if (job !== worker) return;
            reader = new ReelDecoder(data.bytes);
            file = {bytes:data.bytes,name:label+".sreel"};
            setView("compare");
            await show(0);
            if (job !== worker) return;
            stop();
            const duration = ((performance.now()-then)/1000).toFixed(2);
            let extra = files.some(f=>f.name==="params.onnx") ? ` · ${data.tracked}/${count} tracked` : "";
            if (data.refitted) extra += ` · ${data.refitted} pose refits`;
            if (data.lost) extra += ` · ${data.lost} empty subject masks`;
            if (data.fallback) extra += ` · ${data.fallback} flat grid frames`;
            status(`Ready in ${duration} s${extra}. Previewing decoded records.`);
            el("stats").hidden = false;
            el("stats").textContent = `${(data.raw/options.stride).toLocaleString()} splats · ${(data.bytes.length/1024).toFixed(1)} KiB · ${(data.raw/data.bytes.length).toFixed(2)}× compression`;
        } catch (error) { if (job === worker) fail(error); }
    };
    job.postMessage({options,count,files,reference:guide,texture:el("mode").value === "portrait",shape,
        scene,sampleDepth:useSampleDepth(),maskFiles,depthFiles,box,trackBox:focus==="track",
        codec:el("codec").value,
        workers:Math.min(count, Number(el("workers").value)), provider:el("provider").value});
};
el("save").onclick = () => {
    const url = URL.createObjectURL(new Blob([file.bytes], {type:"application/octet-stream"}));
    const link = document.createElement("a");
    link.download = file.name;
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url),60_000);
};
if (location.hash==="#scene") el("mode").value="scene";
configure();
restoreModels().then(saved => {
    if (models.length || busy || saved.status === "none" || saved.status === "unavailable") return;
    el("forget").hidden = false;
    if (saved.status === "ready") {
        models = saved.files;
        el("remember").checked = true;
        controls();
        status("Found remembered model files. They will load when you fit.");
    } else {
        status(saved.status === "permission" ? "Select the model folder again to renew read permission."
            : "A remembered model file is missing. Select the files again or choose Forget.");
    }
});
