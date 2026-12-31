import { openReel } from "./runtime/reel.js";
import { scenes } from "./scenes.js";
import { inspect } from "./inspect.js";

const $ = id => document.getElementById(id);
const all = query => document.querySelectorAll(query);
const pressed = (button, active) => button.setAttribute("aria-pressed", String(active));
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const turnBar = document.querySelector(".turn");
const compactPlayer = matchMedia("(max-width: 830px), (max-width: 990px) and (max-height: 500px)");
// Move the original controls so keyboard order follows the visible layout.
function placeTurnBar() {
    const focus = document.activeElement;
    if (compactPlayer.matches) $("theater").append(turnBar);
    else document.querySelector(".engine").before(turnBar);
    if (turnBar.contains(focus)) focus.focus({preventScroll:true});
}
compactPlayer.addEventListener("change", placeTurnBar);
placeTurnBar();
const cores = navigator.hardwareConcurrency || 2;
const surface = $("cpu").getContext("2d", {alpha: false});
const engine = $("engine");
const names = {
    moon: "Luminous jellyfish below a rippling surface",
    koi: "Three swimming koi among lily pads",
    portrait: "Three views of a single synthetic portrait",
};
const methods = {
    moon: { profile:"Ordered", section:"moon-tide",
        inputs:"Procedural 3D splats and a scripted camera. No video, images, models or guides." },
    koi: { profile:"Ordered", section:"koi-pond",
        inputs:"Procedural screen-space splats only. No video, images, camera, models or guides." },
    portrait: { profile:"Best", section:"portrait",
        inputs:"One synthetic video and GNM Lite. Depth from 729 tracked landmarks, head shape from the first frame. Default camera. No external mask, depth map or reference." },
};
const pad = n => String(n).padStart(2,"0");
function time(seconds) {
    const t = Math.floor(seconds * 100 + 1e-7);
    return `${pad(Math.floor(t/6000))}:${pad(Math.floor(t/100)%60)}.${pad(t%100)}`;
}
function scaledWidth(id) {
    const step = id === "portrait" ? 24 : 2;
    const w = $("stage").clientWidth * devicePixelRatio;
    return Math.min(scenes[id].width, Math.ceil(Math.max(480,w)/step) * step);
}
function message(text = "") {
    $("message").textContent = text;
    $("message").hidden = !text;
}

class Painter {
    worker = new Worker(new URL("./painter.js",import.meta.url), {type:"module"});
    run(input) {
        return new Promise((resolve,reject) => {
            this.worker.onmessage = ({data}) => {
                if (data.error) reject(new Error(data.error));
                else resolve(data);
            };
            this.worker.onerror = e => reject(new Error(e.message || "Renderer failed"));
            this.worker.postMessage(input,[input.records.buffer]);
        });
    }
    close() { this.worker.terminate(); }
}

let current, mode = "render", loop = true, inspecting = false;
// One muted thumbnail, independent of the splat renderer and playback clock.
// Keep the image visible until the first video frame can actually play.
let preview, selected;
function updatePreview() {
    if (!selected || reduced.matches || document.hidden || inspecting || !selected.visible) {
        preview?.pause();
        if (preview && reduced.matches) preview.hidden = true;
        return;
    }
    if (!preview) {
        const video = preview = document.createElement("video");
        video.muted = video.defaultMuted = video.loop = video.playsInline = true;
        video.hidden = true;
        video.setAttribute("aria-hidden","true");
        video.onplaying = () => { if (!video.paused) video.hidden = false; };
        video.onerror = () => { video.hidden = true; };
        video.src = selected.button.dataset.preview;
        selected.button.append(video);
    }
    preview.play().catch(() => {}); // Autoplay blocked. Leave the poster in place.
}
const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
        if (entry.target !== selected?.button) continue;
        selected.visible = entry.isIntersecting;
        updatePreview();
    }
});
function selectPreview(button) {
    if (selected?.button === button) return;
    observer.disconnect();
    if (preview) {
        preview.pause();
        preview.removeAttribute("src");
        preview.load();
        preview.remove();
        preview = null;
    }
    selected = {button, visible:false};
    observer.observe(button);
}
reduced.addEventListener("change",updatePreview);
document.addEventListener("visibilitychange",updatePreview);

let scheduled = false;
function schedule() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => {
        scheduled = false;
        if (current?.clip) current.update();
    });
}

class Player {
    at = 0;
    turn = 0;
    displayed = -1;
    shown = -1;
    playing = false;
    auto = false;
    revision = 0;
    pending = new Map();
    ready = new Map();
    painters = [];
    abort = new AbortController();
    point = { index: 0, panel: 1 };
    constructor(id) { this.id = id; }

    async open(bytes, options) {
        const workerCount = cores >= 6 ? 2 : 1;
        const clip = await openReel(bytes, { workers: workerCount });
        if (current !== this) { clip.close(); return; }
        this.bytes = bytes;
        let width = scaledWidth(this.id);
        // Use the real stage as the capability check. A CPU selection or
        // fallback skips WebGPU on later scene changes.
        if (engine.value !== "cpu") {
            try {
                const { createStage } = await import("./device.js");
                if (current !== this) { clip.close(); return; }
                // A previous scene may still be draining its submission queue.
                // Give the new device its own context, even on a rapid switch.
                const next = $("gpu").cloneNode(false);
                this.gpu = await createStage(next, bytes, clip, this.id, scenes[this.id].width);
                width = scenes[this.id].width;
                if (current === this) $("gpu").replaceWith(next);
            } catch (error) {
                if (current === this) fallback(error);
            }
        }
        if (current !== this) { clip.close(); this.gpu?.close(); return; }
        this.clip = clip;
        this.width = width;
        if (!this.gpu) {
            $("cpu").width = width;
            $("cpu").height = width/2;
            this.painters = Array.from({length:workerCount}, () => new Painter());
        }
        let raw = 0;
        for (let i=0; i<clip.length; ++i) raw += clip.entry(i).count * clip.options.stride;
        this.start = clip.entry(0).frame;
        const last = clip.entry(clip.length - 1);
        this.ticks = last.frame + last.hold - this.start;
        this.rate = clip.options.fpsNum/clip.options.fpsDen;
        this.at = Math.min(this.ticks-1, options.at || 0);
        this.turn = options.turn || 0;
        if (options.point) this.point = options.point;
        this.play(false);
        this.auto = options.auto && !document.hidden;
        $("seek").max = this.ticks-1;
        $("end").textContent = time(this.ticks/this.rate);
        $("frames").textContent = clip.length;
        $("size").textContent = (bytes.byteLength / 1e6).toFixed(2) + " MB";
        $("ratio").textContent = (raw / bytes.byteLength).toFixed(2) + "×";
        $("stride").textContent = clip.options.stride;
        $("caption").textContent = `${scenes[this.id].name} · ${clip.options.width} × ${clip.options.height} · ${this.rate} fps · ${methods[this.id].profile} compression`;
        $("controls").disabled = $("inspect-tab").disabled = engine.disabled = false;
        const limit = scenes[this.id].turn;
        $("yaw").min = -limit;
        $("yaw").max = limit;
        $("yaw").value = this.turn;
        $("yaw").disabled = !limit;
        $("stage").classList.toggle("turnable",!!limit);
        this.updateTurn();
        this.position();
        schedule();
    }

    close() {
        this.abort.abort();
        this.clip?.close();
        for (const painter of this.painters) painter.close();
        this.gpu?.close();
        this.ready.clear();
    }

    invalidate() {
        ++this.revision;
        this.ready.clear();
        this.shown = -1;
        this.records = undefined;
        $("marker").hidden = true;
        $("index").disabled = $("save").disabled = true;
        schedule();
    }

    play(running) {
        this.auto = false;
        if (running && this.at % this.ticks >= this.ticks-1 && !this.playing) this.seek(0);
        this.playing = running;
        this.base = this.at;
        this.epoch = performance.now();
        const label = running ? "Pause" : "Play";
        $("play").title = label + " (Space)";
        $("play").setAttribute("aria-label", label);
        $("play").querySelector("use").setAttribute("href", running ? "#pause-icon" : "#play-icon");
        schedule();
    }

    seek(tick) {
        this.play(false);
        this.at = Math.min(this.ticks-1,Math.max(0,tick));
        this.position();
        this.invalidate();
    }

    freezeDrawing() {
        this.play(false);
        // Slow painters can lag the playback clock by a drawing or two.
        // Keep the exact frame the visitor clicked on the screen.
        if (this.displayed < 0 || !this.records) return;
        this.at = this.clip.entry(this.displayed).frame - this.start;
        this.shown = this.displayed;
        ++this.revision;
        this.ready.clear();
        this.position();
    }

    position() {
        const tick = this.at % this.ticks;
        const seek = $("seek");
        seek.value = tick;
        seek.style.setProperty("--progress", 100 * tick / Math.max(1,this.ticks-1) + "%");
        $("at").textContent = time(tick/this.rate);
        const row = this.clip.find(this.start + tick);
        $("frame").textContent = row+1;
        seek.setAttribute("aria-valuetext", `Frame ${row+1} of ${this.clip.length}, ${time(tick/this.rate)}`);
        return row;
    }

    step(dir) {
        const row = this.clip.find(this.start + this.at % this.ticks);
        const next = Math.min(this.clip.length-1, Math.max(0,row+dir));
        this.seek(this.clip.entry(next).frame - this.start);
    }

    updateTurn() {
        this.turn = Number($("yaw").value);
        $("degrees").value = this.turn + "°";
        $("reset").disabled = this.turn === 0;
        this.invalidate();
    }

    update() {
        if (this.failed) return;
        if (this.playing) {
            const elapsed = (performance.now() - this.epoch) / 1000;
            this.at = this.base + Math.floor(elapsed * this.rate * Number($("speed").value));
            if (!loop && this.at >= this.ticks) {
                this.at = this.ticks - 1;
                this.play(false);
            }
        }
        // Keep a monotonic sequence across loop boundaries. A slow worker
        // can miss a deadline without presenting frames out of order.
        const i = this.position();
        const wanted = Math.floor(this.at / this.ticks) * this.clip.length + i;
        let best = this.shown;
        for (const seq of this.ready.keys()) if (seq <= wanted && seq > best) best = seq;
        if (best !== this.shown) this.present(best, this.ready.get(best));
        for (const seq of this.ready.keys()) if (seq <= this.shown) this.ready.delete(seq);
        const ahead = this.playing && !this.gpu ? this.painters.length : 0;
        for (let seq = wanted; seq <= wanted+ahead; ++seq) {
            if (!loop && seq >= this.clip.length) break;
            if (seq <= this.shown || this.ready.has(seq) || this.pending.has(seq)) continue;
            const worker = this.gpu || this.painters.find(p => !p.busy);
            if (!worker || worker.busy) break;
            this.request(worker,seq);
        }
        if (this.playing) schedule();
    }

    async request(worker,seq) {
        const revision = this.revision;
        const valid = () => this === current && revision === this.revision;
        this.pending.set(seq,revision);
        worker.busy = true;
        try {
            const i = seq % this.clip.length;
            const lens = this.clip.entry(i).lens;
            let result;
            if (this.gpu) {
                const records = inspecting ? await this.clip.decode(i) : null;
                if (!valid()) return;
                await this.gpu.draw(i,mode,this.turn,valid);
                result = {records};
            } else {
                const records = await this.clip.decode(i);
                if (!valid()) return;
                result = await worker.run({id:this.id, width:this.width, records, lens, mode,
                    turn:this.turn, options:this.clip.options, inspect:inspecting});
            }
            if (valid() && seq > this.shown) this.ready.set(seq,result);
        } catch (error) {
            if (!valid()) return;
            if (this.gpu) {
                fallback(error);
                switchRenderer();
            } else {
                this.play(false);
                this.failed = true;
                $("busy").hidden = true;
                $("controls").disabled = true;
                message(error.message + " — choose a scene to retry, or open the MP4.");
            }
        } finally {
            worker.busy = false;
            this.pending.delete(seq);
            schedule();
        }
    }

    present(seq,{rgba,records}) {
        // Resolve Auto only after a successful first draw.
        if (!engine.value) engine.value = this.gpu ? "gpu" : "cpu";
        this.shown = seq;
        this.displayed = seq % this.clip.length;
        if (rgba) surface.putImageData(new ImageData(rgba,this.width,this.width/2),0,0);
        $("poster").hidden = $("busy").hidden = true;
        $("gpu").hidden = !this.gpu;
        $("cpu").hidden = !!this.gpu;
        $("count").textContent = this.clip.entry(this.displayed).count.toLocaleString("en-US");
        this.records = records;
        if (inspecting && records) this.select();
        if (this.auto) this.play(true);
    }

    select(click) {
        if (!this.records || !inspecting) return;
        this.point = inspect(this.id,this.clip.options,this.clip.entry(this.displayed),
            this.records,this.turn,this.point.panel,this.point.index,click);
        $("index").disabled = $("save").disabled = false;
    }
}

function explain() {
    const id = current.id;
    $("detail").textContent = mode === "depth" ? "Depth in the source view. Warm colors are near, blue is far."
        : mode === "centers" ? "Each dot marks one stored center in its recorded color."
        : id === "portrait" ? "Three angles of one fitted drawing from a synthetic video."
        : id === "koi" ? "Koi pond has a fixed viewpoint. Screen-space splats blend in file order."
        : "Drag the jellyfish to change perspective and see parallax as it moves.";
}

function fallback(error) {
    // A missing adapter on first visit is a normal CPU start.
    if (engine.value === "gpu") message(`Switched to CPU. WebGPU failed. ${error.message}`);
    engine.value = "cpu";
}

async function load(id, options = {}) {
    press = undefined;
    current?.close();
    const player = current = new Player(id);
    const source = "./assets/" + id;
    if (!options.keepMessage) message();
    for (const button of all(".scenes button")) {
        pressed(button,button.dataset.id === id);
        if (button.dataset.id === id) selectPreview(button);
    }
    $("controls").disabled = $("inspect-tab").disabled = engine.disabled = true;
    $("yaw").disabled = $("reset").disabled = $("index").disabled = $("save").disabled = true;
    turnBar.hidden = !scenes[id].turn;
    $("poster").src = source + ".webp";
    $("poster").alt = names[id];
    $("file").href = source + ".sreel";
    $("video").href = source + ".mp4";
    $("busy-label").textContent = "Opening " + scenes[id].name + "…";
    $("caption").textContent = scenes[id].name;
    $("inputs").textContent = methods[id].inputs;
    $("recipe").hash = methods[id].section;
    $("poster").hidden = $("busy").hidden = false;
    $("cpu").hidden = $("gpu").hidden = $("marker").hidden = true;
    $("cpu").setAttribute("aria-label",names[id]);
    $("gpu").setAttribute("aria-label",names[id]);
    for (const field of ["size","count","ratio","stride"]) $(field).textContent = "—";
    document.title = scenes[id].name + " · SplatReel";
    explain();
    try {
        let bytes = options.bytes;
        if (!bytes) {
            const response = await fetch(source + ".sreel",{signal:player.abort.signal});
            if (!response.ok) throw new Error(`Scene download returned HTTP ${response.status}`);
            bytes = new Uint8Array(await response.arrayBuffer());
        }
        if (player === current) await player.open(bytes,options);
    } catch (error) {
        if (player !== current) return;
        player.close();
        $("busy").hidden = true;
        message(error.message + " — choose a scene to retry, or open the MP4.");
    }
}

function switchRenderer() {
    const p = current;
    if (!p.clip) return;
    const auto = p.playing || p.auto;
    p.play(false);
    load(p.id,{at:p.at % p.ticks,turn:p.turn,auto,keepMessage:true,bytes:p.bytes,point:p.point});
}

function changeTab(inData) {
    if (inspecting === inData || (inData && !current?.clip)) return;
    inspecting = inData;
    pressed($("player-tab"),!inspecting);
    pressed($("inspect-tab"),inspecting);
    $("stage").classList.toggle("inspect",inspecting);
    $("library").hidden = inspecting;
    $("inspector").hidden = !inspecting;
    updatePreview();
    if (inspecting) {
        current.play(false);
        current.point = {index: Math.floor(current.clip.entry(Math.max(current.displayed,0)).count/2), panel:1};
    }
    current.invalidate();
}

$("player-tab").onclick = () => changeTab(false);
$("inspect-tab").onclick = () => changeTab(true);
$("index").onchange = () => {
    if (!current.records) return;
    current.freezeDrawing();
    const n = current.clip.entry(current.displayed).count;
    current.point.index = Math.max(0,Math.min(n-1,Math.round(Number($("index").value))-1));
    $("index").value = current.point.index + 1;
    current.select();
};
$("save").onclick = () => {
    if (!current.records) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([current.records],{type:"application/octet-stream"}));
    const ext = current.clip.options.stride === 32 ? "splat" : "raw";
    link.download = `${current.id}-${String(current.displayed).padStart(4,"0")}.${ext}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href),1000);
};
engine.onchange = () => { message(); switchRenderer(); };
if (!navigator.gpu) {
    engine.value = "cpu";
    const option = engine.querySelector('[value="gpu"]');
    option.disabled = true;
    option.text = "WebGPU unavailable";
}
$("play").onclick = () => current.play(!current.playing);
$("next").onclick = () => current.step(1);
$("previous").onclick = () => current.step(-1);
$("seek").oninput = event => current.seek(Number(event.target.value));
$("loop").onclick = () => {
    pressed($("loop"),loop = !loop);
    if (!loop && current.at >= current.ticks) {
        const resume = current.playing;
        current.seek(current.at % current.ticks);
        if (resume) current.play(true);
    }
};
$("speed").onchange = () => { if (current.playing) current.play(true); };
$("yaw").oninput = () => current.updateTurn();
$("reset").onclick = () => { $("yaw").value = 0; current.updateTurn(); };
for (const button of all(".modes button")) {
    button.onclick = () => {
        if (mode === button.dataset.mode) return;
        mode = button.dataset.mode;
        for (const b of all(".modes button")) pressed(b,b === button);
        explain();
        current.invalidate();
    };
}

let press;
const stage = $("stage");
stage.onpointerdown = e => {
    if (!current.clip || current.failed || !e.isPrimary || e.button !== 0) return;
    press = {x:e.clientX, y:e.clientY, turn:current.turn, drag:false};
    stage.setPointerCapture(e.pointerId);
};
stage.onpointermove = e => {
    if (!press || !e.isPrimary) return;
    const dx = e.clientX - press.x;
    if (Math.abs(dx) > 4) press.drag = true;
    if (press.drag && !inspecting && scenes[current.id].turn) {
        $("yaw").value = press.turn + dx/stage.clientWidth * 110;
        if (current.turn !== Number($("yaw").value)) current.updateTurn();
    }
};
stage.onpointerup = e => {
    if (!press || !e.isPrimary) return;
    if (!press.drag && Math.abs(e.clientY-press.y) <= 5) {
        if (inspecting) {
            current.freezeDrawing();
            const r = stage.getBoundingClientRect();
            current.select({x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height});
        } else current.play(!current.playing);
    }
    press = undefined;
};
stage.onlostpointercapture = () => { press = undefined; };
$("fullscreen").hidden = !document.fullscreenEnabled;
$("fullscreen").onclick = async () => {
    try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await $("theater").requestFullscreen();
    } catch (error) {
        message("Full screen is unavailable in this browser.");
    }
};
document.addEventListener("fullscreenchange", () => {
    const active = !!document.fullscreenElement;
    const button = $("fullscreen");
    button.title = active ? "Exit full screen (F)" : "Full screen (F)";
    button.setAttribute("aria-label",active ? "Exit full screen" : "Full screen");
    button.querySelector("use").setAttribute("href",active ? "#collapse" : "#expand");
});
new ResizeObserver(() => {
    if (!current?.clip || current.gpu) return;
    const width = scaledWidth(current.id);
    if (current.width !== width) {
        current.width = $("cpu").width = width;
        $("cpu").height = width/2;
        current.invalidate();
    }
}).observe(stage);
document.addEventListener("keydown", e => {
    if (!current?.clip || current.failed || e.ctrlKey || e.metaKey || e.altKey ||
        e.target.closest("input,select,textarea,a,[contenteditable]")) return;
    if (e.code === "Space" && !e.target.closest("button")) current.play(!current.playing);
    else if (e.key === "ArrowLeft") current.step(-1);
    else if (e.key === "ArrowRight") current.step(1);
    else if (e.key === "Home") current.seek(0);
    else if (e.key === "End") current.seek(current.ticks-1);
    else if (e.key.toLowerCase() === "f" && !$("fullscreen").hidden) $("fullscreen").click();
    else return;
    e.preventDefault();
});
document.addEventListener("visibilitychange",() => {
    if (document.hidden && current?.clip) current.play(false);
});
function fromHash() {
    changeTab(false);
    const id = location.hash.slice(1);
    load(Object.hasOwn(scenes,id) ? id : "moon", {auto:!reduced.matches});
}
for (const b of all(".scenes button")) {
    b.onclick = () => {
        if (location.hash === "#" + b.dataset.id) fromHash();
        else location.hash = b.dataset.id;
    };
}
window.addEventListener("hashchange",fromHash);
fromHash();
