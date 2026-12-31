// Local model selection. Only read the named assets at the top level.
// LFS sizes and SHA-256 from sayakaaiart/gnm-v4-lite revision
// 5c626890145ff9773ec131a3516e336d206893e8. No weights are bundled or fetched.
const assets = new Map([
    ["params.onnx", [1867024, "1dca10306ceaa735d35021d4daf83c489de61b807ad4241f382cd03228ae3974"]],
    ["landmarks.onnx", [33320555, "cd429a8016e008242ea60a820e5a95250849c52b07549750023b8be096c42e2e"]],
    ["landmarks_fp16.onnx", [17140706, "452d1c9dfd65ab9df6f4da28cd720be815578648e1d6a02b74b89388b335227e"]],
    ["face_detector.onnx", [232589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"]],
    ["geometry.npz", [2477974, "8ff5249bfb3dd252c184bc0851b8b6934c52ab73d478a224d3803f51a120e849"]],
    // EdgeTAM video and Depth Anything V2 Small. Pinned exports in docs/guides.md.
    ["mask_decoder.onnx", [17800677, "ee24ee1cae6ecc71889912c1893e08b09f645bb63875108ccd180f7218a3647d"]],
    ["memory_attention.onnx", [20914958, "6477d775639905945949508c08a2c652d01e5933c0eb00a02225ae5f6aa1602c"]],
    ["memory_encoder.onnx", [6692568, "035b30f8fb1f7c99211ada6eb9d72f0819de819ef94310b14e8147dc97f120ec"]],
    ["vision_encoder.onnx", [19826101, "57fe1a2b3d500813fe4987c4209b856920f187ab0b7723d81586b607ea2cffc1"]],
    ["model.safetensors", [55912824, "8858f8e4757b0b96dab8763f296ecffd845efbbbf698f64163cfa20a63d5fff4"]],
    ["model.onnx", [99060839, "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"]],
]);

function selection(input) {
    const list = input?.name ? [input] : input;
    if (!Number.isInteger(list?.length) || list.length < 1 || list.length > 64) {
        throw new Error("Select local model files");
    }
    const selected = new Map();
    for (const item of list) {
        if (!assets.has(item.name)) continue;
        if (selected.has(item.name)) throw new Error(`Duplicate ${item.name}`);
        selected.set(item.name, item);
    }
    if (!selected.size) throw new Error("Select supported local model files");
    return [...selected.values()];
}

function checkFile(file) {
    if (!(file instanceof File) || file.size !== assets.get(file.name)?.[0]) {
        throw new RangeError(`Wrong model file size for ${file.name}`);
    }
    return file;
}

// Read only the requested variant. Validate immutable File snapshots before
// passing bytes to the runtime, including on every subsequent visit.
export async function modelBytes(file) {
    checkFile(file);
    const bytes = new Uint8Array(await file.arrayBuffer());
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    const hex = Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, "0")).join("");
    if (hex !== assets.get(file.name)[1]) throw new Error(`Wrong model checksum for ${file.name}`);
    return bytes;
}

async function access(mode, operation) {
    const db = await new Promise((resolve, reject) => {
        const req = indexedDB.open("SplatReel-models", 1);
        req.onupgradeneeded = () => req.result.createObjectStore("local");
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
    });
    try {
        return await new Promise((resolve, reject) => {
            const tx = db.transaction("local", mode);
            tx.onabort = () => reject(tx.error);
            const request = operation(tx.objectStore("local"));
            tx.oncomplete = () => resolve(request.result);
        });
    } finally {
        db.close();
    }
}

// Also accepts an existing directory handle or file handles from a drop.
// Store only the selected file handles, never a directory or weight bytes.
export async function selectModels(source, { remember = false } = {}) {
    if (source?.kind === "directory") {
        const handles = [];
        for (const name of assets.keys()) {
            try {
                handles.push(await source.getFileHandle(name));
            } catch (error) {
                if (error.name !== "NotFoundError") throw error;
            }
        }
        source = handles;
    }
    const selected = selection(source);
    const files = await Promise.all(selected.map(async f => checkFile(f.kind === "file" ? await f.getFile() : f)));
    if (remember) {
        if (!globalThis.FileSystemFileHandle || selected.some(f => !(f instanceof FileSystemFileHandle))) {
            throw new Error("Remembering a model requires file handles from the system picker");
        }
        await access("readwrite", store => store.put(selected, "handles"));
    }
    return files;
}

// Invoke directly from a user gesture. An ordinary <input multiple> can
// supply its FileList to openGnm when these optional pickers are unavailable.
export async function pickModels({ directory = true, remember = false } = {}) {
    if (!(directory ? globalThis.showDirectoryPicker : globalThis.showOpenFilePicker)) {
        throw new DOMException("Use a regular multi-file input for models", "NotSupportedError");
    }
    const handles = directory
        ? await globalThis.showDirectoryPicker({ mode: "read" })
        : await globalThis.showOpenFilePicker({
            multiple: true,
            types: [{ description: "Local fitting models", accept: { "application/octet-stream": [".onnx", ".npz", ".safetensors"] } }],
        });
    return selectModels(handles, { remember });
}

export async function restoreModels() {
    try {
        const handles = await access("readonly", store => store.get("handles"));
        if (!handles) return { status: "none" };
        for (const handle of handles) {
            if (await handle.queryPermission({ mode: "read" }) !== "granted") return { status: "permission" };
        }
        return { status: "ready", files: await selectModels(handles) };
    } catch (error) {
        if (error.name === "NotAllowedError") return { status: "permission" };
        if (["NotFoundError", "NotReadableError", "RangeError"].includes(error.name)) return { status: "missing" };
        return { status: "unavailable" };
    }
}

export async function forgetModels() {
    await access("readwrite", store => store.delete("handles"));
}
