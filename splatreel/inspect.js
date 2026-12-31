// The record select tool uses the same camera and pivot as the renderer.
// It picks the nearest center, independent of opacity and occlusion.
const $ = id => document.getElementById(id);
const formats = ["Literal", "Ordered", "Surface", "Harmonic", "Scan", "Repeat", "Runs",
    "Motion", "Patch", "Vertex", "Regions", "Projected cells", "Projected tiles"];
const number = n => Number(n.toPrecision(6)).toString();

export function inspect(id, options, entry, records, turn, view, selected, click) {
    const data = new DataView(records.buffer, records.byteOffset, records.byteLength);
    const f = p => data.getFloat32(p, true), word = p => data.getUint16(p, true);
    const {width, height, stride} = options;
    const {count, lens} = entry;
    const [fx, fy, cx, cy] = lens;
    const spatial = stride === 32, portrait = id === "portrait";
    const panel = portrait ? Math.min(2, Math.max(0, click ? Math.floor(click.x * 3) : view)) : 0;
    const yaw = (turn + (portrait ? (panel - 1) * 18 : 0)) * Math.PI / 180;
    const cos = Math.cos(yaw), sin = Math.sin(yaw);
    let mid = 0, mean = 0;
    if (spatial) {
        for (let p = 0; p < records.length; p += stride) {
            mid += f(p); mean += f(p+8);
        }
        mid /= count; mean /= count;
    }
    const center = p => {
        if (!spatial) return [word(p) / (16*width), word(p+2) / (16*height)];
        const X = f(p) - mid, Z = f(p+8) - mean, z = mean + Z*cos - X*sin;
        const x = (cx + fx*(mid + X*cos + Z*sin)/z) / width;
        const y = (cy + fy*f(p+4)/z) / height;
        return portrait ? [(panel + x) / 3, (1 + y*10)/12] : [x,y];
    };
    if (click) {
        let best = Infinity;
        for (let i = 0; i < count; ++i) {
            const [x, y] = center(i * stride);
            const dist = 4*(x-click.x)**2 + (y-click.y)**2;
            if (dist < best) { selected = i; best = dist; }
        }
    }
    const index = Math.max(0, Math.min(count-1, selected));
    const p = index * stride;
    const [x, y] = center(p);
    const marker = $("marker");
    marker.hidden = x < 0 || y < 0 || x > 1 || y > 1;
    marker.style.left = (100*x) + "%";
    marker.style.top = (100*y) + "%";
    const list = (start,n) => Array.from(records.subarray(p+start,p+start+n)).join(" ");
    const triple = offset => [0,4,8].map(d => number(f(p+offset+d))).join(" ");
    $("index").max = count;
    if (document.activeElement !== $("index")) $("index").value = index + 1;
    $("total").textContent = "/ " + count.toLocaleString("en-US");
    $("pos-label").textContent = spatial ? "XYZ" : "XY px · Z";
    $("pos").textContent = spatial ? triple(0) : [word(p)/16,word(p+2)/16,word(p+4)].join(" ");
    $("shape-label").textContent = spatial ? "Scale" : "Shape";
    $("shape").textContent = spatial ? triple(12) : list(8,4);
    $("rotation-label").textContent = spatial ? "WXYZ" : "Slope";
    $("rotation").textContent = spatial ? list(28,4) : list(6,2);
    const color = list(spatial ? 24 : 12, 4);
    $("color").textContent = color;
    $("swatch").style.background = "rgb(" + color.split(" ").slice(0,3).join(" ") + ")";
    const relation = entry.cut ? "Key" : "From frame " + (entry.key+1);
    $("packet").textContent = `${relation} · ${formats[entry.coding]} · ${stride} decoded bytes`;
    $("hex").textContent = Array.from(records.subarray(p,p+stride),
        value => value.toString(16).padStart(2,"0")).join(" ");
    $("lens").textContent = "Lens   " + Array.from(lens,number).join("  /  ");
    return { index, panel };
}
