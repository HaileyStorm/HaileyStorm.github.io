// Soft, depth-weighted preview for the camera-space GNM output. The model
// writes axis-aligned ellipsoids. Normalize neighboring samples to avoid
// dark seams between markers. This is a viewer, never part of the stream.
const falloff = Float32Array.from({length:1025}, (_,i) => Math.exp(-i/192));
let accum;
export function drawHead(context, bytes, lens, width, height, yaw, textured = false) {
    const w = context.canvas.width, h = context.canvas.height;
    const [fx,fy,cx,cy] = lens.map((x,i) => x*(i%2 ? h/height : w/width));
    const records = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    const f32 = i => records.getFloat32(i,true);
    const cos = Math.cos(yaw), sin = Math.sin(yaw);
    // A portrait samples the visible surface in the original camera.
    // Oblique views stretch neighboring samples apart horizontally. Add
    // a small yaw-dependent reconstruction filter to those footprints.
    // Neither sparse landmarks nor the front view need this extra support.
    const spread = textured ? Math.hypot(cos,1.7*sin) : cos;
    const fill = textured ? 8*Math.abs(sin) : 0;
    let x0 = 0, z0 = 0;
    for (let p = 0; p < bytes.length; p += 32) {
        x0 += f32(p);
        z0 += f32(p+8);
    }
    x0 /= bytes.length/32;
    z0 /= bytes.length/32;
    if (accum?.length !== w*h*5) accum = new Float32Array(w*h*5);
    else accum.fill(0);
    for (let p = 0; p < bytes.length; p += 32) {
        const X = f32(p)-x0, Z = f32(p+8)-z0, z = z0+Z*cos-X*sin;
        if (!(z > 0) || !bytes[p+27]) continue;
        const x = cx+fx*(x0+X*cos+Z*sin)/z, y = cy+fy*f32(p+4)/z;
        const sx = Math.min(w/5,Math.max(.7,fx*Math.hypot(f32(p+12)*spread,f32(p+20)*sin)/z));
        const sy = Math.min(h/5,Math.max(.7,fy*f32(p+16)/z));
        const left = Math.max(0,Math.floor(x-3*sx)), right = Math.min(w,Math.ceil(x+3*sx));
        const top = Math.max(0,Math.floor(y-3*sy)), bottom = Math.min(h,Math.ceil(y+3*sy));
        const vx = 96/(sx*sx), vy = 96/(sy*sy), a = bytes[p+27]/255;
        const opacity = 1+fill*a*a*a;
        const depth = Math.exp(Math.max(-10,Math.min(10,32*(z0-z))))/Math.sqrt(sx*sy);
        for (let j = top; j < bottom; ++j) {
            const dy = j+.5-y, span = dy*dy*vy;
            let q = (j*w+left)*5;
            for (let i = left; i < right; ++i, q+=5) {
                const dx = i+.5-x;
                const dist = span + dx*dx*vx;
                if (dist > 1024) continue;
                const coverage = a*falloff[dist|0], weight = depth*coverage;
                accum[q] += bytes[p+24]*weight;
                accum[q+1] += bytes[p+25]*weight;
                accum[q+2] += bytes[p+26]*weight;
                accum[q+3] += weight;
                accum[q+4] += coverage*opacity;
            }
        }
    }
    const frame = context.createImageData(w,h), pixels = frame.data;
    for (let i = 0, q = 0; i < pixels.length; i+=4,q+=5) {
        if (!accum[q+3]) continue;
        const k = 1/accum[q+3];
        pixels[i] = accum[q]*k;
        pixels[i+1] = accum[q+1]*k;
        pixels[i+2] = accum[q+2]*k;
        pixels[i+3] = Math.min(255,255*2*accum[q+4]);
    }
    context.putImageData(frame,0,0);
}
