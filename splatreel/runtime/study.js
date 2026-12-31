// A local calibration clip. Sample a trefoil tube in 3D, then project its
// points through a rotating camera. No media, model or download is needed.
const tau = 2 * Math.PI;
const { sin, cos, hypot } = Math;
function curve(t) {
    const r = 1.66 + .67 * cos(3*t);
    return [r*cos(2*t), r*sin(2*t), .95*sin(3*t)];
}
function unit([x,y,z]) {
    const r = hypot(x,y,z);
    return [x/r,y/r,z/r];
}
function cross([x,y,z],[a,b,c]) { return [y*c-z*b,z*a-x*c,x*b-y*a]; }

function tube() {
    const cloud = [];
    for (let i = 0; i < 570; i++) {
        const t = tau*i/570, p = curve(t);
        const tangent = unit(curve(t+.0001).map((v,k) => v-p[k]));
        const a = unit(cross(tangent,[0,0,1])), b = cross(tangent,a);
        for (let j = 0; j < 58; j++) {
            const angle = tau*j/58 + t*.5;
            const n = a.map((v,k) => v*cos(angle)+b[k]*sin(angle));
            cloud.push([...p.map((v,k) => v+.43*n[k]), ...n, .5+.5*cos(t*2-.6), j%7 === 0]);
        }
    }
    return cloud;
}
let points;
export function study(ctx, phase, withDepth=false) {
    points ??= tube();
    const {width:w,height:h} = ctx.canvas, s = Math.min(w,h)/6.6;
    ctx.fillStyle = "#080d12";
    ctx.fillRect(0,0,w,h);
    const c = cos(.6+.42*sin(tau*phase)), d = sin(.6+.42*sin(tau*phase));
    const a = cos(-.6+tau*phase), b = sin(-.6+tau*phase);
    const frame = ctx.getImageData(0,0,w,h), pixels = frame.data;
    const depth = new Float32Array(w*h).fill(-10);
    for (const [x,y,z,nx,ny,nz,hue,bright] of points) {
        const X = x*a-z*b, Z = x*b+z*a, D = Z*c-y*d, Y = y*c+Z*d;
        const k = s*10/(10-D), u = w/2+k*X, v = h/2+k*Y;
        const light = (nx*b+nz*a)*c - ny*d - .44*(nx*a-nz*b) - .35*ny;
        const l = Math.max(.09, .58+.38*light+.16*D+(bright?.25:0));
        const r = (25+196*hue)*l, g = (180+64*hue)*l, blue = (228-135*hue)*l;
        const radius = k*(bright?.022:.016);
        for (let j = Math.floor(v-radius); j <= v+radius; j++) {
            for (let i = Math.floor(u-radius); i <= u+radius; i++) {
                const t = j*w+i;
                if (j<0 || j>=h || i<0 || i>=w || depth[t]>D) continue;
                const coverage = Math.min(1,radius+.5-hypot(i-u,j-v));
                if (coverage <= 0) continue;
                depth[t] = D;
                pixels[4*t] = r*coverage;
                pixels[4*t+1] = g*coverage;
                pixels[4*t+2] = blue*coverage;
            }
        }
    }
    ctx.putImageData(frame,0,0);
    // The same z-buffer used to draw the clip can supply calibrated
    // depth. One scene unit is 100 mm and the background is two metres away.
    if(withDepth) {
        const mm=new Uint16Array(w*h);
        for(let i=0;i<mm.length;++i) mm[i]=Math.round(100*(10-depth[i]));
        return mm;
    }
}
