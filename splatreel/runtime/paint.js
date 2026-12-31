// Software splat renderer shared by the interactive gallery and Node MP4
// exporter. The files contain all time-varying geometry and color. These
// projection and blending conventions belong to the examples, not SplatReel.
import { drawHead } from "./preview.js";

const gaussian = Float32Array.from({length:1024}, (_,i) => Math.exp(-i / 192));
const light = Uint8ClampedArray.from({length:4096}, (_,i) => 255 * (1 - Math.exp(-i / 230)));
const angle = Math.PI/128;

export function makePainter(width, height) {
    // Premultiplied color, in device pixels. A packed stride of three also
    // lets the video exporter write each image directly to the encoder.
    // Render broad, translucent glow at lower resolution. Additive light
    // commutes, so the small highlights can stay at full pixel resolution.
    const buffers = Array.from({length: 5}, (_,i) => ({
        width: Math.ceil(width/(1<<i)), height: Math.ceil(height/(1<<i)),
        sum: new Float32Array(3*Math.ceil(width/(1<<i))*Math.ceil(height/(1<<i))),
    }));
    const {sum} = buffers[0];
    function upsample(i) {
        const fine=buffers[i-1], {sum:src,width:w,height:h}=buffers[i];
        const row=3*w, dst=fine.sum;
        let t=0;
        for(let y=0; y<fine.height; ++y) {
            const r=(y>>1)*row;
            const v=Math.min(row*(h-1),Math.max(0,r+(y&1 ? row : -row)));
            for(let x=0; x<fine.width; ++x) {
                let a=3*(x>>1), b=Math.min(row-3, Math.max(0,a+(x&1 ? 3 : -3)));
                for(let c=0; c<3; ++c,++a,++b) {
                    dst[t++] += (9*src[r+a]+3*(src[r+b]+src[v+a])+src[v+b])*.0625;
                }
            }
        }
    }
    const rgb = new Uint8ClampedArray(sum.length);
    const rgba = new Uint8ClampedArray(width*height*4);
    const portrait = {
        canvas: {width,height},
        createImageData() { rgba.fill(0); return {data:rgba}; },
        putImageData() {
            for (let i=0, j=0; i<rgba.length; i+=4,j+=3) {
                const alpha=rgba[i+3]/255;
                rgb[j]   = 5 + alpha*(rgba[i]-5);
                rgb[j+1] = 9 + alpha*(rgba[i+1]-9);
                rgb[j+2] = 15 + alpha*(rgba[i+2]-15);
            }
        },
    };

    function dot(x, y, rx, ry, a, red, green, blue, alpha, additive) {
        const scale = additive ? Math.min(4,Math.max(0,Math.floor(Math.log2(Math.min(rx,ry)/2)))) : 0;
        const {width,height,sum} = buffers[scale];
        const factor=1/(1<<scale);
        x*=factor; y*=factor; rx*=factor; ry*=factor;
        const ca = Math.cos(a), sa = Math.sin(a);
        const dx = 3*Math.hypot(ca*rx,sa*ry);
        const dy = 3*Math.hypot(sa*rx,ca*ry);
        const left = Math.max(0,Math.floor(x-dx)), top = Math.max(0,Math.floor(y-dy));
        const right = Math.min(width,Math.ceil(x+dx)), end = Math.min(height,Math.ceil(y+dy));
        const p = 96/(rx*rx), q = 96/(ry*ry);
        const xx = ca*ca*p + sa*sa*q, xy = 2*ca*sa*(p-q), yy = sa*sa*p + ca*ca*q;
        for (let row=top; row<end; ++row) {
            const v = row+.5-y;
            const cy = yy*v*v, cx = xy*v;
            let t = 3*(row*width+left);
            for (let col=left; col<right; ++col, t+=3) {
                const u = col+.5-x;
                const dist = (xx*u+cx)*u+cy;
                if (dist >= 1024) continue;
                const opacity = alpha*gaussian[dist|0];
                if (additive) {
                    sum[t] += opacity*red;
                    sum[t+1] += opacity*green;
                    sum[t+2] += opacity*blue;
                } else {
                    sum[t] += opacity*(red-sum[t]);
                    sum[t+1] += opacity*(green-sum[t+1]);
                    sum[t+2] += opacity*(blue-sum[t+2]);
                }
            }
        }
    }

    // Cache the distant layer of a registered clip. Confirm every byte
    // before reusing it: a changed static drawing is still a valid input.
    let background;
    function matches(bytes, previous) {
        if (bytes.length!==previous.length) return false;
        for(let i=0;i<bytes.length;++i) if(bytes[i]!==previous[i]) return false;
        return true;
    }

    // Output aliases a reusable frame. Pass a new painter per resolution.
    return function paint(records, options, lens, style, mode="render", degrees=0) {
        const stride = options.stride, spatial = stride === 32;
        const [fx,fy,cx,cy] = lens;
        const bytes = new DataView(records.buffer,records.byteOffset,records.byteLength);
        const float = i => bytes.getFloat32(i,true);
        const word = i => bytes.getUint16(i,true);
        const depth = p => spatial ? float(p+8) : word(p+4);
        const centers = mode === "centers", heat = mode === "depth";
        const additive = style === "light" || centers;
        let lo=Infinity, hi=-Infinity, mean=0, mid=0;
        for (let p=0; p<records.length; p+=stride) {
            const z = depth(p);
            lo=Math.min(lo,z); hi=Math.max(hi,z);
            mean += z;
            if (spatial) mid += float(p);
        }
        mean /= records.length/stride;
        mid /= records.length/stride;
        const cos=Math.cos(degrees*Math.PI/180), sin=Math.sin(degrees*Math.PI/180);
        const dx = width/options.width, dy=height/options.height;
        const range = Math.max(1e-9,hi-lo);
        if (style==="portrait" && !centers) {
            if (heat) {
                records = new Uint8Array(records);
                for (let i=0; i<records.length; i+=32) {
                    const s = (hi-depth(i))/range;
                    records.set([30+222*s,65+171*s,210-155*s],i+24);
                }
            }
            drawHead(portrait,records,lens,options.width,options.height,degrees*Math.PI/180,true);
            return rgb;
        }
        const levels = additive && !centers ? buffers.length-1 : 0;
        for (let i=0;i<=levels;i++) buffers[i].sum.fill(0);
        let prefix = 0;
        if (!spatial && !centers) {
            while (prefix<records.length && depth(prefix)>=50000) prefix+=stride;
        }
        let start = 0;
        if (prefix && background?.mode===mode && (!heat || (background.lo===lo && background.hi===hi))
            && matches(records.subarray(0,prefix),background.bytes)) {
            sum.set(background.colors);
            start = prefix;
        }
        for (let p=start; p<records.length; p+=stride) {
            if (p && p===prefix && !start) {
                background = {mode,lo,hi,bytes:new Uint8Array(records.subarray(0,prefix)),colors:sum.slice()};
            }
            const ix = p + (spatial ? 24 : 12);
            let r=records[ix], g=records[ix+1], b=records[ix+2], alpha=records[ix+3]/255;
            if (!alpha) continue;
            const z=depth(p);
            let x,y,sx,sy,theta;
            if (spatial) {
                const X = float(p)-mid, Z = z-mean, d = mean+Z*cos-X*sin;
                if (!(d>0)) continue;
                x = cx+fx*(mid+X*cos+Z*sin)/d;
                y = cy+fy*float(p+4)/d;
                sx = fx*Math.hypot(float(p+12)*cos,float(p+20)*sin)/d;
                sy = fy*float(p+16)/d;
                // These examples rotate the in-plane principal axis about Z.
                theta=2*Math.atan2(records[p+31]-128,records[p+28]-128);
            } else {
                x=word(p)/16;
                y=word(p+2)/16;
                sx=records[p+8]/10;
                sy=records[p+9]/10;
                theta=(records[p+10]-128)*angle;
            }
            if (centers) {
                sx=sy=style==="portrait" ? .46 : .92;
                alpha=Math.max(.67,alpha);
            }
            if (heat) {
                const t=(hi-z)/range;
                r=22+228*t; g=56+158*t; b=212-180*t;
            }
            dot(x*dx,y*dy,Math.max(.43,sx*dx),Math.max(.43,sy*dy),theta,r,g,b,alpha,additive);
        }
        if (additive) {
            for (let i=levels; i>0; --i) upsample(i);
            for (let i=0;i<sum.length;i+=3) {
                rgb[i]=light[Math.min(4095,(sum[i]+2)|0)];
                rgb[i+1]=light[Math.min(4095,(sum[i+1]+7)|0)];
                rgb[i+2]=light[Math.min(4095,(sum[i+2]+16)|0)];
            }
        } else {
            rgb.set(sum);
        }
        return rgb;
    };
}
