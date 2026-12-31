// Viewer for the visible-surface cells from fit_scene. At center, recover
// their registered square supports. A lateral camera shift changes x by
// f * baseline / Z, with an off-axis correction to keep the pivot still.
function mix(a,b,t) {
    const s=1-t;
    return ((a&255)*s+(b&255)*t+.5) |
        (((a>>>8&255)*s+(b>>>8&255)*t+.5)<<8) |
        (((a>>>16&255)*s+(b>>>16&255)*t+.5)<<16) |
        (((a>>>24)*s+(b>>>24)*t+.5)<<24);
}

// A shifted view can expose background missing from the capture. For
// opaque images only, optionally extend the farther edge into a gap.
// Keep these guesses out of both the depth buffer and the saved records.
function extend(colors,z,w,h) {
    for(let y=0;y<h;++y) {
        const start=y*w, end=start+w;
        for(let i=start;i<end;) {
            if(z[i]) {++i;continue;}
            const a=i;
            while(i<end && !z[i]) ++i;
            if(a===start && i===end) continue;
            const left=a===start ? 0 : z[a-1], right=i===end ? 0 : z[i];
            if(left && right && Math.abs(left-right)<.015*(left+right)) {
                for(let j=a;j<i;++j) colors[j]=mix(colors[a-1],colors[i],(j-a+1)/(i-a+1));
            } else {
                const step=right>left ? 1 : -1, edge=step===1 ? i : a-1;
                let sample=edge;
                for(let j=1;j<=i-a;++j) {
                    colors[edge-step*j]=colors[sample];
                    const next=sample+step;
                    if(next>=start && next<end && z[next]>=z[edge]*.99) sample=next;
                }
            }
        }
    }
}

export function makeSceneView(width,height,w=width,h=height) {
    const colors=new Uint32Array(w*h), z=new Float32Array(w*h), weights=new Float32Array(w*h);
    const rgba=new Uint8ClampedArray(colors.buffer);
    let pivot;
    function deposit(i,depth,weight,color) {
        if(weight<.001) return;
        const prev=z[i];
        if(prev && Math.abs(prev-depth)<.016*depth) {
            weights[i]+=weight;
            colors[i]=mix(colors[i],color,weight/weights[i]);
        } else if(!prev || (depth<prev ? weight>=.25 : weights[i]<.25)) {
            z[i]=depth;
            weights[i]=weight;
            colors[i]=color;
        }
    }
    return function draw(bytes,[fx,fy,cx,cy],shift=0,fill=true) {
        const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.length);
        const f=i=>data.getFloat32(i,true);
        if(!pivot) {
            let n=0,sum=0;
            const stride=32*Math.max(1,Math.floor(bytes.length/8192));
            for(let i=0;i<bytes.length;i+=stride) {sum+=1/f(i+8);++n;}
            pivot=n/sum;
        }
        const sx=w/width, sy=h/height;
        colors.fill(0);
        if(shift) z.fill(0);
        let opaque=0;
        for(let p=0;p<bytes.length;p+=32) {
            const d=f(p+8), u=fx/d, v=fy/d, side=Math.round(u*f(p+12)/.55);
            const x=Math.round(cx+u*f(p)-side/2), y=Math.round(cy+v*f(p+4)-side/2);
            const left=Math.round(x*sx), right=Math.min(w,Math.round((x+side)*sx));
            const top=Math.round(y*sy), bottom=Math.min(h,Math.round((y+side)*sy));
            if(left>=right || top>=bottom) continue;
            const color=data.getUint32(p+24,true);
            if(!shift) {
                for(let j=top;j<bottom;++j) colors.fill(color,j*w+left,j*w+right);
                continue;
            }
            if(bytes[p+27]===255) opaque+=(right-left)*(bottom-top);
            // Bound extreme disparities on calibrated maps. This preview
            // covers a small change in viewpoint around the original camera.
            const delta=shift*w*.01*Math.max(-1,Math.min(1,pivot/d-1));
            const dx=Math.floor(delta), frac=delta-dx, a=left+dx, b=right+dx;
            for(let j=top;j<bottom;++j) {
                const row=j*w;
                if(a>=0 && a<w) deposit(row+a,d,1-frac,color);
                for(let i=Math.max(0,a+1);i<Math.min(b,w);++i) deposit(row+i,d,1,color);
                if(b>=0 && b<w) deposit(row+b,d,frac,color);
            }
        }
        if(shift && fill && opaque===colors.length) extend(colors,z,w,h);
        return rgba;
    };
}
