// Read maps at the fitting grid, without resampling or applying a display
// color profile. Canvas normally reduces 16-bit depths to eight bits.
const crcTable=Uint32Array.from({length:256},(_,n)=>{
    for(let i=0;i<8;++i) n=n&1 ? 0xedb88320^(n>>>1) : n>>>1;
    return n;
});
function paeth(a,b,c) {
    const x=Math.abs(b-c), y=Math.abs(a-c), z=Math.abs(a+b-2*c);
    return x<=y && x<=z ? a : y<=z ? b : c;
}

async function grayscale(file,width,height,bytes) {
    const buffer=await file.arrayBuffer(), d=new DataView(buffer), raw=new Uint8Array(buffer);
    const check = ok => {
        if(!ok) throw new Error(`Expected a noninterlaced ${width} × ${height} grayscale ${bytes*8}-bit PNG in ${file.name}.`);
    };
    check(raw.length>=45 && d.getUint32(0)===0x89504e47 && d.getUint32(4)===0x0d0a1a0a);
    const blocks=[];
    let p=8, ended=false;
    while(p+12<=raw.length) {
        const n=d.getUint32(p), code=d.getUint32(p+4), i=p+8;
        check(i+n+4<=raw.length);
        let sum=-1;
        for(let j=p+4;j<i+n;++j) sum=(sum>>>8)^crcTable[(sum^raw[j])&255];
        check((~sum>>>0)===d.getUint32(i+n));
        if(p===8) {
            check(code===0x49484452 && n===13 && d.getUint32(i)===width && d.getUint32(i+4)===height &&
                raw[i+8]===bytes*8 && d.getUint32(i+9)===0);
        } else if(code===0x49444154) {
            blocks.push(raw.subarray(i,i+n));
        } else if(code===0x49454e44) {
            ended=true;
            check(n===0 && i+4===raw.length);
            break;
        } else check((raw[p+4]&32)!==0 && code!==0x74524e53);
        p=i+n+4;
    }
    check(ended && blocks.length);
    const pitch=width*bytes, decoded=new Uint8Array((pitch+1)*height);
    const reader=new Blob(blocks).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
    let offset=0;
    try {
        for(;;) {
            const {done,value}=await reader.read();
            if(done) break;
            check(offset+value.length<=decoded.length);
            decoded.set(value,offset);
            offset+=value.length;
        }
    } finally {
        await reader.cancel();
    }
    check(offset===decoded.length);
    const out=new Uint8Array(pitch*height);
    for(let y=0,k=0,j=0;y<height;++y) {
        const filter=decoded[k++];
        check(filter<=4);
        for(let x=0;x<pitch;++x,++k,++j) {
            const a=x>=bytes ? out[j-bytes] : 0;
            const b=y ? out[j-pitch] : 0;
            const c=x>=bytes && y ? out[j-pitch-bytes] : 0;
            out[j]=decoded[k]+(filter===0 ? 0 : filter===1 ? a : filter===2 ? b :
                filter===3 ? ((a+b)>>1) : paeth(a,b,c));
        }
    }
    if(bytes===1) return out;
    const mm=new Uint16Array(width*height);
    for(let i=0;i<mm.length;++i) mm[i]=out[2*i]*256+out[2*i+1];
    return mm;
}

export function openMaps(files,count,width,height,depth=false) {
    if(!files?.length) return null;
    const kind=depth ? "depth" : "mask", size=depth ? 2 : 1;
    if(files.length!==1 && files.length!==count) {
        throw new Error(`Select one ${kind} map or exactly ${count} in frame order.`);
    }
    const paths=Array.from(files).sort((a,b)=>a.name<b.name ? -1 : a.name>b.name ? 1 : 0);
    const expected=width*height*size;
    for(const [i,f] of paths.entries()) {
        if(i && paths[i-1].name===f.name) throw new Error("Duplicate map name " + f.name);
        if(/\.png$/i.test(f.name) ? f.size>2*expected+1048576 :
            !f.name.toLowerCase().endsWith("."+kind) || f.size!==expected) {
            throw new Error(`Use a grayscale PNG or .${kind} at ${width} × ${height} for ${f.name}.`);
        }
    }
    let cached;
    return async index=>{
        if(cached) return cached;
        const file=paths.length===1 ? paths[0] : paths[index];
        let data;
        if(/\.png$/i.test(file.name)) data=await grayscale(file,width,height,size);
        else {
            const bytes=await file.arrayBuffer();
            data=depth ? new Uint16Array(bytes) : new Uint8Array(bytes);
        }
        if(depth && data.includes(0)) throw new Error("Depth must be positive millimetres in "+file.name);
        if(paths.length===1) cached=data;
        return data;
    };
}
