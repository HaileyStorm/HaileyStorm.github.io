// A real-time renderer for the three gallery conventions. Each invocation
// reads one stored record in place. The portrait repeats a camera, not data.
struct Params {
    size: vec4f,   // render width, height and source width, height
    lens: vec4f,
    data: vec4u,   // word offset, splat count, stride in words, scene style
    view: vec4f,   // yaw in radians, display mode
}
@group(0) @binding(0) var<storage, read> records: array<u32>;
@group(0) @binding(1) var<uniform> cfg: Params;
@group(0) @binding(2) var<storage, read_write> result: vec4f;
@group(0) @binding(3) var<storage, read> bounds: vec4f;
@group(0) @binding(4) var layers: texture_2d<f32>;
@group(0) @binding(5) var coverage: texture_2d<f32>;

const LIGHT = 0u;
const PAINT = 1u;
const PORTRAIT = 2u;
var<workgroup> sums: array<vec4f, 256>;

// The view pivots around the mean X and Z coordinates. Depth colors use
// the near and far values of this particular drawing.
@compute @workgroup_size(256)
fn measure(@builtin(local_invocation_index) lane: u32) {
    var v = vec4f(0.,0.,1e20,-1e20);
    for (var i = lane; i < cfg.data.y; i += 256u) {
        let p = cfg.data.x + i * cfg.data.z;
        var x = 0.;
        var z = f32(records[p+1u] & 65535u);
        if (cfg.data.z == 8u) {
            x = bitcast<f32>(records[p]);
            z = bitcast<f32>(records[p+2u]);
        }
        v = vec4f(v.x+x,v.y+z,min(v.z,z),max(v.w,z));
    }
    sums[lane] = v;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lane < step) {
            let a = sums[lane];
            let b = sums[lane+step];
            sums[lane] = vec4f(a.xy+b.xy,min(a.z,b.z),max(a.w,b.w));
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        result = vec4f(sums[0].xy / f32(cfg.data.y),sums[0].zw);
    }
}

struct Vertex {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
    @location(2) @interpolate(flat) weights: vec2f,
    @location(3) @interpolate(flat) panel: u32,
}

@vertex
fn splat(@builtin(vertex_index) j:u32, @builtin(instance_index) instance:u32) -> Vertex {
    let p = cfg.data.x + (instance % cfg.data.y) * cfg.data.z;
    let style = cfg.data.w;
    let head = style == PORTRAIT;
    let panel = instance / cfg.data.y;
    let dots = cfg.view.y == 1.;
    let heat = cfg.view.y == 2.;
    let box = select(cfg.size.xy, cfg.size.xy * vec2f(1./3.,5./6.), head);
    let offset = select(vec2f(0.),vec2f(box.x*f32(panel),cfg.size.y/12.),head);
    let scale = box / cfg.size.zw;
    var rgba = unpack4x8unorm(records[p + select(6u,3u,style == PAINT)]);
    var center: vec2f;
    var sigma: vec2f;
    var angle = 0.;
    var z: f32;
    var gain = 1.;
    var density = 1.;
    if (style == PAINT) {
        let xy = records[p];
        center = vec2f(f32(xy & 65535u),f32(xy >> 16u)) / 16.;
        z = f32(records[p+1u] & 65535u);
        let shape = records[p+2u];
        sigma = vec2f(f32(shape & 255u),f32((shape >> 8u) & 255u)) / 10.;
        angle = (f32((shape >> 16u) & 255u)-128.) * 0.0245436926;
    } else {
        let yaw = cfg.view.x + select(0.,(f32(panel)-1.) * 0.314159265,head);
        let c = cos(yaw);
        let s = sin(yaw);
        let x = bitcast<f32>(records[p]) - bounds.x;
        let y = bitcast<f32>(records[p+1u]);
        z = bitcast<f32>(records[p+2u]);
        let rel = z - bounds.y;
        let dist = max(0.000001,bounds.y + rel*c - x*s);
        center = cfg.lens.zw + cfg.lens.xy * vec2f(bounds.x + x*c + rel*s,y) / dist;
        let sx = bitcast<f32>(records[p+3u]);
        let sy = bitcast<f32>(records[p+4u]);
        let sz = bitcast<f32>(records[p+5u]);
        let spread = select(c,length(vec2f(c,1.7*s)),head);
        sigma = cfg.lens.xy * vec2f(length(vec2f(sx*spread,sz*s)),sy) / dist;
        if (head) {
            gain = exp(clamp(32.*(bounds.y-dist),-10.,10.));
            density = 1.+8.*abs(s)*rgba.a*rgba.a*rgba.a;
        } else {
            let rotation = records[p+7u];
            angle = 2.*atan2(f32(rotation >> 24u)-128.,f32(rotation & 255u)-128.);
        }
    }
    if (dots) {
        sigma = vec2f(select(0.92,0.46,head));
        rgba.a = max(0.67,rgba.a);
    }
    if (heat) {
        let t = (bounds.w-z) / max(1e-9,bounds.w-bounds.z);
        let far = select(vec3f(22.,56.,212.),vec3f(30.,65.,210.),head);
        let near = select(vec3f(250.,214.,32.),vec3f(252.,236.,55.),head);
        rgba = vec4f(mix(far,near,t)/255.,rgba.a);
    }
    sigma = max(vec2f(0.43),sigma*scale);
    if (head && !dots) {
        sigma = clamp(sigma,vec2f(.7),box*.2);
        gain *= inverseSqrt(sigma.x*sigma.y);
    }
    let corners = array<vec2f,6>(
        vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(-1.,1.),
        vec2f(-1.,1.),vec2f(1.,-1.),vec2f(1.,1.));
    let coord = corners[j] * 3.266;
    let q = sigma * coord;
    let c = cos(angle);
    let s = sin(angle);
    let pixel = center * scale + offset + vec2f(q.x*c-q.y*s,q.x*s+q.y*c);
    let ndc = pixel/cfg.size.xy * vec2f(2.,-2.) + vec2f(-1.,1.);
    return Vertex(vec4f(ndc,0.,1.), coord, rgba, vec2f(gain,density), panel);
}

struct Contribution {
    @location(0) color: vec4f,
    @location(1) opacity: f32,
}
@fragment
fn accumulate(v: Vertex) -> Contribution {
    let d = dot(v.uv,v.uv);
    if (d >= 10.6666667) { discard; }
    let a = exp(-.5*d)*v.color.a;
    let c = vec4f(v.color.rgb,1.)*a;
    if (cfg.data.w == PORTRAIT) {
        let uv = v.pos.xy/cfg.size.xy;
        if (u32(uv.x*3.) != v.panel || abs(uv.y-.5) > 5./12.) { discard; }
        if (cfg.view.y != 1.) {
            return Contribution(c*v.weights.x,a*v.weights.y);
        }
    }
    return Contribution(c,0.);
}

@vertex
fn triangle(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.))[i],0.,1.);
}

@fragment
fn finish(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let at = vec2i(pixel.xy);
    let sum = textureLoad(layers,at,0);
    if (cfg.data.w == LIGHT || cfg.view.y == 1.) {
        let radiance = (sum.rgb*255.+vec3f(2.,7.,16.))/230.;
        return vec4f(vec3f(1.)-exp(-radiance),1.);
    }
    if (cfg.data.w == PORTRAIT) {
        let a = min(1.,2.*textureLoad(coverage,at,0).r);
        let color = sum.rgb/max(sum.a,1e-8);
        return vec4f(mix(vec3f(5.,9.,15.)/255.,color,a),1.);
    }
    return vec4f(sum.rgb,1.);
}
