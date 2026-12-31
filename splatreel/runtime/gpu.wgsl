// SplatReel Ordered transforms. Each workgroup handles 512 records in a four-byte
// column. The host enumerates occupied tiles, so a single long drawing does
// not force every other drawing to dispatch work for its empty tail.
struct Job {
    start: u32, count: u32, key: u32, keyCount: u32, // start and key in words
    pred: u32, temporal: u32, width: u32, raw: u32, // width in words
    firstTile: u32, keyTile: u32,
}

@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;
@group(0) @binding(3) var<storage, read> owners: array<u32>;
@group(0) @binding(4) var<storage, read_write> carries: array<u32>;

// Expand one mask nibble into 0xff for each selected byte.
fn mask(bits: u32, col: u32) -> u32 {
    return ((((bits >> (4u * col)) & 15u) * 0x204081u) & 0x01010101u) * 255u;
}

// Each byte's high bit guards against a carry or borrow into its neighbor.
fn add8(a: u32, b: u32) -> u32 {
    return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}

fn sub8(a: u32, b: u32) -> u32 {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}

fn residual(j: Job, row: u32, col: u32, temporal: u32) -> u32 {
    let idx = row * j.width + col;
    let v = data[j.start + idx];
    if row < j.keyCount {
        return sub8(v, data[j.key + idx] & temporal);
    }
    return v;
}

// If count is not a multiple of four, a word can span two or even
// four byte planes. Only the boundary words need per-byte addressing.
fn boundary(j: Job, col: u32, offset: u32, temporal: u32, pred: u32) -> u32 {
    var word = 0u;
    for (var k = 0u; k < 4u; k++) {
        let lane = (offset + k) / j.count;
        let row = (offset + k) % j.count;
        var v = residual(j, row, col, temporal);
        if row != 0u {
            v = sub8(v, residual(j, row - 1u, col, temporal) & pred);
        }
        word |= ((v >> (lane * 8u)) & 255u) << (k * 8u);
    }
    return word;
}

var<workgroup> tile: array<u32, 516>;

@compute @workgroup_size(128)
fn forward(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let j = jobs[owners[wg.x]];
    let col = wg.y;
    let base = (wg.x - j.firstTile) * 512u;
    let temporal = mask(j.temporal, col);
    let pred = mask(j.pred, col);
    // One preceding sample for prediction and up to three following
    // samples to align writes. Every destination word has a single writer.
    for (var q = t; q < 516u; q += 128u) {
        let row = base + q - 1u;
        if row < j.count && col < j.width {
            tile[q] = residual(j, row, col, temporal);
        } else {
            tile[q] = 0u;
        }
    }
    workgroupBarrier();
    if col >= j.width { return; }
    if j.raw != 0u {
        for (var q = t; q < 512u && base + q < j.count; q += 128u) {
            scratch[j.start + (base + q) * j.width + col] = tile[q + 1u];
        }
        return;
    }
    for (var lane = 0u; lane < 4u; lane++) {
        let pos = lane * j.count;
        let q = t * 4u + ((0u - pos) & 3u);
        let row = base + q;
        if row >= j.count { continue; }
        let addr = j.start + col * j.count + ((pos + row) >> 2u);
        if row + 3u >= j.count {
            scratch[addr] = boundary(j, col, pos + row, temporal, pred);
        } else {
            let shift = lane * 8u;
            let v = (vec4u(tile[q + 1u], tile[q + 2u], tile[q + 3u], tile[q + 4u])
                     >> vec4u(shift)) & vec4u(255u);
            var word = v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u);
            if ((pred >> shift) & 1u) != 0u {
                let prev = (tile[q] >> shift) & 255u;
                word = sub8(word, (word << 8u) | prev);
            }
            scratch[addr] = word;
        }
    }
}

// Read up to four successive bytes of a possibly unaligned plane.
// Bytes past its last record are ignored during output.
fn plane(start: u32, pos: u32, n: u32) -> u32 {
    let word = pos >> 2u;
    let shift = (pos & 3u) * 8u;
    var v = data[start + word] >> shift;
    if shift != 0u && word + 1u < n {
        v |= data[start + word + 1u] << (32u - shift);
    }
    return v;
}

fn rows(j: Job, col: u32, row: u32) -> vec4u {
    let start = j.start + col * j.count;
    let shifts = vec4u(0u, 8u, 16u, 24u);
    let a = vec4u(plane(start, row, j.count)) >> shifts;
    let b = vec4u(plane(start, row + j.count, j.count)) >> shifts;
    let c = vec4u(plane(start, row + 2u * j.count, j.count)) >> shifts;
    let d = vec4u(plane(start, row + 3u * j.count, j.count)) >> shifts;
    return (a & vec4u(255u)) | ((b & vec4u(255u)) << vec4u(8u))
        | ((c & vec4u(255u)) << vec4u(16u)) | (d << vec4u(24u));
}

@compute @workgroup_size(128)
fn inverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let j = jobs[owners[wg.x]];
    let col = wg.y;
    let row = (wg.x - j.firstTile) * 512u + t * 4u;
    let pred = mask(j.pred, col);
    var v = vec4u(0u);
    if row < j.count && col < j.width && j.raw == 0u {
        v = rows(j, col, row);
        v.y = add8(v.y, v.x & pred);
        v.z = add8(v.z, v.y & pred);
        v.w = add8(v.w, v.z & pred);
    }
    // Scan the four-record totals. Ping-pong between two halves so
    // that no invocation overwrites data another invocation is reading.
    tile[t] = v.w & pred;
    workgroupBarrier();
    var half = 0u;
    for (var step = 1u; step < 128u; step <<= 1u) {
        var sum = tile[half + t];
        if t >= step {
            sum = add8(sum, tile[half + t - step]);
        }
        half ^= 128u;
        tile[half + t] = sum;
        workgroupBarrier();
    }
    if col >= j.width { return; }
    if t == 127u {
        carries[wg.x * 8u + col] = tile[half + t];
    }
    var carry = 0u;
    if t != 0u { carry = tile[half + t - 1u]; }
    for (var k = 0u; k < 4u && row + k < j.count; k++) {
        let addr = j.start + (row + k) * j.width + col;
        if j.raw != 0u {
            scratch[addr] = data[addr];
        } else {
            scratch[addr] = add8(v[k], carry);
        }
    }
}

// At most 2,048 tiles per drawing. Convert their totals to exclusive
// carries in place. A partial last tile has no successor.
@compute @workgroup_size(8)
fn scanTiles(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) col: u32) {
    let j = jobs[wg.x];
    if col >= j.width { return; }
    var sum = 0u;
    for (var i = 0u; i < (j.count + 511u) / 512u; i++) {
        let addr = (j.firstTile + i) * 8u + col;
        let v = carries[addr];
        carries[addr] = sum;
        sum = add8(sum, v);
    }
}

// Read the immutable partial results for both target and key. No delta
// depends on another delta, so this final pass needs no inter-tile waits.
@compute @workgroup_size(128)
fn restore(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let j = jobs[owners[wg.x]];
    let col = wg.y;
    if col >= j.width { return; }
    let block = wg.x - j.firstTile;
    let temporal = mask(j.temporal, col);
    let carry = carries[wg.x * 8u + col];
    for (var q = t; q < 512u; q += 128u) {
        let row = block * 512u + q;
        if row >= j.count { break; }
        let addr = row * j.width + col;
        var v = add8(scratch[j.start + addr], carry);
        if row < j.keyCount {
            let key = add8(scratch[j.key + addr], carries[(j.keyTile + block) * 8u + col]);
            v = add8(v, key & temporal);
        }
        data[j.start + addr] = v;
    }
}
