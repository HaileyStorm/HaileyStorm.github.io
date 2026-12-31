// IEEE CRC-32 of reconstructed records, one checksum per 512-record tile.
// A consumer can then render directly from device memory. Only checksums
// cross back to the CPU. Descriptors match gpu.wgsl.
struct Job {
    start: u32, count: u32, key: u32, keyCount: u32,
    pred: u32, temporal: u32, width: u32, raw: u32,
    firstTile: u32, keyTile: u32,
}

@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> jobs: array<Job>;
@group(0) @binding(2) var<storage, read> owners: array<u32>;
@group(0) @binding(3) var<storage, read> tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> sums: array<u32>;

// The host reader supplies byte tables for advancing by 2^p bytes.
fn advance(p: u32, x: u32) -> u32 {
    let a = 1024u * p;
    return tables[a + (x & 255u)] ^ tables[a + 256u + ((x >> 8u) & 255u)]
         ^ tables[a + 512u + ((x >> 16u) & 255u)] ^ tables[a + 768u + (x >> 24u)];
}

var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn verify(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let j = jobs[owners[wg.x]];
    let base = (wg.x - j.firstTile) * 512u;
    let count = min(512u, j.count - base);
    // Align the end of a partial tile to the right. Empty leading lanes
    // start with CRC zero. All nonempty right subtrees have their full size.
    let lane = 2u * t + count;
    var crc = 0xffffffffu;
    if lane >= 511u {
        let i = base + max(lane, 512u) - 512u;
        let first = j.start + i * j.width;
        let size = select(j.width, 2u * j.width, lane >= 512u);
        for (var k = 0u; k < size; k++) {
            crc = advance(2u, crc ^ data[first + k]);
        }
    }
    partial[t] = ~crc;
    workgroupBarrier();
    var p = select(5u, 6u, j.width == 8u);
    for (var d = 1u; d < 256u; d *= 2u) {
        let i = t * (2u * d);
        if i < 256u {
            partial[i] = advance(p, partial[i]) ^ partial[i + d];
        }
        workgroupBarrier();
        p++;
    }
    if t == 0u { sums[wg.x] = partial[0]; }
}
