/* @ts-self-types="./reel_wasm.d.ts" */

/**
 * WebAssembly decoder for AtlasLC (`WSA1`) object-centric 3D Gaussian Splatting containers.
 *
 * Backed by the `#![no_std]` pure-Rust `ruzstd` and `rANS` plane decoders in
 * `sub-windsplat-core::atlas` (zero `unsafe` code, zero C dependencies).
 */
export class AtlasDecoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        AtlasDecoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_atlasdecoder_free(ptr, 0);
    }
    /**
     * 2D attribute atlas height in texels.
     * @returns {number}
     */
    atlas_height() {
        const ret = wasm.atlasdecoder_atlas_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * 2D attribute atlas width in texels.
     * @returns {number}
     */
    atlas_width() {
        const ret = wasm.atlasdecoder_atlas_width(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Bounding-box center `[cx, cy, cz]` in metres (`Float32Array`).
     * @returns {Float32Array}
     */
    center_xyz_m() {
        const ret = wasm.atlasdecoder_center_xyz_m(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Whether compact 24-bit rotation planes are used (`FLAG_COMPACT_ROT_8BIT`).
     * @returns {boolean}
     */
    compact_rot() {
        const ret = wasm.atlasdecoder_compact_rot(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Decode full SH0 Gaussian attributes into a flat `Float32Array` (`14 * splat_count` floats:
     * `[px, py, pz, sx, sy, sz, rw, rx, ry, rz, opacity, dc_r, dc_g, dc_b]` per splat).
     * @returns {Float32Array}
     */
    decode_attributes() {
        const ret = wasm.atlasdecoder_decode_attributes(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode quantized 2D attribute planes into contiguous little-endian `u32` words
     * (`Uint32Array`) ready for direct upload into `atlas_unpack.wgsl`.
     * @returns {Uint32Array}
     */
    decode_gpu_plane_words() {
        const ret = wasm.atlasdecoder_decode_gpu_plane_words(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode and pack all splats into a flat `Uint32Array` (`4 * splat_count` `u32` words)
     * bit-identical to `sub-windsplat-wgpu`'s `atlas_unpack.wgsl` `array<vec4<u32>>` layout.
     * @returns {Uint32Array}
     */
    decode_packed_splats() {
        const ret = wasm.atlasdecoder_decode_packed_splats(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode Gaussian means into a flat `Float32Array` (`3 * splat_count` floats:
     * `[x, y, z, ...]`, metres).
     * @returns {Float32Array}
     */
    decode_positions() {
        const ret = wasm.atlasdecoder_decode_positions(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode raw post-entropy `W x H` attribute plane residuals into contiguous little-endian
     * `u32` words (`Uint32Array`) ready for direct GPU 2D inverse prediction via
     * `atlas_unpredict.wgsl` (zero CPU 2D unpredict).
     * @returns {Uint32Array}
     */
    decode_raw_gpu_plane_words() {
        const ret = wasm.atlasdecoder_decode_raw_gpu_plane_words(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Container feature/codec flags bitmask (`FLAG_HAS_SH1`, `FLAG_COMPACT_ROT_8BIT`,
     * `FLAG_ZSTD_PLANES`, `FLAG_RANS_PLANES`).
     * @returns {number}
     */
    flags() {
        const ret = wasm.atlasdecoder_flags(this.__wbg_ptr);
        return ret;
    }
    /**
     * `WSA1` container format version (`1`).
     * @returns {number}
     */
    format_version() {
        const ret = wasm.atlasdecoder_format_version(this.__wbg_ptr);
        return ret;
    }
    /**
     * Whether degree-1 spherical harmonics planes are present (`FLAG_HAS_SH1`).
     * @returns {boolean}
     */
    has_sh1() {
        const ret = wasm.atlasdecoder_has_sh1(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Parse and validate a `WSA1` atlas container from raw bytes (header, CRC32C, and plane table).
     *
     * Takes ownership of the transferred `Uint8Array` buffer directly.
     * @param {Uint8Array | number[]} bytes
     */
    constructor(bytes) {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.atlasdecoder_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        AtlasDecoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Per-plane 2D predictor IDs (`17` entries indexed by `GPU_PLANE_*`:
     * `0=RAW, 1=LEFT_DELTA, 2=MED_2D, 3=PAETH_2D`) for `atlas_unpredict.wgsl` (`Uint32Array`).
     * @returns {Uint32Array}
     */
    plane_predictors() {
        const ret = wasm.atlasdecoder_plane_predictors(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Position quantization bit depth (`12..=16`).
     * @returns {number}
     */
    pos_bits() {
        const ret = wasm.atlasdecoder_pos_bits(this.__wbg_ptr);
        return ret;
    }
    /**
     * Metric position bounding box `[min_x, min_y, min_z, max_x, max_y, max_z]` (`Float32Array`).
     * @returns {Float32Array}
     */
    pos_bounds() {
        const ret = wasm.atlasdecoder_pos_bounds(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Bounding sphere radius from the bounding-box center in metres.
     * @returns {number}
     */
    radius_m() {
        const ret = wasm.atlasdecoder_radius_m(this.__wbg_ptr);
        return ret;
    }
    /**
     * Attribute dequantization bounds `[scale_log_min, scale_log_max, sh_min, sh_max, opacity_min, opacity_max]` (`Float32Array`).
     * @returns {Float32Array}
     */
    scale_sh_bounds() {
        const ret = wasm.atlasdecoder_scale_sh_bounds(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Number of 3D Gaussians stored in the atlas.
     * @returns {number}
     */
    splat_count() {
        const ret = wasm.atlasdecoder_splat_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Decompress and verify all planes in the `WSA1` container.
     */
    verify() {
        const ret = wasm.atlasdecoder_verify(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) AtlasDecoder.prototype[Symbol.dispose] = AtlasDecoder.prototype.free;

/**
 * Incremental WebAssembly streaming decoder for progressive LOD `WSAP` containers.
 *
 * Push arbitrary HTTP / MoQ byte chunks via [`Self::push_chunk`]; as soon as Layer 0
 * arrives and passes CRC-32C validation, callers can decode and render Layer 0 immediately
 * while refinement layers continue downloading. Backed by pure-Rust `ruzstd` + `rANS`
 * with zero `unsafe` code.
 */
export class ProgressiveAtlasDecoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ProgressiveAtlasDecoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_progressiveatlasdecoder_free(ptr, 0);
    }
    /**
     * Total number of CRC-verified layers received so far (`0..=layer_count`).
     * @returns {number}
     */
    completed_layer_count() {
        const ret = wasm.progressiveatlasdecoder_completed_layer_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Decode completed layer `layer_idx` SH0 attributes into `14 * N` `f32` (`Float32Array`).
     * @param {number} layer_idx
     * @returns {Float32Array}
     */
    decode_layer_attributes(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_decode_layer_attributes(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode completed layer `layer_idx` directly into packed `4 * N` `u32` splats (`Uint32Array`).
     * @param {number} layer_idx
     * @returns {Uint32Array}
     */
    decode_layer_packed_splats(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_decode_layer_packed_splats(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode completed layer `layer_idx` positions into `3 * N` `f32` (`Float32Array`).
     * @param {number} layer_idx
     * @returns {Float32Array}
     */
    decode_layer_positions(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_decode_layer_positions(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Decode raw post-entropy `W x H` plane words (`Uint32Array`) for completed layer `layer_idx`
     * ready for GPU `atlas_unpredict.wgsl`.
     * @param {number} layer_idx
     * @returns {Uint32Array}
     */
    decode_layer_raw_gpu_plane_words(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_decode_layer_raw_gpu_plane_words(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Whether the `WSAP` header and layer table have been received and verified.
     * @returns {boolean}
     */
    has_header() {
        const ret = wasm.progressiveatlasdecoder_has_header(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Compact `Uint32Array` summary of the parsed `WSAP` header:
     * `[version, layer_count, flags, total_splat_count, total_bytes, base_flags, pos_bits,
     *   layer0_splats, layer0_bytes, ...]`.
     * @returns {Uint32Array}
     */
    header_info() {
        const ret = wasm.progressiveatlasdecoder_header_info(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Whether all layers of the `WSAP` stream have arrived and passed CRC-32C validation.
     * @returns {boolean}
     */
    is_complete() {
        const ret = wasm.progressiveatlasdecoder_is_complete(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Embedded `WSA1` header geometry `[atlas_width, atlas_height, splat_count, flags, pos_bits]`
     * for completed layer `layer_idx`.
     * @param {number} layer_idx
     * @returns {Uint32Array}
     */
    layer_atlas_dimensions(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_layer_atlas_dimensions(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Number of layers declared in the `WSAP` header (`0` until header arrives).
     * @returns {number}
     */
    layer_count() {
        const ret = wasm.progressiveatlasdecoder_layer_count(this.__wbg_ptr);
        return ret;
    }
    /**
     * Metric position bounds `[min_x, min_y, min_z, max_x, max_y, max_z]` for completed layer `layer_idx`.
     * @param {number} layer_idx
     * @returns {Float32Array}
     */
    layer_pos_bounds(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_layer_pos_bounds(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * 17-element `Uint32Array` of 2D predictor IDs for `atlas_unpredict.wgsl` on completed layer `layer_idx`.
     * @param {number} layer_idx
     * @returns {Uint32Array}
     */
    layer_predictors(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_layer_predictors(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Attribute dequantization bounds `[scale_log_min, scale_log_max, sh_min, sh_max, opacity_min, opacity_max]`
     * for completed layer `layer_idx`.
     * @param {number} layer_idx
     * @returns {Float32Array}
     */
    layer_scale_sh_bounds(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_layer_scale_sh_bounds(this.__wbg_ptr, layer_idx);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Splat count in layer `layer_idx`.
     * @param {number} layer_idx
     * @returns {number}
     */
    layer_splat_count(layer_idx) {
        const ret = wasm.progressiveatlasdecoder_layer_splat_count(this.__wbg_ptr, layer_idx);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Create a new empty progressive `WSAP` stream decoder.
     */
    constructor() {
        const ret = wasm.progressiveatlasdecoder_new();
        this.__wbg_ptr = ret;
        ProgressiveAtlasDecoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Push the next downloaded byte chunk into the stream.
     *
     * Returns the number of CRC-verified layers ready to decode.
     * @param {Uint8Array | number[]} chunk
     * @returns {number}
     */
    push_chunk(chunk) {
        const ptr0 = passArray8ToWasm0(chunk, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.progressiveatlasdecoder_push_chunk(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Number of unconsumed layers queued for [`Self::take_next_layer_bytes`].
     * @returns {number}
     */
    ready_layer_count() {
        const ret = wasm.progressiveatlasdecoder_ready_layer_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Pop the next ready embedded `WSA1` layer payload bytes from the streaming queue.
     * @returns {Uint8Array | undefined}
     */
    take_next_layer_bytes() {
        const ret = wasm.progressiveatlasdecoder_take_next_layer_bytes(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * Total stream byte size (`0` until header arrives).
     * @returns {number}
     */
    total_bytes() {
        const ret = wasm.progressiveatlasdecoder_total_bytes(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Total splat count across all layers (`0` until header arrives).
     * @returns {number}
     */
    total_splat_count() {
        const ret = wasm.progressiveatlasdecoder_total_splat_count(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) ProgressiveAtlasDecoder.prototype[Symbol.dispose] = ProgressiveAtlasDecoder.prototype.free;

export class ReelDecoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReelDecoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reeldecoder_free(ptr, 0);
    }
    /**
     * Return an independent buffer, safe to transfer out of the worker.
     * @param {number} index
     * @returns {Uint8Array}
     */
    decode(index) {
        const ret = wasm.reeldecoder_decode(this.__wbg_ptr, index);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Read-only view into the seek cache. Obtain the size with raw_bytes
     * first, then consume synchronously before another Wasm call, memory
     * growth or destruction. Prefer decode for an owned JavaScript copy.
     * @param {number} index
     * @returns {number}
     */
    decode_ptr(index) {
        const ret = wasm.reeldecoder_decode_ptr(this.__wbg_ptr, index);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * @param {number} tick
     * @returns {number}
     */
    find(tick) {
        const ret = wasm.reeldecoder_find(this.__wbg_ptr, tick);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Prepare an inverse batch, including any necessary out-of-range keys.
     * @param {number} first
     * @param {number} end
     * @returns {ReelGpuBatch}
     */
    gpu_batch(first, end) {
        const ret = wasm.reeldecoder_gpu_batch(this.__wbg_ptr, first, end);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ReelGpuBatch.__wrap(ret[0]);
    }
    /**
     * @param {number} first
     * @param {number} end
     * @returns {boolean}
     */
    has_ordered(first, end) {
        const ret = wasm.reeldecoder_has_ordered(this.__wbg_ptr, first, end);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] !== 0;
    }
    /**
     * Ten u32 words per row. Frame, hold, count, key, coding, CRC, then the
     * four IEEE-754 lens words. Transfer the table once when opening a clip.
     * @returns {Uint32Array}
     */
    index() {
        const ret = wasm.reeldecoder_index(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Open and validate the directory of a SplatReel clip.
     * @param {Uint8Array | number[]} bytes
     */
    constructor(bytes) {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reeldecoder_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        ReelDecoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * [stride, width, height, fps numerator, fps denominator, group].
     * @returns {Uint32Array}
     */
    options() {
        const ret = wasm.reeldecoder_options(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Byte length of the requested records, excluding any external keys.
     * @param {number} first
     * @param {number} end
     * @returns {number}
     */
    raw_bytes(first, end) {
        const ret = wasm.reeldecoder_raw_bytes(this.__wbg_ptr, first, end);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
}
if (Symbol.dispose) ReelDecoder.prototype[Symbol.dispose] = ReelDecoder.prototype.free;

export class ReelEncoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReelEncoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reelencoder_free(ptr, 0);
    }
    /**
     * Append one fitted drawing. The native planner validates the timeline,
     * floating-point metadata and record sizes on finish.
     * @param {Uint8Array | number[]} records
     * @param {number} frame
     * @param {number} hold
     * @param {boolean} cut
     * @param {Float32Array | number[]} lens
     */
    add(records, frame, hold, cut, lens) {
        const val3 = +frame;
        const val4 = +hold;
        const val5 = +cut;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray8ToWasm0(records, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(lens, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.reelencoder_add(this.__wbg_ptr, ptr0, len0, val3, val4, val5, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {Uint8Array}
     */
    finish() {
        const ret = wasm.reelencoder_finish(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {Uint8Array}
     */
    finish_best() {
        const ret = wasm.reelencoder_finish_best(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {Uint8Array | number[]} field
     * @returns {Uint8Array}
     */
    finish_best_with_field(field) {
        const ptr0 = passArray8ToWasm0(field, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelencoder_finish_best_with_field(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * @returns {Uint8Array}
     */
    finish_human() {
        const ret = wasm.reelencoder_finish_human(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {Uint8Array | number[]} field
     * @returns {Uint8Array}
     */
    finish_human_with_field(field) {
        const ptr0 = passArray8ToWasm0(field, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelencoder_finish_human_with_field(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * Prepare an ordered clip for GPU playback on a machine without a GPU.
     * @returns {Uint8Array}
     */
    finish_ordered() {
        const ret = wasm.reelencoder_finish_ordered(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {Uint8Array | number[]} field
     * @returns {Uint8Array}
     */
    finish_with_field(field) {
        const ptr0 = passArray8ToWasm0(field, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelencoder_finish_with_field(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * Prepare a batch for the ordered WebGPU profile.
     * @param {number} first
     * @returns {ReelGpuBatch}
     */
    gpu_batch(first) {
        const ret = wasm.reelencoder_gpu_batch(this.__wbg_ptr, first);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ReelGpuBatch.__wrap(ret[0]);
    }
    /**
     * Build a single directory for this many drawings, including across
     * multiple bounded uploads.
     * @returns {ReelGpuWriter}
     */
    gpu_writer() {
        const ret = wasm.reelencoder_gpu_writer(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ReelGpuWriter.__wrap(ret[0]);
    }
    /**
     * The compressed prediction field shared by all workers.
     * @returns {Uint8Array}
     */
    learn_field() {
        const ret = wasm.reelencoder_learn_field(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Number of drawings awaiting encoding.
     * @returns {number}
     */
    len() {
        const ret = wasm.reelencoder_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} stride
     * @param {number} width
     * @param {number} height
     * @param {number} fps_num
     * @param {number} fps_den
     * @param {number} group
     */
    constructor(stride, width, height, fps_num, fps_den, group) {
        const ret = wasm.reelencoder_new(stride, width, height, fps_num, fps_den, group);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        ReelEncoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) ReelEncoder.prototype[Symbol.dispose] = ReelEncoder.prototype.free;

export class ReelGpuBatch {
    static __wrap(ptr) {
        const obj = Object.create(ReelGpuBatch.prototype);
        obj.__wbg_ptr = ptr;
        ReelGpuBatchFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReelGpuBatchFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reelgpubatch_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    end() {
        const ret = wasm.reelgpubatch_end(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Uint8Array}
     */
    input() {
        const ret = wasm.reelgpubatch_input(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @returns {number}
     */
    input_len() {
        const ret = wasm.reelgpubatch_input_len(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Read-only span for a synchronous WebGPU upload. Consume immediately,
     * before another Wasm call, memory growth or freeing this batch.
     * @returns {number}
     */
    input_ptr() {
        const ret = wasm.reelgpubatch_input_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Uint32Array}
     */
    jobs() {
        const ret = wasm.reelgpubatch_jobs(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @param {Uint8Array | number[]} result
     * @returns {Uint8Array}
     */
    pack(result) {
        const ptr0 = passArray8ToWasm0(result, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelgpubatch_pack(this.__wbg_ptr, ptr0, len0);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v2 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v2;
    }
    /**
     * @param {Uint8Array | number[]} result
     * @returns {number}
     */
    verify(result) {
        const ptr0 = passArray8ToWasm0(result, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelgpubatch_verify(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * @param {Uint32Array | number[]} sums
     * @returns {number}
     */
    verify_tiles(sums) {
        const ptr0 = passArray32ToWasm0(sums, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelgpubatch_verify_tiles(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
}
if (Symbol.dispose) ReelGpuBatch.prototype[Symbol.dispose] = ReelGpuBatch.prototype.free;

export class ReelGpuWriter {
    static __wrap(ptr) {
        const obj = Object.create(ReelGpuWriter.prototype);
        obj.__wbg_ptr = ptr;
        ReelGpuWriterFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReelGpuWriterFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reelgpuwriter_free(ptr, 0);
    }
    /**
     * @param {ReelGpuBatch} batch
     * @param {Uint8Array | number[]} planes
     */
    append(batch, planes) {
        _assertClass(batch, ReelGpuBatch);
        const ptr0 = passArray8ToWasm0(planes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reelgpuwriter_append(this.__wbg_ptr, batch.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {Uint8Array}
     */
    finish() {
        const ptr = this.__destroy_into_raw();
        const ret = wasm.reelgpuwriter_finish(ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
}
if (Symbol.dispose) ReelGpuWriter.prototype[Symbol.dispose] = ReelGpuWriter.prototype.free;

/**
 * Assemble encoded groups without decoding them a second time.
 */
export class ReelJoiner {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReelJoinerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reeljoiner_free(ptr, 0);
    }
    /**
     * @param {Uint8Array | number[]} part
     */
    add(part) {
        const ptr0 = passArray8ToWasm0(part, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.reeljoiner_add(this.__wbg_ptr, ptr0, len0);
    }
    /**
     * @returns {Uint8Array}
     */
    finish() {
        const ret = wasm.reeljoiner_finish(this.__wbg_ptr);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    constructor() {
        const ret = wasm.reeljoiner_new();
        this.__wbg_ptr = ret;
        ReelJoinerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) ReelJoiner.prototype[Symbol.dispose] = ReelJoiner.prototype.free;

/**
 * WebAssembly streaming random-access WindSplat (`WSP2`–`WSP6`) decoder.
 */
export class WspDecoder {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WspDecoderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wspdecoder_free(ptr, 0);
    }
    /**
     * Decode drawing `index` into raw little-endian splat record bytes.
     * @param {number} index
     * @returns {Uint8Array}
     */
    decode(index) {
        const ret = wasm.wspdecoder_decode(this.__wbg_ptr, index);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Number of drawings stored in the stream.
     * @returns {number}
     */
    drawing_count() {
        const ret = wasm.wspdecoder_drawing_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Hold duration in ticks of drawing `index`.
     * @param {number} index
     * @returns {number}
     */
    drawing_hold(index) {
        const ret = wasm.wspdecoder_drawing_hold(this.__wbg_ptr, index);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Number of splat records in drawing `index`.
     * @param {number} index
     * @returns {number}
     */
    drawing_record_count(index) {
        const ret = wasm.wspdecoder_drawing_record_count(this.__wbg_ptr, index);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Starting timeline tick of drawing `index`.
     * @param {number} index
     * @returns {number}
     */
    drawing_tick(index) {
        const ret = wasm.wspdecoder_drawing_tick(this.__wbg_ptr, index);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Locate the drawing index covering timeline `tick`.
     * @param {number} tick
     * @returns {number}
     */
    find(tick) {
        const ret = wasm.wspdecoder_find(this.__wbg_ptr, tick);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return ret[0] >>> 0;
    }
    /**
     * Container format version (`2..=6`).
     * @returns {number}
     */
    format_version() {
        const ret = wasm.wspdecoder_format_version(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Timeline ticks per second denominator.
     * @returns {number}
     */
    fps_den() {
        const ret = wasm.wspdecoder_fps_den(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Timeline ticks per second numerator.
     * @returns {number}
     */
    fps_num() {
        const ret = wasm.wspdecoder_fps_num(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Registration grid height in pixels.
     * @returns {number}
     */
    height() {
        const ret = wasm.wspdecoder_height(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Parse and validate a WindSplat (`WSP2`–`WSP6`) container from raw bytes.
     *
     * Takes ownership of the transferred `Uint8Array` buffer directly (zero extra clone).
     * @param {Uint8Array | number[]} bytes
     */
    constructor(bytes) {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wspdecoder_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WspDecoderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Record byte stride (`16` for registered splats, `32` for ordered splats).
     * @returns {number}
     */
    stride() {
        const ret = wasm.wspdecoder_stride(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Decode and CRC-verify every drawing in the stream.
     */
    verify() {
        const ret = wasm.wspdecoder_verify(this.__wbg_ptr);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Registration grid width in pixels.
     * @returns {number}
     */
    width() {
        const ret = wasm.wspdecoder_width(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) WspDecoder.prototype[Symbol.dispose] = WspDecoder.prototype.free;

/**
 * Fit RGBA8 with optional x, y, sigma triples, a registered reference
 * and a grayscale detail mask. Pass empty arrays for absent guides.
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | number[]} rgba
 * @param {Float32Array | number[]} landmarks
 * @param {Uint8Array | number[]} reference
 * @param {Uint8Array | number[]} focus
 * @returns {Uint8Array}
 */
export function fit_human(width, height, rgba, landmarks, reference, focus) {
    const val5 = +width;
    const val6 = +height;
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
    try {
        ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF32ToWasm0(landmarks, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArray8ToWasm0(reference, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        ptr3 = passArray8ToWasm0(focus, wasm.__wbindgen_malloc);
        len3 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.fit_human(val5, val6, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v7 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v7;
}

/**
 * Project current-frame colors onto the sparse, tracked facial surface.
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | number[]} rgba
 * @param {Uint8Array | number[]} head
 * @param {Float32Array | number[]} lens
 * @returns {Uint8Array}
 */
export function fit_portrait(width, height, rgba, head, lens) {
    const val4 = +width;
    const val5 = +height;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray8ToWasm0(head, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF32ToWasm0(lens, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.fit_portrait(val4, val5, ptr0, len0, ptr1, len1, ptr2, len2);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v6 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v6;
}

/**
 * Back-project fitted cells at optical-axis depth in millimetres.
 * @param {number} width
 * @param {number} height
 * @param {Uint8Array | number[]} rgba
 * @param {Uint16Array | number[]} depth
 * @param {Float32Array | number[]} lens
 * @param {Float32Array | number[]} landmarks
 * @param {Uint8Array | number[]} reference
 * @param {Uint8Array | number[]} focus
 * @returns {Uint8Array}
 */
export function fit_scene(width, height, rgba, depth, lens, landmarks, reference, focus) {
    const val7 = +width;
    const val8 = +height;
    let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5;
    try {
        ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArray16ToWasm0(depth, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF32ToWasm0(lens, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
        ptr3 = passArrayF32ToWasm0(landmarks, wasm.__wbindgen_malloc);
        len3 = WASM_VECTOR_LEN;
        ptr4 = passArray8ToWasm0(reference, wasm.__wbindgen_malloc);
        len4 = WASM_VECTOR_LEN;
        ptr5 = passArray8ToWasm0(focus, wasm.__wbindgen_malloc);
        len5 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr5) { wasm.__wbindgen_free(ptr5, len5 * 1, 1); }
        if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
        if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 2, 2); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
        throw e;
    }
    const ret = wasm.fit_scene(val7, val8, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5);
    if (ret[3]) {
        throw takeFromExternrefTable0(ret[2]);
    }
    var v9 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
    return v9;
}

/**
 * @returns {Uint32Array}
 */
export function reel_crc_tables() {
    const ret = wasm.reel_crc_tables();
    var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
    wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
    return v1;
}

/**
 * Return the `sub-windsplat-wasm` crate version string.
 * @returns {string}
 */
export function version() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.version();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_a69a1cfc42edeaa0: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./reel_wasm_bg.js": import0,
    };
}

const AtlasDecoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_atlasdecoder_free(ptr, 1));
const ProgressiveAtlasDecoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_progressiveatlasdecoder_free(ptr, 1));
const ReelDecoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reeldecoder_free(ptr, 1));
const ReelEncoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reelencoder_free(ptr, 1));
const ReelGpuBatchFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reelgpubatch_free(ptr, 1));
const ReelGpuWriterFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reelgpuwriter_free(ptr, 1));
const ReelJoinerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reeljoiner_free(ptr, 1));
const WspDecoderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wspdecoder_free(ptr, 1));

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    if (len <= 12) {
        const mem = getUint8ArrayMemory0();
        const end = ptr + len;
        let str = '';
        let i = ptr;
        for (; i + 4 <= end; i += 4) {
            const a = mem[i], b = mem[i + 1], c = mem[i + 2], d = mem[i + 3];
            if ((a | b | c | d) > 0x7F) break;
            str += String.fromCharCode(a, b, c, d);
        }
        for (; i < end; i++) {
            if (mem[i] > 0x7F) break;
            str += String.fromCharCode(mem[i]);
        }
        if (i === end) return str;
    }
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat32ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('reel_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
