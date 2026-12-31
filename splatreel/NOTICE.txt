# Credits and licenses

SplatReel is derived from [SubWindSplat](https://github.com/sub-net/SubWindSplat)
at commit `117bc252fb487ea84fb2f31fd652204d93f771b4`. The original copyright
notice, exclusions and terms are in [MITNC-1.1](LICENSE)
(`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). The native SplatReel
codec, CLI and documentation are distributed under the same license.

SubWindSplat is a bit-exact Rust re-implementation of the **WindSplat** (`WSP2`–`WSP6`, `v0.6.0`) lossless animated splat container format and codec (<https://github.com/waltwildwest/wind-splat>), originally developed by the WindSplat contributors under the MIT license:

> MIT License
>
> Copyright (c) 2026 WindSplat contributors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Third-party components

Depending on enabled Cargo features, builds may incorporate:

| Component | Purpose | License |
|---|---|---|
| [Zstandard](https://github.com/facebook/zstd) via `zstd-safe` / `zstd-sys` | Optional native C Zstandard backend (`zstd` feature) | BSD 3-Clause |
| [ruzstd](https://github.com/KillingSpark/zstd-rs) | Optional pure-Rust `#![no_std]` Zstandard decoder (`ruzstd` feature) | MIT |
| [crc32fast](https://github.com/srijs/rust-crc32fast) | SIMD-accelerated IEEE CRC-32 checksums | MIT OR Apache-2.0 |
| [rayon](https://github.com/rayon-rs/rayon) | Optional data-parallel encoding (`rayon` feature) | MIT OR Apache-2.0 |
| [cudarc](https://github.com/chelsea0x3b/cudarc) | Optional NVIDIA driver and NVRTC bindings | MIT OR Apache-2.0 |
| [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) | WebAssembly bindings | MIT OR Apache-2.0 |

### Player and examples

The [gallery](https://github.com/HaileyStorm/SplatReel/tree/main/demo) includes two
original procedural animations and a portrait fitted from synthetic video
by Google LLC (GNM Team), Apache 2.0. The gallery includes changes and
attribution in `assets/NOTICE.txt`, the source license in
`assets/Apache-2.0.txt` and notices for the WebAssembly dependencies in
`third-party.txt`. The Portrait thumbnail plays an unmodified copy of
the [synthetic source video](https://github.com/google/GNM/tree/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/video/set_02).
The gallery contains no audio.

### Optional portrait fitting

The fitting tools support the [GNM v4 Lite](https://huggingface.co/sayakaaiart/gnm-v4-lite/tree/5c626890145ff9773ec131a3516e336d206893e8)
parameter estimator by GNM Tracker contributors. It includes derivatives of
Google LLC's GNM Head v4 and GLR-Small models (Apache-2.0) and a YuNet face
detector (copyright 2020 Shiqi Yu, MIT). Keep the bundle's LICENSE, NOTICE,
`licenses/GNM.txt` and `licenses/YuNet.txt` with any local copy. The repository
includes no model weights. [ONNX Runtime](https://github.com/microsoft/onnxruntime)
(MIT), [NumPy](https://github.com/numpy/numpy) (BSD-3-Clause) and
[OpenCV](https://github.com/opencv/opencv) (Apache-2.0) are optional runtime
dependencies of the fitting tools.

### Subject and depth guides

The optional [guide adapters](docs/guides.md) use Meta's
[EdgeTAM](https://huggingface.co/facebook/EdgeTAM), the
[Transformers conversion](https://huggingface.co/yonigozlan/EdgeTAM-hf),
[video ONNX exports](https://huggingface.co/jax-image-tools/edgetam-video-onnx)
and the [Depth Anything V2 Small ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small).
The comparison uses Meta's [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny).
These checkpoints are labeled Apache 2.0 by their publishers and are
obtained separately. The static fitter includes ONNX Runtime Web 1.31.1
with its license and third-party notices under `runtime/ort/`.

### Zstandard BSD 3-Clause License

> BSD License
>
> For Zstandard software
>
> Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification,
> are permitted provided that the following conditions are met:
>
>  * Redistributions of source code must retain the above copyright notice, this
>    list of conditions and the following disclaimer.
>
>  * Redistributions in binary form must reproduce the above copyright notice,
>    this list of conditions and the following disclaimer in the documentation
>    and/or other materials provided with the distribution.
>
>  * Neither the name Facebook, nor Meta, nor the names of its contributors may
>    be used to endorse or promote products derived from this software without
>    specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
> ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
> ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
> (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
> ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
> SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
