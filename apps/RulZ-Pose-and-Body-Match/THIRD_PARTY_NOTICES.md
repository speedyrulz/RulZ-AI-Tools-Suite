# Third-Party Notices

The packaged folder for RulZ Pose and Body Match bundles third-party software whose license
texts are copied into its `licenses\` folder at build time, and uses pose and person-detection
model files that are downloaded separately by `Setup models.cmd` (`Setup models.bat` in a source
install).

## Model files

These files are not included in the repository or the packaged folder; `Setup models.cmd`
(`Setup models.bat` in a source install) downloads them (or copies them from an existing local
`models\` folder) and verifies each file's size and SHA-256.

| File | Source URL | Size | Terms | Notes |
| --- | --- | --- | --- | --- |
| `models\nlf\nlf_l_multi_0.3.2.patch6.torchscript` | `https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.patch6.torchscript` | 549,527,206 bytes | Noncommercial research use only (model file); code is MIT | The project's README states that the models are available "for noncommercial research use". The owner decided on 2026-12-06 to use it under those terms on this PC; to be looked at again before the app is given to anyone else. |
| `models\rtmw3d-x\rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | `https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | 369,330,857 bytes | Labelled Apache-2.0 by uploader | Third-party ONNX conversion published on Hugging Face (`Soykaf/RTMW3D-x`). |
| `models\yolox-m-humanart\extracted\20230928\yolox_onnx\yolox_m_8xb8-300e_humanart-c2c7a14a\end2end.onnx` | `https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip` | 94,223,081 bytes (zip); 101,400,344 bytes (unpacked `end2end.onnx`) | Not confirmed | YOLOX-m HumanArt person detector used by RTMW3D-x. Terms must be confirmed before the app is given to anyone else. |

## Bundled software

In the built folder (`dist\RulZ Pose and Body Match\`), license texts are kept under
`licenses\<name>\` (and `licenses\Python\LICENSE.txt` for Python itself).

Versions are those of the build this list was made from. A newer build can hold other versions and
packages: `licenses\_bundled-distributions.txt` in the built folder lists the packages of that build.

| Name | Version | License | License text in built folder | Notes |
| --- | --- | --- | --- | --- |
| Python | 3.12.10 | PSF-2.0 | `licenses\Python\LICENSE.txt` | Python runtime (`python312.dll`) and standard library. |
| OpenSSL | 3 (as shipped with Python 3.12.10) | Apache-2.0 | (no file copied by build) | `libcrypto-3.dll` and `libssl-3.dll` from Python's own `DLLs` folder, used by its `ssl` and `hashlib` modules. Python's `LICENSE.txt` does not cover them, and their license text is not in the folder yet. |
| attrs | 26.1.0 | MIT | `licenses\attrs\` | |
| brotli | 1.2.0 | MIT | `licenses\brotli\` | |
| certifi | 2026.5.20 | MPL-2.0 | `licenses\certifi\` | |
| charset-normalizer | 3.4.7 | MIT | `licenses\charset-normalizer\` | |
| colorama | 0.4.6 | BSD-3-Clause | `licenses\colorama\` | |
| dill | 0.4.1 | BSD-3-Clause | `licenses\dill\` | |
| einops | 0.8.2 | MIT | `licenses\einops\` | |
| filelock | 3.29.1 | MIT | `licenses\filelock\` | |
| fsspec | 2025.12.0 | BSD-3-Clause | `licenses\fsspec\` | |
| idna | 3.18 | BSD-3-Clause | `licenses\idna\` | |
| importlib_metadata | 9.0.1 | Apache-2.0 | `licenses\importlib_metadata\` | |
| Jinja2 | 3.1.6 | BSD-3-Clause | `licenses\Jinja2\` | |
| markdown-it-py | 4.2.0 | MIT | `licenses\markdown-it-py\` | |
| MarkupSafe | 3.0.3 | BSD-3-Clause | `licenses\MarkupSafe\` | |
| mdurl | 0.1.2 | MIT | `licenses\mdurl\` | |
| mpmath | 1.3.0 | BSD-3-Clause | `licenses\mpmath\` | |
| networkx | 3.6.1 | BSD-3-Clause | `licenses\networkx\` | |
| numpy | 2.4.0 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | `licenses\numpy\` | Bundles OpenBLAS (`numpy.libs\libscipy_openblas64_*.dll`, BSD-3-Clause) and LAPACK (BSD-3-Clause-Open-MPI); see `licenses\numpy\`. |
| nvidia-ml-py | 13.610.43 | BSD | (no file copied by build) | Package metadata declares BSD; no license file is included in the installed wheel. |
| onnxruntime-gpu | 1.31.1 | MIT | `licenses\onnxruntime-gpu\` | Includes `onnxruntime.dll` and `onnxruntime_providers_cuda.dll`. |
| opencv-python | 4.13.0.92 | MIT (wrapper); Apache-2.0 (OpenCV) | `licenses\opencv-python\` | Bundles OpenCV (Apache-2.0) and FFmpeg (`cv2\opencv_videoio_ffmpeg4130_64.dll`, LGPL-2.1); see `licenses\opencv-python\`. |
| opencv-python-headless | 4.13.0.92 | MIT (wrapper); Apache-2.0 (OpenCV) | `licenses\opencv-python-headless\` | Shares `cv2\` with `opencv-python`; same OpenCV (Apache-2.0) and FFmpeg (LGPL-2.1) notices in `licenses\opencv-python-headless\`. |
| packaging | 25.0 | Apache-2.0 OR BSD-2-Clause | `licenses\packaging\` | Dual-licensed under Apache-2.0 or BSD-2-Clause. |
| pillow | 12.2.0 | MIT-CMU | `licenses\pillow\` | |
| pillow_heif | 1.8.0 | BSD-3-Clause (source); GPL-2.0 (binary wheel) | `licenses\pillow_heif\` | Binary wheel is GPL-2.0 because it bundles `x265` (`libx265-217-*.dll`, GPL-2.0), along with `libheif` (LGPL-3.0), `libde265` (LGPL-3.0), and MinGW-w64 runtime (`libgcc_s_seh-1-*.dll`, GPL-3.0-with-GCC-exception; `libwinpthread`, MIT and BSD); see `licenses\pillow_heif\`. |
| protobuf | 6.33.2 | BSD-3-Clause | `licenses\protobuf\` | |
| psutil | 7.2.2 | BSD-3-Clause | `licenses\psutil\` | |
| Pygments | 2.20.0 | BSD-2-Clause | `licenses\Pygments\` | |
| pyinstaller | 6.22.3 | GPL-2.0-or-later WITH Bootloader-exception | `licenses\pyinstaller\` | Bootloader is embedded in both `RulZ Pose and Body Match.exe` and `posematch.exe`. The Bootloader Exception allows distributing built executables without GPL restriction on the combined program; run-time hooks and additional run-time modules are Apache-2.0. |
| PySide6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | `licenses\PySide6\` | Python bindings for Qt 6 (used under LGPL-3.0). The wheel only ships `LicenseRef-Qt-Commercial.txt`, so the LGPL-3.0 text itself is not in the folder yet; it must be added before the folder is given to anyone else. |
| PySide6_Addons | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | `licenses\PySide6_Addons\` | Qt 6 add-on modules (LGPL-3.0); see `licenses\PySide6_Addons\`. |
| PySide6_Essentials | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | `licenses\PySide6_Essentials\` | Qt 6 core libraries (`Qt6Core.dll`, `Qt6Gui.dll`, `Qt6Widgets.dll`, `Qt6Quick.dll`, `Qt6Qml.dll`, LGPL-3.0); also bundles `opengl32sw.dll` (license not settled in copied files; see `licenses\PySide6_Essentials\`). |
| PyYAML | 6.0.3 | MIT | `licenses\PyYAML\` | |
| requests | 2.34.2 | Apache-2.0 | `licenses\requests\` | |
| rich | 15.0.0 | MIT | `licenses\rich\` | |
| rtmlib | 0.0.16 | Apache-2.0 | `licenses\rtmlib\` | |
| setuptools | 80.10.2 | MIT | `licenses\setuptools\` | Includes vendored packages whose licenses are in `licenses\setuptools\`. |
| shiboken6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | `licenses\shiboken6\` | Runtime support for PySide6 (LGPL-3.0); see `licenses\shiboken6\`. |
| sympy | 1.14.0 | BSD-3-Clause | `licenses\sympy\` | |
| threadpoolctl | 3.8.0 | BSD-3-Clause | `licenses\threadpoolctl\` | |
| torch | 2.9.1+cu130 | BSD-3-Clause | `licenses\torch\` | Also bundles third-party libraries listed in `licenses\torch\` and NVIDIA CUDA / cuDNN runtime libraries inside `_internal\torch\lib\` (`cublas*`, `cufft*`, `cudnn*`, `cusparse*`, `cusolver*`, `curand*`, `nvrtc*`, `nvJitLink*`, `nvperf_host.dll`), which are distributed under NVIDIA's own terms (see `licenses\torch\`). |
| torchvision | 0.24.1+cu130 | BSD-3-Clause | `licenses\torchvision\` | |
| tqdm | 4.68.3 | MPL-2.0 AND MIT | `licenses\tqdm\` | |
| typing_extensions | 4.16.0 | PSF-2.0 | `licenses\typing_extensions\` | |
| urllib3 | 2.7.0 | MIT | `licenses\urllib3\` | |
| wheel | 0.46.3 | MIT | `licenses\wheel\` | |
| zipp | 4.1.0 | MIT | `licenses\zipp\` | |

## Pose skeleton drawing

`posematch\skeleton.py` draws the OpenPose picture that ControlNet reads. The point order, the 17 limb
pairs, the 18 colours, the shapes and their sizes are taken from the body-pose drawing code of
[ControlNet](https://github.com/lllyasviel/ControlNet) (`annotator/openpose/util.py`) and
[controlnet_aux](https://github.com/huggingface/controlnet_aux) (`src/controlnet_aux/open_pose/util.py`),
both under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The function itself is
written for this app and differs from theirs.

## Icons

The icons are drawn from the path data of [Lucide](https://lucide.dev) (lucide-react 0.544.0), copied
into `posematch\ui\theme.py`, under the ISC License, and the MIT License for the parts derived from
Feather (the package's LICENSE file):

> ISC License
>
> Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2023 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2025.
>
> Permission to use, copy, modify, and/or distribute this software for any
> purpose with or without fee is hereby granted, provided that the above
> copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
> WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
> MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
> ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
> WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
> ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
> OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
>
> ---
>
> The MIT License (MIT) (for portions derived from Feather)
>
> Copyright (c) 2013-2023 Cole Bemis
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
