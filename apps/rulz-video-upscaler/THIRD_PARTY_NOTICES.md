# Third-party notices

RulZ Video Upscaler itself is under the MIT License (see `LICENSE`). It contains work by others, under the licenses below.
It also uses programs and models that are **not** part of it; they are listed at the end.

## The upscaling engine: crisalida-studio

The Python files in `engine/upscaler/` come from the Morpho part (version 1.16.0, commit `8f2eed0`) of
[crisalida-studio](https://github.com/Arturogpj/crisalida-studio) by Crisálida Pictures. They were changed for this app: they
run without a web page and take what they need from the app. Crisálida Pictures did not make this app and does not endorse it.

> MIT License
>
> Copyright (c) 2026 Crisálida Pictures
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

## React

The window is built with `react` 19.2.0, `react-dom` 19.2.0 and `scheduler` 0.27.0
([react.dev](https://react.dev), [source](https://github.com/facebook/react)), all under this license:

> MIT License
>
> Copyright (c) Meta Platforms, Inc. and affiliates.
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

## Lucide icons

The icons in the window are from `lucide-react` 0.544.0 ([lucide.dev](https://lucide.dev),
[source](https://github.com/lucide-icons/lucide)). The app's own icon is drawn after Lucide shapes. License:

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

## Electron and Chromium

The installed app runs on [Electron](https://www.electronjs.org), which contains Chromium and Node.js. Their licenses are in
`LICENSE.electron.txt` and `LICENSES.chromium.html` in the app's install folder.

## Not part of this app: downloaded to your PC when you say yes

Nothing in this section is in this repository or in the setup program. The app downloads it from its makers, or uses the copy
you already have, after you accepted the license. It stays under its own license; the MIT License of this app does not
cover it.

### WanGP

[WanGP](https://github.com/deepbeepmeep/Wan2GP) by DeepBeepMeep does the rendering. It is installed separately under the
[WanGP Community License 2.0](https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt). DeepBeepMeep did not make this
app and does not endorse it.

- Using it is free. An app that uses it must be free too, and must name it, as this section and the app's About page do.
- If you sell a result itself, name WanGP, for example "Made with WanGP".
- Section 10 of its license lists what it may not be used for.
- When the app installs WanGP, it also downloads what WanGP needs, each from its own makers and under its own license:
  Python with [uv](https://github.com/astral-sh/uv), [PyTorch](https://pytorch.org), [FFmpeg](https://ffmpeg.org) and the Python
  packages in WanGP's list.

### The LTX-2.5 models

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) by Lightricks, with its text encoder (made from Google's Gemma 4), its
video and audio parts and the add-ons for refining details and for HDR. WanGP downloads them from
[its own copy on Hugging Face](https://huggingface.co/DeepBeepMeep/LTX-2). They are under the
[LTX-2.x Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). Some points that touch you,
which do not replace the text:

- Companies with a yearly revenue of $10 million or more need a paid license from Lightricks.
- Say that what you make is made with AI.
- Do not make pictures of real people without their consent.
- Do not use the models in a product that competes with Lightricks' own.
