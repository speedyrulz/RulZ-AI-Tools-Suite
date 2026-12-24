# Vendored Stable Audio 3 code

Copied on 2026-11-29 from github.com/Stability-AI/stable-audio-3, commit `4007b6f`, folder `stable_audio_3/`. The
folder layout is kept (this `vendor/` folder stands for `stable_audio_3/`), so the files stay recognisable and their
relative imports work unchanged.

| Files | What they are |
| --- | --- |
| `models/dit.py`, `models/transformer.py`, `models/blocks.py`, `models/diffusion.py`, `models/utils.py` | the DiT and its conditioned wrapper |
| `models/autoencoders.py`, `models/pretransforms.py`, `models/bottleneck.py`, `inference/audio_utils.py`, `data/utils.py` | SAME (the codec) and the audio helpers it uses |
| `models/conditioners.py` | the T5Gemma and number conditioners, MultiConditioner |
| `models/inpainting.py` | the training inpainting masks |
| `models/lora/model.py`, `models/lora/utils.py`, `models/lora/loader.py`, `models/lora/__init__.py` | the LoRA / DoRA parametrizations, their save and load helpers, the official LoRA loader |
| `inference/sampling.py`, `inference/distribution_shift.py` | the samplers, the timestep sampler and the length-based timestep shift |
| `factory.py`, `loading_utils.py`, `verbose.py` | building the models from `model_config.json`, loading weights |
| `training_utils.py` | four functions of `training/utils.py`: `resize_padding_mask`, `create_augmented_padding_mask`, `compute_normalized_mse`, `compute_masked_loss` |

Not vendored: `training/diffusion.py` (the PyTorch Lightning wrapper; its `training_step` is reproduced in `../stage.py`:
`make_example`, `predict`, `flow_loss`, `reference_timesteps`, and checked against the original by
`tools/sa3_golden.py`), `data/dataset.py` (the crop and padding logic is reproduced in `StableAudio3Stage.make_example`),
`model.py` (`StableAudioModel.generate`'s prompt path is reproduced in `StableAudio3Stage.adapted_wave`),
`models/lora/bake_dora.py`, `model_configs.py`, `cli.py`, `interface/` and `optimized/`.

## Local edits

Every edit is marked `RulZ edit` in the code, except the line endings and the import paths.

- All files: CRLF line endings converted to LF.
- `models/diffusion.py`, `factory.py`, `loading_utils.py`: the absolute `stable_audio_3.` imports made relative.
- `factory.py`: `create_diffusion_cond_from_config` takes `with_pretransform` (False builds no SAME; the min input
  length is then read from the config) and `conditioner_types` (a caller may build a conditioner type itself, used to
  feed the prompt conditioner cached T5Gemma output); `create_multi_conditioner_from_conditioning_config` takes
  `conditioner_types`.
- `models/utils.py`: the two module-level `torch._dynamo.config` assignments are left out (they changed every
  `torch.compile` in the process); `compile` still only compiles with `ENABLE_TORCH_COMPILE=1`.
- `models/dit.py`: the LoRA interval code runs only when an interval, a layer filter or per-LoRA settings are given; with
  the defaults every layer is on already.
- `models/autoencoders.py`, `models/pretransforms.py`, `inference/audio_utils.py`, `data/utils.py`: torchaudio is
  imported only where it is used (resampling, oversampling, loudness), so the modules load without it. This app feeds
  44.1 kHz audio and never takes those paths.
- `models/inpainting.py`: `random_inpaint_mask` and `_generate_random_spans_mask` take an optional `rng` (a
  `random.Random`); without one they use the module `random` as before.
- `models/lora/model.py`: the DoRA and BoRA forwards pass the base weight's norm to `_blend_magnitude` as a callable, so
  it is not computed at strength 1, where it is not used.
- `inference/sampling.py`: `truncated_logistic_normal_rescaled` takes an optional `generator`.

## Licences

The Stable Audio 3 code is MIT licensed:

```
MIT License

Copyright (c) 2026 Stability AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`models/transformer.py` says parts of it are copied and modified from lucidrains' x-transformers (MIT); the upstream
repository does not ship the `LICENSES/LICENSE_XTRANSFORMERS.txt` it names.

The model weights are not part of this code: they are under the Stability AI Community License (https://stability.ai/license),
and the T5Gemma text encoder under the Gemma Terms of Use (https://ai.google.dev/gemma/terms). Powered by Stability AI.
