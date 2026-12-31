# Where this folder comes from

The "Morpho" part of [crisalida-studio](https://github.com/Arturogpj/crisalida-studio), version 1.16.0, commit
`8f2eed0`, MIT, Copyright (c) 2026 Crisálida Pictures ([the licence](LICENSE-crisalida-studio.txt)).

| Here | There | What changed |
| --- | --- | --- |
| `ltx_tiled.py` | `refine/ltx_tiled.py` | The Gradio screens, presets, words per window and gallery were taken out. How a render runs comes from `own_job`, set by `../job.py`, not from file names and a settings file. New: plain Euler steps without sound, a start from the clip, and spare frames at the end |
| `hdr_two_phase.py` | `refine/hdr_two_phase.py` | The sampler call and the guides were written again |
| `areas.py` | `refine/area_refine.py`, `refine/tile_prompts_ui.py` | Boxes, soft edges and photos as they were; reading and writing videos moved to `../media.py`, with exact colours |
| `recipes.py` | `refine/tile_prompts_ui.py`, `refine/area_refine.py` | Same models, seed and sizes. The steps are those Lightricks gives for this LoRA instead of Morpho's: one phase at full size, no half-size draft. The model's normal decoder instead of the NAD Diffusion Decoder (HDR keeps that one). The frame rate of the clip is kept instead of 24, and a box's words are cleaned |
| `shots.py` | `refine/shots.py` | The cut finder also finds cuts between dark shots. Shots of any speed; shots left out are read from the original instead of being cut |
| `taomate.py` | `refine/taomate.py` | The render of a whole shot: how it is told, brightened and coloured back, and how pieces go on from each other. Left out: its own pass over faces, remembered people, other H3 models and extra LoRAs. The clip is laid at the size that ends on the chosen one, a shot of a large clip is not cut early, and frames are changed in place to save memory |

`faithful.py` is new and has no counterpart there. `../job.py` does what `refine/runner.py` did, without the page and the finish steps.

Two files also contain work from [LTX-2](https://github.com/Lightricks/LTX-2), Copyright (c) 2025 Lightricks, Apache License 2.0
(its text is in `THIRD_PARTY_NOTICES.md`): `ltx_tiled.py` is a port of `TiledDiffusionModel` to WanGP's LTX code, and
`hdr_two_phase.py` follows the HDR conversion in WanGP's `hdr_ic_lora.py`.
