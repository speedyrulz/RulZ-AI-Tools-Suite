# RulZ Music Trainer

Train LoRAs for ACE-Step 1.5 (2B) from a folder of songs with lyrics and captions. The guided WebUI renders samples during training with a player for each one, and exports LoRAs for ComfyUI. Stable Audio 3, MiniMax-Music3, HeartMuLa and YuE2 support is planned.

## Requirements

- Python 3.10–3.12 and an NVIDIA CUDA GPU; 16 GB VRAM is enough for ACE-Step 1.5 2B.
- Git is optional and enables updates through the launcher.
- Setup downloads about 4 GB of CUDA PyTorch and libraries.

## First run

Install from the launcher, then launch the app. A console and browser WebUI open; closing the console stops the app. The first run downloads about 11 GB of ACE-Step 1.5 weights to the Hugging Face cache.

## Data and rights

Train only on music you have the rights to use, such as your own work, licensed music, or public-domain material.

## Licence

RulZ Music Trainer is MIT licensed. ACE-Step 1.5 weights are MIT licensed; the vendored model code is Apache-2.0.
