---
id: fibo-2-0
title: FIBO 2.0 (Bria)
group: Models
families:
- fibo-2-0
settings: []
replaces:
- FIBO 2.0 (Bria)
dropped: []
summary: Train LoRAs on Bria's FIBO-2.0-dev (8B). Gated repo, plain or VGL JSON captions, int8 on 16 GB cards. LoRAs load in diffusers, not in ComfyUI.
---
FIBO 2.0 is Bria's 8B image model. Pick it when you want a LoRA for FIBO-2.0-dev, or for its Edit Turbo variant, which shares the architecture.

## Getting the model

Pick **FIBO-2.0-dev** as the model. It is the gated `briaai/Fibo-2.0-dev` repo: accept its terms on Hugging Face and log in with `hf auth login` first.

Train on **dev**, the full non-distilled base. **Edit Turbo** shares its architecture, so the LoRA loads onto it too.

## Captions

- Captions can be plain `.txt` sentences or structured VGL `.json` captions.
- A `.json` next to the image wins over the `.txt`.

## Memory

- The 8B transformer is quantized to int8 (W8A8) automatically on 16 GB cards.
- The Qwen3-VL text encoder (8.9 GB) fits one card for caching and is unloaded afterwards.

## Using the LoRA

FIBO LoRAs are saved in the diffusers / PEFT format. ComfyUI runs FIBO 2.0, but its LoRA loader does not map these names, so use the LoRA in diffusers:

```python
from diffusers import BriaFibo2Pipeline  # diffusers main (PR #14991)
pipe = BriaFibo2Pipeline.from_pretrained("briaai/Fibo-2.0-edit-turbo", dtype=torch.bfloat16).to("cuda")
pipe.transformer.load_lora_adapter("output/<job>", weight_name="<job>.safetensors")
edited = pipe(prompt=vgl(scene), image=source, num_inference_steps=4, guidance_scale=1.0).images[0]
```

To train an edit LoRA from before / after pairs, see [FIBO 2.0 edit training](topic:fibo-2-0-edit-training).
