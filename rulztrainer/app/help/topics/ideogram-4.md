---
id: ideogram-4
title: Ideogram 4
group: Models
families:
- ideogram-4
settings:
- trigger_word
- max_token_length
- batch_size
- guidance_lora
replaces:
- Ideogram 4
dropped: []
summary: Train LoRAs on Ideogram 4 (9.3B) from Comfy-Org's int8 files on one 16 GB card. Covers JSON captions, the wizard's character setup, previews and ComfyUI use. Non-commercial.
---
Ideogram 4 is a 9.3B image model trained on structured JSON captions. Pick **Ideogram-4** as the model. For the newer release see [Ideogram 4.6](topic:ideogram-4-6).

## Files and memory

By default it comes as Comfy-Org's single files:

- the 9.3B diffusion model from Comfy-Org/Ideogram-4 in int8 ConvRot (9.6 GB; fp8_scaled 9.3 GB and nvfp4_mixed 5.5 GB are the other formats)
- the Flux2 VAE
- the Qwen3-VL-8B text encoder from Comfy-Org/Qwen-Image-2.1 (int8 ConvRot 9.4 GB: Ideogram 4 uses the same model; used for caching and then unloaded)

One 16 GB card trains it. There is no bf16 release: the Hugging Face source (ideogram-ai/ideogram-4-fp8, gated, or its unsloth/ideogram-4-fp8 mirror) is fp8 and is dequantized on load, then quantized for your GPU. Buckets are on the 16 px grid.

## Captions

Ideogram 4 was trained on structured JSON captions (Ideogram's prompting guide has the schema).

- A same-name `.json` caption is used as it is.
- A plain `.txt` caption is wrapped into the smallest valid JSON caption.
- The trigger word ([trigger_word](setting:trigger_word)) goes in front of the first object element's description, or into a new object element when there is none. A caption that already holds the trigger is left alone.
- Set *Max caption tokens* ([max_token_length](setting:max_token_length)) to 2048 for long JSON captions.
- Write sample prompts as full JSON captions. A plain sentence can give a grey *Image blocked by safety filter* card on the base model, whatever it says: every plain prompt tried on 27 Dec 2026 did, a mountain lake too. Full JSON captions (style, background and elements filled in) gave pictures for most of the same prompts, not all.

What trainers report (community reports, disputed, not tested in RulZ AI Trainer):

- For one character several got equal or better results with plain natural-language captions.
- JSON with correct boxes is what a multi-character LoRA needs, and a bad JSON caption hurts more than plain text.
- Boxes are `[y_min, x_min, y_max, x_max]` integers 0-1000 whatever the training resolution. Vision captioners often swap x and y, so check them.
- Do not caption traits that should always appear (tattoos, a default outfit, hair or eye colour).
- Some trainers put the full caption and the trigger in `high_level_description` and only the trigger in the character element (a colour palette there shifts hair colour). This trainer does not move the trigger there.
- Test the LoRA with prompts in the same style as the captions.
- A plain "woman" or "man" (or a real name) works better as the trigger than a made-up token, which got printed as text.

## Setup the wizard picks for a character

Community reports, not run in RulZ AI Trainer:

- a LoKr at factor 4 (full rank in LyCORIS's sense, files of about 1 GB)
- Automagic 3 starting at 1e-5 (AdamW8bit at 5e-5 with isolation on, which trains Automagic as AdamW)
- logit-normal timesteps
- 512 + 768 + 1024 px buckets
- batch size ([batch_size](setting:batch_size)) 1
- about 200 steps per picture (3000 to 8000)
- a checkpoint every 250 steps to compare several (some middle ones fail while their neighbours are fine)
- previews without the turbo LoRA

## Previews

Previews start as Ideogram's V4_DEFAULT_20 preset: 20 steps at CFG 7 with the last 2 at 3, no turbo LoRA. Community reports say ostris' **TurboTime LoRA**, 8 steps at CFG 1, wrecks character LoRAs. Set *Turbo LoRA* to the model's own to use it.

Ideogram's pipeline guides with a second, separately trained *unconditional* model on the image alone. The trainer has one model, so its guidance pass runs the image without text on the model you train. Previews only approximate the official pipeline's and can look distorted while the LoRA is fine.

**Guidance LoRA** ([guidance_lora](setting:guidance_lora), advanced) brings that pass closer to Ideogram's second model. The page sets it to *Ostris' unconditional LoRA* when you pick Ideogram 4; choose *None* to switch it off. A saved configuration keeps its own choice. It is on only in the pass without the prompt, never in training. It changes previews and likeness scores, so keep it the same between runs you compare. On a GPU (27 Dec 2026, base model, 6 prompts, 2 seeds, 20 steps, CFG 7) the pictures came closer to those with Ideogram's real second model in 8 of 10 pairs. Not tried with a trained LoRA.

Judge final checkpoints in ComfyUI with the LoRA on both the conditional and the unconditional model (main 1.0, unconditional about 0.2-0.5).

## Using the LoRA

LoRAs are saved with the checkpoint's own module names (`diffusion_model.layers.N.attention.qkv`, as ai-toolkit's). ComfyUI loads them with *LoraLoaderModelOnly* on the conditional model (ideogram4_*). Community reports apply the same LoRA to the unconditional model (ideogram4_unconditional_*) as well, at a lower strength. diffusers converts them itself:

```python
from diffusers import Ideogram4Pipeline
pipe = Ideogram4Pipeline.from_pretrained("ideogram-ai/ideogram-4-nf4", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("output/<job>/<job>.safetensors")  # needs only the block layers (the default targets)
image = pipe(json_caption, num_inference_steps=20, guidance_schedule=[7.0] * 18 + [3.0] * 2, std=1.75).images[0]
```

## Licence

Ideogram 4 is under the Ideogram Non-Commercial Model Agreement: non-commercial use only. A LoRA trained on it is a Model Derivative under the same terms (share it with the agreement and its notice). Images made for revenue-generating uses are not allowed either.
