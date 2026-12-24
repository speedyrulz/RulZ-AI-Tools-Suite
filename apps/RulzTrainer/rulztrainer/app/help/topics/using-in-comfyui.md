---
id: using-in-comfyui
title: Using a LoRA in ComfyUI
group: Reference
families:
- moss_image
settings: []
replaces:
- Using in ComfyUI
dropped:
- item: '''Monitor > Log & files, or Previous Runs > Saved files'' placement'
  reason: classic tabs; described as the run's Files
- item: '''The gear button sets the folder'''
  reason: the new UI sets the ComfyUI folder in Settings (gear)
summary: Copy the LoRA .safetensors to ComfyUI/models/loras and use the standard Load LoRA node. The trainer's Copy to ComfyUI button does the copy.
---
ComfyUI supports MOSS-Image natively. Copy the `.safetensors` to `ComfyUI/models/loras/` and use the standard **Load LoRA** node after *Load Diffusion Model*.

## Copy to ComfyUI

**Copy to ComfyUI** (on a run's Files) copies the picked LoRA into your ComfyUI `models/loras` folder. It makes a subfolder per model family unless you switch that off.

- The ComfyUI folder is set in Settings (gear). **Detect** finds ComfyUI through the RulZ ComfyUI Launcher.
- A file with the same name and content is reported as already there.
- A different file with the same name asks whether to replace it or keep both.

## The info card

Beside each copy the trainer writes two files:

- `name.rulz.json`: the trigger word, strength, steps, CFG, any turbo or sample LoRA, and the companion LoRAs you tested with.
- `name.preview.png`: one picture of what the LoRA was trained to make.

The strength comes from your **Pick** in [Test LoRAs](topic:test-loras). Press **Download** or **Copy to ComfyUI** in the Pick panel to remember it. Without a pick the card says 1.0, not tested.

The trigger word is left out, with a note, when a LoRA Isolation run read its class word from the captions. The run's log says which word to use.

The card holds no folder paths, prompts or scores. The preview is a picture of your subject, often a real person. If your ComfyUI folder is shared or synced, the picture goes with it.

The trainer only overwrites files it wrote itself. To switch the card off, untick **Write an info card beside each copy** where you set the ComfyUI folder.

See also [Adapters](topic:adapters): not every adapter kind loads in every loader.
