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

See also [Adapters](topic:adapters): not every adapter kind loads in every loader.
