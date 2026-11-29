"""Step 2 of the ComfyUI key check: run with a ComfyUI checkout's own Python, CPU only, no weights. Builds ComfyUI's
ACE-Step 1.5 model on the meta device and checks that ComfyUI's own LoRA key map covers every key from step 1 with
the right shape. Exits 1 on any missing or mis-shaped key.

    <comfyui>/venv/bin/python tools/check_comfy_keys.py keys.json <comfyui folder>
"""
import json
import sys

KEYS_FILE, COMFY_DIR = sys.argv[1], sys.argv[2]
sys.path.insert(0, COMFY_DIR)
sys.argv = ["main.py", "--cpu"]  # parsed once, when comfy.cli_args is first imported

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402

import comfy.ldm.ace.ace_step15 as ace  # noqa: E402
import comfy.lora  # noqa: E402
import comfy.supported_models as sm  # noqa: E402

# the audio tokenizer's FSQ cannot be built on the meta device, and it holds no LoRA targets
ace.AceStepAudioTokenizer = lambda *a, **k: torch.nn.Identity()

ours = json.load(open(KEYS_FILE, encoding="utf-8"))
with torch.device("meta"):
    model = sm.ACEStep15({"audio_model": "ace1.5"}).get_model({})
key_map = comfy.lora.model_lora_keys_unet(model, {})
sd = model.state_dict()
missing, bad_shape = [], []
for key, shape in ours.items():
    target = key_map.get(key)
    if target is None:
        missing.append(key)
        continue
    weight = sd[target if isinstance(target, str) else target[0]]
    if list(weight.shape) != shape:
        bad_shape.append((key, list(weight.shape), shape))
print(f"keys {len(ours)}, missing {len(missing)}, wrong shape {len(bad_shape)}")
for item in (missing + bad_shape)[:10]:
    print("  ", item)
sys.exit(1 if missing or bad_shape else 0)
