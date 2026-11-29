"""Step 1 of the ComfyUI key check (CPU, no weights): list the LoRA keys a full-size ACE-Step 1.5 export writes, with
their shapes. Builds only the decoder, on the meta device, from the real config.json.

    python tools/acestep15_lora_keys.py <acestep-v15 config.json> keys.json
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulzmusic.families.acestep15.vendor.configuration_acestep_v15 import AceStepConfig  # noqa: E402
from rulzmusic.families.acestep15.vendor.modeling_acestep_v15_base import AceStepDiTModel  # noqa: E402

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def main(config_path: str, out_path: str) -> int:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    config = AceStepConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map", "dtype")})
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        decoder = AceStepDiTModel(config)
    keys = {f"base_model.model.{name}": list(mod.weight.shape) for name, mod in decoder.named_modules()
            if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in TARGETS}
    Path(out_path).write_text(json.dumps(keys, indent=0), encoding="utf-8")
    print(f"{len(keys)} keys written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
