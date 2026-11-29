# Vendored ACE-Step 1.5 model code

Copied on 2026-11-28, unchanged except for one added first line naming the source:

| File | Source |
| --- | --- |
| `modeling_acestep_v15_base.py`, `configuration_acestep_v15.py`, `apg_guidance.py` | Hugging Face `ACE-Step/acestep-v15-base` |
| `modeling_acestep_v15_turbo.py` | Hugging Face `ACE-Step/Ace-Step1.5`, folder `acestep-v15-turbo` |

License: Apache License 2.0 (the files carry the ACESTEO Team and Qwen team / Hugging Face headers). The ACE-Step 1.5
model weights are MIT licensed.

Class and module names are kept as the official code has them: exported LoRA keys (`base_model.model.<decoder module>`)
depend on them. Do not edit these files; update them by copying the new official versions.
