# Vendored ACE-Step 1.5 model code

Copied on 2026-11-28, unchanged except for one added first line naming the source:

| File | Source |
| --- | --- |
| `modeling_acestep_v15_base.py`, `configuration_acestep_v15.py`, `apg_guidance.py` | Hugging Face `ACE-Step/acestep-v15-base` |
| `modeling_acestep_v15_turbo.py` | Hugging Face `ACE-Step/Ace-Step1.5`, folder `acestep-v15-turbo` |

## XL models (copied on 2026-11-29)

The XL repositories ship newer ACE-Step code than the 2B ones (a separate condition-encoder width, an audio-tokenizer
pooler that prepends its special token, float32 FSQ, a changed config class and APG helpers), so the XL files are
separate copies and the 2B files above are untouched. Each copy has one added first line naming the source. Local
edits besides that line: the imports in the two `modeling_` files name the `_xl` config and APG copies, and nothing
else.

| File | Source (Hugging Face repo, revision) |
| --- | --- |
| `modeling_acestep_v15_xl_base.py`, `configuration_acestep_v15_xl.py`, `apg_guidance_xl.py` | `ACE-Step/acestep-v15-xl-base`, `220c1166efbdd9583eafcb12eb160594bbfcb241` |
| `modeling_acestep_v15_xl_turbo.py` | `ACE-Step/acestep-v15-xl-turbo`, `d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee` |
| `modeling_acestep_v15_xl_sft.py` (a two-line re-export of the XL base class) | `ACE-Step/acestep-v15-xl-sft`, `d06de46b4622f781cf07f4a013a67d591ca52819`: its repo ships the byte-identical `modeling_acestep_v15_xl_base.py` and the same `config.json` |

All three XL repos are MIT licensed; their code files carry the Apache License 2.0 headers. The XL turbo repo has no
`apg_guidance.py` (its model code does not import one). The XL weights are stored in four float32 shards (4,987,310,726
parameters, 19.9 GB) although `config.json` says bfloat16.

License: Apache License 2.0 (the files carry the ACESTEO Team and Qwen team / Hugging Face headers). The ACE-Step 1.5
model weights are MIT licensed.

Class and module names are kept as the official code has them: exported LoRA keys (`base_model.model.<decoder module>`)
depend on them. Do not edit these files; update them by copying the new official versions.
