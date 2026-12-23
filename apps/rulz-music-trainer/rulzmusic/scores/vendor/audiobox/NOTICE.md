# Vendored Audiobox Aesthetics model code

Source: https://github.com/facebookresearch/audiobox-aesthetics, the `audiobox_aesthetics==0.0.4` wheel on PyPI
(`model/aes.py`, `model/utils.py`, `model/wavlm.py`). Copied on 2026-11-29.

License: Creative Commons Attribution 4.0 International (CC-BY-4.0), Copyright (c) Meta Platforms, Inc. and
affiliates (see `LICENSE`, copied from the wheel; every file keeps its upstream header). The model weights are
`model.safetensors` and `config.json` of the Hugging Face repository `facebook/audiobox-aesthetics`, whose model card
states `license: cc-by-4.0` (checked 2026-11-29). They are downloaded at run time (see `rulzmusic/scores/aesthetics.py`)
and are not part of this repository. The paper is arXiv:2502.05139.

Only the model and its inference maths are kept: no `cli.py` (submitit, rich), no `infer.py` (torchaudio loading and
resampling, tqdm.rich), no `from_pretrained` path. Edits to the upstream files (everything else is unchanged):

| File | Upstream | Edit |
| --- | --- | --- |
| `aes.py` | `model/aes.py` | `AesMultiOutput` is a plain `nn.Module` with an `__init__` taking the fields of the repo's `config.json` (upstream: a dataclass using `huggingface_hub.PyTorchModelHubMixin`); removed that import; added an optional `audio_cfg` argument (a smaller WavLM, used by the tests; the default is upstream's `DEFAULT_AUDIO_CFG`). `forward` is unchanged. |
| `utils.py` | `model/utils.py` | Unchanged. |
| `wavlm.py` | `model/wavlm.py` | `init_bert_params` leaves weights on the meta device alone, so the model can be built without memory before its checkpoint is loaded. |
| `__init__.py` | (new) | One-line docstring. |

Windowing (10 s windows, zero padding, a mask, length weights), the 16 kHz resampling and the target-transform
de-normalisation of `infer.py` are re-implemented in `rulzmusic/scores/aesthetics.py` (resampling with PyAV through
`rulzmusic.prep.omni.resample`, no torchaudio).
