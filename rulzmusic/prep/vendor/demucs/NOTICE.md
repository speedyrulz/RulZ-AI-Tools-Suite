# Vendored Demucs v4 (HTDemucs) inference code

Source: https://github.com/facebookresearch/demucs, release 4.0.1 (git tag `v4.0.1`, commit
`ef66d254cd6d558e207eeff2c4b8d053db2e77dd`; the files were taken from the `demucs==4.0.1` source distribution on
PyPI). Copied on 2026-11-29.

License: MIT, Copyright (c) Meta Platforms, Inc. and affiliates (see `LICENSE`, copied from the upstream repository;
every file keeps its upstream header).

Model weights: the upstream README states only that "Demucs is released under the MIT license as found in the LICENSE
file". It does not carry a separate licence statement for the checkpoints. The checkpoints are downloaded at run time
from `dl.fbaipublicfiles.com/demucs/hybrid_transformer/` (see `rulzmusic/prep/stems.py`, which pins their sha256) and
are not part of this repository. The README says the models were trained on MUSDB HQ plus an extra training set of
800 songs.

Only what HTDemucs inference needs is kept. Edits to the upstream files (everything else is unchanged):

| File | Upstream | Edit |
| --- | --- | --- |
| `htdemucs.py` | `demucs/htdemucs.py` | Removed `from openunmix.filtering import wiener`; a local `wiener()` stub raises `NotImplementedError` (no released HTDemucs checkpoint uses Wiener filtering: `cac=True`). |
| `hdemucs.py` | `demucs/hdemucs.py` | Removed the `openunmix` import and the `HDemucs` class (HTDemucs only imports `pad1d`, `ScaledEmbedding`, `HEncLayer`, `MultiWrap`, `HDecLayer`). |
| `demucs.py` | `demucs/demucs.py` | Removed the `julius` import and the `Demucs` class (only `DConv`, `LocalState`, `BLSTM` and `rescale_module` are used). |
| `states.py` | `demucs/states.py` | Kept only `capture_init`; removed `omegaconf`, `dora` and the save/load/quantizer helpers. |
| `utils.py` | `demucs/utils.py` | Kept only `unfold` and `center_trim`. |
| `apply.py` | `demucs/apply.py` | Trimmed: `TensorChunk`, `tensor_chunk` and the split/overlap path of `apply_model` for one model. Removed `BagOfModels` (combined in `stems.py`), random shifts, thread pools and tqdm; added an `on_segment` progress callback and `keep` (return only the named sources, to save memory). |
| `transformer.py`, `spec.py` | same names | Unchanged. |
| `__init__.py` | (new) | One-line docstring. |

Upstream's checkpoint files are torch pickles that name the class `demucs.htdemucs.HTDemucs`. `stems.py` loads them
with an allow-listed unpickler that maps that name to the vendored class and refuses every other global, so the
`demucs` package itself is not needed and a swapped file cannot run code.
