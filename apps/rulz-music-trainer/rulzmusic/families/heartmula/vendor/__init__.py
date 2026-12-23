"""Code adapted from heartlib (https://github.com/HeartMuLa/heartlib, commit 4406d1e), Apache-2.0 (LICENSE here).
`heartcodec/` is heartlib's src/heartlib/heartcodec, unchanged except that the unused snake() and Snake1d of
models/sq_codec.py are removed (torch 2.16 has no torch.jit.script) and models/flow_matching.py builds its RVQ in a
function of its own (build_rvq); `model.py` is a plain-PyTorch rewrite of
src/heartlib/heartmula (see its header)."""
