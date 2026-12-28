"""Layers whose stored width ComfyUI reads to recognise a model: never nvfp4 or w6a8.

nvfp4 packs two numbers into a byte, so ``<layer>.weight`` is stored half as wide; w6a8 packs four
6-bit numbers into three bytes, so it is stored three quarters as wide. ComfyUI's
``comfy/model_detection.py`` reads the width (``shape[1]``) of a few layers of the file to tell which model it
is. With one of these in nvfp4 or w6a8 it reads less than the real number (in nvfp4 half of it):

* ``label_emb.0.0`` and the first ``input_blocks.N.1.transformer_blocks.0.attn2.to_k`` of SD / SDXL models
  (diffusers names: ``down_blocks.N.attentions.N.transformer_blocks.0.attn2.to_k``): the whole file is refused
  with "Could not detect model type". The later input blocks' layer of that name is left out with the first.
* ``blocks.0.norm1.linear`` of CogVideoX: the model is set up with half its ``time_embed_dim``.

int8 keeps the width. The other widths ComfyUI reads belong to layers the engine never quantizes (embedders,
in and out layers). dashboard/index.html (``WIDTH_LAYERS``) and RulZ Model Merger's ``quantOptimizer.ts`` have
the same rule for nvfp4 (the Merger does not know w6a8 yet): change all three together.

No torch, no third-party imports (:mod:`mqo.optimize` uses this module).
"""

from __future__ import annotations

import re

NVFP4 = "nvfp4"
W6A8 = "w6a8"
#: The formats whose stored weight is narrower than the layer.
NARROWED = (W6A8, NVFP4)

#: Matches a layer name (without ``.weight``), with or without a prefix such as ``model.diffusion_model.``.
WIDTH_LAYERS = re.compile(
    r"(?:^|\.)(?:label_emb\.0\.0"
    r"|input_blocks\.[0-9]+\.1\.transformer_blocks\.0\.attn2\.to_k"
    r"|down_blocks\.[0-9]+\.attentions\.[0-9]+\.transformer_blocks\.0\.attn2\.to_k"
    r"|blocks\.0\.norm1\.linear)\Z"
)


def reads_width(name: str) -> bool:
    """Whether ComfyUI recognises a model by the width of this layer."""
    return WIDTH_LAYERS.search(name) is not None


def loadable_formats(name: str, allowed: list[str]) -> list[str]:
    """``allowed`` without nvfp4 and w6a8 where they would stop ComfyUI from recognising the file.

    A list with nothing else in it is returned as it is (the engine always allows bf16).
    """
    if reads_width(name):
        return [f for f in allowed if f not in NARROWED] or allowed
    return allowed
