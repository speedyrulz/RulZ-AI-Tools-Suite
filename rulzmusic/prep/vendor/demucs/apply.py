# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# RulZ edit: trimmed from demucs/apply.py (v4.0.1). Kept: TensorChunk, tensor_chunk, and the split / overlap path of
# apply_model for ONE model. Removed: BagOfModels (stems.py combines the bag), random shifts, thread pools, tqdm.
# Added: an optional `on_segment` callback, and `keep` (return only some of the sources).
"""Segment-wise application of a Demucs model to a long mixture."""
import typing as tp

import torch as th
from torch.nn import functional as F

from .htdemucs import HTDemucs
from .utils import center_trim


class TensorChunk:
    def __init__(self, tensor, offset=0, length=None):
        total_length = tensor.shape[-1]
        assert offset >= 0
        assert offset < total_length

        if length is None:
            length = total_length - offset
        else:
            length = min(total_length - offset, length)

        if isinstance(tensor, TensorChunk):
            self.tensor = tensor.tensor
            self.offset = offset + tensor.offset
        else:
            self.tensor = tensor
            self.offset = offset
        self.length = length
        self.device = tensor.device

    @property
    def shape(self):
        shape = list(self.tensor.shape)
        shape[-1] = self.length
        return shape

    def padded(self, target_length):
        delta = target_length - self.length
        total_length = self.tensor.shape[-1]
        assert delta >= 0

        start = self.offset - delta // 2
        end = start + target_length

        correct_start = max(0, start)
        correct_end = min(total_length, end)

        pad_left = correct_start - start
        pad_right = end - correct_end

        out = F.pad(self.tensor[..., correct_start:correct_end], (pad_left, pad_right))
        assert out.shape[-1] == target_length
        return out


def tensor_chunk(tensor_or_chunk):
    if isinstance(tensor_or_chunk, TensorChunk):
        return tensor_or_chunk
    else:
        assert isinstance(tensor_or_chunk, th.Tensor)
        return TensorChunk(tensor_or_chunk)


def apply_model(model: HTDemucs, mix: tp.Union[th.Tensor, TensorChunk], overlap: float = 0.25,
                transition_power: float = 1., device=None, split: bool = True,
                on_segment: tp.Optional[tp.Callable[[int, int], None]] = None,
                keep: tp.Optional[tp.List[int]] = None) -> th.Tensor:
    """Apply one model to a mixture [batch, channels, length]; segments of `model.segment` seconds overlap by
    `overlap` and are joined with a triangular weight. Returns [batch, sources, channels, length] on `mix.device`;
    with `keep` (source indexes) only those sources, in that order."""
    device = mix.device if device is None else th.device(device)
    assert transition_power >= 1, "transition_power < 1 leads to weird behavior."
    batch, channels, length = mix.shape
    if split:
        out = th.zeros(batch, len(model.sources) if keep is None else len(keep), channels, length, device=mix.device)
        sum_weight = th.zeros(length, device=mix.device)
        segment = model.segment
        assert segment is not None and segment > 0.
        segment_length: int = int(model.samplerate * segment)
        stride = int((1 - overlap) * segment_length)
        offsets = list(range(0, length, stride))
        # We start from a triangle shaped weight, with maximal weight in the middle
        # of the segment. Then we normalize and take to the power `transition_power`.
        # Large values of transition power will lead to sharper transitions.
        weight = th.cat([th.arange(1, segment_length // 2 + 1, device=device),
                         th.arange(segment_length - segment_length // 2, 0, -1, device=device)])
        assert len(weight) == segment_length
        # If the overlap < 50%, this will translate to linear transition when
        # transition_power is 1.
        weight = (weight / weight.max())**transition_power
        for index, offset in enumerate(offsets):
            chunk = TensorChunk(mix, offset, segment_length)
            chunk_out = apply_model(model, chunk, overlap=overlap, transition_power=transition_power,
                                    device=device, split=False)
            chunk_length = chunk_out.shape[-1]
            if keep is not None:
                chunk_out = chunk_out[:, keep]
            out[..., offset:offset + segment_length] += (
                weight[:chunk_length] * chunk_out).to(mix.device)
            sum_weight[offset:offset + segment_length] += weight[:chunk_length].to(mix.device)
            if on_segment is not None:
                on_segment(index + 1, len(offsets))
        assert sum_weight.min() > 0
        out /= sum_weight
        return out
    valid_length = int(model.segment * model.samplerate)
    mix = tensor_chunk(mix)
    assert isinstance(mix, TensorChunk)
    padded_mix = mix.padded(valid_length).to(device)
    with th.no_grad():
        out = model(padded_mix)
    assert isinstance(out, th.Tensor)
    return center_trim(out, length)
