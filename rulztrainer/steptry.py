"""A training step that failed part way and is trained again (out of GPU memory, a cuDNN attention failure): what its
batches had armed on the model copies and counted so far is put back first.

Every batch arms what it needs before its forward (the attention and alignment taps, Keel's face tap, Hull's region
gains) and disarms it after its backward, which a failed batch never reaches. Left as it was, the step's first batch
then ran with the failed batch's region gains, and what the taps had recorded kept the failed batch's whole graph on
the GPU while the step was trained again. The counters (the values the log averages, the bytes activation_offload sent
to RAM, the model's own noise counter) held the failed try as well.

The gradients, the optimizer's sums, the identity loss' random stream and block swap's prefetched copies are the
training loop's (Trainer._run, RaceParallelMixin._rp_step)."""
from __future__ import annotations

from . import lora as lora_mod


class StepTry:
    """Made right before a step's forwards and backwards; undo() after they failed, before the memory is cleaned and
    outside the except block (its traceback holds the same tensors)."""

    def __init__(self, trainer):
        self.trainer = trainer
        # MiniMax H3 draws the noise of a still's silent sound from a counter on the model, one draw per forward
        self.seeds = [getattr(model, "audio_noise_seed", None) for model, _, _ in trainer.replicas]
        logged = [getattr(trainer, "dop_values", None), getattr(trainer, "audio_keep_values", None),
                  *(getattr(trainer, "align_values", None) or {}).values()]
        self.logged = [(values, len(values)) for values in logged if values is not None]

    def undo(self) -> None:
        for (model, injected, _), seed in zip(self.trainer.replicas, self.seeds):
            lora_mod.arm_hull(injected, None)
            lora_mod.disarm_face_tap(injected)
            taps = getattr(model, "_rz_taps", None)
            if taps is not None:
                taps.end()
            if seed is not None:
                model.audio_noise_seed = seed
        for values, n in self.logged:
            del values[n:]
        for offload in getattr(self.trainer, "act_offload", None) or ():
            offload.take_bytes()
