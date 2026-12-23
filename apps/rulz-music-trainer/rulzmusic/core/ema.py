"""Weight average (EMA) of the trainable parameters for the LoRA loop.

With `ema_decay` above 0 the loop keeps an fp32 running average of the adapter weights next to the raw ones. Training
goes on with the raw weights; sample and probe sets render with the average, every checkpoint stores it as
`ema.safetensors` beside `trainable.safetensors` (Keep this one exports it), and when the loop ends the average is
copied into the weights, so the run's own export is the average too.

The decay is per training example, as RulZ AI Trainer's (rulzmusic.common.ema, Fizgig's measurement on images): a step
of N examples (batch size x gradient accumulation) applies N per-example decays. It warms up as (1 + n) / (10 + n) over
the first examples and is capped at 1 - 4 / (all examples of the run), so a short run's average never spans more than
a quarter of it. Whether it helps music LoRAs has not been measured: race `ema_decay` 0 against 0.98 to find out.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

EMA_FILE = "ema.safetensors"
EMA_META = "ema.json"


class ParamEMA:
    def __init__(self, params: dict[str, torch.nn.Parameter], decay: float, total_examples: int = 0):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be between 0 and 1 (0 turns it off), not {decay}")
        self.decay = float(decay)
        self.total = int(total_examples)
        self.params = params
        self.examples = 0
        self.updates = 0
        self._depth = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self.reset()

    @torch.no_grad()
    def reset(self) -> None:
        """Start the average over from the current weights."""
        self.shadow = {k: p.detach().to(torch.float32, copy=True) for k, p in self.params.items()}
        self.examples = self.updates = 0

    def example_decay(self, n: int) -> float:
        d = min(self.decay, (1.0 + n) / (10.0 + n))
        if self.total > 0:
            d = min(d, max(0.0, 1.0 - 4.0 / self.total))
        return d

    @torch.no_grad()
    def update(self, examples: int = 1) -> float:
        """Average in the weights after an optimizer step over `examples` training examples; returns its decay."""
        if self._depth:
            raise RuntimeError("EMA update while the average is applied to the weights")
        d = 1.0
        for j in range(max(1, int(examples))):
            d *= self.example_decay(self.examples + j)
        for k, p in self.params.items():
            self.shadow[k].lerp_(p.detach().float(), 1.0 - d)
        self.examples += max(1, int(examples))
        self.updates += 1
        return d

    @contextlib.contextmanager
    def applied(self):
        """The average in the weights for the duration; the raw weights are put back afterwards (also after an
        error). Nested use is a no-op."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        with torch.no_grad():
            backup = {k: p.detach().clone() for k, p in self.params.items()}
            self.copy_to_params()
        self._depth = 1
        try:
            yield
        finally:
            with torch.no_grad():
                for k, p in self.params.items():
                    p.copy_(backup[k])
            self._depth = 0

    @torch.no_grad()
    def copy_to_params(self) -> None:
        for k, p in self.params.items():
            p.copy_(self.shadow[k].to(p.device, p.dtype))

    def save(self, folder: Path) -> None:
        """Write the average into a checkpoint folder (before its state.json, which marks it complete)."""
        folder = Path(folder)
        tmp = folder / (EMA_FILE + ".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.shadow.items()}, str(tmp))
        tmp.replace(folder / EMA_FILE)
        meta = {"decay": self.decay, "examples": self.examples, "updates": self.updates}
        (folder / EMA_META).write_text(json.dumps(meta), encoding="utf-8")

    @torch.no_grad()
    def load(self, folder: Path) -> bool:
        """Restore the average of a checkpoint folder; False (and the average started over from the restored
        weights) when the checkpoint has none, e.g. one written without EMA."""
        folder = Path(folder)
        if not (folder / EMA_FILE).is_file():
            self.reset()
            return False
        saved = load_file(str(folder / EMA_FILE))
        if set(saved) != set(self.params):
            raise ValueError("the checkpoint's weight average has other parameters than this model")
        for k in self.params:
            self.shadow[k].copy_(saved[k].to(self.shadow[k].device, torch.float32))
        try:
            meta = json.loads((folder / EMA_META).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        self.examples, self.updates = int(meta.get("examples", 0)), int(meta.get("updates", 0))
        return True


def checkpoint_weights_file(checkpoint: str | Path) -> Path:
    """The weights a checkpoint's export should use: its weight average when it has one, else its trained weights."""
    checkpoint = Path(checkpoint)
    ema = checkpoint / EMA_FILE
    return ema if ema.is_file() else checkpoint / "trainable.safetensors"
