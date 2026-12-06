"""Adafactor that steps inside the backward pass, for a full fine-tune's windows (`finetune_step_in_backward`).

The update is the Adafactor the trainer already runs (transformers' `Adafactor`, Apache 2.0, with no relative step, no
parameter scaling and no first moment): a factored second moment (the row and the column means of the squared
gradient), the update clipped to an RMS of `clip_threshold`, times the learning rate. What differs is when it runs,
after ai-toolkit's fused Adafactor (Ostris, MIT; toolkit/optimizers/adafactor.py, commits 79e7881 and e811eda of
1 Dec 2026):

1. Each parameter is stepped by a gradient hook as soon as the backward pass has finished its gradient, and the
   gradient is freed there. A window's gradients (4 bytes per weight in fp32) are then never all on the card at once:
   at most one layer's gradient is.
2. A 2-D weight is stepped a slice of rows at a time (`chunk_elems` numbers per slice), so the step's fp32
   temporaries are a slice, not two copies of the whole weight. ai-toolkit does this above 134M weights only; here
   every weight above one slice is cut, since a window holds many layers and the largest sets the peak.

What that costs, all of it because the step is over before the trainer sees the gradients:

- No global gradient clip (`max_grad_norm`): the norm of all gradients is only known when the last layer has already
  stepped. Adafactor's own clip of each layer's update stays.
- One backward pass per step: no gradient accumulation (the config refuses it).
- Gradients that are not finite are judged per layer: that layer is left out of the step, the others step. A loss
  that is not finite leaves every layer out, which is the trainer's own skipped step.
- A backward pass that fails part way (out of GPU memory) has already stepped the layers it reached. They keep that
  step: when the trainer tries the step again, they are left alone and the others step.

The hooks only step between `zero_grad()` and `step()` (the trainer's training step), so a backward pass that is not
one (the checkpoint calibration) leaves the weights alone and its gradients on `.grad`, as with any optimizer.
`step()` itself does no work. `lr_scale` multiplies the learning rate of the step about to run (the trainer's
per-step factors, set before the backward pass).

Never run on a GPU or on a real model in RulZ AI Trainer: the tests are CPU ones (tests/test_adafactor_backward.py).
"""
from __future__ import annotations

import math

import torch

CHUNK_ELEMS = 1 << 25  # numbers per slice of rows: 128 MB in fp32 (ai-toolkit's slice size)


class BackwardAdafactor(torch.optim.Optimizer):
    in_backward = True  # the trainer: the step runs in the backward pass (no clip, no step() work, step_report())

    def __init__(self, params, lr: float, eps: float = 1e-30, clip_threshold: float = 1.0, decay_rate: float = -0.8,
                 weight_decay: float = 0.0, chunk_elems: int = CHUNK_ELEMS):
        if lr is None or lr <= 0:
            raise ValueError("BackwardAdafactor needs a learning rate above 0 (it has no relative step)")
        super().__init__(params, dict(lr=lr, eps=eps, clip_threshold=clip_threshold, decay_rate=decay_rate,
                                      weight_decay=weight_decay))
        self.chunk_elems = max(1, int(chunk_elems))
        self.lr_scale = 1.0
        self._armed = False  # the hooks step between zero_grad() and step() only
        self._done: set[int] = set()  # id() of the parameters this step has stepped (ids: no tensor is kept alive)
        self._sq = 0.0  # the step's squared gradient norm so far
        self._left_out = 0  # layers left out of this step for gradients that are not finite
        # parameter -> its group's index (a group dict is replaced by load_state_dict, an index is not); the trainer's
        # release_optimizer empties it and removes the hooks, which hold the parameter -> optimizer cycle
        self._param_group_index = {p: i for i, g in enumerate(self.param_groups) for p in g["params"]}
        self._hook_handles = [p.register_post_accumulate_grad_hook(self._hook)
                              for p in self._param_group_index if p.requires_grad]

    # ------------------------------------------------------------------ the trainer's side
    def zero_grad(self, set_to_none: bool = True) -> None:
        """A new step starts (the trainer zeroes before its backward pass). Called again before step() or disarm(),
        it is the retry of a step whose backward pass failed part way: the layers that pass stepped stay done."""
        if not (self._armed and self._done):
            self._done.clear()
            self._sq, self._left_out = 0.0, 0
        self._armed = True
        super().zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        """Ends the step. Every parameter was stepped in the backward pass, so there is nothing left to do."""
        loss = closure() if closure is not None else None
        self._armed = False
        self._done.clear()
        return loss

    def disarm(self) -> None:
        """Ends a step the trainer counts as left out (step_report() named layers that are not finite)."""
        self._armed = False
        self._done.clear()

    def step_report(self) -> tuple[float | None, int, int]:
        """(the step's gradient norm, layers left out for gradients that are not finite, layers stepped). The norm
        is None when a layer was left out or nothing was stepped (the trainer's "not finite")."""
        norm = math.sqrt(self._sq) if self._done and not self._left_out and math.isfinite(self._sq) else None
        return norm, self._left_out, len(self._done)

    # ------------------------------------------------------------------ the step, one parameter at a time
    @torch.no_grad()
    def _hook(self, p: torch.Tensor) -> None:
        if not self._armed or p.grad is None:
            return
        if id(p) in self._done:  # stepped before this step's first backward pass failed: left alone in the retry
            p.grad = None
            return
        norm = float(torch.linalg.vector_norm(p.grad.float() if p.grad.dtype != torch.float32 else p.grad))
        if not math.isfinite(norm):
            self._left_out += 1
            p.grad = None
            return
        self._sq += norm * norm
        self._done.add(id(p))  # before the step: one that fails part way (out of memory) is not run again
        try:
            self._step_param(p, self.param_groups[self._param_group_index[p]])
        finally:
            p.grad = None

    def _step_param(self, p: torch.Tensor, group: dict) -> None:
        state = self.state[p]
        if p.dim() == 2:
            self._step_matrix(p, p.grad, group, state)
        else:
            self._step_other(p, p.grad, group, state)

    def _step_matrix(self, p, grad, group, state) -> None:
        """A 2-D weight, a slice of rows at a time."""
        rows, cols = p.shape
        size = max(1, self.chunk_elems // cols)
        spans = [(a, min(a + size, rows)) for a in range(0, rows, size)]
        fp32 = dict(device=p.device, dtype=torch.float32)
        if not state:
            state["step"] = 0
            state["exp_avg_sq_row"] = torch.zeros(rows, **fp32)
            state["exp_avg_sq_col"] = torch.zeros(cols, **fp32)
        # the squared gradient's row and column means need every row
        row_mean = torch.empty(rows, **fp32)
        col_sum = torch.zeros(cols, **fp32)
        for a, b in spans:
            sq = torch.square(grad[a:b].float()).add_(group["eps"])
            row_mean[a:b] = sq.mean(dim=-1)
            col_sum.add_(sq.sum(dim=-2))
            del sq
        state["step"] += 1
        beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
        row, col = state["exp_avg_sq_row"], state["exp_avg_sq_col"]
        row.mul_(beta2t).add_(row_mean, alpha=1.0 - beta2t)
        col.mul_(beta2t).add_(col_sum.div_(rows), alpha=1.0 - beta2t)
        r_factor = (row / row.mean()).rsqrt_().unsqueeze(-1)
        c_factor = col.rsqrt().unsqueeze(0)

        def update(a, b):
            return torch.mul(r_factor[a:b], c_factor).mul_(grad[a:b])

        whole = update(0, rows) if len(spans) == 1 else None  # one slice: computed once, kept for the write
        # so does the update's RMS, which clips it
        total = torch.zeros((), device=p.device, dtype=torch.float64)
        for a, b in spans:
            total.add_(torch.square(whole if whole is not None else update(a, b)).sum(dtype=torch.float64))
        clip = ((total / p.numel()).sqrt().float() / group["clip_threshold"]).clamp_(min=1.0)
        lr = group["lr"] * self.lr_scale
        for a, b in spans:
            u = (whole if whole is not None else update(a, b)).mul_(lr / clip)
            self._write(p[a:b], u, group["weight_decay"] * lr)
            del u

    def _step_other(self, p, grad, group, state) -> None:
        """Any other shape, whole (transformers' maths: factored over the last two dimensions, or per element)."""
        grad = grad.float()
        factored = grad.dim() >= 2
        if not state:
            state["step"] = 0
            if factored:
                state["exp_avg_sq_row"] = torch.zeros(grad.shape[:-1], device=p.device)
                state["exp_avg_sq_col"] = torch.zeros(grad.shape[:-2] + grad.shape[-1:], device=p.device)
            else:
                state["exp_avg_sq"] = torch.zeros_like(grad)
        state["step"] += 1
        beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
        u = torch.square(grad).add_(group["eps"])
        if factored:
            row, col = state["exp_avg_sq_row"], state["exp_avg_sq_col"]
            row.mul_(beta2t).add_(u.mean(dim=-1), alpha=1.0 - beta2t)
            col.mul_(beta2t).add_(u.mean(dim=-2), alpha=1.0 - beta2t)
            u = (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1) * col.unsqueeze(-2).rsqrt()
            u.mul_(grad)
        else:
            state["exp_avg_sq"].mul_(beta2t).add_(u, alpha=1.0 - beta2t)
            u = state["exp_avg_sq"].rsqrt().mul_(grad)
        rms = u.norm(2) / max(1, u.numel()) ** 0.5
        lr = group["lr"] * self.lr_scale
        u.mul_(lr / (rms / group["clip_threshold"]).clamp_(min=1.0))
        self._write(p, u, group["weight_decay"] * lr)

    @staticmethod
    def _write(target: torch.Tensor, update: torch.Tensor, decay: float) -> None:
        """target -= update (after the decoupled weight decay), in fp32 whatever the parameter's own dtype."""
        if target.dtype == torch.float32:
            if decay:
                target.mul_(1.0 - decay)
            target.sub_(update)
            return
        data = target.float()
        if decay:
            data.mul_(1.0 - decay)
        target.copy_(data.sub_(update))
