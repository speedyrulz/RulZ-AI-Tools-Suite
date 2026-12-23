"""CAME (Confidence-guided Adaptive Memory Efficient Optimization), vendored for RulZ AI Trainer.

Source: github.com/yangluo7/CAME, came_pytorch/CAME.py at commit b368dc01, copied unchanged below this header.
Licence: MIT, Copyright (c) 2023 Yang Luo. The full licence text is kept here, as this app has no separate
third-party notices file:

    MIT License

    Copyright (c) 2023 Yang Luo

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

RulZ AI Trainer uses this copy only, never a `came_pytorch` package. step() is not wrapped in torch.no_grad():
it reads p.grad.data and writes p.data, which autograd does not track.

Change from upstream: the tensors of one shape step together (_step_batch), the same maths on their stack. A LoRA is
hundreds of small tensors, and about 50 GPU launches for each made the optimizer step the slow part. The state is
upstream's, one set of tensors per parameter.
"""

import torch
import torch.optim


class CAME(torch.optim.Optimizer):
    """Implements CAME algorithm.
    This implementation is based on:
    `CAME: Confidence-guided Adaptive Memory Efficient Optimization`
    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): external learning rate (default: None)
        eps (tuple[float, float]): regularization constants for square gradient
            and instability respectively (default: (1e-30, 1e-16))
        clip_threshold (float): threshold of root-mean-square of
            final gradient update (default: 1.0)
        betas (tuple[float, float, float]): coefficient used for computing running averages of
        update, square gradient and instability (default: (0.9, 0.999, 0.9999)))
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
    """

    def __init__(
        self,
        params,
        lr=None,
        eps=(1e-30, 1e-16),
        clip_threshold=1.0,
        betas=(0.9, 0.999, 0.9999),
        weight_decay=0.0,
    ):
        assert lr > 0.
        assert all([0. <= beta <= 1. for beta in betas])

        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            betas=betas,
            weight_decay=weight_decay,
        )
        super(CAME, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False


    def _get_options(self, param_shape):
        factored = len(param_shape) >= 2
        return factored

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row, exp_avg_sq_col):
        r_factor = (
            (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-1, keepdim=True))
            .rsqrt_()
            .unsqueeze(-1)
        )
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    # A tensor up to this many elements steps in a batch with the others of its shape (a LoRA's are far smaller), and
    # one batch stacks at most BATCH_CHUNK_NUMEL elements: its working copies stay a few hundred MB
    BATCH_MAX_NUMEL = 1 << 20
    BATCH_CHUNK_NUMEL = 1 << 23

    def _step_batches(self, group) -> list:
        """Step the group's fp32 tensors (every LoRA's) that share a shape and device with another one, in batches;
        returns the tensors with a gradient that are left (also a tensor's first step, which makes its state)."""
        batches, left = {}, []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if (len(state) == 0 or p.grad.is_sparse or p.numel() > self.BATCH_MAX_NUMEL
                    or not p.dtype == p.grad.dtype == state["exp_avg"].dtype == torch.float32):
                left.append(p)
            else:
                batches.setdefault((p.shape, p.device), []).append(p)
        for ps in batches.values():
            size = max(1, self.BATCH_CHUNK_NUMEL // max(1, ps[0].numel()))
            for i in range(0, len(ps), size):
                chunk = ps[i:i + size]
                if len(chunk) == 1:
                    left += chunk
                else:
                    self._step_batch(chunk, group)
        return left

    @torch.no_grad()
    def _step_batch(self, ps, group):
        """step()'s maths for tensors of one shape, stacked along a new first dimension; each keeps its own RMS clip."""
        b1, b2, b3 = group["betas"]
        states = [self.state[p] for p in ps]
        factored = self._get_options(ps[0].shape)

        def rms(stack):  # _rms of each tensor, shaped to divide the stack
            r = stack.reshape(len(ps), -1).norm(2, dim=1) / (ps[0].numel() ** 0.5)
            return r.view(-1, *[1] * ps[0].dim())

        def moved(name, new, beta):  # a running mean of every tensor one step on, stacked
            kept = [st[name] for st in states]
            stack = torch.stack(kept).mul_(beta).add_(new, alpha=1.0 - beta)
            torch._foreach_copy_(kept, list(stack.unbind()))
            return stack

        for st, r in zip(states, rms(torch.stack([p.data for p in ps])).flatten().unbind()):
            st["step"] += 1
            st["RMS"] = r

        grad = torch.stack([p.grad.data for p in ps])
        update = (grad**2) + group["eps"][0]
        if factored:
            update = self._approx_sq_grad(moved("exp_avg_sq_row", update.mean(dim=-1), b2),
                                          moved("exp_avg_sq_col", update.mean(dim=-2), b2))
            update.mul_(grad)
        else:
            update = moved("exp_avg_sq", update, b2).rsqrt().mul_(grad)
        update.div_((rms(update) / group["clip_threshold"]).clamp_(min=1.0))

        exp_avg = moved("exp_avg", update, b1)
        if factored:
            res = (update - exp_avg)**2 + group["eps"][1]
            update = self._approx_sq_grad(moved("exp_avg_res_row", res.mean(dim=-1), b3),
                                          moved("exp_avg_res_col", res.mean(dim=-2), b3)).mul_(exp_avg)
        else:
            update = exp_avg

        data = [p.data for p in ps]
        if group["weight_decay"] != 0:
            torch._foreach_add_(data, data, alpha=-group["weight_decay"] * group["lr"])
        torch._foreach_add_(data, list(update.mul_(-group["lr"]).unbind()))

    def step(self, closure=None):
        """Performs a single optimization step.
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in self._step_batches(group):  # RulzTrainer: what is left steps one at a time
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError("CAME does not support sparse gradients.")

                state = self.state[p]
                grad_shape = grad.shape

                factored = self._get_options(grad_shape)
                # State Initialization
                if len(state) == 0:
                    state["step"] = 0

                    state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(grad_shape[:-1]).type_as(grad)
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:]
                        ).type_as(grad)

                        state["exp_avg_res_row"] = torch.zeros(grad_shape[:-1]).type_as(grad)
                        state["exp_avg_res_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:]
                        ).type_as(grad)
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad)

                    state["RMS"] = 0

                state["step"] += 1
                state["RMS"] = self._rms(p.data)

                update = (grad**2) + group["eps"][0]
                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    exp_avg_sq_row.mul_(group["betas"][1]).add_(
                        update.mean(dim=-1), alpha=1.0 - group["betas"][1]
                    )
                    exp_avg_sq_col.mul_(group["betas"][1]).add_(
                        update.mean(dim=-2), alpha=1.0 - group["betas"][1]
                    )

                    # Approximation of exponential moving average of square of gradient
                    update = self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg_sq.mul_(group["betas"][1]).add_(update, alpha=1.0 - group["betas"][1])
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update.div_(
                    (self._rms(update) / group["clip_threshold"]).clamp_(min=1.0)
                )

                exp_avg = state["exp_avg"]
                exp_avg.mul_(group["betas"][0]).add_(update, alpha=1 - group["betas"][0])

                # Confidence-guided strategy
                # Calculation of instability
                res = (update - exp_avg)**2 + group["eps"][1]

                if factored:
                    exp_avg_res_row = state["exp_avg_res_row"]
                    exp_avg_res_col = state["exp_avg_res_col"]

                    exp_avg_res_row.mul_(group["betas"][2]).add_(
                        res.mean(dim=-1), alpha=1.0 - group["betas"][2]
                    )
                    exp_avg_res_col.mul_(group["betas"][2]).add_(
                        res.mean(dim=-2), alpha=1.0 - group["betas"][2]
                    )

                    # Approximation of exponential moving average of instability
                    res_approx = self._approx_sq_grad(exp_avg_res_row, exp_avg_res_col)
                    update = res_approx.mul_(exp_avg)
                else:
                    update = exp_avg.clone()

                if group["weight_decay"] != 0:
                    p.data.add_(
                            p.data, alpha=-group["weight_decay"] * group["lr"]
                        )

                update.mul_(group["lr"])
                p.data.add_(-update)

        return loss