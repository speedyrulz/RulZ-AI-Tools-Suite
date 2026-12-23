"""Automagic 5's fused Triton step against its unfused PyTorch step, on the CPU through triton's interpreter, with the
hooks Keel 5 sets (an element gain of one value or one per element, an update gain, the sign mask on the final
direction, the history gate) and without them. Not a test file itself: tests/test_automagic5.py runs it in a subprocess with
TRITON_INTERPRET=1 (read when the kernels are decorated, so before automagic5 is imported).

Exit 0: in fp32 every weight within 1e-7 of the unfused step's after one step (the paths differ only in float order),
the int8 recent moves within one rounding step, the mask's counts equal; in bf16 (each Kahan width) and fp16, within a
few rounding steps after five; and each hook changes the fused step. Exit 3: the interpreter cannot run here (no
triton, or a build without it): the test skips. Anything else fails it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402


def skip(why: str) -> None:
    print(f"SKIP: {why}")
    sys.exit(3)


if os.environ.get("TRITON_INTERPRET") != "1":
    skip("TRITON_INTERPRET is not 1")
try:
    from rulztrainer.optimizers import automagic5 as A5
except Exception as e:  # noqa: BLE001
    skip(f"automagic5 did not import ({type(e).__name__}: {e})")
if not A5._HAS_TRITON:
    skip("triton did not import")
if not A5._probe_triton_device(torch.device("cpu")):
    skip("the triton interpreter does not run Automagic 5's kernels here")


class Hooked(A5.Automagic5):
    """Automagic 5 with fixed hooks, as Keel 5 sets them, and the mask counts kept."""

    def __init__(self, *a, gains=None, ug=None, mask=False, history=0.0, **k):
        super().__init__(*a, **k)
        self.gains, self.mask, self.counts, self.gate = gains or {}, mask, [], []
        self.history = history
        self.update_gain = ug

    def _element_gain(self, p, i0=0, i1=None):
        return self.gains.get(id(p))

    def _sign_mask(self, p):
        return self.mask

    def _note_sign_mask(self, kept, seen):
        self.counts.append((float(kept), float(seen)))

    def _note_history(self, gate_sum, count):
        self.gate.append(float(gate_sum) / count)


SHAPES = [(16, 96), (96, 16), (40,), (1, 24), (8, 8, 3)]  # a LoRA pair, a vector, a 1-row matrix, a 3-d stack


def run(fused, dtype, gain_kind, ug, mask, steps=1, kahan_bits=8, history=0.0, beta1=0.0,
        zero=False):
    torch.manual_seed(0)
    ps = [torch.nn.Parameter((torch.randn(*sh) * 0.05).to(dtype)) for sh in SHAPES]
    g = torch.Generator().manual_seed(1)
    gains = {}
    for p in ps:
        if gain_kind == "one":
            gains[id(p)] = torch.tensor(0.7)
        elif gain_kind == "all":
            gains[id(p)] = torch.rand(p.shape, generator=g) + 0.25
    opt = Hooked(ps, lr=1e-3, fused=False, use_triton=fused, gains=gains, ug=ug, mask=mask, kahan_bits=kahan_bits,
                 seed=3, weight_decay=0.01, history=history, beta1=beta1)
    if history:  # a run some way in: recent moves of about twice what noise leaves, past the gate's warm-up
        for i, p in enumerate(ps):
            opt._init_state(p, opt.param_groups[0])
            st = opt.state[p]
            st["step"] = 100 + 20 * i  # (the first ones inside the warm-up's ramp)
            st["recent_move"].copy_(torch.randint(-127, 128, p.shape, generator=g))
            st["move_scale"].fill_(0.3 / 127)
    if zero:  # a bf16 weight of exactly 0 with a leftover negative remainder (4 bits: a pair packed in a byte)
        for p in ps:
            with torch.no_grad():
                p.view(-1)[:2] = 0.0
            opt._init_state(p, opt.param_groups[0])
            opt._get_kahan_rem(p, opt.state[p]).view(-1)[:2] = 0xBB if kahan_bits == 4 else -5
    for st in range(steps):
        gg = torch.Generator().manual_seed(100 + st)
        for p in ps:
            p.grad = (torch.randn(p.shape, generator=gg) * 1e-2).to(dtype)
        opt.step()
    assert opt.use_triton == fused, "the fused step fell back to the unfused one"
    return ps, opt


def moves(opt, p):
    st = opt.state[p]
    return st["recent_move"].float() * st["move_scale"], float(st["move_scale"])


failures = []
checked = 0
for gk in (None, "one", "all"):
    for ug in (None, 0.5):
        for mask in (False, True):
            a, oa = run(False, torch.float32, gk, ug, mask)
            b, ob = run(True, torch.float32, gk, ug, mask)
            for x, y in zip(a, b):
                dw = (x - y).abs().max().item()
                mx, sx = moves(oa, x)
                my, _ = moves(ob, y)
                dm = (mx - my).abs().max().item() / max(sx, 1e-30)
                if dw > 1e-7 or dm > 1.0001:
                    failures.append(f"fp32 gain={gk} ug={ug} mask={mask} {tuple(x.shape)}: |dw| {dw:.2e}, "
                                    f"moves {dm:.2f} steps apart")
            if oa.counts != ob.counts:
                failures.append(f"fp32 gain={gk} ug={ug} mask={mask}: counts {oa.counts} vs {ob.counts}")
            checked += 1

for gk, ug, mask in ((None, None, False), ("all", 0.5, True)):  # the history gate alone, and with every other hook
    a, oa = run(False, torch.float32, gk, ug, mask, history=0.7)
    b, ob = run(True, torch.float32, gk, ug, mask, history=0.7)
    plain, _ = run(True, torch.float32, gk, ug, mask, history=1e-9)
    for x, y, z in zip(a, b, plain):
        dw = (x - y).abs().max().item()
        if dw > 1e-7:
            failures.append(f"fp32 history gain={gk} ug={ug} mask={mask} {tuple(x.shape)}: |dw| {dw:.2e}")
        if (y - z).abs().max().item() < 1e-6:
            failures.append(f"the fused step ignored the history gate (gain={gk}) {tuple(x.shape)}")
    if len(oa.gate) != len(SHAPES) or any(abs(p - q) > 1e-5 for p, q in zip(oa.gate, ob.gate)):
        failures.append(f"fp32 history gain={gk}: gate means {oa.gate} vs {ob.gate}")
    if not all(0.3 < m < 0.95 for m in ob.gate):
        failures.append(f"fp32 history gain={gk}: gate means {ob.gate} are not between the floor and 1")
    checked += 1

for gk, ug, mask in ((None, None, False), ("all", 0.5, True)):  # momentum: the step follows the recent moves
    a, oa = run(False, torch.float32, gk, ug, mask, beta1=0.9)
    b, ob = run(True, torch.float32, gk, ug, mask, beta1=0.9)
    plain, _ = run(True, torch.float32, gk, ug, mask)
    for x, y, z in zip(a, b, plain):
        dw = (x - y).abs().max().item()
        if dw > 1e-7:
            failures.append(f"fp32 momentum gain={gk} ug={ug} mask={mask} {tuple(x.shape)}: |dw| {dw:.2e}")
        if (y - z).abs().max().item() < 1e-6:
            failures.append(f"the fused step ignored the momentum (gain={gk}) {tuple(x.shape)}")
    checked += 1

for kb in (4, 8, 16):  # a bf16 weight of exactly 0 trains on, whatever remainder was left there
    b, _ = run(True, torch.bfloat16, None, None, False, kahan_bits=kb, beta1=0.9 if kb == 8 else 0.0, zero=True)
    for y in b:
        if not torch.isfinite(y).all() or (y.view(-1)[:2] == 0).any():
            failures.append(f"bf16 kahan {kb} {tuple(y.shape)}: a weight of 0 with a remainder is stuck")
    checked += 1

base, _ = run(True, torch.float32, None, None, False)
for gk, ug, mask in (("one", None, False), ("all", None, False), (None, 0.5, False), (None, None, True)):
    x, _ = run(True, torch.float32, gk, ug, mask)
    if max((p - q).abs().max().item() for p, q in zip(base, x)) < 1e-6:
        failures.append(f"the fused step ignored gain={gk} ug={ug} mask={mask}")
    checked += 1

for dtype, kb in ((torch.bfloat16, 8), (torch.bfloat16, 4), (torch.bfloat16, 16), (torch.bfloat16, 0),
                  (torch.float16, 8)):
    a, oa = run(False, dtype, "all", 0.5, True, steps=5, kahan_bits=kb, history=0.7)
    b, ob = run(True, dtype, "all", 0.5, True, steps=5, kahan_bits=kb, history=0.7)
    for x, y in zip(a, b):
        ulp = (x.float().abs().max() * (2.0 ** -7 if dtype == torch.bfloat16 else 2.0 ** -10)).item()
        dw = (x.float() - y.float()).abs().max().item()
        if dw > 8 * ulp:  # stochastic rounding from different draws: a few rounding steps apart after five steps
            failures.append(f"{dtype} kahan {kb} {tuple(x.shape)}: |dw| {dw:.2e} over 8 rounding steps ({ulp:.2e})")
        lr_a, lr_b = oa.state[x]["lr"].item(), ob.state[y]["lr"].item()
        if abs(lr_a - lr_b) > 0.02 * lr_a:
            failures.append(f"{dtype} kahan {kb} {tuple(x.shape)}: lr {lr_a:.4e} vs {lr_b:.4e}")
    for (ka, sa), (kb_, sb) in zip(oa.counts, ob.counts):
        if sa != sb or abs(ka - kb_) > 0.05 * sa + 2:
            failures.append(f"{dtype} kahan {kb}: mask counts ({ka}, {sa}) vs ({kb_}, {sb})")
    if len(oa.gate) != 5 * len(SHAPES) or any(abs(p - q) > 0.03 for p, q in zip(oa.gate, ob.gate)):
        failures.append(f"{dtype} kahan {kb}: history gate means apart: {oa.gate} vs {ob.gate}")
    checked += 1

if failures:
    print("FAILED:\n" + "\n".join(failures))
    sys.exit(1)
print(f"OK: {checked} comparisons")
