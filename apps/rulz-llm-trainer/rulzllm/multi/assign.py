"""Which decoder layers go on which card in Split mode (M3 contract section 4). The trainer (at run time, with each card's
measured free memory) and the Fit planner (from nvidia-smi) call the same function, so the plan and the run agree.

    assignment = split_layers(layer_bytes, budgets)                    # [0, 0, ..., 0, 1, 1, ..., 1]: card position per layer
    assignment = split_layers(layer_bytes, budgets, plan="cuda:0=0-17;cuda:1=18-39", devices=[1, 0])
    format_ranges(assignment)                                          # ["0-17", "18-39"]

Rules: layers stay in order, each card holds one contiguous range, card position 0 (the primary, which also holds the
embeddings, the head and the loss) comes first, and every card gets at least one layer. Without a plan the cut is the
one that leaves the cards equally full (each card's layer bytes over its budget, the larger of the two as small as
possible), so both keep a similar headroom for kept layers and the allocator; a card with twice the budget holds about
twice the layers. `budgets` are the bytes each card can give to its layers (its capacity less its fixed parts: context,
the worst layer's transient, prefetch, slack, and on the primary the embeddings and head). A plan uses the format of
common/multigpu.parse_split_plan ("cuda:N=a-b,c;cuda:M=..."), which is parsed here again because that module imports
torch and this one must not (the WebUI imports it). `devices` maps the plan's N to a card position: devices[p] is the
nvidia-smi index of the card at position p; without it N is the position itself.

No torch, no GPU.
"""
from __future__ import annotations

GiB = 1024 ** 3


class SplitError(ValueError):
    """The layers cannot be divided as asked (the message says why, with the numbers)."""


def _gib(x: float) -> str:
    return f"{x / GiB:.2f} GiB" if abs(x) >= 1024 ** 2 else f"{x:g}"  # tiny numbers (tests) as they are


def format_ranges(assignment: list[int], cards: int | None = None) -> list[str]:
    """["0-21", "22-39"]: the layers of each card position as text (a single layer as "5", a card without layers as
    ""). `cards` pads to that many positions."""
    n = max(assignment) + 1 if assignment else 0
    n = max(n, cards or 0)
    out = []
    for p in range(n):
        idx = [i for i, c in enumerate(assignment) if c == p]
        if not idx:
            out.append("")
        elif idx[0] == idx[-1]:
            out.append(str(idx[0]))
        else:
            out.append(f"{idx[0]}-{idx[-1]}")  # contiguous by construction
    return out


def format_plan(assignment: list[int], devices: list[int] | None = None) -> str:
    """The assignment as a plan string, "cuda:0=0-17;cuda:1=18-39" (N = devices[position], else the position)."""
    ranges = format_ranges(assignment)
    return ";".join(f"cuda:{devices[p] if devices else p}={r}" for p, r in enumerate(ranges) if r)


def _ranges(spec: str, n_layers: int, entry: str) -> list[int]:
    out: list[int] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                lo, hi = int(a), int(b)
            else:
                lo = hi = int(part)
        except ValueError:
            raise SplitError(f"split plan entry '{entry}': '{part}' is not a layer number or a range like 0-17") from None
        if lo > hi:
            lo, hi = hi, lo
        if lo < 0 or hi >= n_layers:
            raise SplitError(f"split plan entry '{entry}': layers {lo}-{hi} are outside the model's "
                             f"0-{n_layers - 1}")
        out.extend(range(lo, hi + 1))
    return out


def plan_assignment(plan: str, n_layers: int, n_cards: int, devices: list[int] | None = None) -> list[int]:
    """A manual plan ("cuda:0=0-17;cuda:1=18-39") as the card position per layer. Checks that every layer is assigned
    once, each card holds one contiguous range, card position 0 holds the first layers and every card has a layer."""
    pos_of: dict[int, int] = {}
    for p in range(n_cards):
        pos_of[devices[p] if devices else p] = p
    assignment: list[int | None] = [None] * n_layers
    for entry in plan.replace("\n", ";").split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise SplitError(f"split plan entry '{entry}' must look like cuda:1=21-41")
        dev, spec = (s.strip() for s in entry.split("=", 1))
        name = dev.lower()
        try:
            if not name.startswith("cuda:"):
                raise ValueError
            n = int(name[5:])
        except ValueError:
            raise SplitError(f"split plan entry '{entry}': '{dev}' is not a card like cuda:0") from None
        if n not in pos_of:
            have = ", ".join(f"cuda:{d}" for d in pos_of)
            raise SplitError(f"split plan names cuda:{n}, which is not one of the chosen cards ({have})")
        for i in _ranges(spec, n_layers, entry):
            if assignment[i] is not None:
                raise SplitError(f"split plan assigns layer {i} twice")
            assignment[i] = pos_of[n]
    missing = [i for i, c in enumerate(assignment) if c is None]
    if missing:
        raise SplitError(f"split plan leaves layers unassigned: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    out = [int(c) for c in assignment]  # type: ignore[arg-type]
    for p in range(n_cards):
        if p not in out:
            raise SplitError(f"split plan gives card cuda:{devices[p] if devices else p} no layer: every card needs "
                             f"at least one")
    if any(b < a for a, b in zip(out, out[1:])):
        raise SplitError("split plan is not contiguous: card ranges must follow each other in order, the first card "
                         "(the primary) holding the first layers")
    return out


def balanced_cut(layer_bytes: list[float], budgets: list[float]) -> list[int]:
    """The contiguous assignment that leaves the cards equally full, whether or not it fits: minimizes the largest
    (card's layer bytes / card's budget), then the sum of squares of those fills. A card with no budget left counts as
    a 1-byte budget, so it gets one layer and the overflow shows in the numbers."""
    n, k = len(layer_bytes), len(budgets)
    if k < 1 or n < k:
        raise SplitError(f"{n} layers cannot go on {k} cards: every card needs at least one layer")
    prefix = [0.0]
    for b in layer_bytes:
        prefix.append(prefix[-1] + float(b))
    b_eff = [max(float(b), 1.0) for b in budgets]
    # best[j][i]: the best (largest fill, sum of squares, cuts) for the first i layers on the first j cards
    best: list[list[tuple[float, float, list[int]] | None]] = [[None] * (n + 1) for _ in range(k + 1)]
    best[0][0] = (0.0, 0.0, [])
    for j in range(1, k + 1):
        for i in range(j, n - (k - j) + 1):
            for m in range(j - 1, i):
                prev = best[j - 1][m]
                if prev is None:
                    continue
                fill = (prefix[i] - prefix[m]) / b_eff[j - 1]
                cand = (max(prev[0], fill), prev[1] + fill * fill, prev[2] + [m])
                cur = best[j][i]
                if cur is None or cand[0] < cur[0] - 1e-12 or (abs(cand[0] - cur[0]) <= 1e-12
                                                               and cand[1] < cur[1] - 1e-12):
                    best[j][i] = cand
    final = best[k][n]
    assert final is not None
    cuts = final[2] + [n]
    out: list[int] = []
    for p in range(k):
        out += [p] * (cuts[p + 1] - cuts[p])
    return out


def split_layers(layer_bytes: list[float], budgets: list[float], *, plan: str = "",
                 devices: list[int] | None = None) -> list[int]:
    """The card position of every layer (see the module docstring). `layer_bytes` is what each layer needs on its card
    (weights, LoRA and optimizer, and anything else that grows with the layer count); `budgets` what each card can
    give to layers. Raises SplitError, with the numbers, when the layers do not fit the budgets (also for a manual
    `plan`) or the plan is malformed."""
    n, k = len(layer_bytes), len(budgets)
    if k < 1 or n < k:
        raise SplitError(f"{n} layers cannot go on {k} cards: every card needs at least one layer")
    assignment = plan_assignment(plan, n, k, devices) if plan.strip() else balanced_cut(layer_bytes, budgets)
    over = check_budgets(layer_bytes, budgets, assignment, devices)
    if over:
        raise SplitError(over)
    return assignment


def check_budgets(layer_bytes: list[float], budgets: list[float], assignment: list[int],
                  devices: list[int] | None = None) -> str:
    """"" when every card's layers fit its budget, else a sentence with the numbers. A card is named by its nvidia-smi
    index when `devices` is given ("GPU 1", as in the log and on the pages), else by its position ("card 0")."""
    k = len(budgets)
    used = [0.0] * k
    for b, p in zip(layer_bytes, assignment):
        used[p] += float(b)
    bad = [p for p in range(k) if used[p] > float(budgets[p])]
    if not bad:
        return ""
    total, avail = sum(layer_bytes), sum(max(float(b), 0.0) for b in budgets)
    rows = "; ".join(f"{f'GPU {devices[p]}' if devices else f'card {p}'} needs {_gib(used[p])} for its layers "
                     f"{format_ranges(assignment, k)[p] or '-'} and has {_gib(float(budgets[p]))}" for p in bad)
    return (f"the layers do not fit: {rows} (all {len(layer_bytes)} layers {_gib(total)}, the cards give "
            f"{_gib(avail)} together)")
