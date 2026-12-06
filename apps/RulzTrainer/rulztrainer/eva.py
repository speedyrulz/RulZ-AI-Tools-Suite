"""EVA, Explained Variance Adaptation (arXiv 2410.07170), as an opt-in start for a LoRA: lora_init: eva.

A short pass over the real training data (a few batches, forwarded once each with no gradient) collects the input of
every LoRA layer and finds its top principal directions with an incremental PCA. Each layer's lora_down (A) then
starts as those directions and lora_up (B) at zero, so the base model is unchanged at step 0 and the saved file is a
normal LoRA. With eva_rho above 1 the rank is also redistributed between the layers by how much variance their
directions explain (a layer may get up to round(lora_rank x eva_rho)), which gives a rank per layer; the total rank,
and so about the number of weights, is the same as a plain run's. alpha follows the rank (alpha x r_l / lora_rank), so
every layer's scale alpha / rank stays what the run asked for.

Ported from PEFT's EVA (peft/tuners/lora/eva.py and peft/utils/incremental_pca.py, Copyright 2024-present the
HuggingFace Inc. team, Apache License 2.0), trimmed to what this trainer needs: the IncrementalPCA's low-rank path, the
convergence test of PEFT's SVDHook, and PEFT's rank distribution. Where this differs on purpose:
  - every measured layer keeps at least rank 1 (PEFT can give a layer rank 0 and drop it);
  - layers the pass cannot measure keep the default start at the base rank and stay out of the rank budget (PEFT
    starts those layers the default way as well, with a warning); layers measured but not settled in time use what they
    have, with a warning (PEFT raises);
  - layers that read one and the same tensor (q, k, v) share one PCA and one rank, found in the first forward by
    identity (or equal content) while the tensors are alive, not by hashing the inputs in a separate forward;
  - a layer's input rows are capped (EVA_MAX_ROWS, a seeded random subset), because a video batch has far more tokens
    than a language-model batch;
  - smaller numeric choices: the exact SVD once 2 x the components reach the matrix's smaller side (svd_lowrank's q
    cannot pass it), the incremental mean-correction row in fp32 (PEFT's can promote to fp64), and whitening divides
    by the square root of max(singular value, 1e-12) (PEFT by the unclamped value);
  - at rho 1 a group keeps the most components any of its layers wants; above 1 the rank of a group costs one per
    layer in it, so groups of different sizes may leave a rank or two of the budget unspent (PEFT counts each shared
    input once).
Nothing here touches the random streams, the batches or any state of the training that follows: the trainer builds the
pass's batches from its own generators (Trainer._eva_batches).
"""
from __future__ import annotations

import logging
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from . import lora as lora_mod

log = logging.getLogger("rulztrainer")

EVA_MAX_ROWS = 8192  # the most input rows of one layer's forward that go into its PCA (a seeded random subset above)
EVA_SEED_OFFSET = 7001  # the pass's own generators are seeded cfg.seed + this
LOWRANK_SEED = 42  # PEFT's lowrank_seed
WINDOW = 6  # distinct layer inputs held at once while a forward looks for layers that read the same tensor
MIN_PATIENCE = 8  # batches before the pass stops with layers still unseen or never measured


class EvaError(RuntimeError):
    """The EVA start pass could not finish: the run stops instead of starting with a plain LoRA."""


def wants_eva(cfg) -> bool:
    return str(getattr(cfg, "lora_init", "default")) == "eva"


# ---------------------------------------------------------------- incremental PCA (PEFT's, lowrank path)


def _acc_dtype(device) -> torch.dtype:
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


class IncrementalPCA:
    """Incremental PCA over batches (scikit-learn's algorithm as PEFT ports it): the data is centred, and each
    partial_fit takes the SVD of the previous components (scaled by their singular values), the new centred batch and
    a mean-correction row. After a fit: components_ [k, features], singular_values_ [k], explained_variance_ratio_ [k]
    (each component's share of the variance seen so far), mean_, var_. The SVD is torch.svd_lowrank with q = 2k and a
    fixed seed (the exact SVD when 2k reaches the matrix's smaller side); the random generator's state around it is
    restored, so nothing else sees it."""

    def __init__(self, n_components: int, seed: int = LOWRANK_SEED, niter: int = 4):
        self.n_components = int(n_components)
        self.seed, self.niter = int(seed), int(niter)
        self.components_ = self.singular_values_ = self.explained_variance_ratio_ = None
        self.mean_ = self.var_ = None
        self.n_samples_seen_ = 0
        self.n_features_ = None

    def _svd(self, x: torch.Tensor):
        k = self.n_components
        small = min(x.shape)
        if 2 * k >= small:
            return torch.linalg.svd(x, full_matrices=False)
        if x.device.type == "cuda":  # only this device's generator is seeded, and every one touched is put back
            with torch.random.fork_rng(devices=[x.device.index]):
                with torch.cuda.device(x.device):
                    torch.cuda.manual_seed(self.seed)
                u, s, v = torch.svd_lowrank(x, q=2 * k, niter=self.niter)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(self.seed)
                u, s, v = torch.svd_lowrank(x, q=2 * k, niter=self.niter)
        return u, s, v.mH

    @torch.no_grad()
    def partial_fit(self, data: torch.Tensor, copy: bool = True) -> "IncrementalPCA":
        """Fit one batch [rows, features]. copy=False: `data` is fp32 and the caller's to be overwritten. The batch is
        centred in place below, so with copy an fp32 batch is cloned first (detach() and .to() hand back the caller's
        storage, and a hook's batch is the layer's live input)."""
        x = data.detach()
        if copy and x.dtype == torch.float32:
            x = x.clone()
        x = x.to(torch.float32)
        n, f = x.shape
        k = self.n_components
        first = self.components_ is None
        if first:
            if k > min(n, f):
                raise ValueError(f"n_components={k} needs at least that many rows ({n}) and features ({f})")
            self.n_features_ = f
        elif f != self.n_features_:
            raise ValueError("the number of features differs from the first batch's")
        acc = _acc_dtype(x.device)
        last_n = self.n_samples_seen_
        total = last_n + n
        new_sum = x.sum(dim=0, dtype=acc)
        last_sum = self.mean_ * last_n if self.mean_ is not None else torch.zeros(f, dtype=acc, device=x.device)
        mean = (last_sum + new_sum) / total
        temp = x - (new_sum / n).to(x.dtype)
        correction = temp.sum(dim=0, dtype=acc).square()
        temp.square_()
        new_var = temp.sum(dim=0, dtype=acc) - correction / n
        del temp
        if self.var_ is None:
            var = new_var / total
        else:
            ratio = last_n / n
            var = (self.var_ * last_n + new_var + ratio / total * (last_sum / ratio - new_sum).square()) / total
        if first:
            x -= mean.to(x.dtype)
        else:
            batch_mean = x.mean(dim=0)
            x -= batch_mean
            factor = math.sqrt(last_n / total * n)
            fix = (factor * (self.mean_ - batch_mean.to(acc))).to(x.dtype)
            x = torch.vstack((self.singular_values_.view(-1, 1) * self.components_, x, fix.unsqueeze(0)))
        u, s, vt = self._svd(x)
        del x
        signs = torch.sign(vt[torch.arange(vt.shape[0], device=vt.device), vt.abs().argmax(dim=1)])  # sklearn's svd_flip
        vt = vt * signs.view(-1, 1)
        denom = (var * total).sum()
        share = s.to(acc).square() / denom if float(denom) > 0.0 else torch.zeros_like(s, dtype=acc)
        self.components_ = vt[:k].clone()
        self.singular_values_ = s[:k].clone()
        self.explained_variance_ratio_ = share[:k].to(torch.float32)
        self.mean_, self.var_, self.n_samples_seen_ = mean, var, total
        return self


# ---------------------------------------------------------------- the rank distribution


def distribute_ranks(ratios: dict[str, Sequence[float]], members: dict[str, int], budget: int) -> dict[str, int]:
    """PEFT's rank distribution with a floor of 1. `ratios[g]`: the explained-variance ratios of group g's components
    (largest first; its length is the most rank g can take); `members[g]`: how many layers share g's input (a rank
    costs that many); `budget`: the total rank to hand out (the measured layers' base ranks added up). Every group
    gets 1 for each of its layers; the rest of the budget goes to the components after the first, in the order of
    their ratios over every group, a group's components in turn (a component that no longer fits the budget closes its
    group: layers that share an input always get one rank). Returns the rank of each group's layers. The total is the
    budget unless the groups' components run out or the last places do not fit a group's cost."""
    order = list(ratios)
    rank = {g: 1 for g in order}
    remaining = int(budget) - sum(int(members[g]) for g in order)
    if remaining <= 0:
        return rank
    cand = sorted((-(float(r) if r == r else 0.0), gi, j) for gi, g in enumerate(order)
                  for j, r in enumerate(ratios[g]) if j >= 1)
    closed = set()
    for _, gi, j in cand:
        g = order[gi]
        if g in closed or rank[g] != j:
            continue
        cost = int(members[g])
        if cost > remaining:
            closed.add(g)
            continue
        rank[g] += 1
        remaining -= cost
        if remaining <= 0:
            break
    return rank


# ---------------------------------------------------------------- the collector


class _Group:
    """Layers that read one tensor: one PCA between them (the first layer seen, `head`, collects)."""

    def __init__(self, head: str, k: int):
        self.head, self.members, self.k = head, [head], int(k)
        self.pca: IncrementalPCA | None = None
        self.converged: torch.Tensor | None = None  # bool [components]: cosine to the previous batch's >= tau
        self.fits = 0
        self.skips = 0  # batches with fewer rows than components
        self.active = True  # still collecting (a settled group stops, and starts again when its rank grows)


class _EvaHook:
    """The forward pre-hook on one LoRA layer (a class, so what is left behind can be told from other hooks)."""

    def __init__(self, collector: "EvaCollector", name: str):
        self.collector, self.name = collector, name

    def __call__(self, module, args, kwargs):
        self.collector.on_input(self.name, args, kwargs)


class EvaCollector:
    """Forward pre-hooks on LoRA wrappers (the layer's input before its dropout), each group's PCA and the settle test.
    wanted[name]: the components that layer may use (round(base rank x rho), at most its input width). redistribute
    (rho above 1): the ranks are shared out by distribute_ranks; without it every group keeps the most components any
    of its layers wants (as PEFT does at rho 1), so a race's highest-rank row gets directions that settled."""

    def __init__(self, wrappers: dict, wanted: dict[str, int], tau: float, max_rows: int = EVA_MAX_ROWS, seed: int = 0,
                 base: dict | None = None, redistribute: bool = True):
        self.wrappers, self.wanted = wrappers, dict(wanted)
        self.redistribute = bool(redistribute)
        self.base = dict(base) if base is not None else {n: int(m.rank) for n, m in wrappers.items()}
        self.tau, self.max_rows = float(tau), int(max_rows)
        self.gen = torch.Generator().manual_seed(int(seed))  # the row subsets: not the run's generator
        self.group_of: dict[str, _Group] = {}
        self.groups: list[_Group] = []
        self.dist: dict[str, int] = {}
        self._window: list[tuple[str, torch.Tensor]] = []  # (head, its input): held until the forward ends, so `is` is sound
        self._handles: list = []

    # -- hooks
    def attach(self) -> None:
        for name, module in self.wrappers.items():
            self._handles.append(module.register_forward_pre_hook(_EvaHook(self, name), with_kwargs=True))

    def detach(self) -> None:
        """Every hook off, whatever happened; raises when one is somehow still there."""
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._window.clear()
        left = [n for n, m in self.wrappers.items() if any(isinstance(h, _EvaHook) for h in m._forward_pre_hooks.values())]
        if left:
            raise RuntimeError(f"EVA hooks were left on {len(left)} layers (e.g. {left[0]})")

    @torch.no_grad()
    def on_input(self, name: str, args: tuple, kwargs: dict) -> None:
        x = args[0] if args else kwargs.get("x")
        if not isinstance(x, torch.Tensor) or x.ndim < 2:
            return
        group = self.group_of.get(name)
        if group is None:
            group = self._place(name, x)
        if group.head != name or not group.active:
            return
        self._fit(group, x)

    def _place(self, name: str, x: torch.Tensor) -> _Group:
        """A layer's first input: it joins the group of a layer that just read the same tensor (the same object, or one
        of equal content; both held alive, so memory the allocator reused cannot match), else it starts one."""
        k = self.wanted[name]
        for head, y in self._window:
            if y is x or (y.shape == x.shape and y.dtype == x.dtype and y.device == x.device and torch.equal(y, x)):
                group = self.group_of[head]
                group.members.append(name)
                self.group_of[name] = group
                if k > group.k:
                    group.k = k
                    if group.pca is not None:
                        group.pca.n_components = k
                return group
        group = _Group(name, k)
        self.groups.append(group)
        self.group_of[name] = group
        self._window.append((name, x))
        del self._window[:-WINDOW]
        return group

    def _fit(self, group: _Group, x: torch.Tensor) -> None:
        rows = x.detach().reshape(-1, x.shape[-1])
        n, owned = rows.shape[0], False
        if n > self.max_rows:
            rows = rows[torch.randperm(n, generator=self.gen)[: self.max_rows].to(rows.device)]
            n, owned = self.max_rows, True
        k = min(group.k, rows.shape[1])
        if n < k:  # (PEFT skips a batch with fewer rows than components)
            group.skips += 1
            return
        owned = owned or rows.dtype != torch.float32
        rows = rows.to(torch.float32)
        previous = None
        if group.pca is None:
            group.pca = IncrementalPCA(k)
        else:
            previous = group.pca.components_
        group.pca.partial_fit(rows, copy=not owned)
        group.fits += 1
        if previous is not None:
            now = group.pca.components_
            m = min(previous.shape[0], now.shape[0])
            sim = torch.nn.functional.cosine_similarity(now[:m], previous[:m], dim=1)
            converged = torch.zeros(now.shape[0], dtype=torch.bool, device=now.device)
            converged[:m] = sim >= self.tau
            group.converged = converged

    # -- after a forward
    def _available(self, group: _Group) -> int:
        """The most components the group can hand out: the most any of its layers wants (PEFT gives layers that share
        an input the largest max_components), at most what its PCA holds."""
        return min(max(self.wanted[m] for m in group.members), int(group.pca.components_.shape[0]))

    def distribution(self) -> dict[str, int]:
        """The rank of each measured group's layers (distribute_ranks over the layers measured so far; without
        redistribute, every group's available components)."""
        if not self.redistribute:
            return {g.head: self._available(g) for g in self.groups if g.pca is not None}
        ratios, members, budget = {}, {}, 0
        for g in self.groups:
            if g.pca is None:
                continue
            ratios[g.head] = g.pca.explained_variance_ratio_[: self._available(g)].nan_to_num(0.0).tolist()
            members[g.head] = len(g.members)
            budget += sum(self.base[m] for m in g.members)
        return distribute_ranks(ratios, members, budget)

    def end_batch(self, batches_done: int, max_batches: int) -> bool:
        """A batch's forward is over: settle the groups (the first `rank` components of each moved less than tau since
        the previous batch) and say whether the pass can stop."""
        self._window.clear()
        measured = [g for g in self.groups if g.pca is not None]
        self.dist = self.distribution() if measured else {}
        for g in measured:
            g.active = not (g.converged is not None and bool(g.converged[: self.dist[g.head]].all()))
        waiting = any(n not in self.group_of for n in self.wanted) or len(measured) < len(self.groups)
        patience = min(max_batches, MIN_PATIENCE)
        if batches_done >= max_batches:
            return True
        if measured and not any(g.active for g in measured):
            return not waiting or batches_done >= patience
        return not measured and batches_done >= patience


# ---------------------------------------------------------------- the pass


@dataclass
class EvaResult:
    ranks: dict = field(default_factory=dict)  # measured layer -> its final rank
    components: dict = field(default_factory=dict)  # layer -> [n, in] directions, largest first (shared inside a group)
    singular: dict = field(default_factory=dict)  # layer -> their singular values
    group_of: dict = field(default_factory=dict)  # layer -> the layer whose PCA it shares
    unmeasured: list = field(default_factory=list)  # layers that kept the default start
    unsettled: list = field(default_factory=list)  # measured, not settled when the batches ran out
    base: dict = field(default_factory=dict)  # layer -> the rank it would have had
    n_layers: int = 0
    batches: int = 0
    seconds: float = 0.0
    peak_extra: dict = field(default_factory=dict)  # CUDA device -> bytes the pass added at its peak
    explained: dict = field(default_factory=dict)  # layer -> the share of variance its kept directions explain

    @property
    def settled(self) -> int:
        return len(self.ranks) - len(self.unsettled)

    @property
    def groups(self) -> int:
        return len(set(self.group_of.values()))

    def down(self, name: str, rank: int, whiten: bool = False) -> torch.Tensor | None:
        """A layer's lora_down for `rank` (CPU fp32; fewer rows when fewer directions were found), or None."""
        if name not in self.components:
            return None
        r = min(int(rank), self.components[name].shape[0])
        a = self.components[name][:r].detach().to("cpu", torch.float32)
        if whiten:
            a = a / self.singular[name][:r].detach().to("cpu", torch.float32).clamp_min(1e-12).sqrt().reshape(-1, 1)
        return a


def _collector_result(col: EvaCollector, names: list[str], batches: int, seconds: float, peak: dict) -> EvaResult:
    measured = [g for g in col.groups if g.pca is not None]
    dist = col.distribution() if measured else {}
    res = EvaResult(n_layers=len(names), batches=batches, seconds=seconds, peak_extra=peak)
    for g in measured:
        rank, avail = dist[g.head], col._available(g)
        settled = g.converged is not None and bool(g.converged[:rank].all())
        for m in g.members:
            res.ranks[m] = min(rank, avail)
            res.components[m], res.singular[m], res.group_of[m] = g.pca.components_, g.pca.singular_values_, g.head
            res.base[m] = col.base[m]
            res.explained[m] = float(g.pca.explained_variance_ratio_[:rank].sum())
            if not settled:
                res.unsettled.append(m)
    res.unmeasured = [n for n in names if n not in res.ranks]
    return res


def collect(wrappers: dict, run_batch: Callable[[int], bool], *, rho: float = 1.0, tau: float = 0.99,
            max_batches: int = 32, seed: int = 0, devices: Sequence = (), ranks: dict | None = None,
            max_rows: int = EVA_MAX_ROWS) -> EvaResult:
    """The pass: `run_batch(i)` forwards batch i (returns False when there are no more) while the hooks on `wrappers`
    ({name: LoRALinear}) collect; it stops when every measured layer has settled, or after max_batches. ranks: the
    components each layer wants before rho (default its wrapper's rank). Does not change any wrapper (apply_eva does).
    Raises EvaError when more than half of the layers could not be measured, or the forward runs out of memory."""
    names = list(wrappers)
    if not names:
        raise EvaError("EVA start: there are no LoRA layers to measure")
    base = {n: int((ranks or {}).get(n, wrappers[n].rank)) for n in names}
    wanted = {n: max(1, min(int(round(base[n] * rho)), int(wrappers[n].in_features))) for n in names}
    col = EvaCollector(wrappers, wanted, tau, max_rows, seed, base, redistribute=float(rho) > 1.0)
    cuda = [torch.device(d) for d in devices if str(d).startswith("cuda") and torch.cuda.is_available()]
    before = {}
    for d in cuda:
        before[d] = torch.cuda.memory_allocated(d)
        torch.cuda.reset_peak_memory_stats(d)
    done, t0 = 0, time.perf_counter()
    col.attach()
    try:
        with torch.no_grad():
            while done < max_batches:
                if not run_batch(done):
                    break
                done += 1
                if col.end_batch(done, max_batches):
                    break
    except torch.OutOfMemoryError as e:
        raise EvaError("EVA start ran out of memory while it read the data. A smaller batch_size, a lower resolution "
                       "or block_swap leave room for it (eva_batches does not: the pass holds one batch at a time); "
                       "lora_init: default starts without it") from e
    finally:
        col.detach()
    seconds = time.perf_counter() - t0
    peak = {str(d): max(0, int(torch.cuda.max_memory_allocated(d)) - before[d]) for d in cuda}
    if done == 0:
        raise EvaError("EVA start: the dataset gave no batch to read")
    res = _collector_result(col, names, done, seconds, peak)
    if len(res.unmeasured) * 2 > len(names):
        raise EvaError(f"EVA start could not measure {len(res.unmeasured)} of the {len(names)} LoRA layers (for example "
                       f"{', '.join(res.unmeasured[:3])}): they got no forward, or fewer input rows than directions. "
                       "Check the dataset and the targets, or use lora_init: default")
    return res


@torch.no_grad()
def apply_eva(res: EvaResult, wrappers: dict, whiten: bool = False) -> dict:
    """Start every measured layer from its directions: lora_down the first r_l of them (each divided by the square root
    of its singular value with whiten), lora_up zero, rank r_l, alpha alpha x r_l / rank (the scale stays the run's).
    The Parameters keep their identity (lora.resize_lora). Unmeasured layers are not touched. Returns the layers
    changed in rank, and A's mean row norm (what the default start gives for those shapes is DEFAULT_ROW_NORM)."""
    changed, norm_sum, norm_n = 0, 0.0, 0
    for name, r in res.ranks.items():
        m = wrappers[name]
        base_rank, base_alpha = int(m.rank), float(m.alpha)
        down = res.components[name][:r].to(torch.float32)
        if whiten:
            down = down / res.singular[name][:r].to(torch.float32).clamp_min(1e-12).sqrt().reshape(-1, 1)
        lora_mod.resize_lora(m, r, base_alpha * r / base_rank, down=down)
        changed += int(r != base_rank)
        norm_sum += float(down.norm(dim=1).sum())
        norm_n += int(r)
    return {"changed": changed, "mean_row_norm": norm_sum / norm_n if norm_n else 0.0}


DEFAULT_ROW_NORM = math.sqrt(1.0 / 3.0)  # kaiming_uniform(a=sqrt(5)) draws rows of norm sqrt(1/3) whatever the width


def init_variant(v, res: EvaResult, whiten: bool = False) -> int:
    """A race configuration's EVA start: its lora_down (the CPU weights Variant.init_lora made) takes the first
    `v.rank` directions of every layer the pass measured, lora_up stays zero. A layer the pass could not measure keeps
    the configuration's default start; a layer with fewer directions than the rank keeps the default for the rest of
    its rows. Returns the layers started from directions."""
    n = 0
    for name in v.names:
        down = res.down(name, v.rank, whiten)
        if down is None:
            continue
        v.weights[name]["lora_down"][: down.shape[0]] = down
        n += 1
    return n


# ---------------------------------------------------------------- reporting


def summary(res: EvaResult) -> dict:
    ranks = sorted(res.ranks.values())
    return {"layers": res.n_layers, "measured": len(res.ranks), "settled": res.settled, "groups": res.groups,
            "unmeasured": len(res.unmeasured), "batches": res.batches, "seconds": round(res.seconds, 1),
            "rank_min": ranks[0] if ranks else 0, "rank_median": statistics.median(ranks) if ranks else 0,
            "rank_max": ranks[-1] if ranks else 0, "changed": sum(1 for n, r in res.ranks.items() if r != res.base[n]),
            "peak_extra_gb": {d: round(b / 2**30, 2) for d, b in res.peak_extra.items()}}


def log_result(res: EvaResult, stats: dict, whiten: bool, applied: bool = True) -> None:
    s = summary(res)
    memory = ", ".join(f"{d} +{b:.1f} GB" for d, b in s["peak_extra_gb"].items()) or "n/a (CPU)"
    log.info("EVA start: %d of %d layers measured in %d batches (%.1f s; %d settled, %d sharing an input with another); "
             "ranks %s..%s, median %s%s; extra peak memory %s%s", s["measured"], s["layers"], s["batches"], s["seconds"],
             s["settled"], s["measured"] - s["groups"], s["rank_min"], s["rank_max"], s["rank_median"],
             f", {s['changed']} layers changed rank" if applied else "", memory,
             f"; A's mean row norm {stats['mean_row_norm']:.2f} (the default kaiming start gives "
             f"{DEFAULT_ROW_NORM:.2f} for any shape)" if applied and stats else "")
    if res.unmeasured:
        log.warning("EVA start: %d layers could not be measured (they got no forward, or fewer input rows than "
                    "directions) and keep the default start at rank %d (e.g. %s)", len(res.unmeasured),
                    max([res.base.get(n, 0) for n in res.unmeasured] or [0]) or 0, ", ".join(res.unmeasured[:3]))
    if res.unsettled:
        log.warning("EVA start: %d measured layers had not settled after %d batches (their directions still moved more "
                    "than eva_tau between batches); they start from what was found. More eva_batches, or a lower "
                    "eva_tau, settles them", len(res.unsettled), res.batches)
    if log.isEnabledFor(logging.DEBUG):
        lines = [f"  {n}: rank {r} (base {res.base[n]}), {100 * res.explained[n]:.1f}% of the variance in {r} directions"
                 for n, r in list(res.ranks.items())[:60]]
        log.debug("EVA start, per layer:\n%s%s", "\n".join(lines),
                  f"\n  ... {len(res.ranks) - 60} more" if len(res.ranks) > 60 else "")


def metadata(cfg, res: EvaResult | None = None) -> dict | None:
    """What a saved file records of its start (rulztrainer_lora_init, JSON); None for the default start, so a default
    run's files carry nothing new."""
    if not wants_eva(cfg):
        return None
    out = {"lora_init": "eva", "eva_rho": float(cfg.eva_rho), "eva_whiten": bool(cfg.eva_whiten),
           "eva_tau": float(cfg.eva_tau)}
    if res is not None:
        out["eva_batches"] = int(res.batches)
    return out
