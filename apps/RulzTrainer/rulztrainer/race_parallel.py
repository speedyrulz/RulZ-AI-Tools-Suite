"""A configuration race with one configuration per GPU at the same time (race_parallel). See race.py for the idea.

The trainer keeps one model copy per GPU (data parallel). In this mode the copies do not train one LoRA together:
each configuration of a wave trains its own LoRA on its own GPU's copy, the same steps at the same moment, and the
wave ends with each configuration's probe, as in the one-at-a-time race. A configuration left over by an odd count
trains alone, over every GPU when its step has batches enough (gradient_accumulation 2 or more) and the split is
faster, else on the first GPU. The winner then trains on alone the same way.

Every configuration owns its parameters (race.Variant.build_master); the copies' wrappers carry (race.attach) the
weights of the configuration that trains there, the same storage on the GPU it lives on. Rendering (probes, samples,
sweeps) goes through the shared code: every copy's wrappers are pointed at the configuration's weight average
(_rp_load_render), and the trainer's per-run attributes are bound to it (_rp_bound). Nothing here may copy into the
wrappers in place (DataParallelLoRA.sync_weights, lora.mirror_lora): what they carry are the lanes' own parameters.

Region sweeps and held-out photos work here as in a one-at-a-time race (report only): every configuration has its own
sweep (_race_make_sweep), run on its own step count after a step of its lane, and once before it trains (its step 0);
the sweep reads the configuration's weights the way its probe does (_rp_load_render, on the first GPU).

Not supported here: the identity loss (one shared module), torch.compile (the copies' threads would trace at once),
saved training states."""
from __future__ import annotations

import contextlib
import functools
import logging
import math
import time
from types import SimpleNamespace

import torch

from . import lrtaper
from . import race as race_mod
from .config import AUTOMAGIC, effective_optimizer
from .h3.model import placeholder_seed, same_placeholder_noise
from .multigpu import SpeedMeter, job_order, split_batches, step_seconds
from .steptry import StepTry

log = logging.getLogger("rulztrainer")
SPLIT_MIN_GAIN = 0.05  # a split must be this much faster than the first GPU alone to be used


def clock_status(clocks: dict, lead) -> dict:
    """The clock fields of a status update: every lane's clock by name (`shared`: lockstep wall time) and `clock_of`,
    the first lane while racing, the winner after (a lone lane). No top-level `clock` in a race."""
    return {"clock": None, "clock_racers": {n: c.to_dict() for n, c in clocks.items()}, "clock_of": lead.name}


def forward_backward(job, k: int = 0, copy: int = 0):
    """Forward + backward of one batch of one configuration on one model copy (the trainer's `work`, with the
    configuration's settings in the job). Returns (loss value, per-image multipliers, None). Module dropout
    (cfg.module_dropout, through ctx.module_drop) draws around it: k is the batch's place among its copy's batches of
    the step, copy the copy's place among its lane's copies (not its GPU: rows with one seed then draw alike)."""
    ctx = job[10]
    drop = getattr(ctx, "module_drop", None)
    silent = len(job) <= 11 or job[11] is None  # (no sound in the batch: its audio layers do not run)
    from .trainer import audio_only_batch

    if silent and audio_only_batch(job[1]):  # sound recordings in a lane whose audio loss is 0: nothing to train (the
        return 0.0, [1.0] * len(job[1]), None  # video side is zeros): no forward, no backward
    with drop(ctx.cfg, job, k, copy, silent) if drop is not None else contextlib.nullcontext():
        return _forward_backward(job)


def _forward_backward(job):
    from . import lora as lora_mod
    from .archs import get_arch
    from .dataset import batch_loss_mask
    from .losses import apply_loss_mask, elementwise_loss, signal_correction

    (rmodel, rinj, rdev), batch, latents, embeds, mask, sigma, noise, regions, cur_step, n_total, ctx = job[:11]
    sound = job[11] if len(job) > 11 else None  # a batch with sound (LTX-2.3): (audio latents, their noise)
    cfg = ctx.cfg
    from .trainer import audio_only_batch, audio_trains, noise_audio

    if sound is not None and not audio_trains(cfg):  # audio_loss_weight 0: a silent batch (the step leaves it out too)
        sound = None
    audio_only = audio_only_batch(batch)
    if audio_only and sound is None:  # (forward_backward answers this first; kept for a direct caller)
        return 0.0, [1.0] * len(batch), None
    latents = latents.to(rdev, torch.float32)
    embeds, mask, sigma, noise = embeds.to(rdev), mask.to(rdev), sigma.to(rdev), noise.to(rdev)
    noise = signal_correction(noise, latents, sigma, cfg.signal_correction_noise)  # (0: the noise as it is)
    s = sigma.view(-1, *([1] * (latents.ndim - 1)))  # a still [B, C, h, w] or a clip [B, C, T, h, w]
    noisy = (1 - s) * latents + s * noise
    target = noise - latents
    noisy_in = noisy.to(torch.bfloat16)
    audio_per = None
    audio_seed = placeholder_seed(rmodel)  # MiniMax H3: this forward's silent audio rows, for the LoRA-off pass
    if sound is not None:  # noised to the batch's sigmas with its own noise, as the single-copy step does
        a_lat, a_noise = sound[0].to(rdev, torch.float32), sound[1].to(rdev, torch.float32)
        arch = getattr(ctx, "arch", None) or get_arch(cfg)
        audio_in, audio_target = noise_audio(arch, sigma, a_lat, a_noise)  # at the audio's own level (arch.audio_sigma)
        pred, pred_audio = rmodel(noisy_in, sigma * 1000.0, embeds, mask, **arch.model_kwargs(None, audio=audio_in))
        pred = pred.float()
        audio_per = (pred_audio.float() - audio_target).pow(2).mean(dim=(1, 2))
        del pred_audio
    else:
        pred = rmodel(noisy_in, sigma * 1000.0, embeds, mask).float()
    sq = None if audio_only else elementwise_loss(cfg.loss_type, pred, target, latents, noise, sigma)
    if audio_only:  # no video loss for a recording: its sound's alone (below)
        pass
    elif regions is not None and cfg.region_weights:
        sq = sq * regions.weight.to(rdev)
    elif regions is not None and cfg.region_class_weights:  # fixed class weights (no watch or steering in a race)
        from . import regionwatch

        fixed = regionwatch.parse_class_weights(cfg.region_class_weights)
        class_w = regionwatch.weight_maps([rm.parts for rm in regions.meta], [fixed] * len(batch), sq) if fixed else None
        if class_w is not None:
            sq = sq * class_w
    pair_masks = None if audio_only else batch_loss_mask(batch)  # LoRA Isolation's pairs (the stranger's background)
    if pair_masks is not None:  # and photos with ignored areas: what is masked stays out of the loss
        sq = apply_loss_mask(sq, pair_masks)
    per = None if audio_only else sq.mean(dim=tuple(range(1, sq.ndim)))
    prior_cells = None
    if not audio_only and regions is not None and cfg.region_weights and cfg.region_prior_weight > 0:
        prior_cells, trains = regions.prior, getattr(regions, "trains", None)
        if trains is not None:  # a photo's ignored areas are left out of it too
            prior_cells = prior_cells * trains
    if prior_cells is not None and bool(prior_cells.any()):
        lora_mod.set_multiplier(rinj, 0.0)
        try:
            with torch.no_grad(), same_placeholder_noise(rmodel, audio_seed):
                base_pred = rmodel(noisy_in, sigma * 1000.0, embeds, mask).float()
        finally:  # an out-of-memory retry must not train with the LoRA switched off
            lora_mod.set_multiplier(rinj, 1.0)
        pm = prior_cells.to(rdev).float()
        prior = ((pred - base_pred).pow(2) * pm).sum(dim=(1, 2, 3)) / (pm.sum(dim=(1, 2, 3)) * pred.shape[1]).clamp(min=1)
        per = per + cfg.region_prior_weight * prior
    watched = per  # the loss watch compares the video's loss alone, as the single-copy step does
    if audio_per is not None:
        per = float(cfg.audio_loss_weight) * audio_per if per is None else per + float(cfg.audio_loss_weight) * audio_per
    weights = (getattr(ctx, "arch", None) or get_arch(cfg)).loss_weight(cfg, sigma)
    look = ctx.look(batch, cur_step) if getattr(ctx, "look", None) else None
    if look is not None:  # look_warmup: the look filter's outliers ease in
        weights = weights * torch.tensor(look, device=weights.device, dtype=weights.dtype)
    mults: list[float] = []
    if ctx.loss_watch is not None:
        notes = getattr(ctx, "watch_notes", None)  # the step's list: told once the step's last batch is through
        per_cpu, sig_cpu = (per if watched is None else watched).detach().cpu().tolist(), sigma.detach().cpu().tolist()
        for it, lv, sv in zip(batch, per_cpu, sig_cpu):
            # a regularisation picture or a sound recording: never recorded, judged or throttled
            if getattr(it, "reg", False) or getattr(it, "audio_only", False):
                mults.append(1.0)
                continue
            note = functools.partial(ctx.loss_watch.observe, cur_step, it.key, float(lv), float(sv))
            note() if notes is None else notes.append(note)
            mults.append(ctx.loss_watch.multiplier(it.key))
        if cfg.per_image_lr:
            weights = weights * torch.tensor(mults, device=weights.device, dtype=weights.dtype)
    scales = [float(getattr(it, "loss_scale", 1.0)) for it in batch]
    if any(s != 1.0 for s in scales):  # each item's loss weight (its dataset's weight, reg_weight), as the
        # single-copy training step applies it
        weights = weights * torch.tensor(scales, device=weights.device, dtype=weights.dtype)
    loss = (per * weights).mean() / n_total  # the step's update is the mean over all of its batches
    loss.backward()
    return loss.item(), mults, None


def work_list(entry):
    """One model copy's batches of a step, one after another: [(result, seconds, image tokens)]."""
    out = []
    for k, job in enumerate(entry[1]):
        t0 = time.perf_counter()
        ctx = job[10]
        res = forward_backward(job, k, getattr(ctx, "copy_of", {}).get(entry[0], 0))  # its .item() waits for the GPU, so
        out.append((res, time.perf_counter() - t0, job[2][0, 0].numel()))  # this is the batch's own time
    return out


class RaceParallelMixin:
    """The trainer's parallel race (see the module docstring); attributes come from Trainer."""

    # ------------------------------------------------------------ setup and binding
    def _rp_init(self) -> None:
        n = len(self.replicas)
        self.rp_speed = SpeedMeter(n)  # seconds per batch of each model copy, from the waves' steps
        self.rp_lanes: list[tuple] = []  # [(configuration, [model copies])] training now
        self.rp_done = 0  # optimizer steps of every configuration together (the progress counter)
        self.rp_times: list[float] = []  # wall seconds per (lockstep) step
        self.rp_t0 = time.time()
        for v in self.race.variants:
            v.build_master("cpu")
        self.race.active = self.race.variants[0]

    @contextlib.contextmanager
    def _rp_bound(self, v, writeback: bool = True):
        """The trainer's per-run attributes (settings, probe controller, image queue, curriculum, loss watch) as
        configuration `v`'s, for the shared code that renders, saves and starts a configuration; the weight average is
        off (the average is loaded into the wrappers instead) and the identity loss is not used."""
        st = v.state
        keep = (self.cfg, self.controller, self.ema, self.loss_watch, self.batcher, self.batch_iter,
                self.curriculum_w, self.ts_logit_shift, self.all_items, self.id_loss, self.race.active)
        self.cfg, self.controller, self.ema = v.cfg, st.get("controller"), None
        self.loss_watch = st.get("loss_watch")
        self.batcher, self.batch_iter = st.get("batcher"), st.get("batch_iter")
        self.curriculum_w, self.ts_logit_shift = st.get("curriculum_w"), st.get("ts_logit_shift", 0.0)
        self.all_items = st.get("items", self.all_items)
        self.id_loss = None
        self.race.active = v
        try:
            yield
        finally:
            if writeback:
                st.update(curriculum_w=self.curriculum_w, ts_logit_shift=self.ts_logit_shift, batcher=self.batcher,
                          batch_iter=self.batch_iter, loss_watch=self.loss_watch)
            (self.cfg, self.controller, self.ema, self.loss_watch, self.batcher, self.batch_iter, self.curriculum_w,
             self.ts_logit_shift, self.all_items, self.id_loss, self.race.active) = keep

    def _rp_view(self, v) -> dict:
        """The configuration's LoRA as renders and saves use it: its weight average when it has one."""
        return v.view(use_average=True)

    @torch.no_grad()
    def _rp_load_render(self, v) -> None:
        """Make every copy's wrappers carry the configuration's (averaged) weights, for a probe, samples or a sweep.
        Each copy is given tensors to hold, as _rp_place does, and nothing is copied into the ones it holds: those are
        the parameters of the configuration that trains there. (dp.sync_weights did that: the other lanes went on from
        this one's weights, and without a weight average their own probes and saves were of them too.) The caller
        places the lanes again before they train."""
        src = {name: dict(ns.adapter_params()) for name, ns in self._rp_view(v).items()}
        tmp = SimpleNamespace(weights=src, names=v.names, kind=v.kind, rank=v.rank, alpha=v.alpha, factor=v.factor,
                              scale=v.scale, dropout=v.dropout, block=v.block, stages=v.stages, constraint=v.constraint,
                              dora=v.dora, nora=getattr(v, "nora", False))
        for _, wrappers, _ in self.replicas:
            race_mod.swap_in(tmp, wrappers)

    def _rp_place(self, lanes) -> None:
        """Bring each lane's configuration to its GPU (its parameters, optimizer state and weight average), start it on
        its first turn, and make its model copies carry its weights."""
        fresh = []
        for v, reps in lanes:
            v.move_master(self.replicas[reps[0]][2])
            if not v.started:
                with self._rp_bound(v, writeback=False):
                    self._race_start_variant(v)
                fresh.append(v)
            for r in reps:
                race_mod.swap_in(v, self.replicas[r][1])
            race_mod.configure_backward(v.cfg, [self.replicas[r][0] for r in reps])
        self.rp_lanes = list(lanes)
        if fresh and self._rp_first_sweeps(fresh):  # their sweeps loaded their weights into the copies: carry the lanes' again
            for v, reps in lanes:
                for r in reps:
                    race_mod.swap_in(v, self.replicas[r][1])

    def _rp_first_sweeps(self, fresh: list) -> bool:
        """Configurations that just started: each one's first region sweep, at its own step 0 (a sweep of the
        configuration before it trains). True when any ran."""
        ran = False
        for v in fresh:
            sweep = v.state.get("sweep")
            if sweep is not None and sweep.due(v.state["step"]):
                self._rp_sweep(v, v.state["step"])
                ran = True
        return ran

    def _rp_sweep(self, v, step: int) -> None:
        """A region sweep of configuration v at its own step: its (averaged) weights are loaded into the first copy's
        wrappers by _rp_load_render, as for its probe, and the sweep reads them on the first GPU. Report only. The
        copies' wrappers carry other weights afterwards: the caller places the lanes again."""
        def job():
            try:
                self._rp_load_render(v)
            except Exception as e:  # noqa: BLE001  (report only: a failed load turns this configuration's sweeps off)
                self._race_sweep_failed(v, step, e)
                return
            self._race_sweep_run(v, self.replicas[0][0], step)

        with self._rp_bound(v, writeback=False):
            self._side_job(f"The region sweep of {v.name} at step {step}", job)

    def _rp_park(self, v) -> None:
        """A configuration that is not training: its parameters, optimizer state and average on the CPU."""
        v.move_master("cpu")

    # ------------------------------------------------------------ planning a wave
    def _rp_split_reps(self) -> list[int]:
        """The model copies a lone configuration trains over: all of them when its step has a batch for each and the
        measured speeds say that is faster than the first copy alone, else just the first."""
        n, ga = len(self.replicas), max(1, int(self.race_base.gradient_accumulation))
        k = min(n, ga)
        if k < 2:
            return [0]
        if self.rp_speed.ready():
            times = self.rp_speed.times()[:k]
            counts = split_batches(times, ga)
            if step_seconds(times, counts) >= ga * times[0] * (1 - SPLIT_MIN_GAIN):
                log.info("Race: a lone configuration trains on %s alone (splitting its %d batches over %d GPUs is "
                         "not faster)", self.replicas[0][2], ga, k)
                return [0]
        return list(range(k))

    def _rp_plan(self, wave: list) -> list[tuple]:
        """[(configuration, [model copies])]: one copy each for a wave of several, the split or the first for one."""
        if len(wave) >= 2:
            return [(v, [i]) for i, v in enumerate(wave[:len(self.replicas)])]
        return [(wave[0], self._rp_split_reps())]

    def _rp_counts(self, reps: list[int]) -> list[int]:
        """Batches per model copy of a lane's step: the lane's gradient_accumulation batches, split by speed."""
        ga = max(1, int(self.race_base.gradient_accumulation))
        if len(reps) == 1:
            return [ga]
        if self.rp_speed.ready():
            return split_batches([self.rp_speed.times()[r] for r in reps], ga)
        counts = [ga // len(reps)] * len(reps)
        for i in range(ga - sum(counts)):
            counts[i] += 1
        return counts

    # ------------------------------------------------------------ one lockstep step
    def _rp_step(self, lanes) -> None:
        """One optimizer step for every lane at the same moment: the batches of each, one model copy per GPU in
        threads, then each configuration's own optimizer step."""
        from .dataset import load_batch, train_batch
        from .archs import refuse_without_velocity
        from .trainer import (audio_trains, bad_gradients, bad_step_pictures, current_lr, draw_sigmas, free_cuda,
                              sigma_tokens, step_grad_norm)

        refuse_without_velocity(getattr(self, "arch", None), "race_parallel")  # (_forward_backward's own formulas)
        parking = getattr(self, "body_parking", None)
        if parking is not None:  # (the last probe's or samples' body scoring brought its models to the GPU)
            parking.park()
        t_step = time.perf_counter()
        entries, owners, step_images = [], [], {}
        watch_notes: list = []  # what the step's batches tell the lanes' loss watches (Trainer._watch_notes)
        sigmas: dict[int, list] = {}  # lane -> its micro-batches' sigmas (Keel's observe)
        sounding: set[int] = set()  # the lanes whose step has a batch with sound (its audio layers train)
        for v, reps in lanes:
            st, cfg = v.state, v.cfg
            counts = self._rp_counts(reps)
            n_total = sum(counts)
            look = None
            if getattr(self, "look_outliers", None):  # look_warmup: this lane's weights for the outliers
                look = (lambda batch, step, _cfg=cfg, _b=st.get("batcher"): self._look_factors(
                    batch, step, _cfg, _b, _cfg.batch_size * _cfg.gradient_accumulation))
            ctx = SimpleNamespace(cfg=cfg, loss_watch=st.get("loss_watch"), watch_notes=watch_notes, look=look,
                                  arch=self.arch,
                                  module_drop=getattr(self, "_module_drop", None),  # module_dropout: a lane's copies are 0, 1, ...
                                  copy_of={r: i for i, r in enumerate(reps)})
            per_rep: list[list] = [[] for _ in reps]
            step_sigma = None  # keel_pair_sigma: the lane's one sigma this step
            for k in job_order(counts):
                batch = next(st["batch_iter"])
                step_images[v.idx] = step_images.get(v.idx, 0) + len(batch)
                loaded = load_batch(batch, cfg, st["rng"])
                batch = train_batch(batch, loaded)  # (with the loss mask of its ignored areas, when it has any)
                latents, embeds, mask, regions = loaded
                tok = latents.shape[-2] * latents.shape[-1]
                shift = st["ts_logit_shift"] + (self._clean_offset(  # clean_share: the epoch's share
                    cfg, st["step"], tok, st.get("batcher"), cfg.batch_size * cfg.gradient_accumulation)
                    if cfg.clean_share else 0.0)
                sigma, step_sigma = draw_sigmas(cfg, latents.shape[0], st["gen"], shift,
                                                sigma_tokens(self.arch, latents), self.arch, step_sigma,
                                                st.get("ts_strata"))
                sigmas.setdefault(v.idx, []).append(sigma)
                noise = torch.randn(latents.shape, generator=st["gen"])
                audio = getattr(loaded, "audio", None)
                job = (self.replicas[reps[k]], batch, latents, embeds, mask, sigma, noise, regions,
                       st["step"] + 1, n_total, ctx)
                if audio is not None:  # (its noise drawn at any weight: the lane's later noise stays the same)
                    sound = (audio, torch.randn(audio.shape, generator=st["gen"]))
                    if audio_trains(cfg):  # audio_loss_weight 0: trained as a silent batch
                        job += (sound,)
                        sounding.add(v.idx)
                per_rep[k].append(job)
            for k, r in enumerate(reps):
                entries.append((r, per_rep[k]))
                owners.append(v.idx)
        tried = StepTry(self)
        while True:  # an out-of-memory error trains the same batches again, with the same noise levels and noise
            try:
                lists = self.dp.run(work_list, entries) if len(entries) > 1 else [work_list(entries[0])]
                break
            except torch.OutOfMemoryError:
                for _, reps in lanes:
                    for r in reps:
                        for m in self.replicas[r][1].values():
                            for p in m.adapter_params().values():
                                p.grad = None
                drop = getattr(self, "_drop_nvfp4_backward_caches", None)  # the kept W^T copies first
                if not ((drop is not None and drop("in a parallel race step")) or self._shrink_kept_blocks()):
                    raise
            # after the except block, whose traceback held the failed step's tensors
            watch_notes.clear()  # (the jobs hold this list: the next try tells the watches about its batches)
            tried.undo()
            free_cuda()
        for note in watch_notes:  # (a step trained again would have counted the failed attempt's pictures too)
            note()
        wall = time.perf_counter() - t_step
        for (r, _), lst in zip(entries, lists):
            if self.rp_done > 2:  # the first steps carry start-up costs, not the GPUs' speed
                for _, sec, tok in lst:
                    self.rp_speed.add(r, sec, tok)
        by_lane: dict[int, float] = {}
        for owner, lst in zip(owners, lists):
            by_lane[owner] = by_lane.get(owner, 0.0) + sum(res[0] for res, _, _ in lst)
        for v, reps in lanes:
            st, cfg = v.state, v.cfg
            race_mod.collect_grads(v, [self.replicas[r][1] for r in reps])
            grad_norm = step_grad_norm(st["params"], cfg.clip_norm)
            taper = lrtaper.before_step(cfg, st["optimizer"], st["step"], who=f"[{v.name}] ")
            if bad_gradients(st["params"], grad_norm):  # the step counts, but nothing of it reaches the LoRA
                st["bad_steps"] = st.get("bad_steps", 0) + 1  # each configuration's own streak
                mine = [i for i, owner in enumerate(owners) if owner == v.idx]
                self._skip_bad_step(st["step"] + 1, st["bad_steps"], pictures=bad_step_pictures(
                    [entries[i][1] for i in mine], [lists[i] for i in mine]))
                if not math.isfinite(by_lane[v.idx]):
                    by_lane[v.idx] = st["losses"][-1] if st["losses"] else 0.0
            else:
                st["bad_steps"] = 0
                observe = getattr(st["optimizer"], "observe", None)
                if observe is not None:  # Keel: the step's noise levels (its bands)
                    for s in sigmas.get(v.idx, ()):
                        observe(s)
                lr_mult = self._clean_lr_scale(  # clean_share: half the lr on the lower-share epochs
                    cfg, st["step"], st.get("batcher"), cfg.batch_size * cfg.gradient_accumulation) \
                    if cfg.clean_share else 1.0
                if lr_mult != 1.0:  # this step only
                    saved_lrs = [g["lr"] for g in st["optimizer"].param_groups]
                    for g in st["optimizer"].param_groups:
                        g["lr"] = g["lr"] * lr_mult
                st["optimizer"].step()
                if lr_mult != 1.0:
                    for g, lr0 in zip(st["optimizer"].param_groups, saved_lrs):
                        g["lr"] = lr0
                if effective_optimizer(cfg)[0] in AUTOMAGIC and cfg.automagic_lr_reset:
                    self._maybe_reset_lr(cfg, st["optimizer"])
                if st["ema"] is not None:
                    st["ema"].update(step_images[v.idx])
                if cfg.weight_noise > 0:  # on the configuration's own LoRA, before attach hands it to the replicas
                    self._apply_weight_noise(cfg, st["injected"], st["step"], False,  # (not on the audio layers
                                             skip=() if v.idx in sounding  # of a step without sound)
                                             else getattr(self, "audio_gradless_names", ()))
            if taper is not None:
                lrtaper.after_step(cfg, st["optimizer"], st["step"], taper)
            st["optimizer"].zero_grad(set_to_none=True)
            st["scheduler"].step()
            for r in reps:
                race_mod.attach(v, self.replicas[r][1])
            st["step"] += 1
            st["losses"].append(by_lane[v.idx])
            st["grad_norms"].append(grad_norm)
            clock = getattr(self, "race_clocks", {}).get(v.name)  # its own clock, ticked with the lockstep step's wall time
            if clock is not None:
                clock.tick(st["step"], wall, time.time() - self.rp_t0)
        self.rp_done += len(lanes)
        self.rp_times.append(wall)
        self._rp_log(lanes, by_lane, current_lr)

    def _rp_log(self, lanes, by_lane, current_lr) -> None:
        from .trainer import LR_READ_EVERY, STATUS_STEP_SECONDS, RateHistory, format_grad_norm, round_norms

        elapsed = time.time() - self.rp_t0
        total = self.race.estimate["total"]
        eta = elapsed / max(1, self.rp_done) * max(0, total - self.rp_done)
        if getattr(self, "rp_rates", None) is None:
            self.rp_rates = RateHistory()
        for k, (v, reps) in enumerate(lanes):
            st = v.state
            losses = st["losses"]
            avg = sum(losses[-50:]) / len(losses[-50:])
            lr_now = current_lr(st["optimizer"], st["scheduler"])
            if st["step"] % LR_READ_EVERY == 0 or st["step"] >= v.cfg.steps or v.name not in self.rp_rates.runs:
                self.rp_rates.note(st["optimizer"], st["step"], v.name)
            if st["step"] % LR_READ_EVERY == 0 and effective_optimizer(v.cfg)[0] in AUTOMAGIC and v.cfg.automagic_lr_reset:
                self._poll_lr_resets(v.cfg, st["optimizer"], who=f"[{v.name}] ")
            if st["step"] % 5 == 0 or self.rp_done <= len(lanes):
                last = self.rp_times[-5:]
                where = "+".join(str(self.replicas[r][2]) for r in reps)
                log.info("[%s] step %d/%d loss %.4f avg %.4f lr %.2e grad %s on %s %.1fs/it (last %d steps %.2fs "
                         "each)", v.name, st["step"], v.cfg.steps, by_lane[v.idx], avg, lr_now,
                         format_grad_norm(st["grad_norms"][-1], v.cfg.clip_norm), where,
                         elapsed / max(1, len(self.rp_times)), len(last), sum(last) / len(last))
            if k == 0:  # the Monitor's loss chart follows the first lane
                self.status.update(every=STATUS_STEP_SECONDS if st["step"] < v.cfg.steps else 0.0,
                                   step=self.rp_done, total=total, loss=by_lane[v.idx], avg_loss=avg, elapsed=elapsed,
                                   eta=eta, lr=lr_now, losses=losses[-2000:], grad_norm=st["grad_norms"][-1],
                                   grad_norms=round_norms(st["grad_norms"][-2000:]), grad_clip=v.cfg.clip_norm,
                                   step_times=[round(t, 3) for t in self.rp_times[-2000:]], race=self._race_status(),
                                   race_step=st["step"], **self.rp_rates.status(v.name),
                                   **clock_status(getattr(self, "race_clocks", {}), v))

    # ------------------------------------------------------------ events of a lane after a step
    def _rp_events(self, v, asked=()) -> bool:
        """Loss-watch epoch end, checkpoint and sample of a lane after its step (asked: Save now and Sample now, which
        go to every lane training now). True when something loaded other weights into the wrappers (the lanes then
        carry theirs again)."""
        st, cfg = v.state, v.cfg
        step, hit = st["step"], False
        watch = st.get("loss_watch")
        if watch is not None and watch.epoch_complete():
            with self._rp_bound(v):
                summary = watch.end_epoch(step)
                log.info("Loss watch epoch %d [%s]: %s (median residual %.3f, %d/%d active)", summary["epoch"], v.name,
                         summary["counts"], summary["median"] or 0.0, summary["active"], summary["total"])
                self.status.update(loss_watch=summary)
                self._refresh_batcher_weights()
        if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:  # 0: the final save only
            with self._rp_bound(v):
                # each configuration counts its own failed checkpoints: a wave saves several at one step, and together
                # they would reach the limit there
                self.save_fails = st.get("save_fails", 0)
                try:
                    self._periodic_save(self._rp_view(v), step)
                finally:
                    st["save_fails"] = self.save_fails
            if st["save_fails"]:
                log.warning("Race: the checkpoint of %s at step %d was not saved", v.name, step)
        elif "save" in asked and step < cfg.steps:
            with self._rp_bound(v):
                self._asked_job(f"The save of {v.name} at step {step}", lambda: self.save(self._rp_view(v), step))
        if cfg.sample_prompts and cfg.sample_every > 0 and step % cfg.sample_every == 0 and step < cfg.steps:
            with self._rp_bound(v):
                self._rp_load_render(v)
                self._side_job(f"Sampling at step {step}", lambda: self.sample_images(self.replicas[0][0], step))
            hit = True
        elif "sample" in asked and step < cfg.steps:
            with self._rp_bound(v):
                self._rp_load_render(v)
                self._asked_job(f"Sampling at step {step}", lambda: self.sample_images(self.replicas[0][0], step))
            hit = True
        sweep = st.get("sweep")  # its own region sweep, on its own step count (report only)
        if sweep is not None and sweep.due(step, last=step >= cfg.steps):
            self._rp_sweep(v, step)
            hit = True
        return hit

    def _rp_stop_requested(self) -> bool:
        return self.stop_file.exists()

    # ------------------------------------------------------------ manual drops
    def _rp_manual_drops(self, lanes: list) -> bool:
        """The Monitor's Drop button (RACE_DROP in the job folder): drop each named configuration, one of the lanes or
        not. A lane that is dropped leaves `lanes`; the others go on where they are. Returns True when anything
        changed (a lane left, or the race is decided)."""
        request = self.job_dir / "RACE_DROP"
        if not request.exists():
            return False
        try:
            names = [x.strip() for x in request.read_text(encoding="utf-8").splitlines() if x.strip()]
            request.unlink()
        except OSError:
            return False
        rr = self.race
        changed = False
        for name in names:
            v = next((x for x in rr.variants if x.name == name), None)
            if v is None or not v.alive or rr.schedule.done:
                log.warning("Race: cannot drop %r (not in the race any more)", name)
                continue
            rr.schedule.drop(v.idx)
            log.info("Race: %s dropped by request at its step %d", v.name, v.state.get("step", 0))
            self._race_drop(v)
            lanes[:] = [(x, reps) for x, reps in lanes if x is not v]
            changed = True
            if rr.schedule.done:
                break
        if names:
            self._rp_report()
        return changed

    # ------------------------------------------------------------ the race
    def _rp_probe(self, v):
        """The configuration's probe at the end of its turn; returns its smoothed combined score and whether the
        controller asks to stop (only the winner may)."""
        st = v.state
        with self._rp_bound(v):
            self._rp_load_render(v)
            stop = self._side_job(f"The probe of {v.name} at step {st['step']}", lambda: self.run_probe(
                self.replicas[0][0], st["step"], st["optimizer"], st["scheduler"], self._rp_view(v), ema=st.get("ema"),
                sync_replicas=False), False)  # a pull moves v's own parameters
            score = self.controller.combined_ema if self.controller is not None else None
        return score, stop

    def _rp_train_lanes(self, lanes: list, target: int | None) -> str:
        """Train the lanes in lockstep until each reaches `target` steps (a probe, or the run's end for the winner).
        Returns "done", "stop" (a stop was requested) or "changed" (a lane was dropped by hand)."""
        while lanes and any(v.state["step"] < (target if target is not None else v.cfg.steps) for v, _ in lanes):
            self._rp_step(lanes)
            asked = self._take_requests(any(v.state["step"] < v.cfg.steps for v, _ in lanes))
            moved = False
            for v, _ in list(lanes):
                moved = self._rp_events(v, asked) or moved
            if moved:
                self._rp_place(lanes)  # events loaded other weights: every lane carries its own again
            if self._rp_manual_drops(lanes):
                return "changed"
            if self._rp_stop_requested():
                log.info("Stop requested at step %d", lanes[0][0].state["step"])
                return "stop"
        return "done"

    def _race_parallel_main(self, items, backprop) -> None:
        """The whole parallel race and the winner's training to the end of the run."""
        from .trainer import free_cuda

        rr, base = self.race, self.race_base
        model = self.replicas[0][0]
        self._rp_init()
        self.crash_save = self._rp_crash_save
        v0 = rr.variants[0]
        if base.sample_prompts and base.sample_before_training:
            with self._rp_bound(v0):
                self._rp_load_render(v0)
                self.sample_images(model, 0)
        if base.probe_at_start or (getattr(self.body_scorer, "needs_strangers", False) and base.probe_body_prompt):
            with self._rp_bound(v0):
                self._rp_load_render(v0)
                self.run_probe(model, 0, None, None, self._rp_view(v0))
            for v in rr.variants[1:]:  # every configuration starts from the same base model
                v.state["controller"].update(0, *self.last_probe)
        model.train()
        self.dp.train(True)
        self._setup_checkpointing(items, backprop)
        self.status.update(stage="training", step=0)
        self._offer_requests()
        self.rp_t0 = time.time()
        pe = base.probe_every
        stopped = False
        while rr.running and not stopped:
            wave = [rr.variants[i] for i in rr.schedule.wave(len(self.replicas))]
            lanes = self._rp_plan(wave)
            log.info("Race round %d: %s", rr.schedule.round, "; ".join(
                f"{v.name} on {'+'.join(str(self.replicas[r][2]) for r in reps)}" for v, reps in lanes))
            self._rp_place(lanes)
            self.status.update(race=self._race_status())
            target = (lanes[0][0].state.get("step", 0) // pe + 1) * pe
            outcome = self._rp_train_lanes(lanes, target)
            while outcome == "changed" and lanes and rr.running and any(v.state["step"] < target for v, _ in lanes):
                outcome = self._rp_train_lanes(lanes, target)  # one was dropped by hand: the others finish their turn
            if outcome == "stop":
                stopped = True
                break
            for v, reps in list(lanes):
                if not v.alive or rr.schedule.done:
                    continue
                self._rp_probe(v)
                self._race_record(v, v.state.get("controller"))
                self._rp_log_round(rr)
                for i in rr.schedule.just_dropped:
                    self._race_drop(rr.variants[i])
            for v, _ in lanes:
                if v.alive and not rr.schedule.done:
                    self._rp_park(v)
            self.rp_lanes = []
            free_cuda()
            self._rp_report()
        if stopped:
            self._offer_requests(False, final_samples=False)
            self._rp_stop_save(lanes)
            self.crash_save = None
            self._race_report()
            self.status.update(stage="finished", done=True)
            return
        self._rp_winner(rr.variants[rr.schedule.alive[0]], model)

    def _rp_report(self) -> None:
        """race.json while the race runs: it is written again after every round, so a failed write does not end it."""
        self._side_job("Writing race.json", self._race_report)

    def _rp_log_round(self, rr) -> None:
        if rr.schedule.history and getattr(self, "_rp_logged_rounds", 0) < len(rr.schedule.history):
            self._rp_logged_rounds = len(rr.schedule.history)
            log.info("Race round %s", race_mod.describe_round(rr.schedule.history[-1], rr.schedule))

    def _rp_crash_save(self) -> None:
        """After an error: the configurations training now, each in its usual checkpoint file (a race keeps no
        states). One whose file cannot be written does not keep the others from theirs."""
        for v, _ in self.rp_lanes:
            if v.alive and v.state["step"] > 0:  # (one dropped by hand has its _dropped file)
                try:
                    with self._rp_bound(v):
                        self._emergency_save(self._rp_view(v), v.state["params"], v.state["step"])
                except Exception:  # noqa: BLE001
                    log.exception("Could not save %s after the error", v.name)

    def _rp_stop_save(self, lanes) -> None:
        log.warning("Stopped before the race was decided; the final saves are the configurations that were training "
                    "(the others are in race.json and their _dropped files)")
        for v, _ in lanes:
            with self._rp_bound(v):
                self.save(self._rp_view(v), v.state["step"], final=True)

    def _rp_winner(self, win, model) -> None:
        """One configuration left: it trains on alone (over every GPU when that is faster) as the run, with the run's own
        file names, to the end of the run."""
        from .trainer import free_cuda

        rr = self.race
        rr.active = win
        self._race_finish()
        pe = win.cfg.probe_every
        lanes = self._rp_plan([win])
        self._rp_place(lanes)
        stop = False
        while win.state["step"] < win.cfg.steps and not stop:
            target = min(win.cfg.steps, (win.state["step"] // pe + 1) * pe)
            outcome = self._rp_train_lanes(lanes, target)
            if outcome == "stop":
                break
            final_too = rr.schedule.keeps_all  # the last one is scored at its last step like the others were
            if win.state["step"] % pe == 0 and (win.state["step"] < win.cfg.steps or final_too) \
                    and "controller" in win.state:
                _, stop = self._rp_probe(win)
                if stop:
                    log.info("Likeness controller: stopping at step %d", win.state["step"])
                self._rp_place(lanes)
        self._offer_requests(False)
        step = win.state["step"]
        with self._rp_bound(win):
            self._rp_load_render(win)
            path = self.save(self._rp_view(win), step, final=True)
            self.crash_save = None
            if win.cfg.sample_prompts:
                self._side_job("The final samples", lambda: self._final_samples(model, step))
        free_cuda()
        self._race_decide()
        self._race_report()
        self.status.update(stage="finished", done=True)
        log.info("Done. Final LoRA: %s", path)
