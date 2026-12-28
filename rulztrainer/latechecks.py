"""Settings that pass TrainConfig.validate() but fail only once the trainer has started (after downloads, the model
load or the dataset scan): refused by runplan.first_checks before the start instead. Each rule asks the function the
run itself calls (comfy_files.planned_downloads, lora.parse_blocks, Arch.lora_module_names, lora._wrap,
multigpu.parse_split_plan, alignment.parse_layers, high_noise.refusal) and refuses only what fails whatever the data
and the machine are. When anything is unsure there is no refusal: a family that is only guessed (model_arch auto
without a readable file, a model link), a custom model file or folder (its layout may differ from the reference one),
a resume (it keeps the resumed LoRA's layout), Wan 2.2 A14B's expert pair, and anything that raises unexpectedly here.

Layouts come from the family's model class built on the meta device (runplan.FAMILY_MODEL: no weights), only when a
setting could make a layout fail (lora_blocks, lora_targets, network_type boft / glora / hra, attn_localize). Builds
run on one background thread and are cached (the model per family, the selected layers per targets and blocks).
check(cfg, wait): wait None waits for them (the trainer); a number of seconds waits at most that long and then gives
no refusal for what is not built yet (False / 0: never waits), so a page can ask again once the build is done. The
first build of a family takes 0.02-1.3 s on a CPU; SDXL's first takes about 50 s in a fresh process (diffusers'
first import), 0.5 s after that.
A rule skipped because its build is not ready is counted for whoever asks (watch(): a caller that works out many
answers from these checks, such as app/conflicts.py, can tell an answer that may change once the builds are done from
a settled one). A build that raised is not kept for good: it is tried again after RETRY_AFTER seconds, and until then
(as always) it refuses nothing."""
from __future__ import annotations

import contextlib
import dataclasses
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

PAIR_FAMILIES = ("wan22_14b", "wan22_14b_i2v")  # an expert pair: its layers are filtered per expert (no reference)
# FAMILY_MODEL builds MiniMax H3's video class for these, with an audio stream the image models do not have
OWN_CONFIG_FAMILIES = ("p_h3_image", "minimax_h3_image")
SHAPE_KINDS = ("boft", "glora", "hra")  # the kinds whose layer shapes can refuse a layer (lora._wrap / init_parts)
MODELS_KEPT = 3  # meta models kept (each is a few MB of module objects)
JOBS_KEPT = 512
RETRY_AFTER = 20.0  # seconds a build that raised stays as it is (no refusal) before the next ask builds it again

build_seconds: dict[str, float] = {}  # family -> seconds its first meta build took (for the report and tests)


class Later(Exception):
    """A build this check needs is still running and the caller does not wait for it."""


_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_jobs: OrderedDict = OrderedDict()  # key -> Future
_failed_at: dict = {}  # key -> time.monotonic() when its job raised
_models: OrderedDict = OrderedDict()  # family -> meta model
_probes: dict = {}  # (kind, sizes...) -> refusal text or None
_local = threading.local()  # .watch: the innermost watch() of this thread


class Watch:
    """What check() skipped for want of a build, on this thread, inside one watch() scope."""

    def __init__(self) -> None:
        self.later = 0  # rules skipped because the model build they need is not ready yet

    @property
    def pending(self) -> bool:
        return self.later > 0


@contextlib.contextmanager
def watch():
    """Counts, for this thread, the rules check() skips because a build they need is not ready (wait False or a
    number of seconds): `with latechecks.watch() as seen: ...; seen.pending`. Such an answer is not final: asked again
    once the builds are done, the checks may refuse what they did not. A build that raised is not counted (it refuses
    nothing until its retry). Scopes nest: the outer one counts the inner one's too."""
    outer = getattr(_local, "watch", None)
    seen = _local.watch = Watch()
    try:
        yield seen
    finally:
        _local.watch = outer
        if outer is not None:
            outer.later += seen.later


def _result(key, fn, wait):
    """fn() run once on the background thread (cached by key); its result, waiting as `wait` says. A job that raised
    is kept for RETRY_AFTER seconds (it raises again for each ask: no refusal, and no hammering), then built again."""
    global _pool
    with _lock:
        fut = _jobs.get(key)
        if fut is not None and fut.done() and not fut.cancelled() and fut.exception() is not None \
                and time.monotonic() - _failed_at.get(key, 0.0) >= RETRY_AFTER:
            del _jobs[key]
            _failed_at.pop(key, None)
            fut = None
        if fut is None:
            if _pool is None:
                _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rulz-latechecks")

            def run(key=key):
                try:
                    return fn()
                except BaseException:
                    _failed_at[key] = time.monotonic()
                    raise

            fut = _jobs[key] = _pool.submit(run)
            while len(_jobs) > JOBS_KEPT:
                _failed_at.pop(_jobs.popitem(last=False)[0], None)
        else:
            _jobs.move_to_end(key)
    try:
        return fut.result(timeout=None if wait is None else max(0.0, float(wait)))
    except FutureTimeout:
        if fut.done():  # (the job itself raised a TimeoutError, or finished just now: not a build still running)
            return fut.result()
        raise Later(key) from None


def _archs(wait):
    """rulztrainer.archs (torch: about 4 s the first time in a process)."""
    mod = sys.modules.get(f"{__package__}.archs")
    # (one another thread is still importing, as the WebUI does while it starts, has not all its names yet)
    if mod is not None and not getattr(getattr(mod, "__spec__", None), "_initializing", False):
        return mod
    if wait is None:
        from . import archs

        return archs
    return _result(("archs",), lambda: __import__(f"{__package__}.archs", fromlist=["archs"]), wait)


def _model(family):
    """The family's model on the meta device (background thread only)."""
    with _lock:
        model = _models.get(family)
        if model is not None:
            _models.move_to_end(family)
            return model
    import importlib

    import torch

    from .runplan import FAMILY_MODEL

    module, cls, *kwargs = FAMILY_MODEL[family]
    start = time.perf_counter()
    model_cls = getattr(importlib.import_module(f".{module}.model", __package__), cls)
    with torch.device("meta"):
        model = model_cls(**(kwargs[0] if kwargs else {}))
    build_seconds.setdefault(family, time.perf_counter() - start)
    with _lock:
        _models[family] = model
        while len(_models) > MODELS_KEPT:
            _models.popitem(last=False)
    return model


def _selected(family, targets, blocks, text_embedder, wait):
    """(name, out, in) of every layer the run wraps for these targets and lora_blocks (trainer._lora_names)."""
    def job():
        from .archs import arch_by_name
        from .lora import parse_blocks

        model = _model(family)
        names = arch_by_name(family).lora_module_names(model, list(targets), parse_blocks(blocks, len(model.layers)),
                                                       text_embedder)
        out = []
        for name in names:
            m = model.get_submodule(name)
            out.append((name, int(m.out_features), int(m.in_features)))
        return tuple(out)

    return _result(("names", family, tuple(targets), blocks, bool(text_embedder)), job, wait)


def _attention_blocks(family, wait):
    """(block count, blocks without a readable attention, the model's injection_layer_ids) of the reference model."""
    def job():
        from .alignment import attention_module

        model = _model(family)
        return (len(model.layers), tuple(i for i, b in enumerate(model.layers) if attention_module(b) is None),
                tuple(int(i) for i in getattr(model, "injection_layer_ids", ())))

    return _result(("attention", family), job, wait)


# ---------------------------------------------------------------- what the run will load


class _Run:
    """What one check() call knows about the run: the family and whether its layout is the reference one."""

    def __init__(self, cfg, wait):
        self.cfg, self.wait = cfg, wait
        self._memo = {}

    def memo(self, key, fn):
        if key not in self._memo:
            try:
                self._memo[key] = (fn(), None)
            except Later as e:
                self._memo[key] = (None, e)
        value, later = self._memo[key]
        if later is not None:
            raise later
        return value

    def downloads(self):
        """planned_downloads(cfg): a list, or the ValueError it raises (a files-source run only)."""
        def get():
            _archs(self.wait)  # (planned_downloads reads the family through archs)
            from .comfy_files import planned_downloads

            try:
                return planned_downloads(self.cfg)
            except ValueError as e:
                return e

        return self.memo("downloads", get)

    def family(self):
        """The family the run trains when it is certain, else None."""
        def get():
            cfg = self.cfg
            archs = _archs(self.wait)
            if cfg.model_arch and cfg.model_arch != "auto":  # (a model of another family is refused by detect_arch)
                return cfg.model_arch if cfg.model_arch in archs._ARCHS else None
            if cfg.transformer_link:
                return None
            if cfg.model_source == "files":
                if cfg.transformer_file:
                    return archs.arch_from_transformer_file(cfg.transformer_file)  # (None: unreadable)
                return archs.guess_arch_name(cfg)  # the file to download is picked by this name (planned_downloads)
            if cfg.model_source == "hf":
                from .config import MODEL_PRESETS

                if cfg.model_path in MODEL_PRESETS.values():
                    return archs.guess_arch_name(cfg)
            return None

        return self.memo("family", get)

    def arch(self):
        fam = self.family()
        return _archs(self.wait).arch_by_name(fam) if fam else None

    def reference_layout(self) -> bool:
        """The model the run loads has the reference layout: the download of a published file, or a published
        Hugging Face repo (model_path a MODEL_PRESETS or COMFY_DIFFUSION_FILES id that names this family), of a family
        whose FAMILY_MODEL entry is its real config. Not a custom file, folder, repo or link,
        not a resume (it keeps the resumed LoRA's layout), not an expert pair."""
        def get():
            cfg = self.cfg
            fam = self.family()
            if (not fam or fam in PAIR_FAMILIES or fam in OWN_CONFIG_FAMILIES or cfg.resume_from or cfg.resume_state
                    or cfg.transformer_link):
                return False
            from pathlib import Path

            from .config import COMFY_DIFFUSION_FILES, MODEL_PRESETS
            from .runplan import FAMILY_MODEL

            if fam not in FAMILY_MODEL:
                return False
            # a published model of this very family (model_arch set by hand says nothing about a folder or repo)
            if cfg.model_path not in (*MODEL_PRESETS.values(), *COMFY_DIFFUSION_FILES):
                return False
            if Path(str(cfg.model_path)).expanduser().exists():
                return False
            named = dataclasses.replace(cfg, model_arch="auto", transformer_file="", transformer_link="")
            if _archs(self.wait).guess_arch_name(named) != fam:
                return False
            if cfg.model_source == "files":
                planned = self.downloads()
                if cfg.transformer_file or isinstance(planned, Exception):
                    return False
                if not any(field == "transformer_file" for field, _, _ in planned):
                    return False
            elif cfg.model_source != "hf":
                return False
            if fam == "anima":  # 28 blocks, or 40 for Anima 2.9B (FAMILY_MODEL builds the 28-block one)
                from .anima.loading import block_count_of_config

                return block_count_of_config(cfg) == self.arch().n_blocks
            return True

        return self.memo("layout", get)

    def race_rows(self):
        if not self.cfg.race:
            return []
        from . import race

        return self.memo("rows", lambda: race.variant_configs(self.cfg))


def _row(name: str) -> str:
    return f"race configuration '{name}': "  # (race.validate's words, so a row reads the same in both)


# ---------------------------------------------------------------- the checks


def _downloads(run):
    """Report item 1: the files source with a quant or file the family has none of (planned_downloads raises in
    resolve_downloads, the first thing after these checks). Not for a guessed family: model_arch auto with a link or
    a file whose header cannot be read here."""
    cfg = run.cfg
    if cfg.model_source != "files":
        return None
    if (not cfg.model_arch or cfg.model_arch == "auto") and run.family() is None:
        return None
    planned = run.downloads()
    if not isinstance(planned, Exception):
        return None
    text = str(planned)
    if not any(key in text for key in ("model_path", "model_source", "_quant", "_file")):
        text += f" (model_source files, model_path {cfg.model_path!r})"
    return text


def _blocks_spec(spec: str, key: str) -> str | None:
    """A lora_blocks value parse_blocks cannot read at any block count (malformed numbers)."""
    from .lora import parse_blocks

    try:
        parse_blocks(spec, 0)
    except ValueError as e:
        return (f"{key} {spec!r} cannot be read ({e}): use block numbers and ranges such as 0-9,20, or all, even, "
                "odd or none")
    return None


def _blocks_format(run):
    """Report item 3, malformed part: the run's lora_blocks (and each race row's) go through lora.parse_blocks."""
    cfg = run.cfg
    if (cfg.lora_blocks or "").strip() and not (cfg.still_lora_blocks or "").strip():  # (no clips: still's replace it)
        why = _blocks_spec(cfg.lora_blocks, "lora_blocks")
        if why:
            return why
    for name, row, over in run.race_rows():
        if "lora_blocks" in over:
            why = _blocks_spec(row.lora_blocks, "lora_blocks")
            if why:
                return _row(name) + why
    return None


def _probes_off(run):
    """Report item 4: resolution_step_up and a race need the likeness controller, which is not made (only a warning)
    without a face or body probe prompt. Not for LoRA Isolation with likeness_per_person auto: two or more people
    there (the data says) make a probe plan per person instead of the prompts."""
    cfg = run.cfg
    if not (cfg.resolution_step_up or cfg.race) or cfg.has_edit_data():
        return None
    if cfg.probe_every <= 0 or not (cfg.face_refs or cfg.body_refs):  # (validate refuses these with its own words)
        return None
    if cfg.probe_face_prompt or cfg.probe_body_prompt:
        return None
    if cfg.isolation and str(cfg.likeness_per_person or "auto").strip().lower() == "auto":
        return None
    what = "resolution_step_up" if cfg.resolution_step_up else "The configuration race"
    return (f"{what} needs working likeness probes, and with probe_face_prompt and probe_body_prompt both empty the "
            "probes are turned off when the run starts: set a face and/or body probe prompt")


def _isolation_trigger(run):
    """Report item 10: LoRA Isolation's subjects (trainer._isolation_prepare, after the dataset scan): a dataset
    without a trigger trains as it is, one whose trigger is blank refuses (isolation.resolve_subject), and with no
    subject at all the run stops."""
    cfg = run.cfg
    if not cfg.isolation:
        return None
    specs = cfg.dataset_specs()
    triggers = [spec.trigger or cfg.trigger_word for spec in specs]
    for spec, trigger in zip(specs, triggers):
        if trigger and not str(trigger).strip():
            return (f"{spec.path}: LoRA Isolation needs a trigger word for every subject dataset: trigger_word is blank "
                    "(set it, or turn isolation off)")
    if not any(triggers):
        return ("LoRA Isolation needs a trigger word: set trigger_word, or a trigger on each subject dataset (or turn "
                "isolation off)")
    return None


def _high_noise(run):
    """Report item 5: high_noise.refusal's family rules (no data: items=None), with a certain family. A race's
    picture features are cached when any row's mgit_feature_weight reads them (trainer._race_prep_config)."""
    cfg = run.cfg
    if not float(cfg.high_noise_downscale or 0) > 0:
        return None
    arch = run.arch()
    if arch is None:
        return None
    from . import high_noise

    rows = run.race_rows()
    if rows:
        cfg = dataclasses.replace(cfg, mgit_feature_weight=max(float(r.mgit_feature_weight) for _, r, _ in rows))
    return high_noise.refusal(cfg, arch, None)


def _split_plan(run):
    """Report item 6: multi_gpu model_split with two or more devices reads split_plan after the model load
    (multigpu.split_model). Its format is checked always; that it covers every block once only for the reference
    layout's block count. With fewer than two devices the trainer turns model_split off: nothing is read."""
    cfg = run.cfg
    plan = cfg.split_plan or ""
    if cfg.multi_gpu != "model_split" or not plan.strip():
        return None
    from .multigpu import parse_devices, parse_split_plan

    if len(parse_devices(cfg.devices, cfg.device)) < 2:
        return None
    try:
        parse_split_plan(plan, 0)
    except ValueError as e:
        return (f"multi_gpu model_split: split_plan {plan!r} cannot be read: {e}. Write it as cuda:0=0-20;cuda:1=21-41, or leave split_plan "
                "empty to balance the blocks automatically")
    if not run.reference_layout():
        return None
    n = run.arch().n_blocks
    try:
        parse_split_plan(plan, n)
    except ValueError as e:
        return (f"multi_gpu model_split: split_plan {plan!r} does not fit {run.arch().label}'s {n} blocks (0-{n - 1}): {e}. Give every "
                "block one device, or leave split_plan empty to balance the blocks automatically")
    return None


def _alignment(run):
    """Report item 7: attention localization and identity alignment read their blocks after the model load
    (trainer._setup_alignment), on the race's own settings when any row uses them. A fine-tune and a parallel race
    skip them. Malformed and negative attn_localize_layers fail at any block count; the range, id_align_layer and
    FIBO 2.0's blocks without a readable attention only with the reference layout."""
    cfg = run.cfg
    rows = [r for _, r, _ in run.race_rows()] or [cfg]
    attn = any(c.attn_localize for c in rows)
    align = any(c.id_align or c.body_align for c in rows)
    if not (attn or align) or cfg.finetune or cfg.race_parallel:
        return None
    from .alignment import auto_attn_layers, parse_layers

    spec = cfg.attn_localize_layers or ""
    if attn and spec.strip():
        try:
            parse_layers(spec, 1 << 30)
        except ValueError as e:
            return (f"attn_localize_layers {spec!r} cannot be used ({e}): use block numbers such as 10,21, or leave it "
                    "empty for the automatic blocks")
    if not run.reference_layout():
        return None
    arch = run.arch()
    n = arch.n_blocks
    if align and cfg.id_align_layer >= n:
        return (f"id_align_layer {cfg.id_align_layer} is outside {arch.label}'s {n} blocks (0-{n - 1}): set it lower, "
                "or -1 for the automatic block")
    if attn:
        try:
            layers = parse_layers(spec, n)
        except ValueError as e:
            return (f"attn_localize_layers {spec!r}: {e} of {arch.label}. Pick blocks inside it, or leave "
                    "attn_localize_layers empty for the automatic blocks")
        count, no_attention, injection = _attention_blocks(arch.name, run.wait)
        if count != n:
            return None
        for i in layers or auto_attn_layers(arch.name, n, injection):
            if i in no_attention:
                return (f"attn_localize_layers: block {i} of {arch.label} has no attention that reads the caption "
                        f"token by token: use its injection blocks {list(injection)}, or leave attn_localize_layers "
                        "empty")
    return None


def _layouts(run, cfg, arch):
    """(targets, lora_blocks) the run may train with: its own, and with still_lora_targets / still_lora_blocks the
    stills' (which replace them when the dataset has no video clips)."""
    targets = tuple(cfg.lora_targets or arch.default_targets)
    out = [(targets, (cfg.lora_blocks or "").strip())]
    if cfg.still_masking():
        out.append((tuple(cfg.still_lora_targets or targets),
                    (cfg.still_lora_blocks or "").strip() or (cfg.lora_blocks or "").strip()))
    return out


def _might_select_nothing(targets, blocks, arch) -> bool:
    return blocks.lower() not in ("", "all", "*") or set(targets) != set(arch.default_targets)


def _nothing_selected(run):
    """Report item 3: lora_targets and lora_blocks that pick no layer (the run raises "No LoRA modules selected" /
    "No layers selected to fine-tune" after the load), each race row's alone too. With the reference layout only;
    refused when every layout the run may take (_layouts) picks nothing."""
    cfg, arch = run.cfg, run.arch()
    if arch is None:
        return None
    rows = run.race_rows()
    if not (rows or any(_might_select_nothing(t, b, arch) for t, b in _layouts(run, cfg, arch))):
        return None  # (every target the family has, on every block: something is selected)
    if not run.reference_layout():
        return None
    if rows:
        if cfg.still_masking():
            return None
        base_targets = tuple(cfg.lora_targets or arch.default_targets)
        for name, row, over in rows:
            targets = tuple(row.lora_targets) if "lora_targets" in over else base_targets
            blocks = (row.lora_blocks or "").strip()
            if _blocks_spec(blocks, "lora_blocks") or not _might_select_nothing(targets, blocks, arch):
                continue
            if not _selected(arch.name, targets, blocks, row.train_text_embedder, run.wait):
                return _row(name) + (f"no LoRA modules selected: lora_targets {list(targets)} with lora_blocks "
                                     f"{blocks or 'all'!r} pick no layer of {arch.label} ({arch.n_blocks} blocks). "
                                     "Change this configuration's lora_targets or lora_blocks")
        return None
    layouts = _layouts(run, cfg, arch)
    if any(_blocks_spec(b, "lora_blocks") for _, b in layouts):
        return None
    if not any(_might_select_nothing(t, b, arch) for t, b in layouts):
        return None
    for targets, blocks in layouts:
        if _selected(arch.name, targets, blocks, cfg.train_text_embedder, run.wait):
            return None
    targets, blocks = layouts[0]
    head = "No layers selected to fine-tune" if cfg.finetune else "No LoRA modules selected"
    return (f"{head}: lora_targets {list(targets)} with lora_blocks {blocks or 'all'!r} pick no layer of "
            f"{arch.label} ({arch.n_blocks} blocks, 0-{arch.n_blocks - 1}). Change lora_targets or lora_blocks")


def _linear(out_f: int, in_f: int):
    from torch import nn

    return nn.Linear(in_f, out_f, bias=False, device="meta")


def _wrap_problem(cfg, name: str, out_f: int, in_f: int) -> str | None:
    """lora._wrap's refusal for a layer of this shape with the run's network_type (None: it wraps)."""
    key = ("wrap", cfg.network_type, cfg.lora_rank, cfg.lokr_factor, cfg.oft_block_size, cfg.boft_stages, out_f, in_f)
    if key not in _probes:
        from torch import nn

        from . import lora

        root = parent = nn.Module()  # the layer under its own name, so the message names it
        *path, leaf = name.split(".")
        for part in path:
            child = nn.Module()
            parent.add_module(part, child)
            parent = child
        parent.add_module(leaf, _linear(out_f, in_f))
        try:
            lora._wrap(root, name, int(cfg.lora_rank), float(cfg.lora_alpha), kind=cfg.network_type,
                       factor=int(cfg.lokr_factor), block=int(cfg.oft_block_size), constraint=float(cfg.oft_constraint),
                       dora=False, stages=int(cfg.boft_stages), delora_lambda=float(cfg.delora_lambda))
            _probes[key] = None
        except ValueError as e:
            _probes[key] = str(e)
    return _probes[key]


def _init_problem(row, out_f: int, in_f: int) -> str | None:
    """LoRALinear.init_parts' refusal for a race row's kind on a layer of this shape (race.Variant.init_lora)."""
    key = ("init", row.network_type, row.lora_rank, row.lokr_factor, row.oft_block_size, row.boft_stages, out_f, in_f)
    if key not in _probes:
        from .lora import LoRALinear

        try:
            LoRALinear(_linear(out_f, in_f), 1, 1.0).init_parts(row.network_type, int(row.lora_rank),
                                                               int(row.lokr_factor), int(row.oft_block_size), False,
                                                               stages=int(row.boft_stages))
            _probes[key] = None
        except ValueError as e:
            _probes[key] = str(e)
    return _probes[key]


def _first_problem(layers, problem) -> tuple | None:
    seen = set()
    for name, out_f, in_f in layers:
        if (out_f, in_f) in seen:
            continue
        seen.add((out_f, in_f))
        why = problem(name, out_f, in_f)
        if why:
            return name, out_f, in_f, why
    return None


def _layer_shapes(run):
    """Report item 2: an adapter kind a selected layer's shape does not allow (lora._wrap: BOFT on an odd output
    size, GLoRA at a rank not below the smaller side, HRA above the input size; a race row's kind through
    LoRALinear.init_parts). With the reference layout only. A race wraps the union of the rows' layers with the run's
    own kind first, then each row sets its kind on its own layers. Not for a fine-tune (no adapter), with
    still_lora_targets / still_lora_blocks (the layout then depends on the data), or MiniMax H3 with lora_blocks empty
    (it trains blocks 20-49 when the dataset has no video clips)."""
    cfg = run.cfg
    rows = run.race_rows()
    kinds = {cfg.network_type} | {r.network_type for _, r, _ in rows}
    if cfg.finetune or not kinds & set(SHAPE_KINDS) or cfg.still_masking() or not run.reference_layout():
        return None
    arch = run.arch()
    if arch.name == "minimax_h3" and not (cfg.lora_blocks or "").strip():
        return None
    if rows:
        base_targets = tuple(cfg.lora_targets or arch.default_targets)
        layouts = []
        for name, row, over in rows:
            targets = tuple(row.lora_targets) if "lora_targets" in over else base_targets
            blocks = (row.lora_blocks or "").strip()
            if _blocks_spec(blocks, "lora_blocks"):
                return None
            layouts.append((name, row, _selected(arch.name, targets, blocks, row.train_text_embedder, run.wait)))
        union = [layer for _, _, layers in layouts for layer in layers]
    else:
        layouts = []
        union = _selected(arch.name, tuple(cfg.lora_targets or arch.default_targets), (cfg.lora_blocks or "").strip(),
                          cfg.train_text_embedder, run.wait)
    if cfg.network_type in SHAPE_KINDS:
        found = _first_problem(union, lambda n, o, i: _wrap_problem(cfg, n, o, i))
        if found:
            return (f"network_type {cfg.network_type} with lora_rank {cfg.lora_rank} cannot wrap every selected layer "
                    f"of {arch.label}: {found[3]}")
    for name, row, layers in layouts:
        if row.network_type not in SHAPE_KINDS:
            continue
        found = _first_problem(layers, lambda n, o, i, r=row: _init_problem(r, o, i))
        if found:
            layer, out_f, in_f, why = found
            return _row(name) + (f"network_type {row.network_type} with lora_rank {row.lora_rank} cannot take layer "
                                 f"{layer} of {arch.label} ({out_f} x {in_f}): {why}. Leave that layer out of "
                                 "lora_targets, lower lora_rank or use another network_type")
    return None


def _edit_family(run):
    """Report item 11: edit pictures (a dataset's control_dir) on a family that cannot train edits, with model_arch
    auto (validate_datasets refuses it when model_arch is set): the first edit caption fails in its text encoding.
    Only with a certain family."""
    cfg = run.cfg
    if not cfg.has_edit_data() or (cfg.model_arch and cfg.model_arch != "auto"):
        return None
    arch = run.arch()
    if arch is None or getattr(arch, "supports_edit", False):
        return None
    return (f"edit training is only supported for FIBO 2.0: a dataset has a control_dir, but the model is "
            f"{arch.label} (model_arch auto). Clear control_dir, or train FIBO 2.0")


def _fasth3(run):
    """A FastH3 file or folder (MiniMax H3 with FastVideo's sparse attention) as the model to train or to sample with:
    its loader refuses it (h3.fasth3.problem), but only once the captions and pictures are cached. Told by the header or
    the shard index; a repo id is not looked at (Trainer._run asks again once it is a folder). An unknown family (None:
    model_arch auto with a folder, which the page writes for one of your own) is no reason to let it through: the layer
    is FastH3's alone, and no family loads it."""
    cfg = run.cfg
    if run.family() not in (None, "minimax_h3", "p_h3_image"):
        return None
    from .h3 import fasth3

    # (the single files' source never reads the model_path folder)
    asked = [("transformer_file", cfg.transformer_file) if cfg.model_source == "files"
             else ("model_path", cfg.model_path)]
    if not cfg.finetune:  # (a fine-tune ignores the sampling model)
        asked.append(("sample_model_path", cfg.sample_model_path))
    for key, value in asked:
        if problem := fasth3.problem(value):
            return f"{key}: {problem}"
    return None


CHECKS = (_blocks_format, _probes_off, _isolation_trigger, _split_plan, _alignment, _downloads, _high_noise, _edit_family,
          _nothing_selected, _layer_shapes, _fasth3)


def check(cfg, wait=None) -> None:
    """Raise ValueError with the first late failure these settings are certain to meet (see the module docstring).
    wait: None waits for any model build; a number of seconds waits at most that long, then gives no refusal for what
    is not built yet (False: never waits). An unexpected error in a check is no refusal."""
    run = _Run(cfg, wait)
    for rule in CHECKS:
        try:
            why = rule(run)
        except Later:
            seen = getattr(_local, "watch", None)
            if seen is not None:
                seen.later += 1
            continue
        except Exception:  # noqa: BLE001 (a rule that cannot tell refuses nothing)
            continue
        if why:
            raise ValueError(why)
