# RulZ AI Trainer Optimizer: design

Status: 0.1.0 design, 2026-11-16. This file is the contract between the parts of the app. Change it only together
with the code that depends on it.

## What the app does

1. **Recommend**: the user picks a model, points at a dataset folder (or several), sets goals, and gets starting
   settings for a character LoRA in RulZ AI Trainer, each with a reason, a confidence and its sources.
2. **Export**: writes a RulZ AI Trainer config YAML (flat `TrainConfig` keys) and either
   - saves it for the trainer's WebUI "Config file" Load,
   - queues it in a local RulZ AI Trainer (`output/_queue.json`, through the trainer's own `TrainQueue`), or
   - queues it on vast.ai through the trainer's own `scripts/vast/rulz_fleet.py queue add` (which pushes the
     dataset and repoints its paths).
   The app writes the config YAML itself (`export.write`, flat `TrainConfig` keys). Validating and queueing go
   through the trainer's own Python code, run with the trainer's own interpreter, so the queue and fleet formats stay
   owned by the trainer.
3. **Analyse runs**: reads RulZ AI Trainer run folders (local `output/<job>/`, downloaded vast runs in
   `<download folder>/<instance>/<job>/`: the Fleet page's folder (`settings.pulls_dir` in
   `~/.rulz_vast/fleet/state.json`, older ones in `pulls_roots`) and `~/.rulz_vast/runs/`, or any folder), shows the best checkpoint by face, body and
   combined likeness with its probe images, detects flaws from the numbers, lets the user tick flaws they see in the
   images, and proposes a corrected next config (exportable like above).
4. **Ask an AI**: sends the knowledge for the chosen model, the dataset summary, the recommendation and/or the run
   analysis to Claude Code, Codex, Grok Build or Antigravity (the user's choice), read-only, and shows the answer.

No torch, no GPU. Dependencies: `nicegui>=4.0,<5`, `pyyaml`, `pillow>=13.0.0` and, on Windows, `pystray` for the tray icon. Python 3.11+ (NiceGUI 4 needs it).

## Layout

```
apps/RulZ-AI-Trainer-Optimizer/
  README.md  LICENSE  LOGO-NOTICE.md  pyproject.toml  requirements.txt
  start-windows.bat  start-linux.sh
  assets/icon.png  assets/icon.ico
  docs/DESIGN.md  docs/new-ui-plan.md  THIRD_PARTY_NOTICES.md
  knowledge/                     # the knowledge base, data only (see "Knowledge base")
    general.yaml
    models/<arch>.yaml           # one per RulZ AI Trainer arch
  rulz_optimizer/
    __init__.py                  # __version__ (the app version, bumped per release), APP_NAME = "RulZ AI Trainer Optimizer"
    __main__.py  main.py         # NiceGUI app, port search from 8775, /api/rulz-ping; reads the knowledge ahead
    hostcheck.py                 # Host header check (DNS rebinding) while listening on loopback
    settings.py                  # app settings (see "Settings")
    depcheck.py                  # do the installed libraries match requirements.txt (the start files ask it)
    thumbs.py                    # small copies of probe and sample images for the grids
    knowledge.py                 # load + validate the knowledge base
    dataset_scan.py              # scan dataset folders
    caption_check.py             # warnings about caption files (no trigger, too short or long, fixed traits)
    recommend.py                 # recommendation engine
    trainer_keys.py              # snapshot of RulZ AI Trainer TrainConfig keys (generated)
    race_keys.py                 # snapshot of what a race row may change and its name rule (generated)
    race.py                      # race a disputed setting: rows, race config, cost, verdict
    export.py                    # build + write the trainer YAML
    runs.py                      # read run folders
    diagnose.py                  # run -> flaws -> fixes -> next config
    lineage.py                   # which run a next config came from (exports.jsonl) and the before/after comparison
    estimate.py                  # training time and vast.ai cost from the user's earlier runs
    races.py                     # what each race compared and what its two seeds said (races.json)
    heldout.py                   # the trainer's held-out photo results (region_sweep*.jsonl)
    photos.py                    # the training photos behind "memorized" and where they are on this PC (photo_folders.json)
    people.py                    # the people Recommend was pressed for (people.json)
    readiness.py                 # the "Ready to train?" summary of the page's own checks (pure)
    marks.py                     # the user's own Good / OK / Bad mark per run (marks.json)
    flaws.py                     # the flaws the user ticked per run, and whether they looked at it (flaws.json)
    jsonstore.py                 # safe reading and writing of the app's small JSON files
    yourruns.py                  # the user's runs as evidence: best run per model + subject, its recipe (override layer)
    otherpeople.py               # hints and recipes from marked runs of other people
    gaps.py                      # where the knowledge of each model is thin
    bridge.py                    # talk to a RulZ AI Trainer install (validate, queue local, queue vast)
    advisor.py                   # run Claude Code / Codex / Grok Build / Antigravity read-only (optionally with images)
    flawspot.py                  # ask an AI helper which visual flaws it sees in a few sample images (opt-in per ask)
    framing.py                   # the trainer's dataset check (framing counts, warnings) -> the knowledge's dataset rules
    _proc.py                     # run a command with a timeout that kills the whole process tree (advisor, bridge)
    _trainer_helper.py           # run with the trainer's own Python: validate / queue / comfy-* / history /
                                 # datacheck-report / datacheck-run (bridge.py)
    static/                      # icon.png, logo-dark.png, logo-light.png (served by the app)
    ui/ __init__.py  theme.py  common.py  recommend_page.py  runs_page.py  advisor_page.py  knowledge_page.py
        settings_page.py
        new/frame.py  new/icons.py  new/style.py   # the new look (preview): rail, icons, stylesheet
        design/tokens.json  design/SOURCE.md       # the suite's design tokens and where they come from
  tools/snapshot_trainer_keys.py # regenerates trainer_keys.py from apps/RulzTrainer/rulztrainer/config.py and
                                 # race_keys.py from its race.py (read as text: it imports torch); --race-only
                                 # writes race_keys.py alone
  tests/                         # pytest, no network, no GPU, no real CLIs
```

## Arch ids

Exactly RulZ AI Trainer's `ARCH_NAMES`: `moss_image fibo2 krea2 qwen_image21 flux3_klein flux2_klein flux2_klein4b zimage ideogram4 ideogram46
minimax_h3 p_h3_image minimax_h3_image pan2 sdxl anima ostris_mgit` (and the Wan and LTX ids). `minimax_h3` covers both FL2VA and Ref2VA (`model_path`
`MiniMaxAI/MiniMax-H3` or `MiniMaxAI/MiniMax-H3#ref2va`); a model file may define `variants` for that. `zimage` covers
Base and Turbo the same way (variants `base` and `turbo`, which differ in `model_path`, the training adapter and the
sample steps and CFG). `anima` has variants `base` (previews on Anima Turbo), `base_previews` (previews on Base) and
`anima_29b` (the community's 40-block model). `ostris_mgit` is the experimental MaskGIT preview (no noise: its
timesteps are the share of hidden codes; the isolation pass (DOP weight) is refused, so the recipe leaves isolation off).

## Knowledge base

YAML, UTF-8, LF. One file per arch in `knowledge/models/`, plus `knowledge/general.yaml`. The public files carry no
Discord handles, no personal details and no dataset specifics: a source names the place, the month, how many people
agreed and the kind of evidence.

### Confidence

`CONF` (two or more independent people/sources agree, or numbers / an A-B were shown), `REP` (one source), `DISP`
(sources disagree; `why` gives both sides), `MEAS` (measured in our own RulZ AI Trainer runs), `DOC` (official model
card / trainer documentation), `GUESS` (no evidence; a reasoned default, shown with a warning).

### Setting value form

Every recommended setting is a `Setting`:

```yaml
lora_rank:
  value: 16                      # a TrainConfig value
  why: "Low rank wins for one person on H3: ..."
  confidence: CONF
  sources: [h3t_2026_10]         # ids from this file's `sources` (or general.yaml's)
```

### Model file (`knowledge/models/<arch>.yaml`)

```yaml
id: krea2                         # must equal the file name and a RulZ AI Trainer arch
name: Krea 2
kind: image                       # image | video
updated: 2026-11-16
summary: >-                       # 2-4 sentences: what matters most when training a character on this model
  ...
model_preset: Krea-2-Raw          # RulZ AI Trainer MODEL_PRESETS key to train on (optional)
model_path: krea/Krea-2-Raw       # written to model_path when the user gives no base config (optional)
variants:                         # optional, e.g. minimax_h3 fl2va / ref2va; each may override `base` keys
  - id: fl2va
    label: FL2VA
    model_path: MiniMaxAI/MiniMax-H3
    base: {}
facts:                            # things to know, shown in the UI and sent to the AI
  - text: "Train on Raw; Turbo is for sampling only."
    confidence: CONF
    sources: [krea_2026_06]
base:                             # the character starting recipe: TrainConfig key -> Setting
  network_type: {value: lora, why: ..., confidence: ..., sources: [...]}
  lora_rank: {...}
  learning_rate: {...}
steps:                            # how many steps; total = clamp(round_to(epochs * count * repeats / batch)), where
                                  # count = images * crop factor + videos (videos only when the recipe trains
                                  # clips, train_frames > 1); the factor comes from the recommended
                                  # crop_augment (face 1.6, face+bust 2.2, otherwise 1; always 1 for ideogram4)
  epochs: 100
  min: 1000
  max: 4000
  round_to: 50
  why: ...
  confidence: ...
  sources: [...]
adjust:                           # rules applied in file order after `base`; later rules win
  - id: tiny_dataset
    when: {images_max: 15}        # all conditions must hold (see "Conditions")
    set:                          # key -> Setting, or key -> {op: mul|add|min|max, value: x, why..., confidence...}
      lora_rank: {value: 8, why: ..., confidence: REP, sources: [...]}
    note: "optional text shown with the rule"
evaluate:                         # how to judge checkpoints (shown, and sent to the AI)
  strength: "1.0 (0.8-1.2)"
  sampler: "..."
  steps: "..."
  cfg: "..."
  notes: ["Save every 100-250 steps; checkpoints are not monotonic.", ...]
flaws:                            # model-specific fixes; symptom ids come from general.yaml `symptoms`
  - symptom: plastic_skin
    causes: ["overtrained", ...]
    fixes:
      - set: {learning_rate: {op: mul, value: 0.5}}
        why: ...
        confidence: REP
        sources: [...]
      - action: "Pick an earlier checkpoint (about 60-70% of the best step)."   # advice without a setting
        confidence: CONF
        sources: [...]
open_questions: ["..."]           # what nobody has settled; shown and sent to the AI
sources:
  krea_2026_06:
    kind: community               # community | web | official | measured
    where: "banodoco Discord #krea-2-image"
    date: "2026-06"               # YYYY-MM or YYYY-MM-DD
    people: 4                     # distinct people who agreed (community)
    url: null                     # web/official only
    note: "optional"
```

### Race sides (`race_sides`)

A `base` setting whose confidence is `DISP` may list the alternatives worth racing against it (race.py builds a
RulZ AI Trainer race from them). The recommendation itself is always the race's own `current` row, so only the other
side(s) are listed:

```yaml
optimizer:
  value: adamw8bit
  why: "Both sides: ..."
  confidence: DISP
  sources: [...]
  race_sides:
    - name: automagic             # a trainer race row name: [A-Za-z0-9_.+-]{1,40}, unique, not current or twin
      why: "Automagic v3 at 1e-4 with batch 2 (reported by ...)."
      sources: [...]              # optional; why, confidence and sources default to the entry's
      set:                        # parsed like base settings (source_alpha / source_rank convert, op allowed)
        optimizer: {value: automagic3}
        learning_rate: {value: 1.0e-4}
```

Rules (`load` raises on a bad shape; `validate` reports the rest): only on a DISP entry of a model's `base`; 1-3 sides;
every `set` key is in the trainer's race `ALLOWED` set (race_keys.py) and a TrainConfig key; the set includes the
disputed key itself and differs from the entry's value; no `prodigyplus`, `delora` or `psoft` (the trainer cannot race
them). Sides come from the entry's own `why`, its facts and its sources' notes; an entry whose dispute names no
concrete value gets none. An optimizer side carries the rate its source used.

### `knowledge/general.yaml`

```yaml
updated: 2026-11-16
symptoms:                         # the shared vocabulary for flaws
  - id: plastic_skin
    label: "Plastic, waxy or peach-fuzz skin"
    kind: visual                  # visual (the user ticks it) | metric (diagnose.py detects it) | both
    description: "..."
general_facts: [ {text, confidence, sources} ]
flaws:                            # cross-model fixes, same form as a model file's `flaws`; model fixes come first
  - symptom: identity_bleed
    causes: [...]
    fixes: [...]
dataset_rules:                    # advice on the dataset itself: informational, shown on the Knowledge tab; it changes no setting
  - id: few_closeups
    text: "..."
sources: {...}
```

The symptom ids the code relies on (metric ones are detected by `diagnose.py`): `no_likeness`, `slow_likeness`
(still rising at the last probe), `peaked_early` (best well before the end and then falling), `likeness_unstable`
(large seed spread / jumpy), `lost_framing` (body probes without a body, prompt-check drift), `memorized` (copy check
or `*_over` above 1), `lr_collapsed` (automagic LR below 1e-5 for most of the run), `nan_or_diverged`, `burned`
(visual: overcooked, oversaturated, crunchy), and visual ones: `plastic_skin`, `washed_colors`, `soft_blurry`,
`identity_bleed`, `everyone_same_face`, `wrong_at_distance`, `wrong_at_angles`, `same_pose_outfit`,
`trigger_as_text`, `needs_high_strength`, `too_strong`, `deformed_bodies`, `lost_motion`, `bad_audio`,
`ignores_prompt`. The knowledge base may add more; the code must not crash on unknown ids.

### Conditions (`when`)

All optional; all given ones must hold. `images_min`, `images_max` (image count after repeats are NOT applied),
`videos_min`, `videos_max`, `goal` (one id or a list), `focus` (one id or a list), `vram_min_gb`, `vram_max_gb`,
`target` (`local` | `vast`), `has_captions` (bool: at least 80% of images have a caption file), `variant` (id or
list), `median_mp_max`, `median_mp_min`.

## Goals (user inputs)

- `goal`: `likeness` (most faithful identity), `balanced` (identity that still follows prompts, clothes, scenes;
  the default), `quick` (a fast first test).
- `focus`: `face` (face only) or `face_body` (face and body).
- `target`: `local` or `vast`; `vram_gb` (number; from nvidia-smi when local, typed for vast).
- `trigger`: trigger word (default: from the folder name, lower-case, no spaces).
- `base_config`: optional path to an existing RulZ AI Trainer `config.yaml` (from a previous run or the WebUI); a
  field under the goals on the Recommend tab, not in the Export panel. Its model / hardware keys (model paths, quant, block swap, attention, devices) are kept; the recommendation
  overlays training keys only.

## Module APIs (Python)

```python
# knowledge.py
class KnowledgeError(Exception): ...
@dataclass class Setting: key: str; value: Any; why: str; confidence: str; sources: list[str]; op: str | None = None
   # + source_value / source_alpha / source_rank: set when a learning_rate entry gave source_alpha and source_rank (the
   #   alpha and rank the quoted rate was trained at); value is then already converted to alpha = rank (rate x alpha / rank)
@dataclass class Fix: set: dict[str, Setting]; action: str | None; why: str; confidence: str; sources: list[str]
@dataclass class Flaw: symptom: str; causes: list[str]; fixes: list[Fix]
@dataclass class Rule: id: str; when: dict; set: dict[str, Setting]; note: str | None
@dataclass class ModelKnowledge: id, name, kind, updated, summary, model_preset, model_path, variants: list[dict],
    facts: list[dict], base: dict[str, Setting], steps: dict, adjust: list[Rule], evaluate: dict,
    flaws: list[Flaw], open_questions: list[str], sources: dict[str, dict]
@dataclass class Symptom: id: str; label: str; kind: str; description: str
@dataclass class Knowledge: general: dict; symptoms: dict[str, Symptom]; general_flaws: list[Flaw];
    models: dict[str, ModelKnowledge]; general_sources: dict[str, dict]
def default_dir() -> Path                      # <app>/knowledge
def load(root: Path | None = None) -> Knowledge          # raises KnowledgeError with file + key on bad data
def validate(k: Knowledge, trainer_keys: set[str]) -> list[str]   # problems: unknown TrainConfig keys,
    # unknown source ids, bad confidence, unknown arch ids, `when` keys not in Conditions
def source_text(k: Knowledge, model_id: str, source_id: str) -> str  # "banodoco Discord #x, 2026-10, 4 people"
def load_yaml(text: str)                       # yaml.safe_load with the fast C loader when PyYAML has it; use it for
    # every config.yaml (a trainer config takes about 5 ms instead of 40)

# dataset_scan.py
@dataclass class ImageInfo: path: Path; width: int; height: int; mp: float; caption: str | None
@dataclass class DatasetScan: folders: list[Path]; images: list[ImageInfo]; videos: list[Path];
    captioned: int; median_mp: float; min_side: int; aspect_buckets: dict[str, int];
    duplicates: list[tuple[Path, Path]]     # exact or near (8x8 average hash, Hamming <= 4)
    small: list[Path]                        # shortest side < 512
    trigger_found: str | None                # the most common first caption token if it is in >= 60% captions
    warnings: list[str]
    @property image_count: int
    def captions_ok(...) -> bool             # >= 80% captioned, counted as the model reads captions
def scan(folders: list[Path], *, caption_ext: str = ".txt") -> DatasetScan
    # images: .png .jpg .jpeg .webp .bmp and .avif (where Pillow can read it); videos: .mp4 .mov .mkv .webm .avi .m4v; recursive (os.walk) over every sub-folder,
    # skipping hidden folders and files (a leading dot) and excluded_by_look; PIL only. A JPEG is decoded at reduced size
    # for its hash, and the size and hash of a file with the same path, mtime and byte count are remembered for the
    # process (KEEP_MEASURED), so a second scan decodes only new images; captions are read every time

# recommend.py
@dataclass class Goals: goal="balanced"; focus="face_body"; target="local"; vram_gb: float | None = None;
    trigger: str | None = None; variant: str | None = None; base_config: Path | None = None
@dataclass class Choice: key: str; value: Any; why: str; confidence: str | None; sources: list[str]; origin: str
    # origin: "base" | "rule:<id>" | "steps" | "default" | "dataset" | "base_config" | "trainer_wizard" | "your_run"
    # (yourruns.apply_recipe only, a RunChoice with confidence None; recommend() never makes one)
@dataclass class Recommendation: model_id: str; goals: Goals; choices: dict[str, Choice]; steps: int;
    warnings: list[str]; notes: list[str]; evaluate: dict; facts: list[dict]; open_questions: list[str]
    def config(self) -> dict          # key -> value, only keys in trainer_keys.KEYS
def recommend(k: Knowledge, model_id: str, scan: DatasetScan | None, goals: Goals) -> Recommendation
    # base -> variant base -> adjust rules (conditions vs scan + goals) -> steps -> save/sample/probe cadence
    # (save_every = sample_every = probe_every ~ steps/10 rounded to 50, min 50 for <= 1500 steps else 100)
    # -> dataset keys (datasets: [{path, repeats, trigger}] or dataset_dir, trigger_word, caption_ext)
    # -> model_arch, model_path (unless base_config gives model keys)
    # likeness_patience 5 (trainer wizard value) is added when probe_every > 0 and no base/variant/rule set it
    # recommend(..., pins=None): pins (dict[str, Setting], a race side) apply after the adjust rules (origin
    # "race_side") and survive the closing rules that drop or reset a setting (learning_rate under automagic, the
    # OFT rate); the rules still act on every other key. Recommendation.scan keeps the scan it was made from.

# trainer_keys.py  (generated; do not edit by hand)
TRAINER_VERSION = "4.69.0"   # the trainer version the snapshot was taken from (the current value is in the file)
KEYS: dict[str, str]        # key -> python type name ("int", "float", "str", "bool", "list", "dict")
DEFAULTS: dict[str, Any]
OPTIMIZERS: tuple[str, ...]; TIMESTEP_SAMPLING: tuple[str, ...]; LR_SCHEDULERS: tuple[str, ...]
ARCH_NAMES: tuple[str, ...]; MODEL_PRESETS: dict[str, str]
MODEL_KEYS: tuple[str, ...] # keys copied from a base config (model paths, quant, attention, block swap, devices)

# export.py
def build_config(rec: Recommendation, job_name: str, base_config: dict | None = None,
                 extra: dict | None = None) -> dict        # only KEYS; floats written so YAML reads them as numbers
def to_yaml(cfg: dict, header: str) -> str                 # header = comment lines: app version, trainer version,
                                                            # model, date, "made by RulZ AI Trainer Optimizer"
def write(cfg: dict, path: Path, header: str, overwrite: bool = True) -> Path
    # atomic (tmp + os.replace); overwrite=False raises FileExistsError when the file exists (the UI asks first)
def load_trainer_config(path: Path) -> dict                # lenient read of a trainer config.yaml

# runs.py
@dataclass class ProbePoint: step: int; face: float|None; body: float|None; combined: float|None;
    face_seeds: list[float]; body_seeds: list[float]; best: float|None; best_step: int|None;
    body_missing: int|None; drift_share: float|None; kept_share: float|None; copy: float|None;
    face_over: float|None; body_over: float|None; scale: str = "raw"   # "norm" | "raw" | "missing"
    racer: str = ""                                                    # race configuration ("" outside a race)
@dataclass class Checkpoint: path: Path; step: int | None; kind: str   # "periodic" | "final" | "best" | "best_face"
                                                                        # | "best_body" | "racer"
@dataclass class Run: path: Path; job: str; arch: str | None; config: dict; status: dict; probes: list[ProbePoint];
    checkpoints: list[Checkpoint]; samples: list[Path];
    lr_series: list[tuple[int, float]]; loss_series: list[tuple[int, float]]; errors: list[str];
    finished: bool; race: dict | None; probe_images_by_racer: dict[tuple[str, int], list[Path]]
    # probe_images_by_racer is {(racer, step): images}; read it with probe_images_of
def vast_home() -> Path                          # RULZ_VAST_HOME, else ~/.rulz_vast
def find_runs(roots: list[Path]) -> list[Path]   # folders holding config.yaml plus status.json or likeness.jsonl
def default_roots(trainer_dir: Path | None) -> list[Path]   # <trainer>/output, pulled_roots(), ~/.rulz_vast/fleet/runs
def pulled_roots() -> list[Path]   # the Fleet download folders (pulls_dir, pulls_roots, ~/.rulz_vast/runs) and each <instance> folder in them
def load_run(path: Path) -> Run                  # tolerant: missing files give empty fields, never raises on bad lines
def main_probes(run: Run) -> list[ProbePoint]    # the probes of the racer(s) that own the run's result (the race winner,
    # with the probes after the race when it is the race's "last"); only the normalised ones when it has any
def probe_images_of(run: Run, racer: str = "") -> dict[int, list[Path]]   # one racer's probe images by step
def best_points(run: Run) -> dict[str, ProbePoint | None]   # "face", "body", "combined" over main_probes(run)
def recorded_best_point(run: Run) -> ProbePoint | None      # the trainer's recorded best, else the best normalised
LIVE_FILES = ("status.json", "likeness.jsonl", "train.log")
def data_time(run: Run) -> float | None     # newest mtime (epoch seconds) of LIVE_FILES in run.path; None if none; never raises
def data_age_text(seconds: float) -> str    # "just now" (<60 s), "3 min ago", "2 h 5 min ago", "3 days ago"

# diagnose.py
@dataclass class Finding: symptom: str; detail: str; evidence: dict; severity: str  # "info" | "warn" | "bad"
@dataclass class Proposal: symptom: str; fix: Fix; alternative_of: int | None; step_round_to: int | float | None
def detect(run: Run) -> list[Finding]            # metric symptoms only (see list above); thresholds as module
                                                 # constants with a comment each
LIVE_SYMPTOMS = ("peaked_early", "nan_or_diverged", "out_of_memory", "lr_collapsed"); LIVE_MIN_PROBES_AFTER_PEAK = 2
def live_findings(run: Run) -> list[Finding]     # warnings on a run still going ([] when run.finished); detect's findings
    # limited to LIVE_SYMPTOMS, with peaked_early meaning "peaked and now falling" (>= 2 probes after the best and a drop
    # of PEAK_DROP, no EARLY_FRACTION) and lr_collapsed needing 20 logged rates; races as detect (per racer, prefixed).
    # Warnings only: nothing stops a run
def propose(k: Knowledge, model_id: str, symptoms: list[str], config: dict | None = None) -> list[Proposal]
    # config: the run's own; fixes its model refuses are left out
    # model flaws first, then general; a fix that sets a key an earlier fix already sets gets alternative_of = that
    # fix's index. The UI shows it indented under that fix, unticked, and ticking one unticks the other
def next_config(run: Run, proposals: list[Proposal], chosen: list[int]) -> dict
    # run.config with the chosen proposals' settings applied (op mul/add/min/max respected); job_name gets _v2, or the
    # next number when it already ends in _vN (example -> example_v2 -> example_v3). The Export field starts with it

# bridge.py
@dataclass class TrainerInstall: root: Path; python: Path; version: str | None
def find_trainer(hint: Path | None) -> TrainerInstall | None   # settings path, then the launcher's install folder
    # (%LOCALAPPDATA%/RulZ AI Tools/apps/rulz-trainer is NOT assumed: check settings, then sibling
    # ../RulzTrainer of this app, then ask); python = <root>/venv/Scripts/python.exe or venv/bin/python
def validate(inst: TrainerInstall, cfg_path: Path) -> tuple[bool, str]   # TrainConfig.load(path).validate() in the
    # trainer's python; returns (ok, message)
class QueueResult(tuple)       # (ok, message) with .job: the name the run was queued under, None when not known
def queue_local(inst: TrainerInstall, cfg_path: Path, label: str) -> QueueResult  # TrainQueue(output).add(...) under the
    # queue's lock; a taken job name is settled as the WebUI does (runplan.settle_job_name; older trainers: refused)
def queue_vast(inst: TrainerInstall, cfg_path: Path, job: str, datasets: list[Path],
               upload_files: bool = False) -> tuple[bool, str]
def needs_upload_ok(text) -> str | None   # the fleet's refusal that asks for --upload-local-files; the UI then confirms
    # rulz_fleet.py queue add ... in the trainer's python; exit codes 0 ok, 1 refused, 2 timeout, 3 unreachable
def comfy_name(job: str, step: int | None, kind: str) -> str   # <job>_step<step>_<kind>.safetensors (kind: face|body|
    # combined|best; no step part when step is None; job and kind reduced to letters, digits, - and _)
def comfy_target(inst: TrainerInstall, src: Path, arch: str, filename: str) -> dict
    # where Copy to ComfyUI would put src (RulZ AI Trainer 4.14.0+, through the trainer's own code). Ok: {ok: True,
    # state: "new" | "same" | "differs", target, folder, found_by: "trainer" | "launcher", note}; else
    # {ok: False, message}. arch is a sub-folder name: anything but letters, digits, - and _ is dropped
def comfy_copy(inst: TrainerInstall, src: Path, target: str, how: str) -> dict
    # how: "new" | "replace" | "keep_both". {ok: True, result: "copied" | "same", target} or {ok: False, message}
def history_runs(inst: TrainerInstall) -> dict   # the helper's `history` command (120 s), never raises:
    # {ok: True, history_dir, storage_file, votes: bool (votes.py exists, trainer 4.17.0+), runs: [entry],
    # status_files: [absolute status.json paths]} or
    # {ok: False, message} ("Your runs need a newer RulZ AI Trainer." without history.py). STRICTLY read-only: only
    # history.history_dir / list_runs / rescore and votes.load / latest_blind (no import_jobs, import_fleet_runs,
    # save_run, set_label), plus the status.json of each run folder's newest record (status_files: every path tried,
    # missing ones too; a folder whose newest record is running is not read). entry: {id, job, job_dir (absolute: a
    # relative one resolved against the trainer root; "" stays ""), arch, state,
    # started, step, total, race (config race or probe_raw names), config (COPYABLE + trigger_word, face_model,
    # body_score from config_all; a record without config_all gives only face_model / body_score from its subset, so
    # no recipe), trigger (trigger_word, else the first datasets[*].trigger), datasets (folder names of
    # datasets[*].path, else dataset_dir), best ({face, body, combined, step}: the max combined probe on the common
    # scale = rescore with span 1.35, curve 1.5, weights 0.7 / 0.3 and probe_ema 0; null without a logged scale, for a
    # race, or when rescore fails), votes ([{opponent, result: won|lost|tie|bad}], one per counting blind vote between
    # this run's probe and ANOTHER run's; same-run pairs and test items skipped), alias (only the NEWEST record, by
    # started, of each job_dir (folders compared resolved and case-folded), any kind: the run_id in that folder's
    # status.json when it differs from the record id and is no record's own id; a pulled vast-... record gets the
    # instance's id, an ...-imported record the id the trainer gave the run; older records of the folder get none; a
    # record whose id does not start with vast- only when the folder's config.yaml mtime is within
    # FOLDER_MARK_WINDOW (15 min, the helper's own constant, equal to yourruns') of its started, else the status is a
    # later run's without a record; a stat only)}.
    # A broken record is skipped. Cached per trainer root on (root, version, history_dir, storage.json mtime/size,
    # names + mtimes + sizes of *.json in history_dir, path + mtime + size (or "missing") of each status_files entry,
    # and last the history_dir's own mtime/size: a run file deleted while the helper ran changes only that);
    # ok answers only; the key is taken before the helper runs; the first call always runs the helper; a first answer
    # whose key holds a time (a file's or the folder's own) from after the helper started is not kept
def fleet_instances() -> list[dict]       # id, label, gpu, status, gone, enabled, dph (dollars per hour, None unknown)
def open_webui(inst: TrainerInstall) -> str      # starts run_webui.bat / run_webui.sh if not already running;
                                                 # returns the message to show the user
# All subprocesses: list args (no shell), timeout, capture output, never block the UI thread (run in a thread /
# nicegui run.io_bound). validate / queue_* run through _proc.run_capture, which on a timeout kills the whole process
# tree (not only the direct child) and returns what was printed so far.

# advisor.py
PROVIDERS = ("claude", "codex", "grok", "agy")
@dataclass class AdvisorResult: provider: str; ok: bool; text: str; command: list[str]; seconds: float
def available() -> dict[str, Path | None]        # shutil.which per CLI (claude, codex, grok, agy); remembered for
    # 30 s while PATH stays the same (ask() looks for itself); forget_available() makes it look again
def build_context(k, model_id, *, scan=None, rec=None, run=None, findings=None, proposals=None, question="") -> str
    # Markdown: the model's knowledge (summary, facts, base, flaws, open questions with confidence), dataset summary,
    # recommendation table, run analysis. The user's own data goes without folder paths (a folder is "(local folder)", a
    # file keeps its name) and with <trigger> for the trigger word and the dataset folder names (_Private); knowledge
    # and question as they are
def ask(provider: str, context: str, question: str, model: str | None = None, timeout: int = 600) -> AdvisorResult
    # writes context to a fresh temp folder as advisor_context.md and runs the CLI there, read-only:
    #   claude: claude -p "<instruction>" --permission-mode plan --output-format text [--model m]
    #   codex:  codex exec --sandbox read-only --skip-git-repo-check [-m m] "<instruction>"
    #   grok:   grok -p "<instruction>" --permission-mode plan --output-format plain [-m m]
    #   agy:    agy -p "<instruction>" --mode plan --output-format text [--model m]
    # <instruction> = "Read advisor_context.md in the working directory. Answer the question at its end. Do not
    #   edit or create files." Windows: resolve .cmd shims with shutil.which; no shell=True.

# caption_check.py
SHORT_WORDS = 3; LONG_WORDS = 200; TRAIT_WORDS: tuple[str, ...]   # hair / eye colours, freckles
@dataclass class CaptionIssue: kind: str; files: list[Path]; detail: str
    # kind: "no_trigger" | "too_short" | "too_long" | "fixed_trait"; detail is one plain line with the count
def check_captions(scan: DatasetScan, trigger: str | None = None) -> list[CaptionIssue]
    # captioned images only; trigger (else scan.trigger_found) matched as a whole word, any case; [] when no captions

# lineage.py   (settings.config_dir()/exports.jsonl, one JSON line per exported next config, append-only)
EXPORTS_NAME = "exports.jsonl"; CLOSE_POINTS = 4.0; DIFF_IGNORE = ("job_name",); TAIL_BYTES = 5 MiB
@dataclass class ExportRecord: job; parent_path; parent_job; fixes: list[{"symptom", "set": {key: "op value"}}];
    config_path; time                                # ISO 8601, seconds
@dataclass class Side: face; body; combined; best_step; scale ("norm" | "raw" | "")
@dataclass class Comparison: parent: Side; child: Side; deltas: {"face","body","combined"}; settings:
    list[(key, parent value, child value)] (sorted, job_name ignored); fixes; verdict: str; finished: bool
def exports_path() -> Path
def record_export(job, parent: Run, proposals, chosen: list[int], config_path, now=None, path=None) -> ExportRecord
    # appends one line for the ticked proposals; raises OSError when the log cannot be written
def find_parent(job, path=None, run=None) -> ExportRecord | None   # newest line for the job; reads the last 5 MiB; bad lines
    # skipped. With run: lines newer than its config.yaml or of another arch are skipped; one whose logged `values` are
    # the run's settings wins, then one without values, else the newest with differs=True (the UI says so)
def locate_parent_run(record, candidates=()) -> Path | None   # record.parent_path while it holds a run, else the first
    # candidate folder named like, or with job_name equal to, the parent job (a config that does not hold a plain job
    # name anywhere in its text is not parsed)
def compare(parent: Run, child: Run, record=None) -> Comparison
    # verdict "Better: ..." / "Worse: ..." when |delta combined| >= max(4, half the widest seed spread of the two best
    # points), "Too close to call: ...", or a plain line for no probes / different scales; " The new run is still going."
    # is appended for an unfinished child
def flaw_results(parent, child, record=None, parent_flaws=None, child_flaws=None, kinds=None) -> list[FlawResult]
    # one per flaw fixed, detected or ticked in either run: gone | still there | new | not reviewed | cannot be judged.
    # An unticked flaw is absent only in a run marked as looked at (flaws.looked_at); one found by numbers is gone only
    # when the other run measured every signal that showed it (Finding.evidence['signals'], SIGNAL_LACKS). Never gone in
    # a run that is unfinished, failed or was stopped early (runs.stopped_early)

# estimate.py
@dataclass class RunSpeed: path: Path; arch: str; seconds_per_step: float; resolution: int | None;
    batch_size: int | None; vast: bool; run_id: str | None = None   # status.json run_id
@dataclass class Estimate: seconds: float | None; runs_used: int; matched: bool; cost_low: float | None;
    cost_high: float | None; text: str; notes: list[str]
def run_speeds(roots: list[Path], arch_of: dict | None = None) -> list[RunSpeed]   # from the training clock in each
    # run's status.json (RulZ AI Trainer 4.10.0+, clock v1); partial, shared or unreadable clocks are skipped; cached,
    # one entry per run, until its status.json or config.yaml changes. model_arch auto (or none): arch_of[status.json run_id] (yourruns.arch_map), else left out;
    # the mapping is applied after the cache
def estimate(arch, steps, resolution, batch_size, target, speeds, instances=None, model_name=None) -> Estimate
    # median seconds per step of earlier runs of the model (the target's own kind first, same resolution and batch size
    # when any) x steps; seconds None and "No estimate yet: ..." when there is no run; vast cost = hours x the
    # cheapest / dearest enabled instance with a price. Model download and loading are not counted (a note)

# jsonstore.py   (marks.json, flaws.json, races.json, people.json)
class Store(path: Callable, parse_entry)         # .load() (a damaged file reads as {}), .change(edit) (atomic write under
    # a lock; a damaged file is moved aside as <name>.unreadable-<time>.json; a locked one raises StoreUnreadable)

# flaws.py   (settings.config_dir()/flaws.json: {marks key: {ticked, reviewed, seen: {step, finished}, job, folder, time}})
def get(key) -> dict | None                      # OSError when the file cannot be read (not the same as no ticks)
def change(key, ticks=None, reviewed=None, job='', folder='', seen=None) -> None   # only what is given changes
def change_later(...) -> Future; def after_saves(fn, *args)   # one worker, in click order
def looked_at(entry, run) -> bool                # false once the run finished or trained further after the look

# heldout.py   (region_sweep.jsonl; in a race region_sweep.race<i>.jsonl, by each row's config)
def growing_gap(rows) -> dict | None             # the trainer's rule (runreport.growing_gap): of the region whose gap grew
    # most, rise >= 15 and end >= 15 points. first and late rows are never judged. runs.Run.sweeps holds the rows
def peak(rows) -> tuple[int, float] | None       # where the held-out subject was learned best
# diagnose.usable_step(run): the best combined probe that step_problems(run, point) does not rule out (copy, body, prompt);
# checks_made(point): what was measured. shorter_run(...): Proposal.unticked; hidden when changes_schedule(ticked keys)

# photos.py   (settings.config_dir()/photo_folders.json: {dataset name, or "name @ run path" for a common name: folder})
def build(run) -> Report                         # photos of the probes diagnose.is_copying counts; pairs and loss results
def locate(report, known, picked) -> list[Found] # looks only inside known (scanned, saved) and picked folders: the run's
    # own folder, then the picked one, then a known one of the same name (never a common_name, never when the own folder is
    # here). A run's files are untrusted: paths are compared as text, network paths refused, pictures served as thumbnails
    # under random ids (/run-photo/{id}). ui/photos_section.py draws it

# people.py   (settings.config_dir()/people.json: {id: {name, folders, trigger, model, variant, goal, focus, target, vram_gb,
#              base_config, time}}; the same person = the same trigger and folders). ui/people_card.py. Picking one clears the
#              scan, recommendation, export, undo and results of the person before, and drops their late answers
# readiness.py   assess(...) -> Report(level, line, items): FIX / LOOK / NONE from results the page already has; every check
#              that is not done and current is named, limits come from the scan and the model's rules. ui/ready_card.py

# marks.py   (settings.config_dir()/marks.json: {key: {mark, folder, job, started, time}})
MARKS = ('good', 'ok', 'bad'); MARKS_NAME = "marks.json"; FOLDER_PREFIX = "folder:"; RUN_TIME_SEP = "@"
class MarksUnreadable(OSError)                   # the file stayed locked: nothing written
def folder_key(folder) -> str                    # "folder:" + os.path.normcase(resolved path); used by yourruns too
def folder_run_key(folder, started) -> str       # folder_key + "@" + int(started) (the config.yaml time): one run of
    # the folder; folder_key alone without a finite number
def split_run_key(key) -> tuple[str, int | None] # (folder part, time) of a folder_run_key: digits after the LAST "@"
    # of a "folder:" key (a path may hold "@"); (key, None) for any other key
def status_run_id(status) -> str | None          # run_id of a parsed status.json (= the history record id); a
    # true / false run_id is none
def run_id_of(folder) -> str | None              # the same, read from the folder's status.json
def config_time(folder) -> float | None          # mtime (s) of the folder's config.yaml: a folder mark's "started"
def set_mark(key, mark | None, *, folder='', job='', started=None, path=None, replaces=None) -> None   # key: the
    # history run id when known, else folder_run_key(folder, config_time); None clears; replaces: an older key holding
    # this run's mark (the per-folder key the Runs tab showed), removed in the same write; ValueError for an empty key /
    # unknown mark. Atomic (temp + os.replace, retried on PermissionError); a damaged file is moved aside
    # (marks.unreadable-<time>.json) before the write
def get_mark(key, path=None) -> str | None
def load_marks(path=None) -> dict                # {} for a missing, damaged or unreadable file (never moves it)

# otherpeople.py   (from the same history and marks; advice only)
def collect(history, marks, model_id, trigger, folders) -> Pool  # marked runs of other people, one number per person;
    # Pool.others: runs yourruns.evidence leaves out although they share a placeholder trigger. When in doubt two runs are
    # one person; a run of several people (datasets' triggers, else folder words) joins nobody and is not used
def hints(pool, current) -> list[Hint]           # MIN_PEOPLE = 2 with Good runs, and a larger share than in Bad runs

# yourruns.py   (advice only: recommend() is unchanged; apply_recipe is the override layer the UI calls on a click)
COPYABLE = ('optimizer', 'learning_rate', 'lr_scheduler', 'lr_min_factor', 'warmup_steps', 'adam_beta2',
            'network_type', 'lora_rank', 'lora_alpha', 'lokr_factor', 'oft_block_size', 'boft_stages', 'dora',
            'lora_plus_ratio', 'automagic_lr_reset', 'automagic_lr_reset_to', 'lora_ema', 'max_grad_norm')   # copied together, never
            # alone; equal to _trainer_helper.COPYABLE
MARK_ORDER = {'good': 0, 'ok': 1, None: 2, 'bad': 3}; MIN_VOTES = 2; NEUTRAL_SHARE = 0.5; YOUR_RUN = 'your_run'
@dataclass class YourRun: id; job; started; mark; best (dict | None); wins; losses; ties; config;
    subject; scoring (face_model, body_score, 'face' | 'face+body' | '' without a best point); reason
    # comparisons / share (None under MIN_VOTES)
@dataclass class Evidence: model_id; subject; runs (same model AND subject, ranked); other_subject (count of runs of
    another known subject; runs without a known subject are counted nowhere); best: YourRun | None; reason
@dataclass class RunChoice(Choice): run_job: str = ''        # a Choice copied from a run (confidence None)
FOLDER_MARK_WINDOW = 15 * 60                     # s: a folder mark belongs to the record started this close to it
def clean_subject(text) -> str                   # lower-case, then every character but a-z, 0-9 and _ removed
def subject_of(trigger, dataset_names) -> str    # clean_subject(trigger), else of each dataset name in turn (one
    # empty after cleaning is skipped), else ''; used for the runs and the recommendation alike, so "Elena Smith",
    # "elena smith" and the recommendation's "elenasmith" are one subject
def evidence(history, marks, model_id, subject) -> Evidence
    # subject is cleaned (clean_subject). candidates: arch == model_id, not running, not a race; group = same subject
    # ('' = none); other_subject counts candidates of another known subject. Mark: marks[id], [alias], else a per-run
    # folder mark (folder_run_key) whose time belongs to this record (of all records of that folder, any model or
    # state, the one started closest to the key's time within FOLDER_MARK_WINDOW; of several such keys the closest to
    # the record's start), else the older per-folder mark when it belongs to this record the same way by its "started"
    # (its config.yaml time), none when no record is that close; a per-folder mark without a time (older marks.json)
    # only when the folder holds exactly one record. A run with
    # nothing to rank by (no mark, no comparison, no score: e.g. a trainer without rescore) is listed and counted, after
    # every other run, newest first, and never best by itself. Votes count only against runs of the group (bad = a
    # loss). Sort key: (nothing to rank by last, MARK_ORDER, -(win share with
    # >= 2 comparisons, ties half; else 0.5), scored first, -combined, newer first); combined only inside the primary
    # scoring sub-group. Primary: only runs not marked Bad choose; the Good / OK runs in ranking order (mark, win
    # share, more comparisons, newer), then the runs with a win share (>= MIN_VOTES comparisons; higher share, more
    # comparisons, newer); the first whose sub-group (a run without a best point takes the kind most scored non-Bad
    # runs of its face model / body score have) holds a scored non-Bad run gives it; else the sub-group with the most
    # scored non-Bad runs (ties: the newest run's); None without a scored non-Bad run. best = the first not Bad with
    # a Good/OK mark, a share >= 0.5 over >= 2 comparisons, or a primary-group score (so a run that lost its votes can
    # still be best by score). reason names what decided it ("marked Good", "won 3 of 4 blind comparisons" only when
    # the share is above a half, "highest combined likeness (78) among 3 runs of this subject")
def setting_line(ev, key, current) -> str | None # "Your runs on this model: 3 runs; best (Good, combined 78) used 16." /
    # "... used the same value." / "...; none stands out yet."; None when no run of the group has the key
def recipe(ev) -> dict                           # the best run's WHOLE coupled set (typed): every COPYABLE key in KEYS,
    # the run's value, else (not recorded, or None) trainer_keys.DEFAULTS, so nothing of the recommendation's coupled
    # choices (an EMA under prodigyplus, an alpha for another rank, DoRA / LoRA+ on a network or optimizer that refuses
    # them) survives; {} without a best, when the run holds none of the keys (a record without config_all), or when one
    # value cannot be used (all or nothing)
def recipe_defaults(ev) -> set[str]              # the keys of recipe(ev) that came from DEFAULTS (shown "default")
def apply_recipe(rec, values, run) -> Recommendation   # a NEW one; each COPYABLE value in KEYS as a RunChoice: why
    # "From your run <job> (<reason>).", confidence None, sources [], origin your_run; missing keys added; steps,
    # cadence, datasets untouched; ValueError (nothing applied) for an unusable value (an infinite / NaN number and an
    # int overflow included); the GUESS warning is dropped when no GUESS choice is left
def arch_map(history) -> dict[str, str]          # {run id (and its alias): arch} for estimate.run_speeds
# Confidence None: export / export_header and recommend's GUESS check are safe; advisor.py prints "your run <job>";
# ui/common.conf_chip(None) still shows "Guess" (other callers); the Recommend table never reaches it for a your-run
# row: common.settings_table gets the run's job as a 7th item and shows common.your_run_chip instead

# gaps.py
OLD_SOURCE_MONTHS = 6; GAP_KINDS = ("guess", "reported", "disputed", "old_source", "no_measured", "open_question")
@dataclass class Gap: kind: str; key: str; text: str
@dataclass class ModelGaps: model_id: str; name: str; gaps: list[Gap]; counts: dict[str, int]; settings: int;
    measured: int; newest_source: str | None
def model_gaps(k: Knowledge, model_id: str, today: date) -> ModelGaps
def all_gaps(k: Knowledge, today: date) -> list[ModelGaps]   # thinnest first: most Guess + Reported, then name

# hostcheck.py
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})   # Host names always allowed
def is_loopback(bind_host: str) -> bool          # localhost, any 127.x.x.x or ::1, also "[::1]" and one trailing dot;
    # also decides main.py's "listening on the network" warning
def parse_host(value: str) -> str | None
    # lower-case host of a Host header: "[::1]:8775" -> "::1", "localhost:8775" -> "localhost", one trailing dot
    # dropped; None when malformed (empty, bad brackets, non-numeric port)
class HostCheck:                                 # pure ASGI middleware, http + websocket (lifespan passes through)
    def __init__(self, app, allowed=LOOPBACK_HOSTS)
    # exactly one Host header whose parsed name is in `allowed`, else http 400 text/plain "Invalid Host header"
    # (the received value is never echoed) or websocket close 1008 without accepting; *.localhost is refused
def install(app, bind_host: str) -> bool         # adds HostCheck when bind_host is loopback (main.py, before ui.run);
    # the bind address itself (e.g. 127.0.0.2) is allowed besides LOOPBACK_HOSTS
    # not Starlette's TrustedHostMiddleware: it lets duplicate Host headers through and does not close websockets cleanly

# ui/common.py (run files)
def run_token(run_path: Path) -> str
    # secrets.token_urlsafe(16), made the first time a run folder is seen and kept for the process; keyed by
    # os.path.normcase(resolved folder), so other letter case on Windows gives the same token. Not derived from the
    # path, so a /run-file/{token}/{rel} URL cannot be computed from a guessed folder name.
def run_roots(extra: str = "") -> list[Path]
    # where runs are searched: the trainer's default roots, the settings' run_roots and, when given, one more folder;
    # used by the Runs tab and by the estimate on the Recommend tab
def probe_url(run_path: Path, image: Path) -> str | None      # /run-file/{token}/{rel}, images inside the folder only
def thumb_url(url: str) -> str                                # the same URL with ?thumb=1: the grids' small copy
def resolve_run_file(token: str, rel: str) -> Path | None     # an existing image file inside the token's folder, else None
# build_main_page builds the Knowledge tab when it is first opened; the other tabs are built with the page

# thumbs.py   (small copies of run images, in memory only, never written to disk)
def thumbnail(path: Path) -> bytes | None
    # a WebP at most 300 px high, keyed by path, mtime and size, the newest 256 kept, 2 made at a time; None (the
    # route then sends the original) for a small, animated, 16-bit grey or unreadable image. Enlarging an image and
    # sending it to an AI always use the original file.
def turn_upright(im) -> None   # ImageOps.exif_transpose in place: the plain one copies an upright picture too
    # Memory: a decoded picture takes 4 bytes a pixel (64 MB at 16 MP), so neither thumbs, flawspot nor the scan makes a
    # second full-size copy without need, and the threads of a scan decode at most 100 MP together
    # (dataset_scan._PixelGate). On Linux main() makes glibc give blocks of 1 MB and more back at once
    # (_give_back_large_blocks); without it each thread keeps its freed pictures.

# race.py   (race a disputed setting; nothing here writes a file)
# The owner's race practice, not the trainer's defaults: every row trains all the steps (no drops), a row counts only
# when its mean combined score over the second half is at least about 4 points from current (the twin row is the
# noise ruler) in the same direction on two seeds (42 and 1234).
def sides_of(k, model_id, setting_key) -> list[RaceSide]; def raceable(k, model_id) -> dict[str, list[RaceSide]]
def race_rows(k, rec, setting_key, side_names=None, twin=True) -> list[dict]
    # [{name: current}, one row per side (keys that differ from the current config), {name: twin}]. A side's row is
    # recommend(..., pins=side.set) diffed with a fresh recommend() (effective values: a key the recommender leaves
    # out runs at the trainer default); ValueError when that changes a key outside ALLOWED (race them as two runs),
    # when a self-tuning optimizer row would run under isolation (the trainer trains it as AdamW), for no sides, an
    # unknown or no-op named side, or nothing left to race
def race_config(cfg, rows, seed=None) -> tuple[dict, list[str]]
    # a copy with race on, race_configs = rows, race_drop_lowest false, race_warmup_probes 0, race_patience_drop
    # false, steps rounded up to a multiple of probe_every; ValueError: no probe_every, no refs, resume_state /
    # resume_from, resolution_step_up, prodigyplus / delora / psoft, a self-tuning optimizer row under isolation,
    # bad rows
def second_seed(seed) -> int                     # 1234 after 42, else 42
def race_cost(rows, steps) -> int                # rows x steps
def pair_candidates(run, others, linked=None) -> list   # the other seed's runs, nearest in time first: same rows, model,
    # settings and dataset folders (full path); a local and a rented-machine run only when races.json links them
def joint_verdict(a, b) -> JointVerdict          # per row: ahead / behind only when both seeds say so, else too close,
    # seeds disagree or no verdict. unfinished_reason(run, verdict, error): why a seed cannot count yet (a stopped run too)
def race_verdict(run) -> RaceVerdict | None      # per row: mean ProbePoint.combined from step steps/2 on; reference
    # current (else the first row); ruler max(4, |twin - reference|); ahead / behind / too close to call / not enough
    # probes yet / left the race; None without two named rows; the text always says one seed and names the second.
    # A row in the trainer's race state `dropped` but also in `finished` trained all its steps (it did not leave);
    # rows are always compared only up to the last step every row with second-half probes has reached. When the
    # reference row was dropped there is no verdict; a dropped second-seed twin is not used as the ruler.
    # race_config also sets race_drop_drift 0, so no row leaves early.

# races.py   (settings.config_dir()/races.json, one entry per saved or queued race; stays on this PC)
# {model, subject, folders, key, current, sides: {row: {setting: value}}, rows, steps, seeds: {seed: {job, queued, unclear}},
#  race_job, queue, config2, config2_sha, dismissed, time, outcome: {ahead, behind, close, disagree, gaps, ...}}
# latest(...): the newest race by when it was made, with same_person True / False / None (None: only rented-machine folders,
# it cannot be told). changes / apply_side: the winner's settings as RaceChoice (origin "race_side"), only when the page's
# value is the one the race compared. pending second seeds are offered only while the saved config's fingerprint fits.

# flawspot.py   (AI flaw spotting; nothing here sends anything by itself)
# On the user's opt-in for each ask (a confirm dialog, nothing remembered, off by default), up to 6 probe or sample
# images are re-encoded to RGB PNG with no metadata and at most 1024 px on the long side (img1.png...), copied into the
# advisor's fresh temp folder next to advisor_context.md, and the chosen CLI is asked read-only for JSON
# {"flaws": [{"id", "images", "why"}]} limited to the knowledge's visual symptoms. Codex gets -i per image and -- before
# the instruction; claude, grok and agy read the files from the working folder, which the instruction names. The
# context holds no paths, run names, prompts, trigger words or captions. A refusal, empty text, non-JSON, an answer
# naming only unknown flaws, or refusal wording around an empty list comes back as declined or unusable and is never
# shown as no flaws found. Suggestions are only ticks for the user to confirm.
def prepare_images(paths, out_dir) -> list[Path]; def build_context(knowledge) -> str
def parse_answer(text, known_ids, n_images) -> FlawAnswer   # status ok | declined | unusable (| failed from ask_flaws)
def ask_flaws(provider, knowledge, image_paths, model=None, timeout=600) -> FlawAnswer   # blocks: worker thread

# framing.py + bridge.dataset_check_report / dataset_check_run   (the trainer's dataset check)
# dataset_check_report reads <folder>/.rulz_cache/check.json through the helper's datacheck-report (read-only).
# dataset_check_run runs datacheck.run_check on the CPU exactly as the trainer's Dataset page does (the trainer's
# Python, cwd the trainer root, models_dir "models", no control folder, CUDA_VISIBLE_DEVICES=-1), so the check.json
# it writes is the one the trainer would write. Progress comes as PROGRESS lines; a cancel or timeout kills the
# process tree and returns no report. Needs RulZ AI Trainer 4.18.0 or newer. framing_view maps the trimmed report to
# framing counts and shares, the trainer's warnings verbatim, a stale flag, and the dataset rules few_closeups,
# one_framing and no_distant_shots, using the trainer's own thresholds (SPREAD_MIN_PHOTOS, FRAME_MIN_SHARE,
# SIZE_EDGES) and none of its own.
def framing_view(report, knowledge) -> FramingView
```

## Settings

`settings.json` in `%APPDATA%/RulZ-AI-Trainer-Optimizer/` (Windows) or `~/.config/rulz-ai-trainer-optimizer/`:
`trainer_dir`, `advisor` (`claude|codex|grok|agy|none`), `advisor_model` per provider, `export_dir` (default
`<trainer_dir>/configs` when known, else `~/Documents/RulZ AI Trainer Optimizer`), `run_roots` (extra folders),
`last` (last model, folders, goals), `dark_mode` (`dark|light`), `look_chosen`, `host`, `port`, `ui` (written only when
it is `new`) and `recent_runs` (the new look's rail; written only when there are any). Written atomically (a unique temporary file in the same folder, then
`os.replace`). A damaged or unreadable file is kept aside (`settings.json.broken-<time>` / `.unread-<time>`: renamed,
else copied); when that fails too the file is left untouched, `settings.save()` returns `False` instead of writing
(`True` when written) and `settings.is_protected()` is true.

## UI (NiceGUI, the suite's one look)

Dark default and light theme from the suite tokens (`--rz-*`, red `#ED000D`, Segoe UI Variable / Cascadia Code,
32/36/44 px buttons, 6/8/12 px radii, red primary button, 2 px focus ring); copy `rulz_hf_manager/ui/theme.py`.
Tabs: **Recommend** (model picker with summary, dataset folders + scan results and warnings, goals, the settings
table with value / why / confidence chip / sources, evaluation advice, Export panel: job name, Save
YAML, Validate, Queue locally, Queue on vast.ai, Open RulZ AI Trainer; the goals above it include the optional base
config; after a scan the caption issues sit under the scan results, each a warning line with a *Show files* list of
file names (50 at most), recomputed when the trigger word changes; under Queue locally and Queue on vast.ai a muted line
shows the estimate, computed off the UI thread, with its notes in a tooltip), **Runs** (run list from roots, run detail:
likeness chart, best face/body/combined with probe images and, next to each best checkpoint file, a **Copy to ComfyUI**
button (target, then a Keep both / Replace / Cancel dialog when a different file has that name), findings, visual-flaw checkboxes, proposals with
checkboxes, Export next config; a Samples section with a step picker, the best checkpoint's step marked), **Ask AI**
(provider + model, context preview, question, answer), **Knowledge** (browse per model, **Where the knowledge is thin**
with the count chips and gap lines of the model shown and a table of all models, the dataset rules, and the
problems `knowledge.validate()` found, read-only), **Settings**.

Runs page flow additions (ui/runs_page.py). Every successful export (Save YAML, Validate, Queue locally, Queue on
vast.ai) calls `lineage.record_export` off the UI thread; a failure only shows the muted line "Could not note where this
config came from: ..." and never fails the export. Opening a run reads `lineage.find_parent(run.job)` off the UI thread,
finds the parent among the run folders Find runs has listed (`locate_parent_run`), loads it and calls `compare`. The
**Did the fix work?** card (icon `compare_arrows`) comes right after the chart card: verdict line with an icon (Better:
`trending_up`, Worse: `trending_down`, else `info`), the Before / After / Change table, "Fixes applied", the "Settings
that differ (N)" expansion (40 rows, then "and N more") and the hint to the trainer's Previous Runs page; parent folder
not found, or a load error, gives one muted line; no record gives no card. A run that is not finished also gets a
**Live check** card (icon `monitor_heart`) above the chart: "Data from <age>.", the 60-second hint, one line per
`diagnose.live_findings` result (Problem: / Warning: with `error` / `warning`) or "No warning signs so far.", and a
**Reload run** button. `LiveCheck` owns a `ui.timer(60, tick)`; `tick` re-reads the run off the UI thread, redraws only
that card, skips while the last tick runs, and stops the timer when another run was opened, the card was deleted
(the timer is its child, so it also ends with the client), or the run is seen finished (then it shows "The run has
finished. Reload run for the full diagnosis."). A read error shows one muted line and the timer keeps going. A
finished run gets neither the card nor a timer.

Wave C UI (0.30.0). **Runs tab: Your mark.** In the run's header card (`MarkControl`, runs_page.py): "Your mark", three
small secondary toggle buttons **Good** / **OK** / **Bad** (icons `thumb_up`, `thumbs_up_down`, `thumb_down`, the outline
form while off; the selected one gets the class `rz-on`, `aria-pressed` and the filled icon), a ghost **Clear** while a
mark is set, a muted error line and the hint "Marks stay on this PC. The Recommend tab uses them to pick your best run.".
`open_run` reads the key and mark off the UI thread (`load_mark_info` -> (key, mark, started, legacy key):
`marks.run_id_of(path)` with `status.json`'s `started` if numeric; else `marks.folder_run_key(path,
marks.config_time(path))`, since `status.json` has no start time and a re-run of the job name in the same folder (a
new config.yaml time) must neither show nor overwrite this run's mark; `marks.folder_key(path)` alone without a
config.yaml. Without a per-run mark, an older per-folder `folder:<path>` mark is shown when it kept no time or its
`started` is within `yourruns.FOLDER_MARK_WINDOW` of the current config.yaml time). A click calls
`marks.set_mark(key, mark,
folder=str(run.path), job=run.job, started=..., replaces=<the per-folder key shown, if any>)` through `common.io`, so
a shown older mark moves to the per-run key (Clear removes it); on any exception the line "Could not save the
mark: <message>" shows and the selection stays.

**Recommend tab: Your runs** (recommend_page.py). `state.rec` is the current recommendation (Save YAML, Validate, Queue,
the Ask AI context and the table all read it). A Recommend click calls `begin_yours(keep_undo=True)` and
`draw_yours()` before its first await (so a history answer for the recommendation shown until then is dropped, even
one arriving while the new recommendation is computed); `begin_yours()` bumps a generation counter and sets the
section to "Reading your runs in RulZ AI Trainer's history...". When the new recommendation fails, the shown one's runs
are read again (`load_yours(begin_yours(keep_undo=True))`); when it lands, `begin_yours()` again and `load_yours(gen)`,
which calls
`bridge.history_runs(common.get_trainer())` and `marks.load_marks()` and `yourruns.evidence(...)` off the UI thread. An
answer whose generation is no longer the newest (or after a reset: model or dataset changed) is dropped. No trainer or
`ok: False`: the section shows that one muted line. Subject: the `trigger_word` choice, else the goals' trigger, else the
first scanned folder's name (`yourruns.subject_of`). With evidence the whole result is drawn again (settings table rows
get `yourruns.setting_line` under their why; rows with origin `your_run` get the **Your run** chip, icon `person`),
and the estimate is refreshed with `arch_of=yourruns.arch_map(history)` (the first estimate never waits for the
history; `run_speeds` is called without `arch_of` until then). The "Your runs" card (icon `history`) sits right after
"Recommended settings": the other-subject count line, "Best: <job> (<reason>).", up to five run lines (job, mark word,
"won 3 of 4 blind comparisons"), or "No earlier runs of this model and subject ...". **Use this run's recipe**
(secondary, `content_paste`, shown when `yourruns.recipe(ev)` is not empty) opens a dialog (Cancel has the focus) with
one line per key, current -> new or "(same)", "(default)" for a key the run did not record (`yourruns.recipe_defaults`,
with a muted line saying so), the line about what stays as recommended, "RulZ AI Trainer not found: these settings
cannot be checked before they are used." without a trainer, and a ValueError message from `apply_recipe` if there is
one (nothing changes then). **Use recipe** first checks the config the new recommendation exports (`build_cfg` with
the job name field, else the default name, and `header`) with the trainer's own validation: `check_config` writes it
to a fresh temporary folder, calls `bridge.validate` (the same call as the Validate button) and removes the folder,
all through `common.io` (the button is disabled and "Checking these settings with RulZ AI Trainer..." shows
meanwhile). A `(False, message)` that says the check could not run (`check_did_not_run`: "Timed out after ...",
"Could not start ...", "Could not import the trainer ...", a ModuleNotFoundError / ImportError) uses the recipe and the
status line adds "Not checked: RulZ AI Trainer could not check it (<first line of the message>)."; any other
`(False, message)` is a refusal: "RulZ AI Trainer does not accept these settings, so nothing was changed: <message
without the exception name>" shows in the dialog and nothing is applied. Without a trainer the recipe is used
unchecked and the status line adds "Not checked: RulZ AI Trainer was not found.". Once used it keeps the old
recommendation in `yours["undo"]`,
makes the new one `state.rec`, redraws the result and calls `state.changed()`; the button turns into "Using the recipe
of <job>." with a ghost **Undo** that puts the old one back. A new Recommend click, or a model / dataset change, clears
the undo. The YAML header (`header()` in recommend_page.py) gets "Values from your run <job>: key, ..." when any choice
has origin `your_run`.

The knowledge files keep the codes `CONF`, `MEAS`, `DOC`, `REP`, `DISP`, `GUESS`. The UI never shows the codes: a chip
shows the word (Confirmed, Measured, Documented, Reported, Disputed, Guess) with an icon and a tooltip, and the
colours are suite tokens told apart by lightness. Rows that come from the trainer's setup wizard show "RulZ AI
Trainer setup wizard (webui.py)" as their source. A key the knowledge sets that RulZ AI Trainer does not have is
shown in the table, left out of the exported config, and named in the recommendation's warnings. Samples are read
from `samples/` and grouped by the step in their file name (`step000250_0.png`). A log line with an out-of-memory
error (or a status that says so) gives the `out_of_memory` finding and the general fixes for it.
