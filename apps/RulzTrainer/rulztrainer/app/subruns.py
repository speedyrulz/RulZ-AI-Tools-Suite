"""Race configurations as runs of their own (release 4e, docs/new-ui-contract.md "Phase 4, release 4e").

A sub-run id is `<parent canonical>~<name>` (`history:race-run-20261129-140000~lr_low`). A configuration name is
1-40 of `A-Z a-z 0-9 _ . + -` (race.NAME_RE), so never `~`, and run ids never hold `~` either (runs.ID_PART): an id
with `~` is split on its LAST `~`. The parent must resolve as a plain run and be a race, and the name must be one of
its known names (the held status's race.names, else race.json beside it, else the record's probe_raw.names, else the
config's race_configs), each checked again here (name_ok: race.py's rule, not only dots, no Windows device name) since
a vast.ai instance writes its own record. Anything else is no run (404).

RaceConfigRun is a read-only view: the parent's folder and kept folder, a status and a record filtered to that
configuration (its probes, pictures, sample scores, clock and step; never another configuration's data, never the
run-wide loss, maps, sweeps or identity, which are not split per configuration), and only the files attributed to it
(own_file). The record it carries is made here and never written anywhere (not history, `_experiments.json`, the runs
list). Its "id" stays the parent's (the kept folder, `_holds`, history_job_dir and the label look up by it); the
configuration's own key is `run.canonical` (and record["race_config"]["key"]).

Attribution is by the names trainer.py writes:
- pictures (probes/, samples/, the kept copies): `<name>_stepNNNNNN_...` while the race runs (trainer._image_prefix),
  `stepNNNNNN_...` after it (the configuration that trains on);
- adapter files: `<job>_<name>[_dropped|_final|_NNNNNN[_rK]|_best[_face|_body][_<key>]]` while racing
  (trainer._file_tag / _best_tag, _race_drop), `<job>[_NNNNNN|_best...]` after it, `_high_noise` / `_low_noise` for
  an expert's file. A name read in more than one way (names `a` and `a_000300`, a name `000300`, `best` ...) belongs
  to nobody.
The after-race data (the unprefixed pictures, probes and files) joins the winner's column only when the persisted race
state says the winner is the configuration that kept training (joined_name); otherwise it is on no configuration.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .runs import RESERVED, Run, RunFile, safe_parts, split_id

SEP = "~"
NAME_RE = re.compile(r"[A-Za-z0-9_.+-]{1,40}")  # rulztrainer.race.NAME_RE (race imports torch)
REFUSAL = "Not for a race configuration: open the race itself."
AFTER_RACE_NOTE = "After the race: not split per configuration"
ADAPTER_SUFFIX = ".safetensors"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm")
_EXPERT = re.compile(r"_(?:high|low)_noise$")
_STEP_HEAD = re.compile(r"step\d{6}_")
_TAIL = r"(?:_reward)?(?:_\d{6}(?:_r\d+)?|_(?:holdout_best|best(?:_face|_body)?)(?:_[A-Za-z0-9]+)?)?"
_PLAIN_TAIL = re.compile(_TAIL)  # after <job>: the run's own names (the one that trains on after the race)
_RACER_TAIL = re.compile(r"(?:_dropped|_final|" + _TAIL + r")")  # after <job>_<name>
# (slice 2) the averaging outputs (rulztrainer.averaging: <job>_soup_plain[-N], <job>_posthoc_ema_<tag>[-N]): a seed
# soup or post-hoc EMA made from a configuration's column is written as <job>_<name>_soup_plain / _posthoc_ema_..., so
# it is that configuration's file; the race's own outputs (<job>_soup_plain ...) are nobody's
_DERIVED = re.compile(r"_soup_plain(?:-\d+)?|_posthoc_ema_[A-Za-z0-9.+-]+")
_UNSET = object()
# the run-wide fields history.rescore reads from a record's config (the race's, for a configuration without settings)
SCALE_FIELDS = ("probe_ema", "body_score", "face_scale_span", "face_scale_curve", "body_scale_span", "body_scale_curve",
                "face_weight")
# the status keys a configuration's view keeps (an allowlist: anything else is the race's or the active one's)
STATUS_KEEP = ("stage", "total", "done", "error", "run_id", "stage_since", "resolution", "res_stage", "res_stages")


def name_ok(name) -> bool:
    """race.py's name rule, and nothing that would be a bad id, folder or file name: not only dots, no Windows device
    name (CON, nul.txt, COM1 ...), no trailing dot (Windows drops it)."""
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        return False
    if not name.strip(".") or name.endswith("."):
        return False
    return name.split(".")[0].upper() not in RESERVED


def split_sub(run_id) -> tuple[str, str] | None:
    """(parent id, name) of a well-formed sub-run id, else None (the parent part must be a plain run id)."""
    text = str(run_id or "")
    if SEP not in text:
        return None
    parent, _, name = text.rpartition(SEP)
    if not name_ok(name) or split_id(parent) is None:
        return None
    return parent, name


def clean_names(raw) -> list[str]:
    """The usable names of a list a record or status gives: name_ok ones; a name given twice, or two names that differ
    only in case (`A` and `a`: one file name on NTFS, so attribution is unsafe), dropped entirely."""
    if not isinstance(raw, list):
        return []
    good = [n for n in raw if name_ok(n)]
    folded = [n.casefold() for n in good]
    return [n for n in dict.fromkeys(good) if folded.count(n.casefold()) == 1]


def image_owner(filename: str, names) -> str | None:
    """The configuration a picture's file name says it is of: a known name for `<name>_stepNNNNNN_...`, "" for an
    unprefixed `stepNNNNNN_...` (after the race), None for anything else or a name read two ways."""
    base = Path(str(filename)).name
    hits = [n for n in names if base.startswith(n + "_") and _STEP_HEAD.match(base, len(n) + 1)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return None
    return "" if _STEP_HEAD.match(base) else None


def adapter_readings(filename: str, job: str, names) -> set:
    """Every way an adapter file's name reads: a known name, "" (the run's own names after the race), None (the race's
    own soup or EMA output: nobody's). Empty for a file not of this job's."""
    base = Path(str(filename)).name
    if not job or not base.endswith(ADAPTER_SUFFIX):
        return set()
    stem = _EXPERT.sub("", base[: -len(ADAPTER_SUFFIX)])
    if not stem.startswith(job):
        return set()
    rest = stem[len(job):]
    readings = set()
    if _PLAIN_TAIL.fullmatch(rest):
        readings.add("")
    if _DERIVED.fullmatch(rest):  # the race's own soup or EMA output: a reading of its own, nobody's
        readings.add(None)
    for n in names:
        tail = rest[len(n) + 1:]
        if rest.startswith("_" + n) and (_RACER_TAIL.fullmatch(tail) or _DERIVED.fullmatch(tail)):
            readings.add(n)
    return readings


def adapter_owner(filename: str, job: str, names) -> str | None:
    """The configuration an adapter file is of (see the module text): a known name, "" for the run's own names after
    the race, None for a file read in more than one way or not one of this job's."""
    readings = adapter_readings(filename, job, names)
    return readings.pop() if len(readings) == 1 else None


def output_name_ok(filename: str, job: str, names, want: str | None) -> bool:
    """May a seed soup or post-hoc EMA output of a race's folder take this name (fix s2-4)? Only when its name reads
    one way, as `want`: that configuration's (a name), or nobody's (None: the race's own output, in no column). With
    configurations `a` and `a_soup_plain`, <job>_a_soup_plain reads as both, so a's soup takes <job>_a_soup_plain-2."""
    return adapter_readings(filename, job, names) == {want}


def probe_owner(rec: dict, names) -> str | None:
    """A probe record's configuration: the one all its images agree on ("" after the race), else None."""
    owners = {image_owner(p, names) for p in rec.get("images") or [] if isinstance(p, str)}
    return owners.pop() if len(owners) == 1 else None


def owners(status: dict | None, job: str):
    """(whose a probe record is, whose an adapter file is) for a run's status.json: two functions that answer a
    configuration's name, "" for the run's own, None when it is not known. Of a plain run everything is its own."""
    from rulztrainer.history import race_names

    raw = race_names(status or {})
    if not raw:
        return (lambda rec: ""), (lambda filename: "")
    names = clean_names(raw)
    return (lambda rec: probe_owner(rec, names)), (lambda filename: adapter_owner(filename, job, names))


# ---------------------------------------------------------------- what is known about a race


def _int(v) -> int | None:
    try:
        return int(v) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass
class RaceFacts:
    names: list[str]
    race: dict | None  # status["race"] (or race.json) while the folder holds this run, else None
    status: dict | None  # the folder's status.json while it holds this run
    job: str
    record: dict | None
    joined: str | None = None
    has_after: bool = False
    states: dict = field(default_factory=dict)  # name -> (state, dropped_at)


def _held_status(parent: Run) -> dict | None:
    folder = parent.disk_folder()
    if folder is None:
        return None
    raw = parent.status()
    if not isinstance(raw, dict):
        return None
    rec = parent.record
    rid = raw.get("run_id")
    vast = isinstance(rec, dict) and isinstance(rec.get("source"), dict) and rec["source"].get("kind") == "vast"
    # (a downloaded vast.ai run: its own download folder, whose status.json carries the instance's run id, not the
    # record's "vast-..." id; webui.history_job_dir takes it as held the same way)
    if rec is not None and rid and rid != rec.get("id") and not (vast and rec.get("job_dir")):
        return None  # the folder holds a later run
    return raw


def _job_of(parent: Run, rec: dict | None, status: dict | None) -> str:
    cfg = (rec or {}).get("config_all") if isinstance((rec or {}).get("config_all"), dict) else {}
    job = cfg.get("job_name") or (rec or {}).get("job") or ((rec or {}).get("config") or {}).get("job_name")
    folder = parent.disk_folder()
    if not job and folder is not None and status is not None:
        try:
            import yaml

            loaded = yaml.safe_load((Path(folder) / "config.yaml").read_text(encoding="utf-8"))
            job = loaded.get("job_name") if isinstance(loaded, dict) else None
        except Exception:  # noqa: BLE001
            job = None
        job = job or Path(folder).name
    job = str(job or "")
    return job if job and "/" not in job and "\\" not in job else ""


def race_facts(parent: Run) -> RaceFacts | None:
    """What the parent's persisted files say about its race; None when it is not a race (or not a run with a folder or
    a record: a fleet run, a queue entry)."""
    if parent.kind not in ("local", "history"):
        return None
    rec = parent.record if isinstance(parent.record, dict) else None
    status = _held_status(parent)
    race = status.get("race") if status is not None and isinstance(status.get("race"), dict) else None
    if race is None and status is not None:
        got = _read_json(Path(parent.disk_folder()) / "race.json")
        race = got if isinstance(got, dict) else None
    raw = (race or {}).get("names")
    if not raw and rec is not None:
        raw = (rec.get("probe_raw") or {}).get("names") if isinstance(rec.get("probe_raw"), dict) else None
    if not raw and rec is not None and isinstance(rec.get("config_all"), dict):
        rows = rec["config_all"].get("race_configs")
        if isinstance(rows, list) and rec["config_all"].get("race"):
            raw = [str(r.get("name") or f"c{i + 1}") if isinstance(r, dict) else None for i, r in enumerate(rows)]
    names = clean_names(raw)
    if not names:
        return None
    facts = RaceFacts(names=names, race=race, status=status, job=_job_of(parent, rec, status), record=rec)
    facts.joined = joined_name(race, names, rec)
    facts.has_after = _has_after(facts)
    live = parent.live()
    for n in names:
        facts.states[n] = config_state(race, n, live)
    return facts


def joined_name(race: dict | None, names: list[str], rec: dict | None) -> str | None:
    """The configuration the after-race data belongs to, or None. Only from the persisted race state (status.json's
    race block or race.json) and only when it says the winner is the one that kept training: a decided race
    (`winner` set), lowest-drop without patience (`drop_lowest` true, `patience` 0: not keep-all, where the winner is
    the best score reached and the one training on is `last`), not a relay (`follow` false), the winner the last
    survivor (`alive` == [winner], and `last` == winner when given). A record whose series were not split per
    configuration (no probes.racers, no probe_raw.names: an old import) never joins."""
    if not isinstance(race, dict):
        return None
    win = race.get("winner")
    if not isinstance(win, str) or win not in names:
        return None
    # explicit evidence only: a missing follow is not "not a relay", a missing or odd patience is not 0
    patience = race.get("patience")
    if race.get("follow") is not False or race.get("drop_lowest") is not True:
        return None
    if not isinstance(patience, int) or isinstance(patience, bool) or patience != 0:
        return None
    if race.get("alive") != [win] or ("last" in race and race.get("last") != win):
        return None
    if rec is not None:
        split = isinstance((rec.get("probes") or {}).get("racers"), dict) or \
            bool(((rec.get("probe_raw") or {}) if isinstance(rec.get("probe_raw"), dict) else {}).get("names"))
        if not split:
            return None
    return win


def config_state(race: dict | None, name: str, live: bool) -> tuple[str, int | None]:
    """(state, dropped_at) of a configuration: winner, finished (a relay's or a no-drop race's that trained all its
    steps), dropped (at its own step), alive (racing now), stopped (still in the race when the run ended), unknown
    (no race state kept: a record whose folder is gone)."""
    if not isinstance(race, dict):
        return "unknown", None
    steps = race.get("steps") if isinstance(race.get("steps"), dict) else {}
    if race.get("winner") == name:
        return "winner", None
    finished = race.get("finished") if isinstance(race.get("finished"), list) else []
    dropped = race.get("dropped") if isinstance(race.get("dropped"), dict) else {}
    if name in finished:
        return "finished", None
    if name in dropped:
        at = _int(steps.get(name))
        if at is None:  # race.json: the round's steps
            rnd = _int(dropped.get(name))
            for h in race.get("history") or []:
                if isinstance(h, dict) and _int(h.get("round")) == rnd and isinstance(h.get("steps"), dict):
                    at = _int(h["steps"].get(name))
        return "dropped", at
    return ("alive", None) if live else ("stopped", None)


def _has_after(f: RaceFacts) -> bool:
    if f.status is not None:
        if any(probe_owner(p, f.names) == "" for p in f.status.get("probes") or [] if isinstance(p, dict)):
            return True
        if any(image_owner(s, f.names) == "" for s in f.status.get("samples") or [] if isinstance(s, str)):
            return True
    rec = f.record or {}
    raw = rec.get("probe_raw") if isinstance(rec.get("probe_raw"), dict) else {}
    return any(isinstance(r, dict) and r.get("racer") == "" for r in raw.get("records") or [])


def race_configs_answer(parent: Run, facts: RaceFacts) -> dict:
    """GET /runs/{id}/race-configs."""
    configs = []
    for n in facts.names:
        state, at = facts.states.get(n, ("unknown", None))
        configs.append({"id": parent.canonical + SEP + n, "name": n, "state": state, "dropped_at": at,
                        "winner": state == "winner"})
    joined = facts.joined
    return {"configs": configs, "after_race": f"joined:{joined}" if joined else "unattributed",
            "note": AFTER_RACE_NOTE if not joined and facts.has_after else None}


# ---------------------------------------------------------------- settings (race.py's own override code)


def _train_config(data: dict):
    """A TrainConfig from a recorded config, leniently (webui.config_from_dict): an older version's keys brought over,
    unknown keys dropped."""
    from rulztrainer.config import TrainConfig

    data = TrainConfig.upgrade(data)
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    return TrainConfig(**TrainConfig.numbers({k: v for k, v in data.items() if k in known}))


def config_settings(base: dict, name: str, settings_text: str | None = None) -> dict | None:
    """The settings a configuration trained with, as trainer._race_finish saves them for the winner
    (<job>_winner.yaml): race.variant_configs' row config, then race off, race_configs empty, race_warmup_probes 0,
    race_patience_drop off, race_drop_lowest on. A config without race_configs (an older run) takes the row from the
    race block's settings text (race.parse_overrides, only race.ALLOWED keys). Nothing else is changed (the experiment
    fields stay, as in <job>_winner.yaml). None when the row cannot be found or the config cannot be read."""
    from rulztrainer import race as R

    try:
        cfg = _train_config(base)
        rows = cfg.race_configs if isinstance(cfg.race_configs, list) else []
        if not any(isinstance(r, dict) and str(r.get("name") or "") == name for r in rows) and settings_text is not None:
            over = {k: v for k, v in R.parse_overrides(settings_text).items() if k in R.ALLOWED}
            cfg = dataclasses.replace(cfg, race=True, race_configs=[{"name": name, **over}])
        win = next((v for n, v, _ in R.variant_configs(cfg) if n == name), None)
        if win is None:
            return None
        out = dataclasses.replace(win, race=False, race_configs=[], race_warmup_probes=0, race_patience_drop=False,
                                  race_drop_lowest=True).to_dict()
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
    return out


# ---------------------------------------------------------------- slice 2: helpers the Compare tools share


RELAY_SOUP = ("A relay race's configuration shares one line of training with the others (each round copies the "
              "leader's weights to them), so a soup run is not started from its files: start it from the race itself.")
NO_SETTINGS = ("This configuration's settings cannot be made (the race's record keeps only a part of its settings), so "
               "nothing is started from it.")


def is_subrun(run) -> bool:
    return bool(getattr(run, "subrun", False))


# what a Test LoRAs run never reads of a configuration's settings (fix s2-3): the race's own bookkeeping (race*,
# config_settings turns it off), and the race groups that only shape training. Everything else, the LoRA layout and
# how it loads included (rank, alpha, targets, network type, dora, text embedder, fused_lora), counts as read, and so
# does every field remoterender.RECIPE_FIELDS names as changing a render's pictures (int8_backward, nvfp4_backward).
TEST_IGNORES_GROUPS = ("LR & optimizer", "Timesteps & loss", "LoRA start", "Data & augmentation", "LoRA Isolation",
                       "Self-training", "Seed")
TEST_IGNORES_KEYS = ("lora_dropout", "module_dropout", "job_name")


@functools.lru_cache(maxsize=1)
def _test_ignored() -> frozenset:
    from rulztrainer import race as R
    from rulztrainer.remoterender import RECIPE_FIELDS

    group = frozenset(k for g in TEST_IGNORES_GROUPS for k in R.RACE_KEYS.get(g, ()))
    return (frozenset(TEST_IGNORES_KEYS) | group) - frozenset(RECIPE_FIELDS)


def test_ignores(key) -> bool:
    """True for a settings key a Test LoRAs run never reads (a configuration may differ from the race there and still
    be tested with the race's settings on its instance)."""
    return isinstance(key, str) and (key.startswith("race") or key in _test_ignored())


def card_name_problem(name) -> str | None:
    """Why a configuration's name cannot be its card folder's (card/_configs/<name>/), else None: name_ok again
    (amendment 3). The configurations' cards have a namespace of their own (modelcard.CONFIGS_DIR), so no name can
    land on the race card's own entries."""
    if not name_ok(name):
        return "This configuration's name cannot be a folder name."
    return None


def vote_parent(run_key) -> tuple[str, str] | None:
    """(the race's record id, the name) of a configuration's vote key (RaceConfigRun.vote_key), else None."""
    text = str(run_key or "")
    if SEP not in text:
        return None
    rid, _, name = text.rpartition(SEP)
    return (rid, name) if rid and name_ok(name) else None


# ---------------------------------------------------------------- the view


class RaceConfigRun(Run):
    """One configuration of a race (see the module text). Read-only; resolved only where a route opts in."""
    subrun = True

    def __init__(self, run_id: str, parent: Run, name: str, facts: RaceFacts):
        super().__init__(run_id)
        self.parent, self.name, self.facts = parent, name, facts
        self.kind = parent.kind
        self.canonical = parent.canonical + SEP + name
        state, at = facts.states.get(name, ("unknown", None))
        self.info = {"parent": parent.canonical, "name": name, "key": self.canonical, "state": state,
                     "dropped_at": at, "winner": state == "winner",
                     "after_race": f"joined:{facts.joined}" if facts.joined else "unattributed"}
        self._settings = None
        self._view = _UNSET  # the synthesized record, made on first use (a picture or file request needs none)

    @property
    def record(self) -> dict | None:
        if self._view is _UNSET:
            self._view = self._record() if self.facts.record is not None else None
        return self._view

    @record.setter
    def record(self, value) -> None:
        if hasattr(self, "facts"):  # (Run.__init__ sets None before the view exists: ignored)
            self._view = value

    # -- ownership

    def owned(self, owner) -> bool:
        return owner is not None and (owner == self.name or (owner == "" and self.facts.joined == self.name))

    def own_file(self, rel: str) -> bool:
        """Is this file of the parent's folder this configuration's (and so served, listed, copied)?"""
        parts = safe_parts(rel)
        if parts is None:
            return False
        if len(parts) == 1:
            return parts[0].endswith(ADAPTER_SUFFIX) and self.owned(adapter_owner(parts[0], self.facts.job,
                                                                                 self.facts.names))
        if len(parts) == 2 and parts[0] in ("probes", "samples"):
            return parts[1].lower().endswith(IMAGE_SUFFIXES) and self.owned(image_owner(parts[1], self.facts.names))
        return False

    # -- slice 2: what the Compare tools need of a configuration

    @property
    def file_job(self) -> str:
        """The name a configuration's files start with (<job>_<name>, trainer._file_tag); "" without a job name. The
        seed soup and post-hoc EMA name their outputs after it (<job>_<name>_soup_plain ...)."""
        return f"{self.facts.job}_{self.name}" if self.facts.job else ""

    @property
    def vote_key(self) -> str | None:
        """The run a vote of this configuration is kept under (votes.probe_item's "run"): the race's record id, `~`,
        the name. A namespace of its own: the race's old votes (its record id) stay the race's. None without a
        record (Blind compare needs the kept pictures of Previous Runs)."""
        rec = self.facts.record
        rid = rec.get("id") if isinstance(rec, dict) else None
        return f"{rid}{SEP}{self.name}" if isinstance(rid, str) and rid else None

    @property
    def relay(self) -> bool:
        """A relay race (race_follow): each round copies the leader's weights to the others, so a configuration's
        files share one lineage."""
        if isinstance(self.facts.race, dict) and "follow" in self.facts.race:
            return bool(self.facts.race.get("follow"))
        cfg = (self.facts.record or {}).get("config_all")
        return bool(cfg.get("race_follow")) if isinstance(cfg, dict) else False

    def owns_probe(self, rec: dict) -> bool:
        """A probe record (status["probes"] or a likeness.jsonl row: its "images") that is this configuration's."""
        return isinstance(rec, dict) and self.owned(probe_owner(rec, self.facts.names))

    def racer(self) -> dict:
        """What the scorer filters a probes/ folder by (score_folders --racer): this name, every known name (a name
        read two ways is nobody's) and whether the unprefixed after-race pictures are this one's."""
        return {"racer": self.name, "names": list(self.facts.names), "after": self.facts.joined == self.name}

    def step_saves(self) -> list[Path]:
        """This configuration's own step checkpoints in the race's folder, in step order: <job>_<name>_NNNNNN (and,
        for the joined winner, the run's <job>_NNNNNN after the race), no extra rank or expert file, each one
        own_file. What its post-hoc EMA averages (averaging.run_checkpoints's rule, per configuration)."""
        from rulztrainer import ckptnames

        folder = self.parent.disk_folder()
        job = self.facts.job
        if folder is None or not job:
            return []
        prefixes = [self.file_job] + ([job] if self.facts.joined == self.name else [])
        found = {}
        try:
            entries = list(Path(folder).iterdir())
        except OSError:
            return []
        for p in entries:
            if not self.own_file(p.name):
                continue
            for prefix in prefixes:
                c = ckptnames.parse(p.name, prefix=prefix)
                if c is not None and c.kind == "step" and c.rank is None and c.expert is None \
                        and c.stem == f"{prefix}_{c.step:06d}" and p.is_file():
                    found.setdefault(c.step, []).append(p)
                    break
        # (two files of one step, the race's and the run's: post-hoc EMA refuses them itself, never a silent pick)
        return [p for s in sorted(found) for p in sorted(found[s])]

    def settings_path(self, dest: Path):
        """(the content-named path write_settings would write, the TrainConfig) without writing anything; None when
        the settings cannot be made. A listing (GET) names the file with it; the file is written only when a test is
        checked or started."""
        import hashlib

        got = self.settings_view()
        if not got:
            return None
        cfg = _train_config(got["config"])
        text = json.dumps(cfg.to_dict(), sort_keys=True, default=str)
        digest = hashlib.sha256(f"{self.parent.canonical}\0{self.name}\0{text}".encode()).hexdigest()[:16]
        return Path(dest) / f"{self.name}-{digest}.yaml", cfg

    def write_settings(self, dest: Path) -> Path | None:
        """This configuration's settings (settings_view) as a config file in `dest`, named <name>-<hash>.yaml by its
        content (the same settings: the same file, written once); None when they cannot be made. Test LoRAs renders a
        configuration's file with it: a race row may change the LoRA's rank, layers or network type, and the race's
        config.yaml would load the file into the wrong slots."""
        import os
        import uuid

        got = self.settings_path(dest)
        if got is None:
            return None
        path, cfg = got
        dest = Path(dest)
        if path.is_file():
            return path
        dest.mkdir(parents=True, exist_ok=True)
        # (a temp name of its own per write: two checks at once in one process (the worker pool) never share one, and
        # neither unlinks the other's: fix s2-7)
        tmp = dest / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            cfg.save(tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    def _own_probe_images(self) -> list[dict]:
        """The parent record's kept probe pictures that are this configuration's (`racer` removed): by the racer the
        record files them under AND their file name."""
        out = []
        for e in (self.facts.record or {}).get("probe_images") or []:
            if not isinstance(e, dict) or not isinstance(e.get("racer"), str):
                continue
            f = str(e.get("file") or "")
            base = f.split("/", 1)[-1] if "/" in f else f
            if self.owned(e["racer"]) and image_owner(base, self.facts.names) == e["racer"]:
                out.append({k: v for k, v in e.items() if k != "racer"})
        return out

    def _kept_files(self) -> set[str]:
        """(the light path of /kept: no record view, no settings)"""
        out = set()
        for e in self._own_probe_images():
            f = str(e.get("file") or "")
            out.add(f.split("/", 1)[-1] if "/" in f else f)
        return out

    # -- Run

    def disk_folder(self):
        return self.parent.disk_folder()

    def kept_folder(self):
        return self.parent.kept_folder()

    def live(self) -> bool:
        return self.parent.live()

    def open_kept(self, rel: str) -> RunFile | None:
        if safe_parts(rel) is None or rel not in self._kept_files():
            return None
        return self.parent.open_kept(rel)

    def open_file(self, rel: str) -> RunFile | None:
        return self.parent.open_file(rel) if self.own_file(rel) else None

    def list_files(self, rel: str = "") -> list[dict] | None:
        if rel not in ("", "probes", "samples"):
            return None
        got = self.parent.list_files(rel)
        if got is None:
            return None
        return [e for e in got if not e.get("dir") and self.own_file((rel + "/" if rel else "") + e["name"])]

    def log_tail(self, n: int = 80) -> list[str]:
        return []

    def own_step(self) -> int | None:
        st = self.facts.status or {}
        race = self.facts.race or {}
        steps = race.get("steps") if isinstance(race.get("steps"), dict) else {}
        if self.facts.joined == self.name or (race.get("active") == self.name and steps.get(self.name) is None):
            return _int(st.get("step"))
        got = _int(steps.get(self.name))
        if got is not None:
            return got
        probes = [p for p in st.get("probes") or [] if isinstance(p, dict) and self.owned(probe_owner(p, self.facts.names))]
        if probes:
            return _int(probes[-1].get("step"))
        # the record's own probe records of this configuration (from the parent's record: self.record is the view
        # being made while this runs)
        raw = (self.facts.record or {}).get("probe_raw")
        steps_seen = [_int(r.get("step")) for r in (raw.get("records") or [] if isinstance(raw, dict) else [])
                      if isinstance(r, dict) and isinstance(r.get("racer"), str) and self.owned(r["racer"])]
        steps_seen = [s for s in steps_seen if s is not None]
        return max(steps_seen) if steps_seen else None

    def status(self) -> dict | None:
        st = self.facts.status
        if st is None:
            return None
        names = self.facts.names
        out = {k: st[k] for k in STATUS_KEEP if k in st}
        if self.facts.record is not None:  # held (checked in _held_status): the view names the record it is of
            out["run_id"] = self.facts.record.get("id")
        out["step"] = self.own_step()
        out["probes"] = [p for p in st.get("probes") or [] if isinstance(p, dict) and self.owned(probe_owner(p, names))]
        out["samples"] = [s for s in st.get("samples") or [] if isinstance(s, str) and self.owned(image_owner(s, names))]
        out["face_scores"] = [sc for sc in st.get("face_scores") or [] if isinstance(sc, dict)
                              and isinstance(sc.get("image"), str) and self.owned(image_owner(sc["image"], names))]
        out["saved"] = [s for s in st.get("saved") or [] if isinstance(s, str)
                        and self.owned(adapter_owner(s.replace("\\", "/").rsplit("/", 1)[-1], self.facts.job, names))]
        racers = st.get("clock_racers")
        if isinstance(racers, dict) and isinstance(racers.get(self.name), dict):
            out["clock"] = racers[self.name]
        out["race_config"] = dict(self.info)
        return out

    STATE_OF = {"alive": "running", "dropped": "stopped", "stopped": "stopped", "finished": "finished"}

    def run_state(self, parent_state: str | None = None) -> str:
        """The run state the page shows for this configuration (the parent's run states): alive -> running, dropped
        -> stopped (the race ended its training early), stopped -> stopped, finished -> finished; winner and unknown
        -> the race's own state (the winner is the race's line of training; unknown is all there is)."""
        got = self.STATE_OF.get(self.info["state"])
        if got is not None:
            return got
        if parent_state is not None:
            return parent_state
        return str(self.parent.summary().get("state") or "stopped")

    def summary(self) -> dict:
        s = dict(self.parent.summary())
        s["id"] = self.id
        s["step"] = self.own_step()  # its own, None when unknown (never the race's)
        s["state"] = self.run_state(s.get("state"))
        s["race_config"] = dict(self.info)
        return s

    # -- settings

    def settings_view(self) -> dict | None:
        """{"config", "missing", "changed"} (runview.config_answer's shape) of this configuration, never the
        parent's: from the record's full config, else the held folder's config.yaml; None when neither is there (an
        old record keeps only a subset, and a subset cannot take the row)."""
        if self._settings is None:
            try:
                self._settings = self._make_settings() or {}
            except Exception:  # noqa: BLE001  (race.py or TrainConfig failing: no settings, as an old record)
                self._settings = {}
        return self._settings or None

    def _make_settings(self) -> dict | None:
        rec = self.facts.record or {}
        base = rec.get("config_all") if isinstance(rec.get("config_all"), dict) and rec.get("config_all") else None
        folder = self.parent.disk_folder()
        if base is None and folder is not None and self.facts.status is not None:
            try:
                import yaml

                loaded = yaml.safe_load((Path(folder) / "config.yaml").read_text(encoding="utf-8"))
                base = loaded if isinstance(loaded, dict) and loaded else None
            except Exception:  # noqa: BLE001
                base = None
        if base is None:
            return None
        text = ((self.facts.race or {}).get("settings") or {}).get(self.name) \
            if isinstance((self.facts.race or {}).get("settings"), dict) else None
        cfg = config_settings(base, self.name, text if isinstance(text, str) else None)
        if cfg is None:
            return None
        from .runview import default_config

        defaults = default_config()
        return {"config": cfg, "missing": [], "changed": sorted(k for k, v in cfg.items()
                                                                 if k in defaults and defaults[k] != v)}

    # -- the synthesized record (never written anywhere)

    def _record(self) -> dict:
        from rulztrainer import history as H

        from .comparescale import history_label

        src = self.facts.record or {}
        names = self.facts.names
        rec = {k: v for k, v in src.items() if k not in ("probes", "probe_raw", "probe_images", "clock",
                                                          "clock_racers", "clock_of", "identity", "sweeps", "maps",
                                                          "config", "config_all")}
        rec["label"] = f"{history_label(src)}: {self.name}"
        # probes: from the held status (exact), else the record's per-configuration series
        if self.facts.status is not None:
            own = [p for p in self.facts.status.get("probes") or [] if isinstance(p, dict)
                   and self.owned(probe_owner(p, names))]
            rec["probes"] = H.probe_series(own)
        else:
            rec["probes"] = self._record_series(src)
        raw = src.get("probe_raw") if isinstance(src.get("probe_raw"), dict) else {}
        records = []
        for r in raw.get("records") or []:
            if isinstance(r, dict) and self.owned(r.get("racer") if isinstance(r.get("racer"), str) else None):
                records.append({k: v for k, v in r.items() if k != "racer"})
        rec["probe_raw"] = {"names": [], "records": records}
        rec["probe_images"] = self._own_probe_images()
        rec["identity"] = {"normalized": False, "face": [], "body": []}
        rec["sweeps"] = []
        racers = src.get("clock_racers")
        if isinstance(racers, dict) and isinstance(racers.get(self.name), dict):
            rec["clock"] = racers[self.name]
        settings = self.settings_view()
        if settings:
            rec["config_all"] = settings["config"]
            rec["config"] = {k: settings["config"][k] for k in H.CONFIG_KEYS if k in settings["config"]}
        else:  # no settings of its own: only the race's run-wide scoring fields, so /compare/scale rescores it on the
            # race's own smoothing and body score (history.rescore reads them), never on defaults
            pcfg = src.get("config") if isinstance(src.get("config"), dict) else {}
            rec["config"] = {k: pcfg[k] for k in SCALE_FIELDS if k in pcfg}
        rec["step"] = self.own_step()  # its own, None when unknown (never the race's)
        rec["race_config"] = dict(self.info)
        return rec

    def _record_series(self, src: dict) -> dict:
        """The record's own series of this configuration (probes.racers[name]; the after-race "winner" series added
        for the joined winner). probe_series files the after-race probes under "winner", so a configuration NAMED
        winner can be read from there only when the record has no after-race probes."""
        racers = (src.get("probes") or {}).get("racers") if isinstance(src.get("probes"), dict) else None
        if not isinstance(racers, dict):
            return {"face": [], "body": [], "combined": []}
        raw = src.get("probe_raw") if isinstance(src.get("probe_raw"), dict) else {}
        after = any(isinstance(r, dict) and r.get("racer") == "" for r in raw.get("records") or [])
        parts = []
        if not (self.name == "winner" and after):
            parts.append(racers.get(self.name) or {})
        if self.facts.joined == self.name and after and "winner" not in self.facts.names:
            parts.append(racers.get("winner") or {})
        out = {}
        for k in ("face", "body", "combined", "face_clarity", "body_clarity"):
            pts = [p for s in parts for p in (s.get(k) or []) if isinstance(p, list) and len(p) == 2]
            if pts or k in ("face", "body", "combined"):  # (clarity series only when the run measured any)
                out[k] = sorted(pts, key=lambda p: p[0])
        area = {kind: sorted((p for part in parts if isinstance(part, dict)
                              for p in ((part.get("clarity_area") or {}).get(kind) or [])
                              if isinstance(p, list) and len(p) == 2), key=lambda p: p[0]) for kind in ("face", "body")}
        if any(area.values()):  # (clarity.series_of's clarity_area, per configuration)
            out["clarity_area"] = area
        return out


def resolve_subrun(resolver, run_id) -> RaceConfigRun | None:
    """The configuration a sub-run id names, or None (no such race or name; any odd data: none)."""
    got = split_sub(run_id)
    if got is None:
        return None
    parent_id, name = got
    try:
        parent = resolver.resolve(parent_id)
        if parent is None or getattr(parent, "subrun", False):
            return None
        facts = race_facts(parent)
        if facts is None or name not in facts.names:
            return None
        return RaceConfigRun(f"{parent_id}{SEP}{name}", parent, name, facts)
    except Exception:  # noqa: BLE001  (a record this code cannot read: no run, never a half view)
        return None


# ---------------------------------------------------------------- Fleet split races


def _split_of(rec: dict | None) -> tuple[str | None, str | None, list[str]]:
    if not isinstance(rec, dict):
        return None, None, []
    group = rec.get("fleet_group") if "fleet_group" in rec else rec.get("group")
    split = rec.get("fleet_split") if "fleet_split" in rec else rec.get("split")
    group = group if isinstance(group, str) and group else None
    sid = split.get("id") if isinstance(split, dict) and isinstance(split.get("id"), str) else None
    parts = [p for p in (split.get("parts") or []) if isinstance(p, str)] if isinstance(split, dict) \
        and isinstance(split.get("parts"), list) else []
    return group, sid, parts


def race_parts_answer(resolver, run: Run) -> dict | None:
    """GET /compare/race-parts?run=<id>: {"group", "split", "ids", "missing"}; None when the run is not a part of a
    Fleet split race. The parts are joined on the split's id (rulz_fleet's plan, kept on Fleet records and on records
    imported since 4.101.0); a Fleet record from before it (no split id) joins only the Fleet records of its group that
    have no split id either, and an imported record from before it is reached only through its Fleet record
    (source.key). A part not imported into Previous Runs is listed as missing ("not downloaded")."""
    fleet = None
    if resolver.fleet is not None:
        try:
            fleet = resolver.fleet()
        except Exception:  # noqa: BLE001
            fleet = None
    rec = run.record if isinstance(run.record, dict) else None
    fleet_rec = run.fleet_record() if hasattr(run, "fleet_record") else None
    if fleet_rec is None and rec is not None and fleet is not None:
        key = (rec.get("source") or {}).get("key") if isinstance(rec.get("source"), dict) else None
        if isinstance(key, str) and key:
            try:
                fleet_rec = fleet.load_run(key)
            except Exception:  # noqa: BLE001
                fleet_rec = None
    group, sid, parts = _split_of(rec)
    if group is None:
        group, sid, parts = _split_of(fleet_rec)
    if group is None:
        return None
    index = resolver.history_index()

    def same(g, s) -> bool:
        return g == group and s == sid

    by_key = {}
    for r in index.records:
        src = r.get("source") if isinstance(r.get("source"), dict) else {}
        if src.get("kind") == "vast" and isinstance(src.get("key"), str):
            by_key[src["key"]] = r
    found: dict[str, dict] = {}  # part job -> history record
    for r in index.records:
        g, s, p = _split_of(r)
        if same(g, s):
            found.setdefault(str(r.get("job") or ""), r)
            parts = parts or p
    fleet_jobs = []
    if fleet is not None:
        try:
            frs = fleet.runs(group=group)
        except Exception:  # noqa: BLE001
            frs = []
        for fr in frs:
            g, s, p = _split_of(fr)
            if not same(g, s):
                continue
            job = str(fr.get("job") or "")
            fleet_jobs.append(job)
            parts = parts or p
            if job not in found and fr.get("key") in by_key:
                found[job] = by_key[fr["key"]]
    order = list(dict.fromkeys([*parts, *fleet_jobs, *sorted(found)]))
    ids, missing = [], []
    for job in order:
        r = found.get(job)
        if r is None:
            missing.append({"part": job, "why": "not downloaded"})
            continue
        rid = f"history:{r['id']}"
        part = resolver.resolve(rid)
        facts = race_facts(part) if part is not None else None
        if facts is not None and len(facts.names) > 1:
            ids += [rid + SEP + n for n in facts.names]
        elif part is not None:
            ids.append(rid)
        else:
            missing.append({"part": job, "why": "not downloaded"})
    return {"group": group, "split": sid, "ids": ids, "missing": missing}
