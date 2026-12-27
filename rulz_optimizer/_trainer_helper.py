"""Runs inside the RulZ AI Trainer's own Python (standard library plus the trainer's own modules).

    python _trainer_helper.py validate <trainer_root> <config.yaml>
    python _trainer_helper.py queue <trainer_root> <config.yaml> <label>
    python _trainer_helper.py comfy-target <trainer_root> <src.safetensors> <arch> <filename>
    python _trainer_helper.py comfy-copy <trainer_root> <src> <target> <new|replace|keep_both>
    python _trainer_helper.py history <trainer_root>
    python _trainer_helper.py datacheck-report <trainer_root> <folder>
    python _trainer_helper.py datacheck-run <trainer_root> <folder> [--resolutions 0.5,1.0]

Prints one line for the caller and exits 0 (fine) or 1 (refused). The trainer's code does every read and write, so the
formats stay owned by the trainer. `queue` prints one JSON object once the config is valid ({"ok", "job", "renamed_from",
"id", "message"}): a job name that is taken gets the trainer's next free one, as its own Add to queue does. The two
comfy-* commands print exactly one JSON object and never load a TrainConfig.
`history` prints exactly one JSON object too and only READS: the run history and the blind-compare votes, through
history.history_dir / list_runs / rescore and votes.load / latest_blind (nothing that imports, saves or labels runs),
plus the status.json of each run folder's newest record (its run id: the alias; every path tried is listed).
The two datacheck-* commands print one JSON object too (datacheck-run first prints PROGRESS <fraction> <text> lines):
the trainer's own dataset check of a folder (datacheck.load_report reads, datacheck.run_check runs it on the CPU).
"""
import contextlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

COMFY_MISSING = "Copy to ComfyUI needs RulZ AI Trainer 4.14.0 or newer."
COMFY_NO_FOLDER = ("No ComfyUI folder set. Set it once with Copy to ComfyUI in RulZ AI Trainer, or install ComfyUI "
                   "through the RulZ ComfyUI Launcher.")
HISTORY_MISSING = "Your runs need a newer RulZ AI Trainer."
DATACHECK_MISSING = "The dataset check needs RulZ AI Trainer 4.18.0 or newer."
# the training settings a run's recipe copies (keep equal to yourruns.COPYABLE; a test checks it)
COPYABLE = ('optimizer', 'learning_rate', 'lr_scheduler', 'lr_min_factor', 'warmup_steps', 'adam_beta2',
            'network_type', 'lora_rank', 'lora_alpha', 'lokr_factor', 'oft_block_size', 'boft_stages', 'dora',
            'lora_plus_ratio', 'automagic_lr_reset', 'automagic_lr_reset_to', 'lora_ema', 'max_grad_norm')
# seconds: a non-vast record gets its folder's status.json run id as its alias only when the folder's config.yaml (saved
# as a run starts) is this close to the record's start (keep equal to yourruns.FOLDER_MARK_WINDOW; a test checks it)
FOLDER_MARK_WINDOW = 15 * 60
# besides COPYABLE: what the subject and the scoring sub-group of a run are read from
SUBJECT_KEYS = ('trigger_word', 'face_model', 'body_score')
# the common likeness scale every run's best point is put on (likeness.py defaults; weights as the trainer's default)
COMMON_SPAN, COMMON_CURVE, COMMON_FACE_WEIGHT, COMMON_BODY_WEIGHT = 1.35, 1.5, 0.7, 0.3


def _launcher_config_path():
    # mirrors JobFiles.launcher_config_path in apps/RulzTrainer/webui.py (webui.py is too heavy to import)
    return Path(os.environ.get("APPDATA") or Path.home()) / "RulZ ComfyUI Launcher" / "config.json"


def _wsl_user(distro):
    # mirrors JobFiles.wsl_user in apps/RulzTrainer/webui.py
    try:
        proc = subprocess.run(["wsl", "-d", distro, "whoami"], capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    name = proc.stdout.decode("utf-8", errors="replace").strip() if proc.returncode == 0 else ""
    return name if re.fullmatch(r"[A-Za-z0-9._-]+", name) else None


def _emit(obj):
    print(json.dumps(obj))
    return 0 if obj.get("ok") else 1


def _comfy_module(root):
    sys.path.insert(0, str(root))
    try:
        from rulztrainer import comfycopy
    except Exception:  # noqa: BLE001
        return None
    return comfycopy


def _source_problem(src):
    p = Path(src)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        return "The checkpoint to copy must be an existing .safetensors file."
    return ""


def comfy_target(argv):
    root, src, arch, filename = Path(argv[2]), argv[3], argv[4], argv[5]
    cc = _comfy_module(root)
    if cc is None:
        return _emit({"ok": False, "message": COMFY_MISSING})
    problem = _source_problem(src)
    if problem:
        return _emit({"ok": False, "message": problem})
    try:
        settings = cc.load_settings(root / ".rulz_settings.json")
        folder, found_by = (settings.get("comfy_loras") or "").strip(), "trainer"
        if not folder:
            found = cc.detect(_launcher_config_path(), _wsl_user)
            folder, found_by = (found[0] if found else ""), "launcher"
        if not folder:
            return _emit({"ok": False, "message": COMFY_NO_FOLDER})
        target = cc.target_path(folder, arch, filename, settings.get("comfy_subfolders", True))
        if not target.exists():
            state = "new"
        else:
            state = "same" if cc.same_file(src, target) else "differs"
        return _emit({"ok": True, "state": state, "target": str(target), "folder": str(folder),
                      "found_by": found_by, "note": cc.family_note(arch) or ""})
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"{type(e).__name__}: {e}"})


def _place_no_clobber(tmp, final):
    """Move tmp to final, raising FileExistsError (and leaving tmp) when final exists. Windows' rename refuses an
    existing name; on POSIX rename would replace it, so a hard link (which refuses one) is used, with a checked rename
    only where the file system has no hard links."""
    if os.name == "nt":
        os.rename(tmp, final)
        return
    try:
        os.link(tmp, final)
    except FileExistsError:
        raise
    except OSError:
        if os.path.lexists(final):
            raise FileExistsError(str(final))
        os.rename(tmp, final)
        return
    os.unlink(tmp)


def comfy_copy(argv):
    root, src, target, how = Path(argv[2]), argv[3], argv[4], argv[5]
    cc = _comfy_module(root)
    if cc is None:
        return _emit({"ok": False, "message": COMFY_MISSING})
    problem = _source_problem(src)
    if problem:
        return _emit({"ok": False, "message": problem})
    if how not in ("new", "replace", "keep_both"):
        return _emit({"ok": False, "message": f"Unknown copy mode {how}."})
    try:
        if how == "replace":
            final = Path(target)
            return _emit({"ok": True, "result": cc.copy_lora(src, final, overwrite=True), "target": str(final)})
        final = Path(target)
        if final.exists() and cc.same_file(src, final):
            return _emit({"ok": True, "result": "same", "target": str(final)})
        # new / keep_both: copy to a file of our own, then put it in place in one step that refuses a name already
        # taken, so a file that appears meanwhile (another tab, the trainer's own copy) is never replaced
        tmp = final.with_name(f"{final.name}.{os.getpid()}.copying")
        try:
            cc.copy_lora(src, tmp, overwrite=True)
            for _ in range(20):
                if how == "keep_both":
                    final = cc.free_name(Path(target))
                try:
                    _place_no_clobber(tmp, final)
                    return _emit({"ok": True, "result": "copied", "target": str(final)})
                except FileExistsError:
                    if how != "keep_both":
                        if cc.same_file(src, final):
                            return _emit({"ok": True, "result": "same", "target": str(final)})
                        raise
            return _emit({"ok": False, "message": "Could not find a free file name."})
        finally:
            if tmp.exists():
                tmp.unlink()
    except FileExistsError:
        return _emit({"ok": False, "message": "A different file already has that name."})
    except OSError as e:
        return _emit({"ok": False, "message": f"Could not copy: {e}"})
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"{type(e).__name__}: {e}"})


def _last_part(path):
    """The folder name of a path written on Windows or POSIX (a vast.ai config has POSIX paths)."""
    parts = [p for p in re.split(r"[\\/]+", str(path or "").strip()) if p]
    return parts[-1] if parts else ""


def _dataset_names(cfg):
    names = []
    for entry in cfg.get("datasets") or []:
        path = entry.get("path") if isinstance(entry, dict) else entry
        name = _last_part(path) if isinstance(path, str) else ""
        if name and name not in names:
            names.append(name)
    if not names:
        for key in ("dataset_dir", "data_dir"):
            name = _last_part(cfg.get(key)) if isinstance(cfg.get(key), str) else ""
            if name:
                names.append(name)
                break
    return names


def _dataset_trigger(cfg):
    """The trigger word: trigger_word, else the first dataset entry's own trigger."""
    word = cfg.get("trigger_word")
    if isinstance(word, str) and word.strip():
        return word.strip()
    for entry in cfg.get("datasets") or []:
        if isinstance(entry, dict) and isinstance(entry.get("trigger"), str) and entry["trigger"].strip():
            return entry["trigger"].strip()
    return ""


def _best_point(history, record):
    """The max combined point {face, body, combined, step} on the common scale, unsmoothed; None when the record has no
    logged scale (rescore would put every probe at the bottom) or nothing to score."""
    rescore = getattr(history, "rescore", None)
    rows = (record.get("probe_raw") or {}).get("records") or []
    if rescore is None or not any(isinstance(r, dict) and r.get("scale") for r in rows):
        return None
    plain = dict(record)
    plain["config"] = {**(record.get("config") or {}), "probe_ema": 0.0}  # rescore reads its smoothing from here
    series = rescore(plain, COMMON_SPAN, COMMON_CURVE, COMMON_SPAN, COMMON_CURVE, COMMON_FACE_WEIGHT,
                     COMMON_BODY_WEIGHT) or {}
    combined = [(int(s), float(v)) for s, v in series.get("combined") or [] if v is not None]
    if not combined:
        return None
    step, value = max(combined, key=lambda p: (p[1], -p[0]))  # the earliest step of the highest value
    face = {int(s): float(v) for s, v in series.get("face") or [] if v is not None}
    body = {int(s): float(v) for s, v in series.get("body") or [] if v is not None}
    return {"face": face.get(step), "body": body.get(step), "combined": value, "step": step}


def _safe_best(history, record):
    try:
        return _best_point(history, record)
    except Exception:  # noqa: BLE001 - raw scores the trainer cannot rebuild: no best point, the run is still listed
        return None


def _probe_run(item):
    """The run id of a vote item that is a run's probe, else None (a Test LoRAs column, a broken item)."""
    if not isinstance(item, dict) or item.get("kind", "probe") != "probe":
        return None
    run = item.get("run")
    return str(run) if run not in (None, "") else None


def _votes_by_run(counting):
    """{run id: [{"opponent", "result"}]} from the counting votes; same-run pairs and test items are skipped. Both bad
    is "bad" for both sides (the trainer counts it as a loss for both)."""
    out = {}
    for v in counting:
        try:
            a, b, winner = _probe_run(v.get("a")), _probe_run(v.get("b")), v.get("winner")
            if not a or not b or a == b or winner not in ("a", "b", "tie", "bad"):
                continue
            if winner in ("tie", "bad"):
                ra = rb = "tie" if winner == "tie" else "bad"
            else:
                ra, rb = ("won", "lost") if winner == "a" else ("lost", "won")
            out.setdefault(a, []).append({"opponent": b, "result": ra})
            out.setdefault(b, []).append({"opponent": a, "result": rb})
        except Exception:  # noqa: BLE001 - a broken vote is skipped
            continue
    return out


def _folder_id(job_dir):
    """One name per run folder however its path was written (as marks.folder_key: resolved, letter case folded on
    Windows); "" without a folder."""
    text = str(job_dir or "").strip()
    if not text:
        return ""
    try:
        resolved = Path(text).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        resolved = Path(text)
    return os.path.normcase(str(resolved))


def _started(record):
    value = record.get("started")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float("-inf")


# The run id in the text of a status.json (inside a value its quotes would be escaped).
_RUN_ID = re.compile(r'"run_id":\s*("(?:[^"\\]|\\.)*")')


def _read_status_run_id(folder):
    """The run_id in <folder>/status.json, or None (missing, unreadable, none). Reads only."""
    try:
        text = (Path(folder) / "status.json").read_text(encoding="utf-8")
        found = _RUN_ID.findall(text)
        if len(found) == 1 and text.count('"run_id"') == 1 and text.rstrip().endswith("}"):
            status = {"run_id": json.loads(found[0])}  # the rest, up to 500 probes, need not be parsed for it
        else:
            status = json.loads(text)
    except (OSError, ValueError):
        return None
    rid = status.get("run_id") if isinstance(status, dict) else None
    return str(rid) if isinstance(rid, (str, int)) and not isinstance(rid, bool) and str(rid).strip() else None


def _abs_dir(job_dir, root=None):
    """A record's job_dir as an absolute path: a relative one is the trainer root's (root, else this process's cwd,
    which the caller sets to the root); "" stays ""."""
    text = str(job_dir or "").strip()
    if not text:
        return ""
    return os.path.abspath(os.path.join(str(root), text) if root is not None else text)


def _config_time(folder):
    """The mtime of <folder>/config.yaml (the trainer saves it as a run starts), or None. A stat only."""
    try:
        return float(os.stat(Path(folder) / "config.yaml").st_mtime)
    except (OSError, ValueError):
        return None


def _status_is_this_runs(record, folder):
    """Did the run of this record write the folder's status.json? A vast-... record's folder is its download folder
    (its config.yaml time is the download time): yes, as the newest record of the folder. Any other record: only when
    the folder's config.yaml time is within FOLDER_MARK_WINDOW of the record's start, else the status belongs to a
    later run in the same folder that has no record (yet)."""
    if str(record.get("id")).startswith("vast-"):
        return True
    started, saved = _started(record), _config_time(folder)
    return saved is not None and started != float("-inf") and abs(saved - started) <= FOLDER_MARK_WINDOW


def _folder_aliases(records, root=None):
    """({record id: alias}, [the status.json paths read]). A run folder's status.json names only the NEWEST run trained
    there (a pulled vast.ai run's: the instance's run id; an imported record's: the id the trainer gave the run, not
    the "-imported" one), so only the newest record (by started) of each folder gets that run id as its alias, when it
    is not already some record's own id and the status is that record's run's (_status_is_this_runs). A folder whose
    newest record is still running is not read (its status changes every few seconds and the running record is its own
    run id). Every path tried is listed, missing ones too, so the caller's cache notices a status that changes or
    appears. Reads only."""
    ids = {str(r.get("id")) for r in records if isinstance(r, dict) and r.get("id")}
    newest = {}
    for record in records:
        try:
            if not isinstance(record, dict) or not record.get("id") or not record.get("job_dir"):
                continue
            key = _folder_id(record["job_dir"])
            if key and (key not in newest or _started(record) > _started(newest[key])):
                newest[key] = record
        except Exception:  # noqa: BLE001 - a broken record gets no alias
            continue
    aliases, paths = {}, []
    for record in newest.values():
        if record.get("state") == "running":
            continue
        # absolute (a relative one is the trainer root's): the caller stats these paths itself
        folder = Path(_abs_dir(record["job_dir"], root))
        paths.append(str(folder / "status.json"))
        if not str(record["id"]).startswith("vast-"):
            paths.append(str(folder / "config.yaml"))  # the alias depends on its time (_status_is_this_runs)
        rid = _read_status_run_id(folder)
        if rid and rid != str(record["id"]) and rid not in ids and _status_is_this_runs(record, folder):
            aliases[str(record["id"])] = rid
    return aliases, sorted(paths)


# What the trainer's record files hold for its own pages and nothing here reads: most of a record's size.
UNREAD_KEYS = ('probe_images', 'sweeps', 'clock', 'clock_racers')
# all that is read from a record's whole config (_run_entry, _dataset_names, _dataset_trigger)
READ_CONFIG_KEYS = frozenset((*COPYABLE, *SUBJECT_KEYS, 'race', 'datasets', 'dataset_dir', 'data_dir'))


class _SlimJson:
    """Stands in for the json module inside the trainer's history module while it lists the runs: it keeps every parsed
    record until the last one is read (97 MB for 500 runs), so the parts of UNREAD_KEYS and the settings nothing here
    reads are dropped as each file is parsed. The files themselves are only read."""

    def __getattr__(self, name):
        return getattr(json, name)

    @staticmethod
    def loads(*args, **kwargs):
        record = json.loads(*args, **kwargs)
        if isinstance(record, dict):
            for key in UNREAD_KEYS:
                record.pop(key, None)
            if isinstance(record.get("config_all"), dict):
                record["config_all"] = {k: v for k, v in record["config_all"].items() if k in READ_CONFIG_KEYS}
        return record


def _list_runs(history, folder):
    """history.list_runs(folder) without what this helper never reads (_SlimJson)."""
    real = getattr(history, "json", None)
    if real is not json:  # another trainer that parses its files in another way: as it is
        return history.list_runs(folder)
    history.json = _SlimJson()
    try:
        return history.list_runs(folder)
    finally:
        history.json = real


def _dataset_triggers(config):
    """Each dataset's own trigger word ('' for none), [] when no dataset has one."""
    entries = config.get("datasets")
    entries = [d for d in entries if isinstance(d, dict)] if isinstance(entries, list) else []
    triggers = [d["trigger"] if isinstance(d.get("trigger"), str) else "" for d in entries]
    return triggers if any(triggers) else []


def _run_entry(history, record, votes_of, aliases=None, root=None):
    full = record.get("config_all")
    subset = record.get("config") or {}
    full = full if isinstance(full, dict) and full else None
    # the recipe keys only from the whole config: the kept subset of an old record lacks lora_alpha, warmup_steps and
    # the trigger, so a recipe from it would be partial
    config = {k: full[k] for k in (*COPYABLE, *SUBJECT_KEYS) if full is not None and k in full}
    for key in ("face_model", "body_score"):
        if key not in config and key in subset:
            config[key] = subset[key]
    raw = record.get("probe_raw")
    race_names = raw.get("names") if isinstance(raw, dict) else None
    race = bool(subset.get("race") or (full or {}).get("race") or race_names)
    rid = str(record["id"])
    # job_dir absolute (a relative one resolved against the trainer root), so marks.folder_key matches the run folder
    entry = {"id": rid, "job": str(record.get("job") or ""), "job_dir": _abs_dir(record.get("job_dir"), root),
             "arch": str(record.get("arch") or ""), "state": str(record.get("state") or ""),
             "started": record.get("started"), "step": record.get("step"), "total": record.get("total"),
             "race": race, "config": config, "trigger": _dataset_trigger(full or {}),
             "datasets": _dataset_names(full or {}), "triggers": _dataset_triggers(full or {}),
             "best": None if race else _safe_best(history, record),
             "votes": votes_of.get(rid, [])}
    alias = (aliases or {}).get(rid)
    if alias:
        entry["alias"] = alias
    return entry


def history_runs(argv):
    """`history <trainer_root>`: the user's runs and the counting blind votes, as one JSON object. Read-only."""
    sys.dont_write_bytecode = True  # leave nothing behind in the trainer's folders
    root = Path(argv[2])
    sys.path.insert(0, str(root))
    try:
        from rulztrainer import history
    except Exception:  # noqa: BLE001
        return _emit({"ok": False, "message": HISTORY_MISSING})
    if not callable(getattr(history, "list_runs", None)) or not callable(getattr(history, "history_dir", None)):
        return _emit({"ok": False, "message": HISTORY_MISSING})
    try:
        from rulztrainer import votes as votes_mod
    except Exception:  # noqa: BLE001 - votes exist since RulZ AI Trainer 4.17.0
        votes_mod = None
    try:
        folder = history.history_dir()
        missing_root = getattr(history, "missing_root", None)  # a moved history folder whose drive is not connected
        missing = missing_root() if callable(missing_root) else None
        if missing:
            return _emit({"ok": False, "message": f"The trainer's run history folder was not found: {missing} "
                                                  "(is its drive connected?)."})
        records = _list_runs(history, folder)
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"Could not read your runs: {type(e).__name__}: {e}"})
    counting = []
    if votes_mod is not None:
        try:
            counting = votes_mod.latest_blind(votes_mod.load(folder))
        except Exception:  # noqa: BLE001 - unreadable votes: none
            counting = []
    votes_of = _votes_by_run(counting)
    try:
        aliases, status_files = _folder_aliases(records, root)
    except Exception:  # noqa: BLE001 - no aliases rather than no runs
        aliases, status_files = {}, []
    runs = []
    for record in records:
        try:
            runs.append(_run_entry(history, record, votes_of, aliases, root))
        except Exception:  # noqa: BLE001 - a broken record is skipped
            continue
    storage_file = ""
    try:
        from rulztrainer import storage

        storage_file = str(storage.settings_path())
    except Exception:  # noqa: BLE001
        pass
    return _emit({"ok": True, "history_dir": str(folder), "storage_file": storage_file,
                  "votes": votes_mod is not None, "runs": runs, "status_files": status_files})


def _datacheck_module(root):
    """(rulztrainer.datacheck, "") or (None, the message to give). An old trainer has no datacheck module."""
    sys.dont_write_bytecode = True  # leave nothing behind in the trainer's folders
    sys.path.insert(0, str(root))
    try:
        datacheck = importlib.import_module("rulztrainer.datacheck")
    except ModuleNotFoundError as e:
        if str(e.name or "").startswith("rulztrainer"):
            return None, DATACHECK_MISSING
        return None, f"The dataset check could not be loaded: {type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001
        return None, f"The dataset check could not be loaded: {type(e).__name__}: {e}"
    return datacheck, ""


def _trim_report(report):
    """What the Optimizer shows of the trainer's check report: counts, framing counts, a faces summary (counts, face
    size shares, pose), the trainer's own warnings, whether the photos changed since. No file names."""
    faces = report.get("faces") or {}
    framing = report.get("framing") or {}

    def count(key):
        value = faces.get(key)
        return len(value) if isinstance(value, (list, tuple)) else 0

    return {"version": report.get("version"), "created": report.get("created"), "count": int(report.get("count") or 0),
            "stale": bool(report.get("stale")),
            "faces": {"available": bool(faces.get("available", True)), "no_face": count("no_face"),
                      "ambiguous": count("ambiguous"), "too_small": count("too_small"), "cut_off": count("cut_off"),
                      "size_share": faces.get("size_share") or {}, "pose": faces.get("pose") or {}},
            "framing": {k: int(framing.get(k) or 0) for k in ("headshot", "upper", "full", "unknown")},
            "warnings": [str(w) for w in report.get("warnings") or []],
            "unavailable": [str(w) for w in report.get("unavailable") or []],
            "unreadable": len(report.get("unreadable") or [])}


def _folder_problem(folder):
    return "" if Path(folder).is_dir() else f"{folder} is not a folder."


def datacheck_report(argv):
    """`datacheck-report <trainer_root> <folder>`: the trainer's saved dataset check of a folder (datacheck.load_report,
    which only reads), trimmed; {"ok": true, "report": null} when the folder has none."""
    root, folder = Path(argv[2]), argv[3]
    datacheck, problem = _datacheck_module(root)
    if datacheck is None:
        return _emit({"ok": False, "message": problem})
    problem = _folder_problem(folder)
    if problem:
        return _emit({"ok": False, "message": problem})
    try:
        report = datacheck.load_report(folder, exclude_dirs=None)
        return _emit({"ok": True, "report": _trim_report(report) if report else None})
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"{type(e).__name__}: {e}"})


def _parse_resolutions(text):
    """Megapixels from "0.5,1.0"; None for an empty text; ValueError for anything but positive finite numbers."""
    values = [float(part) for part in str(text or "").split(",") if part.strip()]
    if any(not (v > 0 and v < 1000) for v in values):  # NaN fails both
        raise ValueError("Resolutions are megapixels above 0.")
    return values or None


def datacheck_run(argv):
    """`datacheck-run <trainer_root> <folder> [--resolutions 0.5,1.0]`: runs the trainer's own dataset check as its
    Dataset page does (datacheck.run_check on the CPU, models in the trainer's models folder, no control folder to leave
    out), prints `PROGRESS <fraction> <text>` lines as it goes, then one JSON object with the trimmed saved report."""
    root, folder = Path(argv[2]), argv[3]
    datacheck, problem = _datacheck_module(root)
    if datacheck is None:
        return _emit({"ok": False, "message": problem})
    problem = _folder_problem(folder)
    if problem:
        return _emit({"ok": False, "message": problem})
    resolutions = None
    try:
        if len(argv) > 4:
            if len(argv) != 6 or argv[4] != "--resolutions":
                return _emit({"ok": False, "message": "Unknown arguments."})
            resolutions = _parse_resolutions(argv[5])
    except ValueError as e:
        return _emit({"ok": False, "message": str(e)})
    folder = os.path.abspath(folder)
    os.chdir(root)  # models_dir "models" is the trainer root's, as on the trainer's Dataset page

    def progress(fraction, text):
        print(f"PROGRESS {float(fraction):.4f} {' '.join(str(text).split())}", flush=True)

    try:
        datacheck.run_check(folder, exclude_dirs=None, resolutions=resolutions, progress=progress, device="cpu",
                            models_dir="models", cancel=None)
        report = datacheck.load_report(folder, exclude_dirs=None)
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"The dataset check failed: {type(e).__name__}: {e}"})
    if not report:
        return _emit({"ok": False, "message": "The dataset check ran but its report could not be read back."})
    return _emit({"ok": True, "report": _trim_report(report)})


def _running_job(root):
    """The folder name of the run the trainer's WebUI has going now (<root>/.webui_job.json), else "". It counts only
    while its pid is alive with that start time; without psutil that cannot be told and the name counts."""
    try:
        data = json.loads((root / ".webui_job.json").read_text(encoding="utf-8"))
        name = Path(str(data["job_dir"])).name
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    try:
        import psutil
    except ImportError:
        return name
    try:
        alive = abs(psutil.Process(int(data["pid"])).create_time() - float(data["create_time"])) <= 1.0
    except Exception:  # noqa: BLE001 - no such process, or no usable pid / start time
        return ""
    return name if alive else ""


def _has_run_files(folder):
    """Does a job folder hold LoRAs or training states? (For a trainer without settle_job_name.)"""
    try:
        return any(p.name.startswith("state_") if p.is_dir() else p.name.lower().endswith(".safetensors")
                   for p in folder.iterdir())
    except OSError:
        return False


def _settle_name(root, cfg, taken):
    """Give cfg a job name a queued run may use. ((old name, why) or None, the refusal or "")."""
    try:
        runplan = importlib.import_module("rulztrainer.runplan")
    except Exception:  # noqa: BLE001
        runplan = None
    name = cfg.job_name
    if callable(getattr(runplan, "settle_job_name", None)):
        renamed = runplan.settle_job_name(cfg, taken, taken)
        if runplan.name_in(cfg.job_name, taken):  # only a run that carries on its own training state keeps its name
            return None, (f"Not queued: '{cfg.job_name}' is already running or queued, and this run carries on its "
                          "training state. Queue it after that run is done.")
        return renamed, ""
    output = root / str(getattr(cfg, "output_dir", "") or "output")
    folder, resume = output / str(name), str(getattr(cfg, "resume_state", "") or "")
    if os.path.normcase(str(name)) in {os.path.normcase(n) for n in taken}:
        return None, f"Not queued: '{name}' is already running or queued. Pick another job name."
    if callable(getattr(runplan, "job_name_taken", None)):  # its own rule for a folder with an earlier run's output
        used = runplan.job_name_taken(name, output, resume, taken) is not None
    else:  # a run may carry on from a state in its own folder
        used = bool(name) and _has_run_files(folder) and not (resume and folder.resolve() in (root / resume).resolve().parents)
    if used:
        return None, f"Not queued: '{name}' already has an earlier run's files. Pick another job name."
    return None, ""


def queue_run(root, cfg, label):
    """Add the run to the trainer's queue under a name that will not stop it (see _settle_name)."""
    from rulztrainer.train_queue import TrainQueue

    os.chdir(root)  # the config's output_dir is relative to the trainer
    path = root / "output" / "_queue.json"
    queue = TrainQueue(path)
    # the queue's own lock: no other add, and no start of a waiting run, between reading the names and adding
    with getattr(queue, "lock", None) or contextlib.nullcontext():
        snapshot = getattr(queue, "snapshot", None)
        taken = {str(e.get("job") or "") for e in snapshot()["waiting"]} if callable(snapshot) else set()
        taken.add(_running_job(root))
        taken.discard("")
        renamed, refusal = _settle_name(root, cfg, taken)
        if refusal:
            return _emit({"ok": False, "message": refusal})
        entry = queue.add(cfg.to_dict(), label)
    message = f"Queued {entry['job']} (id {entry['id']}) in {path}"
    if renamed:
        message += f"\nIt is named '{entry['job']}' because '{renamed[0]}' {renamed[1]}."
    return _emit({"ok": True, "job": entry["job"], "renamed_from": renamed[0] if renamed else None,
                  "id": entry["id"], "message": message})


def main(argv):
    if len(argv) >= 4 and argv[1] == "datacheck-report":
        return datacheck_report(argv)
    if len(argv) >= 4 and argv[1] == "datacheck-run":
        return datacheck_run(argv)
    if argv[1:2] in (["datacheck-report"], ["datacheck-run"]):
        return _emit({"ok": False, "message": "Missing arguments."})
    if len(argv) >= 3 and argv[1] == "history":
        return history_runs(argv)
    if argv[1:2] == ["history"]:
        return _emit({"ok": False, "message": "Missing arguments."})
    if len(argv) >= 6 and argv[1] == "comfy-target":
        return comfy_target(argv)
    if len(argv) >= 6 and argv[1] == "comfy-copy":
        return comfy_copy(argv)
    if argv[1] in ("comfy-target", "comfy-copy"):
        return _emit({"ok": False, "message": "Missing arguments."})
    command, root, cfg_path = argv[1], Path(argv[2]), argv[3]

    def refuse(message):  # to a queue call as JSON: the app then knows that nothing was queued
        if command == "queue":
            return _emit({"ok": False, "message": message})
        print(message)
        return 1
    sys.path.insert(0, str(root))
    try:
        from rulztrainer.config import TrainConfig
    except Exception as e:  # noqa: BLE001
        return refuse(f"Could not import the trainer from {root}: {type(e).__name__}: {e}")
    try:
        cfg = TrainConfig.load(cfg_path)
        cfg.validate()
    except Exception as e:  # noqa: BLE001
        return refuse(f"{type(e).__name__}: {e}")
    if command == "validate":
        print(f"Valid: {cfg.job_name or '(no job name)'} on {getattr(cfg, 'model_arch', '?')}")
        return 0
    if command == "queue":
        try:
            return queue_run(root.resolve(), cfg, argv[4] if len(argv) > 4 else "")
        except Exception as e:  # noqa: BLE001
            return _emit({"ok": False, "message": f"Not queued: {type(e).__name__}: {e}"})
    print(f"Unknown command {command}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
