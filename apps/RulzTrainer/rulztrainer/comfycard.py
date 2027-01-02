"""The info card beside a LoRA copied to ComfyUI: <name>.rulz.json (trigger word, strength, steps, CFG, turbo and
companion LoRAs) and <name>.preview.png, and the Test LoRAs picks the strength comes from.

A pick is remembered under the tested file's SHA-256 (output/_tests/picks.json), so a card never gives a strength to
a file that was not the one tested. The card holds no path, prompt, dataset or score. Only files this app made are
overwritten, and write_card never raises: a card that cannot be written never fails the copy. (comfycopy.py stays
standard library only; this module reads configs and pictures.)"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

from . import __version__, ckptnames, isolation, loratest, testmeasures
from .train_queue import read_for_write

log = logging.getLogger("rulztrainer")

MADE_BY = "RulZ AI Trainer"
CARD_VERSION = 1
CARD_SUFFIX = ".rulz.json"
PREVIEW_SUFFIX = ".preview.png"
PICKS = "picks.json"
PICKS_KEPT = 5000
NOT_TESTED = "not tested"
TEST_PICK = "test pick"
CARD_MAX = 1 << 20  # bytes: a .rulz.json larger than this is not one of ours
_SHA = re.compile(r"^[0-9a-f]{64}$")
_picks_lock = threading.Lock()


class PickError(ValueError):
    """Why a pick was not remembered, in a sentence for the page."""


def _number(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e9 else None


def _basename(value) -> str:
    """The last part of a path or repo id: a card names files and models, never a folder."""
    return re.split(r"[\\/]", str(value or "").strip().rstrip("\\/"))[-1]


def _lora_name(value) -> str:
    """A sampling LoRA as the card names it: the file name, and for the Lightning pairs (all of them are called
    high_noise_model / low_noise_model) their release folder too, which is no folder of this PC."""
    from .config import WAN22_LIGHTNING

    short = "/".join(re.split(r"[\\/]", str(value or "").strip().rstrip("\\/"))[-2:])
    return short if any(short in pair.values() for pair in WAN22_LIGHTNING.values()) else _basename(value)


def _read_json(path: Path, limit: int = 16 << 20):
    try:
        if path.stat().st_size > limit:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


@contextlib.contextmanager
def _temp(path: Path):
    """A temporary name beside `path`, removed unless it was moved into place."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        yield tmp
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _load_config(path):
    """A run's settings (lenient: an older run's file too), None when they cannot be read."""
    try:
        from .config import TrainConfig

        return TrainConfig.load_report(path)[0]
    except Exception:  # noqa: BLE001
        return None


def _turbo_files(cfg) -> tuple[str, str]:
    """turbo_lora and turbo_lora_2 as the run attached them, "auto" resolved by comfy_files' own rules."""
    from .comfy_files import auto_turbo, auto_turbo_2
    from .config import WAN22_14B_FAMILIES

    experts = cfg.arch_name() in WAN22_14B_FAMILIES  # (turbo_lora_2 is the second expert's: no other family reads it)
    out = []
    for value, auto in ((cfg.turbo_lora, auto_turbo), (cfg.turbo_lora_2 if experts else "", auto_turbo_2)):
        if value == "auto":
            found = auto(cfg)
            value = found[1] if found else ""
        out.append(value or "")
    return out[0], out[1]


def lightning_pair(cfg) -> bool:
    """A Wan 2.2 A14B run with its Lightning pair attached: the trainer renders it at the pair's own steps and CFG,
    whatever sample_steps and sample_cfg say."""
    from .config import WAN22_14B_FAMILIES

    return cfg.arch_name() in WAN22_14B_FAMILIES and all(_turbo_files(cfg))


def sampling(cfg) -> dict:
    """How the run sampled, as ComfyUI needs it: steps, cfg, the sampling-only LoRAs by name, and a sentence when the
    steps and CFG belong to another or a distilled model. No turbo LoRA is named for a model that is already
    distilled, set to "auto" or to a file."""
    from .config import ARCH_TURBO

    out: dict = {"steps": cfg.sample_steps, "cfg": cfg.sample_cfg}
    if lightning_pair(cfg):
        turbo = ARCH_TURBO[cfg.arch_name()]
        out = {"steps": turbo["steps"], "cfg": turbo["cfg"]}
    for key, value in zip(("turbo_lora", "turbo_lora_2"), _turbo_files(cfg), strict=True):
        if _basename(value):
            out[key] = _lora_name(value)
    if "turbo_lora" in out and cfg.turbo_lora_strength != 1.0:
        out["turbo_strength"] = cfg.turbo_lora_strength
    if cfg.sample_lora and cfg.sample_lora != "auto":
        out["sample_lora"] = _lora_name(cfg.sample_lora)
    elif cfg.sample_lora == "auto" and cfg.samples_on_base_model():
        from .config import auto_sample_lora

        found = auto_sample_lora(cfg.arch_name(), cfg.preview_recipe)
        if found:
            out["sample_lora"] = _basename(found["file"])
    if "sample_lora" in out and cfg.sample_lora_strength != 1.0:
        out["sample_lora_strength"] = cfg.sample_lora_strength
    distilled = cfg.samples_on_distilled_model()
    if distilled:  # a turbo LoRA on top would distil it twice (the trainer only warns about one set by hand)
        for key in ("turbo_lora", "turbo_lora_2", "turbo_strength"):
            out.pop(key, None)
    if cfg.sample_model_path:
        out["sampling_note"] = (f"Steps and CFG are for the sampling model {_basename(cfg.sample_model_path)}" +
                                (", a distilled model: use it without a turbo LoRA." if distilled else "."))
    elif distilled:
        out["sampling_note"] = "Steps and CFG belong to this distilled model: it needs no turbo LoRA."
    return out


# ---------------------------------------------------------------- picks


def picks_path(tests_root) -> Path | None:
    return None if tests_root is None else Path(tests_root) / PICKS


def _picks(path: Path) -> dict:
    """The saved picks; {} without the file or with a broken one. OSError when it is there and cannot be read, so a
    passing failure never replaces it with an empty one."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _sha_of_contestant(results, cid: str) -> str | None:
    for c in (results.get("contestants") if isinstance(results, dict) else None) or []:
        if isinstance(c, dict) and c.get("id") == cid and c.get("kind", "file") == "file":
            sha = c.get("sha256")
            return sha if isinstance(sha, str) and _SHA.match(sha) else None
    return None


def remember_pick(test_dir, cid: str, strength: float, *, tests_root, base, where: str = "pc", file=None) -> float:
    """Remember that the LoRA of column (cid, strength) was picked: under the SHA-256 the test took of it. The test's
    files are read through the routes' checks (an instance's test is its data). file, when given, is the LoRA on disk:
    it must still be that file. tests_root: this PC's tests folder (the picks are kept there, an instance test's too);
    base: the folder a spec's relative paths are from. where: "pc" or the instance id. PickError says why not.
    Returns the strength."""
    from .app import testroutes as TR

    test_dir = Path(test_dir)
    raw_spec, raw_results = TR._read(test_dir / "spec.json"), TR._read(test_dir / "results.json")
    if raw_spec is None or raw_results is None:
        raise PickError("This test has no results to pick from.")
    spec = TR.clean_spec(raw_spec)
    results = TR.clean_results(raw_results, spec)
    want = _number(strength)
    if want is None or testmeasures.is_base(want):
        raise PickError("Strength 0 is the model without the LoRA, so it cannot be picked.")
    key = TR.skey(want)
    col = next((c for c in results["columns"] if c["contestant"] == cid and TR.skey(c["strength"]) == key), None)
    if col is None:
        raise PickError("The test has no pictures of that LoRA at that strength.")
    sha = _sha_of_contestant(raw_results, cid)
    if sha is None:
        raise PickError("The test did not record which file it used.")
    if file is not None:
        try:
            same = loratest.sha256_of(Path(file)) == sha
        except OSError:
            raise PickError("The LoRA file could not be read.") from None
        if not same:
            raise PickError("The file has changed since the test, so its strength is not remembered.")
    cells = [c for c in results["cells"] if c["contestant"] == cid and TR.skey(c["strength"]) == key]
    best = max(cells, key=lambda c: -1.0 if c["combined"] is None else c["combined"], default=None)
    entry = {"strength": col["strength"], "companions": [{"name": c["name"], "strength": c["strength"]}
                                                          for c in results["companions"]],
             "folder": str(test_dir.resolve()), "contestant": cid, "preview": best["image"] if best else None,
             "test_id": test_dir.name, "at": time.time()}
    render = {k: v for k, v in results["render"].items() if k in ("steps", "cfg") and v is not None}
    cfg = None
    if where == "pc":
        # the test rendered every column with the first contestant's sample settings: steps, CFG and turbo LoRA
        # are taken together from there
        first = (raw_spec.get("contestants") or [{}])[0]
        path = first.get("config") if isinstance(first, dict) else None
        cfg = _load_config(Path(base) / path) if isinstance(path, str) and path else None
    if cfg is not None:
        how = sampling(cfg)
        if not lightning_pair(cfg):  # (the test's record holds sample_steps there, not what the pair rendered at)
            how.update(render)
        entry["sampling"] = how
    else:  # an instance's configs are not on this PC: the test's own steps and CFG, the LoRAs of the picked run
        entry["render"] = render
    store = picks_path(tests_root)
    try:
        with _picks_lock:
            data = read_for_write(store)[0]  # (a damaged file is kept under another name, never written over)
            data.pop(sha, None)
            data[sha] = entry
            for old in list(data)[:-PICKS_KEPT]:
                del data[old]
            store.parent.mkdir(parents=True, exist_ok=True)
            with _temp(store) as tmp:
                tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
                os.replace(tmp, store)
    except OSError as e:
        raise PickError(f"The pick could not be saved: {e}") from e
    return col["strength"]


def _pick_for(store: Path | None, shas: list[str]) -> tuple[str, dict] | None:
    """(sha, the newest usable pick) of the files (an expert pair has two)."""
    if store is None:
        return None
    try:
        data = _picks(store)
    except OSError:
        return None
    found = []
    for sha in shas:
        entry = data.get(sha)
        s = _number(entry.get("strength")) if isinstance(entry, dict) else None
        lo, hi = loratest.STRENGTH_RANGE
        if s is not None and lo <= s <= hi and not testmeasures.is_base(s):
            found.append((_number(entry.get("at")) or 0.0, sha, entry))
    if not found:
        return None
    _, sha, entry = max(found, key=lambda f: f[0])
    return sha, entry


def _pick_preview(sha: str, pick: dict) -> Path | None:
    """The picked column's best picture, while its test still holds the pictures of that very file."""
    folder, rel = pick.get("folder"), pick.get("preview")
    if not isinstance(folder, str) or not isinstance(rel, str) or not rel:
        return None
    if _sha_of_contestant(_read_json(Path(folder) / "results.json"), pick.get("contestant")) != sha:
        return None  # the test is gone, or was rendered again from another file
    try:
        path = (Path(folder) / rel).resolve()
        if not path.is_relative_to(Path(folder).resolve()) or not path.is_file():
            return None
    except (OSError, ValueError):
        return None
    return path


def _probe_preview(source: Path, job_dir: Path, cfg) -> Path | None:
    """A likeness probe picture of this file's own step (modelcard's rules: never a per-person one). A race's folder
    holds every configuration's pictures: only the ones of the configuration the file is of."""
    try:
        from . import modelcard

        step = modelcard.scored_step(source, modelcard.read_header(source))
        keep = None
        if cfg is not None and cfg.race:
            from .app import subruns

            names = [str(r.get("name") or "") for r in cfg.race_configs or [] if isinstance(r, dict)]
            owner = subruns.adapter_owner(source.name, cfg.job_name, names)
            if owner is None:
                return None
            keep = lambda p: subruns.image_owner(p, names) == owner  # noqa: E731
        pictures = modelcard.sample_images(job_dir, step, keep)["step"] if step is not None else []
    except Exception:  # noqa: BLE001  (not a LoRA header, no pictures)
        return None
    return Path(pictures[0]) if pictures else None


# ---------------------------------------------------------------- the card


def card_stem(targets: list[Path]) -> str:
    """The name the card goes by: the copy's own stem (Keep both: its number too), a pair's shared stem."""
    stems = [Path(t).stem for t in targets]
    if len(stems) > 1:
        shared = {ckptnames.split_expert(s)[0] for s in stems}
        if len(shared) == 1:
            return shared.pop()
    return stems[0]


def _old_card(path: Path) -> dict | None:
    """The card already there: None without a file, {} for a file this app did not make."""
    if not os.path.lexists(path):
        return None
    data = _read_json(path, CARD_MAX) if path.is_file() else None
    return data if isinstance(data, dict) and data.get("made_by") == MADE_BY else {}


def _preview_sha(card: dict | None) -> str | None:
    preview = (card or {}).get("preview")
    return preview.get("sha256") if isinstance(preview, dict) else None


def write_card(sources, targets, picks: Path | None) -> dict:
    """Write or refresh the card beside the copied files. sources: the run's own files (their folder holds config.yaml
    and probes/), targets: the copies, in the same order. picks: picks_path() of the tests folder. Answers {written,
    note}; never raises."""
    try:
        return _write_card([Path(s) for s in sources], [Path(t) for t in targets], picks)
    except Exception as e:  # noqa: BLE001  (the copy is done: a card never fails it)
        log.warning("Info card not written: %s", e)
        return {"written": False, "note": f"The info card could not be written: {e}"}


def stale_note(targets) -> str:
    """With the card switched off: a sentence when a card of ours there names other contents than a copied file (it is
    left as it is: switched off, nothing is written or removed)."""
    try:
        targets = [Path(t) for t in targets]
        path = targets[0].with_name(card_stem(targets) + CARD_SUFFIX)
        old = _old_card(path)
        if not old:
            return ""
        listed = {f.get("sha256") for f in old.get("files") or [] if isinstance(f, dict)}
        if all(loratest.sha256_of(t) in listed for t in targets):
            return ""
        return (f"{path.name} there describes an earlier file. The info card is switched off, so it was not updated.")
    except Exception:  # noqa: BLE001
        return ""


def _write_card(sources: list[Path], targets: list[Path], picks: Path | None) -> dict:
    stem, folder = card_stem(targets), targets[0].parent
    card_path, pic_path = folder / (stem + CARD_SUFFIX), folder / (stem + PREVIEW_SUFFIX)
    old = _old_card(card_path)
    if old == {}:
        return {"written": False,
                "note": f"{card_path.name} was not made by this app, so no info card was written."}
    shas = [loratest.sha256_of(t) for t in targets]
    job_dir = sources[0].parent
    cfg = _load_config(job_dir / "config.yaml")
    said: list[str] = []  # for the page
    notes: list[str] = []  # for the card
    found = _pick_for(picks, shas)
    sha, pick = found if found else (None, None)

    card: dict = {"version": CARD_VERSION, "made_by": MADE_BY, "trainer_version": __version__,
                  "files": [{"name": t.name, "sha256": h} for t, h in zip(targets, shas, strict=True)]}
    how = None
    if cfg is not None:
        card["family"] = cfg.arch_name()
        how = sampling(cfg)
        words, why = isolation.prompt_triggers(cfg)
        if why:
            notes.append(why)
            said.append(why)
        elif len(words) == 1:
            card["trigger"] = words[0]
        elif words:
            card["triggers"] = words
            notes.append("This LoRA has several subjects: prompt with the trigger word of the one you want.")
    else:
        said.append("The run's settings could not be read, so the trigger word, steps and CFG are left out.")
    if pick is not None:
        card["strength"], card["strength_source"] = float(pick["strength"]), TEST_PICK
        if isinstance(pick.get("sampling"), dict):  # as the picked pictures were rendered
            how = {k: v for k, v in pick["sampling"].items()
                   if k in ("steps", "cfg", "turbo_strength", "sample_lora_strength") and _number(v) is not None}
            how.update({k: _lora_name(v) if k != "sampling_note" else str(v) for k, v in pick["sampling"].items()
                        if k in ("turbo_lora", "turbo_lora_2", "sample_lora", "sampling_note") and isinstance(v, str)})
    else:
        card["strength"], card["strength_source"] = 1.0, NOT_TESTED
        levels = cfg.sample_levels() if cfg is not None else ()
        if levels:  # (the run's samples only: a LoRA test renders at the model's own schedule)
            from .samplesigmas import shown

            how["steps"] = len(levels) - 1
            notes.append(f"The run's samples used the noise levels {shown(levels)} (sample_sigmas): in ComfyUI, type "
                         "them into a ManualSigmas node.")
    how = dict(how or {})
    render = (pick or {}).get("render")
    if isinstance(render, dict) and not (cfg is not None and lightning_pair(cfg)):
        got = {k: render[k] for k in ("steps", "cfg") if _number(render.get(k)) is not None}
        if any(how.get(k) != v for k, v in got.items()):
            how.update(got)
            notes.append("Steps and CFG are the test's, which come from its first LoRA's run: check which turbo or "
                         "sample LoRA goes with them.")
    note = how.pop("sampling_note", None)
    if note:
        notes.append(note)
    card.update(how)
    card["companions"] = [{"name": _basename(c.get("name")), "strength": _number(c.get("strength"))}
                          for c in (pick or {}).get("companions") or [] if isinstance(c, dict)]
    if notes:
        card["notes"] = notes

    picture = (_pick_preview(sha, pick) if pick is not None else None) or _probe_preview(sources[0], job_dir, cfg)
    there = os.path.lexists(pic_path)
    held = loratest.sha256_of(pic_path) if there and pic_path.is_file() else None
    ours = held is not None and held == _preview_sha(old)
    with _temp(pic_path) as pic_tmp, _temp(card_path) as card_tmp:
        new_sha = None
        if picture is not None:
            try:
                from . import modelcard

                modelcard.write_clean_image(picture, pic_tmp)  # (the pixels only: no prompt or other text)
                new_sha = loratest.sha256_of(pic_tmp)
            except Exception as e:  # noqa: BLE001  (a picture that cannot be read: the card goes without)
                log.warning("Info card preview not made: %s", e)
        if there and not ours and held != new_sha:
            said.append(f"{pic_path.name} was not made by this app, so it was left as it is.")
            new_sha = None
        elif new_sha is None and ours:
            if {f.get("sha256") for f in old.get("files") or [] if isinstance(f, dict)} == set(shas):
                card["preview"] = old["preview"]  # the same LoRA: its picture stays
        if new_sha is not None:
            card["preview"] = {"name": pic_path.name, "sha256": new_sha}
        card_tmp.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if new_sha is not None:
            os.replace(pic_tmp, pic_path)
        os.replace(card_tmp, card_path)
    if ours and "preview" not in card:
        with contextlib.suppress(OSError):
            pic_path.unlink()  # our own picture of an earlier file
    strength = (f"strength {card['strength']:.2f}, from your Test LoRAs pick" if pick is not None
                else "strength 1.0, not tested")
    return {"written": True, "note": " ".join([f"Info card written beside it: {strength}."] + said)}
