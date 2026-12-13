"""Per-person likeness checks for LoRA Isolation with two or more people (personlikeness.py, the trainer's per-person
probe round): people, reference split, prompt derivation, the aggregate that follows the weakest person, records,
readers, scorer copies, resume, refusals and sample scoring. CPU only, no models."""
import copy
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history  # noqa: E402
from rulztrainer import isolation as ISO  # noqa: E402
from rulztrainer import likeness as L  # noqa: E402
from rulztrainer import personlikeness as PL  # noqa: E402
from rulztrainer import promptcheck as P  # noqa: E402
from rulztrainer.config import DATASET_KEYS, DatasetSpec, TrainConfig  # noqa: E402


# ---------------------------------------------------------------- fixtures


def _datasets(tmp_path, n_anna=3, n_gwelt=3, extra=()):
    """Two people's dataset folders with a few photos each: anna (zwx, a woman) and gwelt (a man)."""
    roots = {}
    for name, n in (("anna", n_anna), ("gwelt", n_gwelt), *extra):
        root = tmp_path / name
        root.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (64, 64), (10 * i, 90, 140)).save(root / f"{i}.png")
        roots[name] = root
    return roots


def _by_ds(roots, kinds=None, specs=None):
    """{root: (Subject, DatasetSpec)} as the trainer's LoRA Isolation keeps them."""
    caps = {"zwx": ["zwx, a woman at a cafe"], "gwelt": ["gwelt, a man in a coat"], "rexo": ["rexo, a dog"]}
    trig = {"anna": "zwx", "gwelt": "gwelt", "rexo": "rexo"}
    out = {}
    for name, root in roots.items():
        spec = (specs or {}).get(name) or DatasetSpec(str(root), trigger=trig.get(name, name))
        s = ISO.resolve_subject(str(root), spec.trigger, caps.get(spec.trigger, []), spec.subject_class,
                                (kinds or {}).get(name, "auto"))
        out[str(Path(root))] = (s, spec)
    return out


def _cfg(roots, **kw):
    base = dict(datasets=[{"path": str(r), "trigger": t} for r, t in ((roots["anna"], "zwx"), (roots["gwelt"], "gwelt"))],
                isolation=True, probe_every=50, face_refs=[str(roots["anna"]), str(roots["gwelt"])],
                probe_face_prompt="gweltman, a close-up", probe_body_prompt="")
    base.update(kw)
    return TrainConfig(**base)


def _rules(by_ds):
    return [r for s, _ in by_ds.values() for r in s.rules]


# ---------------------------------------------------------------- config


def test_config_field_and_dataset_prompts(tmp_path):
    cfg = TrainConfig()
    assert cfg.likeness_per_person == "auto"
    off = TrainConfig(**yaml.safe_load("likeness_per_person: off\n"))  # YAML reads a bare off as False
    assert off.likeness_per_person == "off"
    bad = TrainConfig(likeness_per_person="sometimes", dataset_dir=str(tmp_path))
    with pytest.raises(ValueError, match="likeness_per_person must be auto or off"):
        bad.validate()
    assert {"probe_face_prompt", "probe_body_prompt"} <= set(DATASET_KEYS)
    spec = TrainConfig(datasets=[{"path": str(tmp_path), "probe_face_prompt": "  zwx,  a headshot ",
                                  "probe_body_prompt": "zwx standing"}]).dataset_specs()[0]
    assert (spec.probe_face_prompt, spec.probe_body_prompt) == ("zwx, a headshot", "zwx standing")
    assert TrainConfig(datasets=[{"path": str(tmp_path)}]).dataset_specs()[0].probe_face_prompt == ""


# ---------------------------------------------------------------- who the people are


def test_people_are_distinct_fused_words_of_kind_person(tmp_path):
    roots = _datasets(tmp_path, extra=(("anna_body", 2), ("rexo", 2)))
    specs = {"anna_body": DatasetSpec(str(roots["anna_body"]), trigger="zwx", subject_class="young woman")}
    by_ds = _by_ds(roots, specs=specs)
    people = PL.group_people(by_ds)
    assert [p.key for p in people] == ["zwxwoman", "gweltman"]  # the dog is a thing: never checked
    anna = people[0]
    assert len(anna.roots) == 2 and anna.subject == "young woman"  # one person, two datasets
    assert people[1].subject == "a man"
    assert PL.person_key("gwelt-o man!") == "gweltoman"


def test_person_keys_that_collide_are_refused():
    a = SimpleNamespace(kind="person", fused="Gweltman", phrase="a man")
    b = SimpleNamespace(kind="person", fused="gwelt_man", phrase="a man")
    by_ds = {"x": (a, DatasetSpec("x")), "y": (b, DatasetSpec("y"))}
    with pytest.raises(ValueError, match="would share the file name"):
        PL.group_people(by_ds)


def test_mode_switches_on_only_with_isolation_two_people_and_probes(tmp_path):
    roots = _datasets(tmp_path)
    assert PL.mode_on(_cfg(roots), 2)
    assert not PL.mode_on(_cfg(roots), 1)
    assert not PL.mode_on(_cfg(roots, isolation=False), 2)
    assert not PL.mode_on(_cfg(roots, probe_every=0), 2)
    assert not PL.mode_on(_cfg(roots, face_refs=[], body_refs=[]), 2)
    assert not PL.mode_on(_cfg(roots, likeness_per_person="off"), 2)


def test_refusals_name_each_setting(tmp_path):
    roots = _datasets(tmp_path)
    assert PL.refusals(_cfg(roots)) == []
    cases = {"id_loss_weight": 0.1, "id_align": True, "reward_steps": 10, "selftrain": True, "soup_files": ["a"],
             "noise_files": ["a"], "block_audit_every": 2, "probe_async": True, "body_score": "anchored",
             "race": True}
    for key, value in cases.items():
        (msg,) = PL.refusals(_cfg(roots, **{key: value}))
        assert key in msg and "likeness_per_person off" in msg
    assert "race" in PL.refusals(_cfg(roots), race=True)[0]


# ---------------------------------------------------------------- references


def test_references_split_by_the_deepest_dataset_folder(tmp_path):
    roots = _datasets(tmp_path)
    inner = roots["anna"] / "style"
    inner.mkdir()
    Image.new("RGB", (8, 8)).save(inner / "s.png")
    owners = {str(roots["anna"]): "zwxwoman", str(roots["gwelt"]): "gweltman", str(inner): None}
    names = {"zwxwoman": "zwxwoman", "gweltman": "gweltman"}
    got = PL.split_refs([str(roots["anna"]), str(roots["gwelt"] / "1.png")], owners, "face", names)
    assert sorted(Path(p).name for p in got["zwxwoman"]) == ["0.png", "1.png", "2.png"]
    assert [Path(p).name for p in got["gweltman"]] == ["1.png"]
    with pytest.raises(ValueError, match="not a person"):
        PL.split_refs([str(inner / "s.png")], owners, "face", names)
    stray = tmp_path / "elsewhere.png"
    Image.new("RGB", (8, 8)).save(stray)
    with pytest.raises(ValueError, match=r"outside every dataset folder.*Untick it"):
        PL.split_refs([str(stray)], owners, "body", names)


def test_plan_gives_each_person_references_prompts_and_checks(tmp_path):
    roots = _datasets(tmp_path)
    by_ds = _by_ds(roots)
    cfg = _cfg(roots, probe_body_prompt="gwelt, a full-body photo", body_refs=[str(roots["anna"] / "0.png"), str(roots["gwelt"] / "0.png")],
               probe_checks=["full_walking", {"name": "cafe", "prompt": "gwelt at a cafe"}])
    rules = _rules(by_ds)
    cfg.probe_face_prompt = ISO.fuse(cfg.probe_face_prompt, rules)  # (as _isolation_prepare leaves them)
    cfg.probe_body_prompt = ISO.fuse(cfg.probe_body_prompt, rules)
    people = {p.key: p for p in PL.plan(cfg, by_ds, rules, cfg.probe_checks)}
    anna, gwelt = people["zwxwoman"], people["gweltman"]
    assert anna.face_prompt == "zwxwoman, a close-up" and gwelt.face_prompt == "gweltman, a close-up"
    assert anna.body_prompt == "zwxwoman, a full-body photo"  # the class follows the person
    assert "man" not in anna.face_prompt.replace("woman", "")
    assert len(anna.face_refs) == 3 and len(anna.body_refs) == 1 and len(gwelt.body_refs) == 1
    walk = {r["name"]: r["prompt"] for r in anna.checks}
    assert walk["full_walking"] == P.build("full_walking", "zwxwoman", "a woman")
    assert walk["cafe"] == "zwxwoman at a cafe"  # a prompt of one's own that names the other person: swapped
    assert {r["name"]: r["prompt"] for r in gwelt.checks}["cafe"] == "gweltman at a cafe"


def test_plan_start_errors(tmp_path):
    roots = _datasets(tmp_path)
    by_ds = _by_ds(roots)
    rules = _rules(by_ds)
    # a person without references
    with pytest.raises(ValueError, match=r"zwxwoman has no face reference and no body reference: tick"):
        PL.plan(_cfg(roots, face_refs=[str(roots["gwelt"])]), by_ds, rules, [])
    # the run's prompt names nobody and a person has no prompt of its own
    with pytest.raises(ValueError, match=r"names no person.*no face probe prompt of its own"):
        PL.plan(_cfg(roots, probe_face_prompt="a close-up of someone"), by_ds, rules, [])
    with pytest.raises(ValueError, match="names several people"):
        PL.plan(_cfg(roots, probe_face_prompt="zwxwoman and gweltman"), by_ds, rules, [])
    # ... unless every person has its own
    specs = {n: DatasetSpec(str(roots[n]), trigger=t, probe_face_prompt=f"{t}, a portrait")
             for n, t in (("anna", "zwx"), ("gwelt", "gwelt"))}
    own = _by_ds(roots, specs=specs)
    people = PL.plan(_cfg(roots, probe_face_prompt="a close-up of someone"), own, _rules(own), [])
    assert [p.face_prompt for p in people] == ["zwxwoman, a portrait", "gweltman, a portrait"]
    # two datasets of one person with different prompts
    clash = _datasets(tmp_path / "c", extra=(("anna2", 1),))
    specs = {"anna": DatasetSpec(str(clash["anna"]), trigger="zwx", probe_face_prompt="zwx one"),
             "anna2": DatasetSpec(str(clash["anna2"]), trigger="zwx", probe_face_prompt="zwx two")}
    bd = _by_ds(clash, specs=specs)
    with pytest.raises(ValueError, match="set different face probe prompts"):
        PL.plan(_cfg(clash), bd, _rules(bd), [])


# ---------------------------------------------------------------- the aggregate follows the weakest person


def _people(tmp_path, **kw):
    roots = _datasets(tmp_path)
    by_ds = _by_ds(roots)
    cfg = _cfg(roots, probe_ema=0.5, **kw)
    cfg.probe_face_prompt = ISO.fuse(cfg.probe_face_prompt, _rules(by_ds))
    return cfg, PL.plan(cfg, by_ds, _rules(by_ds), [])


def _scored(face, body=None, gold=None):
    seeds = {"face": [face], "body": [body] if body is not None else []}
    if gold is not None:
        seeds["gold"] = [gold]
    return face, body, ["x.png"], seeds


def test_the_aggregate_equals_the_weakest_person_round_after_round(tmp_path):
    cfg, people = _people(tmp_path, probe_body_prompt="gweltman full body", likeness_lr_control=True,
                          likeness_curriculum=True, face_gold_select=True)
    pl = PL.PersonLikeness(cfg, people, {"zwxwoman": {"face_ceiling": 70.0}, "gweltman": {"face_ceiling": 75.0}})
    assert pl.aggregate.cfg.likeness_normalize is False and pl.aggregate.cfg.probe_ema == 0.0
    a, g = pl.controllers["zwxwoman"], pl.controllers["gweltman"]
    assert a.cfg.likeness_patience == 0 and not a.cfg.likeness_lr_control and not a.cfg.likeness_curriculum
    assert a.cfg.probe_face_prompt == "zwxwoman, a close-up"
    rounds = [
        (0, {"zwxwoman": _scored(20.0, 80.0), "gweltman": _scored(22.0, None, gold=15.0)}),
        (50, {"zwxwoman": _scored(60.0, 85.0), "gweltman": _scored(30.0, None, gold=20.0)}),  # gwelt weakest
        (100, {"zwxwoman": _scored(None, 82.0), "gweltman": _scored(70.0, None, gold=60.0)}),  # anna: no face
        (150, {"zwxwoman": _scored(25.0, 81.0), "gweltman": _scored(72.0, None, gold=65.0)}),  # anna weakest
    ]
    seen = set()
    for step, scored in rounds:
        res = pl.update(step, scored, [f"step{step:06d}_x_face_0.png"])
        weak = res.records[res.weakest]
        others = [r.combined_ema for k, r in res.records.items() if k != res.weakest and r.combined_ema is not None]
        assert all(weak.combined_ema <= o for o in others)
        assert pl.aggregate.combined_ema == pytest.approx(weak.combined_ema)
        assert res.flat.combined_ema == pytest.approx(weak.combined_ema)
        assert pl.aggregate.has_gold == pl.controllers[res.weakest].has_gold  # gold follows the weakest
        assert res.flat.face_norm == weak.face_norm and res.flat.scale == weak.scale  # measured: the weakest's
        assert res.flat.best == pl.aggregate.best  # decisions: the aggregate's
        seen.add(res.weakest)
    assert seen == {"zwxwoman", "gweltman"}  # the weakest switched
    assert a.n_probes == g.n_probes == pl.aggregate.n_probes == 4


def test_the_aggregate_controller_shows_the_flat_rows_clarity_for_a_races_table(tmp_path):
    from rulztrainer import clarity as CL

    cfg, people = _people(tmp_path)
    pl = PL.PersonLikeness(cfg, people)

    def with_clarity(index):
        face, body, imgs, seeds = _scored(50.0, 80.0)
        m = {"index": index, "raw": 0.1, "contrast": 0.1, "area": 4096}
        return face, body, imgs, {**seeds, "clarity": {"face": [m], "body": []}}

    res = pl.update(100, {"zwxwoman": with_clarity(40.0), "gweltman": with_clarity(20.0)}, ["step000100_x_face_0.png"])
    assert res.flat.face_clarity == 30.0  # the mean over people
    last = pl.aggregate.last_clarity  # (what a race row's controller is: clarity.race_table reads it)
    assert last["step"] == 100 and last["face_clarity"] == 30.0 and last["body_clarity"] is None
    table = CL.race_table([SimpleNamespace(name="a", idx=0, state={"controller": pl.aggregate})])
    assert table["rows"] == {"a": {"face": 30.0, "body": None, "step": 100}}


def test_a_person_without_a_usable_score_stops_the_run_deciding(tmp_path):
    cfg, people = _people(tmp_path, likeness_patience=1, likeness_lr_control=True)
    pl = PL.PersonLikeness(cfg, people)
    # step 0: gweltman's renders all failed: no smoothed score yet, so the aggregate sits the round out
    res = pl.update(0, {"zwxwoman": _scored(20.0), "gweltman": _scored(None)}, [])
    assert res.missing == ["gweltman"] and res.actions == {} and pl.aggregate.n_probes == 0
    assert res.flat.best is None and res.flat.face == 20.0  # the measured fields: the scored person's
    res = pl.update(50, {"zwxwoman": _scored(30.0), "gweltman": _scored(25.0)}, [])
    assert res.missing == [] and pl.aggregate.n_probes == 1
    best, best_step, since, lr = pl.aggregate.best, pl.aggregate.best_step, pl.aggregate.since_improve,         pl.aggregate.lr_factor
    # step 100: gweltman has a smoothed score but nothing scored at this probe; zwxwoman alone would set a best
    res = pl.update(100, {"zwxwoman": _scored(90.0), "gweltman": _scored(None)}, [])
    assert res.missing == ["gweltman"] and res.actions == {}
    assert (pl.aggregate.best, pl.aggregate.best_step, pl.aggregate.since_improve, pl.aggregate.lr_factor) ==         (best, best_step, since, lr)
    assert (res.flat.best, res.flat.best_step, res.flat.since_improve, res.flat.best_held) == (best, best_step, since,
                                                                                            False)
    # a person not probed at all counts as missing too
    assert pl.update(150, {"zwxwoman": _scored(90.0)}, []).missing == ["gweltman"]
    assert PL.pick_weakest({"a": SimpleNamespace(combined_ema=None), "b": SimpleNamespace(combined_ema=4.0)},
                           ["a", "b"]) == "b"


def test_min_kept_holds_the_runs_best_when_any_person_is_under_it(tmp_path):
    cfg, people = _people(tmp_path, likeness_best_min_kept=0.5)
    pl = PL.PersonLikeness(cfg, people)
    pl.update(0, {"zwxwoman": _scored(20.0), "gweltman": _scored(20.0)}, [])
    pl.controllers["gweltman"].last_kept = 0.25  # its prompt check lost its frame
    pl.controllers["gweltman"].prompt_check = lambda step, seeds: {}  # (keeps last_kept as set)
    best0 = pl.aggregate.best
    res = pl.update(50, {"zwxwoman": _scored(60.0), "gweltman": _scored(60.0)}, [])
    assert res.flat.best_held and pl.aggregate.best == best0 and not res.actions.get("save_best")
    assert L.LikenessController(cfg).update(0, 20.0, None, [], None, hold=True)[0].best_held


def test_step_up_moves_every_person(tmp_path):
    cfg, people = _people(tmp_path, resolution_step_up=True, step_up_patience=1, resolutions=[0.25, 0.5])
    pl = PL.PersonLikeness(cfg, people)
    assert pl.aggregate.step_up and not pl.controllers["zwxwoman"].step_up
    stage = None
    for step in (0, 50, 100, 150):
        res = pl.update(step, {"zwxwoman": _scored(30.0), "gweltman": _scored(30.0)}, [])
        if "step_up" in res.actions:
            stage = res.actions["step_up"]
            pl.enter_stage(stage)
            break
    assert stage == 1 and all(c.stage == 1 for c in pl.controllers.values())


# ---------------------------------------------------------------- records and readers


def _round_rows(tmp_path):
    cfg, people = _people(tmp_path, probe_body_prompt="gweltman full body")
    pl = PL.PersonLikeness(cfg, people)
    rows = []
    for step, (fa, fg) in ((0, (20.0, 22.0)), (50, (50.0, 40.0)), (100, (65.0, 70.0))):
        imgs = [f"probes/step{step:06d}_{k}_face_0.png" for k in pl.order]
        res = pl.update(step, {"zwxwoman": _scored(fa, 82.0), "gweltman": _scored(fg, 83.0)}, imgs,
                        {"zwxwoman>gweltman": 18.0 + step / 10, "gweltman>zwxwoman": 15.0})
        rows.append(PL.merged_row(res.flat, res.records, res.weakest, res.bleed))
    return cfg, pl, rows


def test_a_merged_row_has_a_normal_rows_keys_and_people_weakest_bleed(tmp_path):
    cfg, pl, rows = _round_rows(tmp_path)
    normal = set(dataclasses.asdict(L.LikenessController(cfg).update(0, 20.0, 80.0)[0]))
    row = rows[-1]
    assert set(row) == normal | {"people", "weakest", "bleed"}
    assert set(row["people"]) == {"zwxwoman", "gweltman"} and all(set(r) == normal for r in row["people"].values())
    assert row["weakest"] in row["people"] and row["scale"] == row["people"][row["weakest"]]["scale"]
    for key in ("face_seeds", "face_norm_seeds", "combined_seeds"):
        assert row[key] == row["people"][row["weakest"]][key]
    assert row["bleed"]["zwxwoman>gweltman"] == {"raw": 28.0, "step0": 18.0}
    assert json.loads(json.dumps(row)) == row  # likeness.jsonl / status.json round-trip
    st = pl.state()
    assert st["weakest"] == row["weakest"] and set(st["people"]) == set(pl.order) and st["normalize"] is True
    assert st["best"] == pl.aggregate.best and st["part_best"] == {}
    PL.append_row(tmp_path, row)
    assert json.loads((tmp_path / "likeness.jsonl").read_text(encoding="utf-8")) == row


def test_readers_take_a_two_person_row_as_a_normal_one(tmp_path):
    from rulztrainer import likeness_export, runstats

    cfg, pl, rows = _round_rows(tmp_path / "a")
    job = tmp_path / "job"
    (job / "probes").mkdir(parents=True)
    for row in rows:
        PL.append_row(job, row)
    series = history.probe_series(rows)
    assert [p[0] for p in series["combined"]] == [0, 50, 100]
    raw = history.probe_raw({"probes": rows})
    assert [r["step"] for r in raw["records"]] == [0, 50, 100] and raw["records"][0]["scale"]
    pts, where = runstats.run_series({"config": {}}, job)
    assert where == "likeness" and [s for s, _ in pts] == [0, 50, 100]
    levels = likeness_export._reference_levels(rows, None)
    assert set(levels) == {"face", "body"}
    (job / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    likeness_export.build_workbook(job)  # the spreadsheet builds from the rows as they are
    # the probe images keep their person in the copies' names, with that person's scores
    for row in rows:
        for img in row["images"]:
            Image.new("RGB", (16, 16)).save(job / "probes" / Path(img).name)
    kept = history.keep_probe_images("run1", {"probes": rows}, root=tmp_path / "hist", base=job)
    assert {e["person"] for e in kept} == {"zwxwoman", "gweltman"}
    last = [e for e in kept if e["step"] == 100 and e["person"] == "gweltman"][0]
    assert last["file"] == "run1/step000100_gweltman_face_0.jpg"
    assert last["face"] == rows[-1]["people"]["gweltman"]["face_norm"]
    single = history._PROBE_IMAGE.search("step000100_face_1.png")
    assert single["person"] is None and single["kind"] == "face"


# ---------------------------------------------------------------- scorer copies


class _Faces:
    """facesim.FaceScorer.faces for a stub: one face per image, embedding by file name."""

    def __init__(self, embs):
        self.embs = embs

    def __call__(self, path):
        e = np.asarray(self.embs[Path(path).name], dtype=np.float32)
        return [SimpleNamespace(bbox=np.array([10.0, 10.0, 50.0, 50.0]), kps=None, det_score=0.9,
                                normed_embedding=e / np.linalg.norm(e))]


def test_face_scorer_copies_keep_the_run_scorer_and_the_run_scorer_refuses(tmp_path, monkeypatch):
    from rulztrainer import facesim

    for n in ("a1.png", "a2.png", "b1.png", "probe.png"):
        Image.new("RGB", (64, 64)).save(tmp_path / n)
    embs = {"a1.png": [1, 0, 0], "a2.png": [0.9, 0.1, 0], "b1.png": [0, 1, 0], "probe.png": [0.95, 0.05, 0]}
    base = facesim.FaceScorer.__new__(facesim.FaceScorer)
    base.progress, base.model_name, base.gold, base.gold_refs, base.gold_self_similarity = None, "buffalo_l", None, None, None
    base.refs, base.ref_kps, base.ref_cut, base.ref_self_similarity = [], [], [], None
    base.faces = _Faces(embs)
    base.set_references([str(tmp_path / n) for n in ("a1.png", "a2.png", "b1.png")])
    mixed = list(base.refs)
    a = PL.scorer_copy(base, [str(tmp_path / "a1.png"), str(tmp_path / "a2.png")])
    b = PL.scorer_copy(base, [str(tmp_path / "b1.png")])
    PL.guard_scorer(base, "face")
    assert base.refs == mixed and len(a.refs) == 2 and len(b.refs) == 1  # rebound, never shared
    assert a.faces is base.faces  # the model is shared
    assert a.score(tmp_path / "probe.png").percent > 90 and b.score(tmp_path / "probe.png").percent < 10
    with pytest.raises(RuntimeError, match="holds every person's references"):
        base.score(tmp_path / "probe.png")
    assert base.boxes(tmp_path / "probe.png")  # still the dataset's detector
    assert PL.ceilings_of(a, None)["face_ceiling"] == pytest.approx(a.ref_self_similarity * 100)


def test_body_scorer_copies_rebind_their_references(tmp_path):
    from rulztrainer import bodysim

    vec = {"r1": [1.0, 0.0], "r2": [0.0, 1.0]}
    base = bodysim.AppearanceScorer.with_embedder(lambda im: np.asarray(vec[im], dtype=np.float32),
                                                  lambda p: (Path(p).stem, 1.0))
    for n in ("r1", "r2"):
        Image.new("RGB", (8, 8)).save(tmp_path / f"{n}.png")
    base.set_references([str(tmp_path / "r1.png"), str(tmp_path / "r2.png")])
    one = PL.scorer_copy(base, [str(tmp_path / "r1.png")])
    assert len(base.refs) == 2 and len(one.refs) == 1 and base.refs is not one.refs
    PL.guard_scorer(base, "body")
    with pytest.raises(RuntimeError):
        base.score(tmp_path / "r1.png")
    assert one.score(tmp_path / "r1.png")[0] == pytest.approx(100.0)


# ---------------------------------------------------------------- resume


def test_resume_state_round_trips(tmp_path):
    cfg, pl, _ = _round_rows(tmp_path)
    saved = json.loads(json.dumps(pl.resume_state(), default=list))
    _, people = _people(tmp_path / "again")
    fresh = PL.PersonLikeness(cfg, people)
    assert fresh.load_resume_state(saved) == []
    for k in pl.order:
        assert fresh.controllers[k].best == pl.controllers[k].best
        assert fresh.controllers[k].combined_ema == pl.controllers[k].combined_ema
    assert fresh.bleed0 == pl.bleed0 and fresh.weakest == pl.weakest
    assert PL.PersonLikeness(cfg, people).load_resume_state({"people": {}}) == ["zwxwoman", "gweltman"]


def _plan_trainer(tmp_path, state=None, **kw):
    from rulztrainer.trainer import Trainer

    roots = _datasets(tmp_path)
    by_ds = _by_ds(roots)
    cfg = _cfg(roots, **kw)
    cfg.probe_face_prompt = ISO.fuse(cfg.probe_face_prompt, _rules(by_ds))
    tr = Trainer.__new__(Trainer)
    tr.isolation_sets, tr.isolation_rules, tr.person_plan = by_ds, _rules(by_ds), None
    if state is not None:
        cfg.resume_state = str(tmp_path / "state_000100")
        tr._resume_state_cache = ("key", state)
    tr.cfg = cfg
    return tr, cfg, roots


def test_a_resumed_run_keeps_the_mode_it_was_saved_with(tmp_path):
    tr, cfg, _ = _plan_trainer(tmp_path / "legacy", state={"step": 100, "controller": {"best": 1.0}})  # saved before per-person checks
    tr._plan_people(cfg, [])
    assert tr.person_plan is None
    tr, cfg, _ = _plan_trainer(tmp_path / "per", state={"step": 100, "likeness_mode": "per_person"})
    tr._plan_people(cfg, [])
    assert [p.key for p in tr.person_plan] == ["zwxwoman", "gweltman"]
    tr, cfg, _ = _plan_trainer(tmp_path / "off", state={"step": 100, "likeness_mode": "per_person"},
                               likeness_per_person="off")
    with pytest.raises(ValueError, match="saved with per-person likeness"):
        tr._plan_people(cfg, [])
    tr, cfg, _ = _plan_trainer(tmp_path / "ref", id_loss_weight=0.5)
    with pytest.raises(ValueError, match="id_loss_weight"):
        tr._plan_people(cfg, [])


# ---------------------------------------------------------------- the trainer's probe round


class _Status:
    def __init__(self):
        self.data = {"saved": []}

    def update(self, **kw):
        self.data.update(kw)


class _FakeFace:
    """A face scorer whose references belong to one dataset folder: a render of its person scores 70, of another 20."""
    gold = None
    model_name = "buffalo_l"
    owner = {"anna": "zwxwoman", "gwelt": "gweltman"}

    def __init__(self):
        self.refs, self.ref_self_similarity, self.calls = [], None, 0

    def set_references(self, paths):
        self.refs = [(str(p), None) for p in paths]
        self.who = self.owner.get(Path(paths[0]).parent.name, "") if paths else ""
        self.ref_self_similarity = 0.7

    def score(self, path, step=0, index=0, gold=False, qc=False):
        self.calls += 1
        from rulztrainer.facesim import FaceScore

        hit = self.who and f"_{self.who}_" in Path(path).name
        pct = 70.0 if hit else 20.0
        return FaceScore(step, str(path), index, 1, pct / 100, pct, None)

    def boxes(self, path):
        return []


def test_trainer_probe_round_end_to_end(tmp_path, caplog):
    caplog.set_level("INFO", logger="rulztrainer")
    tr, cfg, roots = _plan_trainer(tmp_path, probe_checks=[{"name": "cafe", "prompt": "gweltman at a cafe",
                                                            "expect": "none"}], probe_seeds=2, probe_floor_seeds=2)
    tr._plan_people(cfg, list(cfg.probe_checks))
    prompts = tr._person_probe_prompts()
    assert {"zwxwoman, a close-up", "gweltman, a close-up", "zwxwoman at a cafe", "gweltman at a cafe"} <= set(prompts)
    tr.status, tr.job_dir, tr.race, tr.remote, tr.batcher = _Status(), tmp_path / "job", None, None, None
    tr.status.data["samples"] = []
    (tr.job_dir / "probes").mkdir(parents=True)
    tr.face_scorer, tr.body_scorer = _FakeFace(), None
    tr.face_scorer.set_references(cfg.face_refs)
    tr._save_history = lambda *a, **k: None
    saved = []
    tr._save_likeness_best = lambda injected, step, name, meta: saved.append((name, meta)) or tr.job_dir / name
    agg = tr._make_person_likeness(tr.person_plan)
    assert agg is tr.person_likeness.aggregate
    tr.controller = agg
    with pytest.raises(RuntimeError):
        tr.face_scorer.score("x.png")
    for step in (0, 50):
        jobs = tr._probe_jobs(step)
        names = [j.out_path.name for j in jobs]
        assert f"step{step:06d}_zwxwoman_face_0.png" in names and f"step{step:06d}_gweltman_check-cafe_1.png" in names
        assert {j.person for j in jobs} == {"zwxwoman", "gweltman"}
        assert [j.prompt for j in jobs if j.person == "zwxwoman" and j.kind == "check:cafe"][0] == "zwxwoman at a cafe"
        images = []
        for j in jobs:
            Image.new("RGB", (16, 16)).save(j.out_path)
            images.append(str(j.out_path))
        face, body, seeds = tr._score_probe(jobs, images, step)
        assert face is None and set(seeds["people"]) == {"zwxwoman", "gweltman"}
        assert seeds["people"]["zwxwoman"][3]["face"] == [70.0, 70.0]
        assert seeds["bleed"] == {"zwxwoman>gweltman": 20.0, "gweltman>zwxwoman": 20.0}
        assert tr._probe_finish(step, face, body, images, seeds, "1s", None, None, None) is False
    rows = [json.loads(x) for x in (tr.job_dir / "likeness.jsonl").read_text(encoding="utf-8").splitlines()]
    assert caplog.text.count("Per-person likeness: 2 people") == 1  # the banner shows once
    assert len(rows) == 2 and rows[1]["weakest"] in ("zwxwoman", "gweltman")
    assert rows[0]["bleed"]["zwxwoman>gweltman"] == {"raw": 20.0, "step0": 20.0}
    assert len(rows[1]["images"]) == len(images)  # the flat row lists every render of the round
    # clarity (clarity.py): each person's record has its own numbers, the flat row the mean over people
    own = rows[1]["people"]["zwxwoman"]
    assert own["face_clarity"] == 0.0 and len(own["clarity_seeds"]["face"]) == 2  # (the test pictures are flat)
    assert rows[1]["face_clarity"] == 0.0 and len(rows[1]["clarity_seeds"]["face"]) == 4
    assert [n for n, _ in saved] == ["my_lora_best.safetensors", "my_lora_best_zwxwoman.safetensors",
                                    "my_lora_best_gweltman.safetensors"]  # step 0: everyone's first best
    assert saved[1][1]["likeness_person"] == "zwxwoman"
    st = tr.status.data["likeness"]
    assert set(st["people"]) == {"zwxwoman", "gweltman"} and tr.status.data["probes"][-1]["people"]
    assert set(tr.status.data["likeness_people"]) == {"zwxwoman", "gweltman"}
    # samples: scored against the person their prompt names, else unscored
    cfg.sample_prompts = ["zwxwoman at the beach", "zwxwoman and gweltman", "a cat"]
    paths = []
    for i in range(3):
        p = tr.job_dir / f"step000050_{i}.png"
        Image.new("RGB", (16, 16)).save(p)
        paths.append(str(p))
    tr._sample_finish(paths, 50)
    got = tr.status.data["face_scores"]
    assert [r["person"] for r in got] == ["zwxwoman", "", ""]
    assert got[0]["prompt_index"] == 0 and got[0]["percent"] == 20.0 and got[0]["face_norm"] is not None
    assert got[1]["percent"] is None and "several people" in got[1]["skipped"] and got[2]["prompt_index"] == 2
    # the state a training state keeps
    saved_state = tr.person_likeness.resume_state()
    assert set(saved_state["people"]) == {"zwxwoman", "gweltman"} and saved_state["bleed0"]


def test_a_single_person_isolation_run_keeps_the_old_check(tmp_path):
    from rulztrainer.trainer import Trainer

    roots = _datasets(tmp_path, extra=(("rexo", 2),))
    by_ds = _by_ds({"anna": roots["anna"], "rexo": roots["rexo"]})
    cfg = TrainConfig(datasets=[{"path": str(roots["anna"]), "trigger": "zwx"}, {"path": str(roots["rexo"]),
                                                                                  "trigger": "rexo"}],
                      isolation=True, probe_every=50, face_refs=[str(roots["anna"])], probe_face_prompt="zwxwoman")
    tr = Trainer.__new__(Trainer)
    tr.isolation_sets, tr.isolation_rules, tr.person_plan = by_ds, _rules(by_ds), None
    tr._plan_people(cfg, [])
    assert tr.person_plan is None and tr._person_probe_prompts() == []


# ---------------------------------------------------------------- review fixes


def test_a_dataset_prompt_must_name_its_own_person_alone(tmp_path):
    roots = _datasets(tmp_path)
    for prompt, what in (("gwelt, a portrait", "names gweltman, not zwxwoman alone"),
                         ("a portrait of someone", "names no person"),
                         ("zwx and gwelt together", "names several people")):
        specs = {"anna": DatasetSpec(str(roots["anna"]), trigger="zwx", probe_face_prompt=prompt)}
        bd = _by_ds(roots, specs=specs)
        with pytest.raises(ValueError, match=what):
            PL.plan(_cfg(roots), bd, _rules(bd), [])
    specs = {"anna": DatasetSpec(str(roots["anna"]), trigger="zwx", probe_face_prompt="zwx, a portrait")}
    bd = _by_ds(roots, specs=specs)
    assert PL.plan(_cfg(roots), bd, _rules(bd), [])[0].face_prompt == "zwxwoman, a portrait"


def test_a_preset_prompt_without_a_run_trigger_names_each_person(tmp_path):
    # the WebUI fills a preset in without a run trigger word as "the character, ..." (Isolation's triggers are per
    # dataset): that slot becomes each person's fused word instead of a "names no person" start error
    roots = _datasets(tmp_path)
    bd = _by_ds(roots)
    face = "the character, a close-up headshot of a person looking straight at the camera"
    body = "The Character, a full-body photo of a person walking"
    people = PL.plan(_cfg(roots, probe_face_prompt=face, probe_body_prompt=body), bd, _rules(bd), [])
    by = {p.fused: p for p in people}
    assert by["zwxwoman"].face_prompt == "zwxwoman, a close-up headshot of a person looking straight at the camera"
    assert by["gweltman"].face_prompt == "gweltman, a close-up headshot of a person looking straight at the camera"
    for p in people:
        assert "character" not in p.face_prompt.lower()
        assert p.body_prompt in ("", f"{p.fused}, a full-body photo of a person walking")
    # a prompt that names nobody and has no such slot is still a start error
    with pytest.raises(ValueError, match="names no person"):
        PL.plan(_cfg(roots, probe_face_prompt="a close-up headshot of a person"), bd, _rules(bd), [])


def test_key_collisions_are_checked_only_once_the_mode_is_on(tmp_path):
    from rulztrainer.trainer import Trainer

    roots = _datasets(tmp_path)
    a = SimpleNamespace(kind="person", fused="Gweltman", phrase="a man", rules=[])
    b = SimpleNamespace(kind="person", fused="gwelt_man", phrase="a man", rules=[])
    by_ds = {str(roots["anna"]): (a, DatasetSpec(str(roots["anna"]))),
             str(roots["gwelt"]): (b, DatasetSpec(str(roots["gwelt"])))}
    assert PL.count_people(by_ds) == 2
    for mode, state in (("off", None), ("auto", {"step": 100, "controller": {"best": 1.0}})):  # off, and a resumed single-check run
        tr = Trainer.__new__(Trainer)
        tr.isolation_sets, tr.isolation_rules, tr.person_plan = by_ds, [], None
        cfg = _cfg(roots, likeness_per_person=mode)
        if state is not None:
            cfg.resume_state = str(tmp_path / "state_000100")
            tr._resume_state_cache = ("key", state)
        tr._plan_people(cfg, [])
        assert tr.person_plan is None
    tr = Trainer.__new__(Trainer)
    tr.isolation_sets, tr.isolation_rules, tr.person_plan = by_ds, [], None
    with pytest.raises(ValueError, match="would share the file name"):
        tr._plan_people(_cfg(roots), [])


def test_a_person_without_its_own_gold_references_runs_without_gold(tmp_path):
    tr, cfg, roots = _plan_trainer(tmp_path, probe_seeds=1, probe_floor_seeds=1)
    tr._plan_people(cfg, [])
    tr.status, tr.job_dir, tr.race, tr.remote, tr.batcher = _Status(), tmp_path / "job", None, None, None
    (tr.job_dir / "probes").mkdir(parents=True)
    tr.face_scorer, tr.body_scorer = _FakeFace(), None
    tr.face_scorer.set_references(cfg.face_refs)
    gold_model = object()
    tr.face_scorer.gold = gold_model  # the shared gold model loaded, but no copy has gold references
    tr.controller = tr._make_person_likeness(tr.person_plan)
    assert tr.face_scorer.gold is gold_model  # the run's scorer keeps it
    assert all(f.gold is None for f, _ in tr.person_scorers.values())
    jobs = tr._probe_jobs(0)
    images = []
    for j in jobs:
        Image.new("RGB", (16, 16)).save(j.out_path)
        images.append(str(j.out_path))
    _, _, seeds = tr._score_probe(jobs, images, 0)
    assert all("gold" not in s for *_, s in seeds["people"].values())
    tr._save_history = lambda *a, **k: None
    tr._save_likeness_best = lambda injected, step, name, meta: tr.job_dir / name
    tr._probe_finish(0, None, None, images, seeds, "1s", None, None, None)
    for c in tr.person_likeness.controllers.values():
        assert not c.has_gold and not c.gold_select and c.combined_ema is not None


# ---------------------------------------------------------------- second review fixes


def test_keel_hears_nothing_on_a_round_the_aggregate_sat_out():
    from rulztrainer.trainer import Trainer

    heard = []
    opt = SimpleNamespace(on_probe=lambda score, band, ema, weights: heard.append(score))
    tr = Trainer.__new__(Trainer)
    tr.controller, tr.cfg, tr.ema, tr.dp = SimpleNamespace(combined_ema=40.0), TrainConfig(), None, None
    tr.person_likeness, tr.likeness_stale = object(), True
    tr._keel_probe(opt)
    assert heard == []
    tr.likeness_stale = False
    tr._keel_probe(opt)
    assert heard == [40.0]


def test_no_probe_prompt_for_a_kind_a_person_has_no_references_for(tmp_path):
    roots = _datasets(tmp_path)
    by_ds = _by_ds(roots)
    rules = _rules(by_ds)
    # a leftover body prompt that names nobody, and only gweltman has body references
    cfg = _cfg(roots, probe_body_prompt="a full-body photo of someone", body_refs=[])
    people = PL.plan(cfg, by_ds, rules, [])
    assert [p.body_prompt for p in people] == ["", ""]
    cfg = _cfg(roots, probe_body_prompt="gweltman, full body", body_refs=[str(roots["gwelt"] / "0.png")])
    people = {p.key: p for p in PL.plan(cfg, by_ds, rules, [])}
    assert people["zwxwoman"].body_prompt == "" and people["gweltman"].body_prompt == "gweltman, full body"
    # an own prompt is kept, and still checked, without references of that kind
    specs = {"anna": DatasetSpec(str(roots["anna"]), trigger="zwx", probe_body_prompt="zwx standing")}
    bd = _by_ds(roots, specs=specs)
    assert PL.plan(_cfg(roots), bd, _rules(bd), [])[0].body_prompt == "zwxwoman standing"
    specs = {"anna": DatasetSpec(str(roots["anna"]), trigger="zwx", probe_body_prompt="gwelt standing")}
    bd = _by_ds(roots, specs=specs)
    with pytest.raises(ValueError, match="not zwxwoman alone"):
        PL.plan(_cfg(roots), bd, _rules(bd), [])


def test_dataset_prompts_count_for_the_prompt_check_settings(tmp_path):
    roots = _datasets(tmp_path)
    datasets = [{"path": str(roots["anna"]), "trigger": "zwx", "probe_face_prompt": "zwx, a close-up headshot"},
                {"path": str(roots["gwelt"]), "trigger": "gwelt", "probe_face_prompt": "gwelt, a close-up headshot"}]
    cfg = _cfg(roots, datasets=datasets, probe_face_prompt="", likeness_best_min_kept=0.5)
    cfg.validate_prompt_check()  # the datasets' prompts give the check its frames
    plain = _cfg(roots, probe_face_prompt="", likeness_best_min_kept=0.5)
    with pytest.raises(ValueError, match="likeness_best_min_kept read the prompt check"):
        plain.validate_prompt_check()


def test_the_reference_split_follows_symlinked_folders(tmp_path):
    import os

    roots = _datasets(tmp_path)
    link = tmp_path / "workspace_anna"
    try:
        os.symlink(roots["anna"], link, target_is_directory=True)
    except (OSError, NotImplementedError):  # Windows without developer mode: a junction links a folder too
        import subprocess

        if os.name != "nt" or subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(roots["anna"])],
                                             capture_output=True).returncode != 0:
            pytest.skip("no folder links here")
    owners = {str(link): "zwxwoman", str(roots["gwelt"]): "gweltman"}
    got = PL.split_refs([str(roots["anna"] / "0.png")], owners, "face", {"zwxwoman": "zwxwoman"})
    assert list(got) == ["zwxwoman"]


def test_reward_probes_count_as_probes_and_are_refused(tmp_path):
    roots = _datasets(tmp_path)
    cfg = _cfg(roots, probe_every=0, reward_steps=10, reward_probe_every=5)
    assert PL.mode_on(cfg, 2)
    assert any("reward_steps" in m for m in PL.refusals(cfg))
    assert not PL.mode_on(_cfg(roots, probe_every=0, reward_steps=10, reward_probe_every=0), 2)


def test_person_keys_face_and_body_are_refused():
    for word in ("Face", "body"):
        s = SimpleNamespace(kind="person", fused=word, phrase="a person")
        other = SimpleNamespace(kind="person", fused="gweltman", phrase="a man")
        with pytest.raises(ValueError, match="would name its files like the run's"):
            PL.group_people({"x": (s, DatasetSpec("x")), "y": (other, DatasetSpec("y"))})


def test_a_state_without_a_likeness_controller_leaves_the_mode_undecided(tmp_path):
    for state, mode in (({"step": 1, "likeness_mode": "none"}, None), ({"step": 1}, None),
                        ({"step": 1, "controller": {"best": 1.0}}, "single"),
                        ({"step": 1, "likeness_mode": "single", "controller": {}}, "single"),
                        ({"step": 1, "likeness_mode": "per_person"}, "per_person")):
        tr, cfg, _ = _plan_trainer(tmp_path / str(len(list(tmp_path.iterdir()))), state=state)
        assert tr._resumed_likeness_mode(cfg) == mode
    tr, cfg, _ = _plan_trainer(tmp_path / "none", state={"step": 1, "likeness_mode": "none"})
    tr._plan_people(cfg, [])
    assert tr.person_plan is not None  # probes turned on after a run without them: per-person from here


def test_a_round_that_sits_out_keeps_its_own_step(tmp_path):
    cfg, people = _people(tmp_path)
    pl = PL.PersonLikeness(cfg, people)
    pl.update(0, {"zwxwoman": _scored(20.0), "gweltman": _scored(40.0)}, [])
    res = pl.update(50, {"zwxwoman": _scored(None), "gweltman": _scored(45.0)}, [])
    assert res.missing == ["zwxwoman"] and res.weakest == "zwxwoman" and res.flat.step == 50
