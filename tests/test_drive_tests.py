"""Test images on a rented instance with a LoRA that is kept in Google Drive (docs/drive-to-rentals-contract.md, section
8, last point). First the trial: which recorded settings loratest.validate passes, and which of them name what a render
needs. Then the pick on the page, the job that fetches the files before test-start, and Pick from the results. The LoRA
is a made-up file of a few bytes, the instance, Google and the run records are fakes; no model, no GPU, no network."""
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import rulz_agent  # noqa: E402
import rulz_drive  # noqa: E402
import rulz_files  # noqa: E402
import webui  # noqa: E402
from test_drive_fetch import GOOD  # noqa: E402
from test_drive_google import drive, google, only_this_pc, put_file  # noqa: E402, F401
from test_test_routes import fake_tester, get, isolated_home, make_world, no_tmp, post, start  # noqa: E402, F401
from test_vast_files import FakeRemote, subprocess_result  # noqa: E402

from rulztrainer import config as C  # noqa: E402
from rulztrainer import drivelib, savemeta  # noqa: E402
from rulztrainer import loratest as T  # noqa: E402
from rulztrainer.app import testroutes  # noqa: E402
from rulztrainer.archs import get_arch  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

FACE = "datasets/anna/refs/1.png"


def train_config(**over) -> TrainConfig:
    """A finished run's settings as its config.yaml has them, with everything that names a file or a folder."""
    return TrainConfig(**{"model_path": "krea/Krea-2-Raw", "model_arch": "krea2", "model_source": "hf",
                          "job_name": "anna", "dataset_dir": "datasets/anna", "face_refs": [FACE],
                          "output_dir": "output",
                          "trigger_word": "anna", **over})


def lora_bytes(tmp_path, cfg: TrainConfig | None, seed=0, **meta) -> Path:
    """A tiny LoRA file with the metadata that trainer._save_meta writes (none for cfg None)."""
    path = tmp_path / f"made-{seed}.safetensors"
    gen = torch.Generator().manual_seed(seed)
    tensors = {"diffusion_model.layers.0.attn.q.lora_down.weight": torch.randn(2, 4, generator=gen),
               "diffusion_model.layers.0.attn.q.lora_up.weight": torch.randn(4, 2, generator=gen)}
    if cfg is not None:
        meta = {"ss_base_model": savemeta.base_model_name(cfg),
                "rulztrainer_config": json.dumps(savemeta.public_config(cfg)), **meta}
    save_file(tensors, str(path), metadata=meta or None)
    return path


def on_instance(root: Path, settings: dict, lora: Path, name="anna.safetensors") -> dict:
    """The install folder of an instance with the LoRA and its settings beside it; the spec of a test of it."""
    folder = root / "models" / "sent" / "0123456789ab"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(lora.read_bytes())
    (folder / "anna.yaml").write_bytes(T.settings_file(settings))
    return {"version": 1, "test_id": "t20261226-120000-ab12", "name": "Anna", "prompts": ["a face"], "seeds": [1],
            "strengths": [1.0], "devices": ["cuda:0"], "contestants": [
                {"id": "c1", "label": "anna", "lora": f"models/sent/0123456789ab/{name}",
                 "config": "models/sent/0123456789ab/anna.yaml", "run_id": None}]}


def rendered_with(plan) -> TrainConfig:
    """The settings the tester's runner makes of a plan's config."""
    return TrainConfig.from_dict(T.trainer_cfg_dict(plan.files[0]["cfg"]))


# ---------------------------------------------------------------- the trial: do recorded settings render?


def test_a_file_s_own_settings_as_they_are_pass_the_check_and_name_the_wrong_model(tmp_path):
    """Why they are not used as they are: nothing refuses them, and the test would render on the default base model."""
    path = lora_bytes(tmp_path, train_config())
    raw = T.recorded_settings(path)["config"]
    assert not {"model_path", "dataset_dir", "face_refs", "trigger_word", "sample_model_path"} & set(raw)
    plan = T.validate(on_instance(tmp_path, raw, path), base=tmp_path)
    assert rendered_with(plan).model_path == TrainConfig.model_path != "krea/Krea-2-Raw"


def test_a_file_s_settings_with_the_base_model_put_back_render(tmp_path):
    cfg = train_config(sample_steps=9, sample_cfg=1.0, lora_rank=7)
    path = lora_bytes(tmp_path, cfg)
    found = T.moved_settings(T.recorded_settings(path), "anna.safetensors")
    assert found.from_file and found.needs == () and found.wants == ()
    settings, note = T.settings_there(found, set())
    assert "no likeness" in note
    tc = rendered_with(T.validate(on_instance(tmp_path, settings, path), base=tmp_path))
    assert (tc.model_path, tc.model_arch, tc.sample_steps, tc.sample_cfg, tc.lora_rank) == (
        "krea/Krea-2-Raw", "krea2", 9, 1.0, 7)
    assert get_arch(tc).name == "krea2" and tc.turbo_lora == cfg.turbo_lora
    from rulztrainer.dataset import text_cache_path

    text = text_cache_path(get_arch(tc).sampling_text_cfg(tc), "a face")
    assert text.as_posix().startswith(T.MOVED_TEXT_CACHE)  # (not in a dataset folder, which would be made there)


@pytest.mark.parametrize("cache_dir, dataset, made", [("output/_test_text", False, True), ("", True, True),
                                                      ("", False, False)])
def test_the_prompts_of_a_test_are_cached_where_nothing_was_cached_before(tmp_path, monkeypatch, cache_dir, dataset,
                                                                          made):
    """The first test of a LoRA of Google Drive on a fresh machine: the folder of its text cache is not there yet, and
    the encoded prompts could not be saved. A run's own dataset folder that is gone is not made again for them."""
    from rulztrainer import dataset as D

    monkeypatch.chdir(tmp_path)
    if dataset:
        (tmp_path / "datasets" / "anna").mkdir(parents=True)
    arch = type(get_arch(train_config()))
    monkeypatch.setattr(arch, "resolve_for_config", lambda self, cfg: "models/x")
    monkeypatch.setattr(arch, "get_text_encoder", lambda self, cfg, folder: (torch.nn.Identity(), None))
    monkeypatch.setattr(arch, "encode_prompts", lambda self, te, tok, texts, n, images=None: [torch.ones(2, 3)
                                                                                              for _ in texts])
    cfg = {**train_config().to_dict(), "cache_dir": cache_dir, "dataset_dir": "datasets/anna", "datasets": []}
    if not made:
        with pytest.raises(Exception):  # noqa: B017  (as before: the writer's own error)
            T.prepare_prompts(cfg, ["a face"], "cpu")
        assert not (tmp_path / "datasets").exists()
        return
    T.prepare_prompts(cfg, ["a face"], "cpu")
    tc = TrainConfig.from_dict({**T.trainer_cfg_dict(cfg), "device": "cpu"})
    assert D.text_cache_path(get_arch(tc).sampling_text_cfg(tc), "a face").is_file()


def test_a_file_that_names_its_downloaded_model_file_gets_that_model(tmp_path, monkeypatch):
    """The usual run (model_source files): the trainer had put the downloaded file's path in, the file has its name."""
    cfg = train_config(model_source="files", transformer_file="models/dm/krea2_raw_int8_convrot.safetensors",
                       turbo_lora="models/loras/turbo.safetensors")
    monkeypatch.chdir(tmp_path)  # (the install folder: the metadata leaves out a path that is there)
    (tmp_path / "models" / "loras").mkdir(parents=True)
    (tmp_path / "models" / "loras" / "turbo.safetensors").write_bytes(b"x")
    recorded = T.recorded_settings(lora_bytes(tmp_path, cfg))
    assert recorded["base_model"] == "krea2_raw_int8_convrot.safetensors" and "turbo_lora" not in recorded["config"]
    found = T.moved_settings(recorded, "anna.safetensors")
    settings, _ = T.settings_there(found, set())
    tc = rendered_with(T.validate(on_instance(tmp_path, settings, lora_bytes(tmp_path, cfg)), base=tmp_path))
    assert (tc.model_source, tc.model_path, tc.transformer_file, tc.turbo_lora) == (
        "files", "krea/Krea-2-Raw", TrainConfig.transformer_file, TrainConfig.turbo_lora)


@pytest.mark.parametrize("kind", ["file", "run"])
def test_the_model_files_and_the_turbo_lora_are_fetched_as_the_trainer_does(tmp_path, monkeypatch, kind):
    """The usual run left its files to a download (transformer_file "", turbo_lora "auto"), and a fresh rental has
    none. As they are, the renderer would take the whole repo and no turbo LoRA, at 12 steps without guidance."""
    from rulztrainer import downloads
    from rulztrainer.moss import loading

    monkeypatch.setattr(loading, "resolve_model_dir", lambda path, models: f"whole repo {path}")
    monkeypatch.setattr(downloads, "ensure_hf_file", lambda repo, file, *a, **k: f"cache/{file}")
    cfg = TrainConfig(model_path="krea/Krea-2-Raw", model_arch="krea2")
    assert (cfg.model_source, cfg.transformer_file, cfg.turbo_lora, cfg.sample_cfg) == ("files", "", "auto", 1.0)
    whose = {"config": cfg.to_dict(), "job": "anna"}
    if kind == "file":
        cfg.transformer_file = "models/krea2_raw_int8_convrot.safetensors"
        whose = about(cfg, tmp_path)
    settings, _ = T.settings_there(T.moved_settings(whose, "anna.safetensors"), set())
    plain = TrainConfig.from_dict(T.trainer_cfg_dict(settings))
    assert get_arch(plain).resolve_for_config(plain) == "whole repo krea/Krea-2-Raw" and plain.turbo_lora == "auto"
    got = TrainConfig.from_dict(T.trainer_cfg_dict(T.with_downloads(settings, lambda *a: None)))
    assert got.transformer_file == "cache/diffusion_models/krea2_raw_int8_convrot.safetensors"
    assert got.turbo_lora == "cache/loras/krea2_turbo_lora_rank_64_bf16.safetensors"
    assert get_arch(got).resolve_for_config(got) is None  # (every part is a file: no repo)
    assert got.training_adapter == plain.training_adapter  # (off in every picture: not fetched for a test)


def test_a_run_s_config_that_names_no_model_had_the_default_one_and_a_file_s_is_refused():
    found = T.moved_settings({"config": {"lora_rank": 4}, "job": "anna"}, "anna.safetensors")
    assert T.trainer_cfg_dict(found.cfg).get("model_path") is None and not found.from_file
    with pytest.raises(T.SpecError, match="which base model"):  # (recorded without its base_model)
        T.moved_settings({"config": {"lora_rank": 4}}, "anna.safetensors")


def test_a_run_s_settings_render_where_its_photos_and_datasets_are_gone(tmp_path):
    path = lora_bytes(tmp_path, None)
    found = T.moved_settings({"config": train_config().to_dict(), "job": "anna"}, "anna.safetensors")
    assert not found.from_file and found.needs == () and set(found.wants) == {FACE, "datasets/anna"}
    settings, note = T.settings_there(found, set())
    assert settings["face_refs"] == [] and settings["dataset_dir"] == "" and "likeness" in note
    tc = rendered_with(T.validate(on_instance(tmp_path, settings, path), base=tmp_path))
    assert tc.model_path == "krea/Krea-2-Raw"
    settings, note = T.settings_there(found, {FACE, "datasets/anna"})
    assert settings["face_refs"] == [FACE] and settings["dataset_dir"] == "datasets/anna" and note == ""


@pytest.mark.parametrize("model", sorted(C.COMFY_DIFFUSION_FILES))
def test_a_single_file_download_is_its_model_again(model):
    """Every official single file, by the name that ss_base_model keeps of it: its own model, or refused. Never
    another model."""
    family = C.family_named_in(model)
    pattern, spelled = C.COMFY_DIFFUSION_FILES[model], C.COMFY_QUANT_NAMES.get(family, {})
    files = ([f for _, f in pattern.values()] if isinstance(pattern, dict) else
             [pattern.format(quant=spelled.get(q, q), expert="high") for q in C.COMFY_DIFFUSION_QUANTS.get(family, ())])
    got = {T.official_model(f.rsplit("/", 1)[-1], family) for f in files}
    same = {m for m, p in C.COMFY_DIFFUSION_FILES.items() if p == pattern}  # (a gated repo and its mirror)
    assert files and got <= (set() if family in C.WAN22_14B_FAMILIES else same) | {None}
    if family not in C.WAN22_14B_FAMILIES:
        assert None not in got
    assert T.official_model("my own.safetensors", family) is None


def about(cfg: TrainConfig, tmp_path, **meta) -> dict:
    return T.recorded_settings(lora_bytes(tmp_path, cfg, **meta))


@pytest.mark.parametrize("change, said", [
    ({"model_source": "files", "transformer_file": "D:/mine/own.safetensors"}, "a model file of your own"),
    ({"model_source": "files", "transformer_file": ""}, "which base model"),
    ({"probe_frames": 17}, "clips"),
    ({"model_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "model_arch": "wan22_14b"}, "A14B"),
], ids=["own file", "no base", "clips", "pair"])
def test_file_settings_that_cannot_render_say_why(tmp_path, change, said):
    with pytest.raises(T.SpecError, match=said) as e:
        T.moved_settings(about(train_config(**change), tmp_path), "anna.safetensors")
    assert "D:" not in str(e.value)


def test_other_loras_merged_into_the_base_refuse_the_file_s_settings(tmp_path):
    merged = {T.MERGED_KEY: json.dumps([{"file": "x.safetensors", "strength": 1.0}])}
    with pytest.raises(T.SpecError, match="merged"):
        T.moved_settings(about(train_config(), tmp_path, **merged), "anna.safetensors")


@pytest.mark.parametrize("junk", [None, {}, {"config": None}, {"config": {}}, {"config": []}, []])
def test_no_settings_say_so(junk):
    with pytest.raises(T.SpecError, match="not known"):
        T.moved_settings(junk, "anna.safetensors")


@pytest.mark.parametrize("junk", [{"model_path": 5, "datasets": 7}, {"model_path": "a/b", "model_arch": "no-such"},
                                  {"model_path": "a/b", "sample_steps": {"x": 1}},
                                  {"model_path": "a/b", "race": True, "race_configs": 3},
                                  {"model_path": "a/b", "merge_loras": "x"}])
def test_settings_of_any_shape_are_refused_readably(junk):
    with pytest.raises(T.SpecError):
        T.settings_there(T.moved_settings({"config": junk}, "anna.safetensors"), set())


def test_a_file_that_is_no_lora_of_this_app_has_no_settings(tmp_path):
    assert T.recorded_settings(lora_bytes(tmp_path, None)) == {}
    assert T.recorded_settings(tmp_path / "none") == {}
    for data in (b"", b"\xff" * 9, (2).to_bytes(8, "little") + b"[]", (10 ** 12).to_bytes(8, "little") + b"{}"):
        (tmp_path / "bad").write_bytes(data)
        assert T.recorded_settings(tmp_path / "bad") == {}


def test_a_run_s_own_model_files_must_be_on_the_instance():
    cfg = train_config(model_source="files", transformer_file="models/own/krea.safetensors",
                       merge_loras=[{"path": "models/loras/style.safetensors", "strength": 0.5}], turbo_lora="auto")
    found = T.moved_settings({"config": cfg.to_dict(), "job": "anna"}, "anna.safetensors")
    assert set(found.needs) == {"models/own/krea.safetensors", "models/loras/style.safetensors"}
    with pytest.raises(T.SpecError, match="not on this instance: style.safetensors, krea.safetensors"):
        T.settings_there(found, set())
    assert T.settings_there(found, set(found.needs))[0]["transformer_file"] == "models/own/krea.safetensors"


def test_a_password_in_a_run_s_settings_goes_nowhere():
    cfg = {**train_config().to_dict(), "zip_password": "hunter2"}
    assert b"hunter2" not in T.settings_file(T.moved_settings({"config": cfg}, "a.safetensors").cfg)


@pytest.mark.parametrize("family, model, steps, cfg, gives", [
    ("flux2_klein", "black-forest-labs/FLUX.2-klein-base-9B", 4, 1.0, "black-forest-labs/FLUX.2-klein-9b-fp8"),
    ("flux2_klein", "black-forest-labs/FLUX.2-klein-base-9B", 40, 4.5, ""),
    ("anima", "circlestone-labs/Anima", 10, 1.0, "circlestone-labs/Anima-Turbo"),
    ("anima", "circlestone-labs/Anima", 20, 4.5, ""),
    ("zimage", "Tongyi-MAI/Z-Image-Turbo", 8, 1.0, "")])
def test_the_distilled_model_of_the_samples_is_put_back(tmp_path, family, model, steps, cfg, gives):
    made = train_config(model_path=model, model_arch=family, sample_steps=steps, sample_cfg=cfg)
    found = T.moved_settings(about(made, tmp_path), "anna.safetensors")
    assert (found.cfg.get("sample_model_path") or "") == gives and found.needs == ()


def test_a_distilled_model_that_is_not_known_refuses(tmp_path):
    made = train_config(model_path="black-forest-labs/FLUX.2-klein-base-4B", model_arch="flux2_klein4b",
                        sample_steps=4, sample_cfg=1.0)
    with pytest.raises(T.SpecError, match="distilled"):
        T.moved_settings(about(made, tmp_path), "anna.safetensors")


def race_config(**second) -> dict:
    return train_config(race=True, race_configs=[{"name": "a", "learning_rate": 1e-4},
                                                 {"name": "b", "learning_rate": 3e-4, **second}]).to_dict()


def test_a_race_s_file_gets_its_configuration_s_settings():
    whose = {"config": race_config(lora_rank=64), "job": "anna"}
    a, b = (T.moved_settings(whose, f"anna_{n}.safetensors").cfg for n in "ab")
    assert not a["race"] and a["lora_rank"] != 64 == b["lora_rank"]
    with pytest.raises(T.SpecError, match="race"):  # the race's own output: of a or of b, which differ
        T.moved_settings(whose, "anna.safetensors")
    same = {"config": race_config(), "job": "anna"}  # (they differ in what a test never reads)
    assert not T.moved_settings(same, "anna.safetensors").cfg["race"]


def test_the_settings_file_is_the_same_for_the_same_settings():
    cfg = train_config().to_dict()
    assert T.settings_file(cfg) == T.settings_file(dict(reversed(cfg.items())))
    assert yaml.safe_load(T.settings_file(cfg)) == cfg


# ---------------------------------------------------------------- the pick on the page and the start's job

IID = "4242"


class Rental(FakeRemote):
    """An instance: its install folder on this disk, rulz_agent's file commands run for real, the download from Google
    and the tester played. test-start checks the spec with the real loratest.validate."""

    def __init__(self, root: Path, files: dict):
        super().__init__(root)
        self.files, self.signed, self.specs = files, [], []  # files: {sha256: bytes}, what Google would hand out
        self.on_fetch = self.refuse = self.lose = None
        (root / "output").mkdir(parents=True, exist_ok=True)

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        said = lambda data, code=0: subprocess_result(code, json.dumps(data).encode(), b"")  # noqa: E731
        if args[0] == "fetch-state":
            path = self.root / args[1]
            return said({"state": "done", "size": path.stat().st_size} if path.is_file() else {"state": "none"})
        if args[0] == "file-fetch":
            asked = json.loads(config)
            self.signed.append(asked["url"])
            if self.on_fetch is not None:
                self.on_fetch()
            path = self.root / args[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[asked["sha256"]])
            with contextlib.chdir(self.root):  # (as the real download does: file-state reads it)
                rulz_agent.write_sent_record(args[1], asked["size"], asked["sha256"])
            return said({"state": "done", "size": asked["size"]})
        if args[0] == "test-start":
            spec = json.loads(config)
            self.specs.append(spec)
            if self.refuse:
                return subprocess_result(1, b"", self.refuse.encode())
            try:
                T.validate(spec, base=self.root)
            except T.SpecError as e:
                return subprocess_result(1, b"", f"[refused] {e}".encode())
            return subprocess_result(255, b"", b"") if self.lose else said({"test_id": spec["test_id"]})
        if args[0] == "test-status":
            return subprocess_result(255, b"", b"")
        with contextlib.chdir(self.root):  # (rulz_agent works in the install folder)
            return super().agent(*args, config=config, retry=retry, timeout=timeout)

    def run(self, shell, data=None, in_folder=True, retry=True, timeout=None):
        if not shell.startswith("while IFS="):
            return super().run(shell, data=data, in_folder=in_folder, retry=retry, timeout=timeout)
        there = [(self.root / line).exists() for line in data.decode("utf-8").splitlines()]
        return subprocess_result(0, "".join("1\n" if t else "0\n" for t in there).encode(), b"")

    def agent_json(self, *args):
        return {"jobs": [], "status": {"gpus": [{"name": "RTX 5090", "memory_total_mb": 32768}]}}.get(args[0], {})


class Lending:
    """Plays rulz_drive.Drive: what it lends, and what Google says instead (errors, one for each lend)."""

    def __init__(self):
        self.state, self.lent, self.live, self.errors = "ready", [], 0, []

    def status(self):
        return {"state": self.state}

    @contextlib.contextmanager
    def lend(self, entry, seconds=None):
        self.lent.append(entry["name"])
        if self.errors:
            raise self.errors.pop(0)
        self.live += 1
        try:
            yield lambda: GOOD
        finally:
            self.live -= 1


class Page:
    """The page with a Fleet of two runs and a library of one uploaded LoRA, all in Google Drive. Every answer is
    looked through for what must never be in one."""

    def __init__(self, tmp_path, monkeypatch):
        self.home = tmp_path / "rental"
        self.home.mkdir()
        self.bytes, self.runs = {}, []
        self.rental, self.drive = Rental(self.home, self.bytes), Lending()
        self.library = drivelib.Library(tmp_path / "library.json")
        cloud = SimpleNamespace(drive=self.drive, library=self.library, runs=lambda: self.runs)
        monkeypatch.setattr(testroutes, "LISTING_TTL", 0.0)  # (every look sees what the test changed)
        real = webui.lt_api
        monkeypatch.setattr(webui, "lt_api", lambda **k: real(**k, cloud=lambda: cloud))
        self.w = make_world(tmp_path, monkeypatch, tester=fake_tester(self.rental))
        self.queue, self.waits, self.clock = [], [], [1000.0]
        self.starts = testroutes.DriveStarts(self.w.hooks.tester, clock=lambda: self.clock[0], spawn=self.queue.append,
                                             wait=lambda event, s: self.waits.append(s) or event.is_set())
        self.w.ui.test_state["starts"] = self.starts

    def entry(self, tmp_path, name, seed, cfg=None):
        path = lora_bytes(tmp_path, cfg, seed)
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        self.bytes[sha] = data
        return {"id": f"SECRETdriveFILEid_{seed}", "name": name, "parent": "SECRETfolder_1", "size": len(data),
                "sha256": sha, "at": 1000 + seed}, path

    def run_lora(self, tmp_path, job, seed, name=None, **cfg) -> str:
        """A LoRA of a Fleet run (its instance is gone); its key on the page."""
        entry, _ = self.entry(tmp_path, name or f"{job}.safetensors", seed)
        self.runs.append({"key": f"key-{job}", "job": job, "instance": "99", "config":
                          train_config(job_name=job, **cfg).to_dict(),
                          "drive_files": {f"{job}/{entry['name']}": {**entry, "kinds": ["loras"]}}})
        return f"drive:{entry['sha256'][:16]}"

    def own_lora(self, tmp_path, name, seed, cfg=None) -> str:
        """A LoRA the user uploaded from this PC, recorded with what the file says of itself."""
        entry, path = self.entry(tmp_path, name, seed, cfg)
        return f"drive:{self.library.add('lora', entry, 'ready', **T.recorded_settings(path))}"

    def seen(self, r, status=200):
        assert r.status_code == status, r.text
        for secret in ("SECRET", "usercontent", "http"):
            assert secret not in r.text, r.text
        return no_tmp(self.w, r)

    def options(self, target=IID):
        return self.seen(get(self.w, "/tests/options", target=target))["drive"]

    def draft(self, *keys, **over):
        return {"target": IID, "name": "Drive test", "picks": [{"key": k} for k in keys], "soups": [],
                "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
                "devices": ["cuda:0"], **over}

    def check(self, *keys, **over):
        return self.seen(post(self.w, "/tests/check", {"draft": self.draft(*keys, **over)}))

    def start(self, *keys, key="start-key-0001", status=202, **over):
        return self.seen(start(self.w, self.draft(*keys, **over), key=key), status)

    def follow(self, sid):
        return self.seen(get(self.w, f"/tests/starts/{sid}"))

    def cancel(self, sid, status=200):
        return self.seen(post(self.w, f"/tests/starts/{sid}/cancel", {"confirm": True}), status)

    def work(self):
        while self.queue:
            self.queue.pop(0)()


@pytest.fixture
def page(tmp_path, monkeypatch):
    return Page(tmp_path, monkeypatch)


def test_the_loras_of_google_drive_are_listed_for_an_instance_with_the_reason_or_the_note(page, tmp_path):
    good = page.run_lora(tmp_path, "anna", 1)
    lacks = page.run_lora(tmp_path, "bea", 2, model_source="files", transformer_file="models/own/krea.safetensors")
    page.run_lora(tmp_path, "pair", 3, name="pair_high_noise.safetensors")
    own = page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    bare = page.own_lora(tmp_path, "dora.safetensors", 5)
    out = page.options()
    rows = {r["key"]: r for r in out["loras"]}
    assert set(rows) == {good, lacks, own, bare} and out["error"] is None and out["note"] is None
    assert set(rows[good]) == {"key", "label", "name", "job", "size", "at", "ok", "reason", "note"}
    assert rows[good]["ok"] and rows[good]["label"] == "anna \u00b7 final" and "likeness" in rows[good]["note"]
    assert rows[own]["ok"] and rows[own]["label"] == "cleo" and "turbo" in rows[own]["note"]
    assert not rows[lacks]["ok"] and "krea.safetensors" in rows[lacks]["reason"]
    assert not rows[bare]["ok"] and "not known" in rows[bare]["reason"]
    assert page.drive.lent == []


def test_this_pc_is_told_in_one_line_that_they_are_for_an_instance(page, tmp_path):
    assert page.options("pc") == {"loras": [], "error": None, "note": None}
    key = page.run_lora(tmp_path, "anna", 1)
    out = page.options("pc")
    assert out["loras"] == [] and "on an instance only" in out["note"]
    r = post(page.w, "/tests/check", {"draft": page.draft(key, target="pc")})
    assert r.status_code == 400 and "on an instance only" in r.json()["message"]


def test_options_without_a_google_drive_are_as_before(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(Rental(tmp_path / "rental", {})))
    assert get(w, "/tests/options", target=IID).json()["drive"] == {"loras": [], "error": None, "note": None}


@pytest.mark.parametrize("state, said", [("off", "not connected"), ("again", "connect Google Drive again"),
                                         ("waiting", "not finished")])
def test_a_google_drive_that_is_not_connected_is_the_reason(page, tmp_path, state, said):
    key = page.run_lora(tmp_path, "anna", 1)
    page.drive.state = state
    out = page.options()
    assert said in out["error"] and not out["loras"][0]["ok"] and said in out["loras"][0]["reason"]
    assert said in page.check(key)["refusal"]
    assert page.start(key, status=409)["error"] == "not_started" and page.queue == []


def test_a_damaged_library_does_not_break_the_options(page, tmp_path):
    page.run_lora(tmp_path, "anna", 1)
    page.library.path.write_text("{ broken", encoding="utf-8")
    out = page.options()
    assert "damaged" in out["error"] and out["loras"][0]["ok"]  # (a run's record still says where its LoRA is)


def test_who_has_no_lora_in_google_drive_is_told_nothing(page):
    page.drive.state = "off"
    assert page.options() == {"loras": [], "error": None, "note": None}


def test_the_list_is_read_once_for_a_while_and_again_for_a_start(page, tmp_path, monkeypatch):
    monkeypatch.setattr(testroutes, "LISTING_TTL", 60.0)
    key, asked = page.run_lora(tmp_path, "anna", 1), []
    real = page.w.hooks.tester.drive_loras
    page.w.hooks.tester.drive_loras = lambda: asked.append(1) or real()
    page.options()
    page.options("pc")
    assert page.check(key)["ok"] and page.options()["loras"][0]["ok"] and len(asked) == 1
    page.runs.clear()
    assert start(page.w, page.draft(key)).status_code == 400 and len(asked) == 2


def test_an_instance_that_does_not_say_which_files_it_has_is_the_reason(page, tmp_path, monkeypatch):
    key, own = page.run_lora(tmp_path, "anna", 1), page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    monkeypatch.setattr(page.rental, "run", lambda *a, **k: subprocess_result(255, b"", b"ssh: 10.0.0.9 refused"))
    rows = {r["key"]: r for r in page.options()["loras"]}
    assert "did not" in rows[key]["reason"] and rows[own]["ok"]  # (the file's own settings name no file)
    out = page.check(key)
    assert not out["ok"] and "did not" in out["refusal"]


def test_the_check_names_the_driver_and_asks_nothing_of_google(page, tmp_path):
    a, b = page.run_lora(tmp_path, "anna", 1), page.run_lora(tmp_path, "bea", 2)
    out = page.check(a, b)
    assert out["ok"] and out["pictures"] == 2 and out["driver"]["model"] == "krea2 \u00b7 Krea-2-Raw"
    assert out["driver"]["references"] == {"face": 0, "body": 0} and [p["reason"] for p in out["picks"]] == [None, None]
    assert page.drive.lent == [] and page.rental.agent_calls == [] and page.queue == []


@pytest.mark.parametrize("change, said", [({"model_path": "Qwen/Qwen-Image-2.1", "model_arch": "qwen_image21"},
                                           "another base model"), ({"lora_rank": 5}, "another LoRA layout")])
def test_loras_that_do_not_go_together_are_refused_before_anything_is_fetched(page, tmp_path, change, said):
    a, b = page.run_lora(tmp_path, "anna", 1), page.run_lora(tmp_path, "bea", 2, **change)
    out = page.check(a, b)
    assert not out["ok"] and said in out["refusal"] and said in out["picks"][1]["reason"]
    assert said in page.start(a, b, status=409)["message"] and page.drive.lent == []


def test_a_key_that_is_not_in_the_list_is_refused(page):
    r = post(page.w, "/tests/check", {"draft": page.draft("drive:" + "0" * 16)})
    assert r.status_code == 400 and "no longer" in r.json()["message"]
    for bad in ("drive:xyz", "drive:" + "0" * 17, "drive:../../x"):
        assert post(page.w, "/tests/check", {"draft": page.draft(bad)}).status_code == 400


def test_a_start_fetches_the_files_then_starts_the_test_once(page, tmp_path):
    a, own = page.run_lora(tmp_path, "anna", 1), page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    first = page.start(a, own)
    job = first["start"]
    assert first["started"] is False and first["test_id"] is None and first["url"] is None and first["repeat"] is False
    assert (job["state"], job["files"], job["bytes"], job["can_cancel"]) == ("fetching", 2, 0, True)
    again = page.start(a, own)  # a double click, or a page that lost the answer
    assert again["repeat"] is True and again["start"]["id"] == job["id"] and len(page.queue) == 1
    assert start_ids(page) == [job["id"]]  # (a page that was reloaded)
    page.work()
    done = page.follow(job["id"])
    assert done["state"] == "started", done["error"]
    assert done["frac"] == 1.0 and done["bytes"] == done["size"] == job["size"]
    assert done["url"] == f"/api/v1/tests/{IID}/{done['test_id']}" and not done["can_cancel"]
    late = page.start(a, own)
    assert late["started"] is True and late["test_id"] == done["test_id"] and late["repeat"] is True and not page.queue
    assert len(page.rental.specs) == 1 and page.drive.live == 0 and len(page.drive.lent) == 2
    spec = page.rental.specs[0]
    for c in spec["contestants"]:
        sha12 = c["lora"].split("/")[2]
        assert c["lora"].startswith("models/sent/") and c["config"].startswith(f"models/sent/{sha12}/")
        assert hashlib.sha256((page.home / c["lora"]).read_bytes()).hexdigest()[:12] == sha12
    assert "SECRET" not in json.dumps(spec) and "usercontent" not in json.dumps(spec)
    shown = page.seen(get(page.w, f"/tests/{IID}/{done['test_id']}"))
    assert shown["state"] == "queued"
    page.start(a, own, key="start-key-0002")
    page.work()  # the same files again: they are there, nothing is lent
    assert len(page.drive.lent) == 2 and len(page.rental.specs) == 2


def start_ids(page):
    return [j["id"] for j in page.seen(get(page.w, "/tests/starts"))["starts"]]


def test_a_fetch_that_fails_starts_nothing_and_the_same_press_may_try_again(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    page.drive.errors = [rulz_drive.DriveError("gone", "The file is no longer in Google Drive.")]
    first = page.start(key)["start"]
    page.work()
    got = page.follow(first["id"])
    assert (got["state"], got["error"]) == ("failed", "The file is no longer in Google Drive.")
    assert got["test_id"] is None and page.rental.specs == [] and page.waits == []
    second = page.start(key)
    assert second["repeat"] is False and second["start"]["id"] != first["id"]
    page.work()
    assert page.follow(second["start"]["id"])["state"] == "started" and len(page.rental.specs) == 1


def test_google_s_passing_troubles_are_waited_out(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    page.drive.errors = [rulz_drive.DriveError(k, "Google asks for a pause.") for k in ("rate", "offline")]
    sid = page.start(key)["start"]["id"]
    notes = []
    page.starts.wait = lambda event, s: notes.append(page.follow(sid)["note"]) or event.is_set()
    page.work()
    assert page.follow(sid)["state"] == "started" and page.follow(sid)["note"] is None
    assert notes == ["Google asks for a pause. Trying again in 15 seconds.",
                     "Google asks for a pause. Trying again in 30 seconds."]
    page.drive.errors = [rulz_drive.DriveError("quota", "Google Drive is full.")]  # (waiting does not help)
    (page.home / page.rental.specs[0]["contestants"][0]["lora"]).unlink()
    sid = page.start(key, key="start-key-0002")["start"]["id"]
    page.work()
    assert page.follow(sid)["error"] == "Google Drive is full." and len(notes) == 2


def test_a_cancel_before_the_test_is_sent_starts_nothing_and_never_will(page, tmp_path):
    a, b = page.run_lora(tmp_path, "anna", 1), page.run_lora(tmp_path, "bea", 2)
    sid = page.start(a, b)["start"]["id"]
    said = []
    page.rental.on_fetch = lambda: said.append(page.cancel(sid))
    page.work()
    assert said[0]["cancelling"] and not said[0]["can_cancel"] and len(said) == 1  # (the second file is not begun)
    assert page.follow(sid)["state"] == "cancelled" and page.rental.specs == [] and page.drive.live == 0
    again = page.start(a, b)
    assert again["repeat"] is True and again["started"] is False and "Cancelled" in again["message"] and not page.queue
    assert page.cancel(sid)["state"] == "cancelled"


def test_a_cancel_during_a_wait_for_google_ends_it(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    page.drive.errors = [rulz_drive.DriveError("offline", "No answer.")] * 9
    sid = page.start(key)["start"]["id"]
    page.starts.wait = lambda event, s: page.cancel(sid) and event.is_set()
    page.work()
    assert page.follow(sid)["state"] == "cancelled" and len(page.drive.lent) == 1


def test_a_cancel_that_comes_too_late_says_so(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    sid = page.start(key)["start"]["id"]
    real, said = page.w.hooks.tester.start_remote, []

    def start_remote(*a):
        said.append(page.cancel(sid, 409)["error"])
        return real(*a)

    page.w.hooks.tester.start_remote = start_remote
    page.work()
    assert said == ["too_late"] and page.follow(sid)["state"] == "started"


def test_an_instance_that_refuses_the_test_is_said_and_the_press_is_free(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    page.rental.refuse = "[refused] Test t1 is already running"
    sid = page.start(key)["start"]["id"]
    page.work()
    got = page.follow(sid)
    assert got["state"] == "failed" and "already running" in got["error"]
    page.rental.refuse = None
    assert page.start(key)["repeat"] is False
    page.work()
    assert len(page.drive.lent) == 1  # (the file was there already)


@pytest.mark.parametrize("how", ["answer lost", "raises"])
def test_a_start_whose_answer_is_lost_is_never_sent_twice(page, tmp_path, how):
    key = page.run_lora(tmp_path, "anna", 1)
    if how == "raises":
        def boom(*a):
            raise RuntimeError("SECRETdriveFILEid_1 at http://x.y/z")
        page.w.hooks.tester.start_remote = boom
    page.rental.lose = True
    sid = page.start(key)["start"]["id"]
    page.work()
    got = page.follow(sid)
    assert got["state"] == "unknown" and got["test_id"] and "may have started" in got["message"].lower()
    again = page.start(key)
    assert again["repeat"] is True and again["started"] is None and not page.queue


def test_one_start_at_a_time_for_an_instance(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    page.start(key)
    out = page.start(key, key="start-key-0002", status=409)
    assert out["error"] == "not_started" and "on its way" in out["message"] and len(page.queue) == 1
    page.work()
    page.start(key, key="start-key-0002")


def test_after_a_restart_the_job_is_gone_and_nothing_was_started(page):
    r = get(page.w, "/tests/starts/gone")
    assert r.status_code == 404 and "restarted" in r.json()["message"]
    assert start_ids(page) == []


def test_two_picks_of_one_file_are_fetched_once(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    r = start(page.w, page.draft(key, key))
    assert r.status_code == 400  # (one file, one settings: the same pick)


# ---------------------------------------------------------------- the results: marks and Pick


def ended_test(page, *keys) -> tuple[str, Path]:
    """A test of these LoRAs that has ended and was downloaded: (its id, its folder here)."""
    sid = page.start(*keys)["start"]["id"]
    page.work()
    tid = page.follow(sid)["test_id"]
    d = page.w.root / "fleet" / IID / "_tests" / tid
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    rows = [{"id": c["id"], "label": c["label"], "sha256": hashlib.sha256(
        (page.home / c["lora"]).read_bytes()).hexdigest()} for c in spec["contestants"]]
    T.write_json(d / "results.json", {
        "complete": True, "contestants": rows, "best_strength": {c["id"]: 1.0 for c in rows},
        "cells": [{"contestant": c["id"], "strength": 1.0, "prompt": 0, "seed": 1, "combined": 50} for c in rows],
        "columns": [{"contestant": c["id"], "strength": 1.0, "combined": 50, "n": 1} for c in rows]})
    T.write_json(d / "status.json", {"state": "done", "test_id": tid})
    webui.lt_remote_mark(d, IID, tid, True)  # (as the follower does after its download)
    return tid, d


def test_the_mark_keeps_which_loras_came_from_google_drive(page, tmp_path):
    key = page.run_lora(tmp_path, "anna", 1)
    _, d = ended_test(page, key)
    mark = json.loads((d / "remote.json").read_text(encoding="utf-8"))
    assert mark["pulled"] is True and mark["drive"] == {"c1": {"uid": key[6:], "name": "anna.safetensors"}}
    for f in d.iterdir():
        if f.is_file():
            assert "SECRET" not in f.read_text(encoding="utf-8") and "usercontent" not in f.read_text(encoding="utf-8")


def test_pick_downloads_from_google_drive_into_a_folder_of_its_own(page, tmp_path, google, drive):  # noqa: F811
    key = page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    tid, d = ended_test(page, key)
    data = next(iter(page.bytes.values()))
    kept = put_file(google, drive, "library/loras/cleo.safetensors", data).entry()  # the real client, a fake Google
    page.library.update(key[6:], **{k: kept[k] for k in ("id", "parent")})
    page.drive.get = drive.get
    seen = page.seen(get(page.w, f"/tests/{IID}/{tid}"))["spec"]["contestants"]
    assert [(c["run_id"], c.get("source")) for c in seen] == [(None, "drive")]  # (so its Pick is not off)
    info = page.seen(get(page.w, f"/tests/{IID}/{tid}/pick/c1"))
    assert (info["run_id"], info["file"], info["job"], info["local"]) == (None, "cleo.safetensors", f"drive-{key[6:]}",
                                                                          False)
    assert info["source"] == "drive" and info["fetched"] is None and info["strength"] == 1.0
    down = testroutes.Downloads(page.w.hooks.tester, spawn=lambda fn: fn())
    page.w.ui.test_state["downloads"] = down
    got = page.seen(post(page.w, f"/tests/{IID}/{tid}/pick/c1/download", {"confirm": True}))
    assert got["state"] == "done", got
    assert got["bytes"] == got["size"] == len(data)
    folder = page.w.root / "fleet" / IID / f"drive-{key[6:]}"
    assert (folder / "cleo.safetensors").read_bytes() == data and sorted(p.name for p in folder.iterdir()) == [
        "cleo.safetensors", "config.yaml"]
    assert yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))["model_path"] == "krea/Krea-2-Raw"
    info = page.seen(get(page.w, f"/tests/{IID}/{tid}/pick/c1"))
    assert info["local"] and get(page.w, info["fetched"]["download"].removeprefix("/api/v1")).content == data
    kept = page.seen(post(page.w, f"/tests/{IID}/{tid}/pick/c1", {"strength": 1.0}))
    assert kept == {"remembered": True, "strength": 1.0}


def test_pick_does_not_write_over_another_file_of_that_name(page, tmp_path, google, drive):  # noqa: F811
    key = page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    tid, _ = ended_test(page, key)
    kept = put_file(google, drive, "library/loras/cleo.safetensors", next(iter(page.bytes.values()))).entry()
    page.library.update(key[6:], **{k: kept[k] for k in ("id", "parent")})
    page.drive.get = drive.get
    mine = page.w.root / "fleet" / IID / f"drive-{key[6:]}" / "cleo.safetensors"
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"changed by hand")
    page.w.ui.test_state["downloads"] = testroutes.Downloads(page.w.hooks.tester, spawn=lambda fn: fn())
    got = page.seen(post(page.w, f"/tests/{IID}/{tid}/pick/c1/download", {"confirm": True}))
    assert got["state"] == "failed" and "already in" in got["error"]
    assert mine.read_bytes() == b"changed by hand"


def test_pick_of_a_lora_that_left_the_library_says_so(page, tmp_path):
    key = page.own_lora(tmp_path, "cleo.safetensors", 4, train_config())
    tid, _ = ended_test(page, key)
    page.library.drop(key[6:])
    page.w.ui.test_state["downloads"] = testroutes.Downloads(page.w.hooks.tester, spawn=lambda fn: fn())
    got = page.seen(post(page.w, f"/tests/{IID}/{tid}/pick/c1/download", {"confirm": True}))
    assert got["state"] == "failed" and "any more" in got["error"]


@pytest.mark.parametrize("mark", [{"uid": "../../x", "name": "a.safetensors"},
                                  {"uid": "a" * 16, "name": "../a.safetensors"},
                                  {"uid": "a" * 16, "name": "a.exe"}, {"uid": 5}, "x"])
def test_a_mark_that_was_changed_leads_nowhere(page, tmp_path, mark):
    tid, d = ended_test(page, page.own_lora(tmp_path, "cleo.safetensors", 4, train_config()))
    data = json.loads((d / "remote.json").read_text(encoding="utf-8"))
    data["drive"]["c1"] = mark
    T.write_json(d / "remote.json", data)
    assert get(page.w, f"/tests/{IID}/{tid}/pick/c1").status_code == 409


# ---------------------------------------------------------------- the functions below


def test_lt_there_asks_once_and_believes_no_half_answer():
    calls = []

    def remote(out, code=0):
        return SimpleNamespace(run=lambda shell, data=None, timeout=None: calls.append(data) or subprocess_result(
            code, out, b""))

    assert webui.lt_there(remote(b"1\n0\n"), ["a b", "$(x)", "a b", "", "no\nway"]) == {"a b"}
    assert calls == [b"a b\n$(x)\n"] and webui.lt_there(remote(b""), []) == set()
    for out, code in ((b"1\n", 0), (b"1\n2\n", 0), (b"1\n0\n", 255), (b"", 0)):
        with pytest.raises(OSError):
            webui.lt_there(remote(out, code), ["a", "b"])


def test_the_settings_go_beside_the_lora_under_a_name_that_holds_their_checksum(monkeypatch):
    name = "x" * 200 + " \u00e4.safetensors"
    lora, config = webui.lt_drive_dests("0123456789abcdef", name, b"a: 1\n")
    assert lora.startswith("models/sent/0123456789ab/") and lora.endswith(".safetensors")
    assert config.startswith(lora.removesuffix(".safetensors") + "-") and config.endswith(".yaml")
    assert webui.lt_drive_dests("0123456789abcdef", name, b"a: 2\n")[1] != config
    assert rulz_files.check_dest(lora) and rulz_files.check_dest(config)


def test_no_google_drive_of_the_user_is_opened_for_a_tester_of_other_targets(monkeypatch):
    def never():
        raise AssertionError("the Fleet was opened")

    monkeypatch.setattr(webui, "fleet", never)
    tester = webui.lt_api(targets=lambda: [])
    assert tester.drive_loras() == [] and tester.drive_problems() == ("", "")


def test_the_fleet_s_own_google_drive_is_what_a_page_gets(tmp_path, monkeypatch):
    """lt_api as the app makes it: the Fleet's Drive, library and run records (a Fleet of this test's own)."""
    import rulz_fleet

    fleet = rulz_fleet.Fleet(home=tmp_path / "fleet")
    monkeypatch.setattr(webui, "fleet", lambda: fleet)
    monkeypatch.setattr(webui, "VAST_INSTANCE", None)
    tester = webui.lt_api(history_root=lambda: tmp_path / "history")
    assert tester.drive_loras() == [] and "not connected" in tester.drive_problems()[1]
    sha = "ab" * 32
    fleet.save_run({"key": "1-anna", "job": "anna", "instance": 1, "state": "done", "config": train_config().to_dict(),
                    "drive_files": {"anna/anna.safetensors": {
                        "id": "SECRETdriveFILEid_1", "name": "anna.safetensors", "parent": "SECRETfolder_1", "size": 9,
                        "sha256": sha, "at": 5, "kinds": ["loras"]}}})
    row, = tester.drive_loras()
    assert (row["uid"], row["job"], row["about"]["config"]["model_path"]) == (sha[:16], "anna", "krea/Krea-2-Raw")
    assert "SECRET" not in repr(row)
    kept = T.moved_settings(row["about"], row["name"])
    fleet.forget_run("1-anna")  # the library keeps the LoRA with the run's settings: the same test as before
    row, = tester.drive_loras()
    assert row["from"] == "library" and T.moved_settings(row["about"], row["name"]) == kept
    monkeypatch.setattr(webui, "fleet", lambda: 1 / 0)
    assert tester.drive_loras() == [] and tester.drive_problems() == ("", "")


def test_the_shell_loop_that_asks_what_is_there(tmp_path):
    import shutil
    import subprocess

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no sh on this computer")
    (tmp_path / "models" / "a b").mkdir(parents=True)
    (tmp_path / "models" / "$x 'q'").write_bytes(b"")
    remote = SimpleNamespace(run=lambda shell, data=None, timeout=None: subprocess.run(
        [sh, "-c", shell], input=data, capture_output=True, cwd=tmp_path, timeout=60))
    asked = ["models/a b", "models/none", "models/$x 'q'", "-e", "$(touch made)"]
    assert webui.lt_there(remote, asked) == {"models/a b", "models/$x 'q'"} and not (tmp_path / "made").exists()


def test_a_moved_test_runs_to_its_end_without_photos(tmp_path, monkeypatch):
    """The whole tester with a fake renderer: settings without reference photos end in results, not in an error."""
    from test_loratest import FakeRunner, hooks

    from rulztrainer import downloads

    monkeypatch.setattr(downloads, "ensure_hf_file", lambda repo, file, *a, **k: f"cache/{file}")
    path = lora_bytes(tmp_path, train_config())
    settings, _ = T.settings_there(T.moved_settings(T.recorded_settings(path), "anna.safetensors"), set())
    spec = on_instance(tmp_path, settings, path)
    d = tmp_path / "output" / "_tests" / spec["test_id"]
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    made = hooks(runner=FakeRunner(), fetch_models=T.with_downloads)
    code = T.run(d, base=tmp_path, hooks=made)
    status = json.loads((d / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "done", (code, status)
    assert not (tmp_path / "datasets").exists()
    assert made.made["cfg"]["turbo_lora"].startswith("cache/")  # (what the renderer was made with)
