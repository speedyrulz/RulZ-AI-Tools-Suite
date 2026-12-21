"""Model card (rulztrainer/modelcard.py): the card folder, the cleaned LoRA copy, the images, the privacy scan and
the upload. No network, no GPU."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from safetensors import safe_open
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import modelcard  # noqa: E402

JOB = "Jane_Doe_v2"


def _png(path: Path, color=(200, 30, 30)):
    info = PngInfo()
    info.add_text("prompt", "a photo of Jane_Doe at C:\\data\\Jane_Doe")
    Image.new("RGB", (16, 16), color).save(path, pnginfo=info)


def _lora(path: Path, step: int, base="Tongyi-MAI/Z-Image", arch="Z-Image", extra=None):
    cfg = {"job_name": JOB, "network_type": "lokr", "lora_rank": 16, "dora": False, "steps": 3000,
           "model_path": "C:\\models\\z", "caption_dropout": 0.05, "datasets": [{"path": "C:\\data\\Jane_Doe",
                                                                                  "repeats": 2}]}
    meta = {"ss_base_model": base, "ss_steps": str(step), "modelspec.architecture": arch, "ss_network_dim": "16",
            "ss_network_alpha": "16", "ss_optimizer": "adamw", "ss_learning_rate": "0.0001",
            "ss_lr_scheduler": "cosine", "ss_max_train_steps": "3000", "ss_batch_size_per_device": "1",
            "ss_resolution": "(768, 768)", "ss_seed": "42", "ss_training_comment": "RulZ Trainer 4.30.1",
            "rulztrainer_config": json.dumps(cfg), "rulztrainer_ema": "0.98",
            "ss_dataset_note": "from C:\\data\\Jane_Doe", **(extra or {})}
    save_file({"lora_up.weight": np.arange(8, dtype=np.float32).reshape(2, 4),
               "lora_down.weight": np.ones((4, 3), dtype=np.float16)}, str(path), metadata=meta)


@pytest.fixture
def job(tmp_path):
    d = tmp_path / "output" / JOB
    (d / "probes").mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({
        "job_name": JOB, "trigger_word": "ohwx", "model_arch": "zimage",
        "datasets": [{"path": "C:\\data\\Jane_Doe", "repeats": 2}]}), encoding="utf-8")
    rows = [{"step": 1000, "face": 0.41, "body": 0.3, "combined": 0.36, "face_norm": 55.0},
            {"step": 2000, "face": 0.77, "body": 0.6, "combined": 0.7, "face_norm": 81.0}]
    (d / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    _png(d / "probes" / "step001000_face_1.png")
    _png(d / "probes" / "step002000_face_1.png", (10, 200, 10))
    _png(d / "probes" / "racerOne_step002000_body_7.png", (10, 10, 200))
    _lora(d / f"{JOB}.safetensors", 2000)
    _lora(d / f"{JOB}_001000.safetensors", 1000)
    return d


def _opts(job, **kw):
    base = dict(source_lora=f"{JOB}_001000.safetensors", title="Z-Image LoRA", repo_file="z-image-lora.safetensors",
                trigger_word="ohwx")
    base.update(kw)
    return modelcard.CardOptions(**base)


def _readme(card):
    text = (card / "README.md").read_text(encoding="utf-8")
    head = text.split("---\n")[1]
    return text, yaml.safe_load(head)


def test_list_loras_final_first_then_steps(job):
    (job / f"{JOB}_finetune.safetensors").write_bytes(b"x")
    got = modelcard.list_loras(job)
    assert [d["name"] for d in got] == [f"{JOB}.safetensors", f"{JOB}_001000.safetensors"]
    assert [d["step"] for d in got] == [2000, 1000] and got[0]["final"] and not got[1]["final"]


def test_default_options_never_use_the_job_name(job):
    o = modelcard.default_options(job, f"{JOB}.safetensors")
    assert o.title == "Z-Image LoRA" and o.repo_file == "z-image-lora.safetensors" and o.trigger_word == "ohwx"
    assert JOB.lower() not in (o.title + o.repo_file).lower()


def test_card_files_manifest_and_front_matter(job):
    imgs = [job / "probes" / "step001000_face_1.png", job / "probes" / "racerOne_step002000_body_7.png"]
    card = modelcard.write_card(job, _opts(job, images=imgs, description="A test card.", include_scores=True,
                                           license_id="apache-2.0"))
    assert card == job / "card"
    m = json.loads((card / "card.json").read_text(encoding="utf-8"))
    assert m["format"] == "rulz-model-card" and m["version"] == 1 and m["source_lora"] == f"{JOB}_001000.safetensors"
    assert m["upload"] == ["README.md", "z-image-lora.safetensors", "images/sample_01.png", "images/sample_02.png"]
    assert "civitai.txt" not in m["upload"] and "card.json" not in m["upload"]
    assert m["written"].endswith("Z") and m["trainer_version"]
    assert all((card / p).is_file() for p in m["upload"]) and (card / "civitai.txt").is_file()
    text, front = _readme(card)
    assert front["pipeline_tag"] == "text-to-image" and {"lora", "rulz-ai-trainer"} <= set(front["tags"])
    assert front["base_model"] == "Tongyi-MAI/Z-Image" and front["instance_prompt"] == "ohwx"
    assert front["license"] == "apache-2.0"
    assert front["widget"] == [{"text": "ohwx", "output": {"url": f"images/sample_0{i}.png"}} for i in (1, 2)]
    assert "# Z-Image LoRA" in text and "Trained with RulZ AI Trainer" in text and "A test card." in text
    from huggingface_hub import ModelCard

    data = ModelCard(text).data
    assert data.base_model == "Tongyi-MAI/Z-Image" and data.pipeline_tag == "text-to-image"
    assert modelcard.privacy_scan(card, job) == []


def test_base_model_only_for_repo_ids(job):
    _lora(job / "local.safetensors", 500, base="z_image_bf16.safetensors")
    card = modelcard.write_card(job, _opts(job, source_lora="local.safetensors"))
    text, front = _readme(card)
    assert "base_model" not in front and "z_image_bf16.safetensors" in text
    _lora(job / "weird.safetensors", 500, base="a/b/c")
    _, front = _readme(modelcard.write_card(job, _opts(job, source_lora="weird.safetensors")))
    assert "base_model" not in front


def test_scores_only_from_the_matching_step(job):
    card = modelcard.write_card(job, _opts(job, include_scores=True))  # the step 1000 file
    text, _ = _readme(card)
    assert "0.41" in text and "0.77" not in text and "0.7" not in text.split("Likeness scores")[1]
    off = modelcard.write_card(job, _opts(job, include_scores=False))
    assert "Likeness scores" not in _readme(off)[0]
    _lora(job / "nostep.safetensors", 1500)
    none = _readme(modelcard.write_card(job, _opts(job, source_lora="nostep.safetensors", include_scores=True)))[0]
    assert "No scores were recorded for this step" in none and "0.41" not in none and "0.77" not in none


def test_images_renamed_and_clean(job):
    card = modelcard.write_card(job, _opts(job, images=[job / "probes" / "racerOne_step002000_body_7.png"]))
    names = sorted(p.name for p in (card / "images").iterdir())
    assert names == ["sample_01.png"]
    with Image.open(card / "images" / "sample_01.png") as im:
        assert not getattr(im, "text", {}) and "exif" not in im.info
        assert im.getpixel((0, 0)) == (10, 10, 200)
    with Image.open(job / "probes" / "racerOne_step002000_body_7.png") as src:
        assert src.text  # the originals do carry the chunk
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, images=[job / "config.yaml"]))


def test_cleaned_header_and_tensors(job):
    card = modelcard.write_card(job, _opts(job))
    out = card / "z-image-lora.safetensors"
    with safe_open(str(out), framework="np") as f:
        meta = f.metadata()
        assert set(f.keys()) == {"lora_up.weight", "lora_down.weight"}
        assert f.get_tensor("lora_up.weight").tolist() == np.arange(8, dtype=np.float32).reshape(2, 4).tolist()
        assert f.get_tensor("lora_down.weight").dtype == np.float16
    assert meta["ss_training_comment"].startswith("RulZ Trainer") and meta["ss_steps"] == "1000"
    assert "ss_dataset_note" not in meta
    cfg = json.loads(meta["rulztrainer_config"])
    assert "job_name" not in cfg and "model_path" not in cfg and cfg["network_type"] == "lokr"
    blob = json.dumps(meta)
    assert "Jane" not in blob and "C:" not in blob and "data\\\\" not in blob
    assert "lokr" in _readme(card)[0].lower()


def test_ltx_licence_becomes_other_with_name_and_link(job):
    _lora(job / "ltx.safetensors", 100, base="Lightricks/LTX-2.5", arch="ltx25",
          extra={"license": "LTX-2.x Community License Agreement",
                 "license_link": "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x",
                 "license_notice": "This LoRA is subject to the community licence."})
    opts = modelcard.default_options(job, "ltx.safetensors")
    assert opts.license_id == "other" and opts.license_name.startswith("LTX-2.x")
    card = modelcard.write_card(job, _opts(job, source_lora="ltx.safetensors", title="LTX LoRA",
                                           repo_file="ltx-lora.safetensors", license_id=opts.license_id,
                                           license_name=opts.license_name, license_link=opts.license_link))
    text, front = _readme(card)
    assert front["license"] == "other" and front["license_name"] == "LTX-2.x Community License Agreement"
    assert front["license_link"].endswith("LICENSE-2_x") and front["pipeline_tag"] == "text-to-video"
    assert "subject to the community licence" in text


def test_civitai_fields(job):
    card = modelcard.write_card(job, _opts(job))
    txt = (card / "civitai.txt").read_text(encoding="utf-8")
    for label in ("Model name: Z-Image LoRA", "Type: LoCon", "Base model: Other", "Trigger words: ohwx",
                  "Recommended weight: 1.0", "Version name: step 1000", "Training settings summary"):
        assert label in txt


def test_rebuild_removes_old_images(job):
    modelcard.write_card(job, _opts(job, images=[job / "probes" / "step001000_face_1.png",
                                                  job / "probes" / "step002000_face_1.png"]))
    assert len(list((job / "card" / "images").iterdir())) == 2
    (job / "card" / "stray.txt").write_text("x")
    card = modelcard.write_card(job, _opts(job))
    assert not (card / "images").exists() and not (card / "stray.txt").exists()


def test_privacy_scan_flags_hand_edits_and_dataset_name(job):
    card = modelcard.write_card(job, _opts(job))
    readme = card / "README.md"
    base = readme.read_text(encoding="utf-8")
    cases = {"C:\\Users\\bob\\x.png": "path", "see /home/bob/lora": "path", "mail me at bob@example.com": "e-mail",
             "token hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2": "token", "made from Jane_Doe photos": "dataset folder",
             "sk-" + "a" * 30: "key"}
    for text, what in cases.items():
        readme.write_text(base + "\n" + text + "\n", encoding="utf-8")
        found = modelcard.privacy_scan(card, job)
        assert found and all(p.level == "block" for p in found), (text, found)
    readme.write_text(base, encoding="utf-8")
    (card / "civitai.txt").write_text("~/secret", encoding="utf-8")
    assert modelcard.privacy_scan(card, job)


def test_job_name_is_a_warning_the_user_can_allow(job):
    cfg = yaml.safe_load((job / "config.yaml").read_text(encoding="utf-8"))
    cfg["datasets"] = [{"path": "C:\\data\\set_a"}]  # a dataset folder that does not carry the job name
    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(modelcard.CardError) as e:
        modelcard.write_card(job, _opts(job, description="By the Jane Doe v2 run"))
    assert e.value.problems and all(p.level == "warn" for p in e.value.problems)
    assert not (job / "card" / "card.json").exists()  # not uploadable
    ok = modelcard.write_card(job, _opts(job, description="By the run", repo_file="x.safetensors"))
    assert ok.is_dir()
    # the same name inside the title the user chose is the user's decision
    ok = modelcard.write_card(job, _opts(job, title="Jane_Doe_v2 LoRA", repo_file="jd.safetensors",
                                         allow_job_name=True, description="Jane Doe v2"))
    assert (ok / "card.json").is_file()


def test_scan_blocks_dataset_name_in_a_file_name(job):
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, repo_file="Jane_Doe.safetensors", allow_job_name=True))


def test_bad_options_refused(job):
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, repo_file="../x.safetensors"))
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, source_lora="..\\evil.safetensors"))
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, source_lora="missing.safetensors"))


class FakeApi:
    state = {"exists": False, "private": True}
    calls: list = []

    def __init__(self, token=None):
        self.token = token

    def repo_info(self, repo_id, repo_type="model", timeout=None):
        from huggingface_hub.errors import RepositoryNotFoundError

        FakeApi.calls.append(("repo_info", repo_id))
        assert timeout == modelcard.HUB_TIMEOUT  # (a look-up never waits for ever under the card lock)
        if not FakeApi.state["exists"]:
            raise RepositoryNotFoundError("nope", response=SimpleNamespace(status_code=404, headers={}, request=None))
        return SimpleNamespace(private=FakeApi.state["private"])

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        FakeApi.calls.append(("create_repo", repo_id, repo_type, private, exist_ok))
        if FakeApi.state.get("appear"):  # (someone else made it between the last check and this call)
            FakeApi.state = {"exists": True, "private": False}
        if FakeApi.state["exists"] and not exist_ok:
            e = RuntimeError("409 Conflict: You already created this model repo")
            e.response = SimpleNamespace(status_code=409)
            raise e
        # (a "create_as" state makes the hub give the new repo another visibility than asked)
        FakeApi.state = {"exists": True, "private": FakeApi.state.get("create_as", private)}

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        FakeApi.calls.append(("create_commit", repo_id, repo_type, [o.path_in_repo for o in operations]))


@pytest.fixture
def fake_hub(monkeypatch):
    FakeApi.calls = []
    FakeApi.state = {"exists": False, "private": True}
    monkeypatch.setattr(modelcard, "HfApi", FakeApi)
    return FakeApi


def test_repo_state(fake_hub):
    assert modelcard.repo_state("me/new") == {"exists": False, "private": None}
    fake_hub.state = {"exists": True, "private": False}
    assert modelcard.repo_state("me/old") == {"exists": True, "private": False}
    with pytest.raises(modelcard.CardError):
        modelcard.repo_state("not a repo")


def _up(card, repo, token, private, **kw):
    """upload_card as the dialog calls it: with the confirm_info the user said yes to."""
    info = modelcard.confirm_info(card, repo, token, private)
    return modelcard.upload_card(card, repo, token, private, "msg", confirmed=kw.pop("confirmed", info), **kw)


def test_upload_sends_exactly_the_manifest(job, fake_hub):
    card = modelcard.write_card(job, _opts(job, images=[job / "probes" / "step001000_face_1.png"]))
    url = _up(card, "me/new", "tok", True)
    assert url == "https://huggingface.co/me/new"
    kinds = [c[0] for c in fake_hub.calls]
    assert kinds == ["repo_info", "repo_info", "create_repo", "repo_info", "create_commit"]
    assert fake_hub.calls[2][3] is True and fake_hub.calls[2][4] is False  # private, exist_ok=False
    assert fake_hub.calls[4][3] == ["README.md", "z-image-lora.safetensors", "images/sample_01.png"]
    fake_hub.calls.clear()
    fake_hub.state = {"exists": True, "private": False}
    _up(card, "me/old", None, True)
    assert "create_repo" not in [c[0] for c in fake_hub.calls] and fake_hub.calls[-1][0] == "create_commit"


def test_a_repo_made_after_the_check_or_with_another_visibility_gets_no_commit(job, fake_hub):
    card = modelcard.write_card(job, _opts(job))
    info = modelcard.confirm_info(card, "me/new", "t", True)
    # it appeared (public) between the last check and create_repo: 409, nothing committed
    fake_hub.state = {"exists": False, "private": None, "appear": True}
    with pytest.raises(modelcard.UploadFailed) as err:
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert err.value.outcome == modelcard.FAILED_NOTHING and "appeared" in str(err.value)
    assert ("create_repo", "me/new", "model", True, False) in fake_hub.calls
    assert "create_commit" not in [c[0] for c in fake_hub.calls]
    # created, but reading it back says public: no commit
    fake_hub.calls.clear()
    fake_hub.state = {"exists": False, "private": None, "create_as": False}
    with pytest.raises(modelcard.UploadFailed) as err:
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert err.value.outcome == modelcard.CREATED_NOTHING and "public" in str(err.value)
    assert "create_commit" not in [c[0] for c in fake_hub.calls]


def test_an_unclear_create_is_looked_up(job, fake_hub, monkeypatch):
    card = modelcard.write_card(job, _opts(job))
    info = modelcard.confirm_info(card, "me/new", "t", True)
    real_create = FakeApi.create_repo

    def timeout_after(self, *a, **k):  # made, then the answer was lost
        real_create(self, *a, **k)
        raise TimeoutError("read timed out")

    monkeypatch.setattr(FakeApi, "create_repo", timeout_after)
    with pytest.raises(modelcard.UploadFailed) as err:
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert err.value.outcome == modelcard.CREATED_NOTHING
    # not made: nothing
    fake_hub.state = {"exists": False, "private": None}
    monkeypatch.setattr(FakeApi, "create_repo", lambda self, *a, **k: (_ for _ in ()).throw(TimeoutError("t")))
    with pytest.raises(modelcard.UploadFailed) as err:
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert err.value.outcome == modelcard.FAILED_NOTHING
    # and the look-up fails too: may exist
    calls = {"n": 0}
    real_info = FakeApi.repo_info

    def info_then_fail(self, *a, **k):
        calls["n"] += 1
        if calls["n"] > 1:  # (the check before the upload works; the look-up after the failed create does not)
            raise ConnectionError("down")
        return real_info(self, *a, **k)

    monkeypatch.setattr(FakeApi, "repo_info", info_then_fail)
    with pytest.raises(modelcard.UploadFailed) as err:
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert err.value.outcome == modelcard.REPO_MAY_EXIST and "may exist" in str(err.value)
    assert "create_commit" not in [c[0] for c in fake_hub.calls]


def test_upload_is_bound_to_what_was_confirmed(job, fake_hub):
    card = modelcard.write_card(job, _opts(job))
    info = modelcard.confirm_info(card, "me/new", "t", True)
    assert info["exists"] is False and info["create_private"] is True
    assert [f[0] for f in info["files"]] == ["README.md", "z-image-lora.safetensors"]
    with pytest.raises(modelcard.CardError):  # no confirmation at all
        modelcard.upload_card(card, "me/new", "t", True)
    fake_hub.calls.clear()
    # the repo appeared (public) after a "new, private" confirm
    fake_hub.state = {"exists": True, "private": False}
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    # an existing private repo turned public
    fake_hub.state = {"exists": True, "private": True}
    info2 = modelcard.confirm_info(card, "me/old", "t", True)
    fake_hub.state = {"exists": True, "private": False}
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/old", "t", True, confirmed=info2)
    # the new repo's visibility changed from what was shown
    fake_hub.state = {"exists": False, "private": True}
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/new", "t", False, confirmed=info)
    # a file's size changed after the confirm
    (card / "README.md").write_text((card / "README.md").read_text(encoding="utf-8") + "\nmore text\n",
                                    encoding="utf-8")
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/new", "t", True, confirmed=info)
    assert not [c for c in fake_hub.calls if c[0] in ("create_repo", "create_commit")]


def test_upload_refuses_scan_problems_and_bad_manifests(job, fake_hub):
    card = modelcard.write_card(job, _opts(job))
    (card / "README.md").write_text((card / "README.md").read_text(encoding="utf-8") + "\nC:\\Users\\x\\y\n",
                                    encoding="utf-8")
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/new", "tok", True, confirmed={"files": []})
    assert fake_hub.calls == []
    card = modelcard.write_card(job, _opts(job))
    good = json.loads((card / "card.json").read_text(encoding="utf-8"))
    for bad in ({"format": "x"}, {"version": 2}, {"upload": ["../card/README.md"]}, {"upload": ["/etc/passwd"]},
                {"upload": ["a\\b"]}, {"upload": ["README.md", "missing.png"]}, {"upload": ["civitai.txt"]},
                {"upload": []}):
        (card / "card.json").write_text(json.dumps({**good, **bad}), encoding="utf-8")
        with pytest.raises(modelcard.CardError):
            modelcard.upload_card(card, "me/new", "tok", True, confirmed={"files": []})
    (card / "card.json").unlink()
    with pytest.raises(modelcard.CardError):
        modelcard.upload_card(card, "me/new", "tok", True, confirmed={"files": []})
    assert fake_hub.calls == []


# ---------------------------------------------------------------- fix round

def _best_lora(path: Path, extra=None):
    """A likeness "_best" LoRA: its header holds almost nothing."""
    meta = {"modelspec.architecture": "Z-Image", "ss_steps": "1000", "format": "pt", "rulztrainer_version": "4.30.1",
            "rulztrainer_alpha": "8", "likeness_best": "face 0.5", **(extra or {})}
    save_file({"w": np.ones((2, 2), dtype=np.float32)}, str(path), metadata=meta)


def _set_cfg(job, **kw):
    cfg = yaml.safe_load((job / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(kw)
    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def test_settings_and_base_model_fall_back_to_config(job):
    _set_cfg(job, network_type="lora", lora_rank=32, lora_alpha=16, optimizer="keel5", learning_rate=0.0003,
             lr_scheduler="cosine", steps=4000, batch_size=2, gradient_accumulation=4, resolution=768, seed=7,
             lora_ema=0.98, model_source="hf", model_path="PrunaAI/P-H3-Image")
    _best_lora(job / "best.safetensors")
    text, front = _readme(modelcard.write_card(job, _opts(job, source_lora="best.safetensors")))
    for needle in ("| Rank / factor | 32 |", "| Alpha | 8 |", "| Optimizer | keel5 |", "| Learning rate | 0.0003 |",
                   "| Scheduler | cosine |", "| Max steps | 4000 |", "| Batch size | 2 |",
                   "| Gradient accumulation | 4 |", "| Seed | 7 |", "(768, 768)", "| Weight average (EMA) | 0.98 |"):
        assert needle in text, needle
    assert front["base_model"] == "PrunaAI/P-H3-Image"
    assert "C:" not in text


def test_config_fallback_uses_the_network_size_key_and_never_a_path(job):
    _set_cfg(job, network_type="lokr", lokr_factor=8, lora_rank=64, model_source="files",
             model_path="C:\\models\\x", optimizer="C:\\bad\\path")
    _best_lora(job / "best.safetensors")
    text, front = _readme(modelcard.write_card(job, _opts(job, source_lora="best.safetensors")))
    assert "| Rank / factor | 8 |" in text and "LoKr" in text
    assert "base_model" not in front and "bad" not in text
    _set_cfg(job, model_source="files", model_path="PrunaAI/P-H3-Image")  # a hub id, but not used as a hub model
    assert "base_model" not in _readme(modelcard.write_card(job, _opts(job, source_lora="best.safetensors")))[1]
    _set_cfg(job, model_source="hf", model_path="C:\\models\\x")
    assert "base_model" not in _readme(modelcard.write_card(job, _opts(job, source_lora="best.safetensors")))[1]


def test_no_licence_omits_the_key_and_says_so(job):
    text, front = _readme(modelcard.write_card(job, _opts(job)))
    assert "license" not in front and "license_name" not in front
    assert "Licence: follows the base model's licence." in text
    _, front = _readme(modelcard.write_card(job, _opts(job, license_id="other", license_name="")))
    assert "license" not in front  # "other" without a name is never written
    _, front = _readme(modelcard.write_card(job, _opts(job, license_id="other", license_name="My terms",
                                                       license_link="https://example.org/terms")))
    assert front["license"] == "other" and front["license_name"] == "My terms"


def test_title_does_not_exempt_the_job_name(job):
    _set_cfg(job, datasets=[{"path": "C:\\data\\set_a"}])
    with pytest.raises(modelcard.CardError) as e:
        modelcard.write_card(job, _opts(job, title="Jane_Doe_v2 LoRA", repo_file="a.safetensors"))
    assert e.value.problems and all(p.level == "warn" for p in e.value.problems)
    assert modelcard.write_card(job, _opts(job, title="Jane_Doe_v2 LoRA", repo_file="a.safetensors",
                                           allow_job_name=True)).is_dir()


def test_scanner_knows_dataset_dir_and_other_dataset_keys(job):
    _set_cfg(job, datasets=[], dataset_dir="D:\\photos\\Maria_Lopez")
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, description="portraits of Maria Lopez", allow_job_name=True))
    _set_cfg(job, dataset_dir="", datasets=[{"path": "x", "caption_dir": "E:\\caps\\Tom_Smith_caps"}])
    with pytest.raises(modelcard.CardError):
        modelcard.write_card(job, _opts(job, description="Tom Smith caps", allow_job_name=True))


def test_header_allowlist_drops_unknown_keys(job):
    _lora(job / "odd.safetensors", 300, extra={"my_notes": "hello", "ss_note": "kept", "license_notice": "n",
                                               "likeness_best": "face 1", "random_key": "x"})
    card = modelcard.write_card(job, _opts(job, source_lora="odd.safetensors"))
    meta = modelcard.read_header(card / "z-image-lora.safetensors")
    assert "my_notes" not in meta and "random_key" not in meta
    assert meta["ss_note"] == "kept" and meta["likeness_best"] == "face 1" and meta["license_notice"] == "n"
    assert "modelspec.architecture" in meta and "rulztrainer_config" in meta


def test_urls_with_credentials_are_flagged_plain_links_are_not(job):
    card = modelcard.write_card(job, _opts(job))
    readme = card / "README.md"
    base = readme.read_text(encoding="utf-8")
    for bad in ("https://example.org/x?token=abcdef123", "see https://example.org/f?download=1&api_key=Zz9",
                "https://huggingface.co/hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2", "https://a.b/p?sig=Q1w2e3"):
        readme.write_text(base + "\n" + bad + "\n", encoding="utf-8")
        assert modelcard.privacy_scan(card, job), bad
    readme.write_text(base + "\nhttps://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x\n", encoding="utf-8")
    assert modelcard.privacy_scan(card, job) == []


def test_only_card_files_are_uploadable(job):
    card = modelcard.write_card(job, _opts(job, images=[job / "probes" / "step001000_face_1.png"]))
    good = json.loads((card / "card.json").read_text(encoding="utf-8"))
    (card / "extra.txt").write_text("notes", encoding="utf-8")
    (card / "images" / "notes.png").write_bytes(b"x")
    (card / "second.safetensors").write_bytes(b"x")
    for upload in (good["upload"] + ["extra.txt"], good["upload"] + ["images/notes.png"],
                   good["upload"] + ["second.safetensors"], [u for u in good["upload"] if u != "README.md"],
                   ["README.md", "images/sample_01.png"]):
        (card / "card.json").write_text(json.dumps({**good, "upload": upload}), encoding="utf-8")
        with pytest.raises(modelcard.CardError):
            modelcard.read_manifest(card)
        with pytest.raises(modelcard.CardError):
            modelcard.upload_list(card)
        assert modelcard.privacy_scan(card, job)
    (card / "card.json").write_text(json.dumps(good), encoding="utf-8")
    assert modelcard.upload_list(card)


def test_a_lora_saved_at_a_timestep_switch_claims_no_probe_of_its_step(tmp_path):
    folder = tmp_path / "myjob"
    folder.mkdir()
    _lora(folder / "myjob_000500.safetensors", 500)
    _lora(folder / "myjob_switch1_style_000500.safetensors", 500, extra={"rulztrainer_switch": "1"})
    rows = {d["name"]: d for d in modelcard.list_loras(folder)}
    assert rows["myjob_000500.safetensors"]["scored_step"] == 500
    switch = rows["myjob_switch1_style_000500.safetensors"]
    assert switch["step"] == 500 and switch["scored_step"] is None
