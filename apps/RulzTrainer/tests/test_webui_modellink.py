"""The classic Train page's base model link: the link box in the form (saved, loaded, kept out of the path keys), the
Start and review refusals that use modellink.link_problem, Check's text, and the Civitai token box's actions (never
echoing the value, nothing saved from a page served from another machine). No network, no GPU."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import modellink  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

TOKEN = "abcd1234efgh5678IJKL9012mnop"  # 28 characters: a well-formed token for these tests
LINK = "https://civitai.com/models/101055?modelVersionId=128078"
HF_LINK = "https://huggingface.co/someone/some-repo/resolve/main/model_v1.safetensors"


@pytest.fixture
def token_home(tmp_path, monkeypatch):
    monkeypatch.setattr(modellink, "TOKEN_FILE", tmp_path / "civitai_token.json")
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    return tmp_path


def sdxl_cfg(**kw) -> TrainConfig:
    return TrainConfig(model_source="files", model_arch="sdxl", **kw)


# ---------------------------------------------------------------- the form


def test_the_link_is_saved_and_loaded_with_the_form():
    form = webui.headless_form()
    form.from_config(sdxl_cfg(transformer_link=HF_LINK))
    assert form.w["transformer_link"].value == HF_LINK
    cfg = form.to_config()
    assert cfg.transformer_link == HF_LINK
    assert cfg.to_dict()["transformer_link"] == HF_LINK  # what Save writes
    assert form.snapshot()["transformer_link"] == HF_LINK  # what the page keeps across a reload


def test_the_link_is_trimmed_and_ignored_with_the_huggingface_source():
    form = webui.headless_form()
    form.w["transformer_link"].value = f"  {LINK}  "
    assert form.to_config().transformer_link == LINK
    form.w["model_source"].value = webui.HF_SOURCE
    assert form.to_config().transformer_link == ""  # its box is hidden there: it must not block a Hugging Face run


def test_a_pasted_token_never_reaches_a_snapshot_or_the_config():
    form = webui.headless_form()
    form.w["transformer_link"].value = "https://civitai.com/api/download/models/128713?token=abcdef0123456789abcdef"
    assert "abcdef0123456789" not in str(form.snapshot())  # the page's saved state and drafts
    assert "abcdef0123456789" not in form.to_config().transformer_link


def test_a_link_is_not_a_path_key():
    assert "transformer_link" not in webui.HF_RUN_PATH_KEYS
    assert "transformer_file" in webui.HF_RUN_PATH_KEYS


def test_typing_a_link_beside_a_file_gives_the_either_or_message():
    msg = webui.link_clash_message(LINK, "C:/models/x.safetensors")
    assert msg and "not both" in msg
    assert msg == modellink.link_problem({"transformer_link": LINK, "transformer_file": "C:/models/x.safetensors"})
    assert webui.link_clash_message(LINK, "") == ""
    assert webui.link_clash_message("", "C:/models/x.safetensors") == ""


# ---------------------------------------------------------------- Start and the review


def test_start_refuses_a_link_with_the_problems_message(tmp_path):
    data = tmp_path / "photos"
    data.mkdir()
    cfg = sdxl_cfg(transformer_link=LINK, transformer_file=str(tmp_path / "x.safetensors"), dataset_dir=str(data))
    problem = modellink.link_problem(cfg)
    assert problem
    assert webui.start_training(cfg) == f"Not started: {problem}"


def test_the_review_lists_the_link_problem_as_an_error():
    cfg = sdxl_cfg(transformer_link=LINK, transformer_file="C:/models/x.safetensors")
    problem = modellink.link_problem(cfg)
    issues = webui.review_issues(cfg, None, None, 0)
    assert ("error", problem) in issues


def test_the_review_names_a_good_link_and_has_no_link_error():
    cfg = sdxl_cfg(transformer_link=HF_LINK)
    assert modellink.link_problem(cfg) is None
    issues = webui.review_issues(cfg, None, None, 0)
    assert not [t for level, t in issues if level == "error" and "link" in t.lower()]
    assert any(level == "info" and "model_v1.safetensors" in t for level, t in issues)


def test_the_model_line_names_the_linked_file():
    assert webui.model_review_text(sdxl_cfg(transformer_link=HF_LINK)) == "model_v1.safetensors (link)"
    pinned = modellink.normalize_link("civitai:128078")
    webui.LINK_NAMES[pinned] = "Some Checkpoint.safetensors"
    assert webui.model_review_text(sdxl_cfg(transformer_link=pinned)) == "Some Checkpoint.safetensors (link)"
    assert "Civitai version 128078" in webui.model_review_text(sdxl_cfg(transformer_link=LINK))


# ---------------------------------------------------------------- Check


def test_check_shows_name_size_and_source_and_returns_the_pinned_link(monkeypatch):
    source = {"kind": "civitai", "link": "https://civitai.com/api/download/models/128078?fileId=9", "name": "dream.safetensors",
              "size": 6_938_000_000, "sha256": "0" * 64, "model": "101055", "version": "128078",
              "base_model": "SDXL 1.0"}
    monkeypatch.setattr(modellink, "check_for_config", lambda cfg, **kw: source)
    ok, text, pinned = webui.check_link_config(sdxl_cfg(transformer_link=LINK))
    assert ok and pinned == source["link"]
    assert "dream.safetensors" in text and "6.9 GB" in text and "101055" in text and "SDXL 1.0" in text
    assert webui.LINK_NAMES[source["link"]] == "dream.safetensors"
    hf = {"kind": "hf", "link": HF_LINK, "name": "m.safetensors", "size": 2_000_000_000, "repo_id": "a/b",
          "commit": "0123456789abcdef0123456789abcdef01234567"}
    assert "a/b @ 01234567" in webui.link_source_text(hf)


def test_check_shows_a_refusal_as_its_message(monkeypatch):
    def refuse(cfg, **kw):
        raise modellink.LinkError("That Civitai model is a LoRA, not a base model (Checkpoint).")

    monkeypatch.setattr(modellink, "check_for_config", refuse)
    assert webui.check_link_config(sdxl_cfg(transformer_link=LINK)) == (
        False, "That Civitai model is a LoRA, not a base model (Checkpoint).", "")


# ---------------------------------------------------------------- the Civitai token box


def test_save_and_clear_use_modellink_and_never_echo_the_value(token_home):
    assert webui.civitai_token_line() == "Civitai token: not set"
    ok, msg = webui.save_civitai_token_action(TOKEN, remote=False)
    assert ok and TOKEN not in msg
    assert modellink.civitai_token_status() == {"set": True, "from": "saved"}
    assert webui.civitai_token_line() == "Civitai token: saved on this PC"
    assert TOKEN not in webui.civitai_token_line()
    ok, msg = webui.clear_civitai_token_action(remote=False)
    assert ok and TOKEN not in msg
    assert modellink.civitai_token_status() == {"set": False, "from": None}
    assert webui.civitai_token_line() == "Civitai token: not set"


def test_a_malformed_token_is_refused_without_repeating_it(token_home):
    bad = "short secret value"
    ok, msg = webui.save_civitai_token_action(bad, remote=False)
    assert not ok and bad not in msg
    assert modellink.civitai_token_status()["set"] is False


def test_the_status_line_says_when_the_token_comes_from_the_environment(token_home, monkeypatch):
    monkeypatch.setenv("CIVITAI_TOKEN", TOKEN)
    line = webui.civitai_token_line()
    assert line == "Civitai token: from CIVITAI_TOKEN" and TOKEN not in line


def test_a_page_served_from_another_machine_saves_and_clears_nothing(token_home, monkeypatch):
    calls = []
    monkeypatch.setattr(modellink, "save_civitai_token", lambda t: calls.append(("save", t)))
    monkeypatch.setattr(modellink, "clear_civitai_token", lambda: calls.append(("clear",)))
    ok, msg = webui.save_civitai_token_action(TOKEN, remote=True)
    assert not ok and msg == webui.CIVITAI_REMOTE_PAGE_NOTE and TOKEN not in msg
    ok, msg = webui.clear_civitai_token_action(remote=True)
    assert not ok and msg == webui.CIVITAI_REMOTE_PAGE_NOTE
    assert calls == []
    assert not (token_home / "civitai_token.json").exists()


def test_the_remote_page_guard_uses_the_same_check_as_the_hugging_face_dialog(monkeypatch):
    monkeypatch.setattr(webui, "is_local_viewer", lambda request: False)
    assert webui.hf_page_is_remote(object()) is True
    monkeypatch.setattr(webui, "is_local_viewer", lambda request: True)
    assert webui.hf_page_is_remote(object()) is False
    assert webui.hf_page_is_remote(None) is False


# ---------------------------------------------------------------- the Wizard


def test_the_wizard_carries_the_link_in_the_config_it_builds():
    form = webui.headless_form()  # the Wizard edits this same Form (its controls are bound to its widgets)
    form.w["transformer_link"].value = HF_LINK
    cfg = form.to_config()
    assert cfg.transformer_link == HF_LINK
    assert webui.model_review_text(cfg) == "model_v1.safetensors (link)"  # the review's Model row
    form.w["model_source"].value = webui.HF_SOURCE
    assert form.to_config().transformer_link == ""  # only with the single-file source


def test_the_wizard_review_and_start_refuse_with_the_link_problem(tmp_path):
    form = webui.headless_form()
    form.w["transformer_link"].value = LINK
    form.w["transformer_file"].value = "C:/models/x.safetensors"
    cfg = form.to_config()
    cfg.dataset_dir = str(tmp_path)  # (a folder that exists: the dataset check comes first)
    problem = modellink.link_problem(cfg)
    assert problem
    assert ("error", problem) in webui.review_issues(cfg, "character", None, 0)  # the wizard's last page
    assert webui.start_training(cfg).endswith(problem)  # Start from the wizard goes through the same check


def test_the_wizard_has_the_link_box_after_the_file_and_the_guarded_token_box():
    import inspect

    assert hasattr(webui.Wizard, "model_link_setting")
    assert "self.model_link_setting()" in inspect.getsource(webui.Wizard)
    src = inspect.getsource(webui.Wizard.model_link_setting)
    assert '"transformer_link"' in src and "check_link_config" in src and "run.io_bound" in src
    assert "hf_page_is_remote" in src and "CIVITAI_REMOTE_PAGE_NOTE" in src
    assert "save_civitai_token_action(typed, remote)" in src and "clear_civitai_token_action(remote)" in src
    assert "LINK_TIP" in src and "LINK_PLACEHOLDER" in src
