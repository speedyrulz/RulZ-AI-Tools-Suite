"""Config files in whatever an editor saved them as (4.156.0, after Fizgig's fix for --sample_prompts files): UTF-8
with or without a byte-order mark, UTF-16 (Notepad's "Unicode", PowerShell's > and Set-Content) and the ANSI code page
all load; adding the options a newer version has keeps the file in its own encoding."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402

TEXT = "job_name: café run\nsample_prompts:\n- a photo of ohwx, naïve style\n"
FORMS = {"utf-8": TEXT.encode("utf-8"), "utf-8-bom": b"\xef\xbb\xbf" + TEXT.encode("utf-8"),
         "utf-16": TEXT.encode("utf-16"), "cp1252": TEXT.encode("cp1252"),
         "crlf-cp1252": TEXT.replace("\n", "\r\n").encode("cp1252")}


@pytest.mark.parametrize("form", FORMS)
def test_every_form_loads(tmp_path, form):
    path = tmp_path / "c.yaml"
    path.write_bytes(FORMS[form])
    cfg = TrainConfig.load(path)
    assert cfg.job_name == "café run" and cfg.sample_prompts == ["a photo of ohwx, naïve style"]
    cfg, missing, unknown = TrainConfig.load_report(path)
    assert cfg.job_name == "café run" and "steps" in missing and unknown == []


@pytest.mark.parametrize("form, codec", [("utf-8", "utf-8"), ("utf-8-bom", "utf-8-sig"), ("utf-16", "utf-16"),
                                         ("cp1252", "cp1252")])
def test_added_options_keep_the_files_encoding(tmp_path, form, codec):
    path = tmp_path / "c.yaml"
    path.write_bytes(FORMS[form])
    cfg, missing, _ = TrainConfig.load_report(path)
    TrainConfig.append_missing(path, cfg, missing)
    raw = path.read_bytes()
    assert raw.startswith(FORMS[form])  if form != "utf-16" else raw.startswith(b"\xff\xfe")
    text = raw.decode(codec)
    assert text.startswith(TEXT) and "# Options added in a newer RulZ AI Trainer version" in text
    again, missing2, _ = TrainConfig.load_report(path)
    assert missing2 == [] and again.job_name == "café run"


def test_a_cp1252_file_gets_utf8_when_a_new_option_cannot_be_written_in_it(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_bytes(FORMS["cp1252"])
    cfg, missing, _ = TrainConfig.load_report(path)
    cfg.trigger_word = "\u4e2d"  # not in cp1252
    TrainConfig.append_missing(path, cfg, ["trigger_word"])
    text = path.read_bytes().decode("utf-8")
    assert text.startswith(TEXT) and "trigger_word: \u4e2d" in text
