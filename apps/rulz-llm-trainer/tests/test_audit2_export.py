"""Regression tests for the second audit's export, task scores and compare findings (33, 35-41, 43-46; each test names its
finding). The parts that need a page in NiceGUI's simulation are in test_webui_audit2_export.py."""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rulzllm import taskscores
from rulzllm.export import ExportError, gguf, logits
from rulzllm.export import __main__ as cli
from rulzllm.webui import compare_page, export_page
from test_export_cli import make_job
from test_export_support import make_peft_adapter, write_fake_llama
from test_suite_client import client_for, fake, job, no_real_suite_settings  # noqa: F401  (fixtures)

APP = Path(__file__).resolve().parents[1]
NAME = "run-step3-lora-f32"


def scores(fake, job, **kw):  # noqa: F811
    log: list[str] = []
    args = {"model": "qwen3-8b-q8_0", "adapter": NAME, "set_id": "fresh-1", "client": client_for(fake), "poll": 0.001,
            "log": log.append, **kw}
    return taskscores.run_taskscores(job, **args), log


def posts(fake) -> list[str]:  # noqa: F811
    return [c[1] for c in fake.calls if c[0] == "POST"]


# ---------- 33: the latest verdict belongs to the latest GGUF ----------

@pytest.mark.parametrize("second", ["cannot run", "off", "conversion fails"])
def test_33_a_new_gguf_does_not_keep_the_old_verdict(tiny_model_dir, tmp_path, monkeypatch, second):
    run = make_job(tmp_path, tiny_model_dir, write_fake_llama(tmp_path / "ll"))
    peft = make_peft_adapter(tiny_model_dir, run / "export" / "peft")
    passed = {"passed": True, "gap": 1e-4, "G": 1e-4, "effect": 1.0}
    monkeypatch.setattr(logits, "logits_check", lambda *a, **k: passed)
    latest = run / "export" / "logits_check.json"
    cli.export_job(run, 150, peft_dir=peft, do_gguf=True, do_check=True, log=lambda *_: None)
    assert json.loads(latest.read_text(encoding="utf-8")) == passed
    # the PEFT-only call that comes first at the end of a run writes no GGUF: the verdict still fits the newest one
    cli.export_job(run, 300, peft_dir=peft, do_gguf=False, do_check=False, log=lambda *_: None)
    assert latest.is_file()

    def fail(*a, **k):
        raise ExportError("needs 32 GiB of free RAM")

    if second == "off":
        cli.export_job(run, 300, peft_dir=peft, do_gguf=True, do_check=False, log=lambda *_: None)
    else:
        monkeypatch.setattr(*((logits, "logits_check") if second == "cannot run" else (cli, "to_gguf")), fail)
        with pytest.raises(ExportError, match="32 GiB"):
            cli.export_job(run, 300, peft_dir=peft, do_gguf=True, do_check=True, log=lambda *_: None)
    assert not latest.exists()
    assert (run / "export" / "logits_check-step150.json").is_file()  # the step's own record stays


# ---------- 35: the adapter scored is the file that was selected ----------

def export_file(job, data=b"NEW##") -> Path:  # noqa: F811
    path = job / "exports" / "step-3-x" / f"{NAME}.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


def choice(name=NAME, size: int | None = 5, folder="") -> dict:
    return {"id": f"{folder}{name}.gguf", "name": name, **({} if size is None else {"size_bytes": size})}


def test_35_an_old_adapter_of_the_same_name_is_not_scored_instead(fake, job):  # noqa: F811
    new = export_file(job)
    fake.adapters = [choice(size=9999), choice(f"{NAME}-2")]
    doc, _log = scores(fake, job, adapter=str(new))
    assert doc["adapter_name"] == f"{NAME}-2" and doc["adapter"]["adapters"][0]["name"] == f"{NAME}-2"


def test_35_the_export_that_was_never_copied_is_refused_before_anything_runs(fake, job):  # noqa: F811
    new = export_file(job)
    fake.adapters = [choice(size=9999), choice(f"{NAME}-other")]
    with pytest.raises(taskscores.TaskScoresError, match="Copy this export") as e:
        scores(fake, job, adapter=str(new))
    assert e.value.code == 3 and posts(fake) == []


def test_35_files_of_one_size_are_told_apart_by_content(fake, job, tmp_path):  # noqa: F811
    new = export_file(job)
    models = tmp_path / "models"
    models.mkdir()
    (models / f"{NAME}.gguf").write_bytes(b"OLD##")
    (models / f"{NAME}-2.gguf").write_bytes(b"NEW##")
    settings = tmp_path / "appdata" / "RulZ LLM Suite" / "settings.json"
    settings.parent.mkdir(parents=True)
    port = int(fake.url.rsplit(":", 1)[1])
    settings.write_text(json.dumps({"modelsDir": str(models), "apiServer": {"port": port}}), encoding="utf-8")
    model = {"id": "qwen3-8b-q8_0", "name": "q"}
    fake.adapters = [choice(), choice(f"{NAME}-2")]
    assert taskscores.pick_adapter(client_for(fake), model, str(new)) == f"{NAME}-2"
    fake.adapters = [choice()]
    with pytest.raises(taskscores.TaskScoresError, match="Copy this export"):
        taskscores.pick_adapter(client_for(fake), model, str(new))
    # an LLM Suite at another address: this PC's models folder says nothing about it, the name and size decide
    settings.write_text(json.dumps({"modelsDir": str(models), "apiServer": {"port": port % 65535 + 1}}), encoding="utf-8")
    assert taskscores.pick_adapter(client_for(fake), model, str(new)) == NAME


def test_35_unknown_content_goes_on_and_says_so_and_plain_names_work_as_before(fake, job):  # noqa: F811
    new = export_file(job)
    for size in (5, None):  # the same size without a readable folder; an LLM Suite that gives no sizes
        fake.adapters = [choice(size=size)]
        doc, log = scores(fake, job, adapter=str(new))
        assert doc["adapter_name"] == NAME and any("could not be compared" in line for line in log)
    fake.adapters = [choice(NAME.upper(), size=9999)]
    doc, log = scores(fake, job, adapter=NAME)
    assert doc["adapter_name"] == NAME.upper() and not any("could not be compared" in line for line in log)


# ---------- 36: Stop during the last try of the base run ----------

@pytest.mark.parametrize("seen", ["in a poll", "only by the marker"])
def test_36_a_stop_in_the_last_try_of_the_base_run_does_not_start_the_adapter_run(fake, job, tmp_path, seen):  # noqa: F811
    """LLM Suite ends such a run as `done`: no try is left pending."""
    out = tmp_path / "s" / "scores-1.json"
    marker = out.with_suffix(".stop")
    fake.polls = 3
    view = fake.view
    if seen == "in a poll":
        fake.view = lambda b: {**view(b), "stopping": "after" if b["polls"] == 2 else None}
    else:
        fake.on_get_batch = lambda _bid, n: marker.touch() if n == 2 else None
    with pytest.raises(taskscores.TaskScoresError, match="Stopped after the base run") as e:
        scores(fake, job, out=out)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert e.value.code == 5 and fake.order == ["run1"]
    assert doc["status"] == "stopped" and doc["base"]["status"] == "done" and doc["active_batch_id"] is None
    assert not marker.exists()


def test_36_a_marker_left_by_an_earlier_run_is_cleared(fake, job, tmp_path):  # noqa: F811
    out = tmp_path / "scores-1.json"
    out.with_suffix(".stop").touch()
    doc, _log = scores(fake, job, out=out)
    assert doc["status"] == "done" and fake.order == ["run1", "run2"] and not out.with_suffix(".stop").exists()


# ---------- 37, 38: the compare page's readers ----------

def test_37_answers_with_unicode_line_separators_stay_on_the_page(tmp_path):
    folder = tmp_path / "probes"
    folder.mkdir()
    rows = [{"id": i, "answer": f"one{sep}two"} for i, sep in (("a", " "), ("b", "\u2028"), ("c", "\u2029"), ("d", "\x85"))]
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    for raw in (text, text.replace("\n", "\r\n")):
        (folder / "step-5.jsonl").write_bytes(raw.encode("utf-8"))
        assert list(compare_page.read_probes(tmp_path, 5).values()) == rows


def test_38_a_probes_file_that_is_not_utf8_gives_no_prompts(tmp_path):
    probes = tmp_path / "p.jsonl"
    probes.write_bytes('{"id": "a", "prompt": "hi"}\n'.encode("utf-16"))
    (tmp_path / "config.yaml").write_text(json.dumps({"eval": {"probes": str(probes)}}), encoding="utf-8")
    assert compare_page.read_probe_prompts(tmp_path) == {}
    assert "could not be read" in compare_page.prompts_note(tmp_path, {})


# ---------- 39: the export page's look at the config ----------

@pytest.mark.parametrize("text", ["export: [\n", "export: 5\n", "- a\n"])
def test_39_a_broken_config_leaves_the_check_on(tmp_path, text):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    assert export_page.run_wants_check(tmp_path) is True


# ---------- 40: two files of one name ----------

@pytest.mark.parametrize("asked", [NAME, NAME.upper()])
def test_40_two_files_of_one_name_are_refused_before_the_base_run(fake, job, asked):  # noqa: F811
    fake.adapters = [choice(folder="a/"), choice(folder="b/")]
    with pytest.raises(taskscores.TaskScoresError, match="more than one adapter file") as e:
        scores(fake, job, adapter=asked)
    assert e.value.code == 3 and f"a/{NAME}.gguf, b/{NAME}.gguf" in str(e.value) and posts(fake) == []


# ---------- 41: enginePath as the exe itself ----------

def test_41_engine_path_may_be_the_exe_itself(tmp_path, monkeypatch):
    monkeypatch.delenv("RULZ_LLAMA_PERPLEXITY", raising=False)
    monkeypatch.setattr(gguf, "APP_LLAMA_CPP", None)
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "llama-server.exe").touch()
    (engine / "llama-perplexity.exe").touch()
    settings = tmp_path / "RulZ LLM Suite" / "settings.json"
    settings.parent.mkdir()
    for value in (engine, engine / "llama-server.exe"):
        settings.write_text(json.dumps({"enginePath": str(value)}), encoding="utf-8")
        assert gguf.suite_engine_path(tmp_path) == engine
        found = gguf.find_llama_cpp(appdata=tmp_path, fallback=None)
        assert found.find_binary() == engine / "llama-perplexity.exe"


# ---------- 43: a target without hard links ----------

@pytest.mark.skipif(sys.platform == "win32", reason="Windows renames instead")
def test_43_copy_to_a_file_system_without_hard_links_or_modes(tmp_path, monkeypatch):
    def refused(*a, **k):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    src, dst = tmp_path / "a.gguf", tmp_path / "usb"
    src.write_bytes(b"adapter")
    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(export_page.shutil, "copymode", refused)
    assert [export_page.copy_unique(src, dst).name for _ in range(2)] == ["a.gguf", "a-2.gguf"]
    assert sorted(p.name for p in dst.iterdir()) == ["a-2.gguf", "a.gguf"]
    assert all(p.read_bytes() == b"adapter" for p in dst.iterdir())
    taken = dst / "taken.gguf"  # a name another process took since the look: never replaced
    taken.write_bytes(b"theirs")
    with pytest.raises(FileExistsError):
        export_page._move_no_replace(src, taken)
    assert taken.read_bytes() == b"theirs"
    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError):
        export_page.copy_unique(src, dst)
    assert sorted(p.name for p in dst.iterdir()) == ["a-2.gguf", "a.gguf", "taken.gguf"]  # no empty claim, no .part


# ---------- 44: LLM Suite's limits ----------

@pytest.mark.parametrize("bad", [{"attempts": 11}, {"attempts": 0}, {"minutes_per_task": 1440.5}, {"minutes_per_task": 0},
                                 {"minutes_per_task": float("nan")}, {"max_tasks": -1}, {"max_tasks": 100001},
                                 {"per_family": 51}])
def test_44_options_llm_suite_refuses_are_refused_before_a_set_is_made(fake, job, bad):  # noqa: F811
    with pytest.raises(taskscores.TaskScoresError, match=r"must be (from|above)"):
        scores(fake, job, set_id=None, **bad)
    assert fake.calls == [] and not (job / "taskscores").exists()


def test_44_the_limits_themselves_are_fine(fake, job):  # noqa: F811
    doc, _log = scores(fake, job, attempts=10, minutes_per_task=1440, max_tasks=100000, per_family=99)  # (a given set)
    assert doc["status"] == "done"


# ---------- 45: a check that could not tell ----------

def test_45_a_too_small_effect_is_not_called_a_mismatch():
    small = logits.judge(1e-5, 1e-5, 0.005, 2.4e-4)
    assert small["passed"] is False
    first = export_page.check_lines(small)[0]
    assert "changes the model too little" in first and "does not match" not in first
    real = logits.judge(1e-5, 0.5, 3.0, 2.4e-4)
    for check in (real, {**small, "gap": float("nan")}, {"passed": False}):
        assert "does not match" in export_page.check_lines(check)[0]


# ---------- 46: the export command's errors and output ----------

def test_46_a_broken_config_is_a_sentence_not_a_traceback(tmp_path):
    run = tmp_path / "j"
    (run / "checkpoints" / "step-5").mkdir(parents=True)
    (run / "config.yaml").write_text("name: [\n", encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "rulzllm.export", str(run), "--step", "5", "--gguf"], cwd=str(APP),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode == 1 and "export failed: ConfigError" in p.stderr and "is not valid" in p.stderr and "Traceback" not in p.stderr


def test_46_disk_value_and_safetensors_errors_too(tmp_path, monkeypatch, capsys):
    from rulzllm.config import ConfigError
    from safetensors import SafetensorError

    for error in (OSError(errno.ENOSPC, "No space left on device"), ValueError("odd layout"), ConfigError("bad key"),
                  SafetensorError("truncated")):
        def broken(*a, _e=error, **k):
            raise _e

        monkeypatch.setattr(cli, "export_job", broken)
        assert cli.main([str(tmp_path), "--out", str(tmp_path / "o")]) == 1
        assert f"export failed: {type(error).__name__}: " in capsys.readouterr().err


def test_46_a_path_outside_the_code_page_does_not_end_a_redirected_export(tmp_path):
    """Redirected output on a Western Windows is cp1252."""
    code = ("import sys; from rulzllm.export import __main__ as m\n"
            "m.export_job = lambda *a, **k: {'out_dir': '\\u043f\\u0443\\u0442\\u044c', 'logits_check': None}\n"
            f"sys.exit(m.main(['x', '--out', {str(tmp_path)!r}]))")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(APP), capture_output=True,
                       env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert rb"export: wrote \u043f" in p.stdout
