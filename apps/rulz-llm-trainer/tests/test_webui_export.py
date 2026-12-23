"""The Export page's helpers: copy without overwriting, LLM Suite's settings, the check's numbers, the settings file."""
import json
from pathlib import Path

import pytest

from rulzllm.webui import export_page, settings as ws
from rulzllm.webui.train_page import (advice_lines, fit_summary, flatten_pairs, memory_text, plan_summary)


def test_copy_never_overwrites(tmp_path):
    src = tmp_path / "adapter-lora-f32.gguf"
    src.write_bytes(b"GGUF-one")
    dst = tmp_path / "models"
    first = export_page.copy_unique(src, dst)  # the folder is made
    assert first == dst / "adapter-lora-f32.gguf" and first.read_bytes() == b"GGUF-one"
    src.write_bytes(b"GGUF-two")
    second = export_page.copy_unique(src, dst)
    third = export_page.copy_unique(src, dst)
    assert second.name == "adapter-lora-f32-2.gguf" and third.name == "adapter-lora-f32-3.gguf"
    assert first.read_bytes() == b"GGUF-one" and second.read_bytes() == third.read_bytes() == b"GGUF-two"
    assert not list(dst.glob("*.part"))


def test_copy_of_a_missing_file_leaves_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_page.copy_unique(tmp_path / "nope.gguf", tmp_path / "models")
    assert not (tmp_path / "models").exists() or not list((tmp_path / "models").iterdir())


def test_llm_suite_models_dir_is_read_from_its_settings(tmp_path):
    appdata = tmp_path / "Roaming"
    (appdata / "RulZ LLM Suite").mkdir(parents=True)
    assert ws.suite_models_dir(appdata) is None  # no file
    (appdata / "RulZ LLM Suite" / "settings.json").write_text(json.dumps({"modelsDir": "D:/models"}), encoding="utf-8")
    assert ws.suite_models_dir(appdata) == Path("D:/models")
    s = ws.Settings()
    assert ws.default_copy_folder(s, appdata) == str(Path("D:/models"))
    s.models_dir = "E:/override"  # the override in Settings wins
    assert ws.default_copy_folder(s, appdata) == str(Path("E:/override"))
    (appdata / "RulZ LLM Suite" / "settings.json").write_text("{broken", encoding="utf-8")
    assert ws.suite_models_dir(appdata) is None
    (appdata / "RulZ LLM Suite" / "settings.json").write_text(json.dumps({"modelsDir": 5}), encoding="utf-8")
    assert ws.suite_models_dir(appdata) is None
    assert ws.default_copy_folder(ws.Settings(), appdata) == ""


def test_settings_round_trip_and_bad_files(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path))
    assert ws.app_dir() == tmp_path
    assert ws.load().theme == "dark" and ws.load().effective_output_dir() == tmp_path / "output"
    runs = str(tmp_path / "runs")  # absolute on every system (D:/runs is not on Linux)
    s = ws.Settings(theme="light", output_dir=runs, llama_cpp_dir="D:/llama.cpp", models_dir="D:/m")
    ws.save(s)
    assert ws.load() == s
    (tmp_path / ws.SETTINGS_FILE).write_text("[1, 2]", encoding="utf-8")
    assert ws.load() == ws.Settings()
    (tmp_path / ws.SETTINGS_FILE).write_text(json.dumps({"theme": "purple", "bogus": "x", "output_dir": 5}), encoding="utf-8")
    loaded = ws.load()
    assert loaded.theme == "dark" and loaded.output_dir == ""
    # llama.cpp: the choice in Settings, else the clone next to the app, else nothing
    assert ws.Settings().effective_llama_cpp_dir() is None
    (tmp_path / "llama.cpp").mkdir()
    assert ws.Settings().effective_llama_cpp_dir() is None  # a folder without the converters (a failed clone)
    (tmp_path / "llama.cpp" / "convert_lora_to_gguf.py").write_text("", encoding="utf-8")
    assert ws.Settings().effective_llama_cpp_dir() is None  # one converter is not enough
    (tmp_path / "llama.cpp" / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    assert ws.Settings().effective_llama_cpp_dir() == str(tmp_path / "llama.cpp")
    assert ws.Settings(llama_cpp_dir="D:/x").effective_llama_cpp_dir() == str(Path("D:/x"))


def test_check_lines_show_the_verdict_and_the_three_numbers():
    lines = export_page.check_lines({"passed": True, "gap": 2.23e-4, "G": 2.17e-4, "effect": 2.73, "gap_limit": 4.34e-4,
                                     "effect_min": 2.17e-2})
    assert lines[0].startswith("Logits check passed")
    assert "2.23e-04" in lines[1] and "4.34e-04" in lines[1]
    assert "2.17e-04" in lines[2] and "2.73e+00" in lines[3]
    assert export_page.check_lines({"passed": False})[0].startswith("Logits check FAILED")
    assert export_page.check_lines(None) == []


def test_gguf_options_and_exportable_runs(tmp_path):
    run = tmp_path / "out" / "r1"
    (run / "checkpoints" / "step-3").mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"state": "done", "step": 3, "steps": 3}), encoding="utf-8")
    assert [r["name"] for r in export_page.exportable_runs(tmp_path / "out")] == []  # no complete checkpoint
    (run / "checkpoints" / "step-3" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert [r["name"] for r in export_page.exportable_runs(tmp_path / "out")] == ["r1"]
    assert export_page.run_checkpoint_options(run) == {3: "step 3"}
    (run / "export").mkdir()
    (run / "export" / "r1-step3-lora-f32.gguf").write_bytes(b"x")
    assert list(export_page.gguf_options(run).values())[0].startswith("r1-step3-lora-f32.gguf")
    assert export_page.run_wants_check(run) is True
    (run / "config.yaml").write_text("export: {gguf: true, logits_check: false}\n", encoding="utf-8")
    assert export_page.run_wants_check(run) is False


def test_memory_is_shown_as_numbers_against_the_limit():
    assert memory_text(12.63, 14.8) == "12.6 of 14.8 GiB"
    assert memory_text(12.63) == "12.6 GiB" and memory_text(None, 14.8) == "-" and memory_text("x", 14.8) == "-"


def test_fit_summary_and_plan_summary():
    fit = {"fits": True, "card": "RTX 5060 Ti", "free_gb": 15.1, "vram_limit_gb": 14.8, "capacity_gb": 14.8,
           "kept_blocks": 1, "peak_gb": 12.63, "peak_reserved_gb": 13.46, "seconds_per_step": 27.5, "tokens": 16384,
           "advice": ["Fits with 2.2 GiB to spare."]}
    s = fit_summary(fit)
    assert s["allocated"] == "12.6 of 14.8 GiB" and s["reserved"] == "13.5 of 14.8 GiB"
    assert s["advice"] == ["Fits with 2.2 GiB to spare."] and round(s["tokens_per_s"]) == 596
    out_of_memory = fit_summary({"fits": False, "advice": "Lower max_tokens or turn on block swap."})
    assert out_of_memory["fits"] is False and out_of_memory["advice"] == ["Lower max_tokens or turn on block swap."]
    assert fit_summary(None) is None
    failed = fit_summary({"ok": False, "fits": None, "error": "FileNotFoundError: model folder is missing"})
    assert failed["error"] == "FileNotFoundError: model folder is missing" and failed["fits"] is None
    oom = fit_summary({"ok": True, "fits": False, "oom": {"phase": "backward", "error": "CUDA out of memory"},
                       "advice": ["Lower max_tokens."], "peak_gb": None})
    assert oom["oom"] == "Ran out of GPU memory during backward: CUDA out of memory" and oom["allocated"] == "-"
    real = {"ok": True, "family": "qwen3", "layers": 36, "hidden": 4096, "params_b_text": 8.19, "max_tokens": 16384,
            "base_format": "int8", "budget_gb": 3.19, "budget_source": "memory.vram_limit_gb (card 0 has 3.19 GiB free)",
            "per_format": {"int8": {"weights_gb": 8.79, "peak_gb_estimate": 12.46, "card_gb_estimate": 13.47,
                                    "pinned_ram_gb": 4.5, "fits_one_card": False},
                           "4bit": {"weights_gb": 5.96, "peak_gb_estimate": 9.62, "card_gb_estimate": 10.57,
                                    "pinned_ram_gb": 4.5, "fits_one_card": True}},
            "suggestion": {"base_format": None, "max_tokens": None, "fits": False, "reason": "no base format fits"},
            "cards": [{"index": 1, "name": "RTX 4060 Ti", "total_gb": 16.0, "free_gb": 14.38,
                       "fits": {"int8": True, "4bit": True, "bf16": False}}],
            "confidence": "medium", "warnings": ["a warning"], "note": "estimate; Check fit on the GPU measures it"}
    p = plan_summary(real)
    assert p["fits"] is False and plan_summary(real, "4bit")["fits"] is True  # the verdict is for the run's format
    labels = dict(p["rows"])
    assert labels["Model"] == "qwen3, 36 layers, hidden 4096, 8.19B parameters"
    assert labels["Settings"] == "int8, up to 16,384 tokens" and labels["Memory budget"].startswith("3.19 GiB (")
    assert labels["int8"].startswith("weights 8.8 GiB, peak about 12.5 GiB allocated (13.5 GiB on the card)")
    assert labels["int8"].endswith("does not fit") and labels["4bit"].endswith(": fits")
    assert labels["Card 1"] == "RTX 4060 Ti, 14.4 of 16.0 GiB free; fits: int8, 4bit"
    assert p["suggestion"] == "Suggestion: no base format fits" and "a warning" in p["advice"]
    assert p["caption"] == "An estimate; Check fit on the GPU measures it." and not any("estimate;" in a for a in p["advice"])
    fits = plan_summary({**real, "suggestion": {"base_format": "int8", "max_tokens": 16384, "fits": True,
                                                "reason": "the config fits as it is"}})
    assert fits["suggestion"] == "Suggestion: int8 at 16,384 tokens (the config fits as it is)"
    assert plan_summary({"ok": False, "error": "no config.json"})["rows"][0][1] == "no config.json"
    generic = plan_summary({"estimate": {"weights_gb": 8.94}, "free_gb": 15.1, "fits": True, "advice": ["ok"]})
    assert generic["fits"] is True and ("Estimate: Weights", "8.9 GiB") in generic["rows"] and generic["advice"] == ["ok"]
    assert flatten_pairs({"a_gb": 1.234, "n": 5, "x": None, "t": True, "l": [1, 2]}) == [
        ("A", "1.2 GiB"), ("N", "5"), ("T", "yes"), ("L", "1, 2")]
    assert advice_lines(None) == [] and advice_lines(["a", "", "b"]) == ["a", "b"]


def test_copy_never_touches_an_existing_part_file(tmp_path):
    src = tmp_path / "x.gguf"
    src.write_bytes(b"new")
    dst = tmp_path / "models"
    dst.mkdir()
    (dst / "x.gguf.part").write_bytes(b"someone else's")
    out = export_page.copy_unique(src, dst)
    assert out.name == "x.gguf" and out.read_bytes() == b"new"
    assert (dst / "x.gguf.part").read_bytes() == b"someone else's"
    assert sorted(p.name for p in dst.iterdir()) == ["x.gguf", "x.gguf.part"]


def test_copy_does_not_overwrite_a_file_created_after_the_name_was_chosen(tmp_path, monkeypatch):
    src = tmp_path / "x.gguf"
    src.write_bytes(b"new")
    dst = tmp_path / "models"
    dst.mkdir()
    real = export_page._move_no_replace
    calls = []

    def racing(tmp, dest):
        if not calls:  # another process creates the destination just before the move
            dest.write_bytes(b"theirs")
        calls.append(dest.name)
        real(tmp, dest)

    monkeypatch.setattr(export_page, "_move_no_replace", racing)
    out = export_page.copy_unique(src, dst)
    assert calls == ["x.gguf", "x-2.gguf"] and out.name == "x-2.gguf" and out.read_bytes() == b"new"
    assert (dst / "x.gguf").read_bytes() == b"theirs"
    assert not list(dst.glob("*.part"))


def test_copy_removes_its_temp_file_on_failure(tmp_path, monkeypatch):
    src = tmp_path / "x.gguf"
    src.write_bytes(b"new")
    dst = tmp_path / "models"
    monkeypatch.setattr(export_page, "_move_no_replace", lambda tmp, dest: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        export_page.copy_unique(src, dst)
    assert list(dst.iterdir()) == []
    monkeypatch.undo()
    monkeypatch.setattr(export_page.shutil, "copyfileobj", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        export_page.copy_unique(src, dst)
    assert list(dst.iterdir()) == []


def test_data_check_log_box_shows_progress_not_the_report_json():
    from rulzllm.webui.data_page import progress_lines

    out = 'reading train.jsonl\ntokenizing 12 rows\n{\n  "settings": {},\n  "sources": [{"task": "s1-keygen-000"}]\n}\n'
    assert progress_lines(out) == "reading train.jsonl\ntokenizing 12 rows"
    assert progress_lines('{"a": 1}') == "" and progress_lines("") == ""
    many = "\n".join(f"line {i}" for i in range(30))
    assert progress_lines(many, 5).splitlines() == [f"line {i}" for i in range(25, 30)]


def test_llama_cpp_hint_names_the_installer_not_a_bat_file():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "rulzllm" / "webui" / "settings_page.py").read_text(encoding="utf-8")
    assert "made by the installer" in text and "install.bat" not in text
