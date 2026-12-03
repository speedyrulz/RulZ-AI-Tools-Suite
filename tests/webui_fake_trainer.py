"""A stand-in for the processes the WebUI starts, following the status.json / STOP contract (no torch, no model).

    python webui_fake_trainer.py <job dir> quick [resume]    write a done status and exit
    python webui_fake_trainer.py <job dir> wait [resume]     write a training status, wait for STOP, write "stopped"
    python webui_fake_trainer.py <job dir> refuse            print a refusal to stderr and exit 1 (no status written)
    python webui_fake_trainer.py <job dir> report            write report.json (what rulzllm.prepare --out writes)
    python webui_fake_trainer.py <job dir> fit               write fit.json (what --fit-check --out writes)
    python webui_fake_trainer.py <job dir> plan              print log lines, then one JSON object (rulzllm.fitplan)
    python webui_fake_trainer.py <job dir> export            write an export folder (peft, gguf, logits_check.json)
"""
import json
import os
import sys
import time
from pathlib import Path

job = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "quick"
resumed = len(sys.argv) > 3 and sys.argv[3] == "resume"


def write(state, step, steps=10, **extra):
    tmp = job / "status.json.tmp"
    data = {"version": 1, "job": job.name, "state": state, "step": step, "steps": steps, "loss": 0.9,
            "avg_loss": 0.9, "lr": 1e-4, "losses": [[1, 1.0], [max(step, 1), 0.9]], "held_out": [[0, 1.4], [step, 1.0]],
            "checkpoints": [], "exports": {}, "started": time.time(), "updated": time.time(), "eta_seconds": None,
            "peak_vram_gb": 1.0, "error": None, **extra}
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, job / "status.json")


def checkpoint(step):
    d = job / "checkpoints" / f"step-{step}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "trainer_state.json").write_text("{}", encoding="utf-8")


if mode == "quick":
    checkpoint(10)
    write("done", 10)
elif mode == "wait":
    start = 4 if resumed else 0
    if resumed:
        print("resumed from the checkpoint", flush=True)
    write("training", start + 3, resumed_from=start or None)
    for _ in range(600):
        if (job / "STOP").exists():
            checkpoint(start + 4)
            write("stopped", start + 4, stop_reason="STOP file")
            break
        time.sleep(0.05)
elif mode == "refuse":
    print("resume refused: the data fingerprint changed since the checkpoint was written", file=sys.stderr)
    sys.exit(1)
elif mode == "report":
    (job / "report.json").write_text(json.dumps({
        "settings": {}, "sources": [], "held_out": {},
        "total": {"read": 10, "kept": 8, "samples": 8, "cut": 2, "middle_dropped": 0, "dropped": 1, "train": 7,
                  "held_out": 1, "refused": {"bad_tool_call_arguments": 1},
                  "turns": {"total": 20, "trained": 15, "not_prefix_stable": 4, "cut_off": 1},
                  "tokens": {"total": 5000, "trained": 3000}, "lengths": {"min": 10, "median": 500, "p90": 900, "max": 999},
                  "histogram": {"limit": 1024, "over_limit": 1, "buckets": [
                      {"from": 0, "to": 512, "count": 4}, {"from": 512, "to": 1024, "count": 5},
                      {"from": 1024, "to": None, "count": 1}]}},
        "fingerprint": "ab" * 32}), encoding="utf-8")
elif mode == "fit":
    (job / "fit.json").write_text(json.dumps({
        "fits": True, "card": "Fake 16 GB", "free_gb": 15.1, "vram_limit_gb": 14.8, "capacity_gb": 14.8,
        "kept_blocks": 1, "peak_gb": 12.63, "peak_reserved_gb": 13.46, "seconds_per_step": 27.5, "tokens": 16384,
        "advice": ["Fits with 2.2 GiB to spare."]}), encoding="utf-8")
elif mode == "plan":
    print("12:00:01 reading config.json", file=sys.stderr, flush=True)
    print(json.dumps({"ok": True, "family": "qwen3", "layers": 36, "hidden": 4096, "params_b_text": 8.19,
                      "max_tokens": 16384, "base_format": "int8", "budget_gb": 14.8,
                      "budget_source": "memory.vram_limit_gb",
                      "per_format": {"int8": {"weights_gb": 8.79, "peak_gb_estimate": 12.46, "card_gb_estimate": 13.47,
                                              "pinned_ram_gb": 4.5, "fits_one_card": True},
                                     "bf16": {"weights_gb": 15.26, "peak_gb_estimate": 18.92, "card_gb_estimate": 20.35,
                                              "pinned_ram_gb": 4.5, "fits_one_card": False}},
                      "suggestion": {"base_format": "int8", "max_tokens": 16384, "fits": True, "reason": "fits"},
                      "cards": [{"index": 0, "name": "Fake 16 GB", "total_gb": 15.9, "free_gb": 15.1,
                                 "fits": {"bf16": False, "int8": True}}],
                      "confidence": "medium", "warnings": ["Gemma has no measurement"],
                      "note": "estimate; Check fit on the GPU measures it"}, indent=2), flush=True)
elif mode == "export":
    (job / "peft").mkdir(parents=True, exist_ok=True)
    (job / "peft" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (job / "run-step10-lora-f32.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    (job / "logits_check.json").write_text(json.dumps({"passed": True, "gap": 2.2e-4, "G": 2.1e-4, "effect": 2.7,
                                                       "gap_limit": 4.2e-4, "effect_min": 2.1e-2}), encoding="utf-8")
