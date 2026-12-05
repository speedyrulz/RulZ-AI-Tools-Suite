"""A stand-in for the processes the WebUI starts, following the status.json / STOP contract (no torch, no model).

    python webui_fake_trainer.py <job dir> quick [resume]    write a done status and exit
    python webui_fake_trainer.py <job dir> wait [resume]     write a training status, wait for STOP, write "stopped"
    python webui_fake_trainer.py <job dir> refuse            print a refusal to stderr and exit 1 (no status written)
    python webui_fake_trainer.py <job dir> report            write report.json (what rulzllm.prepare --out writes)
    python webui_fake_trainer.py <job dir> fit               write fit.json (what --fit-check --out writes)
    python webui_fake_trainer.py <job dir> plan              print log lines, then one JSON object (rulzllm.fitplan)
    python webui_fake_trainer.py <job dir> export            write an export folder (peft, gguf, logits_check.json)

The environment variable FAKE_SHAPE picks the cards a run, a fit check, a plan and a data report describe:
"one" (one card: status.json has a `cards` list of one row), "two_copies", "split", or unset / "old" (what 0.1.0
wrote: no `gpus`, `cards`, `mode`, `per_card` or `step_shape`).
"""
import json
import os
import sys
import time
from pathlib import Path

job = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "quick"
resumed = len(sys.argv) > 3 and sys.argv[3] == "resume"
SHAPE = os.environ.get("FAKE_SHAPE", "old")
NAMES = ["Fake RTX 5060 Ti", "Fake RTX 4060 Ti"]


def gpu_fields():
    """The `gpus`, `cards` and `balance` fields of status.json for the chosen shape (rulzllm.train writes the same
    fields; contract section 5)."""
    if SHAPE == "old":
        return {}

    def card(i, role, layers, tokens, samples, seconds, waited, kept, peak):
        return {"device": f"cuda:{i}", "index": i, "name": NAMES[i], "role": role, "layers": layers, "kept_blocks": kept,
                "step_tokens": tokens, "step_samples": samples, "step_seconds": seconds, "predicted_seconds": seconds,
                "waited_seconds": waited, "tokens_per_s": round(tokens / seconds, 1) if seconds else None,
                "vram_step_gb": peak - 0.8, "vram_step_reserved_gb": peak - 0.2, "vram_peak_gb": peak,
                "vram_peak_reserved_gb": peak + 0.4, "vram_limit_gb": 14.8, "free_gb_at_start": 15.1}
    devices = [{"index": 0, "name": NAMES[0], "total_gb": 15.9}, {"index": 1, "name": NAMES[1], "total_gb": 15.6}]
    top = {"vram_peak_gb": 13.4, "vram_peak_reserved_gb": 13.8, "vram_limit": {"limit_gb": 14.8, "card_gb": 15.9},
           "kept_blocks": 3}  # the fullest card's, as the contract says
    if SHAPE == "two_copies":
        return {**top, "gpus": {"mode": "two_copies", "balance": "auto", "devices": devices},
                "cards": [card(0, "primary", None, 19000, 2, 14.2, 0.0, 3, 12.6),
                          card(1, "replica", None, 13768, 1, 12.1, 2.1, 1, 12.9)],
                "balance": {"speeds": [1338.0, 1137.7], "decided_at": 25, "shares": [0.58, 0.42]}}
    if SHAPE == "split":  # as rulzllm.train writes it: no balance, every card sees the whole step, no wait figures
        rows = [card(0, "split", "0-17", 16384, 1, 24.0, None, 2, 13.4),
                card(1, "split", "18-39", 16384, 1, 24.0, None, 4, 11.9)]
        for r in rows:
            r["predicted_seconds"] = None
        return {**top, "gpus": {"mode": "split", "balance": None, "devices": devices}, "cards": rows,
                "kept_blocks": 2}
    return {**top, "gpus": {"mode": "one", "balance": None, "devices": devices[:1]},
            "cards": [card(0, "primary", None, 16384, 1, 27.5, 0.0, 1, 12.6)]}


def write(state, step, steps=10, **extra):
    tmp = job / "status.json.tmp"
    data = {"version": 1, "job": job.name, "state": state, "step": step, "steps": steps, "loss": 0.9,
            "avg_loss": 0.9, "lr": 1e-4, "losses": [[1, 1.0], [max(step, 1), 0.9]], "held_out": [[0, 1.4], [step, 1.0]],
            "checkpoints": [], "exports": {}, "started": time.time(), "updated": time.time(), "eta_seconds": None,
            "peak_vram_gb": 1.0, "error": None, **gpu_fields(), **extra}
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
elif mode == "replay":  # a file the real code wrote, handed to the page: replay <src> fit|report|plan
    src, kind = Path(sys.argv[3]), sys.argv[4]
    if kind == "plan":
        print(src.read_text(encoding="utf-8"), flush=True)
    else:
        (job / f"{kind}.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
elif mode == "refuse":
    print("resume refused: the data fingerprint changed since the checkpoint was written", file=sys.stderr)
    sys.exit(1)
elif mode == "report":
    shape = {} if SHAPE == "old" else {"step_shape": {
        "steps": 141, "samples_per_step_mean": 1.0, "one_sample_steps": 141,
        "warning": "Most steps hold one sample, so a second card would wait."}}
    (job / "report.json").write_text(json.dumps({**shape,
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
    fit = {"fits": True, "card": "Fake 16 GB", "free_gb": 15.1, "vram_limit_gb": 14.8, "capacity_gb": 14.8,
           "kept_blocks": 1, "peak_gb": 12.63, "peak_reserved_gb": 13.46, "seconds_per_step": 27.5, "tokens": 16384,
           "advice": ["Fits with 2.2 GiB to spare."]}
    if SHAPE in ("two_copies", "split"):
        split = SHAPE == "split"
        fit.update(mode=SHAPE, fits=True, cards=[
            {"device": "cuda:0", "name": NAMES[0], "fits": True, "free_gb": 15.1, "capacity_gb": 14.8,
             "kept_blocks": 3, "peak_gb": 12.63, "peak_reserved_gb": 13.46, "headroom_gb": 2.2,
             "seconds_per_step": 27.5, "layers": "0-17" if split else None},
            {"device": "cuda:1", "name": NAMES[1], "fits": True, "free_gb": 14.9, "capacity_gb": 14.8,
             "kept_blocks": 1, "peak_gb": 13.9, "peak_reserved_gb": 14.5, "headroom_gb": 0.9,
             "seconds_per_step": 29.0, "layers": "18-39" if split else None}])
        fit.update(peak_gb=13.9, peak_reserved_gb=14.5, seconds_per_step=29.0)
    (job / "fit.json").write_text(json.dumps(fit), encoding="utf-8")
elif mode == "plan":
    print("12:00:01 reading config.json", file=sys.stderr, flush=True)
    two = {}
    if SHAPE in ("two_copies", "split"):
        split = SHAPE == "split"
        two = {"mode": SHAPE, "per_card": [
            {"index": 0, "name": NAMES[0], "free_gb": 15.1, "fits": True, "card_gb_estimate": 13.47,
             "layers": "0-17" if split else None},
            {"index": 1, "name": NAMES[1], "free_gb": 14.9, "fits": SHAPE == "split", "card_gb_estimate": 13.47,
             "layers": "18-39" if split else None}]}
        if split:
            two["assignment"] = [0] * 18 + [1] * 22
        else:
            two["suggestion_mode"] = "split"
    print(json.dumps({"ok": True, "family": "qwen3", "layers": 36, "hidden": 4096, "params_b_text": 8.19,
                      "max_tokens": 16384, "base_format": "int8", "budget_gb": 14.8,
                      "budget_source": "memory.vram_limit_gb",
                      "per_format": {"int8": {"weights_gb": 8.79, "peak_gb_estimate": 12.46, "card_gb_estimate": 13.47,
                                              "pinned_ram_gb": 4.5, "fits_one_card": True},
                                     "bf16": {"weights_gb": 15.26, "peak_gb_estimate": 18.92, "card_gb_estimate": 20.35,
                                              "pinned_ram_gb": 4.5, "fits_one_card": False}},
                      "suggestion": {"base_format": "int8", "max_tokens": 16384, "fits": True, "reason": "fits",
                                     **({"mode": two.pop("suggestion_mode")} if "suggestion_mode" in two else {})},
                      "cards": [{"index": 0, "name": "Fake 16 GB", "total_gb": 15.9, "free_gb": 15.1,
                                 "fits": {"bf16": False, "int8": True}}],
                      "confidence": "medium", "warnings": ["Gemma has no measurement"],
                      "note": "estimate; Check fit on the GPU measures it", **two}, indent=2), flush=True)
elif mode == "export":
    (job / "peft").mkdir(parents=True, exist_ok=True)
    (job / "peft" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (job / "run-step10-lora-f32.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    (job / "logits_check.json").write_text(json.dumps({"passed": True, "gap": 2.2e-4, "G": 2.1e-4, "effect": 2.7,
                                                       "gap_limit": 4.2e-4, "effect_min": 2.1e-2}), encoding="utf-8")
