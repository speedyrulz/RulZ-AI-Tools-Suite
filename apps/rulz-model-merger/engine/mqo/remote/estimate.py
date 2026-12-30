"""How long a job on another machine will take, roughly. Standard library only: the app's New job page asks it as well."""
import json
from pathlib import Path

# Planning estimate for compare jobs (the step time is MiniMax H3 bf16 on an RTX PRO 6000, 832x480, 124 frames).
COMPARE_SETUP_H = 0.6
COMPARE_STEP_S = 3.0
COMPARE_CLIP_OVERHEAD_S = 45.0
COMPARE_TRIAL_OVERHEAD_S = 90.0

# One measured run (an RTX 5090, an image model of 26.28 GB): 3 minutes to install and download, 540 s for 720 evaluations
# of the model-output test, 18 minutes in all. The numbers below are for a model of that size and about twice what was
# measured. A smaller model counts as a quarter of it at least: much of the work does not shrink with the model.
KNOWN_BYTES = 26.28e9
KNOWN_SMALLEST = 0.25
KNOWN_SETUP_H, KNOWN_DOWNLOAD_H = 0.08, 0.05
KNOWN_WORK_H = 0.1  # loading the model and measuring its layers
KNOWN_STEP_H = 0.1 / 24  # per calibration step and sample
KNOWN_EVAL_S = 1.0
UPLOAD_MBIT_S = 20  # a guess at what a home connection sends


def _hours(job, model_bytes=None):
    """Rough planning estimate: one setup hour plus 2 minutes per calibration step/sample. With ``model_bytes``, the size
    of an image model (:func:`_known_size`), the estimate goes by what a run with such a model took.

    A compare job: setup, every clip, and (when trial_steps is set) one short trial per model."""
    if job.get("compare") is not None:
        from mqo import compare
        plan = compare.validate_compare(job)
        hours = COMPARE_SETUP_H + compare.clip_count(plan) * (plan["steps"] * COMPARE_STEP_S + COMPARE_CLIP_OVERHEAD_S) / 3600
        if plan.get("trial_steps"):
            hours += len(plan["models"]) * (plan["trial_steps"] * COMPARE_STEP_S + COMPARE_TRIAL_OVERHEAD_S) / 3600
        return hours
    c = job.get("calibration", {})
    samples = max(1, len(c.get("prompts", [])), len(c.get("seeds", [])))  # as in calibrate.run_calibration
    steps = samples * max(1, int(c.get("steps", 8)))
    if not model_bytes:
        return 1 + steps / 30 + _sensitivity_hours(job)
    size = max(model_bytes / KNOWN_BYTES, KNOWN_SMALLEST)
    setup = KNOWN_SETUP_H + KNOWN_DOWNLOAD_H * size
    if job.get("recipe") or job.get("build"):
        setup = max(1, setup)  # building, comparing or uploading models was not part of the measured run
    return setup + (KNOWN_WORK_H + KNOWN_STEP_H * steps) * size + _sensitivity_hours(job) * KNOWN_EVAL_S / SENS_EVAL_S * size


def _makes_video(workflow):
    """Whether the workflow file looks like one for video, or cannot be read. One evaluation of a video model takes far
    longer than its file size says."""
    try:
        nodes = json.loads(Path(workflow).read_text(encoding="utf-8-sig"))
        nodes = [n for n in nodes.get("prompt", nodes).values() if isinstance(n, dict) and n.get("class_type")]
        for node in nodes:
            inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
            if "video" in str(node.get("class_type")).lower() or any(
                    type(inputs.get(k)) in (int, float) and inputs[k] > 1 for k in ("length", "frames", "num_frames", "video_frames")):
                return True
        return not nodes
    except (OSError, ValueError, AttributeError):
        return True


# Planning estimate for the model-output test (measure.sensitivity): the model is not read before renting, so
# the target count is a guess per granularity (MiniMax H3 has about 100 groups, FLUX.2 klein about 80).
SENS_TARGETS_GUESS = {"group": 120, "linear": 400, "block": 60}
SENS_EVAL_S = 3.0  # one conditional model evaluation plus quantizing the target, on a large GPU


def _sensitivity_hours(job) -> float:
    raw = (job.get("measure") or {}).get("sensitivity")
    if raw is None or raw is False:
        return 0.0  # the common case needs no torch import ({} is on: validate_config applies the defaults)
    from mqo import sensitivity

    cfg = sensitivity.validate_config(job)
    if cfg is None:
        return 0.0
    evals = SENS_TARGETS_GUESS[cfg["granularity"]] * len(cfg["formats"]) * cfg["steps"] * cfg["runs"]
    return evals * SENS_EVAL_S / 3600
