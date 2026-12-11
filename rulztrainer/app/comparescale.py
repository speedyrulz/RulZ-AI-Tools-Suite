"""Compare on one scale: the shared logic of the classic Previous Runs / Fleet compare ("Compare on one scale") and of
the new UI's `GET /api/v1/compare/scale`. It lives here, free of NiceGUI and of webui, so both import it (webui keeps
its old names: rescaled_runs, history_label, COMMON_SCALE_KEYS)."""
from __future__ import annotations

from datetime import datetime

from rulztrainer import history

COMMON_SCALE_KEYS = ("face_scale_span", "face_scale_curve", "body_scale_span", "body_scale_curve", "face_weight")


def history_label(run: dict) -> str:
    """A run's name in the table and the legends: the label it was given, else the job and when it started."""
    return run.get("label") or f"{run.get('job') or 'run'} {datetime.fromtimestamp(run.get('started') or 0):%b %d %H:%M}"


def rescaled_runs(runs: list[dict], scale: dict | None) -> tuple[list[dict], list[str]]:
    """(runs, the labels of those left on their own scale): with a common scale ({face_scale_span, face_scale_curve,
    body_scale_span, body_scale_curve, face_weight}) each run's probe series rebuilt from its raw scores
    (history.rescore: its own floors and references, these spans, curves and weights); a run without raw scores
    keeps its own. None: the runs as saved."""
    if not scale:
        return runs, []
    out, own = [], []
    fw = float(scale["face_weight"])
    for r in runs:
        series = history.rescore(r, float(scale["face_scale_span"]), float(scale["face_scale_curve"]),
                                 float(scale["body_scale_span"]), float(scale["body_scale_curve"]), fw, 1.0 - fw)
        if series is None:
            own.append(history_label(r))
            out.append(r)
        else:
            out.append({**r, "probes": series})
    return out, own


def default_scale() -> dict:
    """The common scale the new UI's switch uses: what the classic compare's switch starts with, the trainer's own
    defaults (TrainConfig: face and body span 1.35, curve 1.5, face weight 0.7). The classic's "Recommended" button
    (1.1 / 3 / 1 / 1 / 80%) is a choice of the user there and is not applied here."""
    from rulztrainer.config import TrainConfig

    d = TrainConfig()
    return {"face_scale_span": d.face_scale_span, "face_scale_curve": d.face_scale_curve,
            "body_scale_span": d.body_scale_span, "body_scale_curve": d.body_scale_curve, "face_weight": d.face_weight}
