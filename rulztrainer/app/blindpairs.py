"""The pairs of a Blind compare, shared by the classic page (webui.py imports these) and the new UI's
`/api/v1/compare/blind` routes, so both write the same vote records: the two runs' kept probe pictures at two steps,
matched by (kind, seed), with the item each side is voted under (`votes.probe_item(<history record id>, step)`) and the
automatic scores of the two pictures. Free of NiceGUI and of webui."""
from __future__ import annotations

from pathlib import Path

from rulztrainer import history, votes

from .comparescale import history_label
from .runs import contained


def blind_scores(entry: dict) -> dict:
    return {k: entry.get(k) for k in votes.SCORERS}


def blind_steps(rec: dict) -> list[int]:
    """The steps a run has kept probe images at, ascending."""
    return sorted({int(e["step"]) for e in rec.get("probe_images") or [] if isinstance(e.get("step"), int)})


def default_blind_step(rec: dict) -> int | None:
    """The step a run is compared at by default: its best (the step of the highest smoothed combined probe score),
    snapped to the nearest step that has probe images (the lower one when two are as near); with no combined score, its
    last step with images. None: the run has no probe images."""
    steps = blind_steps(rec)
    if not steps:
        return None
    pts = [p for p in ((rec.get("probes") or {}).get("combined") or [])
           if isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[1], (int, float))]
    if not pts:
        return steps[-1]
    best = max(pts, key=lambda p: p[1])[0]
    return min(steps, key=lambda s: (abs(s - best), s))


def nearest_step(steps: list[int], want: int) -> int | None:
    """The step of `steps` nearest to `want` (the lower one when two are as near); None without steps."""
    return min(steps, key=lambda s: (abs(s - want), s)) if steps else None


def probe_images_at(rec: dict, step: int) -> dict:
    """{(kind, seed): kept image entry} of a run at exactly `step`. A race keeps one set per configuration plus the
    winner's after it (racer ""): the winner's set is used, else the first configuration's."""
    out: dict = {}
    entries = [e for e in rec.get("probe_images") or [] if e.get("step") == step and e.get("file")]
    for e in sorted(entries, key=lambda e: e.get("racer", "") != ""):  # racer "" first
        out.setdefault((e.get("kind"), e.get("seed")), e)
    return out


def blind_pairs_from_history(rec_a: dict, step_a: int, rec_b: dict, step_b: int, root=None) -> list[dict]:
    """The pairs of kept probe images two runs (or two steps of one run) can be compared on: every (kind, seed) both
    have an image of at those steps, whose files are there. Each pair is {"a": side, "b": side, "prompt": kind,
    "seed"} with side = {"item": votes.probe_item, "label": "<run> step N", "path", "scores"}. The same run at the same
    step gives no pairs."""
    if rec_a.get("id") == rec_b.get("id") and step_a == step_b:
        return []
    root = Path(root) if root is not None else history.history_dir()
    ia, ib = probe_images_at(rec_a, step_a), probe_images_at(rec_b, step_b)

    def sort_key(k):
        return (str(k[0]), k[1] if isinstance(k[1], (int, float)) else -1)

    pairs = []
    for key in sorted(set(ia) & set(ib), key=sort_key):
        pa, pb = root / ia[key]["file"], root / ib[key]["file"]
        if not pa.is_file() or not pb.is_file():
            continue
        pairs.append({"a": {"item": votes.probe_item(rec_a["id"], step_a),
                            "label": f"{history_label(rec_a)} step {step_a:,}", "path": pa,
                            "scores": blind_scores(ia[key])},
                      "b": {"item": votes.probe_item(rec_b["id"], step_b),
                            "label": f"{history_label(rec_b)} step {step_b:,}", "path": pb,
                            "scores": blind_scores(ib[key])},
                      "prompt": str(key[0]), "seed": key[1]})
    return pairs


def test_strength_key(strength) -> str:
    """A Test LoRAs strength as the pairs and votes name it (two decimals)."""
    return f"{float(strength):.2f}"


def blind_pairs_from_test(results: dict, col_a: dict, col_b: dict, test_dir, test_id: str | None = None) -> list[dict]:
    """The pairs two Test LoRAs columns ({"contestant", "strength"}) can be compared on (the classic tab's and the new
    UI's): the cells of the two columns with the same prompt and seed whose pictures (cell["image"], under the test
    folder's images/) are there. Same shape as blind_pairs_from_history, each side also with "rel" (the picture's path
    in the test folder); the pair's prompt is str(the cell's prompt), its index in the spec. A picture whose path leaves
    the test folder (with links followed; a pulled test's results.json came from an instance) is left out. test_id:
    the votes' test id (default: the folder's name). The same column twice gives no pairs."""
    test_dir = Path(test_dir)
    key = test_strength_key
    ca, cb = (col_a["contestant"], key(col_a["strength"])), (col_b["contestant"], key(col_b["strength"]))
    if ca == cb:
        return []
    labels = {c["id"]: c.get("label") or c["id"]
              for c in results.get("contestants") or [] if isinstance(c, dict) and "id" in c}
    cells: dict = {ca: {}, cb: {}}
    for c in results.get("cells") or []:
        try:
            k = (c["contestant"], key(c["strength"]))
        except (KeyError, TypeError, ValueError):
            continue
        rel = c.get("image")
        if k in cells and isinstance(rel, str) and rel.replace("\\", "/").startswith("images/") \
                and contained(test_dir, rel) is not None:
            cells[k][(c.get("prompt"), c.get("seed"))] = c
    tid = test_id or test_dir.name

    def side(col, cell):
        return {"item": votes.test_item(tid, col["contestant"], col["strength"]),
                "label": f"{labels.get(col['contestant'], col['contestant'])} at strength {float(col['strength']):.2f}",
                "path": test_dir / cell["image"], "rel": cell["image"], "scores": blind_scores(cell)}

    pairs = []
    for pk in cells[ca]:
        if pk in cells[cb]:
            pairs.append({"a": side(col_a, cells[ca][pk]), "b": side(col_b, cells[cb][pk]),
                          "prompt": str(pk[0]), "seed": pk[1]})
    return pairs
