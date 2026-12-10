"""Stage b: rank the references for each input image."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from posematch.contract import PairScore, Person, ScoreWeights, person_from_dict

Scorer = Callable[[Person, Person, ScoreWeights, bool], PairScore]


class ScorerUnavailable(RuntimeError):
    """posematch.scoring is not there (yet)."""


def _scoring_module() -> Any:
    try:
        import posematch.scoring as scoring
    except ImportError as exc:
        raise ScorerUnavailable(
            "posematch.scoring could not be imported, so no pair can be scored yet "
            f"({exc}). Build the scoring module first."
        ) from exc
    return scoring


def default_scorer(has_joint_conf: bool = True) -> Scorer:
    """The real 3D scorer, `posematch.scoring.score_pair`, imported when this is called.

    `has_joint_conf` is the engine's flag; False turns the front/back check off.
    """
    fn = _scoring_module().score_pair

    def scorer(q: Person, r: Person, w: ScoreWeights, allow_mirror: bool) -> PairScore:
        return fn(q, r, w, allow_mirror, has_joint_conf=has_joint_conf)

    return scorer


def baseline_2d_scorer() -> Scorer:
    """The flat baseline, `posematch.scoring.score_pair_2d`, imported when this is called."""
    fn = _scoring_module().score_pair_2d

    def scorer(q: Person, r: Person, w: ScoreWeights, allow_mirror: bool) -> PairScore:
        return fn(q, r, w, allow_mirror)

    return scorer


def facing_label_fn() -> Callable[[Person], tuple[str, float] | None]:
    """A function person -> (label, yaw_deg), or one that always gives None if scoring is absent."""
    try:
        facing_of = _scoring_module().facing_of
    except ScorerUnavailable:
        return lambda person: None

    def label(person: Person) -> tuple[str, float] | None:
        f = facing_of(person)
        return None if f is None else (f.label, float(f.yaw_deg))

    return label


def rank_references(
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    scorer: Scorer,
    weights: ScoreWeights,
    allow_mirror: bool = True,
    facing_label: Callable[[Person], tuple[str, float] | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Rank every reference for every input.

    `inputs` and `refs` are saved analysis dicts (as `analyse_images` returns them). Returns
    {input path: entry}. An entry has "skipped" (None, or "no_person" / "unreadable" / "engine_error" for an input
    that cannot be a query), "query_facing", "ranked" (status ok, best first, ties by path) and
    the path lists "not_enough_body", "no_person", "unreadable", "engine_error".
    """
    if facing_label is None:
        facing_label = facing_label_fn()
    in_images: Mapping[str, Any] = inputs["images"]
    ref_images: Mapping[str, Any] = refs["images"]

    no_person = sorted(p for p, r in ref_images.items() if r["status"] == "no_person")
    unreadable = sorted(p for p, r in ref_images.items() if r["status"] == "unreadable")
    engine_error = sorted(p for p, r in ref_images.items() if r["status"] == "engine_error")
    ref_people: dict[str, Person] = {}
    ref_facing: dict[str, tuple[str, float] | None] = {}
    for p in sorted(ref_images):
        rec = ref_images[p]
        if rec["status"] == "ok":
            person = person_from_dict(rec["people"][0])
            ref_people[p] = person
            ref_facing[p] = facing_label(person)

    out: dict[str, dict[str, Any]] = {}
    for in_path in sorted(in_images):
        rec = in_images[in_path]
        entry: dict[str, Any] = {
            "skipped": None,
            "query_facing": None,
            "ranked": [],
            "not_enough_body": [],
            "no_person": list(no_person),
            "unreadable": list(unreadable),
            "engine_error": list(engine_error),
        }
        out[in_path] = entry
        if rec["status"] != "ok":
            entry["skipped"] = rec["status"]
            entry["no_person"] = []
            entry["unreadable"] = []
            entry["engine_error"] = []
            continue
        query = person_from_dict(rec["people"][0])
        qf = facing_label(query)
        entry["query_facing"] = None if qf is None else {"label": qf[0], "yaw_deg": qf[1]}
        ranked: list[dict[str, Any]] = []
        for ref_path, ref in ref_people.items():
            score = scorer(query, ref, weights, allow_mirror)
            if score.status != "ok":
                entry["not_enough_body"].append(ref_path)
                continue
            rf = ref_facing[ref_path]
            ranked.append(
                {
                    "path": ref_path,
                    "total": score.total,
                    "pose": score.pose,
                    "facing": score.facing,
                    "facing_angle_deg": score.facing_angle_deg,
                    "mirrored": bool(score.mirrored),
                    "limbs_compared": int(score.limbs_compared),
                    "facing_uncertain": bool(score.facing_uncertain),
                    "ref_facing_label": None if rf is None else rf[0],
                    "ref_yaw_deg": None if rf is None else rf[1],
                }
            )
        ranked.sort(key=lambda e: (-float(e["total"]), e["path"]))
        entry["ranked"] = ranked
        entry["not_enough_body"].sort()
    return out
