"""The trainer's own dataset check (framing, face size, its warnings) and the knowledge's dataset rules it backs.

The report comes from the trainer (bridge.dataset_check_report / dataset_check_run). Nothing here invents a threshold: a
rule applies only when the trainer's data says so with the trainer's own constants in rulztrainer/datacheck.py, mirrored
below (a test compares them with the trainer's file when it is next to this app).
"""
from dataclasses import dataclass, field

# datacheck.SPREAD_MIN_PHOTOS: the framing spread is only judged on sets of at least this many photos
SPREAD_MIN_PHOTOS = 10
# datacheck.FRAME_MIN_SHARE: fewer than this share of headshot (or full-body) photos is what the trainer warns about
FRAME_MIN_SHARE = 0.10
# datacheck.SIZE_EDGES: the largest face's height as a share of the picture's height, in bins
SIZE_EDGES = [0.0, 0.10, 0.17, 0.24, 0.34, 0.50, 1.0]
# SIZE_EDGES[3]: promptcheck's full-body limit; a face under this share of the picture is a "small face" (distant shot)
SMALL_FACE_BELOW = SIZE_EDGES[3]
FRAMES = ("headshot", "upper", "full", "unknown")


@dataclass
class FramingRule:
    id: str       # few_closeups | one_framing | no_distant_shots
    text: str     # the knowledge's own text for the dataset rule
    why: str      # the trainer's numbers that make it apply, one plain sentence


@dataclass
class FramingView:
    has_report: bool                  # False: the folder was never checked (everything below is empty)
    stale: bool = False               # the photos changed since this check: the UI says so
    created: str = ""                 # when the check ran, as the trainer wrote it
    count: int = 0                    # photos checked
    framing: dict = field(default_factory=dict)   # headshot / upper / full / unknown -> count
    shares: dict = field(default_factory=dict)    # the same keys -> share of count (0.0 when count is 0)
    faces_available: bool = False     # the trainer could look for faces
    small_faces: int = 0              # photos whose face is under SMALL_FACE_BELOW of the picture's height
    measured_faces: int = 0           # photos with a measured face size
    warnings: list = field(default_factory=list)  # the trainer's own sentences, verbatim
    unavailable: list = field(default_factory=list)  # what the trainer could not check, verbatim
    rules: list = field(default_factory=list)     # FramingRule, in the order few_closeups, one_framing, no_distant_shots


def _int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _rule_texts(knowledge) -> dict:
    general = knowledge if isinstance(knowledge, dict) else getattr(knowledge, "general", None)
    rules = general.get("dataset_rules") if isinstance(general, dict) else None
    out = {}
    for rule in rules or []:
        if isinstance(rule, dict) and rule.get("id") and rule.get("text"):
            out[str(rule["id"])] = str(rule["text"])
    return out


def _small_faces(size_share) -> tuple[int, int]:
    """(photos with a face under SMALL_FACE_BELOW, photos with a measured face) from the trainer's size_share bins."""
    counts = (size_share or {}).get("counts") if isinstance(size_share, dict) else None
    bins = (size_share or {}).get("bins") if isinstance(size_share, dict) else None
    if not isinstance(counts, list) or bins != SIZE_EDGES or len(counts) != len(SIZE_EDGES) - 1:
        return 0, 0  # not the bins this mirrors: no judgement rather than a guess
    counts = [_int(c) for c in counts]
    return sum(counts[:3]), sum(counts)  # bins below SIZE_EDGES[3]


def framing_view(report, knowledge) -> FramingView:
    """The framing counts and shares, the trainer's warnings verbatim, and the knowledge's dataset rules that apply.

    report: the dict of bridge.dataset_check_report(...)["report"] (None: never checked). A rule applies as follows:
    few_closeups     the set has >= SPREAD_MIN_PHOTOS photos, some framed, and headshots / count < FRAME_MIN_SHARE (the
                     trainer's own "close face shots" warning condition).
    one_framing      at least SPREAD_MIN_PHOTOS photos have a known frame and all of them are one class (headshot,
                     upper or full).
    no_distant_shots faces were looked for, at least SPREAD_MIN_PHOTOS faces were measured and none is smaller than
                     SMALL_FACE_BELOW (SIZE_EDGES[3]) of the picture's height.
    A rule the knowledge has no text for is left out."""
    if not isinstance(report, dict):
        return FramingView(has_report=False)
    count = _int(report.get("count"))
    raw = report.get("framing") if isinstance(report.get("framing"), dict) else {}
    framing = {k: _int(raw.get(k)) for k in FRAMES}
    shares = {k: (framing[k] / count if count else 0.0) for k in FRAMES}
    faces = report.get("faces") if isinstance(report.get("faces"), dict) else {}
    available = bool(faces.get("available", True))
    small, measured = _small_faces(faces.get("size_share"))
    view = FramingView(
        has_report=True, stale=bool(report.get("stale")), created=str(report.get("created") or ""), count=count,
        framing=framing, shares=shares, faces_available=available, small_faces=small, measured_faces=measured,
        warnings=[str(w) for w in report.get("warnings") or []],
        unavailable=[str(w) for w in report.get("unavailable") or []])
    texts = _rule_texts(knowledge)
    known = framing["headshot"] + framing["upper"] + framing["full"]
    found = []
    if count >= SPREAD_MIN_PHOTOS and known and framing["headshot"] / count < FRAME_MIN_SHARE:
        found.append(("few_closeups", f"{framing['headshot']} of {count} photos are close face shots "
                      f"(the trainer warns under {FRAME_MIN_SHARE:.0%})."))
    if known >= SPREAD_MIN_PHOTOS and max(framing["headshot"], framing["upper"], framing["full"]) == known:
        only = next(k for k in ("headshot", "upper", "full") if framing[k] == known)
        label = {"headshot": "close face shots", "upper": "waist-up shots", "full": "full-body shots"}[only]
        found.append(("one_framing", f"All {known} photos with a known framing are {label}."))
    if available and measured >= SPREAD_MIN_PHOTOS and small == 0:
        found.append(("no_distant_shots", f"None of {measured} measured faces is under {SMALL_FACE_BELOW:.0%} of the "
                      "picture's height."))
    view.rules = [FramingRule(rid, texts[rid], why) for rid, why in found if rid in texts]
    return view
