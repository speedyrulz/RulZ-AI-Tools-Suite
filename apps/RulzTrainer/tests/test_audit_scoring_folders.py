"""Score sample folders: bugs found by the audit."""
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_score_folders import FakeFaces, folders  # noqa: E402,F401  (folders is the fixture)

from rulztrainer import bodyanchor as BA  # noqa: E402
from rulztrainer import facesim  # noqa: E402
from rulztrainer import score_folders as SF  # noqa: E402

LOAD = facesim.FaceScorer._load_bgr


def test_one_broken_picture_does_not_end_the_comparison(folders, monkeypatch, caplog):  # noqa: F811
    """A picture cut off while it was written (a stopped run, a full disk) is left unscored, with a warning."""
    base, run = folders
    whole = (run / "keel face" / "200_f200.png").read_bytes()
    for rel in ("keel face/600_cut.png", "keel body/600_cut.png"):
        (run / rel).write_bytes(whole[:len(whole) // 2])

    class Faces(FakeFaces):
        def score(self, path, gold=False, qc=False):
            LOAD(None, path)  # what the real scorer does first
            return super().score(path, gold, qc)

    make = BA.AnchoredScorer

    def bodies(*a, **k):
        scorer = make(*a, **k)
        window = scorer.window
        scorer.window = lambda path: (Path(path).is_file() and LOAD(None, path), window(path))[1]
        return scorer

    monkeypatch.setattr(facesim, "FaceScorer", Faces)
    monkeypatch.setattr(BA, "AnchoredScorer", bodies)
    with caplog.at_level(logging.WARNING):
        res = SF.score(["face_ref.png"], ["r1", "r2"], base, [("keel5", str(run))], gold=False)
    pics = {Path(p["rel"]).as_posix(): p for p in res["pictures"] if p["run"] == "keel5"}
    assert pics["keel face/600_cut.png"]["face"] is None and pics["keel body/600_cut.png"]["body"] is None
    assert pics["keel face/400_f400.png"]["face"] == 70.0 and pics["keel body/400_near.png"]["body"] is not None
    assert sum("600_cut.png" in r.getMessage() for r in caplog.records) == 2


def test_two_runs_whose_names_differ_only_in_case_are_refused(folders):  # noqa: F811
    """A spreadsheet's COUNTIFS / AVERAGEIFS read "Keel" and "keel" as one run: both got the two runs' mean."""
    _base, run = folders
    with pytest.raises(ValueError, match="Two runs"):
        SF.score([], [], None, [("Keel", str(run)), ("keel", str(run))])
