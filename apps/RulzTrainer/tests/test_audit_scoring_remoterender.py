"""Remote render bugs found by the audit: Wan 2.2 A14B."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import archs  # noqa: E402
from rulztrainer import remoterender as RR  # noqa: E402


def test_the_render_hash_covers_every_family_s_code():
    """A helper with other model code reads "versions differ"; a family without its folder passed any code."""
    assert [n for n in archs._ARCHS if not (RR.PACKAGE / RR.family_dir(n)).is_dir()] == []
    five, a14b = (set(RR.render_sources(n)) for n in ("wan22_5b", "wan22_14b"))
    assert five == a14b == set(RR.render_sources("wan22_14b_i2v"))
