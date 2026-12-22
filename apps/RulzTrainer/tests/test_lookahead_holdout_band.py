"""keel_lookahead_holdout_band: how far the held-out photos' subject score must rise (percent points) to count as a
gain or as rising when Keel's lookahead follows it (keel_lookahead_holdout). The default 0.5 is the band used before
the setting (100 x regionsweep.STALL); 0 counts any rise, so a slow climb never pulls. CPU stubs only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_lookahead_stages import _cfg, _stepped, _trainer  # noqa: E402


def test_the_default_is_the_old_fixed_band():
    assert TrainConfig().keel_lookahead_holdout_band == 0.5 == 100.0 * RS.STALL


@pytest.mark.parametrize("value", [-0.1, 10.5, float("nan")])
def test_out_of_range_is_refused(value):
    with pytest.raises(ValueError, match="keel_lookahead_holdout_band"):
        _cfg(keel_lookahead_holdout=True, keel_lookahead_holdout_band=value).validate()


@pytest.mark.parametrize("value", [0.0, 0.5, 10.0])
def test_the_range_ends_are_accepted(value):
    _cfg(keel_lookahead_holdout=True, keel_lookahead_holdout_band=value).validate()


def _run(band: float) -> list:
    """A slow climb of the held-out score, 0.1 points a sweep (0.3 in all), through _la_tick on a real Keel with grace 2:
    what the optimizer answered each time."""
    opt, _, _ = _stepped()
    answers = []
    on_probe = opt.on_probe
    opt.on_probe = lambda *a, **kw: answers.append(on_probe(*a, **kw)) or answers[-1]
    sweep = SimpleNamespace(failed=False, probes=[{"held": True}], since_best=0, hold_stop=False,
                            sigmas=RS.LOOKAHEAD_SIGMAS)
    t = _trainer(_cfg(keel_lookahead_holdout=True, keel_lookahead_holdout_band=band), "holdout", sweep)
    held = lambda v: {"held": {"subject": v}}  # noqa: E731
    t.la_queue = [(0, {"first": True}, None)] + [(10 * (i + 1), held(0.50 + 0.001 * i), None) for i in range(4)]
    t.la_now = 50
    t._la_tick(50, opt)
    return answers


def test_a_slow_climb_pulls_after_the_grace_with_the_default_band():
    assert _run(0.5) == ["anchor", "hold", "hold", "pull"]


def test_with_band_zero_every_rise_is_a_gain_and_it_never_pulls():
    assert _run(0.0) == ["anchor", "accept", "accept", "accept"]
