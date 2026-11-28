"""The training clock (rulztrainer.trainclock, 4.10.0): rows, density, resume and step -> seconds."""
from rulztrainer import trainclock as TC


def run(clock, steps, dt=0.5, start=1):
    for i, step in enumerate(range(start, start + steps)):
        clock.tick(step, dt, (i + 1) * dt * 2)
    return clock


def test_fresh_clock_rows_and_sums():
    c = run(TC.Clock(), 10)
    d = c.to_dict()
    assert d["rows"][0] == [0, 0.0, 0.0]
    assert d["rows"][-1] == [10, 5.0, 10.0]
    assert len(d["rows"]) == 11 and d["every"] == 1


def test_density_halves_and_keeps_first_and_tail():
    c = run(TC.Clock(), 2001)
    rows = c.to_dict()["rows"]
    assert len(rows) <= TC.MAX_ROWS + 1
    assert rows[0][0] == 0 and rows[-1][0] == 2001
    assert rows[-1][1] == round(2001 * 0.5, 3)
    assert all(r[0] % c.every == 0 for r in rows[1:-1])
    assert [r[0] for r in rows] == sorted({r[0] for r in rows})


def test_tail_off_grid_is_replaced():
    c = TC.Clock()
    c.every = 4
    for s in range(1, 7):
        c.tick(s, 1.0, s)
    assert [r[0] for r in c.rows] == [0, 4, 6]


def test_bad_step_seconds_add_nothing_and_old_steps_ignored():
    c = TC.Clock()
    c.tick(1, float("nan"), 1)
    c.tick(2, -3, 2)
    c.tick(2, 5, 3)  # not after the last row
    assert c.rows[-1] == [2, 0.0, 2.0]


def test_resume_carries_train_and_wall():
    c = run(TC.Clock(), 10)
    back = TC.Clock.from_dict(c.to_dict())
    assert back is not None
    back.begin_session()
    back.tick(11, 0.5, 3.0)
    assert back.rows[-1] == [11, 5.5, 13.0]


def test_from_dict_rejects_junk():
    for bad in (None, {}, {"rows": []}, {"rows": [[1, 2]]}, {"rows": [[2, 0, 0], [1, 1, 1]]},
                {"rows": [["a", 0, 0]]}, {"rows": [[True, 0, 0]]}):
        assert TC.Clock.from_dict(bad) is None


def test_seconds_at_interpolates_and_never_extrapolates():
    d = {"rows": [[0, 0.0, 0.0], [10, 5.0, 20.0], [20, 15.0, 40.0]]}
    assert TC.seconds_at(0, d) == 0.0
    assert TC.seconds_at(5, d) == 2.5
    assert TC.seconds_at(15, d) == 10.0
    assert TC.seconds_at(15, d, "wall") == 30.0
    assert TC.seconds_at(21, d) is None
    assert TC.seconds_at(-1, d) is None


def test_partial_and_short_clocks_are_not_usable():
    assert not TC.usable({"rows": [[0, 0, 0]]})
    assert not TC.usable({"rows": [[0, 0, 0], [1, 1, 1]], "partial": True})
    assert TC.usable({"rows": [[0, 0, 0], [1, 1, 1]]})
    assert TC.seconds_at(1, {"rows": [[0, 0, 0], [1, 1, 1]], "partial": True}) is None


def test_remap_keeps_step_and_drops_points_without_time():
    d = {"rows": [[0, 0.0, 0.0], [10, 5.0, 10.0]]}
    assert TC.remap([[5, 1.2], [10, 0.8], [12, 0.7], "junk"], d) == [[2.5, 1.2, 5], [5.0, 0.8, 10]]
    assert TC.remap([[5, 1.2]], None) == []


def test_non_finite_and_fractional_rows_are_not_a_clock():
    nan, inf = float("nan"), float("inf")
    for bad in ({"rows": [[nan, 0, 0], [1, 1, 1]]}, {"rows": [[0, 0, 0], [inf, 1, 1]]},
                {"rows": [[0, 0, 0], [1, nan, 1]]}, {"rows": [[0, 0, 0], [1, 1, inf]]},
                {"rows": [[0.2, 0, 0], [0.8, 1, 1]]}):
        assert TC.Clock.from_dict(bad) is None
        assert not TC.usable(bad)
        assert TC.remap([[1, 5]], bad) == []
    assert TC.usable({"rows": [[0.0, 0, 0], [2.0, 1, 1]]})  # whole-number floats (JSON) are fine
