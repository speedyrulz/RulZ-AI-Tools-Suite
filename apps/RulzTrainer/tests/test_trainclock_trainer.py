"""The trainer's side of the training clock (4.10.0): the helper methods that keep a run's clock and each race
configuration's clock, the resume path, and the parallel race's status fields. No GPU needed."""
import inspect
import json
from types import SimpleNamespace

from rulztrainer import trainclock as TC
from rulztrainer.race_parallel import RaceParallelMixin, clock_status
from rulztrainer.trainer import Trainer


def make(race=None, resumed=None):
    t = Trainer.__new__(Trainer)
    t.clock, t.race_clocks, t.resumed_clock, t.race = None, {}, resumed, race
    return t


def racing(*names, active=0):
    variants = [SimpleNamespace(name=n) for n in names]
    return SimpleNamespace(variants=variants, active=variants[active])


def test_fresh_run_clock_ticks_and_status():
    t = make()
    t._clock_begin(0, 0)
    times = []
    for s in range(1, 6):
        t._clock_tick(s, 0.5, s * 1.0)
        times.append(0.5)
    st = t._clock_status()
    assert set(st) == {"clock"}
    c = st["clock"]
    assert c["rows"][0] == [0, 0.0, 0.0] and c["rows"][-1] == [5, 2.5, 5.0]
    assert not c["partial"] and not c["shared"]
    json.dumps(st)


def test_tick_does_not_touch_the_step_times_list():
    t = make()
    t._clock_begin(0, 0)
    step_times = [0.1, 0.2]
    t._clock_tick(1, step_times[-1], 1.0)
    assert step_times == [0.1, 0.2]


def test_begin_twice_keeps_the_same_clock_for_a_finetune_loop():
    t = make()
    t._clock_begin(0, 0)
    t._clock_tick(1, 1.0, 1.0)
    first = t.clock
    t._clock_begin(0, 0)  # (nothing in the trainer does this, but a rotation must never reset the clock)
    assert t.clock is first and t.clock.rows[-1][0] == 1


def test_resume_restores_the_saved_clock_and_continues():
    saved = TC.Clock(0)
    for s in range(1, 11):
        saved.tick(s, 1.0, s * 1.5)
    t = make(resumed=saved.to_dict())
    t._clock_begin(10, 10)
    assert not t.clock.partial and t.clock.train == 10.0
    t._clock_tick(11, 1.0, 2.0)  # 2 s into the new session: wall carries on from the saved 15 s
    assert t.clock.rows[-1] == [11, 11.0, 17.0]


def test_resume_without_a_clock_is_partial_from_the_resumed_step():
    t = make(resumed=None)
    t._clock_begin(40, 40)
    c = t.clock.to_dict()
    assert c["partial"] is True and c["rows"] == [[40, 0.0, 0.0]]
    assert not TC.usable(c)


def test_resume_with_a_broken_clock_falls_back_to_partial():
    t = make(resumed={"rows": "no"})
    t._clock_begin(7, 7)
    assert t.clock.partial and t.clock.rows[0][0] == 7


def test_state_dict_round_trip_is_what_save_and_load_state_keep():
    c = TC.Clock(0)
    for s in range(1, 30):
        c.tick(s, 0.25, s)
    assert TC.Clock.from_dict(json.loads(json.dumps(c.to_dict()))).to_dict() == c.to_dict()
    src = inspect.getsource(Trainer.save_state)
    assert '"clock"' in src and "to_dict()" in src
    assert 'st.get("clock")' in inspect.getsource(Trainer.load_state)


def test_race_clocks_are_per_configuration_and_use_its_own_step():
    rr = racing("a", "b")
    t = make(race=rr)
    t.race_clocks = {"a": TC.Clock(0), "b": TC.Clock(0)}
    t._clock_begin(0, 0)
    assert t.clock is None  # no run clock in a race
    for s in range(1, 4):  # a trains 3 steps
        t._clock_tick(s, 1.0, s)
    rr.active = rr.variants[1]
    for s in range(1, 3):  # b trains 2 steps of its own: its step restarts at 1
        t._clock_tick(s, 2.0, 3 + s)
    rr.active = rr.variants[0]
    t._clock_tick(4, 1.0, 6)  # a's next turn goes on from its own step 3
    st = t._clock_status()
    assert st["clock"] is None and st["clock_of"] == "a"
    ra, rb = st["clock_racers"]["a"]["rows"], st["clock_racers"]["b"]["rows"]
    assert ra[-1][:2] == [4, 4.0] and rb[-1][:2] == [2, 4.0]
    assert [r[0] for r in rb] == [0, 1, 2]


def test_race_clock_survives_a_drop_clearing_the_variant_state():
    rr = racing("a", "b")
    t = make(race=rr)
    t.race_clocks = {"a": TC.Clock(0), "b": TC.Clock(0)}
    t._clock_tick(1, 1.0, 1.0)
    rr.variants[0].state = {}  # (_race_drop clears v.state)
    assert t._clock_status()["clock_racers"]["a"]["rows"][-1][0] == 1


def test_race_start_variant_creates_the_clock_and_keeps_an_existing_one():
    src = inspect.getsource(Trainer._race_start_variant)
    assert "self.race_clocks.setdefault(v.name, Clock(0" in src


def test_parallel_race_status_fields_and_shared_flag():
    t = make(race=racing("a", "b"))
    t.race_clocks = {"a": TC.Clock(0, shared=True), "b": TC.Clock(0, shared=True)}
    t.race_clocks["a"].tick(1, 2.0, 2.0)
    t.race_clocks["b"].tick(1, 2.0, 2.0)
    st = clock_status(t.race_clocks, SimpleNamespace(name="b"))
    assert st["clock"] is None and st["clock_of"] == "b"
    assert st["clock_racers"]["a"]["shared"] is True
    assert st["clock_racers"]["a"]["rows"] == st["clock_racers"]["b"]["rows"]  # lockstep: the same wall time
    assert "clock.tick(st[\"step\"], wall" in inspect.getsource(RaceParallelMixin._rp_step)
