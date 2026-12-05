from rulztrainer import notify, slowwatch
from rulztrainer.slowwatch import SlowWatch, counts_step, message


def run(watch, seconds, n, elements=1000):
    return [lvl for lvl in (watch.feed(seconds, elements) for _ in range(n)) if lvl is not None]


def test_steady_steps_say_nothing():
    assert run(SlowWatch(), 2.0, 60) == []


def test_fewer_than_ten_steps_say_nothing():
    w = SlowWatch()
    assert run(w, 1.0, 9) == []
    assert run(w, 10.0, 0) == []
    w2 = SlowWatch()
    assert run(w2, 50.0, 9) == []


def test_mixed_picture_sizes_at_constant_cost_say_nothing():
    w = SlowWatch()
    out = []
    for i in range(80):
        elements = (1000, 4000, 2500, 16000)[i % 4]
        out.append(w.feed(elements * 0.001, elements))
    assert [x for x in out if x] == []


def test_slowing_to_two_times_says_level_one_once():
    w = SlowWatch()
    assert run(w, 2.0, 20) == []
    assert run(w, 4.0, 40) == [1]


def test_slowing_further_adds_level_two_once():
    w = SlowWatch()
    run(w, 2.0, 20)
    assert run(w, 4.0, 30) == [1]
    assert run(w, 7.0, 40) == [2]
    assert w.ratio >= 3.0
    assert 6.9 < w.seconds_now < 7.1


def test_a_sudden_four_times_slowdown_passes_through_both_levels():
    w = SlowWatch()
    run(w, 2.0, 20)
    assert run(w, 8.0, 40) == [1, 2]  # the median of the window crosses 1.6x on its way to 4x


def test_reset_starts_again():
    w = SlowWatch()
    run(w, 2.0, 20)
    assert run(w, 4.0, 20) == [1]
    w.reset()
    assert run(w, 4.0, 40) == []  # 4 s is the new baseline
    assert run(w, 8.0, 40) == [1]  # and its own slowdown is said again


def test_message_windows_and_elsewhere():
    win = message(9.0, 2.34, windows=True)
    other = message(9.0, 2.34, windows=False)
    assert "9.0 s a step now" in win and "about 2.3x slower than at their fastest" in win
    assert "spilling into system memory" in win and "README" in win
    assert "spilling" not in other and "short of memory" in other and "heat" in other
    assert "block_swap" in win and "block_swap" in other


def test_message_reads_os_name(monkeypatch):
    monkeypatch.setattr(slowwatch.os, "name", "nt")
    assert "spilling" in message(5, 2)
    monkeypatch.setattr(slowwatch.os, "name", "posix")
    assert "spilling" not in message(5, 2)


def test_counts_step_skips_warmup_and_compiling():
    assert [counts_step(n, False) for n in range(1, 8)] == [False] * 5 + [True, True]
    assert counts_step(50, True) is False


def test_notify_formats_run_slow():
    assert "run_slow" in notify.LOCAL_KINDS and "run_slow" not in notify.DEFAULT_EVENTS
    title, text = notify.message({"kind": "run_slow", "source": "local", "job": "C:/jobs/my_run", "step": 1234,
                                  "seconds": 9.04, "ratio": 2.31})
    assert title == "Run getting slower"
    assert "my_run" in text and "C:" not in text and "step 1,234" in text
    assert "9.0 s a step now" in text and "2.3x" in text
    assert notify.event_key({"kind": "run_slow", "source": "local"}) == "run_slow"
