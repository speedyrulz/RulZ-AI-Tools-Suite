"""The time left: what it measures from, batches, stalls and the words."""
from captioner.eta import Eta


def run(total, steps):
    """An Eta fed these (time, done) pairs."""
    e = Eta()
    e.start(total)
    for t, done in steps:
        e.update(done, now=t)
    return e


def steady(total, n, every=5.0, start=0.0):
    return run(total, [(start + i * every, i) for i in range(n + 1)])


def test_nothing_until_two_rises_after_the_first():
    e = run(500, [(0, 0)])
    for t, done in ((100, 1), (105, 2)):
        assert e.text(done, now=t) == ""
        e.update(done, now=t)
    assert e.text(2, now=105) == ""
    e.update(3, now=110)
    assert e.text(3, now=110) == "12 a minute, about 41 min left"


def test_model_loading_and_captions_already_there_do_not_count():
    e = run(500, [(0, 0), (600, 1), (605, 2), (610, 3)])
    assert e.text(3, now=610).startswith("12 a minute")
    e = run(500, [(0, 300), (600, 301), (605, 302), (610, 303)])
    assert e.text(303, now=610) == "12 a minute, about 16 min left"


def test_repeating_the_same_count_changes_nothing():
    e = run(500, [(0, 0), (5, 1), (6, 1), (10, 2), (12, 2), (15, 3)])
    assert e.text(3, now=15).startswith("12 a minute")


def test_batches_are_not_silly():
    e = run(1000, [(0, 0), (300, 40)])
    e.update(48, now=330)
    assert e.text(48, now=330) == ""
    e.update(56, now=360)
    assert e.text(56, now=360) == "16 a minute, about 59 min left"
    assert e.text(56, now=385).startswith("16 a minute")  # between two batches nothing moves


def test_a_burst_of_answers_tells_nothing_yet():
    e = run(500, [(0, 0), (9, 1), (9.01, 2), (9.02, 3), (9.03, 4)])
    assert e.text(4, now=9.03) == ""


def test_follows_a_change_of_speed():
    e = steady(5000, 100)
    t, done = 500.0, 100
    for _ in range(100):
        t, done = t + 20, done + 1
        e.update(done, now=t)
    assert e.text(done, now=t).startswith("3 a minute")


def test_a_stall_grows_the_estimate_then_drops_it():
    e = steady(500, 10)
    assert e.text(10, now=50) == "12 a minute, about 41 min left"
    assert e.text(10, now=200) == "3 a minute, about 2 h 50 min left"
    assert e.text(10, now=351) == ""
    assert e.text(10, now=10 ** 9) == ""


def test_the_words():
    assert steady(12, 10).text(10, now=50) == "12 a minute, less than a minute left"
    assert steady(1570, 10).text(10, now=50) == "12 a minute, about 2 h 10 min left"
    assert steady(730, 10).text(10, now=50) == "12 a minute, about 1 h left"
    assert steady(20, 10, every=120).text(10, now=1200) == "30 an hour, about 20 min left"
    assert steady(10, 10).text(10, now=50) == ""


def test_start_and_a_count_going_down_begin_again():
    e = steady(500, 10)
    e.update(2, now=60)
    assert e.text(2, now=60) == ""
    e = steady(500, 10)
    e.start(500)
    assert e.text(10, now=50) == ""


def test_uses_the_clock_when_no_time_is_given():
    e = Eta()
    e.start(10)
    e.update(0)
    e.update(1)
    assert e.text(1) == ""
