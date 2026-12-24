"""2.3.0: the one fresh look at a server's queue (comfyapi.QueueReading), against a fake server."""
from __future__ import annotations

import time

from rulz_comfy_launcher.comfyapi import StatusPoller
from test_comfyapi_idle import fake, pump, pump_for, qapp   # noqa: F401


def test_it_gives_the_size_of_the_queue_without_watching(fake):   # noqa: F811
    fake.answers["/prompt"] = {"exec_info": {"queue_remaining": 3}}
    got = []
    poller = StatusPoller()
    poller.read_queue(fake.url + "/", got.append)
    assert got == []                       # never from inside the call
    assert pump(lambda: got)
    pump_for(0.1)
    assert got == [(1, 2)] and poller.watched() == []


def test_it_reads_the_whole_queue_when_the_size_is_not_given(fake):   # noqa: F811
    fake.answers.pop("/prompt", None)
    fake.answers["/queue"] = {"queue_running": [1], "queue_pending": [1, 2]}
    got = []
    poller = StatusPoller()
    poller.read_queue(fake.url, got.append)
    assert pump(lambda: got) and got == [(1, 2)]


def test_an_error_is_no_answer(fake):   # noqa: F811
    fake.mode = "error"
    got = []
    poller = StatusPoller()
    poller.read_queue(fake.url, got.append)
    assert pump(lambda: got) and got == [None]


def test_a_slow_server_is_given_up_after_the_limit(fake):   # noqa: F811
    fake.mode, fake.delay = "slow", 1.5
    got = []
    poller = StatusPoller()
    begin = time.monotonic()
    poller.read_queue(fake.url, got.append, 200)
    assert time.monotonic() - begin < 0.15     # the window is not blocked
    assert pump(lambda: got, 1.2) and got == [None]
    assert time.monotonic() - begin < 1.2
    pump_for(1.5)
    assert got == [None]                       # the late answer is not a second call


def test_a_cancelled_look_calls_nobody(fake):   # noqa: F811
    got = []
    poller = StatusPoller()
    poller.read_queue(fake.url, got.append).cancel()
    answered = poller.read_queue(fake.url, got.append)
    answered._finish((0, 0))
    answered.cancel()                          # between the answer and its delivery
    pump_for(0.2)
    assert got == []
