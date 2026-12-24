"""The model's port of the job command (crawler_app/jobs.py): two searches that run at the same time never share one.
Runs on Linux and Windows, unlike test_jobs.py; also tested here is how that file lists the programs of a search."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import test_jobs
from crawler_app import jobs
from crawler_app import rulz_job as rj

APP = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).with_name("fake_llama_server.py")
# a search as far as this file needs it: it chooses its port, says it, and runs until its input is closed
SEARCH = """
import sys
from crawler_app import jobs
server = jobs._ModelServer("llama-server", [])
print(server.port, flush=True)
sys.stdin.read()
"""


@pytest.fixture
def searches():
    """searches(n) starts n programs at once, each choosing a port, and gives the programs and their ports."""
    started = []

    def start(n: int):
        new = [subprocess.Popen([sys.executable, "-c", SEARCH], cwd=APP, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
               for _ in range(n)]
        started.extend(new)
        return new, [int(p.stdout.readline()) for p in new]

    yield start
    for p in started:
        p.kill()
        p.communicate()


@pytest.fixture
def servers():
    """servers() is a new _ModelServer, whose held port is let go after the test."""
    made = []

    def new():
        made.append(jobs._ModelServer("llama-server", []))
        return made[-1]

    yield new
    for s in made:
        if s._held is not None:
            s._held.close()


def few_ports(monkeypatch, n: int) -> range:
    """Leaves only n of the ports to choose from, all free now and not the first ones: other tests use those."""
    for first in range(jobs.SERVER_PORTS.stop - 2 * n, jobs.SERVER_PORTS.start, -2 * n):
        try:
            for port in range(first, first + 2 * n):
                jobs._hold(port).close()
        except OSError:
            continue
        monkeypatch.setattr(jobs, "SERVER_PORTS", range(first, first + 2 * n, 2))
        return jobs.SERVER_PORTS
    pytest.fail("no free ports on this PC")


def test_searches_started_at_once_each_get_a_port_of_their_own(searches):
    _, first = searches(6)
    _, later = searches(2)  # while the first ones run, though nothing listens on their ports yet
    ports = first + later
    assert len(set(ports)) == 8 and set(ports) <= set(jobs.SERVER_PORTS)


def test_ports_chosen_at_the_same_moment_differ(servers):
    with ThreadPoolExecutor(16) as pool:
        made = [f.result() for f in [pool.submit(servers) for _ in range(64)]]
    assert len({s.port for s in made}) == 64
    assert all(s.url == f"http://127.0.0.1:{s.port}" for s in made)


def test_the_port_is_kept_from_other_searches_but_free_for_the_model(monkeypatch, servers):
    ports = few_ports(monkeypatch, 2)
    a, b = servers(), servers()
    assert [a.port, b.port] == list(ports)
    jobs._hold(a.port).close()  # llama-server can take it
    with pytest.raises(OSError):
        jobs._hold(a.port + 1)


def test_a_search_ended_by_force_gives_its_port_back(searches):
    (p,), (port,) = searches(1)
    with pytest.raises(OSError):
        jobs._hold(port + 1)
    p.kill()
    p.wait(30)
    until = time.monotonic() + 30
    while True:
        try:
            jobs._hold(port + 1).close()
            return
        except OSError:
            assert time.monotonic() < until, "the port is still held"
            time.sleep(0.1)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("which", [0, 1])
def test_a_port_another_program_uses_is_passed_over(monkeypatch, servers, which, shared):
    ports = few_ports(monkeypatch, 2)
    with socket.socket() as other:
        if shared:  # as Python's own web server binds: on Windows a careless second program could join it
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", ports[0] + which))
        other.listen()
        assert servers().port == ports[1]
        jobs._hold(ports[0] + 1 - which).close()  # and the one next to it was let go again


def test_without_any_of_its_ports_a_search_still_gets_one(monkeypatch, servers):
    few_ports(monkeypatch, 1)
    servers()
    monkeypatch.setattr(rj, "free_port", lambda: 54321)
    last = servers()
    assert (last.port, last._held) == (54321, None)


def test_the_ports_are_below_those_a_system_hands_out():
    assert 1024 < min(jobs.SERVER_PORTS) and max(jobs.SERVER_PORTS) + 1 < 32768  # Linux's; Windows' begin at 49152
    assert jobs.SERVER_PORTS.step == 2  # the odd ones are the held ones


# ---- the pretend model ---------------------------------------------------------------------------------------------


def test_the_pretend_model_takes_the_port_and_a_second_one_cannot_join_it(monkeypatch, servers, tmp_path):
    few_ports(monkeypatch, 1)
    server = servers()

    def model(name: str) -> subprocess.Popen:
        (tmp_path / name).mkdir()
        return subprocess.Popen([sys.executable, str(FAKE), "--port", str(server.port)], stderr=subprocess.DEVNULL,
                                env={**os.environ, "FAKE_LLAMA_DIR": str(tmp_path / name)})

    first = model("a")
    try:
        until = time.monotonic() + 60
        while not server.healthy():
            assert first.poll() is None and time.monotonic() < until
            time.sleep(0.1)
        second = model("b")
        try:
            assert second.wait(60) != 0
        finally:
            second.kill()
            second.wait(30)
        assert first.poll() is None and server.healthy()
    finally:
        first.kill()
        first.wait(30)


# ---- descendants() of test_jobs.py ---------------------------------------------------------------------------------


def listed(monkeypatch, *tables, started: dict[int, int]) -> dict[int, int]:
    """descendants(10) on a PC whose lists of (pid, parent) are `tables`, one after the other."""
    left = list(tables)
    monkeypatch.setattr(rj, "_table", lambda: left.pop(0) if len(left) > 1 else left[0])
    monkeypatch.setattr(rj, "program", lambda pid: rj.Program(pid, started[pid], "x.exe") if pid in started else None)
    return dict(test_jobs.descendants(10))


def test_the_programs_of_a_search_are_its_children_and_theirs(monkeypatch):
    rows = [(30, 20), (20, 10), (10, 1), (40, 1), (50, 20)]  # 50 cannot be opened: it is ending
    assert listed(monkeypatch, rows, started={1: 0, 10: 100, 20: 100, 30: 300, 40: 400}) == {20: 100, 30: 300}


def test_a_program_older_than_its_parent_belongs_to_another_search(monkeypatch):
    # 20 is a program of this search, with an id that the ended parent of 30 had before it
    rows = [(10, 1), (20, 10), (30, 20), (31, 30)]
    assert listed(monkeypatch, rows, started={10: 100, 20: 500, 30: 400, 31: 600}) == {20: 500}


def test_an_id_handed_out_again_while_looking_is_left_out(monkeypatch):
    before, after = [(10, 1), (20, 10), (30, 10)], [(10, 1), (20, 10), (30, 99)]
    assert listed(monkeypatch, before, after, started={10: 100, 20: 200, 30: 900}) == {20: 200}


def test_a_search_that_has_ended_has_no_programs(monkeypatch):
    assert listed(monkeypatch, [(20, 10)], started={20: 200}) == {}
