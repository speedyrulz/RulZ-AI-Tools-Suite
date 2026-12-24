"""Caption on vast.ai, tested with fakes: no network, no ssh, no key from this PC."""
import base64
import gzip
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest
from PySide6.QtGui import QColor, QImage

from captioner import backend, vast, vast_engine, vast_reaper, vast_runner, vast_watchdog
from captioner.config import DEFAULT_SETTINGS
from captioner.vast_engine import VastEngine

M9, M27_4, M122_3S, M122_4 = (vast.model_by_key(k) for k in ("9b-q8", "27b-q4", "122b-q3s", "122b-q4"))
SP = "C:/does-not-matter"
REAPERS = []


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nothing in these tests may reach vast.ai, Hugging Face or ssh, or read a real key."""
    def refuse(*a, **k):
        raise AssertionError("network or subprocess use in a test")
    monkeypatch.setattr(vast.requests, "request", refuse)
    monkeypatch.setattr(vast.subprocess, "run", refuse)
    monkeypatch.setattr(vast, "_key_files", lambda: [])
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    # each test starts and ends with no runs: an open run left behind would make the next window ask about it
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)
    yield
    for reaper in REAPERS:  # end the test's reaper threads before their folders go (the next test reuses names)
        reaper.stop.set()
        reaper.thread.join(10)
    alive = [r for r in REAPERS if r.thread.is_alive()]
    REAPERS.clear()
    assert not alive, "a reaper thread outlived its test"
    shutil.rmtree(vast.run_dir("x").parent, ignore_errors=True)
    vast.runs_file().unlink(missing_ok=True)


def find_bash():
    """A bash that really runs, or None. On Windows "bash" on PATH can be WSL's launcher (System32\\bash.exe), which
    fails when no Linux is installed, as on GitHub's Windows machines: Git for Windows' own bash is used there."""
    found = [shutil.which("bash")]
    if os.name == "nt":
        found = [p for p in found if p and "system32" not in p.lower()]
        for v in ("ProgramFiles", "ProgramW6432"):
            found += [os.path.join(os.environ.get(v, ""), "Git", *sub, "bash.exe") for sub in (("bin",), ("usr", "bin"))]
    for p in found:
        if p and os.path.isfile(p):
            try:
                if subprocess.run([p, "-c", "exit 0"], capture_output=True, timeout=30).returncode == 0:
                    return p
            except (OSError, subprocess.SubprocessError):
                pass
    return None


BASH = find_bash()


def bash_ok():
    return BASH is not None


# --------------------------------------------------------------------------- fit
def test_fit_is_per_gpu_not_total():
    # 3x RTX 4090 (24564 MB each, 73.7 GB in all) can't hold the 60 GB model: GPU 0 also carries mmproj, KV, compute
    assert not vast.fits(M122_3S, 3, 24564, 4096, 2)
    assert vast.fits(M122_3S, 4, 24564, 4096, 2)
    # 96 GB on one card holds the 85.3 GB model; 4x24 GB (96 GB in all) does not
    assert vast.fits(M122_4, 1, 97887, 4096, 2)
    assert not vast.fits(M122_4, 4, 24564, 4096, 2)
    # a card that is only just bigger than the model is too tight
    assert not vast.fits(M122_4, 1, 90000, 4096, 2)
    gpu0, other = vast.need_per_gpu(M122_3S, 3, 4096, 2)
    assert gpu0 > other and other == pytest.approx(60.034785216 / 3 * vast.SPLIT_SLACK + vast.PER_GPU_GB)


def test_recommended_levels_fit_their_cards():
    cards = {16: 16303, 24: 24564, 32: 32607, 48: 49140, 80: 81559, 96: 97887}
    for m in vast.MODELS:
        if m["level"] in cards:
            assert vast.fits(m, 1, cards[m["level"]], 4096, m["slots"]), m["key"]
    assert vast.fits(vast.model_by_key("122b-q3s"), 2, 49140, 4096, 2)  # 72 GB level on 2x48 GB


def test_more_context_or_slots_can_stop_a_fit():
    assert vast.fits(M27_4, 1, 24564, 4096, 4)
    assert not vast.fits(M27_4, 1, 24564, 32768, 4)


# --------------------------------------------------------------------------- offers
def good_offer(**kw):
    o = {"id": 1, "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24564, "dph_total": 0.4,
         "inet_down_cost": 0.005, "inet_up_cost": 0.005, "inet_down": 900, "disk_space": 200, "cuda_max_good": 12.8,
         "reliability2": 0.99, "verified": True, "rentable": True, "rented": False, "geolocation": "Oslo, NO"}
    o.update(kw)
    return o


@pytest.mark.parametrize("field,value", [
    ("gpu_ram", 12000), ("gpu_ram", float("nan")), ("num_gpus", 5), ("num_gpus", 0), ("inet_down_cost", 0.5),
    ("inet_up_cost", 0.5), ("inet_down", 100), ("disk_space", 10), ("cuda_max_good", 12.4), ("reliability2", 0.8),
    ("verified", False), ("rentable", False), ("rented", True), ("is_bid", True), ("geolocation", "Beijing, CN"),
    ("geolocation", ""), ("cpu_arch", "arm64"), ("dph_total", 0), ("dph_total", float("nan")), ("dph_total", "x")])
def test_offer_recheck_rejects_each_wrong_field(field, value):
    assert vast.offer_ok(good_offer(), M9, 4096, 4, 100)
    assert not vast.offer_ok(good_offer(**{field: value}), M9, 4096, 4, 100)


def test_offer_reliability_falls_back_when_reliability2_is_none():
    assert vast.offer_ok(good_offer(reliability2=None, reliability=0.99), M9, 4096, 4, 100)


def test_offer_recheck_needs_disk_for_model_and_two_uploads():
    need = vast.disk_gb(M9, 10_000)  # 9.5 + 0.9 + 2 x 4 GB + 20
    assert need == 39
    assert vast.offer_ok(good_offer(disk_space=need), M9, 4096, 4, 10_000)
    assert not vast.offer_ok(good_offer(disk_space=need - 1), M9, 4096, 4, 10_000)
    assert vast.disk_gb(M9, 10_000, 2048) > need  # bigger images, more disk


class FakeApi:
    def __init__(self, offers=()):
        self._offers = list(offers)
        self.queries, self.created, self.destroyed, self.stopped, self.started = [], [], [], [], []
        self.status = "running"
        self.on_create = None
        self.found = []

    def offers(self, q):
        self.queries.append(q)
        return self._offers

    def create(self, offer_id, payload, label):
        if self.on_create:
            self.on_create(payload, label)
        self.created.append((offer_id, payload, label))
        return 4242

    def instance(self, ident):
        return {"actual_status": self.status, "ssh_host": "ssh1.vast.ai", "ssh_port": 2222}

    def destroy(self, ident):
        self.destroyed.append(ident)
        return True

    def stop(self, ident):
        self.stopped.append(ident)
        return True

    def start(self, ident):
        self.started.append(ident)
        self.status = "running"
        return True

    def find_by_label(self, label):
        return list(self.found)


def test_search_lists_fitting_offers_cheapest_first_single_gpu_first():
    api = FakeApi([good_offer(id=1, num_gpus=2, dph_total=0.5), good_offer(id=2, dph_total=0.5),
                   good_offer(id=3, dph_total=0.3), good_offer(id=4, gpu_ram=12000, dph_total=0.1),
                   good_offer(id=5, geolocation="Shanghai, CN", dph_total=0.05)])
    rows = vast.search_offers(api, M9, 4096, 4, 100).rows
    assert [r["id"] for r in rows] == [3, 2, 1]
    assert rows[2]["n"] == 2 and rows[2]["total"] == pytest.approx(49.128)
    assert rows[0]["cost"] > 0 and rows[0]["hours"] > 0
    q = api.queries[0]
    assert q["cuda_max_good"] == {"gte": 12.8} and q["geolocation"] == {"notin": ["CN"]}
    assert q["cpu_arch"] == {"eq": "amd64"}
    assert q["allocated_storage"] == vast.disk_gb(M9, 100) and q["num_gpus"] == {"lte": 4}


# --------------------------------------------------------------------------- onstart and setup
def unpack(cmd):
    packed = re.search(r"echo ([A-Za-z0-9+/=]+)\|base64", cmd).group(1)
    return gzip.decompress(base64.b64decode(packed)).decode("utf-8")


def test_onstart_is_only_the_kill_switch_and_fits_the_limit():
    payload = vast.create_payload(M122_4, 6 * 3600, "rulz-cap-0123456789", 200, hf_token="hf_secret")
    assert len(payload["onstart"]) <= vast.ONSTART_LIMIT
    script = unpack(payload["onstart"])
    assert "\r" not in script
    # the hard deadline is counted on the instance from seconds: the PC's clock does not matter
    assert "D=$(( $(date +%s)+21600 ))" in script and f"+{vast.RECOVERY_HOURS * 3600} ))" in script
    # the kill-switch check is retried with backoff, and a failure halts the instance and still runs the watchdog
    assert "for i in 1 2 3 4 5 6;do $PY wd.py check" in script and "sleep $((i*10))" in script
    fail_line = next(line for line in script.splitlines() if line.startswith("[ $ok = 1 ]"))
    assert "halt" in fail_line and "D=$(( $(date +%s)+120 ))" in fail_line
    assert "kill -0 $(cat wd.pid)" in script
    assert f"-A {vast.UA}" in script and "wd.py halt" in script  # a User-Agent; python when there is no curl
    assert "curl -fsSL" not in script  # downloads are setup.sh's
    compile(script[script.index("<<'RZW'\n") + 8:script.index("RZW\nok=0")], "wd", "exec")
    assert payload["env"] == {"HF_TOKEN": "hf_secret"} and "hf_secret" not in payload["onstart"]


@pytest.mark.skipif(not bash_ok(), reason="no bash here")
def test_status_done_is_never_overwritten(tmp_path):
    st = next(line for line in vast.bootstrap(60).splitlines() if line.startswith("st()"))
    (tmp_path / "status").write_text("done\n")
    (tmp_path / "t.sh").write_bytes((st + "\nst failed oops\n").encode())
    assert subprocess.Popen([BASH, "t.sh"], cwd=str(tmp_path)).wait(timeout=60) == 0
    assert (tmp_path / "status").read_text() == "done\n"
    (tmp_path / "status").write_text("running\n")
    subprocess.Popen([BASH, "t.sh"], cwd=str(tmp_path)).wait(timeout=60)
    assert (tmp_path / "status").read_text() == "failed\n"


@pytest.mark.skipif(not bash_ok(), reason="no bash here")
def test_scripts_are_valid_bash(tmp_path):
    for name, text in (("boot.sh", vast.bootstrap(3600)),
                       ("setup.sh", vast.setup_script(M122_4, 2, 2, 4096, DEFAULT_SETTINGS))):
        f = tmp_path / name
        f.write_bytes(vast._lf(text).encode())
        assert subprocess.Popen([BASH, "-n", str(f)]).wait(timeout=60) == 0, name  # run() is blocked here


def test_setup_script_has_the_checked_values():
    s = vast.setup_script(M122_3S, 3, 2, 4096, dict(DEFAULT_SETTINGS, disable_thinking=False, thinking_budget=256))
    assert "\r" not in s
    assert f"dl '{vast.hf_url(M122_3S['repo'], M122_3S['file'])}' {M122_3S['size']} model.gguf" in s
    assert f"-c 8192 --parallel 2 --host 127.0.0.1 --port {vast.PORT} --reasoning-budget 256 --split-mode layer" in s
    assert "-ngl 999" in s and "$(ev HF_TOKEN)" in s and "--config -" in s
    one = vast.setup_script(M9, 1, 4, 4096, DEFAULT_SETTINGS)
    assert "--reasoning off >server.log" in one and "split-mode" not in one


def test_payload_never_carries_the_vast_key_and_rejects_a_bad_token():
    s = dict(DEFAULT_SETTINGS, vast_api_key="vast-secret")
    p = vast.create_payload(M9, 3600, "rulz-cap-x", 50)
    assert p["env"] == {} and "vast-secret" not in json.dumps(p) and json.dumps(s)
    assert p["runtype"] == "ssh" and p["image"] == vast.IMAGE
    for bad in ('hf_a"b', "hf_a b", "hf_a\nb", "hf_a\\b", "hf_a'b"):
        assert not vast.valid_token(bad)
        with pytest.raises(ValueError):
            vast.create_payload(M9, 3600, "rulz-cap-x", 50, hf_token=bad)
    assert vast.valid_token("hf_AbC123") and vast.valid_token("")


def test_custom_model_paths_are_checked():
    assert vast.valid_repo_path("owner/name", "mmproj/x-BF16.gguf")
    for repo, path in (("owner", "a.gguf"), ("o/n", "../a.gguf"), ("o/n", "a b.gguf"), ("o/n;rm", "a.gguf"),
                       ("o/n", "")):
        assert not vast.valid_repo_path(repo, path)
    with pytest.raises(ValueError):
        vast.setup_script(vast.custom_model("o/n", "a$(x).gguf", "m.gguf", 1, 1), 1, 1, 4096, DEFAULT_SETTINGS)


def test_ssh_address_is_checked():
    vast.Remote("ssh4.vast.ai", 22, SP)
    vast.Remote("203.0.113.5", 40022, SP)
    for host, port in (("-oProxyCommand=x", 22), ("h:/x", 22), ("h", 0), ("h", 70000), ("a b", 22), ("", 22)):
        with pytest.raises(ValueError):
            vast.Remote(host, port, SP)


def test_hf_size_reads_the_linked_size():
    class R:
        def __init__(self, status, headers):
            self.status_code, self.headers = status, headers
    calls = []

    def http(method, url, **kw):
        calls.append((method, url, kw["headers"]))
        return R(302, {"x-linked-size": "1234"})
    assert vast.hf_size("o/n", "a.gguf", "", http) == 1234
    assert calls == [("HEAD", "https://huggingface.co/o/n/resolve/main/a.gguf", {})]
    with pytest.raises(RuntimeError):
        vast.hf_size("o/n", "a.gguf", "", lambda *a, **k: R(404, {}))


# --------------------------------------------------------------------------- watchdog
def test_watchdog_decisions():
    d = vast_watchdog.decide
    idle = vast_watchdog.IDLE
    # the hard deadline always wins
    assert d(1000, 1000, 0, 999, "running", True, True) == "deadline"
    # finished (done or failed) and no heartbeat for 30 minutes
    assert d(10_000, 1e9, 0, 10_000 - idle, "done", True, True) == "finished"
    assert d(10_000, 1e9, 0, 10_000 - idle, "failed", True, False) == "finished"
    assert d(10_000, 1e9, 0, 10_000 - idle + 1, "done", True, True) is None
    # still captioning: no idle stop however long the app is gone (only the deadline)
    assert d(100_000, 1e9, 0, 1, "running", True, True) is None
    # setup.sh (and the runner under it) died without writing a status: counts as finished (failed)
    assert d(100_000, 1e9, 0, 1, "running", True, False) == "finished"
    # nothing uploaded and no contact for 30 minutes after boot: the app died during setup
    assert d(5000 + idle, 1e9, 5000, None, "downloading", False, True) == "setup"
    assert d(5000 + idle - 1, 1e9, 5000, None, "downloading", False, True) is None
    # images uploaded, model still loading: wait (the runner will finish or fail)
    assert d(100_000, 1e9, 0, 1, "loading", True, True) is None


class Resp:
    status = 200

    def read(self):
        return b'{"success": true}'

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_watchdog_stop_request_uses_the_instance_key_in_a_header_only(monkeypatch):
    monkeypatch.setenv("CONTAINER_ID", "C.77")
    monkeypatch.setenv("CONTAINER_API_KEY", "inst-secret")
    seen = []

    def opener(req, timeout):
        seen.append(req)
        return Resp()
    assert vast_watchdog.call("PUT", {"state": "stopped"}, opener) == 200
    req = seen[0]
    assert req.full_url == "https://console.vast.ai/api/v0/instances/77/" and req.get_method() == "PUT"
    assert json.loads(req.data) == {"state": "stopped"} and req.headers["Authorization"] == "Bearer inst-secret"
    assert req.headers["User-agent"] == vast_watchdog.UA
    monkeypatch.delenv("CONTAINER_API_KEY")
    monkeypatch.setattr(vast_watchdog, "env", lambda n: "" if n == "CONTAINER_API_KEY" else "77")
    assert vast_watchdog.call("GET", opener=opener) is None  # no key: the check fails, the bootstrap halts


def test_watchdog_loop_survives_a_bad_tick(monkeypatch):
    ticks = []

    def boom(*a):
        ticks.append(1)
        raise OSError("disk full")

    def sleep(s):
        if len(ticks) >= 3:
            raise KeyboardInterrupt
    monkeypatch.setattr(vast_watchdog, "decide", boom)
    monkeypatch.setattr(vast_watchdog.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        vast_watchdog.main(["run", "1e12"])
    assert len(ticks) == 3


# --------------------------------------------------------------------------- runner
class FakeSession:
    def __init__(self):
        self.bodies = []

    def post(self, url, json, headers, timeout):
        self.bodies.append(json)

        class R:
            status_code = 200

            @staticmethod
            def json():
                return {"choices": [{"message": {"content": "a cat"}, "finish_reason": "stop"}]}
        return R()


@pytest.mark.parametrize("over", [{}, {"disable_thinking": False, "thinking_budget": 512},
                                  {"disable_thinking": False, "thinking_budget": -1, "temperature": 0.9}])
def test_runner_request_body_matches_the_local_engine(over):
    s = dict(DEFAULT_SETTINGS, **over)
    sess = FakeSession()
    ep = {"url": "http://x/v1", "model": "default", "name": "x"}
    backend.request_caption(ep, "QUJD", "be brief", "Caption this.", s, sess)
    assert vast_runner.build_body("QUJD", "be brief", "Caption this.", s) == sess.bodies[0]
    sess.bodies.clear()
    backend.request_caption(ep, "QUJD", "  ", "", s, sess)
    assert vast_runner.build_body("QUJD", "  ", "", s) == sess.bodies[0]


def test_runner_skips_done_ids_and_cuts_a_partial_line(tmp_path, monkeypatch):
    monkeypatch.setattr(vast_runner, "W", str(tmp_path))
    (tmp_path / "images").mkdir()
    for i in ("a", "b", "c"):
        (tmp_path / "images" / f"{i}.jpg").write_bytes(b"jpg")
    (tmp_path / "results.jsonl").write_bytes(b'{"id": "a", "content": "x", "finish_reason": "stop", "error": null}\n'
                                             b'{"id": "b", "cont')
    asked = []

    def fake_caption(body, opener, wait):
        asked.append(body)
        return {"content": "a dog", "finish_reason": "length", "error": None}
    monkeypatch.setattr(vast_runner, "caption", fake_caption)
    r = vast_runner.Runner({"ids": ["a", "b", "c"], "system": "", "user": "u", "settings": DEFAULT_SETTINGS})
    assert r.run(2) is None
    lines = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted(x["id"] for x in lines) == ["a", "b", "c"] and len(asked) == 2
    prog = json.loads((tmp_path / "progress.json").read_text())
    assert prog["done"] == 3 and prog["total"] == 3


def test_runner_retries_like_the_local_engine():
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.URLError(ConnectionRefusedError())
    waits = []
    with pytest.raises(vast_runner.ServerDown):
        vast_runner.caption({}, opener, waits.append)
    assert len(calls) == vast_runner.MAX_ATTEMPTS and waits == [1.0, 2.0, 4.0]

    def bad_request(req, timeout):
        raise urllib.error.HTTPError("u", 400, "bad", {}, None)
    assert "HTTP 400" in vast_runner.caption({}, bad_request, waits.append)["error"]

    def cut_reply(req, timeout):  # llama-server died mid-reply
        raise http.client.IncompleteRead(b"")
    assert vast_runner.is_retryable(http.client.IncompleteRead(b""))
    with pytest.raises(vast_runner.ServerDown):
        vast_runner.caption({}, cut_reply, lambda s: None)


def test_runner_never_uses_a_proxy_for_the_local_server():
    opener = vast_runner.OPEN.__self__
    assert all(not getattr(h, "proxies", None) for h in opener.handlers)  # an empty ProxyHandler: no proxy at all
    assert vast_runner.OPEN is not urllib.request.urlopen


def test_runner_refuses_layers_on_the_cpu():
    assert vast_runner.offload_problem("load_tensors: offloaded 65/65 layers to GPU\n"
                                       "load_tensors:   CPU_Mapped model buffer size =  1035.00 MiB\n"
                                       "load_tensors:        CUDA0 model buffer size = 8000.00 MiB") is None
    assert "48 of 65" in vast_runner.offload_problem("load_tensors: offloaded 48/65 layers to GPU")
    assert vast_runner.offload_problem("nothing about layers") is not None
    assert "CPU memory" in vast_runner.offload_problem(  # experts left on the CPU, every layer "offloaded"
        "offloaded 49/49 layers to GPU\n CPU_Mapped model buffer size = 30000.00 MiB\n"
        " CUDA0 model buffer size = 50000.00 MiB")


# --------------------------------------------------------------------------- reaper
def test_reaper_destroys_when_the_app_dies_before_arming(tmp_path):
    marker = tmp_path / "m"
    vast_reaper.write(marker, "active")
    api = FakeApi()
    alive = iter([True, True, False])
    assert vast_reaper.watch(7, api, 1, marker, 1e12, sleep=lambda s: None, alive=lambda p: next(alive),
                             log=lambda m: None) == 0
    assert api.destroyed == [7] and vast_reaper.state(marker) == "destroyed"


def test_reaper_leaves_an_armed_run_alone(tmp_path):
    marker = tmp_path / "m"
    vast_reaper.write(marker, "armed")
    api = FakeApi()
    assert vast_reaper.watch(7, api, 1, marker, 0, alive=lambda p: False, log=lambda m: None) == 0
    assert api.destroyed == [] and vast_reaper.state(marker) == "disarmed"


# --------------------------------------------------------------------------- engine
def _image(path):
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


def collect(engine, ack=True):
    """The window's part: record what arrives and acknowledge it."""
    got = {"captioned": [], "failed": [], "warning": [], "items": []}

    def on_item(item):
        got["items"].append(item)
        if item["kind"] == "caption":
            got["captioned"].append((item["path"], item["text"]))
            if item["cut"]:
                got["warning"].append((item["path"], backend.CUT_OFF))
        else:
            got["failed"].append((item["path"], item["text"]))
        if ack:
            engine.ack(item["run"], item["id"])
    engine.item.connect(on_item)
    return got


def test_results_are_read_like_the_local_engine():
    s = dict(DEFAULT_SETTINGS, prefix="ohwx, ")
    r = VastEngine.result
    assert r({"content": "<think>hm</think> a  cat", "finish_reason": "stop", "error": None}, s) == \
        ("caption", "ohwx, a cat", False)
    assert r({"content": "a dog", "finish_reason": "length", "error": None}, s) == ("caption", "ohwx, a dog", True)
    assert r({"content": "", "finish_reason": "length", "error": "OUT_OF_TOKENS"}, s) == \
        ("failed", backend.OUT_OF_TOKENS, False)
    assert r({"content": "", "error": "HTTP 500: boom"}, s) == ("failed", "HTTP 500: boom", False)
    assert r({"content": "   ", "finish_reason": "stop", "error": None}, s) == \
        ("failed", "Model returned an empty caption", False)


class FakeRemote:
    """The instance: the watchdog runs, and the poll command gets status and results.jsonl from the asked offset."""

    def __init__(self, results, status="done", fail_polls=0, on_ssh=None):
        self.results, self.status, self.fail_polls, self.on_ssh = results, status, fail_polls, on_ssh
        self.commands, self.uploaded, self.manifest, self.setup = [], [], None, None

    def ssh(self, command, timeout=60, cancel=None):
        self.commands.append(command)
        if self.on_ssh:
            self.on_ssh(command)
        if "@R" in command:
            m = re.search(r"tail -c \+(\d+)", command)
            if m and self.fail_polls:
                self.fail_polls -= 1
                return 255, b"", b"connection closed"
            status = self.status if m else "waiting"
            body = self.results[int(m.group(1)) - 1:] if m else b""
            head = (f"Welcome to vast.ai\n@S {status}\n@W 1\n@M \n@P {{}}\n@L {len(self.results)}\n@R\n").encode()
            return 0, head + body, b""
        return 0, b"", b""

    def put(self, local, remote_path, timeout=0, cancel=None):
        import tarfile
        if remote_path.endswith("setup.sh"):
            self.setup = open(local, encoding="utf-8").read()
            return 0, b"", b""
        with tarfile.open(local) as t:
            self.uploaded = sorted(t.getnames())
            self.manifest = json.load(t.extractfile("manifest.json"))
        return 0, b"", b""


class _ReaperStopped(Exception):
    pass


class ThreadReaper:
    """The real vast_reaper.watch in a thread, standing in for the detached process. Its deadline is far off (a
    slow test must not reach it), and the test's end stops it (so it never writes to the next test's marker)."""

    def __init__(self, iid, key, marker, deadline, log_path, api=None):
        self.api = api or FakeApi()
        self.marker = marker
        self.stop = threading.Event()
        REAPERS.append(self)
        self.thread = threading.Thread(target=self._run, args=(iid,), daemon=True)
        self.thread.start()

    def _sleep(self, s):
        if self.stop.wait(s):
            raise _ReaperStopped()

    def _run(self, iid):
        try:
            vast_reaper.watch(iid, self.api, 0, self.marker, time.time() + 3600, poll=0.02, sleep=self._sleep,
                              alive=lambda p: True, log=lambda m: None)
        except _ReaperStopped:
            pass

    def poll(self):
        return None if self.thread.is_alive() else 0


def make_engine(api, remote, reaper=ThreadReaper):
    clock = [1000.0]

    def sleep(s):
        clock[0] += s
    e = VastEngine(api_factory=lambda key: api, remote_factory=lambda h, p, k: remote, sleep=sleep,
                   clock=lambda: clock[0], reaper_starter=reaper)
    e.ACK_TIMEOUT_S = 0.2
    return e


def job_for(paths, after="destroy", run_id="run1"):
    return {"run_id": run_id, "key": "k", "offer": {"id": 9, "gpu": "RTX 4090", "n": 1, "dph": 0.4}, "model": M9,
            "slots": 4, "ctx": 4096, "after": after, "cap_hours": 6, "paths": paths, "system": "sys", "user": "u",
            "s": dict(DEFAULT_SETTINGS), "hf_token": ""}


def results_for(ids, skip=(), errors=()):
    out = b""
    for i in ids:
        if i in skip:
            continue
        rec = {"id": i, "content": "" if i in errors else f"cap {i}", "finish_reason": "stop",
               "error": "HTTP 500: boom" if i in errors else None}
        out += json.dumps(rec).encode() + b"\n"
    return out


def run_of(run_id="run1"):
    return next(r for r in vast.load_runs() if r["run_id"] == run_id)


def start_engine(e, job):
    e._begin(job["run_id"], False)
    e.run_new(job)


def test_state_file_is_written_before_the_create_call(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    seen = []
    api.on_create = lambda payload, label: seen.append(
        [(r["state"], r["label"], r["instance_id"]) for r in vast.load_runs() if r["label"] == label])
    e = make_engine(api, FakeRemote(results_for(["000000"])))
    collect(e)
    start_engine(e, job_for(paths))
    assert seen == [[("creating", api.created[0][2], None)]]


def test_full_run_destroys_after_the_count_check_and_the_acks(tmp_path):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    (tmp_path / "b.txt").write_text("old", encoding="utf-8")
    api = FakeApi()
    remote = FakeRemote(results_for(["000000", "000001"]), fail_polls=1)
    e = make_engine(api, remote)
    got = collect(e)
    start_engine(e, job_for(paths))
    assert got["captioned"] == [(paths[0], "cap 000000"), (paths[1], "cap 000001")]
    assert api.destroyed == [4242] and api.stopped == [] and e.stop_reason == ""
    assert remote.uploaded == ["images", "images/000000.jpg", "images/000001.jpg", "manifest.json", "runner.py"]
    assert remote.manifest["ids"] == ["000000", "000001"] and remote.manifest["system"] == "sys"
    assert remote.setup and "model.gguf" in remote.setup and "\r" not in remote.setup
    run = run_of()
    assert run["state"] == "closed" and run["started"] and run["uploaded"]
    assert run["ids"]["000001"]["hash"] == vast.text_hash("old") and run["ids"]["000000"]["hash"] is None
    applied = (vast.run_dir("run1") / "applied.txt").read_text().split()
    assert sorted(applied) == ["000000", "000001"]
    # setup.sh is started only after the watchdog was seen running
    arm = next(i for i, c in enumerate(remote.commands) if "@W" in c)
    assert arm < next(i for i, c in enumerate(remote.commands) if "setup.sh" in c)


def test_started_is_saved_before_the_runner_can_start(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    seen = []

    def on_ssh(command):
        if "touch hb ready" in command:
            seen.append(run_of()["started"])
    e = make_engine(FakeApi(), FakeRemote(results_for(["000000"]), on_ssh=on_ssh))
    collect(e)
    start_engine(e, job_for(paths))
    assert seen == [True]


def test_errors_never_count_as_captions(tmp_path):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    for after in ("destroy", "stop"):
        api = FakeApi()
        e = make_engine(api, FakeRemote(results_for(["000000", "000001"], errors=["000001"])))
        got = collect(e)
        start_engine(e, job_for(paths, after=after, run_id="r-" + after))
        assert api.destroyed == [] and api.stopped == [4242], after
        assert "1 image(s) got no caption" in e.stop_reason
        assert run_of("r-" + after)["state"] == "stopped"  # open: offered again, never "kept" silently
        assert got["failed"] == [(paths[1], "HTTP 500: boom")]


def test_missing_results_stop_instead_of_destroy(tmp_path):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    api = FakeApi()
    e = make_engine(api, FakeRemote(results_for(["000000", "000001"], skip=["000001"]), status="failed"))
    collect(e)
    start_engine(e, job_for(paths))
    assert api.destroyed == [] and api.stopped == [4242]
    assert "stopped instead of destroyed" in e.stop_reason
    assert [r for r in vast.open_runs() if r["instance_id"] == 4242][0]["state"] == "stopped"


def test_unacknowledged_results_keep_the_run_open(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, FakeRemote(results_for(["000000"])))
    collect(e, ack=False)  # the window never got to them (it closed, say)
    start_engine(e, job_for(paths))
    assert api.destroyed == [] and api.stopped == [4242]
    assert "not every caption was written yet" in e.stop_reason and run_of()["state"] == "stopped"


def test_stop_when_finished_keeps_the_instance(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, FakeRemote(results_for(["000000"])))
    collect(e)
    start_engine(e, job_for(paths, after="stop"))
    assert api.stopped == [4242] and api.destroyed == []
    assert not vast.open_runs() and run_of()["state"] == "kept"  # not asked about at start


def test_failed_create_leaves_no_open_run(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()

    def refuse(payload, label):
        raise RuntimeError("vast.ai refused the rental (HTTP 400)")
    api.on_create = refuse
    e = make_engine(api, FakeRemote(b""))
    start_engine(e, job_for(paths))
    assert "Renting failed" in e.stop_reason and not vast.open_runs()


def test_unclear_create_keeps_the_run_open(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()

    def unclear(payload, label):
        raise vast.UnclearCreate("unclear")
    api.on_create = unclear
    e = make_engine(api, FakeRemote(b""))
    start_engine(e, job_for(paths))
    runs = vast.open_runs()
    assert len(runs) == 1 and runs[0]["state"] == "creating" and runs[0]["instance_id"] is None
    assert "Renting may have failed" in e.stop_reason


def test_a_bad_token_rents_nothing_and_records_nothing(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, FakeRemote(b""))
    start_engine(e, dict(job_for(paths), hf_token='bad"token'))
    assert api.created == [] and vast.load_runs() == [] and "token" in e.stop_reason


def test_unclear_create_answers_are_looked_up_by_label():
    calls = []

    class R:
        content = b"{}"

        def __init__(self, status, data=None):
            self.status_code, self._data = status, data or {}

        def json(self):
            return self._data

    def http(method, url, **kw):
        calls.append((method, url))
        if method == "PUT":
            return R(408)  # a timeout answer: the rental may exist
        if method == "GET" and url.endswith("instances/"):
            return R(200, {"instances": [{"id": 5, "label": "rulz-cap-x"}, {"id": 6, "label": "other"}]})
        if method == "DELETE":
            return R(200)
        return R(404)
    api = vast.VastApi("k", http=http, sleep=lambda s: None)
    with pytest.raises(vast.UnclearCreate, match=r"destroyed instance\(s\) \[5\]"):  # stays unresolved
        api.create(1, {}, "rulz-cap-x")
    assert ("DELETE", vast.BASE + "instances/5/") in calls and ("DELETE", vast.BASE + "instances/6/") not in calls

    def nothing(method, url, **kw):
        if method == "PUT":
            raise TimeoutError()
        return R(200, {"instances": []})
    with pytest.raises(vast.UnclearCreate):
        vast.VastApi("k", http=nothing, sleep=lambda s: None).create(1, {}, "rulz-cap-y")


def test_a_run_that_failed_before_any_result_is_destroyed(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, FakeRemote(b"", status="failed"))
    collect(e)
    start_engine(e, job_for(paths))
    assert api.destroyed == [4242] and api.stopped == [] and "failed" in e.stop_reason


def test_heartbeat_is_touched_during_a_long_encode(tmp_path, monkeypatch):
    # one encoding thread, two images ahead: the fake clock is moved by one thread, and never more than two images' time
    # ahead of the upload, so ten images always bring at least three heartbeats besides those of the other steps
    monkeypatch.setattr(vast_engine, "ENCODE_WORKERS", 1)
    paths = [_image(tmp_path / f"{n}.png") for n in "abcdefghij"]
    api = FakeApi()
    remote = FakeRemote(results_for([f"{n:06d}" for n in range(10)]))
    e = make_engine(api, remote)
    collect(e)
    real = backend.encode_image

    def slow(path, side):
        e.sleep(90)  # the fake clock: 90 s per image
        return real(path, side)
    monkeypatch.setattr(backend, "encode_image", slow)
    start_engine(e, job_for(paths))
    touches = [c for c in remote.commands if c.endswith("touch /root/cap/hb")]
    assert len(touches) >= 4 and api.destroyed == [4242]


def test_a_cut_off_last_line_does_not_spin(tmp_path):
    paths = [_image(tmp_path / f"{n}.png") for n in "ab"]
    api = FakeApi()
    remote = FakeRemote(results_for(["000000"]) + b'{"id": "000001", "cont')
    e = make_engine(api, remote)
    collect(e)
    start_engine(e, job_for(paths))
    assert api.stopped == [4242] and api.destroyed == []
    assert sum("tail -c +" in c for c in remote.commands) < 10


def test_an_error_after_create_stops_or_destroys_and_keeps_the_run(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    # nothing started on it yet: destroyed
    api = FakeApi()
    e = make_engine(api, FakeRemote(b""))
    e.remote_factory = lambda h, p, k: vast.Remote("bad host!", p, k)
    start_engine(e, job_for(paths))
    assert api.destroyed == [4242] and "destroyed" in e.stop_reason and not vast.open_runs()
    # the runner may have started (a recovered run): stopped, and the run stays open
    run = dict(run_of(), state="stopped", started=True, uploaded=True, manifest=["000000"], run_id="r2")
    vast.save_run(run)
    api = FakeApi()
    api.status = "exited"
    e = make_engine(api, FakeRemote(b""))
    e.remote_factory = lambda h, p, k: vast.Remote("bad host!", p, k)
    e._begin("r2", True)
    e.run_recover(run, "k", "download")
    assert api.stopped == [4242] and api.destroyed == [] and run_of("r2")["state"] == "stopped"


def test_cancel_during_a_pull_hands_nothing_on_and_does_what_the_user_chose(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, None)

    def on_ssh(command):
        if "tail -c +" in command:
            e.cancel("stop")  # the user pressed Stop while this pull was on its way
    e.remote_factory = lambda h, p, k: FakeRemote(results_for(["000000"]), on_ssh=on_ssh)
    got = collect(e)
    start_engine(e, job_for(paths))  # after="destroy", but the user chose stop
    assert got["items"] == [] and api.stopped == [4242] and api.destroyed == []


def test_abandon_leaves_the_instance_alone(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, None)
    e.remote_factory = lambda h, p, k: FakeRemote(results_for(["000000"]), on_ssh=lambda c: e.abandon()
                                                   if "tail -c +" in c else None)
    got = collect(e)
    start_engine(e, job_for(paths))
    assert got["items"] == [] and api.stopped == [] and api.destroyed == []
    assert run_of()["state"] == "active"


def test_start_and_recover_refuse_while_a_run_goes():
    e = VastEngine(reaper_starter=lambda *a: None)
    e.active = True
    assert e.start(job_for([])) is False and e.recover({"run_id": "x"}, "k") is False


def test_parse_poll_ignores_a_banner_and_keeps_whole_lines():
    fields, chunk = vast.parse_poll(b"banner\n@S running\n@W 1\n@M Captioning\n@P {\"done\": 1}\n@L 99\n@R\n"
                                    b'{"id": "1"}\n{"id": "2"')
    assert fields == {"status": "running", "message": "Captioning", "progress": {"done": 1}, "size": 99,
                      "watchdog": True}
    assert vast.complete_lines(chunk) == b'{"id": "1"}\n'
    assert vast.parse_poll(b"Permission denied") == (None, b"")
    assert vast.parse_poll(b"@S waiting\n@W 0\n@R")[0]["watchdog"] is False


def test_key_lookup_order(monkeypatch, tmp_path):
    f = tmp_path / "vast_api_key"
    f.write_text("from-cli\n", encoding="utf-8")
    monkeypatch.setattr(vast, "_key_files", lambda: [f])
    assert vast.api_key({"vast_api_key": ""}) == ("from-cli", f"vastai CLI ({f})")
    monkeypatch.setenv("VAST_API_KEY", "from-env")
    assert vast.api_key({"vast_api_key": ""})[0] == "from-env"
    assert vast.api_key({"vast_api_key": " saved "}) == ("saved", "saved in this app")


# --------------------------------------------------------------------------- state file
def test_save_run_keeps_other_runs_when_the_file_is_locked_for_a_moment(monkeypatch):
    vast.save_run({"run_id": "a", "state": "active"})
    real_open = open
    fails = [2]

    def flaky(path, *a, **k):
        if str(path).endswith("vast_runs.json") and fails[0]:
            fails[0] -= 1
            raise PermissionError(13, "locked")
        return real_open(path, *a, **k)
    monkeypatch.setattr("builtins.open", flaky)
    vast.save_run({"run_id": "b", "state": "active"}, wait=0)
    monkeypatch.setattr("builtins.open", real_open)
    assert sorted(r["run_id"] for r in vast.load_runs()) == ["a", "b"]
    assert not list(vast.runs_file().parent.glob("vast_runs.*.tmp"))


def test_save_run_never_drops_runs_on_a_lasting_error(monkeypatch):
    vast.save_run({"run_id": "a", "state": "active"})
    real_open = open

    def locked(path, *a, **k):
        if str(path).endswith("vast_runs.json"):
            raise PermissionError(13, "locked")
        return real_open(path, *a, **k)
    monkeypatch.setattr("builtins.open", locked)
    with pytest.raises(OSError):
        vast.save_run({"run_id": "b", "state": "active"}, tries=2, wait=0)
    monkeypatch.setattr("builtins.open", real_open)
    assert [r["run_id"] for r in vast.load_runs()] == ["a"]


def test_a_broken_runs_file_is_copied_aside():
    vast.runs_file().parent.mkdir(parents=True, exist_ok=True)
    vast.runs_file().write_text("{not json", encoding="utf-8")
    vast.save_run({"run_id": "b", "state": "active"})
    assert [r["run_id"] for r in vast.load_runs()] == ["b"]
    bad = list(vast.runs_file().parent.glob("vast_runs.bad-*.json"))
    assert bad and bad[0].read_text(encoding="utf-8") == "{not json"
    for f in bad:
        f.unlink()


# --------------------------------------------------------------------------- recovery
def recovered_run(paths, run_id="r1", started=True):
    return {"run_id": run_id, "label": "rulz-cap-" + run_id, "instance_id": 77, "state": "stopped",
            "after": "destroy", "created": 1, "deadline": 2,
            "ids": {f"{n:06d}": {"path": p, "hash": None} for n, p in enumerate(paths)},
            "manifest": [f"{n:06d}" for n in range(len(paths))],
            "settings": {"prefix": "", "suffix": "", "single_line": True}, "started": started, "uploaded": started}


def test_recovery_downloads_from_a_stopped_instance(tmp_path):
    p = _image(tmp_path / "a.png")
    run = recovered_run([p])
    vast.save_run(run)
    api = FakeApi()
    api.status = "exited"
    e = make_engine(api, FakeRemote(results_for(["000000"])))
    got = collect(e)
    e._begin("r1", True)
    e.run_recover(run, "k", "download")
    assert api.started == [77] and api.destroyed == [77]
    assert got["captioned"] == [(p, "cap 000000")]
    assert not vast.open_runs()


def test_recovery_trims_a_half_written_line_and_replays_only_unwritten_results(tmp_path):
    paths = [_image(tmp_path / f"{n}.png") for n in "abc"]
    run = recovered_run(paths)
    vast.save_run(run)
    full = results_for(["000000", "000001", "000002"])
    lines = full.splitlines(keepends=True)
    folder = vast.run_dir("r1")
    folder.mkdir(parents=True)
    (folder / "results.jsonl").write_bytes(lines[0] + lines[1] + lines[2][:10])  # crash while appending line 3
    (folder / "applied.txt").write_text("000000\n")  # line 1 was written before the crash
    api = FakeApi()
    e = make_engine(api, FakeRemote(full))
    got = collect(e)
    e._begin("r1", True)
    e.run_recover(run, "k", "download")
    assert [i["id"] for i in got["items"]] == ["000001", "000002"]  # replayed once each, line 1 skipped
    assert (folder / "results.jsonl").read_bytes() == full
    assert api.destroyed == [77]


def test_recovery_of_a_run_that_never_started_destroys_it(tmp_path):
    run = recovered_run([_image(tmp_path / "a.png")], started=False)
    vast.save_run(run)
    api = FakeApi()
    e = make_engine(api, FakeRemote(b""))
    e._begin("r1", True)
    e.run_recover(run, "k", "download")
    assert api.destroyed == [77] and api.started == []


def test_recovery_never_closes_an_unresolved_create(tmp_path):
    run = dict(recovered_run([_image(tmp_path / "a.png")]), instance_id=None, state="creating", created=-10**9)
    vast.save_run(run)
    api = FakeApi()
    e = make_engine(api, FakeRemote(b""))  # however old the run is
    e._begin("r1", True)
    e.run_recover(run, "k", "download")
    assert run_of("r1")["state"] == "creating" and "stays listed" in e.stop_reason
    assert vast.open_runs()
    api.found = [55]
    e._begin("r1", True)
    e.run_recover(run, "k", "destroy")
    assert api.destroyed == [55] and run_of("r1")["state"] == "closed"


def test_recovery_writes_only_unchanged_captions(win, tmp_path):
    a, b, c, d = (_image(tmp_path / f"{n}.png") for n in "abcd")
    gone = _image(tmp_path / "gone.png")  # not in the list
    (tmp_path / "b.txt").write_text("old b", encoding="utf-8")
    (tmp_path / "c.txt").write_text("old c", encoding="utf-8")
    win.model.add_paths([a, b, c, d])
    win.vast._begin("rec", True)
    win.vast_job_run = "rec"
    win.vast._hashes = {a: None, b: vast.text_hash("old b"), c: vast.text_hash("old c"), d: None, gone: None}
    (tmp_path / "c.txt").write_text("edited by hand", encoding="utf-8")  # changed on disk since the run started
    win.model.show_caption(win.model.index_of[d], "typed, not saved yet")  # changed in the window only
    win.job_group = win.model.history.group("captions from vast.ai")
    for n, p in enumerate((a, b, c, d, gone)):
        win._on_vast_item({"run": "rec", "id": str(n), "path": p, "kind": "caption", "text": "new caption",
                           "cut": False})
    win._on_vast_item({"run": "older", "id": "9", "path": a, "kind": "caption", "text": "stale", "cut": False})
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new caption"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "new caption"
    assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "edited by hand"
    assert not (tmp_path / "d.txt").exists()
    assert (tmp_path / "gone.txt").read_text(encoding="utf-8") == "new caption"
    log = win.log_view.toPlainText()
    assert "Kept c.txt" in log and "Kept d.txt" in log and "not in the list" in log
    assert win.vast._acked == {"0", "1", "2", "3", "4"}  # each one acknowledged; the stale one ignored
    win.vast.active = win.vast.recovering = False


def test_window_routes_stop_and_undo_to_the_vast_run(win):
    win.vast.active = True
    win.job_engine = win.vast
    win.a_stop.setEnabled(True)
    win._update_undo()
    assert not win.a_undo.isEnabled() and win._busy()
    win.caption("all")  # refused while the remote run goes
    assert win.job_engine is win.vast
    win.vast.active = False


def test_dialog_searches_and_builds_the_job(boxes):
    import time as _time
    from PySide6.QtWidgets import QApplication
    from captioner.vast_dialog import VastDialog
    api = FakeApi([good_offer(id=3, dph_total=0.3)])
    dlg = VastDialog(dict(DEFAULT_SETTINGS, vast_api_key="k"), 2, 10, api_factory=lambda key: api)
    assert dlg.key()[1] == "saved in this app" and not dlg.rent_btn.isEnabled()
    assert dlg.r_destroy.isChecked() and dlg.slots.value() == 4 and dlg.ctx.value() == 4096
    dlg.search()
    end = _time.time() + 10
    while not dlg.rows and _time.time() < end:
        QApplication.processEvents()
    dlg.table.selectRow(0)
    assert dlg.rent_btn.isEnabled()
    assert "Hour cap: 6 h" in dlg.confirm_text() and "$0.300/h" in dlg.confirm_text()
    job = dlg.job()
    assert job["offer"]["id"] == 3 and job["after"] == "destroy" and job["which"] == "all" and job["key"] == "k"
    dlg.slots.setValue(2)  # the fit depends on it: the list is cleared
    assert dlg.rows == [] and not dlg.rent_btn.isEnabled()


def test_server_menu_has_the_vast_entries(win):
    names = [a.text() for m in win.menuBar().findChildren(type(win.menuBar().actions()[0].menu()))
             for a in m.actions()]
    assert "Caption on vast.ai…" in names and "vast.ai runs…" in names



# --------------------------------------------------------------------------- second review
def test_unresolved_run_is_forgotten_only_by_the_user(tmp_path):
    run = dict(recovered_run([_image(tmp_path / "a.png")]), instance_id=None, state="creating")
    vast.save_run(run)
    assert vast.open_runs()
    vast.forget_run(run)
    assert not vast.open_runs() and run_of("r1")["state"] == "forgotten"


def test_reaper_answers_armed_with_disarmed_and_marks_destroying_first(tmp_path):
    marker = tmp_path / "m"
    vast_reaper.write(marker, "active")
    states = []

    def sleep(s):
        states.append(vast_reaper.state(marker))
        vast_reaper.write(marker, "armed")
    assert vast_reaper.watch(7, FakeApi(), 1, marker, 1e12, sleep=sleep, alive=lambda p: True,
                             log=lambda m: None) == 0
    assert states == ["watching"] and vast_reaper.state(marker) == "disarmed"
    seen = []

    class Api(FakeApi):
        def destroy(self, ident):
            seen.append(vast_reaper.state(marker))
            return True
    vast_reaper.write(marker, "active")
    vast_reaper.watch(7, Api(), 1, marker, 0, alive=lambda p: True, log=lambda m: None)
    assert seen == ["destroying"] and vast_reaper.state(marker) == "destroyed"


def _no_upload(remote):
    return remote.setup is None and remote.manifest is None


def test_a_reaper_that_never_starts_stops_the_run_before_any_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(vast_engine, "REAPER_START_S", 0.3)

    class Silent:
        def __init__(self, *a):
            pass

        def poll(self):
            return None
    api, remote = FakeApi(), FakeRemote(results_for(["000000"]))
    e = make_engine(api, remote, reaper=Silent)
    collect(e)
    start_engine(e, job_for([_image(tmp_path / "a.png")]))
    assert api.destroyed == [4242] and _no_upload(remote) and "reaper did not start" in e.stop_reason
    assert not vast.open_runs()


def test_a_failed_armed_write_fails_closed(tmp_path, monkeypatch):
    real = vast_reaper.write
    monkeypatch.setattr(vast_reaper, "write", lambda m, t: False if t == "armed" else real(m, t))
    api, remote = FakeApi(), FakeRemote(results_for(["000000"]))
    e = make_engine(api, remote)
    collect(e)
    start_engine(e, job_for([_image(tmp_path / "a.png")]))
    assert api.destroyed == [4242] and _no_upload(remote) and "stand down" in e.stop_reason


def test_a_reaper_already_destroying_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(vast_engine, "REAPER_DISARM_S", 2)

    class Racing:
        """Passed its last check just before "armed" came: it destroys instead of answering."""

        def __init__(self, iid, key, marker, deadline, log_path):
            vast_reaper.write(marker, "watching")
            self.marker = marker
            self.stop = threading.Event()
            REAPERS.append(self)
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

        def run(self):
            end = time.time() + 5
            while vast_reaper.state(self.marker) != "armed" and time.time() < end:
                if self.stop.wait(0.01):
                    return
            vast_reaper.write(self.marker, "destroying")
            if self.stop.wait(0.3):
                return
            vast_reaper.write(self.marker, "destroyed")

        def poll(self):
            return None if self.thread.is_alive() else 0
    api, remote = FakeApi(), FakeRemote(results_for(["000000"]))
    e = make_engine(api, remote, reaper=Racing)
    collect(e)
    start_engine(e, job_for([_image(tmp_path / "a.png")]))
    assert _no_upload(remote) and "did not stand down" in e.stop_reason


def test_an_unwritten_caption_is_not_acked_and_blocks_destroy(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    api = FakeApi()
    e = make_engine(api, FakeRemote(results_for(["000000"])))
    e.item.connect(lambda item: e.nack(item["run"], item["id"]))  # the window could not write it
    start_engine(e, job_for(paths))
    assert api.destroyed == [] and api.stopped == [4242]
    assert "could not be written" in e.stop_reason and run_of()["state"] == "stopped"
    assert not (vast.run_dir("run1") / "applied.txt").exists()  # a later recovery offers it again


def test_window_nacks_a_caption_it_could_not_write(win, tmp_path, monkeypatch):
    p = _image(tmp_path / "a.png")
    cap = tmp_path / "a.txt"
    cap.write_text("old", encoding="utf-8")
    win.model.add_paths([p])
    win.vast._begin("w1", False)
    win.vast_job_run, win.job_engine, win.snapshots = "w1", win.vast, {p: "old"}

    def locked(*a, **k):  # (a read-only file would not stop root on Linux)
        raise PermissionError(13, "locked")
    with monkeypatch.context() as m:
        m.setattr("captioner.model.write_caption", locked)
        win._on_vast_item({"run": "w1", "id": "000000", "path": p, "kind": "caption", "text": "new", "cut": False})
    assert "000000" in win.vast._unwritten and "000000" not in win.vast._acked
    win._on_vast_item({"run": "w1", "id": "000001", "path": p, "kind": "failed", "text": "HTTP 500", "cut": False})
    assert "000001" in win.vast._acked  # a failed image is logged: that is handled for good
    win.vast.active = False
    win.job_engine = win.engine


def test_ack_counts_only_once_journalled(tmp_path, monkeypatch):
    e = VastEngine(reaper_starter=None)
    e._begin("j1", False)
    folder = vast.run_dir("j1")
    (folder / "applied.txt").mkdir(parents=True)  # a folder where the journal should be: it can't be written
    e.ack("j1", "000000")
    assert "000000" not in e._acked and "000000" in e._unwritten
    e._emitted = {"000000"}
    assert e._wait_acks() is False


def test_waiting_for_acks_ends_on_a_cancel():
    e = VastEngine(reaper_starter=None)
    e._begin("c1", False)
    e.ACK_TIMEOUT_S = 30
    e._emitted = {"000000"}
    threading.Timer(0.2, lambda: e.cancel("stop")).start()
    t0 = time.monotonic()
    assert e._wait_acks() is False and time.monotonic() - t0 < 5


# --------------------------------------------------------------------------- placeholders on vast.ai
def _placeholder_paths(tmp_path):
    d = tmp_path / "red_dress"
    d.mkdir()
    return [_image(d / "front_view.png"), _image(d / "back.png")]


def test_placeholders_get_each_image_its_own_prompts_and_prefix_on_vast(tmp_path):
    paths = _placeholder_paths(tmp_path)
    api = FakeApi()
    remote = FakeRemote(results_for(["000000", "000001"]))
    e = make_engine(api, remote)
    got = collect(e)
    job = dict(job_for(paths), system="Photos of {trigger}. Folder: {folder}.", user="File {filename}. {keep}",
               s=dict(DEFAULT_SETTINGS, trigger="ohwx", prefix="{filename}: ", suffix=", {folder}"))
    start_engine(e, job)
    assert remote.manifest["prompts"] == {
        "000000": ["Photos of ohwx. Folder: red dress.", "File front view. {keep}"],
        "000001": ["Photos of ohwx. Folder: red dress.", "File back. {keep}"]}
    # the global texts stay as templates: a runner that knows no "prompts" still gets a (generic) prompt
    assert remote.manifest["system"] == "Photos of {trigger}. Folder: {folder}."
    assert run_of()["settings"] == {"prefix": "{filename}: ", "suffix": ", {folder}", "single_line": True,
                                    "trigger": "ohwx"}
    assert got["captioned"] == [(paths[0], "front view: cap 000000, red dress"),
                                (paths[1], "back: cap 000001, red dress")]


def test_no_prompts_in_the_manifest_without_placeholders(tmp_path):
    paths = [_image(tmp_path / "a.png")]
    remote = FakeRemote(results_for(["000000"]))
    e = make_engine(FakeApi(), remote)
    collect(e)
    start_engine(e, dict(job_for(paths), user="Describe {this} {Folder}"))  # not placeholders
    assert "prompts" not in remote.manifest and remote.manifest["user"] == "Describe {this} {Folder}"


def test_a_prefix_placeholder_alone_needs_no_prompts_but_is_filled_on_return(tmp_path):
    paths = _placeholder_paths(tmp_path)[:1]
    remote = FakeRemote(results_for(["000000"]))
    e = make_engine(FakeApi(), remote)
    got = collect(e)
    start_engine(e, dict(job_for(paths), s=dict(DEFAULT_SETTINGS, trigger="ohwx", prefix="{trigger} {folder}, ")))
    assert "prompts" not in remote.manifest
    assert got["captioned"] == [(paths[0], "ohwx red dress, cap 000000")]


def test_a_run_record_without_trigger_fills_it_empty():
    old = {"prefix": "{trigger}|", "suffix": "", "single_line": True}  # written by a version before this setting
    rec = {"content": "a cat", "finish_reason": "stop", "error": None}
    assert VastEngine.result(rec, old, "C:/x/red_dress/a.png") == ("caption", "|a cat", False)
    assert VastEngine.result(rec, dict(old, trigger="ohwx"), "C:/x/red_dress/a.png") == ("caption", "ohwx|a cat", False)
    assert VastEngine.result(rec, old) == ("caption", "{trigger}|a cat", False)  # no path: as stored


def test_runner_uses_the_prompts_of_the_image_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(vast_runner, "W", str(tmp_path))
    (tmp_path / "images").mkdir()
    for i in ("a", "b"):
        (tmp_path / "images" / f"{i}.jpg").write_bytes(b"jpg")
    asked = []

    def fake_caption(body, opener, wait):
        asked.append([m["content"] if isinstance(m["content"], str) else m["content"][0]["text"]
                      for m in body["messages"]])
        return {"content": "a dog", "finish_reason": "stop", "error": None}
    monkeypatch.setattr(vast_runner, "caption", fake_caption)
    m = {"ids": ["a", "b"], "system": "global sys", "user": "global user", "settings": DEFAULT_SETTINGS,
         "prompts": {"a": ["sys A", "user A"]}}
    assert vast_runner.Runner(m).run(1) is None
    assert sorted(asked) == [["global sys", "global user"], ["sys A", "user A"]]
    asked.clear()
    (tmp_path / "results.jsonl").unlink()
    del m["prompts"]  # a manifest without the map still runs
    assert vast_runner.Runner(m).run(1) is None
    assert asked == [["global sys", "global user"]] * 2
