"""Second audit of 2026-12: the captioning engine, clips, Compare prompts, the old look's stylesheet and settings."""
import json
import threading
import time

import pytest
import requests
from PySide6.QtCore import Qt, qInstallMessageHandler
from PySide6.QtWidgets import QWidget

from captioner import backend, config, main_window, settings_dialog, theme, video
from captioner.compare_dialog import CompareDialog

from test_backend import EP, S, FakeResponse, FakeSession, _ep, run_engine  # noqa: E402
from test_compare import pump, run_dialog, run_runner, settings  # noqa: E402
from test_config import _bad_copies, cfg  # noqa: E402,F401
from test_video import FakeFfmpeg  # noqa: E402
from test_window import _image  # noqa: E402


def _s(**kw):
    return dict(config.DEFAULT_SETTINGS, **kw)


# ------------------------------------------------------------------ #15 a dead server's last images
@pytest.mark.parametrize("slots", [1, 2])
def test_the_last_images_of_a_dead_server_go_to_a_healthy_one(monkeypatch, slots):
    asked = threading.Event()

    def reply(eng, ep):
        if ep["name"] == "dead":
            asked.set()
            time.sleep(0.05)  # the healthy server has emptied the queue long before the retries are over
            raise requests.ConnectionError("refused")
        assert asked.wait(5)  # the dead server holds images
        return "a cat", "stop"
    eng, paths, got = run_engine(monkeypatch, [_ep("ok"), dict(_ep("dead"), slots=slots)], reply, n=6)
    assert got["failed"] == []
    assert sorted(p for p, _ in got["captioned"]) == sorted(paths)  # every image, none twice
    assert eng.stop_reason == "" and eng._held == 0 and eng._running == 0


def test_stop_ends_a_worker_that_waits_for_images_in_flight(monkeypatch):
    waiting = threading.Event()

    def reply(eng, ep):
        if ep["name"] == "slow":
            waiting.wait(5)
            time.sleep(0.1)  # "ok" is out of images by now and waits
            eng.cancel()
            return "a dog", "stop"
        waiting.set()
        return "a cat", "stop"
    eng, _, got = run_engine(monkeypatch, [_ep("ok"), _ep("slow")], reply, n=4)
    assert got["failed"] == [] and eng._running == 0 and eng._held == 0


# ------------------------------------------------------------------ #23 a server that recovered
def test_a_server_that_answers_again_no_longer_counts_as_down(monkeypatch):
    b_busy, gave_up, recovered = threading.Event(), threading.Event(), threading.Event()
    lock, calls = threading.Lock(), []

    def request(ep, b64, system, user, s, session, wait=None):
        if ep["name"] == "b":  # goes down for good, after a's short outage
            b_busy.set()
            assert recovered.wait(5)
            raise backend.EndpointDown("b refused")
        with lock:
            calls.append(1)
            n = len(calls)
        if n == 1:
            assert b_busy.wait(5)  # b holds its images before a gives up
            raise backend.EndpointDown("a refused")
        if n == 2:
            assert gave_up.wait(5)  # a's other worker gets through once the first one gave up
        else:
            recovered.set()
        return "a cat", "stop"

    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64")
    monkeypatch.setattr(backend, "request_with_retry", request)
    eng = backend.CaptionEngine()
    captioned, failed, done = [], [], threading.Event()
    eng.requeued.connect(lambda p: gave_up.set(), Qt.DirectConnection)
    eng.captioned.connect(lambda p, c: captioned.append(p), Qt.DirectConnection)
    eng.failed.connect(lambda p, e: failed.append(p), Qt.DirectConnection)
    eng.finished.connect(done.set, Qt.DirectConnection)
    paths = [f"img{i}.png" for i in range(12)]
    eng.start(paths, [dict(_ep("a"), slots=2), _ep("b")], "", "hi",
              {"max_image_side": 1024, "single_line": True, "prefix": "", "suffix": ""})
    assert done.wait(10)
    assert eng.stop_reason == "" and failed == [] and sorted(captioned) == sorted(paths)


# ------------------------------------------------------------------ #16, #20 revise existing captions
def _revise(caption, tmp_path, **kw):
    p = _image(tmp_path / "a.png")
    _, user, s = backend.fill_for_image(p, "sys", "Describe.", _s(revise_from={p: caption}, **kw))
    return user, s


def _asked(caption):
    return "Describe.\n\n" + backend.REVISE_RULE.format(kind="picture", caption=caption)


def test_revise_leaves_a_trigger_word_nothing_puts_back(tmp_path):
    # in neither the prefix nor the suffix: taken off, it was gone from every revised caption
    assert _revise("ohwx, a man in a hat", tmp_path, trigger="ohwx")[0] == _asked("ohwx, a man in a hat")
    # "ohwxy" is another word
    assert _revise("ohwx, a man", tmp_path, trigger="ohwx", prefix="ohwxy, ")[0] == _asked("ohwx, a man")


def test_revise_takes_off_a_trigger_word_the_prefix_or_suffix_puts_back(tmp_path):
    user, s = _revise("ohwx, a man", tmp_path, trigger="ohwx", prefix="A photo of {trigger}, ")
    assert user == _asked("a man") and s["prefix"] == "A photo of ohwx, "
    assert _revise("a man, ohwx", tmp_path, trigger="ohwx", suffix=", OHWX")[0] == _asked("a man")


def test_a_caption_that_is_only_the_trigger_word_is_captioned_anew(tmp_path):
    assert _revise("Ohwx", tmp_path, trigger="ohwx")[0] == "Describe."
    assert _revise("film photo, ohwx", tmp_path, trigger="ohwx", prefix="film photo, ")[0] == "Describe."


@pytest.mark.parametrize("text, prefix, suffix, want", [
    ("photograph of a cat", "photo ", "", "photograph of a cat"),
    ("an old man in a hat", "a ", "", "an old man in a hat"),
    ("a tall woman", "", " man", "a tall woman"),
    ("photo a cat", "photo ", "", "a cat"),  # it does have the prefix
    ("a tall man", "", " man", "a tall"),
    ("photo", "photo ", "", ""),
    ("ohwxa cat", "ohwx", "", "a cat"),  # set without a space, it is written glued to the text
    ("a catohwx", "", "ohwx", "a cat"),
    ("ohwx,a cat", "ohwx, ", "", "a cat"),  # a comma ends the word by itself
])
def test_the_prefix_and_suffix_are_not_cut_out_of_a_word(text, prefix, suffix, want):
    assert backend.caption_to_revise(text, prefix, suffix) == want


# ------------------------------------------------------------------ #21, #22 endpoint addresses
def test_an_endpoint_without_http_gets_it():
    s = _s(external_urls="localhost:1234\n127.0.0.1:1234/v1/chat/completions, https://h/v1")
    urls = [ep["url"] for ep in backend.external_endpoints(s)]
    assert urls == ["http://localhost:1234/v1", "http://127.0.0.1:1234/v1", "https://h/v1"]
    assert backend.is_loopback(urls[0])  # and so it is reached without the proxy


@pytest.mark.parametrize("kind", ["InvalidURL", "InvalidSchema", "MissingSchema"])
def test_an_address_that_cannot_work_is_asked_once(kind):
    sess = FakeSession([getattr(requests.exceptions, kind)("bad address")] * 4)
    with pytest.raises(requests.RequestException):
        backend.request_with_retry(EP, "b64", "", "hi", S, sess, wait=lambda s: False)
    assert sess.calls == 1


BROKEN = "http://[::1:8080/v1"  # the bracket is not closed


def test_a_malformed_url_fails_the_image_and_ends_the_job(monkeypatch):
    assert not backend.is_loopback(BROKEN)
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64")
    eng, failed, done = backend.CaptionEngine(), [], threading.Event()
    eng.failed.connect(lambda p, e: failed.append(p), Qt.DirectConnection)
    eng.finished.connect(done.set, Qt.DirectConnection)
    eng.start(["a.png"], [dict(EP, url=BROKEN)], "", "hi", _s())  # requests refuses the URL before sending
    assert done.wait(3) and failed == ["a.png"] and not eng.active


def test_a_malformed_url_ends_a_comparison(monkeypatch):
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64")
    _, got, bad, order = run_runner(["a.png"], [("", "x")], settings(), endpoints=[dict(EP, url=BROKEN)])
    assert got == {} and list(bad) == [(0, 0)] and order[-1] == "finished"


# ------------------------------------------------------------------ #24 a 200 reply without a caption
class Reply(FakeResponse):
    def __init__(self, data, text=""):
        super().__init__(200, text)
        self.data = data

    def json(self):
        return self.data


def _ask(data, text=""):
    return backend.request_caption(EP, "b64", "", "hi", S, FakeSession([Reply(data, text)]))


@pytest.mark.parametrize("data, text, says", [
    ({"error": {"message": "Upstream rate limit", "code": 429}}, "", "Upstream rate limit"),
    ({"error": "no credit left"}, "", "no credit left"),
    ({"choices": [], "error": {"code": 5}}, "", "{'code': 5}"),
    ({"choices": []}, '{"choices":[]} from the gateway', "from the gateway"),
    ({"choices": [None]}, "the body", "the body"),
    ({"choices": [{"message": None}]}, "the body", "the body"),
    ({"choices": [{"message": {"content": 5}}]}, "the body", "the body"),
    ([1], "the body", "the body"),
])
def test_a_200_reply_without_a_caption_shows_the_servers_words(data, text, says):
    with pytest.raises(RuntimeError, match="The server sent no caption") as e:
        _ask(data, text)
    assert says in str(e.value)


def test_a_caption_sent_as_text_parts_is_joined():
    parts = [{"type": "text", "text": "a cat "}, {"type": "x"}, {"type": "text", "text": None}, "on a mat"]
    assert _ask({"choices": [{"message": {"content": parts}, "finish_reason": "stop"}]}) == ("a cat on a mat", "stop")
    with pytest.raises(RuntimeError, match="Ran out of tokens"):  # still told apart
        _ask({"choices": [{"message": {"content": None}, "finish_reason": "length"}]})


# ------------------------------------------------------------------ #25 extra llama-server args
@pytest.mark.parametrize("typed, want", [
    (r'--chat-template-kwargs "{\"enable_thinking\": false}"', ["--chat-template-kwargs", '{"enable_thinking": false}']),
    (r'"{\"a\" : 1, \"b\": \"x\" }" --z', ['{"a" : 1, "b": "x" }', "--z"]),
    ("--k '{\"a\": 1}' -x", ["--k", '{"a": 1}', "-x"]),
    ('--k {"a":1}', ["--k", '{"a":1}']),
    (r'--lora "C:\my models\a.gguf" -x', ["--lora", r"C:\my models\a.gguf", "-x"]),
    ('--d "C:\\my dir\\"', ["--d", "C:\\my dir\\"]),  # a folder: its last backslash is no escape
    ('--d "C:\\my dir\\" --e "C:\\b c\\" -x', ["--d", "C:\\my dir\\", "--e", "C:\\b c\\", "-x"]),
    (r"--lora C:\m\a.gguf  --flash-attn on ", ["--lora", r"C:\m\a.gguf", "--flash-attn", "on"]),
    ('--a "" -b', ["--a", "", "-b"]),
    ("  ", []),
])
def test_extra_args_are_split_as_typed(typed, want):
    assert backend.split_args(typed) == want


def test_extra_args_with_an_unclosed_quote_say_so():
    with pytest.raises(RuntimeError, match="a quote is not closed"):
        backend.split_args('--lora "C:\\my models\\a.gguf')


def test_llama_server_gets_the_split_args(tmp_path, monkeypatch):
    exe, gguf = tmp_path / "llama-server.exe", tmp_path / "m.gguf"
    exe.write_bytes(b"")
    gguf.write_bytes(b"")
    cmds = []

    def popen(cmd, **k):
        cmds.append(cmd)
        raise OSError("not started in a test")
    monkeypatch.setattr(backend.subprocess, "Popen", popen)
    monkeypatch.setattr(backend, "port_in_use", lambda port: False)
    s = _s(llama_server=str(exe), model=str(gguf), extra_args=r'--chat-template-kwargs "{\"a\": 1}"')
    with pytest.raises(OSError):
        backend.ServerManager().start(s, lambda line: None)
    assert cmds[0][-2:] == ["--chat-template-kwargs", '{"a": 1}']


# ------------------------------------------------------------------ #17 clips with longer audio
def test_the_duration_tag_of_the_video_comes_before_the_containers_duration():
    def dur(tags, container="10.0", **stream):
        return video.parse_probe({"streams": [dict(stream, tags=tags)], "format": {"duration": container}}).duration
    assert dur({"DURATION": "00:00:02.003000000"}) == pytest.approx(2.003)
    assert dur({"language": "eng", "Duration-eng": "01:01:02.5"}, "9999") == pytest.approx(3662.5)
    assert dur({"DURATION": "00:00:30.0"}) == 10.0  # a stale tag, longer than the file
    assert dur({"DURATION": "00:00:02.0"}, duration="3.5") == 3.5
    assert dur({"DURATION": "soon"}) == dur({"DURATION": "1:2"}) == dur({}) == 10.0
    assert dur({"DURATION": "00:00:02.0"}, "N/A") == 2.0


def test_a_clip_with_longer_audio_is_sampled_over_its_picture(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"a", b"b", b"c", b"d"), probe_json=(
        b'{"streams":[{"tags":{"DURATION":"00:00:02.000000000"}}],"format":{"duration":"10.0"}}'))
    assert video.extract_frames("c.mkv", 4, 256) == [b"a", b"b", b"c", b"d"]
    assert ff.seeks() == [0.25, 0.75, 1.25, 1.75]
    assert "stream_tags" in ff.runs[0][ff.runs[0].index("-show_entries") + 1]  # ffprobe is asked for it


def test_frames_are_in_the_order_they_were_cut_at(monkeypatch):
    # no tag: the second sample is past the picture, and the clip's first frame is taken instead
    FakeFfmpeg(monkeypatch, frames=(b"later", b"", b"", b"first"), probe_json=b'{"format":{"duration":"10.0"}}')
    assert video.extract_frames("c.mkv", 2, 256) == [b"first", b"later"]


# ------------------------------------------------------------------ #18 the old look's stylesheet
@pytest.mark.parametrize("folder", ["C:/Users/J\u00fcrgen/assets", "C:/Bob's tools/assets", "C:/x&y/assets"])
def test_the_old_stylesheet_parses_with_any_install_path(monkeypatch, folder):
    monkeypatch.setattr(theme, "asset", lambda name: f"{folder}/{name}")
    said = []
    before = qInstallMessageHandler(lambda kind, context, text: said.append(text))
    try:
        for mode in (theme.DARK, theme.LIGHT):
            w = QWidget()
            w.setStyleSheet(theme.stylesheet(theme.PALETTES[mode]))
            w.ensurePolished()
            w.deleteLater()
    finally:
        qInstallMessageHandler(before)
    assert not [t for t in said if "parse" in t.lower()]


# ------------------------------------------------------------------ #26, #28 settings
def test_pasted_paths_lose_the_quotes_of_copy_as_path(monkeypatch):
    monkeypatch.setattr(settings_dialog, "detect_gpus", lambda: [])
    d = settings_dialog.SettingsDialog(_s())
    d.server.edit.setText('"C:\\llama cpp\\llama-server.exe"')
    d.model.edit.setText(' "C:\\m\\a.gguf" ')
    d.mmproj.edit.setText("C:\\m\\mm proj.gguf")
    s = d.result_settings()
    assert (s["llama_server"], s["model"], s["mmproj"]) == (
        "C:\\llama cpp\\llama-server.exe", "C:\\m\\a.gguf", "C:\\m\\mm proj.gguf")
    d.deleteLater()


def test_a_number_too_large_for_settings_falls_back_to_the_default(cfg, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings_dialog, "detect_gpus", lambda: [])
    (cfg / "settings.json").write_text(json.dumps({
        "ctx_size": 99999999999, "max_tokens": 2**31, "temperature": 10**400, "base_port": 8100,
        "thinking_budget": -1}), encoding="utf-8")
    s = config.load_settings()
    d = config.DEFAULT_SETTINGS
    assert [s[k] for k in ("ctx_size", "max_tokens", "temperature")] == [
        d[k] for k in ("ctx_size", "max_tokens", "temperature")]
    assert s["base_port"] == 8100 and s["thinking_budget"] == -1
    assert len(_bad_copies(cfg, "settings")) == 1  # kept, like any other bad value
    settings_dialog.SettingsDialog(s).deleteLater()  # and Settings opens


# ------------------------------------------------------------------ #27 Compare prompts and cut-off captions
@pytest.fixture
def cut_replies(monkeypatch):
    """The first prompt's reply hits Max new tokens, the second one's does not."""
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64")
    monkeypatch.setattr(backend, "request_with_retry", lambda ep, b64, system, user, *a, **k:
                        (f"1girl, {user}", "length" if user == "long" else "stop"))


def _compare(paths, apply):
    prompts = [{"name": "Short", "system": "", "user": "short"}]
    return CompareDialog(paths, list(range(len(paths))), [""] * len(paths), prompts, ("", "long"), lambda: [EP],
                         apply, settings())


def test_compare_shows_a_cut_off_caption(cut_replies):
    d = _compare(["a.png"], lambda changes, label: (len(changes), [], []))
    seen = []
    d.cut_saved = lambda path, text: seen.append((path, text))
    run_dialog(d)
    status = d.cells[(0, 0)][0]
    assert status.text() == "Cut off at Max new tokens" and not status.isHidden()
    assert d.cells[(0, 1)][0].isHidden() and d.cut == {(0, 0)}
    d.run()
    assert d.cut == set()  # a new run starts clean
    assert pump(lambda: not d.running)
    d.keep(0, 0)
    d.save()
    assert seen == [("a.png", "1girl, long")]


def test_a_kept_cut_off_caption_is_logged_and_marked(win, tmp_path, monkeypatch, cut_replies):
    a, b, c = (_image(tmp_path / f"{n}.png") for n in "abc")
    win.model.add_paths([a, b, c])
    win.s["backend"] = "external"
    monkeypatch.setattr(win, "_selected_rows", lambda: [0, 1, 2])
    monkeypatch.setattr(win, "_compare_endpoints", lambda: [EP])
    win.sys_edit.setPlainText("")
    win.user_edit.setPlainText("long")
    log = []
    monkeypatch.setattr(win, "_log", log.append)

    def use(d):
        d.boxes[1].user.setPlainText("short")
        run_dialog(d)
        d.keep(0, 0)
        d.keep(1, 1)
        d.keep(2, 0)
        (tmp_path / "c.txt").write_text("written elsewhere", encoding="utf-8")  # c is skipped by Save
        d.save()
    monkeypatch.setattr(main_window.CompareDialog, "exec", use)
    win.compare_prompts()
    assert [it["caption"] for it in win.model.items] == ["1girl, long", "1girl, short", "written elsewhere"]
    assert [bool(it.get("cut_off")) for it in win.model.items] == [True, False, False]
    assert [line for line in log if line.startswith("WARNING")] == [f"WARNING a.png: {backend.CUT_OFF}"]
