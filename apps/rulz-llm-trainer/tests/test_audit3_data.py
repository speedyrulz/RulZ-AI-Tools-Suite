"""Regression tests of the third audit's data findings: rows that would train an empty answer, broken rows that ended a
whole build, the run config's own mistakes, --out paths that cannot be written, and LLM Suite's client. CPU only; the
servers are small ones on 127.0.0.1."""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import write_jsonl
from rulzllm import config as rcfg
from rulzllm import suite, taskscores
from rulzllm.data import DataError, build_dataset, formats
from rulzllm.evals import preference, probes
from rulzllm.suite import SuiteClient, SuiteError, SuiteNotRunning
from test_suite_client import closed_port, no_real_suite_settings  # noqa: F401  (a fixture used by itself)

U = {"role": "user", "content": "Say hi"}
GOOD = {"messages": [U, {"role": "assistant", "content": "Hello there"}]}
CALL = {"function": {"name": "f", "arguments": {}}}
DEEP = 200_000  # nested far deeper than any Python's json reads


def _a(content, **kw):
    return {"role": "assistant", "content": content, **kw}


def _build(path, tokenizer, **kw):
    return build_dataset({"sources": [{"path": str(path)}], "held_out": {"every": 0}}, tokenizer, max_tokens=2048, **kw)


def _refused(build) -> dict:
    return dict(build.report["sources"][0]["refused"])


def _trained(tokenizer, sample) -> str:
    return tokenizer.decode([x for x in sample.labels if x != -100])


# ------------------------------------------------------------------------------------------------ 1: empty answers
@pytest.mark.parametrize("messages", [
    [U, _a(4)],
    [U, _a({"text": "4"})],
    [U, _a(None)],
    [U, {"role": "assistant", "answer": "4"}],
    [{"role": "user", "content": 7}, _a("seven")],
], ids=["number", "object", "null", "missing", "user-number"])
def test_1_content_that_is_not_text_is_refused(tmp_path, tiny_tokenizer, messages):
    build = _build(write_jsonl(tmp_path / "x.jsonl", [GOOD, {"messages": messages}]), tiny_tokenizer)
    assert len(build.train) == 1 and sum(_refused(build).values()) == 1
    assert "Hello there" in _trained(tiny_tokenizer, build.train[0])


@pytest.mark.parametrize("messages", [
    [U, _a(None, tool_calls=[CALL]), {"role": "tool", "content": "42"}, _a("done")],
    [U, _a(None, tool_calls=[CALL])],
    [U, _a(None, reasoning_content="a thought")],
    [U, _a("", tool_calls=[CALL]), {"role": "tool", "content": "42"}, _a("done")],
], ids=["call-then-answer", "call", "reasoning", "blank-call"])
def test_1_no_text_beside_a_tool_call_or_reasoning_is_kept(tmp_path, tiny_tokenizer, messages):
    build = _build(write_jsonl(tmp_path / "x.jsonl", [{"messages": messages}]), tiny_tokenizer)
    assert len(build.train) == 1 and _refused(build) == {}


def test_1_probes_and_pairs_follow_the_same_rule(tmp_path, tiny_tokenizer):
    bad = [{"role": "user", "content": 7}]
    got, info = probes.load_probes(write_jsonl(tmp_path / "p.jsonl", [{"prompt": "hi"}, {"messages": bad}]),
                                   tiny_tokenizer, max_tokens=512, default_new=8)
    assert len(got) == 1 and sum(info["refused"].values()) == 1
    pairs, refused = preference.read_pairs(write_jsonl(tmp_path / "pairs.jsonl", [
        {"prompt": "hi", "chosen": "a", "rejected": "b"}, {"prompt": bad, "chosen": "a", "rejected": "b"}]))
    assert len(pairs) == 1 and sum(refused.values()) == 1


@pytest.mark.parametrize("good,blank", [
    (GOOD, {"messages": [U, _a(" \n")]}),
    ({"instruction": "q", "input": "", "output": "Hello there"}, {"instruction": "q3", "input": "", "output": ""}),
    ({"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "Hello there"}]},
     {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": ""}]}),
], ids=["chat", "alpaca", "sharegpt"])
def test_empty_answers_are_refused_in_every_format(tmp_path, tiny_tokenizer, good, blank):
    build = _build(write_jsonl(tmp_path / "x.jsonl", [good, blank]), tiny_tokenizer)
    assert len(build.train) == 1 and _refused(build) == {formats.REFUSE_EMPTY_ANSWER: 1}


def test_a_blank_last_answer_is_refused_after_real_ones(tmp_path, tiny_tokenizer):
    """Qwen3's template leaves the earlier turns untrained: the blank last answer would be all this row trains."""
    row = {"messages": [U, _a("Hello there"), U, _a("")]}
    build = _build(write_jsonl(tmp_path / "x.jsonl", [GOOD, row]), tiny_tokenizer)
    assert ["Hello there" in _trained(tiny_tokenizer, s) for s in build.train] == [True]
    assert _refused(build) == {formats.REFUSE_EMPTY_ANSWER: 1}


# ------------------------------------------------------------------------------------------------ 2: deep nesting
def test_2_looped_tool_arguments_refuse_one_row(tmp_path, tiny_tokenizer):
    looped = {"messages": [U, _a("", tool_calls=[{"function": {"name": "f", "arguments": "[" * DEEP}}])]}
    build = _build(write_jsonl(tmp_path / "x.jsonl", [GOOD, looped]), tiny_tokenizer)
    assert len(build.train) == 1 and _refused(build) == {formats.REFUSE_BAD_ARGS: 1}


@pytest.mark.parametrize("start", ["", "[1]\n"], ids=["jsonl", "maybe-an-array"])
def test_2_a_looped_line_is_one_bad_line(tmp_path, start):
    path = tmp_path / "x.jsonl"
    path.write_text(start + '{"a":' * DEEP + "\n" + json.dumps(GOOD) + "\n", encoding="utf-8")
    assert formats.resolve(path)[0] == "chat"  # detection reads it too
    src = formats.read_source(path)
    assert len(src.rows) == 1 and src.refused[formats.REFUSE_JSON] == 1


def test_2_a_looped_tools_text_refuses_one_row(tmp_path):
    src = formats.read_source(write_jsonl(tmp_path / "x.jsonl", [GOOD, {**GOOD, "tools": "[" * DEEP}]))
    assert len(src.rows) == 1 and src.refused == {formats.REFUSE_BAD_TOOLS: 1}


def test_2_a_looped_line_in_the_files_beside_a_writing_export(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", [GOOD])
    (tmp_path / "manifest.json").write_text("[" * DEEP, encoding="utf-8")
    (tmp_path / "pairs.jsonl").write_text(
        "{" + '"a":{' * DEEP + "\n" + json.dumps({"prompt": "p", "chosen": "a", "rejected": "b"}), encoding="utf-8")
    assert formats.read_source(path).extra == {"pairs": 1, "pairs_invalid": 1}


def test_2_pairs_and_probes_leave_out_only_the_looped_row(tmp_path, tiny_tokenizer):
    looped = [U, _a("", tool_calls=[{"function": {"name": "f", "arguments": "[" * DEEP}}])]
    pairs, refused = preference.read_pairs(write_jsonl(tmp_path / "pairs.jsonl", [
        {"prompt": "hi", "chosen": "a", "rejected": "b"}, {"prompt": looped, "chosen": "a", "rejected": "b"}]))
    assert len(pairs) == 1 and refused == {formats.REFUSE_BAD_ARGS: 1}
    got, info = probes.load_probes(write_jsonl(tmp_path / "p.jsonl", [{"prompt": "hi"}, {"messages": looped}]),
                                   tiny_tokenizer, max_tokens=512, default_new=8)
    assert len(got) == 1 and info["refused"] == {formats.REFUSE_BAD_ARGS: 1}


def test_2_a_pair_just_under_the_parsers_limit_can_be_matched(tmp_path):
    """The parsed arguments sit a few levels deeper in the prompt than in their own text: json reads them, and may
    then fail to write the prompt (split_by_training hashes it). Such a pair is refused or usable, never a crash."""
    def nested(n: int) -> str:
        return '{"a":' * n + "1" + "}" * n

    low, high = 100, DEEP
    while high - low > 1:
        mid = (low + high) // 2
        try:
            json.loads(nested(mid))
            low = mid
        except RecursionError:
            high = mid
    rows = [{"prompt": [U, _a("", tool_calls=[{"function": {"name": "f", "arguments": nested(low - k)}}])],
             "chosen": "a", "rejected": "b"} for k in range(8)]
    pairs, refused = preference.read_pairs(write_jsonl(tmp_path / "pairs.jsonl", rows))
    for p in pairs:
        preference._prompt_hash(p.prompt)
    assert len(pairs) + sum(refused.values()) == len(rows)


# ------------------------------------------------------------------------------------------------ 3, 4: the config
def _yaml(tmp_path, data: str):
    path = tmp_path / "run.yaml"
    path.write_text(f"name: a\noutput_dir: out\nmodel: {{path: m}}\ndata: {data}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("data", ['{sources: [{path: "C:\\Users\\me\\train.jsonl"}]}', "{sources: [", "\n\tsources: []",
                                  "{sources: [2024]}", "{sources: [{path: 2024}]}",
                                  "{sources: [{path: x}], held_out: {ids: 5}}"],
                         ids=["windows-path", "bracket", "tab", "source", "source-path", "ids"])
def test_3_a_broken_config_is_a_message(tmp_path, capsys, data):
    from rulzllm import prepare

    path = _yaml(tmp_path, data)
    with pytest.raises(rcfg.ConfigError):
        rcfg.load(path)
    assert prepare.main([str(path)]) == 1
    assert "prepare failed: " in capsys.readouterr().err


def test_4_one_held_out_id_without_brackets_is_that_id(tmp_path):
    ids = "{sources: [{path: x}], held_out: {ids: %s}}"
    assert rcfg.load(_yaml(tmp_path, ids % "s1-keygen-000")).data.held_out.ids == ["s1-keygen-000"]
    assert rcfg.load(_yaml(tmp_path, ids % "[a, b]")).data.held_out.ids == ["a", "b"]
    assert not rcfg.load(_yaml(tmp_path, ids % "null")).data.held_out.ids


# ------------------------------------------------------------------------------------------------ 5: half an emoji
def test_5_a_broken_emoji_inside_tool_arguments_refuses_one_row(tmp_path, tiny_tokenizer):
    def prompt(arguments):
        return [U, _a("", tool_calls=[{"function": {"name": "f", "arguments": arguments}}])]

    good, bad = prompt('{"q": "\\ud83d\\ude00"}'), prompt('{"q": "\\uD83D"}')  # (escapes inside the arguments' text)
    pairs, refused = preference.read_pairs(write_jsonl(tmp_path / "pairs.jsonl", [
        {"prompt": m, "chosen": "a", "rejected": "b"} for m in (good, bad)]))
    assert len(pairs) == 1 and refused == {formats.REFUSE_SURROGATE: 1}
    preference._prompt_hash(pairs[0].prompt)
    build = _build(write_jsonl(tmp_path / "x.jsonl", [{"messages": good}, {"messages": bad}]), tiny_tokenizer)
    assert len(build.train) == 1 and _refused(build) == {formats.REFUSE_SURROGATE: 1}


# ------------------------------------------------------------------------------------------------ 6: file names
@pytest.fixture
def latin1_folder(tmp_path):
    folder = tmp_path / "texts"
    folder.mkdir()
    try:
        with open(os.path.join(os.fsencode(folder), b"caf\xe9.txt"), "wb") as f:
            f.write(b"The river ran past the mill.")
    except (OSError, UnicodeError):
        pytest.skip("this file system takes UTF-8 names only")
    return folder


@pytest.mark.skipif(os.name == "nt", reason="Windows file names are Unicode")
def test_6_a_text_file_whose_name_is_not_utf8_is_refused(tmp_path, latin1_folder, tiny_tokenizer):
    (latin1_folder / "ok.txt").write_text("The miller counted sacks of grain.", encoding="utf-8")
    for kw in ({}, {"cache_dir": tmp_path / "cache"}):  # the cache key holds the file names too
        build = _build(latin1_folder, tiny_tokenizer, **kw)
        assert len(build.train) == 1 and _refused(build) == {formats.REFUSE_NAME: 1}


@pytest.mark.skipif(os.name == "nt", reason="Windows file names are Unicode")
def test_6_the_inspection_lists_the_refused_file_name(tmp_path, latin1_folder, tiny_tokenizer):
    from rulzllm import datainspect

    (latin1_folder / "ok.txt").write_text("The miller counted sacks of grain.", encoding="utf-8")
    cfg = rcfg.from_dict({"name": "x", "output_dir": "o", "model": {"path": "m"},
                          "data": {"sources": [{"path": str(latin1_folder), "kind": "text"}]}})
    index = datainspect.inspect(cfg, tiny_tokenizer, tmp_path / "out")
    assert [r["reason"] for r in index["refused"]] == [formats.REFUSE_NAME]
    assert "\\udce9" in index["refused"][0]["document"]


def test_6_a_jsonl_file_whose_name_is_not_utf8_is_named(latin1_folder, tiny_tokenizer):
    path = latin1_folder / os.fsdecode(b"caf\xe9.jsonl")
    write_jsonl(path, [GOOD])
    with pytest.raises(DataError, match="caf.*rename the file") as e:
        _build(path, tiny_tokenizer)
    str(e.value).encode("utf-8")  # can be printed


# ------------------------------------------------------------------------------------------------ 7: --out
def test_7_the_bench_prints_its_result_when_out_cannot_be_written(tmp_path, monkeypatch, capsys):
    from rulzllm import bench_lengths as B

    res = {"name": "run", "model": "m", "card": None, "device": "cpu", "base_format": "bf16", "steps": 1, "warmup": 1,
           "points": [], "fit": None, "data": None, "recommendation": "none", "warnings": []}
    monkeypatch.setattr(B.rcfg, "load", lambda p: None)
    monkeypatch.setattr(B, "bench", lambda *a, **k: res)
    assert B.main([str(tmp_path / "run.yaml"), "--out", str(tmp_path)]) == 1  # a folder
    out, err = capsys.readouterr()
    assert json.loads(out.splitlines()[0]) == res and "could not write" in err


def test_7_prepare_prints_its_report_when_out_cannot_be_written(tmp_path, tiny_tokenizer, monkeypatch, capsys):
    from rulzllm import prepare

    write_jsonl(tmp_path / "x.jsonl", [GOOD])
    cfg = rcfg.from_dict({"name": "a", "output_dir": str(tmp_path / "job"), "model": {"path": "m"},
                          "data": {"sources": [{"path": str(tmp_path / "x.jsonl")}]}})
    monkeypatch.setattr(rcfg, "load", lambda p: cfg)
    monkeypatch.setattr(prepare, "load_tokenizer", lambda m: tiny_tokenizer)
    for out in (tmp_path, tmp_path / "x.jsonl" / "report.json"):  # a folder; a file where its folder should be
        assert prepare.main(["run.yaml", "--out", str(out)]) == 1
        text, err = capsys.readouterr()
        assert json.loads(text)["fingerprint"] and "could not write" in err


# ------------------------------------------------------------------------------------------------ 8-12: the client
class Server:
    """Answers each request with `answer(method, path)`: (status, body, extra headers); `cut` sends half a body."""

    def __init__(self, answer):
        self.calls: list[tuple[str, str, str | None]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def handle_any(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.calls.append((self.command, self.path, self.headers.get("Authorization")))
                status, body, headers = answer(self.command, self.path)
                raw = json.dumps(body).encode()
                self.send_response(status)
                cut = headers.pop("cut", False)
                self.send_header("Content-Length", str(len(raw) + (50 if cut else 0)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()


@pytest.fixture
def serve():
    made = []

    def start(answer) -> Server:
        made.append(Server(answer))
        return made[-1]

    yield start
    for s in made:
        s.server.shutdown()
        s.server.server_close()


def _client(server: Server, key: str = "") -> SuiteClient:
    return SuiteClient(f"http://127.0.0.1:{server.port}", key, sleep=lambda s: None)


def test_8_an_address_without_http_works_and_gets_the_saved_key(serve, tmp_path):
    s = serve(lambda m, p: (200, {"status": "ok"}, {}))
    folder = tmp_path / "RulZ LLM Suite"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({"apiServer": {"port": s.port, "apiKey": "k1"}}), encoding="utf-8")
    assert SuiteClient(f"127.0.0.1:{s.port}", appdata=tmp_path).health() == {"status": "ok"}
    assert s.calls[-1][2] == "Bearer k1"
    assert SuiteClient(f"localhost:{s.port}/", "", appdata=tmp_path).base_url == f"http://localhost:{s.port}"


@pytest.mark.parametrize("url", ["http://[::1", "ftp://127.0.0.1", "file:///etc/hosts", "http://127.0.0.1:x",
                                 "127.0.0.1:99999"])
def test_8_a_broken_address_is_named(url, tmp_path, capsys):
    with pytest.raises(SuiteError) as e:
        SuiteClient(url)
    assert not isinstance(e.value, SuiteNotRunning) and suite.DEFAULT_URL in str(e.value)
    assert taskscores.main([str(tmp_path), "--model", "m", "--adapter", "a", "--url", url]) == 1
    assert suite.DEFAULT_URL in capsys.readouterr().err


def test_9_a_missing_key_is_asked_for(serve):
    s = serve(lambda m, p: (401, {"error": {"message": "Invalid API key."}}, {}))
    with pytest.raises(SuiteError, match="--api-key") as e:
        _client(s).list_models()
    assert e.value.status == 401 and "settings.json" not in str(e.value)
    with pytest.raises(SuiteError, match="refused the API key"):
        _client(s, "wrong").list_models()


def test_10_the_key_does_not_follow_a_redirect(serve):
    other = serve(lambda m, p: (200, {"data": []}, {}))
    s = serve(lambda m, p: (302, {}, {"Location": f"http://localhost:{other.port}/v1/models"}))
    with pytest.raises(SuiteError) as e:
        _client(s, "SECRET").list_models()
    assert e.value.status == 302 and s.calls[0][2] == "Bearer SECRET" and other.calls == []


def _set_server(fail):
    """LLM Suite's set routes; `fail(path, n)` gives an answer for the n-th GET of a path instead, or None."""
    seen: dict[str, int] = {}

    def answer(method, path):
        if method == "POST":
            return 200, {"id": "job1"}, {}
        seen[path] = seen.get(path, 0) + 1
        bad = fail(path, seen[path])
        if bad:
            return bad
        if path.endswith("/job1"):
            return 200, {"id": "job1", "status": "done", "setId": "s1"}, {}
        return 200, {"data": [{"id": "s1", "count": 6}]}, {}

    return answer


def test_11_a_failed_poll_does_not_end_a_set_being_generated(serve):
    s = serve(_set_server(lambda path, n: (503, {}, {}) if n == 1 else None))  # the job's poll, then the list of sets
    assert _client(s).generate_set("x", 1, poll=0.01) == {"id": "s1", "count": 6}
    assert [m for m, _, _ in s.calls].count("POST") == 1  # (only the GETs are tried again)


def test_11_a_set_that_keeps_failing_or_is_gone_ends_the_wait(serve):
    s = serve(_set_server(lambda path, n: (503, {}, {})))
    with pytest.raises(SuiteError):
        _client(s).generate_set("x", 1, poll=0.01)
    assert len(s.calls) == 1 + suite.POLL_FAILURES
    s = serve(_set_server(lambda path, n: (404, {}, {})))
    with pytest.raises(SuiteError):
        _client(s).generate_set("x", 1, poll=0.01)
    assert len(s.calls) == 2


@pytest.mark.parametrize("body", [["a"], "text", 5])
def test_12_an_answer_that_is_no_object_names_another_program(serve, body):
    with pytest.raises(SuiteError, match="another program"):
        _client(serve(lambda m, p: (200, body, {}))).list_models()


def test_an_error_answer_cut_off_half_way_is_tried_again(serve):
    polls = []

    def answer(method, path):
        polls.append(path)
        return (503, {}, {"cut": True}) if len(polls) == 1 else (200, {"id": "r1", "status": "done"}, {})

    assert _client(serve(answer)).wait_batch("r1", poll=0.01)["status"] == "done"
    assert len(polls) == 2


# ------------------------------------------------------------------------------------------------ 13: exit codes
def test_13_a_wrong_option_is_not_llm_suite_not_running(tmp_path, capsys):
    assert taskscores.main([str(tmp_path), "--model", "m", "--adapter", "a", "--attempts", "many"]) == 1
    assert taskscores.main([]) == 1
    assert taskscores.main(["--help"]) == 0
    assert "--adapter" in capsys.readouterr().out


def test_taskscores_out_that_cannot_be_written_keeps_the_real_message(tmp_path, capsys):
    def run(out):
        code = taskscores.main([str(tmp_path), "--model", "m", "--adapter", "a", "--set-id", "s", "--url",
                                f"http://127.0.0.1:{closed_port()}", "--out", str(out)])
        return code, capsys.readouterr().err

    folder = tmp_path / "results"
    folder.mkdir()
    code, err = run(folder)
    assert code == 1 and "folder" in err
    assert [p.name for p in tmp_path.iterdir()] == ["results"]  # no results.part
    (tmp_path / "file").write_text("x", encoding="utf-8")
    code, err = run(tmp_path / "file" / "scores.json")
    assert code == 2 and "not running" in err and "could not be written" in err
