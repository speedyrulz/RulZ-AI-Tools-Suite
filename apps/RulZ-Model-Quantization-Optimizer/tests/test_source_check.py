import contextlib
import errno
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from mqo import cli, sources
from mqo.remote import vast

HF = "hf:Comfy-Org/MiniMax-H3/vae/minimax.safetensors"
TOKEN = "hf_SECRET_TOKEN_VALUE"
CTOKEN = "civ_SECRET_TOKEN_VALUE"
SECRETS = {"VAST_API_KEY": "k", "HF_TOKEN": TOKEN, "CIVITAI_TOKEN": CTOKEN}


def head(status, code=None):
    response = MagicMock()
    response.status_code = status
    response.headers = {"X-Error-Code": code} if code else {}
    return response


def civitai(status, body=None):
    response = MagicMock()
    response.status_code = status
    if isinstance(body, Exception):
        response.json.side_effect = body
    else:
        response.json.return_value = body
    return response


SHA = "ab" * 32


def cfile(name, **extra):
    return {"name": name, "hashes": {"SHA256": SHA}, "downloadUrl": "https://civitai.com/api/download/models/123", **extra}


def probe(source, answer, *, use_tokens=False):
    with patch.object(sources, "load_secrets", return_value=SECRETS), \
            patch.object(sources.requests, "head", return_value=answer) as call:
        return sources.probe_source(source, use_tokens=use_tokens), call


class HfProbeTests(unittest.TestCase):
    def test_status_mapping_by_error_code(self):
        for status, code, want, text in (
                (404, "EntryNotFound", "not-found", "no such file"),
                (404, "RepoNotFound", "not-found", "repo not found, or private"),
                (401, "RepoNotFound", "not-found", "repo not found, or private"),
                (404, "RevisionNotFound", "not-found", "revision"),
                (401, "GatedRepo", "denied", "accept the licence"),
                (403, "GatedRepo", "denied", "send your token")):
            with self.subTest(code=code, status=status):
                result, _ = probe(HF, head(status, code))
                self.assertEqual(result["status"], want)
                self.assertIn(text, result["detail"])
                self.assertEqual(result["source"], HF)

    def test_status_mapping_by_status_code(self):
        for status, want in ((200, "ok"), (302, "ok"), (307, "ok"), (404, "not-found"), (401, "not-found"), (403, "denied"),
                             (500, "unreachable"), (503, "unreachable"), (429, "unreachable")):
            with self.subTest(status=status):
                result, _ = probe(HF, head(status))
                self.assertEqual(result["status"], want)
                self.assertIn(str(status), result["detail"]) if status >= 400 else None

    def test_the_size_of_the_file_when_the_site_says_it(self):
        for value, want in (("26280000000", 26280000000), (None, None), ("x", None), ("0", None), ("-5", None), ("nan", None), ("inf", None)):
            answer = head(302)
            answer.headers = {"Content-Length": "1300"} | ({"X-Linked-Size": value} if value is not None else {})
            result, _ = probe(HF, answer)
            self.assertEqual((result["status"], result.get("size")), ("ok", want), value)

    def test_token_401_without_code_is_denied(self):
        result, _ = probe(HF, head(401), use_tokens=True)
        self.assertEqual(result["status"], "denied")
        self.assertIn("token", result["detail"])

    def test_error_code_beats_status(self):
        result, _ = probe(HF, head(200, "EntryNotFound"))
        self.assertEqual(result["status"], "ok")  # a 2xx is a file, whatever a header says
        result, _ = probe(HF, head(404, "GatedRepo"))
        self.assertEqual(result["status"], "denied")

    def test_network_errors_are_unreachable_without_exception_text(self):
        for exc in (requests.ConnectionError("boom https://x?token=" + TOKEN), requests.Timeout("slow"), RuntimeError("odd")):
            with self.subTest(exc=type(exc).__name__), patch.object(sources, "load_secrets", return_value=SECRETS), \
                    patch.object(sources.requests, "head", side_effect=exc):
                result = sources.probe_source(HF, use_tokens=True)
            self.assertEqual(result["status"], "unreachable")
            self.assertNotIn("boom", result["detail"])
            self.assertNotIn(TOKEN, json.dumps(result))

    def test_request_shape_anonymous(self):
        result, call = probe(HF, head(200))
        self.assertEqual(result["status"], "ok")
        (url,), kwargs = call.call_args
        self.assertEqual(url, "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax.safetensors")
        self.assertIs(kwargs["allow_redirects"], False)
        self.assertEqual(kwargs["timeout"], 10)
        self.assertNotIn("Authorization", kwargs.get("headers", {}))

    def test_token_only_when_asked_and_set(self):
        _, call = probe(HF, head(200), use_tokens=True)
        self.assertEqual(call.call_args.kwargs["headers"], {"Authorization": "Bearer " + TOKEN})
        self.assertIs(call.call_args.kwargs["allow_redirects"], False)
        _, call = probe(HF, head(200), use_tokens=False)
        self.assertNotIn("Authorization", call.call_args.kwargs.get("headers", {}))
        with patch.object(sources, "load_secrets", return_value=dict(SECRETS, HF_TOKEN="")), \
                patch.object(sources.requests, "head", return_value=head(200)) as call:
            sources.probe_source(HF, use_tokens=True)
        self.assertNotIn("Authorization", call.call_args.kwargs.get("headers", {}))

    def test_revision_and_quoting(self):
        _, call = probe("hf:o/r@v 1/dir/a b.safetensors", head(200))
        self.assertEqual(call.call_args.args[0], "https://huggingface.co/o/r/resolve/v%201/dir/a%20b.safetensors")

    def test_no_token_in_any_detail(self):
        for status, code in ((200, None), (401, "RepoNotFound"), (401, "GatedRepo"), (401, None), (403, None), (404, None), (500, None)):
            result, _ = probe(HF, head(status, code), use_tokens=True)
            self.assertNotIn(TOKEN, json.dumps(result))
            self.assertNotIn("Bearer", json.dumps(result))

    def test_invalid_and_skipped(self):
        for source in ("hf:", "hf:o/r", "hf:o/r/../x", "hf:o/@/x.safetensors"):
            with self.subTest(source=source):
                result, call = probe(source, head(200))
                self.assertEqual(result["status"], "invalid")
                call.assert_not_called()
        for source in ("local", "hf-bucket:o/b/x.safetensors", "https://example.com/x.safetensors", "C:/models/x.safetensors"):
            with self.subTest(source=source):
                result, call = probe(source, head(200))
                self.assertEqual(result["status"], "skipped")
                call.assert_not_called()

    def test_parser_is_shared_with_download(self):
        self.assertEqual(sources._parse_hf("hf:o/r@dev/a/b.safetensors"), ("o", "r", "dev", "a/b.safetensors"))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "^Invalid Hugging Face source$"):
            sources.resolve_source("hf:o/r/../x", tmp)


class CivitaiProbeTests(unittest.TestCase):
    def run_probe(self, answer, *, use_tokens=False, source="civitai:123"):
        with patch.object(sources, "load_secrets", return_value=SECRETS), \
                patch.object(sources.requests, "get", return_value=answer) as call:
            return sources.probe_source(source, use_tokens=use_tokens), call

    def test_mapping(self):
        good = civitai(200, {"files": [{"name": "a.ckpt"}, cfile("B.SafeTensors")]})
        for answer, want in ((good, "ok"), (civitai(404), "not-found"), (civitai(401), "denied"), (civitai(403), "denied"),
                             (civitai(500), "unreachable"), (civitai(200, {"files": [{"name": "a.ckpt"}]}), "not-found"),
                             (civitai(200, {"files": []}), "not-found"), (civitai(200, ValueError("bad json")), "unreachable"),
                             (civitai(200, {}), "unreachable")):
            with self.subTest(want=want, status=answer.status_code):
                result, _ = self.run_probe(answer)
                self.assertEqual(result["status"], want)
        result, _ = self.run_probe(civitai(200, {"files": [{"name": "a.ckpt"}]}))
        self.assertIn("safetensors", result["detail"])

    def test_the_size_of_the_file_when_the_site_says_it(self):
        for value, want in ((1000.5, 1000 * 1024), (None, None), ("x", None), (True, None)):
            result, _ = self.run_probe(civitai(200, {"files": [cfile("a.safetensors", sizeKB=value)]}))
            self.assertEqual((result["status"], result.get("size")), ("ok", want), value)

    def test_probe_matches_download_selection(self):
        for body, status in (
                ({"files": [{"name": "a.safetensors", "downloadUrl": "https://civitai.com/x"}]}, "invalid"),
                ({"files": [{"name": "a.safetensors", "hashes": {"SHA256": "zz"}, "downloadUrl": "https://civitai.com/x"}]}, "invalid"),
                ({"files": [cfile("a.safetensors", downloadUrl="https://evil.example/x")]}, "invalid"),
                ({"files": [cfile("a.safetensors", downloadUrl="https://civitai.com/x?token=1")]}, "invalid"),
                ({"files": [cfile("a.safetensors", downloadUrl="http://civitai.com/x")]}, "invalid"),
                # the primary file is the one that is downloaded, so it is the one that counts
                ({"files": [cfile("a.safetensors"), {"name": "b.safetensors", "primary": True}]}, "invalid"),
                ({"files": [{"name": "a.safetensors"}, cfile("b.safetensors", primary=True)]}, "ok"),
                ({"files": [cfile("a.safetensors")], "downloadUrl": "https://civitai.com/y"}, "ok")):
            with self.subTest(body=body):
                result, _ = self.run_probe(civitai(200, body))
                self.assertEqual(result["status"], status)
                if status == "invalid":
                    self.assertNotIn("civitai.com", result["detail"])
        no_url = {"files": [{"name": "a.safetensors", "hashes": {"SHA256": SHA}}]}
        self.assertEqual(self.run_probe(civitai(200, no_url))[0]["status"], "unreachable")

    def test_download_keeps_its_errors(self):
        cases = (({"files": [{"name": "a.ckpt"}]}, "^No safetensors file in model version$"),
                 ({"files": [{"name": "a.safetensors", "downloadUrl": "https://civitai.com/x"}]}, "^Civitai file has no valid SHA256$"),
                 ({"files": [cfile("a.safetensors", downloadUrl="https://civitai.com/x?t=1")]}, "^Unsafe Civitai download URL$"))
        for body, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(sources, "load_secrets", return_value=SECRETS), \
                    patch.object(sources.requests, "get", return_value=civitai(200, body)), \
                    self.assertRaisesRegex(ValueError, message):
                sources.resolve_source("civitai:123", tmp)

    def test_request_shape_and_token(self):
        good = civitai(200, {"files": [cfile("a.safetensors")]})
        _, call = self.run_probe(good)
        self.assertEqual(call.call_args.args[0], "https://civitai.com/api/v1/model-versions/123")
        self.assertEqual(call.call_args.kwargs["timeout"], 10)
        self.assertNotIn("Authorization", call.call_args.kwargs["headers"])
        _, call = self.run_probe(good, use_tokens=True)
        self.assertEqual(call.call_args.kwargs["headers"], {"Authorization": "Bearer " + CTOKEN})
        for answer in (good, civitai(401), civitai(404), civitai(500)):
            result, _ = self.run_probe(answer, use_tokens=True)
            self.assertNotIn(CTOKEN, json.dumps(result))

    def test_network_error_and_url_forms(self):
        with patch.object(sources, "load_secrets", return_value=SECRETS), \
                patch.object(sources.requests, "get", side_effect=requests.Timeout("t")):
            self.assertEqual(sources.probe_source("civitai:5", use_tokens=False)["status"], "unreachable")
        result, call = self.run_probe(civitai(200, {"files": [cfile("a.safetensors")]}),
                                      source="https://civitai.com/models/5?modelVersionId=123")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(call.call_args.args[0].endswith("/123"))
        self.assertEqual(sources.probe_source("civitai:abc", use_tokens=False)["status"], "invalid")
        self.assertEqual(sources.probe_source("https://civitai.com/foo", use_tokens=False)["status"], "invalid")


class ShownSourceTests(unittest.TestCase):
    def test_drops_userinfo_query_fragment_only_for_http(self):
        for source, want in (
                ("https://user:pw@civitai.com/api/download/models/123?token=SECRET#frag", "https://civitai.com/api/download/models/123"),
                ("http://h.example:8080/a/b?x=1", "http://h.example:8080/a/b"),
                (HF, HF), ("civitai:123", "civitai:123"), ("local", "local"), ("C:/models/x.safetensors", "C:/models/x.safetensors"),
                ("hf-bucket:o/b/x", "hf-bucket:o/b/x")):
            self.assertEqual(sources.shown_source(source), want)
        self.assertEqual(sources.shown_source(None), None)

    def test_probe_returns_input_unchanged(self):
        url = "https://civitai.com/api/download/models/123?token=SECRET"
        with patch.object(sources, "load_secrets", return_value=SECRETS), \
                patch.object(sources.requests, "get", return_value=civitai(404)):
            result = sources.probe_source(url, use_tokens=False)
        self.assertEqual(result["source"], url)
        self.assertNotIn("SECRET", result["detail"])


class ProbeManyTests(unittest.TestCase):
    def test_order_and_concurrency(self):
        import threading
        barrier = threading.Barrier(2)

        def slow(url, **kwargs):
            barrier.wait(10)  # breaks (and fails the test) unless both remote probes run at once
            return head(404 if "bad" in url else 200)
        with patch.object(sources, "load_secrets", return_value=SECRETS), patch.object(sources.requests, "head", side_effect=slow):
            results = sources.probe_sources([HF, "hf:o/bad/x.safetensors", "local"], use_tokens=False)
        self.assertEqual([r["source"] for r in results], [HF, "hf:o/bad/x.safetensors", "local"])
        self.assertEqual([r["status"] for r in results], ["ok", "not-found", "skipped"])
        self.assertEqual(sources.probe_sources([], use_tokens=False), [])


class CliTests(unittest.TestCase):
    def run_cli(self, argv, heads):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sources, "load_secrets", return_value=SECRETS), patch.object(sources.requests, "head", side_effect=heads) as call, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), call

    def test_json_in_input_order_exit_zero(self):
        def heads(url, **kwargs):
            return head(404, "EntryNotFound") if "bad" in url else head(200)
        code, out, call = self.run_cli(["check-sources", HF, "hf:o/bad/x.safetensors", "local", "hf:oops"], heads)
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual((data["schema"], data["kind"]), ("mqo/1", "source-check"))
        self.assertEqual([s["source"] for s in data["sources"]], [HF, "hf:o/bad/x.safetensors", "local", "hf:oops"])
        self.assertEqual([s["status"] for s in data["sources"]], ["ok", "not-found", "skipped", "invalid"])
        self.assertTrue(out.rstrip().endswith("}"))
        self.assertNotIn("Authorization", call.call_args.kwargs.get("headers", {}))

    def test_tokens_flag(self):
        _, _, call = self.run_cli(["check-sources", "--tokens", HF], lambda url, **kw: head(200))
        self.assertEqual(call.call_args.kwargs["headers"], {"Authorization": "Bearer " + TOKEN})
        _, _, call = self.run_cli(["check-sources", HF, "--tokens"], lambda url, **kw: head(200))
        self.assertIn("Authorization", call.call_args.kwargs["headers"])

    def test_no_sources_is_an_argparse_error(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            cli.main(["check-sources"])
        self.assertEqual(stop.exception.code, 2)

    def test_does_not_import_heavy_modules(self):
        import subprocess
        import sys
        code = ("import sys; from mqo import cli; cli.build_parser(); import mqo.sources; "
                "sys.exit(1 if any(m in sys.modules for m in ('torch', 'nodes', 'comfy')) else 0)")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=Path(cli.__file__).parent.parent).returncode, 0)


class VastPreCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "workflow.json").write_text("{}", encoding="utf-8")
        self.job = {"name": "j", "model": {"source": HF}, "workflow": "workflow.json",
                    "vast": {"max_total_usd": 10, "max_hours": 4}, "output": {"model_dir": str(self.root / "models")}}
        self.offer = MagicMock(side_effect=AssertionError("_offer must not be reached"))
        self.held = set()
        for p in (patch.object(vast, "_keys", side_effect=lambda: (SECRETS, set(self.held))), patch.object(vast, "_offer", self.offer)):
            p.start()
            self.addCleanup(p.stop)

    def run_vast(self, results, **kwargs):
        with patch.object(vast.sources, "probe_sources", side_effect=lambda items, use_tokens: results(items, use_tokens)) as probes:
            try:
                vast.run_vast(self.root / "job.json", self.job, self.root / "out", **kwargs)
            except Exception as exc:
                return exc, probes
        return None, probes

    @staticmethod
    def answer(table):
        def fn(items, use_tokens):
            return [{"source": s, "status": table.get(s, ("ok", "file found"))[0], "detail": table.get(s, ("ok", "file found"))[1]} for s in items]
        return fn

    def test_bad_source_stops_before_offer_also_in_dry_run(self):
        self.job["extra_files"] = [{"comfy_folder": "vae", "source": "hf:o/r/vae.safetensors"}]
        self.job["input_files"] = [{"source": "hf:o/r/in.png", "name": "in.png"}, {"source": str(self.root / "x.png"), "name": "x.png"}]
        (self.root / "x.png").write_bytes(b"x")
        table = {HF: ("not-found", "no such file in the repo"), "hf:o/r/in.png": ("denied", "gated: accept the licence")}
        for dry in (False, True):
            with self.subTest(dry_run=dry):
                exc, probes = self.run_vast(self.answer(table), dry_run=dry)
                self.assertIsInstance(exc, ValueError)
                message = str(exc)
                self.assertTrue(message.startswith("Remote sources not usable: "))
                self.assertIn(HF + " (not found: no such file in the repo)", message)
                self.assertIn("hf:o/r/in.png (denied: gated: accept the licence", message)
                self.assertNotIn("hf:o/r/vae.safetensors", message)
                self.assertNotIn(str(self.root / "x.png"), message)
                self.assertEqual(probes.call_args.args[0], [HF, "hf:o/r/vae.safetensors", "hf:o/r/in.png"])
        self.offer.assert_not_called()

    def test_invalid_stops_and_denied_without_tokens_says_so(self):
        self.job["vast"]["send_tokens"] = False
        exc, probes = self.run_vast(self.answer({HF: ("denied", "gated: accept the licence")}))
        self.assertIn("the rental gets no tokens (send tokens is off)", str(exc))
        self.assertIs(probes.call_args.kwargs["use_tokens"], False)
        exc, _ = self.run_vast(self.answer({HF: ("invalid", "not a valid source")}))
        self.assertIn("invalid: not a valid source", str(exc))

    def test_denied_with_tokens_has_no_token_note(self):
        exc, probes = self.run_vast(self.answer({HF: ("denied", "gated: accept the licence")}))
        self.assertNotIn("no tokens", str(exc))
        self.assertNotIn("saved in the launcher", str(exc))
        # the probe uses exactly the tokens the rental will get
        self.assertEqual(probes.call_args.kwargs["use_tokens"], {"HF_TOKEN": TOKEN, "CIVITAI_TOKEN": CTOKEN})

    def test_a_launcher_only_token_is_not_used_for_the_check_and_the_denial_says_why(self):
        self.held = {"HF_TOKEN"}
        exc, probes = self.run_vast(self.answer({HF: ("denied", "gated: accept the licence")}))
        self.assertEqual(probes.call_args.kwargs["use_tokens"], {"HF_TOKEN": "", "CIVITAI_TOKEN": CTOKEN})
        self.assertIn("the HF_TOKEN saved in the launcher is not sent to a rental: put HF_TOKEN in the .env file", str(exc))

    def test_probe_takes_the_tokens_it_is_given(self):
        _, call = probe(HF, head(200), use_tokens={"HF_TOKEN": "given"})
        self.assertEqual(call.call_args.kwargs["headers"], {"Authorization": "Bearer given"})
        _, call = probe(HF, head(200), use_tokens={"HF_TOKEN": ""})
        self.assertEqual(call.call_args.kwargs["headers"], {})

    def test_unreachable_prints_and_goes_on(self):
        self.offer.side_effect = None
        self.offer.return_value = {"id": 1, "gpu_name": "RTX 5090", "dph_total": .5}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exc, _ = self.run_vast(self.answer({HF: ("unreachable", "network error or timeout"), "local": ("skipped", "x")}), dry_run=True)
        self.assertIsNone(exc)
        self.assertIn(f"Source not checked: {HF} (network error or timeout)", out.getvalue())
        self.offer.assert_called_once()

    def test_token_in_url_never_printed_or_raised(self):
        url = "https://civitai.com/api/download/models/123?token=SECRET"
        self.job["model"]["source"] = url
        self.job["extra_files"] = [{"comfy_folder": "vae", "source": "https://u:SECRET@civitai.com/api/download/models/9?token=SECRET"}]
        table = {url: ("not-found", "no such model version (HTTP 404)"),
                 self.job["extra_files"][0]["source"]: ("unreachable", "network error or timeout")}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exc, _ = self.run_vast(self.answer(table), dry_run=True)
        self.assertIsInstance(exc, ValueError)
        self.assertNotIn("SECRET", str(exc) + out.getvalue())
        self.assertIn("https://civitai.com/api/download/models/123 (not found:", str(exc))
        self.assertIn("Source not checked: https://civitai.com/api/download/models/9 (", out.getvalue())

    def test_uses_original_job_sources(self):
        self.job["model"]["source"] = "https://user:pw@civitai.com/models/5/slug?modelVersionId=123&token=SECRET"
        self.offer.side_effect = None
        self.offer.return_value = {"id": 1, "gpu_name": "RTX 5090", "dph_total": .5}
        with contextlib.redirect_stdout(io.StringIO()):
            exc, probes = self.run_vast(self.answer({}), dry_run=True)
        self.assertIsNone(exc)
        self.assertEqual(probes.call_args.args[0], [self.job["model"]["source"]])


class DownloadErrorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def fail_with(self, exc):
        fake = MagicMock()
        fake.hf_hub_download.side_effect = exc
        with patch.dict("sys.modules", {"huggingface_hub": fake}), patch.object(sources, "load_secrets", return_value=SECRETS):
            with self.assertRaises(RuntimeError) as caught:
                sources.resolve_source("hf:o/r/dir/x.safetensors", self.tmp.name)
        self.assertIsNone(caught.exception.__cause__)
        return str(caught.exception)

    def test_names_the_file_and_reason(self):
        def named(name, status=None, bases=(Exception,)):
            cls = type(name, bases, {})
            exc = cls("secret text " + TOKEN)
            if status:
                exc.response = MagicMock(status_code=status)
            return exc
        Http = type("HfHubHTTPError", (Exception,), {})
        Entry = type("EntryNotFoundError", (Http,), {})
        Repo = type("RepoNotFoundError", (Http,), {})
        Gated = type("GatedRepoError", (Repo,), {})
        Rev = type("RevisionNotFoundError", (Http,), {})
        Local = type("LocalEntryNotFoundError", (Entry, OSError), {})
        for exc, reason in ((Entry("x"), "no such file in the repo"), (Repo("x"), "repo not found, or private"),
                            (Gated("x"), "gated repo"), (Rev("x"), "revision not found"), (Local("x"), "network error"),
                            (requests.ConnectionError("x"), "network error"), (RuntimeError("x"), "download error")):
            with self.subTest(exc=type(exc).__name__):
                message = self.fail_with(exc)
                self.assertTrue(message.startswith("Hugging Face download failed for o/r/dir/x.safetensors: "), message)
                self.assertIn(reason, message)
                self.assertNotIn(TOKEN, message)
        http = Http("secret " + TOKEN)
        http.response = MagicMock(status_code=503)
        message = self.fail_with(http)
        self.assertEqual(message, "Hugging Face download failed for o/r/dir/x.safetensors: HTTP 503")

    def test_the_real_shape_of_the_hubs_errors(self):
        """huggingface_hub 1.0 and later: its errors are an OSError, and its connections are httpx's."""
        def named(name, *bases, status=None):
            exc = type(name, bases, {})("secret text " + TOKEN)
            exc.response = MagicMock(status_code=status) if status else None
            return exc
        Http = type("HfHubHTTPError", (OSError,), {})
        Repo = type("RepositoryNotFoundError", (Http,), {})
        Entry = type("EntryNotFoundError", (Exception,), {})
        Httpx = type("TransportError", (Exception,), {})
        for exc, reason in ((named("GatedRepoError", Repo, status=403), "gated repo (accept the licence and send your token)"),
                            (named("RepositoryNotFoundError", Http, status=401), "repo not found, or private"),
                            (named("RevisionNotFoundError", Http, status=404), "revision not found"),
                            (named("RemoteEntryNotFoundError", Http, Entry, status=404), "no such file in the repo"),
                            (named("LocalEntryNotFoundError", FileNotFoundError, Entry), "network error"),
                            (named("HfHubHTTPError", OSError, status=503), "HTTP 503"),
                            (OSError(errno.ENOSPC, "No space left on device"), "the disk is full"),
                            (PermissionError(errno.EACCES, "x"), "the file cannot be written"),
                            (named("ReadTimeout", Httpx), "network error"),
                            (ConnectionResetError(errno.ECONNRESET, "x"), "network error")):
            with self.subTest(exc=type(exc).__name__, reason=reason):
                message = self.fail_with(exc)
                self.assertTrue(message.startswith("Hugging Face download failed for o/r/dir/x.safetensors: " + reason), message)
                self.assertNotIn(TOKEN, message)

    def test_fallback_without_huggingface_hub_names_the_file(self):
        response = MagicMock()
        response.__enter__.return_value = response
        error = requests.HTTPError("secret " + TOKEN)
        error.response = MagicMock(status_code=404)
        response.raise_for_status.side_effect = error
        with patch.dict("sys.modules", {"huggingface_hub": None}), patch.object(sources, "load_secrets", return_value=SECRETS), \
                patch.object(sources.requests, "get", return_value=response):
            with self.assertRaises(RuntimeError) as caught:
                sources.resolve_source("hf:o/r/dir/x.safetensors", self.tmp.name)
        self.assertEqual(str(caught.exception), "Hugging Face download failed for o/r/dir/x.safetensors: HTTP 404")
        self.assertNotIn(TOKEN, str(caught.exception))

    def test_plain_download_message_unchanged(self):
        with patch.object(sources.requests, "get", side_effect=RuntimeError("x")), self.assertRaisesRegex(RuntimeError, "^Model download failed$"):
            sources._download("https://civitai.com/x", Path(self.tmp.name) / "a", "")


if __name__ == "__main__":
    unittest.main()
