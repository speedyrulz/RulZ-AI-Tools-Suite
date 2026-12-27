import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mqo import sources


class SourcesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_local_and_path_and_job(self):
        folder = self.root / "vae"
        folder.mkdir()
        file = folder / "v.safetensors"
        file.write_bytes(b"test")
        self.assertEqual(sources.resolve_source("local", folder, file.name, models_root=self.root), file)
        self.assertEqual(sources.resolve_source(str(file), folder), file)
        job = {"model": {"source": str(file)}, "extra_files": [{"source": "local", "name": file.name, "comfy_folder": "vae"}]}
        self.assertEqual(sources.resolve_job_files(job, self.root)["extra_files"][0]["path"], file)

    def test_path_extra_uses_job_name_and_falls_back_to_copy(self):
        source = self.root / "original.safetensors"
        source.write_bytes(b"weights")
        job = {"model": {"source": str(source)}, "extra_files": [
            {"source": str(source), "name": "desired.safetensors", "comfy_folder": "loras"}]}
        with patch.object(Path, "symlink_to", side_effect=OSError), patch.object(sources.os, "link", side_effect=OSError):
            result = sources.resolve_job_files(job, self.root)
        link = result["extra_files"][0]["path"]
        self.addCleanup(shutil.rmtree, link.parent)
        self.assertEqual(link.name, "desired.safetensors")
        self.assertEqual(link.read_bytes(), b"weights")
        self.assertEqual(source.read_bytes(), b"weights")

    def test_hf_grammar_and_revision(self):
        import sys
        fake = MagicMock()
        fake.hf_hub_download.side_effect = lambda **kw: str(self.root / "weights.safetensors")
        (self.root / "weights.safetensors").write_bytes(b"x")
        with patch.dict(sys.modules, {"huggingface_hub": fake}), patch.object(sources, "load_secrets", return_value={"HF_TOKEN": "secret"}):
            sources.resolve_source("hf:owner/repo@rev/path/weights.safetensors", self.root)
        self.assertEqual(fake.hf_hub_download.call_args.kwargs["revision"], "rev")
        self.assertEqual(fake.hf_hub_download.call_args.kwargs["repo_id"], "owner/repo")

    def test_hf_file_is_linked_into_place_and_replaced_when_it_changes(self):
        import os
        import sys
        got = self.root / "sub" / "w.safetensors"
        got.parent.mkdir()
        fake = MagicMock()
        fake.hf_hub_download.side_effect = lambda **kw: str(got)
        with patch.dict(sys.modules, {"huggingface_hub": fake}), patch.object(sources, "load_secrets", return_value={"HF_TOKEN": ""}):
            got.write_bytes(b"old")
            path = sources.resolve_source("hf:owner/repo/sub/w.safetensors", self.root)
            self.assertTrue(os.path.samefile(path, got))
            self.assertEqual(sources.resolve_source("hf:owner/repo/sub/w.safetensors", self.root), path)
            got.unlink()  # huggingface_hub replaces a changed file with a new one
            got.write_bytes(b"new")
            sources.resolve_source("hf:owner/repo/sub/w.safetensors", self.root)
            self.assertEqual(path.read_bytes(), b"new")
            got.unlink()
            got.write_bytes(b"copied")
            with patch.object(sources.os, "link", side_effect=OSError):
                sources.resolve_source("hf:owner/repo/sub/w.safetensors", self.root)
        self.assertEqual(path.read_bytes(), b"copied")
        self.assertFalse(list(self.root.glob("*.part")))

    def test_job_files_download_in_parallel_unless_targets_clash(self):
        import threading
        job = {"model": {"source": "hf:o/r/m.safetensors"},
               "extra_files": [{"comfy_folder": "vae", "source": "hf:o/r/v.safetensors"}]}
        barrier = threading.Barrier(2)

        def both(source, dest, name=None, *, models_root=None):
            barrier.wait(10)  # breaks (and fails the test) unless both run at once
            return dest / source.rsplit("/", 1)[1]
        with patch.object(sources, "resolve_source", side_effect=both):
            out = sources.resolve_job_files(job, self.root)
        self.assertEqual(out["model"], self.root / "diffusion_models" / "m.safetensors")
        self.assertEqual(out["extra_files"][0], {"comfy_folder": "vae", "name": "v.safetensors", "path": self.root / "vae" / "v.safetensors"})

        active, most = [], []

        def one(source, dest, name=None, *, models_root=None):
            active.append(1)
            most.append(len(active))
            threading.Event().wait(.05)
            active.pop()
            return dest / "m.safetensors"
        job["extra_files"] = [{"comfy_folder": "diffusion_models", "source": "hf:other/r/m.safetensors"}]
        with patch.object(sources, "resolve_source", side_effect=one):
            sources.resolve_job_files(job, self.root)
        self.assertEqual(max(most), 1)

    def test_job_file_error_is_raised(self):
        job = {"model": {"source": "hf:o/r/m.safetensors"}, "extra_files": [{"comfy_folder": "vae", "source": "hf:o/r/v.safetensors"}]}

        def fail(source, dest, name=None, *, models_root=None):
            if dest.name == "vae":
                raise RuntimeError("Hugging Face download failed")
            return dest / "m.safetensors"
        with patch.object(sources, "resolve_source", side_effect=fail), self.assertRaises(RuntimeError):
            sources.resolve_job_files(job, self.root)

    def test_civitai_forms(self):
        for value in ("civitai:123", "https://civitai.com/models/5?modelVersionId=123", "https://civitai.com/api/download/models/123"):
            self.assertEqual(sources._version(value), "123")

    def test_civitai_hash_and_secret_safety(self):
        token = "secret-value"
        metadata = MagicMock()
        metadata.json.return_value = {"files": [{"name": "a.safetensors", "primary": True, "hashes": {"SHA256": hashlib.sha256(b"correct").hexdigest()}}], "downloadUrl": "https://civitai.com/api/download/models/123"}
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"wrong"]
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": token}), patch.object(sources.requests, "get", side_effect=[metadata, response]) as get:
            with self.assertRaisesRegex(ValueError, "SHA256") as error:
                sources.resolve_source("civitai:123", self.root)
        self.assertNotIn(token, str(error.exception))
        for call in get.call_args_list:
            self.assertNotIn(token, call.args[0])

    def test_existing_civitai_file_skipped(self):
        content = b"model"
        (self.root / "a.safetensors").write_bytes(content)
        metadata = MagicMock()
        metadata.json.return_value = {"files": [{"name": "a.safetensors", "hashes": {"SHA256": hashlib.sha256(content).hexdigest()}}], "downloadUrl": "https://civitai.com/api/download/models/123"}
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": ""}), patch.object(sources.requests, "get", return_value=metadata) as get:
            sources.resolve_source("civitai:123", self.root)
        self.assertEqual(get.call_count, 1)


class SourcesHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _metadata(self, content):
        metadata = MagicMock()
        metadata.json.return_value = {"files": [{"name": "a.safetensors", "primary": True, "hashes": {"SHA256": hashlib.sha256(content).hexdigest()}}],
                                      "downloadUrl": "https://civitai.com/api/download/models/123"}
        return metadata

    def _stream(self, chunks):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = chunks
        return response

    def test_slug_url_parsed(self):
        for value in ("https://civitai.com/models/5/my-cool-model?modelVersionId=123",
                      "https://www.civitai.com/models/5/my-cool-model/?modelVersionId=123"):
            self.assertEqual(sources._version(value), "123")
        with self.assertRaises(ValueError):
            sources._version("https://civitai.com/models/5/my-cool-model")
        with self.assertRaises(ValueError):
            sources._version("https://civitai.com/user/someone")

    def test_hash_mismatch_leaves_no_final_or_part_file(self):
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": "t"}), \
                patch.object(sources.requests, "get", side_effect=[self._metadata(b"correct"), self._stream([b"wrong"])]):
            with self.assertRaises(ValueError):
                sources.resolve_source("civitai:123", self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_authorization_header_on_both_civitai_calls(self):
        content = b"model"
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": "tok"}), \
                patch.object(sources.requests, "get", side_effect=[self._metadata(content), self._stream([content])]) as get:
            path = sources.resolve_source("civitai:123", self.root)
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(get.call_count, 2)
        for call in get.call_args_list:
            self.assertEqual(call.kwargs["headers"], {"Authorization": "Bearer tok"})
            self.assertNotIn("tok", call.args[0])

    def test_existing_file_with_wrong_hash_is_redownloaded(self):
        content = b"right"
        (self.root / "a.safetensors").write_bytes(b"stale")
        with patch.object(sources, "load_secrets", return_value={"CIVITAI_TOKEN": ""}), \
                patch.object(sources.requests, "get", side_effect=[self._metadata(content), self._stream([content])]) as get:
            path = sources.resolve_source("civitai:123", self.root)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(path.read_bytes(), content)

    def test_hf_fallback_sends_bearer_header(self):
        import sys
        with patch.dict(sys.modules, {"huggingface_hub": None}), \
                patch.object(sources, "load_secrets", return_value={"HF_TOKEN": "hf-secret"}), \
                patch.object(sources.requests, "get", return_value=self._stream([b"abc"])) as get:
            path = sources.resolve_source("hf:owner/repo@rev/dir/w.safetensors", self.root)
        self.assertEqual(path.read_bytes(), b"abc")
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer hf-secret"})
        self.assertEqual(get.call_args.args[0], "https://huggingface.co/owner/repo/resolve/rev/dir/w.safetensors")


class BucketSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def fake_hub(self, data=b"weights", fail=None, xet_hash=None):
        import sys
        calls = []

        class Api:
            def __init__(self, token=None):
                calls.append(("token", token))

            def download_bucket_files(self, bucket_id, files, *, raise_on_missing_files=False, token=None):
                calls.append((bucket_id, files, raise_on_missing_files))
                if fail:
                    raise fail
                Path(files[0][1]).write_bytes(data)

            def get_bucket_paths_info(self, bucket_id, paths):
                return [SimpleNamespace(path=p, size=len(data), **({"xet_hash": xet_hash} if xet_hash else {})) for p in paths]
        return calls, patch.dict(sys.modules, {"huggingface_hub": MagicMock(HfApi=Api)})

    def test_parse(self):
        self.assertEqual(sources.parse_bucket_source("hf-bucket:o/b/dir/m.safetensors"), ("o/b", "dir/m.safetensors"))
        for bad in ("hf-bucket:o/b", "hf-bucket:o//m", "hf-bucket:o/b/../m", "hf-bucket:o/b/./m", "hf-bucket:/b/m",
                    "hf-bucket:o/b/m?x=1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sources.parse_bucket_source(bad)

    def test_download_uses_a_temporary_name_then_renames(self):
        calls, hub = self.fake_hub()
        with hub, patch.object(sources, "load_secrets", return_value={"HF_TOKEN": "tok"}):
            path = sources.resolve_source("hf-bucket:o/b/dir/m.safetensors", self.root / "d")
        self.assertEqual(path, self.root / "d" / "m.safetensors")
        self.assertEqual(path.read_bytes(), b"weights")
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["m.safetensors"])
        self.assertEqual(calls[0], ("token", "tok"))
        self.assertEqual(calls[1][0], "o/b")
        self.assertEqual(calls[1][1][0][0], "dir/m.safetensors")
        self.assertNotEqual(Path(calls[1][1][0][1]).name, "m.safetensors")
        self.assertTrue(calls[1][2])

    def test_existing_file_of_another_size_is_refused_and_kept(self):
        for old, ok in ((b"another model", False), (b"WEIGHTS", True)):
            (self.root / "m.safetensors").write_bytes(old)
            calls, hub = self.fake_hub()
            with hub, patch.object(sources, "load_secrets", return_value={"HF_TOKEN": ""}):
                if ok:
                    sources.resolve_source("hf-bucket:o/b/m.safetensors", self.root)
                else:
                    with self.assertRaises(FileExistsError):
                        sources.resolve_source("hf-bucket:o/b/m.safetensors", self.root)
            self.assertEqual((self.root / "m.safetensors").read_bytes(), b"weights" if ok else old)

    def fetch(self, *, name="", **hub):
        """Resolve the bucket file; returns how many downloads that took."""
        calls, hub = self.fake_hub(**hub)
        with hub, patch.object(sources, "load_secrets", return_value={"HF_TOKEN": ""}):
            path = sources.resolve_source("hf-bucket:o/b/m.safetensors", self.root / "d", *([name] if name else []))
        self.assertTrue(path.is_file())
        return len([c for c in calls if c[0] == "o/b"])

    def test_a_file_that_is_already_here_is_not_downloaded_again(self):
        file = self.root / "d" / "m.safetensors"
        self.assertEqual(self.fetch(xet_hash="aa"), 1)
        self.assertEqual([p.name for p in file.parent.iterdir() if not p.name.startswith(".")], [file.name])
        self.assertEqual(self.fetch(xet_hash="aa"), 0)
        self.assertEqual(self.fetch(xet_hash="aa", name="other.safetensors"), 1)  # each file has its own note
        self.assertEqual(self.fetch(xet_hash="aa"), 0)
        self.assertEqual(self.fetch(data=b"WEIGHTS", xet_hash="bb"), 1)  # another file of the same size in the bucket
        self.assertEqual(file.read_bytes(), b"WEIGHTS")
        file.write_bytes(b"changed")  # same size, changed on this PC
        os.utime(file, (1, 1))
        self.assertEqual(self.fetch(data=b"WEIGHTS", xet_hash="bb"), 1)
        self.assertEqual(self.fetch(data=b"WEIGHTS"), 1)  # a hub without content hashes: as before
        for bad in ("nope", "[]", "{}"):
            (file.parent / ".cache" / "mqo" / "m.safetensors.json").write_text(bad, encoding="utf-8")
            self.assertEqual(self.fetch(data=b"WEIGHTS", xet_hash="bb"), 1, bad)
        self.assertEqual(self.fetch(data=b"WEIGHTS", xet_hash="bb"), 0)

    def test_name_override_and_bad_name(self):
        _, hub = self.fake_hub()
        with hub, patch.object(sources, "load_secrets", return_value={"HF_TOKEN": ""}):
            path = sources.resolve_source("hf-bucket:o/b/m.png", self.root, "ref.png")
            self.assertEqual(path.name, "ref.png")
            with self.assertRaises(ValueError):
                sources.resolve_source("hf-bucket:o/b/m.png", self.root, "../ref.png")

    def test_failure_leaves_no_file_and_hides_the_token(self):
        _, hub = self.fake_hub(fail=OSError("https://x/?token=hf_secret"))
        with hub, patch.object(sources, "load_secrets", return_value={"HF_TOKEN": "hf_secret"}):
            with self.assertRaises(RuntimeError) as cm:
                sources.resolve_source("hf-bucket:o/b/m.safetensors", self.root)
        self.assertNotIn("hf_secret", str(cm.exception))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_old_huggingface_hub(self):
        import sys

        class OldApi:
            def __init__(self, token=None):
                pass
        with patch.dict(sys.modules, {"huggingface_hub": MagicMock(HfApi=OldApi)}), \
                patch.object(sources, "load_secrets", return_value={"HF_TOKEN": ""}):
            with self.assertRaisesRegex(RuntimeError, "too old for buckets"):
                sources.resolve_source("hf-bucket:o/b/m.safetensors", self.root)

    def test_job_name_derivation_uses_the_bucket_file_name(self):
        job = {"model": {"source": "hf-bucket:o/b/dir/m.safetensors"}}
        seen = []

        def fake(source, dest, name=None, *, models_root=None):
            seen.append(source)
            return dest / "m.safetensors"
        with patch.object(sources, "resolve_source", side_effect=fake):
            self.assertEqual(sources.resolve_job_files(job, self.root)["model"].name, "m.safetensors")
        self.assertEqual(seen, ["hf-bucket:o/b/dir/m.safetensors"])


class InputFileSpecTests(unittest.TestCase):
    def test_valid_and_empty(self):
        self.assertEqual(sources.input_file_specs({}), [])
        job = {"input_files": [{"source": "a/ref.png", "name": "ref.png"}, {"source": "hf-bucket:o/b/x.png", "name": "x.png"}]}
        self.assertEqual(sources.input_file_specs(job), [("a/ref.png", "ref.png"), ("hf-bucket:o/b/x.png", "x.png")])

    def test_bad_entries(self):
        good = {"source": "a.png", "name": "a.png"}
        bad = [{"source": "a.png", "name": "d/a.png"}, {"source": "a.png", "name": ".."}, {"source": "a.png", "name": "."},
               {"source": "a.png", "name": "a\\b.png"}, {"source": "a.png"}, {"name": "a.png"},
               {"source": "local", "name": "a.png"}, {"source": "b.png", "name": "A.PNG"}]
        for entry in bad:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                sources.input_file_specs({"input_files": [good, entry]})
        with self.assertRaises(ValueError):
            sources.input_file_specs({"input_files": "a.png"})
