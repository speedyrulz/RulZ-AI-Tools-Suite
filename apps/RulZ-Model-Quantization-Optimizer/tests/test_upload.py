import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mqo import upload


class FakeApi:
    """In-memory bucket: records every write and delete."""

    def __init__(self, files=None, write_ok=True, add_errors=0, lie_size=None):
        self.files = dict(files or {})
        self.write_ok, self.add_errors, self.lie_size = write_ok, add_errors, lie_size
        self.adds, self.deletes = [], []

    def get_bucket_paths_info(self, bucket_id, paths):
        return [SimpleNamespace(path=p, size=self.files[p]) for p in paths if p in self.files]

    def batch_bucket_files(self, bucket_id, *, add=None, delete=None):
        for data, remote in add or []:
            if not self.write_ok:
                raise PermissionError("403 for token hf_secret")
            if self.add_errors:
                self.add_errors -= 1
                raise ConnectionError("boom")
            self.adds.append(remote)
            size = len(data) if isinstance(data, bytes) else Path(data).stat().st_size
            self.files[remote] = self.lie_size if self.lie_size is not None else size
        for remote in delete or []:
            self.deletes.append(remote)
            del self.files[remote]


class ValidateTests(unittest.TestCase):
    def build(self, **over):
        b = {"targets": [{"kind": "all", "format": "int8_convrot"}]}
        b.update(over)
        return {"build": b}

    def test_no_build_is_none(self):
        self.assertIsNone(upload.validate_build({}))

    def test_valid_and_default_tag(self):
        plan = upload.validate_build(self.build(
            targets=[{"kind": "all", "format": "nvfp4"}, {"kind": "vram_target", "target_gb": 18.5}],
            upload="hf-bucket:me/models/sub/dir"))
        self.assertEqual(plan["targets"][1]["tag"], "18p5gb")
        self.assertEqual(plan["targets"][1]["speed_weight"], 0.25)
        self.assertEqual(plan["targets"][1]["metric"], "auto")
        self.assertIs(plan["targets"][1]["allow_synthetic_nvfp4"], False)
        plan2 = upload.validate_build(self.build(targets=[
            {"kind": "vram_target", "target_gb": 9, "metric": "layer", "allow_synthetic_nvfp4": True}]))
        self.assertEqual(plan2["targets"][0]["metric"], "layer")
        self.assertIs(plan2["targets"][0]["allow_synthetic_nvfp4"], True)
        self.assertEqual(plan["upload"], {"bucket": "me/models", "prefix": "sub/dir"})
        self.assertEqual(upload.output_name("m", plan["targets"][0]), "m_mqo_all_nvfp4.safetensors")
        self.assertEqual(upload.output_name("m", plan["targets"][1]), "m_mqo_18p5gb_mix.safetensors")
        self.assertEqual(upload.default_tag(24), "24gb")

    def test_bad_blocks_raise_value_error(self):
        bad = [
            {"targets": []}, {"targets": [{"kind": "nope"}]}, {"targets": [{"kind": "all", "format": "fp4"}]},
            {"targets": [{"kind": "vram_target", "target_gb": 0}]},
            {"targets": [{"kind": "vram_target", "target_gb": -1}]},
            {"targets": [{"kind": "vram_target", "target_gb": "9"}]},
            {"targets": [{"kind": "vram_target", "target_gb": 9, "speed_weight": 2}]},
            {"targets": [{"kind": "vram_target", "target_gb": 9, "tag": "a/b"}]},
            {"targets": [{"kind": "vram_target", "target_gb": 9, "metric": "rel_mse"}]},
            {"targets": [{"kind": "vram_target", "target_gb": 9, "allow_synthetic_nvfp4": "yes"}]},
            {"targets": [{"kind": "all", "format": "nvfp4"}, {"kind": "all", "format": "nvfp4"}]},
            {"targets": [{"kind": "vram_target", "target_gb": 9}, {"kind": "vram_target", "target_gb": 10, "tag": "9gb"}]},
            {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf:me/x"},
            {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:me"},
            {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": "hf-bucket:me/b/../x"},
        ]
        for build in bad:
            with self.subTest(build=build), self.assertRaises(ValueError):
                upload.validate_build({"build": build})


class UploaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / "m.safetensors"
        self.file.write_bytes(b"x" * 10)

    def test_probe_writes_and_deletes_only_its_own_file(self):
        api = FakeApi({"keep.txt": 1})
        upload.BucketUploader("me/b", "pre", api=api).probe()
        self.assertEqual(len(api.adds), 1)
        self.assertRegex(api.adds[0], r"^pre/\.mqo-write-check-[0-9a-f]{32}$")
        self.assertEqual(api.deletes, api.adds)
        self.assertEqual(api.files, {"keep.txt": 1})

    def test_probe_failure_raises_without_the_token(self):
        with self.assertRaises(RuntimeError) as cm:
            upload.BucketUploader("me/b", api=FakeApi(write_ok=False)).probe()
        self.assertNotIn("hf_secret", str(cm.exception))

    def test_existing_name_is_refused_and_nothing_is_written(self):
        api = FakeApi({"pre/m.safetensors": 3})
        up = upload.BucketUploader("me/b", "pre", api=api)
        with self.assertRaises(FileExistsError):
            up.refuse_existing("m.safetensors")
        with self.assertRaises(FileExistsError):
            up.upload(self.file, "m.safetensors")
        self.assertEqual((api.adds, api.deletes, api.files), ([], [], {"pre/m.safetensors": 3}))

    def test_upload_ok(self):
        api = FakeApi()
        self.assertEqual(upload.BucketUploader("me/b", api=api).upload(self.file, "m.safetensors"), "m.safetensors")
        self.assertEqual(api.files, {"m.safetensors": 10})

    def test_size_mismatch_is_an_error_and_not_overwritten(self):
        api = FakeApi(lie_size=7)
        with self.assertRaises(RuntimeError):
            upload.BucketUploader("me/b", api=api).upload(self.file, "m.safetensors", sleep=lambda s: None)
        self.assertEqual(api.adds, ["m.safetensors"])  # one try: it stopped instead of overwriting
        self.assertEqual(api.deletes, [])
        self.assertTrue(self.file.is_file())

    def test_retries_then_succeeds_and_gives_up_after_three(self):
        api = FakeApi(add_errors=2)
        upload.BucketUploader("me/b", api=api).upload(self.file, "m.safetensors", sleep=lambda s: None)
        self.assertEqual(api.files, {"m.safetensors": 10})
        api = FakeApi(add_errors=5)
        with self.assertRaises(RuntimeError) as cm:
            upload.BucketUploader("me/b", api=api).upload(self.file, "m.safetensors", sleep=lambda s: None)
        self.assertEqual(api.add_errors, 2)
        self.assertIn("3 tries", str(cm.exception))

    def test_open_uploader_needs_a_token_and_make_api_checks_the_library(self):
        with patch.object(upload, "load_secrets", return_value={"HF_TOKEN": ""}):
            with self.assertRaises(ValueError):
                upload.open_uploader({"bucket": "me/b", "prefix": ""})
        with patch.object(upload, "load_secrets", return_value={"HF_TOKEN": "t"}), \
                patch.object(upload, "make_api", return_value=FakeApi()) as make:
            up = upload.open_uploader({"bucket": "me/b", "prefix": "p"})
        make.assert_called_once_with("t")
        self.assertEqual(up.remote_path("a"), "p/a")


if __name__ == "__main__":
    unittest.main()
