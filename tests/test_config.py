"""Where mqo finds its keys: the environment, then .env, then the files RulZ AI Tools Suite's launcher saves."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mqo import config

NAMES = ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CIVITAI_TOKEN", "HF_TOKEN_PATH", "HF_HOME",
         "XDG_CACHE_HOME", "XDG_CONFIG_HOME")


class SecretsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "home"
        self.home.mkdir()
        self.env_file = Path(tmp.name) / ".env"
        env = {k: v for k, v in os.environ.items() if k not in NAMES}
        for p in (mock.patch.object(config, "_home", return_value=self.home),
                  mock.patch.object(config, "ENV_FILE", self.env_file),
                  mock.patch.dict(os.environ, env, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def put(self, rel, text):
        p = self.home / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def save_all(self):
        """The three keys as the launcher's Settings > Keys writes them."""
        self.put(".config/vastai/vast_api_key", "vast-saved\n")
        self.put(".cache/huggingface/token", "hf-saved")
        self.put(".rulztrainer/civitai_token.json", json.dumps({"version": 1, "token": "civ-saved"}, indent=1))

    def test_nothing_set(self):
        self.assertEqual(config.secret_sources(), {k: ("", None) for k in config.KEYS})

    def test_reads_the_launchers_keys(self):
        self.save_all()
        self.assertEqual(config.secret_sources(), {"VAST_API_KEY": ("vast-saved", "launcher"),
                                                   "HF_TOKEN": ("hf-saved", "launcher"),
                                                   "CIVITAI_TOKEN": ("civ-saved", "launcher")})

    def test_the_old_vast_key_file_and_xdg_config_home(self):
        self.put(".vast_api_key", "vast-old")
        self.assertEqual(config.load_secrets()["VAST_API_KEY"], "vast-old")
        self.put(".config/vastai/vast_api_key", "vast-new")
        self.assertEqual(config.load_secrets()["VAST_API_KEY"], "vast-new")
        self.put("xdg/vastai/vast_api_key", "vast-xdg")
        os.environ["XDG_CONFIG_HOME"] = str(self.home / "xdg")
        self.assertEqual(config.load_secrets()["VAST_API_KEY"], "vast-xdg")

    def test_hugging_face_token_file_follows_huggingface_hub(self):
        self.put("custom/hf-home/token", "from-hf-home")
        os.environ["HF_HOME"] = str(self.home / "custom" / "hf-home")
        self.assertEqual(config.load_secrets()["HF_TOKEN"], "from-hf-home")
        self.put("one.token", "from-token-path")
        os.environ["HF_TOKEN_PATH"] = "~/one.token"
        self.assertEqual(config.load_secrets()["HF_TOKEN"], "from-token-path")

    def test_hf_paths_expand_like_the_launcher(self):
        self.put("tok/token", "from-percent")
        os.environ["MQO_TEST_DIR"] = str(self.home / "tok")
        os.environ["HF_TOKEN_PATH"] = "%MQO_TEST_DIR%/token"
        self.assertEqual(config.load_secrets()["HF_TOKEN"], "from-percent")
        os.environ["MQO_TEST_DIR"] = "~/tok"  # ~ is expanded before variables, so a ~ from a variable stays literal
        os.environ["HF_TOKEN_PATH"] = "$MQO_TEST_DIR/token"
        self.assertEqual(config.load_secrets()["HF_TOKEN"], "")

    def test_a_bom_in_dotenv_still_counts_and_bad_files_never_raise(self):
        self.save_all()
        self.env_file.write_bytes(b"\xef\xbb\xbfHF_TOKEN=\n")  # as Notepad may save it
        self.assertEqual(config.secret_sources()["HF_TOKEN"], ("", ".env"))
        self.env_file.write_bytes(b"HF_TOKEN=\xff\xfe\n")  # not UTF-8: read as no .env
        self.put(".cache/huggingface/token", "")
        (self.home / ".cache" / "huggingface" / "token").write_bytes(b"\xff\xfe")
        self.assertEqual(config.secret_sources()["HF_TOKEN"], ("", None))

    def test_dotenv_wins_and_an_empty_value_keeps_the_saved_key_out(self):
        self.save_all()
        self.env_file.write_text('VAST_API_KEY="vast-dotenv"\nHF_TOKEN=\n', encoding="utf-8")
        s = config.secret_sources()
        self.assertEqual(s["VAST_API_KEY"], ("vast-dotenv", ".env"))
        self.assertEqual(s["HF_TOKEN"], ("", ".env"))  # set to nothing on purpose: not sent anywhere
        self.assertEqual(s["CIVITAI_TOKEN"], ("civ-saved", "launcher"))

    def test_environment_wins_with_the_hub_alias(self):
        self.save_all()
        self.env_file.write_text("HF_TOKEN=hf-dotenv\n", encoding="utf-8")
        os.environ["HUGGING_FACE_HUB_TOKEN"] = "hf-env"
        os.environ["CIVITAI_TOKEN"] = ""
        s = config.secret_sources()
        self.assertEqual(s["HF_TOKEN"], ("hf-env", "environment"))
        self.assertEqual(s["CIVITAI_TOKEN"], ("", "environment"))

    def test_a_blank_environment_value_is_an_empty_key(self):
        self.save_all()
        os.environ["HF_TOKEN"] = "  "
        self.assertEqual(config.secret_sources()["HF_TOKEN"], ("", "environment"))

    def test_from_the_files_to_the_rental(self):
        """End to end, with real files: the launcher's HF token is used here but not put in the instance's env."""
        from unittest.mock import MagicMock

        from mqo.remote import vast

        self.save_all()
        self.env_file.write_text("CIVITAI_TOKEN=civ-dotenv\n", encoding="utf-8")
        secrets, held = vast._keys()
        self.assertEqual(held, {"VAST_API_KEY", "HF_TOKEN"})
        self.assertEqual(vast._rental_tokens(secrets, held), {"HF_TOKEN": "", "CIVITAI_TOKEN": "civ-dotenv"})
        probes = MagicMock(return_value=[])
        job = {"model": {"source": "hf:o/r/m.safetensors"}, "vast": {}}
        with mock.patch.object(vast.sources, "probe_sources", probes):
            vast._check_remote_sources(job, secrets, held)
        self.assertEqual(probes.call_args.kwargs["use_tokens"], {"HF_TOKEN": "", "CIVITAI_TOKEN": "civ-dotenv"})

    def test_a_damaged_civitai_file_is_no_token(self):
        for text in ("not json", "[1, 2]", '{"token": 5}', '{"token": "  "}'):
            self.put(".rulztrainer/civitai_token.json", text)
            self.assertEqual(config.load_secrets()["CIVITAI_TOKEN"], "", text)

    def test_the_app_shows_where_a_key_is_from_never_its_value(self):
        from mqo.app import server

        self.save_all()
        self.env_file.write_text("HF_TOKEN=\n", encoding="utf-8")
        state = server.secrets_state()
        self.assertEqual(state, {"VAST_API_KEY": "launcher", "HF_TOKEN": False, "CIVITAI_TOKEN": "launcher"})
        self.assertNotIn("saved", json.dumps(state))


if __name__ == "__main__":
    unittest.main()
