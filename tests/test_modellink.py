"""rulztrainer/modellink.py: a base model given as a Civitai or Hugging Face link (transformer_link): reading links,
asking Civitai / Hugging Face (fake openers, no network), the family rules, the Civitai token store, the signed
addresses and their hosts, the download here (resume, checksum, reuse, the lock), the start's pre-pass, the vast.ai
plan (rulz_plan) and the R2 host on both allow-lists. No GPU."""
import email.message
import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_agent as agent  # noqa: E402
import rulz_files as files  # noqa: E402
import rulz_plan  # noqa: E402

from rulztrainer import modellink as ml  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

DATA = bytes((i * 13 + 5) % 251 for i in range(300_000))
SHA = hashlib.sha256(DATA).hexdigest()
CTOKEN = "0123456789abcdef0123456789abcdef"  # a Civitai API key's shape: 32 hex digits
HTOKEN = "hf_secretTOKENvalue123456"
R2 = "https://civitai-delivery-worker-prod.5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com"
COMMIT = "c" * 40


# ---------------------------------------------------------------- fakes


class Resp:
    def __init__(self, body=b"", status=200, headers=None):
        self.body, self.status, self.headers = io.BytesIO(body), status, headers or {}

    def read(self, n=-1):
        return self.body.read(n)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(url, code, headers=None):
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(url, code, "x", msg, io.BytesIO(b""))


class Server:
    """Civitai's API, its download link, its R2 bucket, and Hugging Face, as one fake opener."""

    def __init__(self, data=DATA, *, model_type="Checkpoint", base="SDXL 1.0", sha=SHA, files=None, refuse=None,
                 early=False, latest=777, expire_once=False, slow=0.0, location=None, hf_code=302):
        self.data, self.model_type, self.base, self.sha = data, model_type, base, sha
        self.files = files
        self.refuse, self.early, self.latest, self.expire_once, self.slow = refuse, early, latest, expire_once, slow
        self.location, self.hf_code = location, hf_code
        self.requests = []  # (method, url, headers)
        self.lock = threading.Lock()

    def version(self, v):
        files_ = self.files if self.files is not None else [
            {"id": 11, "name": "notes.txt", "type": "Training Data", "sizeKB": 1, "hashes": {"SHA256": "1" * 64}},
            {"id": 22, "name": "My Model v2.safetensors", "type": "Model", "primary": True,
             "sizeKB": len(self.data) / 1024, "hashes": {"SHA256": self.sha.upper()} if self.sha else {},
             "metadata": {"format": "SafeTensor", "size": "pruned", "fp": "fp16"}}]
        return {"id": int(v), "modelId": 555, "baseModel": self.base, "model": {"type": self.model_type},
                "files": files_, "availability": "EarlyAccess" if self.early else "Public"}

    def __call__(self, request, timeout=None):
        url, method = request.full_url, request.get_method()
        with self.lock:
            self.requests.append((method, url, dict(request.header_items())))
        parts = urllib.parse.urlsplit(url)
        if parts.hostname == "civitai.com":
            if self.refuse:
                raise http_error(url, self.refuse)
            if parts.path.startswith("/api/v1/models/"):
                return Resp(json.dumps({"type": self.model_type,
                                        "modelVersions": [{"id": self.latest}, {"id": 1}]}).encode())
            if parts.path.startswith("/api/v1/model-versions/"):
                return Resp(json.dumps(self.version(parts.path.rsplit("/", 1)[1])).encode())
            if parts.path.startswith("/api/download/models/"):
                where = self.location or (f"{R2}/x/model.safetensors?X-Amz-Expires=86400"
                                          f"&X-Amz-Signature=deadbeef{len(self.requests)}")
                raise http_error(url, 307, {"Location": where})
        if parts.hostname == "huggingface.co":
            if self.hf_code != 302:
                raise http_error(url, self.hf_code)
            raise http_error(url, 302, {"Location": "https://cas-bridge.xethub.hf.co/x?sig=HFSIG",
                                        "X-Linked-ETag": f'"{self.sha}"', "X-Linked-Size": str(len(self.data)),
                                        "X-Repo-Commit": COMMIT})
        if parts.hostname.endswith((".r2.cloudflarestorage.com", ".hf.co")):
            assert method == "GET", "a signed address is never HEADed"
            if self.expire_once:
                self.expire_once = False
                raise http_error(url, 403)
            rng = request.get_header("Range") or "bytes=0-"
            start = int(rng.split("=")[1].split("-")[0])
            if self.slow:
                time.sleep(self.slow)
            body = self.data[start:]
            return Resp(body, 206, {"Content-Range": f"bytes {start}-{len(self.data) - 1}/{len(self.data)}"})
        raise AssertionError(f"unexpected request {method} {url}")

    def auth_hosts(self):
        return {urllib.parse.urlsplit(u).hostname for _, u, h in self.requests if "Authorization" in h}

    def to(self, host_part):
        return [r for r in self.requests if host_part in r[1]]


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "home" / "civitai_token.json"
    monkeypatch.setattr(ml, "TOKEN_FILE", path)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(ml.hfzip, "hf_token", lambda: None)
    return path


# ---------------------------------------------------------------- links


@pytest.mark.parametrize("link,want", [
    ("https://huggingface.co/me/model/resolve/main/sub/m.safetensors",
     {"kind": "hf", "repo_id": "me/model", "revision": "main", "path": "sub/m.safetensors"}),
    ("https://huggingface.co/me/model/blob/v1.0/m.safetensors?download=true",
     {"kind": "hf", "repo_id": "me/model", "revision": "v1.0", "path": "m.safetensors"}),
    ("hf://me/model@dev/m.safetensors", {"kind": "hf", "repo_id": "me/model", "revision": "dev",
                                         "path": "m.safetensors"}),
    ("https://civitai.com/models/101055/sd-xl?modelVersionId=128078",
     {"kind": "civitai", "model": "101055", "version": "128078", "file": None, "select": {}}),
    ("https://www.civitai.green/models/101055", {"kind": "civitai", "model": "101055", "version": None, "file": None,
                                                 "select": {}}),
    ("https://civitai.com/api/download/models/128078?fileId=92696&token=" + CTOKEN,
     {"kind": "civitai", "model": None, "version": "128078", "file": "92696", "select": {}}),
    ("https://civitai.com/api/download/models/128078?type=Model&format=SafeTensor",
     {"kind": "civitai", "model": None, "version": "128078", "file": None,
      "select": {"type": "Model", "format": "SafeTensor"}}),
    ("civitai:128078", {"kind": "civitai", "model": None, "version": "128078", "file": None, "select": {}}),
])
def test_links_are_read(link, want):
    assert ml.parse_link(link) == want


@pytest.mark.parametrize("link,message", [
    ("", "Paste"),
    ("https://huggingface.co/datasets/me/sets/resolve/main/m.safetensors", "dataset or Space"),
    ("https://huggingface.co/spaces/me/app/resolve/main/m.safetensors", "dataset or Space"),
    ("https://huggingface.co/me/model/resolve/main/m.ckpt", ".safetensors"),
    ("https://huggingface.co/me/model/resolve/main/m.safetensors?x=1", "extra parts"),
    ("https://example.com/m.safetensors", "Not a Civitai or Hugging Face link"),
    ("https://civitai.com/images/1234", "Not a Civitai model link"),
    ("https://civitai.com/models/12?modelVersionId=abc", "not a number"),
    ("civitai:abc", "number"),
    ("C:/models/m.safetensors", "Not a Civitai"),
])
def test_bad_links_are_refused_with_a_message(link, message):
    with pytest.raises(ValueError, match=message):
        ml.parse_link(link)


def test_a_pasted_token_is_never_kept():
    link = f"https://civitai.green/models/5/x?modelVersionId=6&token={CTOKEN}"
    assert ml.normalize_link(link) == "https://civitai.com/models/5?modelVersionId=6"
    assert ml.strip_token(f"https://civitai.com/api/download/models/6?token={CTOKEN}") == \
        "https://civitai.com/api/download/models/6"
    assert CTOKEN not in ml.strip_token(f"https://nowhere.example/?a=1&token={CTOKEN}")
    cfg = TrainConfig(model_arch="sdxl", transformer_link=f"civitai:6?token={CTOKEN}")
    assert cfg.transformer_link == "https://civitai.com/api/download/models/6"


# ---------------------------------------------------------------- asking Civitai and Hugging Face


def test_a_civitai_checkpoint_is_pinned_to_its_version_and_file_and_the_token_goes_to_civitai_only(token_file):
    server = Server()
    src = ml.check("https://civitai.com/models/555?modelVersionId=128078", opener=server, civitai_token_value=CTOKEN)
    assert src == {"kind": "civitai", "link": "https://civitai.com/api/download/models/128078?fileId=22",
                   "name": "My_Model_v2.safetensors", "size": len(DATA), "sha256": SHA, "version": "128078",
                   "file": "22", "model": "555", "base_model": "SDXL 1.0", "early_access": False}
    assert server.auth_hosts() == {"civitai.com"}
    assert all(h.get("Authorization") == f"Bearer {CTOKEN}" for _, u, h in server.to("civitai.com"))
    assert all("User-agent" in h for _, _, h in server.requests)  # (Civitai refuses urllib's own User-Agent)
    assert not any(CTOKEN in u for _, u, _ in server.requests)  # never in an address
    assert ml.parse_link(src["link"])["file"] == "22"  # the pinned link reads back


def test_a_model_link_without_a_version_takes_the_latest(token_file):
    server = Server(latest=4242)
    src = ml.check("https://civitai.com/models/555/some-slug", opener=server, civitai_token_value="")
    assert src["version"] == "4242" and server.to("/api/v1/models/555")
    assert not server.auth_hosts()  # no token: nothing sent


@pytest.mark.parametrize("kw,message", [
    ({"model_type": "LORA"}, "a LoRA, not a base model"),
    ({"model_type": "TextualInversion"}, "an embedding, not a base model"),
    ({"sha": ""}, "no sha256"),
    ({"files": [{"id": 1, "name": "m.ckpt", "type": "Model", "primary": True, "sizeKB": 1,
                 "hashes": {"SHA256": "a" * 64}}]}, "no .safetensors file"),
    ({"files": [{"id": 1, "name": "a.safetensors", "type": "Model", "sizeKB": 1, "hashes": {"SHA256": "a" * 64}},
                {"id": 2, "name": "b.safetensors", "type": "Model", "sizeKB": 1, "hashes": {"SHA256": "b" * 64}}]},
     "several .safetensors files"),
    ({"refuse": 401}, "save your Civitai token"),
    ({"refuse": 403}, "save your Civitai token"),
    ({"refuse": 404}, "no such model"),
    ({"location": "https://civitai.com/login?returnUrl=/x"}, "save your Civitai token"),
    ({"location": "https://civitai.com/login?returnUrl=/x", "early": True}, "early access"),
    ({"location": "https://evil.example.com/x"}, "not allowed"),
    ({"location": "http://civitai-delivery-worker-prod.abc.r2.cloudflarestorage.com/x"}, "not allowed"),
    ({"location": "https://civitai-delivery-worker-prod.abc.r2.cloudflarestorage.com.evil.com/x"}, "not allowed"),
])
def test_civitai_refusals_are_plain(token_file, kw, message):
    with pytest.raises(ValueError, match=message) as e:
        ml.check("civitai:128078", opener=Server(**kw), civitai_token_value="")
    assert "http" not in str(e.value)


def test_a_refused_token_says_so_without_the_token(token_file):
    with pytest.raises(ValueError, match="refused your token") as e:
        ml.check("civitai:1", opener=Server(refuse=403), civitai_token_value=CTOKEN)
    assert CTOKEN not in str(e.value)


def test_a_hugging_face_file_is_pinned_to_its_commit_and_the_token_goes_to_huggingface_only(token_file):
    server = Server()
    src = ml.check("https://huggingface.co/me/model/resolve/main/sub/m.safetensors", opener=server,
                   hf_token_value=HTOKEN)
    assert src["link"] == f"https://huggingface.co/me/model/resolve/{COMMIT}/sub/m.safetensors"
    assert (src["kind"], src["name"], src["size"], src["sha256"], src["commit"]) == (
        "hf", "m.safetensors", len(DATA), SHA, COMMIT)
    assert server.auth_hosts() == {"huggingface.co"} and server.requests[0][0] == "HEAD"


@pytest.mark.parametrize("code,message", [(401, "private or does not exist"), (403, "gated"), (404, "not in that")])
def test_hugging_face_refusals_are_plain(token_file, code, message):
    with pytest.raises(ValueError, match=message):
        ml.check("hf://me/model/m.safetensors", opener=Server(hf_code=code), hf_token_value="")


def test_a_token_is_never_sent_to_another_host_or_over_http():
    assert ml._auth("https://civitai.com/api/x", "civitai", "t")["Authorization"] == "Bearer t"
    for url, kind in (("http://civitai.com/api/x", "civitai"), ("https://civitai.green/api/x", "civitai"),
                      ("https://civitai.com.evil.com/x", "civitai"), ("https://huggingface.co/x", "civitai"),
                      ("https://civitai.com/x", "hf"), (R2 + "/x", "civitai"), ("https://a.hf.co/x", "hf"),
                      ("https://civitai.com:8443/x", "civitai")):
        assert "Authorization" not in ml._auth(url, kind, "t"), url


def test_the_signed_address_is_asked_without_following_the_redirect_and_checked(token_file):
    server = Server()
    src = ml.check("civitai:9", opener=server, civitai_token_value=CTOKEN)
    address = ml.signed_address(src, opener=server, token=CTOKEN)
    assert address.startswith(R2 + "/") and ml.r2_ok(address)
    assert CTOKEN not in address and "token=" not in address
    method, url, headers = server.requests[-1]
    assert (method, url) == ("GET", "https://civitai.com/api/download/models/9?fileId=22")
    for bad in ("https://civitai-delivery-worker-x.abc.r2.cloudflarestorage.com:8443/x",
                "https://r2.cloudflarestorage.com/x", "https://other-bucket.abc.r2.cloudflarestorage.com/x",
                "https://civitai.com/x"):
        assert not ml.r2_ok(bad), bad


# ---------------------------------------------------------------- the family rules


@pytest.mark.parametrize("settings,message", [
    ({"model_arch": "sdxl", "transformer_file": "C:/m.safetensors"}, "not both"),
    ({"model_arch": "sdxl", "model_source": "hf"}, "model_source: files"),
    ({"model_arch": "auto", "model_path": "someone/something"}, "Pick the model family"),
    ({"model_arch": "wan22_14b"}, "two expert files"),
    ({"model_arch": "sdxl", "transformer_link": "https://example.com/x"}, "transformer_link"),
])
def test_the_offline_rules_refuse_with_a_message(settings, message):
    cfg = TrainConfig(**{"transformer_link": "civitai:1", **settings})
    assert message in ml.link_problem(cfg)
    with pytest.raises(ValueError, match=message):
        cfg.validate_link()


def test_a_known_family_passes_and_the_model_path_can_name_it():
    assert ml.link_problem(TrainConfig(model_arch="sdxl", transformer_link="civitai:1")) is None
    cfg = TrainConfig(model_arch="auto", model_path="stabilityai/stable-diffusion-xl-base-1.0",
                      transformer_link="civitai:1")
    assert ml.link_family(cfg) == "sdxl" and ml.link_problem(cfg) is None
    assert ml.link_problem({"model_arch": "sdxl", "transformer_link": "civitai:1"}) is None  # a settings dict too


def test_a_family_not_read_from_single_files_is_refused(monkeypatch):
    from rulztrainer import archs

    class NoFiles:
        supports_single_files = False
        label = "Some Model"

    monkeypatch.setattr(archs, "arch_by_name", lambda name: NoFiles())
    assert "not read from single files" in ml.link_problem(TrainConfig(model_arch="sdxl", transformer_link="civitai:1"))


@pytest.mark.parametrize("family,base,refused", [
    ("sdxl", "SDXL 1.0", None), ("sdxl", "Pony", None), ("sdxl", "Illustrious", None), ("sdxl", "NoobAI", None),
    ("sdxl", "SD 1.5", "does not train"), ("sdxl", "Flux.1 D", "does not train"), ("krea2", "SD 3.5", "does not train"),
    ("krea2", "SDXL 1.0", "the run trains krea2"), ("sdxl", "Wan Video 2.2 TI2V-5B", "the run trains sdxl"),
    ("krea2", "Something New", None), ("sdxl", "", None),
])
def test_the_civitai_base_model_is_held_against_the_family(family, base, refused):
    problem = ml.base_model_problem(family, base)
    assert (problem is None) if refused is None else (refused in problem)


def test_a_link_never_plans_the_standard_download_of_the_model():
    from rulztrainer.comfy_files import planned_downloads

    cfg = TrainConfig(model_arch="sdxl", transformer_link="civitai:1")
    assert not [f for f, _, _ in planned_downloads(cfg) if f == "transformer_file"]
    assert [f for f, _, _ in planned_downloads(TrainConfig(model_arch="sdxl")) if f == "transformer_file"]


# ---------------------------------------------------------------- the Civitai token


def test_the_civitai_token_is_saved_privately_and_its_status_never_shows_it(token_file, monkeypatch):
    assert ml.civitai_token_status() == {"set": False, "from": None} and ml.civitai_token() is None
    with pytest.raises(ValueError, match="API key"):
        ml.save_civitai_token("not a token!")
    ml.save_civitai_token(f"  {CTOKEN}\n")
    assert ml.civitai_token() == CTOKEN and ml.civitai_token_status() == {"set": True, "from": "saved"}
    assert CTOKEN not in json.dumps(ml.civitai_token_status())
    monkeypatch.setenv("CIVITAI_TOKEN", " envtoken_abcdefghijkl ")
    assert ml.civitai_token() == "envtoken_abcdefghijkl" and ml.civitai_token_status()["from"] == "env"
    monkeypatch.delenv("CIVITAI_TOKEN")
    assert ml.clear_civitai_token() is True and ml.clear_civitai_token() is False
    assert ml.civitai_token() is None


def test_scrub_takes_tokens_and_signatures_out(token_file):
    ml.save_civitai_token("abcdefghijklmnop_saved")
    text = ml.scrub(f"failed {CTOKEN} abcdefghijklmnop_saved X-Amz-Signature=abc {R2}/x?X-Amz-Signature=1 sha {SHA}")
    assert CTOKEN not in text and "abcdefghijklmnop_saved" not in text and "X-Amz-Signature=abc" not in text
    assert "r2.cloudflarestorage" not in text and SHA in text  # (a sha256 is not a token)


# ---------------------------------------------------------------- the download here


def source_of(server, token_file=None):
    return ml.check("civitai:9", opener=server, civitai_token_value="")


def test_ensure_local_downloads_checks_and_reuses_the_finished_copy(tmp_path, token_file):
    server = Server()
    src = source_of(server)
    seen = []
    path = ml.ensure_local(src, tmp_path / "models", progress=lambda t, f: seen.append(f), opener=server)
    assert path == tmp_path / "models" / "linked" / SHA[:12] / "My_Model_v2.safetensors"
    assert path.read_bytes() == DATA and not Path(str(path) + ".part").exists()
    assert json.loads(Path(str(path) + ".ok").read_text(encoding="utf-8"))["sha256"] == SHA
    assert seen and seen[-1] == 1.0

    def no_network(request, timeout=None):
        raise AssertionError("a finished copy needs no network")
    assert ml.ensure_local(src, tmp_path / "models", opener=no_network) == path


def test_a_download_resumes_from_the_part_and_a_fresh_address_follows_an_expired_one(tmp_path, token_file):
    server = Server(expire_once=True)
    src = source_of(server)
    target = ml.local_place(src, tmp_path)
    target.parent.mkdir(parents=True)
    Path(str(target) + ".part").write_bytes(DATA[:1000])
    ml.ensure_local(src, tmp_path, opener=server)
    assert target.read_bytes() == DATA
    ranges = [h.get("Range") for _, u, h in server.requests if "r2.cloudflarestorage" in u]
    assert ranges == ["bytes=1000-", "bytes=1000-"]  # expired once, asked again from where it was
    assert len(server.to("/api/download/models/")) >= 3  # check + first address + a fresh one


def test_a_checksum_mismatch_removes_the_part_and_keeps_nothing(tmp_path, token_file):
    server = Server(sha="ab" * 32)
    src = source_of(server)
    with pytest.raises(ValueError, match="arrived damaged"):
        ml.ensure_local(src, tmp_path, opener=server)
    target = ml.local_place(src, tmp_path)
    assert not target.exists() and not Path(str(target) + ".part").exists()


def test_a_size_the_server_disagrees_with_is_refused(tmp_path, token_file):
    server = Server()
    src = dict(source_of(server), size=len(DATA) + 5)
    with pytest.raises(ValueError, match="not the .* bytes"):
        ml.ensure_local(src, tmp_path, opener=server)


def test_two_starts_at_once_download_the_file_once(tmp_path, token_file):
    server = Server(slow=0.3)
    src = source_of(server)
    out, errors = [], []

    def go():
        try:
            out.append(ml.ensure_local(src, tmp_path, opener=server))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(out)) == 1 and out[0].read_bytes() == DATA
    assert len([r for r in server.requests if "r2.cloudflarestorage" in r[1]]) == 1


def test_a_cancel_stops_the_download_and_keeps_the_part(tmp_path, token_file):
    server = Server(data=DATA * 8)
    server.sha = hashlib.sha256(server.data).hexdigest()
    src = source_of(server)
    with pytest.raises(ValueError, match="Cancelled"):
        ml.ensure_local(src, tmp_path, cancel=lambda: True, opener=server)
    assert not ml.local_place(src, tmp_path).exists()


# ---------------------------------------------------------------- the start's pre-pass


def test_the_pre_pass_sets_the_file_on_this_runs_config_and_keeps_the_users(tmp_path, token_file, monkeypatch):
    server = Server()
    monkeypatch.setattr(ml, "OPENER", server)
    ml.save_civitai_token(CTOKEN)
    saved = {"model_arch": "sdxl", "models_dir": str(tmp_path / "models"),
             "transformer_link": f"https://civitai.com/models/555?modelVersionId=9&token={CTOKEN}"}
    cfg = TrainConfig(**saved)
    record = ml.materialize_links(cfg)
    assert cfg.transformer_link == "" and Path(cfg.transformer_file).read_bytes() == DATA
    assert saved["transformer_link"].endswith(CTOKEN)  # (the user's own settings are not touched)
    assert record["link"] == "https://civitai.com/api/download/models/9?fileId=22" and record["sha256"] == SHA
    assert record["given"] == "https://civitai.com/models/555?modelVersionId=9"
    cfg.validate_link()  # a materialized config is an ordinary one
    job = tmp_path / "job"
    ml.write_record(job, record)
    text = (job / ml.RECORD).read_text(encoding="utf-8")
    assert CTOKEN not in text and "X-Amz" not in text and SHA in text
    assert ml.materialize_links(TrainConfig()) is None


def test_the_pre_pass_refuses_a_file_of_another_family_before_downloading(tmp_path, token_file, monkeypatch):
    server = Server(base="SD 1.5")
    monkeypatch.setattr(ml, "OPENER", server)
    cfg = TrainConfig(model_arch="sdxl", transformer_link="civitai:9", models_dir=str(tmp_path))
    with pytest.raises(ValueError, match="does not train"):
        ml.materialize_links(cfg)
    assert not server.to("r2.cloudflarestorage")
    assert cfg.transformer_link == "https://civitai.com/api/download/models/9" and not cfg.transformer_file


def test_the_trainer_saves_its_runs_config_with_the_file_and_the_record(tmp_path, token_file, monkeypatch):
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    monkeypatch.setattr(ml, "OPENER", Server())
    job = tmp_path / "job"
    job.mkdir()
    cfg = TrainConfig(model_arch="sdxl", transformer_link="civitai:9", models_dir=str(tmp_path / "models"))
    fake = SimpleNamespace(status=SimpleNamespace(update=lambda **k: None), job_dir=job, stop_file=job / "STOP",
                           _stage_progress=lambda text, frac=None: None)
    Trainer._materialize_link(fake, cfg)
    saved = TrainConfig.load(job / "config.yaml")
    assert saved.transformer_link == "" and Path(saved.transformer_file).read_bytes() == DATA
    assert json.loads((job / ml.RECORD).read_text(encoding="utf-8"))["sha256"] == SHA


# ---------------------------------------------------------------- the vast.ai plan and the hosts


def checked(link="https://civitai.com/models/555?modelVersionId=9"):
    return {"kind": "civitai", "link": "https://civitai.com/api/download/models/9?fileId=22",
            "name": "My_Model_v2.safetensors", "size": len(DATA), "sha256": SHA, "version": "9", "file": "22",
            "model": "555", "base_model": "SDXL 1.0", "early_access": False}


def test_plan_send_makes_a_link_entry_and_apply_points_the_config_at_it(tmp_path):
    link = "https://civitai.com/models/555?modelVersionId=9"
    config = {"model_arch": "sdxl", "model_source": "files", "transformer_link": link, "output_dir": "D:/out"}
    plan = rulz_plan.plan_send(config, tmp_path, links={link: checked()})
    assert not plan.blockers and plan.total_bytes == 0
    (entry,) = plan.files
    assert entry["kind"] == "link" and entry["dest"] == f"models/sent/{SHA[:12]}/My_Model_v2.safetensors"
    assert entry["bytes"] == len(DATA) and entry["standard"] is None and entry["source"]["sha256"] == SHA
    out = rulz_plan.apply(plan, {})
    assert out["transformer_file"] == entry["dest"] and out["transformer_link"] == ""
    assert "transformer_link" not in rulz_plan.PATH_KEYS | rulz_plan.NOT_PATHS
    assert "transformer_link" in rulz_plan.LINK_KEYS


@pytest.mark.parametrize("links,extra,reason", [
    ({}, {}, "not checked yet"),
    (None, {}, "not checked yet"),
    ({"L": {"error": "Civitai wants you signed in"}}, {}, "signed in"),
    ({"L": checked()}, {"transformer_file": "C:/x.safetensors"}, "not both"),
    ({"L": checked()}, {"model_arch": "auto", "model_path": "x/y"}, "Pick the model family"),
])
def test_a_link_that_cannot_go_is_a_blocker(tmp_path, links, extra, reason):
    config = {"model_arch": "sdxl", "model_source": "files", "transformer_link": "L", **extra}
    if links is not None:
        links = {("https://civitai.com/api/download/models/1" if k == "L" else k): v for k, v in links.items()}
    config["transformer_link"] = "https://civitai.com/api/download/models/1"
    plan = rulz_plan.plan_send(config, tmp_path, links=links)
    assert any(reason in b["reason"] for b in plan.blockers), plan.blockers
    assert not [f for f in plan.files if f.get("kind") == "link"]


def test_a_race_row_with_a_link_is_a_blocker(tmp_path):
    link = "https://civitai.com/api/download/models/1"
    config = {"model_arch": "sdxl", "race": True, "race_configs": [{"name": "a", "transformer_link": link}, {}]}
    plan = rulz_plan.plan_send(config, tmp_path, links={link: checked()})
    assert any("race configuration cannot change the model" in b["reason"] for b in plan.blockers)


def test_check_links_asks_once_per_link_and_keeps_no_secret(monkeypatch):
    asked = []

    def fake(effective):
        asked.append(effective["transformer_link"])
        if "bad" in effective["transformer_link"]:
            raise ValueError(f"refused {CTOKEN} at {R2}/x?X-Amz-Signature=1")
        return dict(checked(), address=R2 + "/x?X-Amz-Signature=1")

    good = {"model_arch": "sdxl", "transformer_link": "civitai:1"}
    out = rulz_plan.check_links(good, check=fake)
    assert out == {"civitai:1": checked()} and asked == ["civitai:1"]  # (no address kept)
    bad = rulz_plan.check_links({"model_arch": "sdxl", "transformer_link": "civitai:2bad"}, check=fake)
    text = json.dumps(bad)
    assert "error" in bad["civitai:2bad"] and CTOKEN not in text and "X-Amz" not in text


def test_the_r2_host_is_allowed_on_both_lists_and_lookalikes_are_not():
    fetcher = agent.embedded(agent.FETCH_PROGRAM, "rulz_fetch_link_test")
    good = R2 + "/x/model.safetensors?X-Amz-Signature=1"
    assert files.host_allowed(good) and fetcher.host_allowed(good)
    for bad in ("http://civitai-delivery-worker-prod.abc.r2.cloudflarestorage.com/x",
                "https://civitai-delivery-worker-prod.abc.r2.cloudflarestorage.com.evil.com/x",
                "https://evil-civitai-delivery-worker-prod.abc.r2.cloudflarestorage.com/x",
                "https://other.abc.r2.cloudflarestorage.com/x", "https://r2.cloudflarestorage.com/x",
                "https://civitai.com/x"):
        assert not files.host_allowed(bad) and not fetcher.host_allowed(bad), bad


class ScriptedRemote:
    def __init__(self, states):
        self.states, self.calls, self.configs = list(states), [], []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        from types import SimpleNamespace

        self.calls.append(args)
        self.configs.append(config)
        return SimpleNamespace(returncode=0, stdout=json.dumps(self.states.pop(0)).encode(), stderr=b"")


def test_the_instance_gets_only_signed_addresses_for_a_link(token_file):
    remote = ScriptedRemote([{"state": "running", "done": 10}, {"state": "expired"}, {"state": "done"}])
    addresses = iter([R2 + "/x?X-Amz-Signature=A", R2 + "/x?X-Amz-Signature=B"])
    asked = []

    def signed(source):
        asked.append(source["link"])
        return next(addresses)

    dest = f"models/sent/{SHA[:12]}/My_Model_v2.safetensors"
    out = files.fetch_from_link(remote, checked(), dest, signed=signed, sleep=lambda s: None)
    assert out == {"dest": dest, "size": len(DATA), "sha256": SHA} and len(asked) == 2
    sent = [json.loads(c) for a, c in zip(remote.calls, remote.configs) if a[0] == "file-fetch"]
    assert [s["url"][-1] for s in sent] == ["A", "B"] and all(set(s) == {"url", "size", "sha256"} for s in sent)
    with pytest.raises(files.FilesError, match="no checked size"):
        files.fetch_from_link(remote, dict(checked(), sha256=""), dest, signed=signed)


def test_a_refused_signed_address_reaches_the_send_scrubbed(token_file, monkeypatch):
    def refuse(source, **kw):
        raise ml.LinkError(f"nope {CTOKEN} {R2}/x?X-Amz-Signature=1")

    monkeypatch.setattr(ml, "signed_address", refuse)
    with pytest.raises(files.FilesError) as e:
        files._link_signed(checked())
    assert CTOKEN not in e.value.message and "X-Amz" not in e.value.message and e.value.kind == "hf"


# ---------------------------------------------------------------- review fixes: retries, offline reuse, tokens, names


class Flaky:
    """Server, with the bucket's GETs answering from a script: an int is that HTTP error, "short:<n>" sends n bytes
    and ends early; once the script is used up the bucket answers as Server does."""

    def __init__(self, script, server=None):
        self.server, self.script, self.calls = server or Server(), list(script), 0

    def __call__(self, request, timeout=None):
        url = request.full_url
        if "r2.cloudflarestorage" not in url or not self.script:
            return self.server(request, timeout)
        self.calls += 1
        step = self.script.pop(0)
        if isinstance(step, int):
            raise http_error(url, step)
        start = int((request.get_header("Range") or "bytes=0-").split("=")[1].split("-")[0])
        n = int(step.split(":")[1])
        data = self.server.data
        return Resp(data[start:start + n], 206, {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"})


@pytest.fixture
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(ml, "_sleep", seen.append)
    return seen


def test_busy_and_server_faults_are_retried_with_a_backoff(tmp_path, token_file, waits):
    flaky = Flaky([429, 503, 500])
    src = source_of(flaky.server)
    path = ml.ensure_local(src, tmp_path, opener=flaky)
    assert path.read_bytes() == DATA
    assert round(sum(waits)) == 2 + 4 + 8  # min(30, 2**tries) seconds, in short steps


def test_a_download_that_keeps_moving_is_never_given_up(tmp_path, token_file, waits):
    # ten short answers in a row: more than RETRIES, but each one brought bytes, so the count starts again
    flaky = Flaky([f"short:{len(DATA) // 12}"] * 10)
    src = source_of(flaky.server)
    assert ml.ensure_local(src, tmp_path, opener=flaky).read_bytes() == DATA
    assert flaky.calls == 10 and max(waits) <= 2  # never past the first back-off step


def test_a_fault_without_progress_gives_up_after_the_retries(tmp_path, token_file, waits):
    flaky = Flaky([503] * 50)
    src = source_of(flaky.server)
    with pytest.raises(ValueError, match=r"kept failing \(HTTP 503\)"):
        ml.ensure_local(src, tmp_path, opener=flaky)
    assert flaky.calls == ml.RETRIES + 1
    with pytest.raises(ValueError, match=r"refused \(HTTP 404\)"):  # anything else is refused at once
        ml.ensure_local(src, tmp_path, opener=Flaky([404]))


def test_a_cancel_ends_the_back_off_wait(tmp_path, token_file, waits):
    flaky = Flaky([503] * 5)
    src = source_of(flaky.server)
    with pytest.raises(ValueError, match="Cancelled"):
        ml.ensure_local(src, tmp_path, opener=flaky, cancel=lambda: len(waits) >= 1)
    assert len(waits) == 1


def test_a_whole_part_needs_no_signed_address(tmp_path, token_file):
    server = Server()
    src = source_of(server)
    target = ml.local_place(src, tmp_path)
    target.parent.mkdir(parents=True)
    Path(str(target) + ".part").write_bytes(DATA)
    asked = len(server.to("/api/download/models/"))

    def no_network(request, timeout=None):
        raise AssertionError("a whole .part only needs its checksum")
    assert ml.ensure_local(src, tmp_path, opener=no_network).read_bytes() == DATA
    assert len(server.to("/api/download/models/")) == asked


def test_a_pinned_link_with_its_file_here_starts_without_the_network(tmp_path, token_file, monkeypatch):
    monkeypatch.setattr(ml, "OPENER", Server())
    models = tmp_path / "models"
    link = "https://civitai.com/models/555?modelVersionId=9"
    first = ml.materialize_links(TrainConfig(model_arch="sdxl", transformer_link=link, models_dir=str(models)))
    text = (models / "linked" / ml.LINKS).read_text(encoding="utf-8")
    assert SHA in text and "X-Amz" not in text and CTOKEN not in text

    def no_network(request, timeout=None):
        raise AssertionError("a pinned link whose file is here needs no network")
    monkeypatch.setattr(ml, "OPENER", no_network)
    for again in (link, "civitai:9?fileId=22", "https://civitai.com/api/download/models/9?fileId=22"):
        cfg = TrainConfig(model_arch="sdxl", transformer_link=again, models_dir=str(models))
        record = ml.materialize_links(cfg)
        assert cfg.transformer_file == first["file"] and record["sha256"] == SHA and record["link"] == first["link"]
    # the family rules still hold offline
    with pytest.raises(ValueError):
        ml.materialize_links(TrainConfig(model_arch="flux2_klein_4b", transformer_link=link, models_dir=str(models)))
    # the file gone or incomplete: asked again (here: the network, which this opener refuses)
    Path(first["file"]).write_bytes(DATA[:10])
    with pytest.raises(AssertionError, match="needs no network"):
        ml.materialize_links(TrainConfig(model_arch="sdxl", transformer_link=link, models_dir=str(models)))


def test_an_unpinned_link_is_checked_every_time(tmp_path, token_file, monkeypatch):
    server = Server()
    monkeypatch.setattr(ml, "OPENER", server)
    models = tmp_path / "models"
    for _ in range(2):
        ml.materialize_links(TrainConfig(model_arch="sdxl", transformer_link="https://civitai.com/models/555",
                                         models_dir=str(models)))
    assert len(server.to("/api/v1/models/555")) == 2  # "the latest" may have changed
    assert ml.pinned_key("https://civitai.com/models/555") is None
    assert ml.pinned_key("https://huggingface.co/me/m/resolve/main/m.safetensors") is None
    assert ml.pinned_key(f"https://huggingface.co/me/m/resolve/{COMMIT}/m.safetensors")


@pytest.mark.parametrize("bad", ["abc\r\nX-Evil: 1" + CTOKEN, "ab cd" + CTOKEN, CTOKEN + "\x00"])
def test_a_token_with_control_characters_is_refused_without_showing_it(bad):
    with pytest.raises(ml.LinkError) as e:
        ml._auth("https://civitai.com/api/v1/models/1", "civitai", bad)
    assert CTOKEN not in str(e.value) and "token" in str(e.value)


def test_the_pre_pass_scrubs_any_value_error(tmp_path, token_file, monkeypatch):
    monkeypatch.setenv("CIVITAI_TOKEN", CTOKEN)

    def leaky(cfg, *, opener=None):
        raise ValueError(f"Invalid header value b'Bearer {CTOKEN}'")
    monkeypatch.setattr(ml, "check_for_config", leaky)
    with pytest.raises(ml.LinkError) as e:
        ml.materialize_links(TrainConfig(model_arch="sdxl", transformer_link="civitai:9", models_dir=str(tmp_path)))
    assert CTOKEN not in str(e.value)


@pytest.mark.parametrize("name,want", [
    ("CON.safetensors", "model_CON.safetensors"),
    ("nul.fp16.safetensors", "model_nul.fp16.safetensors"),
    ("Com1.safetensors", "model_Com1.safetensors"),
    ("lpt9.safetensors", "model_lpt9.safetensors"),
    ("console.safetensors", "console.safetensors"),
    ("com10.safetensors", "com10.safetensors"),
])
def test_windows_device_names_get_a_prefix(name, want):
    assert ml._clean_name(name) == want


def test_a_civitai_vae_beside_a_ckpt_is_not_taken_for_the_model(token_file):
    files_ = [{"id": 1, "name": "model.ckpt", "type": "Model", "primary": True, "sizeKB": 1,
               "hashes": {"SHA256": "1" * 64}},
              {"id": 2, "name": "vae.safetensors", "type": "VAE", "sizeKB": 1, "hashes": {"SHA256": "2" * 64}}]
    with pytest.raises(ValueError, match="not the model itself .*VAE"):
        ml.check("civitai:9", opener=Server(files=files_), civitai_token_value="")
    with pytest.raises(ValueError, match="not the model itself"):  # by its fileId too
        ml.check("civitai:9?fileId=2", opener=Server(files=files_), civitai_token_value="")
    pruned = files_ + [{"id": 3, "name": "pruned.safetensors", "type": "Pruned Model", "sizeKB": len(DATA) / 1024,
                        "hashes": {"SHA256": SHA}}]
    assert ml.check("civitai:9", opener=Server(files=pruned), civitai_token_value="")["file"] == "3"
