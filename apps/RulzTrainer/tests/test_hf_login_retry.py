"""An expired Hugging Face login is refused (401) even for a public repo: the downloads try once more without it. A real
gate keeps its licence message, a private repo keeps using a login that works, and offline stays as it was.

The Hub is a fake with the library's own rules as seen with huggingface_hub 2.8.0 against a local server: a refused
login raises its 401 only when nothing of the repo is on disk; a folder (or a cached snapshot) with files in it is handed
back as it is, with no error."""
import ast
import io
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from types import ModuleType, SimpleNamespace

import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from rulztrainer import downloads as D

ROOT = Path(__file__).resolve().parents[1]
ALL_FILES = ("config.json", "strangers.json", "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json",
             "tokenizer_2/tokenizer_config.json", "tokenizer_config.json", "processor/tokenizer_config.json",
             "tokenizer/spiece.model", "t5_tokenizer/tokenizer.json", "unet/diffusion_pytorch_model.safetensors",
             "ostris_mgit_preview.safetensors")


def _answer(status: int) -> SimpleNamespace:
    return SimpleNamespace(status_code=status, headers={}, request=None)


class Hub:
    """huggingface_hub's download functions for one repo: "public", "gated" or "private"; the login (HF_TOKEN) is
    "expired", "valid", "no access" (valid, but its account has not accepted the licence) or None (not logged in)."""

    def __init__(self, monkeypatch, tmp_path, repo="public", login="expired"):
        self.repo, self.login, self.cache = repo, login, tmp_path / "hub-cache"
        self.offline = False
        self.calls = []  # (function, repo, token passed)
        if login:
            monkeypatch.setenv("HF_TOKEN", "hf_oauth_made_up")
        hub = self

        class Api:
            def __init__(self, *a, token=None, **kw):
                self.token = token

            def repo_info(self, repo_id, *, revision=None, repo_type=None, timeout=None, token=None, **kw):
                hub.check("repo_info", repo_id, token if token is not None else self.token)

            def list_repo_files(self, repo_id, *, token=None, **kw):
                hub.check("list_repo_files", repo_id, token)
                return ["unet/diffusion_pytorch_model.safetensors", "tokenizer/tokenizer_config.json"]

        monkeypatch.setattr(huggingface_hub, "HfApi", Api)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", self.snapshot)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", self.file)

    def check(self, what, repo_id, token, files=False):
        self.calls.append((what, repo_id, token))
        if self.offline:
            raise ConnectionError("offline")
        login = self.login if token is None else token or None
        if login == "expired":  # (whatever the repo is: the Hub does not get as far as looking)
            raise RepositoryNotFoundError("401 Client Error. Repository Not Found", response=_answer(401))
        if self.repo == "gated" and files and login != "valid":
            raise GatedRepoError("Access to the model is restricted", response=_answer(403 if login else 401))
        if self.repo == "private" and login != "valid":
            raise RepositoryNotFoundError("Repository Not Found", response=_answer(404 if login else 401))

    def snapshot(self, repo_id, *, local_dir=None, allow_patterns=None, local_files_only=False, token=None, **kw):
        dest = Path(local_dir) if local_dir else self.cache / repo_id.replace("/", "--")
        there = dest.is_dir() and any(dest.iterdir())
        if local_files_only:
            if there:
                return str(dest)
            raise FileNotFoundError("not cached")
        try:
            self.check("snapshot", repo_id, token)
        except (HfHubHTTPError, ConnectionError):
            if there:
                return str(dest)  # the hub's own rule: what is on disk, and no error
            raise
        self.check("files", repo_id, token, files=True)
        named = [p for p in allow_patterns or () if "*" not in p]
        self.write(dest, (*ALL_FILES, *named))
        return str(dest)

    def file(self, repo_id, filename, *, local_dir=None, local_files_only=False, token=None, **kw):
        dest = Path(local_dir) if local_dir else self.cache / repo_id.replace("/", "--")
        path = dest / filename
        if not local_files_only:
            self.check("file", repo_id, token, files=True)
            self.write(dest, (filename,))
        if not path.is_file():
            raise FileNotFoundError("not cached")
        return str(path)

    def write(self, dest, names):
        for name in names:
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_text("[]" if name == "strangers.json" else "{}", encoding="utf-8")


def _entry_points():
    """(name, call(models_dir)) of every place that downloads from the Hub."""
    from rulztrainer import isolation
    from rulztrainer.anima import loading as anima
    from rulztrainer.config import TrainConfig
    from rulztrainer.flux2 import loading as flux2
    from rulztrainer.flux2 import single_file as flux2_sf
    from rulztrainer.flux3 import loading as flux3
    from rulztrainer.h3 import loading as h3
    from rulztrainer.h3 import single_file as h3_sf
    from rulztrainer.h3image import loading as h3image
    from rulztrainer.ideogram4 import loading as ideogram4
    from rulztrainer.krea2 import single_file as krea2_sf
    from rulztrainer.ltx2 import loading25 as ltx25
    from rulztrainer.mgit import loading as mgit
    from rulztrainer.moss import loading as moss
    from rulztrainer.moss import single_file as moss_sf
    from rulztrainer.pan2 import loading as pan2
    from rulztrainer.ph3 import loading as ph3
    from rulztrainer.qwen21 import single_file as qwen21_sf
    from rulztrainer.sdxl import loading as sdxl
    from rulztrainer.wan22 import loading as wan22
    from rulztrainer.zimage import loading as zimage

    out = [(m.__name__.split(".", 1)[1], lambda d, m=m: m.resolve_model_dir("org/model", d))
           for m in (anima, flux2, flux3, h3, h3image, ideogram4, ltx25, mgit, moss, pan2, ph3, sdxl, wan22, zimage)]
    out += [(m.__name__.split(".", 1)[1] + " tokenizer", lambda d, m=m: m.resolve_tokenizer("", d))
            for m in (flux2_sf, h3_sf, krea2_sf, moss_sf, pan2, ph3, qwen21_sf, zimage)]
    return out + [
        ("a file", lambda d: D.ensure_hf_file("org/model", "weights.safetensors", "the weights")),
        ("a snapshot", lambda d: D.ensure_hf_snapshot("org/model", "the model")),
        ("anima 2.9b", lambda d: anima.resolve_model_dir("Gazingstars123/Anima-2.9B", d)),
        ("anima tokenizers", lambda d: anima.resolve_helper_dir("", d)),
        ("isolation strangers", lambda d: isolation.strangers(d)),
        ("sdxl tokenizers", lambda d: sdxl.resolve_tokenizers_dir(TrainConfig(models_dir=d))),
        ("wan22 a14b", lambda d: wan22.resolve_model_dir_14b("org/model", d)),
        ("wan22 tokenizer", lambda d: wan22.resolve_tokenizer("", d)),
    ]


ENTRY = _entry_points()


@pytest.fixture(autouse=True)
def _say_it_again(monkeypatch):
    monkeypatch.setattr(D, "_login_noted", False, raising=False)  # (said once per process)


@pytest.mark.parametrize("call", [c for _, c in ENTRY], ids=[n for n, _ in ENTRY])
def test_a_public_repo_downloads_with_an_expired_login(tmp_path, monkeypatch, call):
    hub = Hub(monkeypatch, tmp_path)
    call(str(tmp_path / "models"))
    got = [token for what, _, token in hub.calls if what == "files" or what == "file" and token is not None]
    assert got and not any(got)


@pytest.mark.parametrize("call", [c for _, c in ENTRY], ids=[n for n, _ in ENTRY])
def test_without_a_login_nothing_is_asked_twice(tmp_path, monkeypatch, call):
    hub = Hub(monkeypatch, tmp_path, login=None)
    call(str(tmp_path / "models"))
    assert hub.calls and all(token is None for *_, token in hub.calls)
    assert "repo_info" not in {c[0] for c in hub.calls}


def test_the_refused_login_is_said_once(tmp_path, monkeypatch, caplog):
    Hub(monkeypatch, tmp_path)
    caplog.set_level("INFO", logger="rulztrainer")
    D.ensure_hf_file("org/one", "a.safetensors", "one")
    D.ensure_hf_file("org/two", "b.safetensors", "two")
    said = [r.message for r in caplog.records if "login" in r.message]
    assert len(said) == 1 and "hf auth login" in said[0] and "org/one" in said[0]


def test_an_interrupted_download_goes_on_with_an_expired_login(tmp_path, monkeypatch):
    """The hub hands a folder with files in it back as it is when the login is refused, so the run would go on with half
    a model: the login is asked for first."""
    from rulztrainer.moss import loading as moss

    hub = Hub(monkeypatch, tmp_path)
    half = tmp_path / "models" / "org__model"
    (half / "transformer").mkdir(parents=True)
    (half / "transformer" / "config.json").write_text("{}", encoding="utf-8")
    moss.resolve_model_dir("org/model", str(tmp_path / "models"))
    assert (half / "tokenizer" / "tokenizer_config.json").is_file()
    assert ("files", "org/model", False) in hub.calls


def test_a_second_file_of_a_cached_repo_downloads_with_an_expired_login(tmp_path, monkeypatch):
    hub = Hub(monkeypatch, tmp_path)
    hub.write(hub.cache / "org--model", ("one.safetensors",))
    assert D.ensure_hf_file("org/model", "two.safetensors", "two").is_file()


def test_a_private_repo_uses_a_login_that_works(tmp_path, monkeypatch):
    hub = Hub(monkeypatch, tmp_path, repo="private", login="valid")
    D.ensure_hf_snapshot("me/mine", "mine")
    assert ("files", "me/mine", None) in hub.calls and all(token is None for *_, token in hub.calls)


@pytest.mark.parametrize("login", ["no access", None])
def test_a_real_gate_keeps_its_licence_message(tmp_path, monkeypatch, login):
    from rulztrainer.config import TrainConfig
    from rulztrainer import comfy_files as CF
    from rulztrainer.flux3 import loading as flux3

    hub = Hub(monkeypatch, tmp_path, repo="gated", login=login)
    with pytest.raises(PermissionError, match="accept the license"):
        flux3.resolve_model_dir("black-forest-labs/flux-3-image-klein-base", str(tmp_path / "models"))
    with pytest.raises(PermissionError, match="accept the license"):
        CF.resolve_downloads(TrainConfig(model_path="black-forest-labs/flux-3-image-klein-base"))
    with pytest.raises(GatedRepoError):  # (a family without a licence message of its own: the hub's)
        D.ensure_hf_snapshot("org/gated", "x")
    assert all(token is None for *_, token in hub.calls)  # never tried without the login


@pytest.mark.parametrize("repo, words", [("gated", "accept its licence on https://huggingface.co/black-forest-labs/"),
                                         ("private", "private")])
def test_an_expired_login_that_is_needed_is_named(tmp_path, monkeypatch, repo, words):
    from rulztrainer import comfy_files as CF
    from rulztrainer.config import TrainConfig
    from rulztrainer.flux3 import loading as flux3

    Hub(monkeypatch, tmp_path, repo=repo)
    with pytest.raises(PermissionError) as e:
        flux3.resolve_model_dir("black-forest-labs/flux-3-image-klein-base", str(tmp_path / "models"))
    text = str(e.value)
    assert "refused the saved login" in text and "hf auth login" in text and words in text
    with pytest.raises(PermissionError, match="refused the saved login"):
        CF.resolve_downloads(TrainConfig(model_path="black-forest-labs/flux-3-image-klein-base"))
    with pytest.raises(PermissionError, match="refused the saved login"):  # a family without a licence message too
        D.ensure_hf_snapshot("krea/Krea-2-Raw", "x")


def test_a_public_repo_is_never_called_gated_for_an_expired_login(tmp_path, monkeypatch):
    """What the finding saw: "Comfy-Org/SenseNova-U1 is gated ... accept the license" for a repo that has none."""
    from rulztrainer import comfy_files as CF
    from rulztrainer.config import TrainConfig

    Hub(monkeypatch, tmp_path)
    cfg = CF.resolve_downloads(TrainConfig(model_path="black-forest-labs/flux-3-image-klein-base"))
    assert cfg is not None


def test_offline_stays_as_it_was(tmp_path, monkeypatch):
    from rulztrainer.moss import loading as moss

    hub = Hub(monkeypatch, tmp_path)
    hub.offline = True
    hub.write(hub.cache / "org--model", ("weights.safetensors",))
    assert D.ensure_hf_file("org/model", "weights.safetensors", "w").is_file()  # cached: the Hub is not asked
    assert hub.calls == []
    with pytest.raises(ConnectionError):
        moss.resolve_model_dir("org/other", str(tmp_path / "models"))
    assert all(token is None for *_, token in hub.calls)


def test_other_errors_are_not_tried_again():
    tries = []

    def fails(repo, token=None):
        tries.append(token)
        raise HfHubHTTPError("503", response=_answer(503))

    with pytest.raises(HfHubHTTPError):
        D.with_login_retry("org/model", fails, "org/model")
    assert tries == [None]


def test_a_login_error_inside_another_error_counts(monkeypatch):
    """transformers wraps the hub's 401 in an OSError of its own; newer hubs wrap it in IncompleteSnapshotError."""
    monkeypatch.setenv("HF_TOKEN", "hf_oauth_made_up")
    tries = []

    def loads(repo, token=None):
        tries.append(token)
        if token is not False:
            try:
                raise RepositoryNotFoundError("401", response=_answer(401))
            except RepositoryNotFoundError as e:
                raise OSError("not a valid model identifier") from e
        return "model"

    assert D.with_login_retry("org/model", loads, "org/model") == "model" and tries == [None, False]


def test_the_sam3_loaders_go_through_the_retry(tmp_path, monkeypatch):
    from rulztrainer import bodysim

    Hub(monkeypatch, tmp_path)
    tries = []

    def load(kind):
        def from_pretrained(model_id, token=None, **kw):
            tries.append((kind, token))
            if token is not False:
                raise OSError("not a valid model") from RepositoryNotFoundError("401", response=_answer(401))
            import torch

            return torch.nn.Linear(1, 1)
        return SimpleNamespace(from_pretrained=from_pretrained)

    fake = ModuleType("transformers")
    fake.Sam3Processor, fake.Sam3Model = load("processor"), load("model")
    monkeypatch.setitem(sys.modules, "transformers", fake)
    bodysim.SilhouetteScorer("someone/sam3-mirror", device="cpu")
    assert tries == [("processor", None), ("processor", False), ("model", None), ("model", False)]


def test_no_download_goes_round_the_helper():
    """Every Hub download is made by downloads.hf_snapshot / hf_file; other code may only look at the local cache."""
    loose = []
    for path in sorted((ROOT / "rulztrainer").rglob("*.py")):
        if path.name == "downloads.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in ("snapshot_download", "hf_hub_download"):
                continue
            local = any(k.arg == "local_files_only" and getattr(k.value, "value", None) is True for k in node.keywords)
            if not local:
                loose.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert loose == []


# ---------------------------------------------------------------- the links (hf_zip datasets, model links)

SHA, COMMIT = "ab" * 32, "c" * 40
CDN = "https://cdn-lfs-us-1.hf.co/repos/x/file?sig=1"


def _opener(asked, public=True):
    def opener(request, timeout=30):
        login = bool(request.get_header("Authorization"))
        asked.append(login)
        headers = Message()
        code = 401
        if public and not login:
            code = 302
            for name, value in (("Location", CDN), ("X-Linked-ETag", f'"{SHA}"'), ("X-Linked-Size", "12"),
                                ("X-Repo-Commit", COMMIT)):
                headers[name] = value
        raise urllib.error.HTTPError(request.full_url, code, "", headers, io.BytesIO(b""))
    return opener


def _links():
    from rulztrainer import hfzip, modellink

    sys.path.insert(0, str(ROOT / "scripts" / "vast"))
    import rulz_files

    info = {"repo_type": "dataset", "repo_id": "org/pics", "revision": "main", "path": "a.zip"}
    model = {"repo_id": "org/model", "revision": "main", "path": "a.safetensors"}
    return [("dataset zip", lambda op: hfzip.check_remote(info, "hf_old", opener=op)["address"]),
            ("model link", lambda op: modellink._hf_head(model, "hf_old", op)["address"]),
            ("vast zip", lambda op: rulz_files.repo_signed_address("dataset", "org/pics", COMMIT, "a.zip", "hf_old",
                                                                   opener=op, sha256=SHA))]


@pytest.mark.parametrize("link", [c for _, c in _links()], ids=[n for n, _ in _links()])
def test_a_public_link_works_with_an_expired_login(link):
    asked = []
    assert link(_opener(asked)) == CDN
    assert asked == [True, False]


@pytest.mark.parametrize("link", [c for _, c in _links()], ids=[n for n, _ in _links()])
def test_a_private_link_says_the_login_was_refused(link):
    asked = []
    with pytest.raises(Exception, match="saved login") as e:
        link(_opener(asked, public=False))
    assert asked == [True, False] and "hf_old" not in str(e.value)
