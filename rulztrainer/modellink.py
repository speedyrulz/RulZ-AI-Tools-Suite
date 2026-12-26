"""A base model (the diffusion-model file, SDXL's all-in-one checkpoint) given as a Civitai or Hugging Face link
instead of a local file: `transformer_link` in the config (model_source files only, never together with
transformer_file).

- `parse_link(text)` reads the link (no network); `normalize_link(text)` is its one spelling to keep (a pasted
  `token=` is dropped, never kept).
- `check(link)` asks Hugging Face or Civitai (on this PC, with the tokens) and returns the pinned source:
  {"kind": "hf" | "civitai", "link": <pinned link>, "name", "size", "sha256", ...}. Hugging Face is pinned to the
  commit (X-Repo-Commit), Civitai to the version and file id.
- `signed_address(source)` gives the short-lived signed download address (Hugging Face's CDN, Civitai's Cloudflare R2
  bucket), asked for WITHOUT following the redirect: the token stays on this PC, only the address goes anywhere (the
  vast.ai Send flow hands it to the instance's `file-fetch`).
- `ensure_local(source, models_dir)` downloads into `<models_dir>/linked/<sha256[:12]>/<name>` (resumable, size and
  sha256 checked, a lock across processes) and reuses a finished copy without the network.
- `materialize_links(cfg)` is the pre-pass every start runs (Trainer._run): the link becomes the local file of this
  run's in-memory config.

Tokens: Hugging Face = HF_TOKEN, else huggingface_hub's saved login (hfzip.hf_token); Civitai = CIVITAI_TOKEN, else the
token saved here (`~/.rulztrainer/civitai_token.json`, owner-only: save_civitai_token). A token is sent only to its own
host over https (huggingface.co / civitai.com exactly), never across a redirect (no request here follows one), never in
an address, and never written into a config, send, log or error text.

Measured (2026-12-09): `GET https://civitai.com/api/download/models/<v>` answers 307 to
`civitai-delivery-worker-prod.<hex>.r2.cloudflarestorage.com` (S3-style presigned, X-Amz-Expires); a ranged GET there
works (206), a HEAD is refused (403): the signature is for GET only, so the size comes from Civitai's metadata.

Standard library at import time."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import hfzip

HF = "https://huggingface.co"
CIVITAI = "https://civitai.com"
CIVITAI_HOSTS = ("civitai.com", "www.civitai.com", "civitai.green", "www.civitai.green")
TOKEN_FILE = Path.home() / ".rulztrainer" / "civitai_token.json"  # tests point this elsewhere
LINKED = "linked"  # <models_dir>/linked/<sha256[:12]>/<name>
TIMEOUT = 60.0
BLOCK = 1024 * 1024
DISK_MARGIN = 256 * 1024 * 1024
MODEL_ENDING = ".safetensors"
# Civitai's download bucket (Cloudflare R2): the only host a Civitai signed address may name
R2_HOST = re.compile(r"civitai-delivery-worker-[a-z0-9-]+\.[a-z0-9]+\.r2\.cloudflarestorage\.com")
USER_AGENT = "RulzTrainer-modellink"  # Civitai's API refuses urllib's own User-Agent (403)
_SELECT = ("type", "format", "size", "fp")  # Civitai's file selectors in a download link (besides fileId)
_MODEL_TYPES = ("model", "pruned model")  # Civitai file types that are the model (not a VAE, config, data...)
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
LINKS = "links.json"  # <models_dir>/linked/links.json: pinned link -> the checked source of a finished download
RETRIES = 6  # failed tries in a row without a byte arriving before a download gives up
_sleep = time.sleep  # tests replace it
_lock = threading.Lock()
_held: dict[str, threading.Lock] = {}


class LinkError(ValueError):
    """A link that cannot be used; the message is safe to show (no token, no address)."""


def _opener_default(request, timeout=TIMEOUT):
    """urlopen that does not follow redirects (a 3xx comes back as HTTPError): no token crosses a redirect."""
    return hfzip._opener_default(request, timeout=timeout)


OPENER = _opener_default  # tests replace it: OPENER(request, timeout=...) -> response, or raises HTTPError


# ---------------------------------------------------------------- text that is safe to show

def scrub(text) -> str:
    """text without anything shaped like a token or an address (hfzip.scrub), a Civitai token (32 hex digits), a
    signed address's X-Amz-* parts, and the saved or set Civitai token itself."""
    text = str(text)
    for secret in _known_tokens():
        text = text.replace(secret, "<token>")
    text = re.sub(r"(?i)x-amz-[a-z]+=[^&\s]*", "<signature>", text)
    text = re.sub(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{32}(?![0-9A-Fa-f])", "<token>", text)
    return hfzip.scrub(text)


def _known_tokens() -> list[str]:
    out = []
    try:
        token = civitai_token()
    except Exception:  # noqa: BLE001
        token = None
    if token and len(token) >= 8:
        out.append(token)
    hf = (os.environ.get("HF_TOKEN") or "").strip()
    if len(hf) >= 8:
        out.append(hf)
    return out


# ---------------------------------------------------------------- Civitai token (this PC only)

def civitai_token() -> str | None:
    """CIVITAI_TOKEN, else the token saved on this PC, else None. Read it where it is used; keep it nowhere."""
    token = (os.environ.get("CIVITAI_TOKEN") or "").strip()
    if token:
        return token
    value = hfzip._read(TOKEN_FILE).get("token")
    return value.strip() if isinstance(value, str) and value.strip() else None


def save_civitai_token(token: str) -> None:
    """Save the Civitai token on this PC (owner-only file). ValueError for an empty or malformed one (letters,
    digits, - and _ only, 16 to 128 of them)."""
    token = (token or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", token):
        raise ValueError("That does not look like a Civitai API key (make one under Account settings > API keys on "
                         "civitai.com).")
    hfzip._write(TOKEN_FILE, {"version": 1, "token": token}, private=True)


def clear_civitai_token() -> bool:
    """Forget the saved Civitai token (CIVITAI_TOKEN in the environment is not touched). Whether one was saved."""
    try:
        TOKEN_FILE.unlink()
        return True
    except FileNotFoundError:
        return False


def civitai_token_status() -> dict:
    """{"set": bool, "from": "env" | "saved" | None}: where the Civitai token comes from (never its value)."""
    if (os.environ.get("CIVITAI_TOKEN") or "").strip():
        return {"set": True, "from": "env"}
    value = hfzip._read(TOKEN_FILE).get("token")
    if isinstance(value, str) and value.strip():
        return {"set": True, "from": "saved"}
    return {"set": False, "from": None}


def hf_token() -> str | None:
    return hfzip.hf_token()


def _auth(url: str, kind: str, token: str | None) -> dict:
    """The headers of a request: the User-Agent, and the Authorization header only to exactly huggingface.co (kind
    hf) or civitai.com (kind civitai) over https, never anywhere else. LinkError (without the token) for a token
    with spaces or control characters: http.client would put such a header value into its own error text."""
    if not token:
        return {"User-Agent": USER_AGENT}
    if not re.fullmatch(r"[!-~]+", token):
        raise LinkError(f"The {'Civitai' if kind == 'civitai' else 'Hugging Face'} token has spaces or control "
                        "characters in it, so it cannot be right: set it again.")
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    want = {"hf": "huggingface.co", "civitai": "civitai.com"}.get(kind)
    if parts.scheme != "https" or host != want or parts.username or parts.password or parts.port not in (None, 443):
        return {"User-Agent": USER_AGENT}
    return {"User-Agent": USER_AGENT, "Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- links

_HF_HTTP = re.compile(r"^https?://(?:www\.)?huggingface\.co/((?:datasets|spaces)/)?([^/?#]+)/([^/?#]+)"
                      r"/(?:resolve|blob)/(.+)$")
_HF_SHORT = re.compile(r"^hf://((?:datasets|spaces)/)?([^/?#]+)/([^/?#]+)/(.+)$")
_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _query(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(the link without query and fragment, its query pairs without token=)."""
    text = text.split("#", 1)[0]
    base, _, query = text.partition("?")
    pairs = [(k, v) for k, v in urllib.parse.parse_qsl(query, keep_blank_values=True) if k.lower() != "token"]
    return base, pairs


def parse_link(text: str) -> dict:
    """What a link names, without the network:
    Hugging Face {"kind": "hf", "repo_id", "revision", "path"}: https://huggingface.co/<owner>/<repo>/resolve|blob/
    <rev>/<path>.safetensors (an optional ?download=true), hf://<owner>/<repo>[@rev]/<path> (revision main); model
    repositories only.
    Civitai {"kind": "civitai", "model": id | None, "version": id | None, "file": id | None, "select": {...}}:
    https://civitai.com/models/<id>[/<slug>][?modelVersionId=<v>] (no version: the model's latest),
    https://civitai.com/api/download/models/<v>[?fileId=<f>], civitai:<v>; civitai.green and www. too.
    A pasted token= is dropped. LinkError (a ValueError) with what to paste otherwise."""
    raw = (text or "").strip()
    if not raw:
        raise LinkError("Paste a Civitai or Hugging Face link to the model's .safetensors file.")
    base, pairs = _query(raw)
    low = base.lower()
    if low.startswith("civitai:"):
        version = base[len("civitai:"):].strip().strip("/")
        if not version.isdecimal():
            raise LinkError("A civitai: link needs the model version's number (civitai:123456).")
        return _civitai(None, version, pairs)
    if low.startswith(("hf://", "http://", "https://")):
        parts = urllib.parse.urlsplit(base)
        host = (parts.hostname or "").lower()
        if host in CIVITAI_HOSTS:
            path = parts.path.rstrip("/")
            m = re.fullmatch(r"/api/download/models/(\d+)", path)
            if m:
                return _civitai(None, m.group(1), pairs)
            m = re.fullmatch(r"/models/(\d+)(?:/[^/]*)?", path)
            if m:
                version = dict(pairs).get("modelVersionId", "")
                if version and not version.isdecimal():
                    raise LinkError("The Civitai link's modelVersionId is not a number.")
                extra = [k for k, _ in pairs if k != "modelVersionId"]
                if extra:
                    raise LinkError("The Civitai link has extra parts after the model: paste the model page's link.")
                return {"kind": "civitai", "model": m.group(1), "version": version or None, "file": None,
                        "select": {}}
            raise LinkError("Not a Civitai model link. Use the model page's link (civitai.com/models/<id>?"
                            "modelVersionId=<version>) or its download link (civitai.com/api/download/models/"
                            "<version>).")
        if low.startswith("hf://") or host in ("huggingface.co", "www.huggingface.co"):
            return _hf(base, pairs)
    raise LinkError("Not a Civitai or Hugging Face link: paste the model page's address (https://civitai.com/models/"
                    "...) or the file's Hugging Face link (https://huggingface.co/<owner>/<repo>/resolve/main/"
                    "<file>.safetensors).")


def _civitai(model, version, pairs) -> dict:
    query = dict(pairs)
    bad = [k for k in query if k not in ("fileId",) + _SELECT]
    if bad:
        raise LinkError("The Civitai download link has extra parts: paste the model page's link instead.")
    file_id = query.get("fileId") or None
    if file_id is not None and not file_id.isdecimal():
        raise LinkError("The Civitai link's fileId is not a number.")
    select = {k: query[k] for k in _SELECT if query.get(k)}
    return {"kind": "civitai", "model": model, "version": version, "file": file_id, "select": select}


def _hf(base: str, pairs) -> dict:
    if any(k != "download" for k, _ in pairs):
        raise LinkError("That Hugging Face link has extra parts after the file name: paste the file's own link.")
    m = _HF_HTTP.match(base)
    if m:
        kind, owner, repo, rest = m.groups()
        rest = urllib.parse.unquote(rest)
        if rest.startswith("refs/pr/") or rest.startswith("refs/convert/"):
            bits = rest.split("/")
            revision, path = "/".join(bits[:3]), "/".join(bits[3:])
        else:
            revision, _, path = rest.partition("/")
    else:
        m = _HF_SHORT.match(base)
        if not m:
            raise LinkError("Not a Hugging Face file link. Use https://huggingface.co/<owner>/<repo>/resolve/main/"
                            "<file>.safetensors (or the file's blob link, or hf://<owner>/<repo>/<file>.safetensors).")
        kind, owner, repo, rest = m.groups()
        revision, path = "main", urllib.parse.unquote(rest)
        if "@" in repo:
            repo, _, revision = repo.partition("@")
    if kind:
        raise LinkError("That link is a Hugging Face dataset or Space: a base model comes from a model repository.")
    if not (_PART.match(owner) and _PART.match(repo)):
        raise LinkError("The Hugging Face link's repository name looks wrong.")
    if not revision or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", revision) or ".." in revision:
        raise LinkError("The Hugging Face link's revision (branch, tag or commit) looks wrong.")
    bits = path.split("/")
    if not path or any(p in ("", ".", "..") for p in bits) or "\\" in path or "\0" in path:
        raise LinkError("The Hugging Face link does not name a file in the repository.")
    if not path.lower().endswith(MODEL_ENDING):
        raise LinkError("The link must point to a .safetensors file.")
    return {"kind": "hf", "repo_id": f"{owner}/{repo}", "revision": revision, "path": path}


def link_of(info: dict) -> str:
    """The one spelling of a parsed link (no token, civitai.green as civitai.com)."""
    if info["kind"] == "hf":
        return hfzip.resolve_url("model", info["repo_id"], info["revision"], info["path"])
    if info.get("version") and not info.get("model"):
        query = ([("fileId", info["file"])] if info.get("file") else []) + sorted((info.get("select") or {}).items())
        return f"{CIVITAI}/api/download/models/{info['version']}" + (
            "?" + urllib.parse.urlencode(query) if query else "")
    return f"{CIVITAI}/models/{info['model']}" + (f"?modelVersionId={info['version']}" if info.get("version") else "")


def normalize_link(text: str) -> str:
    """The link as it should be kept in a config: its one spelling, a pasted token= dropped. LinkError for a link
    parse_link refuses."""
    return link_of(parse_link(text))


def strip_token(text: str) -> str:
    """text with any token= query part removed (a link parse_link refuses is returned otherwise as it was): what is
    kept of whatever was typed. Never raises."""
    raw = str(text or "")
    try:
        return normalize_link(raw)
    except ValueError:
        pass
    if "?" not in raw:
        return raw.strip()
    base, _, rest = raw.strip().partition("?")
    query, hash_, frag = rest.partition("#")
    kept = [p for p in query.split("&") if p and not p.lower().startswith("token=")]
    return base + ("?" + "&".join(kept) if kept else "") + (hash_ + frag if hash_ else "")


# ---------------------------------------------------------------- asking Hugging Face and Civitai

def _clean_name(name: str) -> str:
    """A basename safe here and on the instance (rulz_files.clean_name's rule: letters, digits and . _ + -, no
    leading dot, at most 120 characters), still ending in .safetensors."""
    base = re.split(r"[\\/]", str(name or ""))[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", base).lstrip(".")
    if not cleaned.lower().endswith(MODEL_ENDING):
        raise LinkError("The linked file is not a .safetensors file.")
    limit = 120 - len(MODEL_ENDING)
    stem = cleaned[: -len(MODEL_ENDING)][:limit] or "model"
    if stem.split(".")[0].lower() in _RESERVED:  # CON, NUL, COM1... are devices on Windows, whatever follows
        stem = ("model_" + stem)[:limit]
    return stem + MODEL_ENDING


def _hf_head(info: dict, token, opener, revision: str | None = None) -> dict:
    """HEAD the file at the revision on huggingface.co with the token, redirects not followed (hfzip.check_remote's
    rules, a refused login left out of a second try included, with a model file's wording): {"size", "sha256", "commit",
    "address"}."""
    url = hfzip.resolve_url("model", info["repo_id"], revision or info["revision"], info["path"])
    name = info["path"].rsplit("/", 1)[-1]
    refused = False
    for _hop in range(5):
        request = urllib.request.Request(url, method="HEAD", headers=_auth(url, "hf", token))
        try:
            response = opener(request, timeout=30)
        except urllib.error.HTTPError as e:
            code, headers = e.code, e.headers
            e.close()
        except (urllib.error.URLError, OSError) as e:
            raise LinkError(f"Hugging Face could not be reached ({type(e).__name__}).") from None
        else:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass
            raise LinkError(f"Hugging Face sent {name} itself instead of its download address: it is not stored "
                            "with Git LFS/Xet, so it cannot be checked.")
        where = (headers.get("Location") if headers else None) or ""
        if code in (301, 302, 303, 307, 308) and where:
            if not urllib.parse.urlsplit(where).scheme:
                if "/resolve-cache/" in where:
                    raise LinkError(f"{name} is not stored with Git LFS/Xet on Hugging Face, so it cannot be "
                                    "checked.")
                url = urllib.parse.urljoin(url, where)  # a renamed repository: same host, asked again
                if urllib.parse.urlsplit(url).hostname != "huggingface.co":
                    raise LinkError("Hugging Face pointed to a host that is not allowed.")
                continue
            if not hfzip._cdn_ok(where):
                raise LinkError("Hugging Face sent the file to a host that is not allowed.")
            sha = (headers.get("X-Linked-ETag") or headers.get("ETag") or "").strip().strip('"').lower()
            if sha.startswith("w/"):
                sha = sha[2:].strip('"')
            size = headers.get("X-Linked-Size") or headers.get("Content-Length") or ""
            commit = (headers.get("X-Repo-Commit") or "").strip()
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise LinkError(f"Hugging Face did not give {name}'s checksum (sha256), so it cannot be checked.")
            if not str(size).isdigit() or not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise LinkError("Hugging Face's answer lacks the file's size or commit.")
            return {"size": int(size), "sha256": sha, "commit": commit, "address": where}
        if code == 401 and token:
            token, refused = None, True
            continue
        if code == 401 and refused:
            raise LinkError("Hugging Face refused the saved login (expired or revoked), and without one the repository "
                            "is private or does not exist. Sign in to Hugging Face again (or set HF_TOKEN) with a "
                            "token that can read it.")
        if code == 401:
            raise LinkError("Hugging Face refused access: the repository is private or does not exist. Sign in to "
                            "Hugging Face (or set HF_TOKEN) with a token that can read it.")
        if code == 403:
            raise LinkError("Hugging Face refused the token for that repository: it may be gated. Accept the licence "
                            "on the model's page first, or use a token that can read it.")
        if code == 404:
            raise LinkError(f"{name} is not in that repository at that revision.")
        raise LinkError(f"Hugging Face answered HTTP {code}.")
    raise LinkError("Hugging Face kept redirecting.")


def _civitai_json(path: str, token, opener) -> dict:
    """GET https://civitai.com<path> (JSON), the token only there, no redirect followed."""
    url = CIVITAI + path
    request = urllib.request.Request(url, headers={"Accept": "application/json", **_auth(url, "civitai", token)})
    try:
        response = opener(request, timeout=30)
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        if code in (401, 403):
            raise LinkError(_civitai_refused(token)) from None
        if code == 404:
            raise LinkError("Civitai has no such model or model version (it may have been removed).") from None
        raise LinkError(f"Civitai answered HTTP {code}.") from None
    except (urllib.error.URLError, OSError) as e:
        raise LinkError(f"Civitai could not be reached ({type(e).__name__}).") from None
    try:
        with response:
            data = json.loads(response.read(8 * 1024 * 1024).decode("utf-8"))
    except (ValueError, OSError, UnicodeError, http.client.HTTPException):
        raise LinkError("Civitai's answer could not be read.") from None
    if not isinstance(data, dict):
        raise LinkError("Civitai's answer could not be read.")
    return data


def _civitai_refused(token) -> str:
    if token:
        return ("Civitai refused your token for that model: it may be early access or paid for, or the token may "
                "be wrong (make a new API key on civitai.com and save it again).")
    return ("Civitai wants you signed in for that model: save your Civitai token on this PC (or set CIVITAI_TOKEN). A "
            "run queued on a vast.ai instance has no token: send it with Send to vast.ai instead.")


def _early_access(version: dict) -> bool:
    if str(version.get("availability") or "").lower() == "earlyaccess":
        return True
    ends = version.get("earlyAccessEndsAt")
    if isinstance(ends, str) and ends:
        try:
            from datetime import datetime, timezone

            return datetime.fromisoformat(ends.replace("Z", "+00:00")) > datetime.now(timezone.utc)
        except ValueError:
            return False
    return False


def _model_type_text(kind: str) -> str:
    words = {"lora": "a LoRA", "locon": "a LyCORIS (LoCon)", "lycoris": "a LyCORIS", "dora": "a DoRA",
             "textualinversion": "an embedding", "vae": "a VAE", "controlnet": "a ControlNet",
             "hypernetwork": "a hypernetwork", "upscaler": "an upscaler", "motionmodule": "a motion module",
             "poses": "a pose pack", "wildcards": "a wildcard pack", "workflows": "a workflow",
             "aestheticgradient": "an aesthetic gradient", "other": "not a checkpoint"}
    return words.get(kind.lower().replace(" ", ""), f"a {kind}")


def _pick_file(files: list, info: dict) -> dict:
    """The version's file the link means: its fileId, else the selectors (type, format, size, fp), else the primary
    .safetensors file, else the one .safetensors file of type Model."""
    rows = [f for f in files if isinstance(f, dict)]
    if info.get("file"):
        hit = next((f for f in rows if str(f.get("id")) == str(info["file"])), None)
        if hit is None:
            raise LinkError("That Civitai version has no file with that fileId.")
        rows = [hit]
    select = info.get("select") or {}
    if select:
        def fits(f):
            meta = f.get("metadata") if isinstance(f.get("metadata"), dict) else {}
            for k, v in select.items():
                have = f.get("type") if k == "type" else meta.get(k)
                if str(have or "").lower() != str(v).lower():
                    return False
            return True
        rows = [f for f in rows if fits(f)]
    models = [f for f in rows if str(f.get("name") or "").lower().endswith(MODEL_ENDING)]
    if not models:
        raise LinkError("That Civitai version has no .safetensors file (only .ckpt / .pt or other files): the "
                        "trainer reads .safetensors only.")
    # a file Civitai gives a type for must be the model itself: a lone VAE .safetensors beside a .ckpt is not it
    kinds = sorted({str(f.get("type")) for f in models if f.get("type")
                    and str(f.get("type")).lower() not in _MODEL_TYPES})
    models = [f for f in models if not f.get("type") or str(f.get("type")).lower() in _MODEL_TYPES]
    if not models:
        raise LinkError(f"That Civitai link's .safetensors file is not the model itself (Civitai calls it "
                        f"{', '.join(kinds)}): the trainer needs the model as a .safetensors file.")
    if len(models) == 1:
        return models[0]
    primary = next((f for f in models if f.get("primary")), None)
    if primary is not None:
        return primary
    plain = [f for f in models if str(f.get("type") or "").lower() == "model"]
    if len(plain) == 1:
        return plain[0]
    raise LinkError("That Civitai version has several .safetensors files: use the download link of the one you "
                    "want (it ends in ?fileId=<number>).")


def _civitai_check(info: dict, token, opener) -> dict:
    model_id, version_id = info.get("model"), info.get("version")
    if not version_id:  # the model's latest version
        model = _civitai_json(f"/api/v1/models/{model_id}", token, opener)
        kind = str(model.get("type") or "")
        if kind and kind.lower() != "checkpoint":
            raise LinkError(f"That Civitai model is {_model_type_text(kind)}, not a base model (Checkpoint).")
        versions = [v for v in model.get("modelVersions") or [] if isinstance(v, dict) and v.get("id")]
        if not versions:
            raise LinkError("That Civitai model has no version to download.")
        version_id = str(versions[0]["id"])
    if not str(version_id).isdecimal():
        raise LinkError("Civitai's answer has no usable version number.")
    version = _civitai_json(f"/api/v1/model-versions/{version_id}", token, opener)
    model = version.get("model") if isinstance(version.get("model"), dict) else {}
    kind = str(model.get("type") or "")
    if kind.lower() != "checkpoint":
        raise LinkError(f"That Civitai model is {_model_type_text(kind or 'other')}, not a base model "
                        "(Checkpoint).")
    picked = _pick_file(version.get("files") or [], info)
    sha = str((picked.get("hashes") or {}).get("SHA256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise LinkError("Civitai gives no sha256 for that file, so it cannot be checked: pick another version.")
    try:
        size = int(round(float(picked.get("sizeKB")) * 1024))
    except (TypeError, ValueError):
        size = 0
    if size <= 0:
        raise LinkError("Civitai gives no size for that file.")
    file_id = str(picked.get("id") or "")
    if not file_id.isdecimal():
        raise LinkError("Civitai's answer has no usable file number.")
    pinned = {"kind": "civitai", "model": None, "version": str(version_id), "file": file_id, "select": {}}
    source = {"kind": "civitai", "link": link_of(pinned), "name": _clean_name(picked.get("name")), "size": size,
              "sha256": sha, "version": str(version_id), "file": file_id,
              "model": str(version.get("modelId") or model_id or ""),
              "base_model": str(version.get("baseModel") or ""), "early_access": _early_access(version)}
    # the download itself must be allowed (a signed-in-only, early-access or paid file is refused here, not later)
    signed_address(source, opener=opener, token=token)
    return source


def check(link: str, *, opener=None, hf_token_value: str | None = None, civitai_token_value: str | None = None) -> dict:
    """Ask Hugging Face or Civitai about the link (network, on this PC, with the tokens) and return the pinned source:
    {"kind": "hf" | "civitai", "link": <pinned link>, "name": <clean file name>, "size", "sha256"} plus, for Hugging
    Face, "repo_id", "path", "commit"; for Civitai "model", "version", "file", "base_model" (e.g. "SDXL 1.0"). A
    Civitai model that is not a Checkpoint, a file without a sha256, no .safetensors file, 401/403/404 and an
    early-access or paid version are refused with a plain message (LinkError, a ValueError). No address is kept."""
    info = parse_link(link)
    opener = opener or OPENER
    if info["kind"] == "hf":
        token = hf_token_value if hf_token_value is not None else hf_token()
        remote = _hf_head(info, token, opener)
        pinned = dict(info, revision=remote["commit"])
        return {"kind": "hf", "link": link_of(pinned), "name": _clean_name(info["path"]), "size": remote["size"],
                "sha256": remote["sha256"], "repo_id": info["repo_id"], "path": info["path"],
                "commit": remote["commit"]}
    token = civitai_token_value if civitai_token_value is not None else civitai_token()
    return _civitai_check(info, token, opener)


def r2_ok(url: str) -> bool:
    """A Civitai signed address: https on civitai-delivery-worker-*.<hex>.r2.cloudflarestorage.com only."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and bool(R2_HOST.fullmatch(host)) and not parts.username
            and parts.port in (None, 443))


def host_ok(source: dict, url: str) -> bool:
    """The hosts a signed address (and every redirect hop of it) may name for this kind of source."""
    return hfzip._cdn_ok(url) if source.get("kind") == "hf" else r2_ok(url)


def _civitai_download_url(source: dict) -> str:
    version, file_id = str(source.get("version") or ""), str(source.get("file") or "")
    if not version.isdecimal() or (file_id and not file_id.isdecimal()):
        raise LinkError("The Civitai source has no checked version: check the link again.")
    return f"{CIVITAI}/api/download/models/{version}" + (f"?fileId={file_id}" if file_id else "")


def signed_address(source: dict, *, opener=None, token: str | None = None) -> str:
    """The short-lived signed address of the pinned source's file (do not keep it): Hugging Face HEAD at the commit,
    Civitai GET of its download link, both with the token and WITHOUT following the redirect; only the Location is
    returned, after its host was checked (Hugging Face's CDN, Civitai's R2 bucket). The token never goes into an
    address. LinkError otherwise."""
    opener = opener or OPENER
    if source.get("kind") == "hf":
        info = {"kind": "hf", "repo_id": source["repo_id"], "revision": source["commit"], "path": source["path"]}
        remote = _hf_head(info, token if token is not None else hf_token(), opener)
        if remote["sha256"] != str(source.get("sha256") or "").lower():
            raise LinkError("The file on Hugging Face is not the one that was checked: check the link again.")
        return remote["address"]
    if source.get("kind") != "civitai":
        raise LinkError("Not a checked model link.")
    token = token if token is not None else civitai_token()
    url = _civitai_download_url(source)
    request = urllib.request.Request(url, headers=_auth(url, "civitai", token))
    try:
        response = opener(request, timeout=30)
    except urllib.error.HTTPError as e:
        code = e.code
        where = (e.headers.get("Location") if e.headers else None) or ""
        e.close()
        if code in (301, 302, 303, 307, 308) and where:
            address = urllib.parse.urljoin(url, where)
            if r2_ok(address):
                return address
            if (urllib.parse.urlsplit(address).hostname or "").lower() in CIVITAI_HOSTS:
                if source.get("early_access"):
                    raise LinkError("That Civitai version is in early access: it downloads only for those who paid "
                                    "for it, with their token.") from None
                raise LinkError(_civitai_refused(token)) from None  # (Civitai sends a signed-out download to /login)
            raise LinkError("Civitai sent the file to a host that is not allowed.") from None
        if code in (401, 403):
            if source.get("early_access"):
                raise LinkError("That Civitai version is in early access: it downloads only for those who paid for "
                                "it, with their token.") from None
            raise LinkError(_civitai_refused(token)) from None
        if code == 404:
            raise LinkError("Civitai has no such file any more: check the link again.") from None
        raise LinkError(f"Civitai answered HTTP {code}.") from None
    except (urllib.error.URLError, OSError) as e:
        raise LinkError(f"Civitai could not be reached ({type(e).__name__}).") from None
    try:
        response.close()
    except Exception:  # noqa: BLE001
        pass
    raise LinkError("Civitai sent the file itself instead of its download address.")


# ---------------------------------------------------------------- the family rules

# Civitai's baseModel -> the trainer's family; a value here that is a family the trainer does not train maps to None.
# Only names that are certain; any other value passes.
_BASE_NOT_TRAINED = ("SD 1.", "SD 2.", "SD 3", "Flux.1 ", "Stable Cascade", "SVD")
_BASE_FAMILY = (("SDXL ", "sdxl"), ("Pony", "sdxl"), ("Illustrious", "sdxl"), ("NoobAI", "sdxl"),
                ("Wan Video 2.2 TI2V-5B", "wan22_5b"))


def base_model_family(base_model: str):
    """(known, family): known is False for a value this table does not know (it passes); family None for a family
    the trainer does not train."""
    text = str(base_model or "").strip()
    for prefix in _BASE_NOT_TRAINED:
        if text.startswith(prefix) or text == prefix.strip():
            return True, None
    for name, family in _BASE_FAMILY:
        if text == name.strip() or (name.endswith(" ") and text.startswith(name)):
            return True, family
    return False, None


def base_model_problem(family: str, base_model: str) -> str | None:
    """Why a Civitai file of that baseModel cannot be trained as `family`, or None (an unknown baseModel passes)."""
    known, named = base_model_family(base_model)
    if not known or named == family:
        return None
    if named is None:
        return f"The linked file is a {base_model} model, which RulZ AI Trainer does not train."
    return (f"The linked file is a {base_model} model, but the run trains {family}: pick the matching model family or "
            "another file.")


def _get(cfg, key, default=""):
    return cfg.get(key, default) if isinstance(cfg, dict) else getattr(cfg, key, default)


def link_family(cfg) -> str | None:
    """The family a config with a link trains, when it is known without the file: model_arch, else model_path's
    name. None when neither says (the link alone never tells it)."""
    from .config import family_named_in

    arch = _get(cfg, "model_arch", "auto")
    if isinstance(arch, str) and arch and arch != "auto":
        return arch
    return family_named_in(str(_get(cfg, "model_path", "") or ""))


def link_problem(cfg) -> str | None:
    """Why a config's transformer_link cannot be used, without the network (a TrainConfig or a settings dict), or
    None: both a link and transformer_file, model_source other than files, a family not known, a family not read
    from single files, Wan 2.2 A14B (two expert files)."""
    link = str(_get(cfg, "transformer_link", "") or "").strip()
    if not link:
        return None
    try:
        parse_link(link)
    except ValueError as e:
        return f"transformer_link: {e}"
    if str(_get(cfg, "transformer_file", "") or "").strip():
        return ("Set either the diffusion model file (transformer_file) or its link (transformer_link), not both: "
                "clear one of them.")
    if (_get(cfg, "model_source", "files") or "files") != "files":
        return ("A model link (transformer_link) needs the single-file model source (model_source: files); clear "
                "the link to use the Hugging Face source.")
    family = link_family(cfg)
    if family is None:
        return ("Pick the model family (model_arch) for a linked model: the link alone does not say which family the "
                "file is.")
    from .config import WAN22_14B_FAMILIES

    if family in WAN22_14B_FAMILIES:
        return ("Wan 2.2 A14B has two expert files, and a link holds one: set transformer_file and transformer_file_2 "
                "instead.")
    try:
        from .archs import arch_by_name
    except ImportError:  # (no torch here: the trainer checks it when it loads the family)
        return None
    try:
        arch = arch_by_name(family)
    except ValueError as e:
        return str(e)
    if not getattr(arch, "supports_single_files", False):
        return f"{getattr(arch, 'label', family)} is not read from single files, so it cannot take a model link."
    return None


# ---------------------------------------------------------------- the download here

def _report(progress, text: str, frac) -> None:
    if progress is not None:
        try:
            progress(text, frac)
        except Exception:  # noqa: BLE001
            pass


def _cancelled(cancel) -> bool:
    try:
        return bool(cancel and cancel())
    except Exception:  # noqa: BLE001
        return False


def _wait(seconds: float, cancel) -> None:
    """Wait `seconds` in short steps; LinkError("Cancelled.") as soon as cancel() says so."""
    steps = max(1, int(seconds / 0.5))
    for _ in range(steps):
        if _cancelled(cancel):
            raise LinkError("Cancelled.")
        _sleep(seconds / steps)
    if _cancelled(cancel):
        raise LinkError("Cancelled.")


def _download(source: dict, address_fn, part: Path, progress, cancel, opener) -> None:
    """GET the signed address into part (resumed from what part holds, Range), every hop host-checked for the
    source's kind, a fresh address on 401/403 (expired), then size and sha256 checked; a bad part is removed."""
    size, sha, label = int(source["size"]), str(source["sha256"]).lower(), source["name"]
    h = hashlib.sha256()
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have:
        with open(part, "rb") as f:
            while True:
                block = f.read(8 * BLOCK)
                if not block:
                    break
                h.update(block)
    address = None  # asked for only when a request is needed (a whole .part only needs the checksum)
    tries, mark, hops, fresh = 0, have, 0, 0

    def failed(what: str) -> None:
        """One failed try: the count starts again when bytes arrived since the last failure; after RETRIES in a row
        without a byte, LinkError(what); otherwise a wait (min(30, 2**tries) s) that a cancel ends."""
        nonlocal tries, mark, fresh
        if have > mark:
            tries, mark, fresh = 0, have, 0
        tries += 1
        if tries > RETRIES:
            raise LinkError(what)
        _wait(min(30, 2 ** tries), cancel)

    while have < size:
        if _cancelled(cancel):
            raise LinkError("Cancelled.")
        if address is None:
            address, hops = address_fn(), 0
        if not host_ok(source, address):
            raise LinkError("The download was sent to a host that is not allowed.")
        request = urllib.request.Request(address, headers={"Range": f"bytes={have}-", "User-Agent": USER_AGENT})
        try:
            response = opener(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            code = e.code
            where = (e.headers.get("Location") if e.headers else None) or ""
            e.close()
            if code in (301, 302, 303, 307, 308) and where and hops < 8:
                hops += 1
                address = urllib.parse.urljoin(address, where)  # a hop: checked like the first address
                continue
            if have > mark:  # bytes arrived since the last failure: the counts start again
                tries, mark, fresh = 0, have, 0
            if code in (401, 403) and fresh < 4:
                fresh += 1
                address = None  # expired: a fresh one
                continue
            if code == 416 and have:  # (the part is whole already, or the server changed): start again
                part.unlink()
                have, mark, h = 0, 0, hashlib.sha256()
                continue
            if code == 429 or 500 <= code <= 599:  # busy or a server fault: wait and try again
                failed(f"The download kept failing (HTTP {code}).")
                continue
            raise LinkError(f"The download was refused (HTTP {code}).") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            failed(f"The download kept failing ({type(e).__name__}).")
            continue
        with response:
            status = getattr(response, "status", 200)
            total = ""
            try:
                total = (response.headers.get("Content-Range") or "").rpartition("/")[2]
            except AttributeError:
                pass
            if total.isdigit() and int(total) != size:
                raise LinkError(f"{label} on the server is {int(total)} bytes, not the {size} bytes "
                                f"{'Civitai' if source.get('kind') == 'civitai' else 'Hugging Face'} gives for it: "
                                "check the link again.")
            if have and status != 206:  # the server sent the whole file: start again
                have, mark, h, mode = 0, 0, hashlib.sha256(), "wb"
            else:
                mode = "ab" if have else "wb"
            try:
                with open(part, mode) as out:
                    while True:
                        block = response.read(BLOCK)
                        if not block:
                            break
                        out.write(block)
                        h.update(block)
                        have += len(block)
                        _report(progress, f"Downloading {label}: {have / 1e6:.0f} / {size / 1e6:.0f} MB",
                                min(have, size) / max(1, size))
                        if _cancelled(cancel):
                            raise LinkError("Cancelled.")
                        if have > size:
                            break
            except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as e:
                if isinstance(e, OSError) and getattr(e, "errno", None) == errno.ENOSPC:
                    raise LinkError("The disk is full.") from None
                failed(f"The download kept failing ({type(e).__name__}).")
                continue
        if have < size:  # the server ended early without an error: a failed try, so it cannot loop for ever
            failed("The download kept ending early.")
    if have != size or h.hexdigest() != sha:
        try:
            part.unlink()
        except OSError:
            pass
        raise LinkError(f"{label} arrived damaged (its size or checksum differs): try again.")


@contextlib.contextmanager
def _file_lock(path: Path, cancel=None, progress=None):
    """One holder at a time of `path` across threads and processes (an OS lock, dropped when the holder dies)."""
    key = os.path.normcase(os.path.abspath(path))
    with _lock:
        inner = _held.setdefault(key, threading.Lock())
    said = False
    while not inner.acquire(timeout=0.5):
        if _cancelled(cancel):
            raise LinkError("Cancelled.")
        if not said:
            said = True
            _report(progress, "Waiting for another download of the same model file...", None)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a+b")
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if _cancelled(cancel):
                        raise LinkError("Cancelled.") from None
                    if not said:
                        said = True
                        _report(progress, "Waiting for another download of the same model file...", None)
                    time.sleep(0.5)
            try:
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt

                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            f.close()
    finally:
        inner.release()


def local_place(source: dict, models_dir) -> Path:
    """Where the source's file lives here: <models_dir>/linked/<sha256[:12]>/<name>."""
    sha = str(source.get("sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise LinkError("The model link has no checked sha256: check it again.")
    return Path(models_dir) / LINKED / sha[:12] / _clean_name(source.get("name"))


def _finished(target: Path, source: dict) -> bool:
    """target is a finished copy of the source: its size, and an .ok record with its sha256."""
    try:
        if not target.is_file() or target.stat().st_size != int(source["size"]):
            return False
        rec = json.loads(Path(str(target) + ".ok").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return isinstance(rec, dict) and rec.get("sha256") == str(source["sha256"]).lower()


def ensure_local(source_or_link, models_dir, progress=None, cancel=None, *, opener=None) -> Path:
    """The source's file on this machine: <models_dir>/linked/<sha256[:12]>/<clean name>. A finished copy (its size and
    an .ok record with the sha256) is used without the network; otherwise it is downloaded through `<name>.part`
    (resumed with Range), size and sha256 checked, then renamed and recorded. A lock across processes: a second
    caller waits and then finds the finished copy. progress(text, fraction); cancel() -> True stops it (the .part
    stays for a resume). A link (text) is checked first (network). LinkError with a readable message."""
    opener = opener or OPENER
    source = source_or_link if isinstance(source_or_link, dict) else check(source_or_link, opener=opener)
    target = local_place(source, models_dir)
    if _finished(target, source):
        return target
    folder = target.parent
    with _file_lock(folder / ".lock", cancel, progress):
        if _finished(target, source):
            return target
        part = Path(str(target) + ".part")
        have = part.stat().st_size if part.is_file() else 0
        free = shutil.disk_usage(folder).free
        if int(source["size"]) - have + DISK_MARGIN > free:
            raise LinkError(f"There is not enough disk for {source['name']}: {int(source['size']) / 1e9:.1f} GB, "
                            f"{free / 1e9:.1f} GB free.")
        _report(progress, f"Asking for {source['name']}...", 0.0)

        def address():
            return signed_address(source, opener=opener)

        _download(source, address, part, progress, cancel, opener)
        for attempt in range(20):
            try:
                os.replace(part, target)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.1)
        hfzip._write(Path(str(target) + ".ok"), {"sha256": str(source["sha256"]).lower(), "size": int(source["size"]),
                                                 "link": source.get("link", ""), "at": time.time()})
        _report(progress, f"{source['name']} is ready.", 1.0)
        return target


# ---------------------------------------------------------------- the pre-pass at every start

def check_for_config(cfg, *, opener=None) -> dict:
    """The offline rules (link_problem), then check() of the config's link, then the Civitai baseModel against the
    run's family. ValueError with a readable message."""
    problem = link_problem(cfg)
    if problem:
        raise LinkError(problem)
    source = check(str(_get(cfg, "transformer_link")), opener=opener)
    if source.get("kind") == "civitai":
        problem = base_model_problem(link_family(cfg) or "", source.get("base_model") or "")
        if problem:
            raise LinkError(problem)
    return source


_KEPT = ("kind", "link", "name", "size", "sha256", "repo_id", "path", "commit", "version", "file", "model",
         "base_model", "early_access")


def pinned_key(link: str) -> str | None:
    """The one spelling of a link that always means the same file (a Civitai link with its version, a Hugging Face
    link at a 40-hex commit), else None: an unpinned link means "the latest" and is checked every time."""
    try:
        info = parse_link(link)
    except ValueError:
        return None
    if info["kind"] == "civitai":
        return link_of(info) if info.get("version") else None
    return link_of(info) if re.fullmatch(r"[0-9a-f]{40}", info.get("revision") or "") else None


def _remember(models_dir, given: str, source: dict) -> None:
    """After a verified download: <models_dir>/linked/links.json gets the source (no token, no address) under the
    given link's pinned spelling and the source's own pinned link, so a later start needs no network. Never fails."""
    keys = {k for k in (pinned_key(given), pinned_key(source.get("link") or "")) if k}
    if not keys:
        return
    folder = Path(models_dir) / LINKED
    entry = {k: source[k] for k in _KEPT if k in source}
    try:
        with _file_lock(folder / ".links.lock"):
            data = hfzip._read(folder / LINKS)
            links = data.get("links") if isinstance(data.get("links"), dict) else {}
            for key in keys:
                links[key] = entry
            hfzip._write(folder / LINKS, {"version": 1, "links": links})
    except (OSError, LinkError):
        pass


def remembered(link: str, models_dir) -> tuple[dict, Path] | None:
    """(source, local file) of a pinned link whose finished copy (size and .ok) is here, from links.json; None
    otherwise (an unpinned link, nothing recorded, or the file gone or incomplete). No network."""
    key = pinned_key(link)
    if not key:
        return None
    links = hfzip._read(Path(models_dir) / LINKED / LINKS).get("links")
    entry = links.get(key) if isinstance(links, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("size"), int) or not entry.get("name"):
        return None
    try:
        path = local_place(entry, models_dir)
    except LinkError:
        return None
    return (dict(entry), path) if _finished(path, entry) else None


def materialize_links(cfg, progress=None, cancel=None, *, models_dir=None, opener=None) -> dict | None:
    """The pre-pass every start runs before validation: a config with transformer_link gets the file (check, then
    ensure_local into <models_dir>/linked/), and on this in-memory config transformer_file becomes the local path and
    transformer_link "" (the user's own saved config keeps the link). A pinned link (Civitai version, Hugging Face
    commit) whose finished copy is recorded in links.json is used without the network. Returns the record of what was
    trained on ({"link": <pinned link>, "given": <the link as set>, "kind", "name", "size", "sha256", "file",
    "base_model"}), or None without a link. ValueError (scrubbed) when the link cannot be used."""
    link = str(getattr(cfg, "transformer_link", "") or "").strip()
    if not link:
        return None
    folder = models_dir if models_dir is not None else (cfg.models_dir or "models")
    try:
        hit = remembered(link, folder)
        if hit is not None:
            problem = link_problem(cfg)
            if problem:
                raise LinkError(problem)
            source, path = hit
            if source.get("kind") == "civitai":
                problem = base_model_problem(link_family(cfg) or "", source.get("base_model") or "")
                if problem:
                    raise LinkError(problem)
            _report(progress, f"{source['name']} is here already.", 1.0)
        else:
            source = check_for_config(cfg, opener=opener)
            path = ensure_local(source, folder, progress, cancel, opener=opener)
            _remember(folder, link, source)
    except ValueError as e:  # LinkError too: whatever the text, scrubbed
        raise LinkError(scrub(e)) from None
    except OSError as e:
        raise LinkError(scrub(f"The linked model could not be saved ({e.strerror or type(e).__name__}).")) from None
    cfg.transformer_file = str(path)
    cfg.transformer_link = ""
    return {"link": source["link"], "given": strip_token(link), "kind": source["kind"], "name": source["name"],
            "size": int(source["size"]), "sha256": source["sha256"], "file": str(path),
            "base_model": source.get("base_model", "")}


RECORD = "model_link.json"  # in a run's job folder: which file a linked model was


def write_record(job_dir, record: dict) -> Path:
    """Save materialize_links' record as <job_dir>/model_link.json (no token, no address in it)."""
    path = Path(job_dir) / RECORD
    hfzip._write(path, {"version": 1, **{k: record.get(k) for k in ("link", "given", "kind", "name", "size",
                                                                      "sha256", "file", "base_model")}})
    return path
