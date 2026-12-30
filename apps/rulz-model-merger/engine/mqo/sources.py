"""Resolve model sources without loading model tensors."""
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import requests

from .config import load_secrets


def _reason(exc):
    """A fixed phrase for a download failure, from the exception type and its codes only (never its text)."""
    names = {c.__name__ for c in type(exc).__mro__}
    # huggingface_hub's own classes come first: since 1.0 all of them are an OSError, just like a lost connection.
    for name, text in (("LocalEntryNotFoundError", "network error"),
                       ("GatedRepoError", "gated repo (accept the licence and send your token)"),
                       ("RevisionNotFoundError", "revision not found"),
                       ("EntryNotFoundError", "no such file in the repo"),
                       ("RepositoryNotFoundError", "repo not found, or private"),
                       ("RepoNotFoundError", "repo not found, or private")):
        if name in names:
            return text
    if "HfHubHTTPError" in names or isinstance(exc, requests.HTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return f"HTTP {status}" if isinstance(status, int) else "download error"
    if getattr(exc, "errno", None) == errno.ENOSPC:
        return "the disk is full"
    if isinstance(exc, PermissionError):
        return "the file cannot be written (no permission, or another program has it open)"
    if isinstance(exc, OSError) or "TransportError" in names:  # TransportError: httpx, which huggingface_hub 1.0+ uses
        return "network error"
    return "download error"


def _download(url, path, token, expected=None, label=None):
    part = path.with_name(path.name + ".part")
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        # Restart an incomplete transfer: never append to an unverified partial file.
        with requests.get(url, headers=headers, stream=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        stream.write(chunk)
        if expected:
            from .inspect_model import file_sha256  # loads torch, which the checks of sources do without

            if file_sha256(part) != expected.lower():
                raise ValueError("Downloaded file SHA256 mismatch")
        part.replace(path)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part.unlink(missing_ok=True)
        if label:
            raise RuntimeError(f"Hugging Face download failed for {label}: {_reason(exc)}") from None
        raise RuntimeError("Model download failed") from None
    return path


def _place(downloaded, target):
    """Give ``downloaded`` the name ``target`` without copying its data.

    A hard link, not a move: huggingface_hub then still finds its own file and skips the next download.
    """
    if target.exists() and os.path.samefile(downloaded, target):
        return
    part = target.with_name(target.name + ".part")
    part.unlink(missing_ok=True)
    try:
        os.link(downloaded, part)
    except OSError:  # no hard links on this file system
        shutil.copyfile(downloaded, part)
    part.replace(target)


def _version(source):
    if source.startswith("civitai:"):
        version = source[8:]
    else:
        parsed = urlparse(source)
        if parsed.scheme != "https" or parsed.hostname not in ("civitai.com", "www.civitai.com"):
            return None
        match = re.fullmatch(r"/api/download/models/(\d+)/?", parsed.path)
        if match:
            version = match.group(1)
        elif re.fullmatch(r"/models/\d+(/[^/]*)?/?", parsed.path):
            version = parse_qs(parsed.query).get("modelVersionId", [""])[0]
        else:
            raise ValueError("Unsupported Civitai URL")
    if not version.isdecimal():
        raise ValueError("Civitai model version ID must be numeric")
    return version


def shown_source(source):
    """``source`` as safe to print: an http(s) URL loses its userinfo, query and fragment; anything else is unchanged."""
    if not isinstance(source, str):
        return source
    try:
        parsed = urlparse(source)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            return source
        host = parsed.hostname or ""
        if ":" in host:
            host = "[" + host + "]"
        port = parsed.port
        return f"{parsed.scheme}://{host}{':' + str(port) if port else ''}{parsed.path}"
    except ValueError:
        return "(unreadable URL)"


def _civitai_pick(info):
    """``(selected_file, expected_sha256, download_url)`` of a Civitai model version, or ``ValueError``; shared by download and probe."""
    files = [f for f in info["files"] if f["name"].lower().endswith(".safetensors")]
    selected = next((f for f in files if f.get("primary")), files[0] if files else None)
    if not selected:
        raise ValueError("No safetensors file in model version")
    expected = selected.get("hashes", {}).get("SHA256")
    if not expected or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("Civitai file has no valid SHA256")
    url = selected.get("downloadUrl") or info["downloadUrl"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ("civitai.com", "www.civitai.com") or parsed.query:
        raise ValueError("Unsafe Civitai download URL")
    return selected, expected, url


def _parse_hf(source):
    """``(owner, repo, revision, path)`` of ``hf:<owner>/<repo>[@revision]/<path>``; shared by download and probe."""
    parts = source[3:].split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError("Invalid Hugging Face source")
    repo, sep, rev = parts[1].partition("@")
    if not repo or (sep and not rev) or any(p in ("", ".", "..") for p in parts[2].split("/")):
        raise ValueError("Invalid Hugging Face source")
    return parts[0], repo, rev if sep else "main", parts[2]


def _hf_url(owner, repo, revision, path):
    return ("https://huggingface.co/" + quote(owner, safe="") + "/" + quote(repo, safe="") + "/resolve/"
            + quote(revision, safe="") + "/" + quote(path, safe="/"))


def _result(source, status, detail, size=None):
    """``size``: the file's bytes, only when the site said it."""
    out = {"source": source, "status": status, "detail": detail}
    return dict(out, size=size) if type(size) is int and size > 0 else out


def _whole(value):
    """A size from a site's answer as an int, or None."""
    try:
        return int(float(value)) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
    except (ValueError, OverflowError):
        return None


def _token(name, use_tokens):
    """``use_tokens``: False (no token), True (this PC's keys) or a dict of the tokens to use (what a rental gets)."""
    if isinstance(use_tokens, dict):
        return use_tokens.get(name) or ""
    return load_secrets()[name] if use_tokens else ""


def _probe_hf(source, use_tokens):
    try:
        owner, repo, revision, path = _parse_hf(source)
    except ValueError:
        return _result(source, "invalid", "not a valid hf:<owner>/<repo>[@revision]/<path> source")
    token = _token("HF_TOKEN", use_tokens)
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        response = requests.head(_hf_url(owner, repo, revision, path), headers=headers, allow_redirects=False, timeout=10)
        status = int(response.status_code)
        code = str(response.headers.get("X-Error-Code", "") or "")
        size = _whole(response.headers.get("X-Linked-Size"))  # a large file's own size, not that of the redirect
    except Exception:
        return _result(source, "unreachable", "network error or timeout")
    if 200 <= status < 400:
        return _result(source, "ok", "file found", size)
    if code == "EntryNotFound":
        return _result(source, "not-found", "no such file in the repo")
    if code == "RevisionNotFound":
        return _result(source, "not-found", "revision not found")
    if code == "RepoNotFound":
        return _result(source, "not-found", "repo not found, or private" + ("" if token else " (checked without a token)"))
    if code == "GatedRepo":
        return _result(source, "denied", "gated: accept the licence on Hugging Face and send your token to the rental")
    if status == 404:
        return _result(source, "not-found", "no such file or repo (HTTP 404)")
    if status in (401, 403):
        if token:
            return _result(source, "denied", f"access refused (HTTP {status}): the token has no access; accept the licence or check the token")
        if status == 401:  # anonymous: HF answers 401 for a repo that does not exist as well as for a private one
            return _result(source, "not-found", "repo not found, or private (HTTP 401; checked without a token)")
        return _result(source, "denied", f"access refused (HTTP {status}); no token was used")
    return _result(source, "unreachable", f"unexpected answer (HTTP {status})")


def _probe_civitai(source, version, use_tokens):
    token = _token("CIVITAI_TOKEN", use_tokens)
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        response = requests.get("https://civitai.com/api/v1/model-versions/" + version, headers=headers,
                                allow_redirects=False, timeout=10)
        status = int(response.status_code)
    except Exception:
        return _result(source, "unreachable", "network error or timeout")
    if status == 404:
        return _result(source, "not-found", "no such model version (HTTP 404)")
    if status in (401, 403):
        return _result(source, "denied", f"access refused (HTTP {status}): " + (
            "the token has no access" if token else "log in needed; send your Civitai token to the rental"))
    if status != 200:
        return _result(source, "unreachable", f"unexpected answer (HTTP {status})")
    try:
        info = response.json()
    except Exception:
        return _result(source, "unreachable", "unreadable answer (HTTP 200)")
    try:
        kb = _whole(_civitai_pick(info)[0].get("sizeKB"))
    except ValueError as exc:
        if str(exc) == "No safetensors file in model version":
            return _result(source, "not-found", "the model version has no .safetensors file")
        return _result(source, "invalid", "the model version cannot be downloaded (no valid SHA256, or an unsafe download URL)")
    except Exception:
        return _result(source, "unreachable", "unreadable answer (HTTP 200)")
    return _result(source, "ok", "model version found", kb and kb * 1024)


def probe_source(source, *, use_tokens):
    """Check that a remote source exists and can be fetched; no download. Never raises, never echoes a token."""
    try:
        if not isinstance(source, str) or not source.strip() or source == "local":
            return _result(source, "skipped", "not a remote source")
        if source.startswith(BUCKET_PREFIX):
            return _result(source, "skipped", "bucket sources are not checked")
        if source.startswith("hf:"):
            return _probe_hf(source, use_tokens)
        try:
            version = _version(source)
        except ValueError:
            return _result(source, "invalid", "not a valid Civitai source")
        if version:
            return _probe_civitai(source, version, use_tokens)
        return _result(source, "skipped", "not checked (local path or URL)")
    except Exception:
        return _result(source, "unreachable", "check failed")


def probe_sources(items, *, use_tokens):
    """``probe_source`` for several sources at once, results in input order."""
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(min(8, len(items))) as pool:
        return list(pool.map(lambda s: probe_source(s, use_tokens=use_tokens), items))


BUCKET_PREFIX = "hf-bucket:"


def parse_bucket_source(source):
    """``(bucket_id, path_in_bucket)`` of ``hf-bucket:<owner>/<bucket>/<path/in/bucket>``; no revision."""
    parts = source[len(BUCKET_PREFIX):].split("/", 2)
    if (len(parts) != 3 or not all(parts) or any(c in source for c in "\\\0?#")
            or any(p in (".", "..") for p in parts[2].split("/") + parts[:2])):
        raise ValueError("Invalid Hugging Face bucket source")
    return parts[0] + "/" + parts[1], parts[2]


def _bucket_note(target):
    """A small file about a finished bucket download: buckets have no sha256 to check a file against, only a content hash
    of their own. It sits in .cache like huggingface_hub's notes about its downloads, so model lists do not show it."""
    return target.parent / ".cache" / "mqo" / (target.name + ".json")


def _note_of(info, target):
    stat = target.stat()
    return {"xet_hash": getattr(info, "xet_hash", None), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _is_same_download(info, target):
    """The bucket still holds what was downloaded to ``target``, and nobody changed the file since."""
    try:
        note = json.loads(_bucket_note(target).read_text(encoding="utf-8"))
        return bool(note["xet_hash"]) and note == _note_of(info, target)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _download_bucket(source, dest, name, token):
    bucket_id, remote_path = parse_bucket_source(source)
    filename = name or Path(remote_path).name
    if Path(filename).name != filename or filename in ("", ".", ".."):
        raise ValueError("Invalid destination filename")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token or None)
        download = api.download_bucket_files
    except (ImportError, AttributeError):
        raise RuntimeError("huggingface_hub is too old for buckets (need 1.5 or newer)") from None
    target = dest / filename
    try:
        infos = list(api.get_bucket_paths_info(bucket_id, [remote_path]))
    except Exception as exc:
        if target.exists():
            raise RuntimeError("Hugging Face bucket lookup failed: " + type(exc).__name__) from None
        infos = []  # nothing to compare with: the download itself says what is wrong
    if target.exists():  # a file of another size is not an earlier copy of this one: leave it alone
        if [info.size for info in infos] != [target.stat().st_size]:
            raise FileExistsError(f"{target} exists and differs from the bucket file; move it away")
        if _is_same_download(infos[0], target):
            return target
    tmp = dest / (filename + ".mqo-tmp")
    tmp.unlink(missing_ok=True)
    try:
        download(bucket_id, files=[(remote_path, str(tmp))], raise_on_missing_files=True)
        if not tmp.is_file():
            raise FileNotFoundError(remote_path)
        tmp.replace(target)  # a half file never has the final name
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Hugging Face bucket download failed: " + type(exc).__name__) from None
    if len(infos) == 1 and getattr(infos[0], "xet_hash", None):
        with contextlib.suppress(OSError):  # without the note the next run only downloads the file again
            note = _bucket_note(target)
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps(_note_of(infos[0], target)), encoding="utf-8")
    return target


def input_file_specs(job):
    """``[(source, name)]`` of ``job["input_files"]``, validated: plain unique file names, no ``local``."""
    raw = job.get("input_files")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("input_files must be a list of {source, name}")
    out, seen = [], set()
    for item in raw:
        source = item.get("source") if isinstance(item, dict) else None
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(source, str) or not source.strip() or source == "local":
            raise ValueError("Each input file needs a source (a file path, hf: or hf-bucket:)")
        if (not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name
                or any(c in name for c in "/\\\0") or any(ord(c) < 32 for c in name)):
            raise ValueError("Input file name must be a plain file name")
        if name.casefold() in seen:
            raise ValueError("Duplicate input file name: " + name)
        seen.add(name.casefold())
        out.append((source, name))
    return out


def resolve_source(source, dest_dir, name=None, *, models_root=None):
    dest = Path(dest_dir)
    if source == "local":
        if not name or models_root is None:
            raise ValueError("local source requires a name and models_root")
        path = Path(models_root) / dest.name / name
        if not path.is_file():
            raise FileNotFoundError("Local model file not found")
        return path
    version = _version(source)
    if version:
        token = load_secrets()["CIVITAI_TOKEN"]
        try:
            response = requests.get("https://civitai.com/api/v1/model-versions/" + version,
                                    headers={"Authorization": "Bearer " + token} if token else {}, timeout=60)
            response.raise_for_status()
            info = response.json()
            selected, expected, url = _civitai_pick(info)
            filename = name or selected["name"]
            if Path(filename).name != filename:
                raise ValueError("Invalid destination filename")
        except ValueError:
            raise
        except Exception:
            raise RuntimeError("Civitai metadata request failed") from None
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / filename
        from .inspect_model import download_note, file_sha256, keep_sha256

        note = download_note(path)
        if path.is_file() and file_sha256(path, note) == expected.lower():
            return path
        _download(url, path, token, expected)
        keep_sha256(path, path.stat(), expected.lower(), note)
        return path
    if source.startswith(BUCKET_PREFIX):
        return _download_bucket(source, dest, name, load_secrets()["HF_TOKEN"])
    if source.startswith("hf:"):
        owner, repo, revision, remote_path = _parse_hf(source)
        label = f"{owner}/{repo}/{remote_path}"
        filename = name or Path(remote_path).name
        if Path(filename).name != filename:
            raise ValueError("Invalid destination filename")
        dest.mkdir(parents=True, exist_ok=True)
        token = load_secrets()["HF_TOKEN"]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return _download(_hf_url(owner, repo, revision, remote_path), dest / filename, token, label=label)
        try:
            downloaded = Path(hf_hub_download(repo_id=owner + "/" + repo, filename=remote_path, revision=revision, token=token or None, local_dir=dest))
            target = dest / filename
            if downloaded != target:
                _place(downloaded, target)
            return target
        except Exception as exc:
            raise RuntimeError(f"Hugging Face download failed for {label}: {_reason(exc)}") from None
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError("Model file not found")
    return path


def resolve_job_files(job, models_root):
    """Resolve the model and the extra files, downloading them at the same time when their targets differ."""
    root = Path(models_root)
    model = job["model"]
    extras = job.get("extra_files", [])
    wanted = [("diffusion_models", model["source"], model.get("name"))]
    for item in extras:
        folder = item["comfy_folder"]
        if Path(folder).name != folder or folder in (".", ".."):
            raise ValueError("Invalid ComfyUI model folder")
        wanted.append((folder, item["source"], item.get("name")))
    targets = {(folder, name or source.rsplit("/", 1)[-1]) for folder, source, name in wanted}
    # Two items with the same target must not download over each other.
    workers = min(4, len(wanted)) if len(targets) == len(wanted) else 1
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(resolve_source, source, root / folder, name, models_root=root) for folder, source, name in wanted]
        try:
            paths = [j.result() for j in jobs]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    for index, (item, path) in enumerate(zip(extras, paths[1:]), 1):
        name = item.get("name")
        if name and path.name != name and item["source"] not in ("local",) and not item["source"].startswith(("hf:", "hf-bucket:", "civitai:", "http://", "https://")):
            if not isinstance(name, str) or name in (".", "..") or Path(name).name != name or "\\" in name:
                raise ValueError("Invalid destination filename")
            link = Path(tempfile.mkdtemp(prefix="mqo-file-")) / name
            try:
                link.symlink_to(path.resolve())
            except (OSError, NotImplementedError):
                try:
                    os.link(path, link)
                except (OSError, NotImplementedError):
                    shutil.copy2(path, link)
            paths[index] = link
    return {"model": paths[0], "extra_files": [
        {"comfy_folder": item["comfy_folder"], "name": item.get("name") or path.name, "path": path}
        for item, path in zip(extras, paths[1:])]}
