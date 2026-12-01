"""Resolve model sources without loading model tensors."""
import hashlib
import os
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import requests

from .config import load_secrets


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url, path, token, expected=None):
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
        if expected and _hash(part).lower() != expected.lower():
            raise ValueError("Downloaded file SHA256 mismatch")
        part.replace(path)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    except Exception:
        part.unlink(missing_ok=True)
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


BUCKET_PREFIX = "hf-bucket:"


def parse_bucket_source(source):
    """``(bucket_id, path_in_bucket)`` of ``hf-bucket:<owner>/<bucket>/<path/in/bucket>``; no revision."""
    parts = source[len(BUCKET_PREFIX):].split("/", 2)
    if (len(parts) != 3 or not all(parts) or any(c in source for c in "\\\0?#")
            or any(p in (".", "..") for p in parts[2].split("/") + parts[:2])):
        raise ValueError("Invalid Hugging Face bucket source")
    return parts[0] + "/" + parts[1], parts[2]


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
    if target.exists():  # a file of another size is not an earlier copy of this one: leave it alone
        try:
            sizes = [info.size for info in api.get_bucket_paths_info(bucket_id, [remote_path])]
        except Exception as exc:
            raise RuntimeError("Hugging Face bucket lookup failed: " + type(exc).__name__) from None
        if sizes != [target.stat().st_size]:
            raise FileExistsError(f"{target} exists and differs from the bucket file; move it away")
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
            filename = name or selected["name"]
            if Path(filename).name != filename:
                raise ValueError("Invalid destination filename")
        except ValueError:
            raise
        except Exception:
            raise RuntimeError("Civitai metadata request failed") from None
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / filename
        if path.is_file() and _hash(path).lower() == expected.lower():
            return path
        return _download(url, path, token, expected)
    if source.startswith(BUCKET_PREFIX):
        return _download_bucket(source, dest, name, load_secrets()["HF_TOKEN"])
    if source.startswith("hf:"):
        parts = source[3:].split("/", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError("Invalid Hugging Face source")
        repo, sep, rev = parts[1].partition("@")
        if not repo or (sep and not rev) or any(p in ("", ".", "..") for p in parts[2].split("/")):
            raise ValueError("Invalid Hugging Face source")
        revision = rev if sep else "main"
        filename = name or Path(parts[2]).name
        if Path(filename).name != filename:
            raise ValueError("Invalid destination filename")
        dest.mkdir(parents=True, exist_ok=True)
        token = load_secrets()["HF_TOKEN"]
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            url = "https://huggingface.co/" + quote(parts[0], safe="") + "/" + quote(repo, safe="") + "/resolve/" + quote(revision, safe="") + "/" + quote(parts[2], safe="/")
            return _download(url, dest / filename, token)
        try:
            downloaded = Path(hf_hub_download(repo_id=parts[0] + "/" + repo, filename=parts[2], revision=revision, token=token or None, local_dir=dest))
            target = dest / filename
            if downloaded != target:
                _place(downloaded, target)
            return target
        except Exception:
            raise RuntimeError("Hugging Face download failed") from None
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
