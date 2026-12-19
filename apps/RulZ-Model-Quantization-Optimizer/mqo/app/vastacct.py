"""The vast.ai account, seen from the app: instances, balance, destroy. Standard library only.

This is a second look at the rentals, independent of any job: an instance a job lost track of (the PC slept, the
process was killed) shows here, and can be destroyed here.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from mqo.config import load_secrets

BASE = "https://console.vast.ai/api/v0/"


class VastAccountError(RuntimeError):
    pass


def _key() -> str:
    key = load_secrets()["VAST_API_KEY"]
    if not key:
        raise VastAccountError("VAST_API_KEY is not set (save it in the launcher's Settings > Keys, or put it in the .env file in the program folder)")
    return key


def _call(method: str, path: str, timeout: float = 20):
    req = urllib.request.Request(BASE + path, method=method,
                                 headers={"Authorization": "Bearer " + _key(), "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise VastAccountError(f"vast.ai {method} {path}: HTTP {e.code}") from None
    except (urllib.error.URLError, OSError) as e:
        raise VastAccountError(f"vast.ai {method} {path}: {getattr(e, 'reason', e)}") from None
    try:
        return json.loads(body or b"{}")
    except ValueError:
        raise VastAccountError(f"vast.ai {method} {path}: not JSON") from None


FIELDS = ("id", "label", "gpu_name", "num_gpus", "actual_status", "cur_state", "intended_status", "dph_total",
          "start_date", "status_msg", "machine_id", "geolocation", "disk_space")


def instances() -> list[dict]:
    data = _call("GET", "instances/")
    items = data.get("instances", []) if isinstance(data, dict) else []
    if isinstance(items, dict):
        items = [items]
    return [{k: i.get(k) for k in FIELDS} for i in items if isinstance(i, dict)]


def balance() -> float | None:
    data = _call("GET", "users/current/")
    if isinstance(data, dict):
        for k in ("credit", "balance"):
            if isinstance(data.get(k), (int, float)):
                return float(data[k])
    return None


def destroy(instance_id: int) -> None:
    _call("DELETE", f"instances/{int(instance_id)}/")
