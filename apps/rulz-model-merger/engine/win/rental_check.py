"""rental_check: asks vast.ai which machines are still rented, and destroys one when the user says so.

    python rental_check.py --request <file.json>
    python rental_check.py --destroy <instance id> --label <exact label>

Environment: VAST_API_KEY (the only place the key is read from; it is never printed) and PYTHONPATH=<app>/engine.

--request: {"entries": [{"id", "label", "instances": [ids]}], "namespace": "mqo-rmm-"}. The last line on stdout is
``RULZ_RENTALS {...}``:

* "account": the id of the account the key belongs to, or null when vast.ai did not say.
* "complete": true only when vast.ai sent the whole list of the account's machines: HTTP 200 and every part of it as
  expected. Anything else (an error, HTML, a missing or odd "instances", a count that says more than was sent, another
  page) gives false, and "error" says why. Machines found in an incomplete list are still reported: what is there is
  there, only what is missing proves nothing.
* "entries": for each entry "listed", the live machines with exactly its label, and "known", for each id it knows
  "gone" (vast.ai says so), "alive" or "unknown".
* "strangers": live machines whose label starts with the namespace and is no entry's.

A machine that vast.ai is destroying counts as gone, as in the engine. This script never decides that a rental is over
for good: the app does, from all of this together.

--destroy: reads the machine first and goes on only when it has exactly that label. The last line on stdout is
``RULZ_DESTROY {"ok", "error"}``; ok is true only when vast.ai confirmed that the machine is gone.

Exit code 0 when the line was printed, 2 for a command line it does not know. No key, no answer of vast.ai and no
traceback is ever printed. A check takes at most about two minutes, a destroy up to about ten when vast.ai does not
answer.
"""
from __future__ import annotations

import json
import os
import sys
import time

RENTALS = "RULZ_RENTALS"
DESTROY = "RULZ_DESTROY"
TRIES = 3
TIMEOUT_S = (10, 30)
BUDGET_S = 75.0   # no new request is started after this
# Names under which a list can say how many machines there are, or that more follow.
COUNTS = ("instances_found", "total_instances", "total", "count", "total_count", "num_instances")
MORE = ("next_token", "next_page", "next_cursor", "next", "has_more", "more")


class BadRequest(ValueError):
    pass


def _number(value) -> int | None:
    """An instance or account id as a positive int, or None."""
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _status(info: dict) -> str | None:
    value = info.get("actual_status")
    return value[:40] if isinstance(value, str) and value else None


def _price(info: dict) -> float | None:
    value = info.get("dph_total")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1e6 else None


def _ending(info: dict) -> bool:
    return _status(info) in ("destroying", "destroyed")


def read_list(status: int | None, data: object) -> tuple[list[dict], str | None]:
    """An answer of ``GET instances/`` -> (every machine in it, why it is not the whole list or None)."""
    if status != 200:
        return [], _reason(status)
    if not isinstance(data, dict):
        return [], "vast.ai's list of machines could not be read"
    items = data.get("instances")
    problem = None
    if isinstance(items, dict):   # one machine where a list belongs
        items, problem = [items], "vast.ai's list of machines has an unknown form"
    if not isinstance(items, list):
        return [], "vast.ai's answer has no list of machines"
    found: dict[int, dict] = {}
    for item in items:
        number = _number(item.get("id")) if isinstance(item, dict) else None
        if number is None:
            problem = "vast.ai's list has a machine without a readable id"
            continue
        # A machine nobody labelled has "label": null. Without the field, or with something else in it, the list does
        # not say whose machine this is.
        label = item.get("label", 0)
        if not (label is None or isinstance(label, str)):
            problem = "vast.ai's list has a machine whose label could not be read"
        if number in found and (found[number].get("label") != label or _ending(found[number]) != _ending(item)):
            problem = "vast.ai's list says two different things about one machine"
            if _ending(item):
                continue
        found[number] = item
    if data.get("success") is False or data.get("error"):
        problem = "vast.ai reported an error with its list of machines"
    for name in COUNTS:
        count = data.get(name)
        if count is None:
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count > len(found):
            problem = "vast.ai's list is shorter than the number of machines it gives"
    if any(data.get(name) for name in MORE):
        problem = "vast.ai sent only a part of its list of machines"
    return list(found.values()), problem


def _reason(status: int | None) -> str:
    if status is None:
        return "vast.ai could not be reached"
    if status in (401, 403):
        return f"vast.ai did not accept the API key (HTTP {status})"
    if status == 429:
        return "vast.ai is refusing requests for now because there were too many (HTTP 429)"
    return f"vast.ai answered with an error (HTTP {status})"


class Client:
    """GET requests with a few tries, and one time budget for all of them."""

    def __init__(self, key: str, *, http=None, sleep=time.sleep, clock=time.monotonic):
        import requests
        from mqo.remote import reaper
        self.reaper = reaper
        self.key = key
        self.http = http or requests.request
        self.sleep = sleep
        self.clock = clock
        self.end = clock() + BUDGET_S

    def get(self, path: str) -> tuple[int | None, object]:
        """(HTTP status or None, the parsed JSON or None)."""
        status, data = None, None
        for attempt in range(TRIES):
            if attempt:
                self.sleep(2.0 * attempt)
            if self.clock() >= self.end:
                break
            status, data = None, None
            try:
                response = self.http("GET", self.reaper.BASE + path, headers={"Authorization": "Bearer " + self.key},
                                     timeout=TIMEOUT_S)
                status = int(response.status_code)
            except Exception:   # noqa: BLE001 - its text can hold the key (a header that is not allowed) or an address
                continue
            try:
                data = response.json()
            except Exception:   # noqa: BLE001 - HTML, an empty or a cut answer
                data = None
            if status != 429 and status < 500 and not (status == 200 and data is None):
                break
        return status, data

    def machine(self, number: int) -> tuple[str, dict | None]:
        """("gone" | "alive" | "unknown", what vast.ai says about the machine or None)."""
        status, data = self.get(f"instances/{number}/")

        class Answer:   # the engine's own reading of this answer decides what "gone" is
            status_code = status

            @staticmethod
            def json():
                if data is None:
                    raise ValueError("no JSON")
                return data
        info = data.get("instances", data.get("instance", data)) if isinstance(data, dict) else None
        if isinstance(info, list):
            info = info[0] if info else None
        if not isinstance(info, dict) or not info:
            info = None
        about_it = info is not None and _number(info.get("id")) == number
        if status is not None and self.reaper._gone(number, self.key, lambda *a, **k: Answer):
            if status == 200 and info is not None and not about_it:
                return "unknown", None   # the answer is about another machine, or about none
            return "gone", info
        return ("alive", info) if status == 200 and about_it else ("unknown", None)


def read_request(path: str) -> tuple[list[dict], str]:
    from mqo.remote import vast
    try:
        with open(path, encoding="utf-8-sig") as stream:
            raw = json.load(stream)
    except (OSError, ValueError):
        raise BadRequest("The request file could not be read") from None
    entries, namespace = (raw.get("entries"), raw.get("namespace")) if isinstance(raw, dict) else (None, None)
    if not isinstance(entries, list) or not isinstance(namespace, str) or not namespace.startswith("mqo-"):
        raise BadRequest("The request file has an unknown form")
    out = []
    for entry in entries:
        entry = entry if isinstance(entry, dict) else {}
        known = entry.get("instances", [])
        numbers = [_number(n) for n in known] if isinstance(known, list) else [None]
        label = entry.get("label")
        if (not isinstance(entry.get("id"), str) or not isinstance(label, str) or not vast.LABEL.fullmatch(label)
                or None in numbers):
            raise BadRequest("The request file has a rental without a readable id, label or instance id")
        out.append({"id": entry["id"], "label": label, "instances": list(dict.fromkeys(numbers))})
    return out, namespace


def check(entries: list[dict], namespace: str, client: Client) -> dict:
    status, data = client.get("users/current/")
    account = _number(data.get("id")) if status == 200 and isinstance(data, dict) else None
    status, data = client.get("instances/")
    machines, problem = read_list(status, data)
    live = {_number(m["id"]): m for m in machines if not _ending(m)}

    def shown(number: int) -> dict:
        return {"id": number, "status": _status(live[number]), "dph": _price(live[number])}

    out = []
    for entry in entries:
        known = []
        for number in entry["instances"]:
            # A machine in the list is there, whatever the question about it alone would give.
            known.append({"id": number, "state": "alive" if number in live else client.machine(number)[0]})
        out.append({"id": entry["id"], "listed": [shown(n) for n in live if live[n].get("label") == entry["label"]],
                    "known": known})
    labels = {entry["label"] for entry in entries}
    strangers = [{**shown(n), "label": m["label"]} for n, m in live.items()
                 if isinstance(m.get("label"), str) and m["label"].startswith(namespace) and m["label"] not in labels]
    error = problem
    if error is None and account is None:
        error = "vast.ai did not say which account the API key belongs to"
    return {"account": account, "complete": problem is None, "error": error, "entries": out, "strangers": strangers}


def destroy(number: int, label: str, client: Client, *, destroy_with_retry=None) -> dict:
    from mqo.remote import vast

    def no(error: str) -> dict:
        return {"ok": False, "error": error}

    if not vast.LABEL.fullmatch(label):
        return no("This is not a label the quantization engine gives; nothing was destroyed")
    state, info = client.machine(number)
    if state == "unknown":
        return no(f"vast.ai did not say what instance {number} is, so nothing was destroyed; try again")
    if info is None:
        return no(f"vast.ai has no instance {number} for this API key (it may be gone already); nothing was destroyed")
    if info.get("label") != label:
        return no(f"Instance {number} does not have the label {label}; nothing was destroyed")
    with vast._no_interrupts():
        done = (destroy_with_retry or client.reaper.destroy_with_retry)(
            number, client.key, log=lambda text: print(text, file=sys.stderr, flush=True))
    return {"ok": True, "error": None} if done else no(
        f"vast.ai did not confirm that instance {number} is gone. Destroy it yourself now: "
        f"{client.reaper.manual_command(number)}")


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--request":
        mark, failed = RENTALS, {"account": None, "complete": False, "error": None, "entries": [], "strangers": []}
    elif len(argv) == 4 and argv[0] == "--destroy" and argv[2] == "--label" and _number(argv[1]):
        mark, failed = DESTROY, {"ok": False, "error": None}
    else:
        print("usage: rental_check.py --request <file.json> | --destroy <instance id> --label <label>", file=sys.stderr)
        return 2
    try:
        key = os.environ.get("VAST_API_KEY", "").strip()
        if mark == RENTALS:
            entries, namespace = read_request(argv[1])
            failed["entries"] = [{"id": e["id"], "listed": [], "known": [{"id": n, "state": "unknown"} for n in e["instances"]]}
                                 for e in entries]
        if not key:
            result = {**failed, "error": "There is no vast.ai API key"}
        elif mark == RENTALS:
            result = check(entries, namespace, Client(key))
        else:
            result = destroy(_number(argv[1]), argv[3], Client(key))
    except BadRequest as exc:
        result = {**failed, "error": str(exc)}
    except KeyboardInterrupt:
        result = {**failed, "error": "The check was stopped"}
    except Exception as exc:   # noqa: BLE001 - the type only: its text and traceback can hold the key
        result = {**failed, "error": f"The check failed ({type(exc).__name__})"}
    print(mark + " " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
