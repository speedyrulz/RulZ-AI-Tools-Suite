"""Detached local reaper: destroys a vast.ai instance if the runner dies or a deadline passes.

Started by ``mqo.remote.vast.run_vast`` right after the instance is created, as
``python -m mqo.remote.reaper --instance ID --pid PID --marker FILE --deadline EPOCH``.
The account key comes from the ``VAST_API_KEY`` environment variable, never from argv.

Marker file: absent or any text means "runner active"; ``destroyed`` means the runner has
destroyed the instance and confirmed it, so the reaper exits without touching the API.
"""
import argparse
import os
import sys
import time

import requests

BASE = "https://console.vast.ai/api/v0/"


def manual_command(instance):
    return f"vastai destroy instance {instance}"


def _headers(key):
    return {"Authorization": "Bearer " + key}


def _gone(instance, key, http):
    """True when GET shows the instance no longer exists (404, empty body, or destroying)."""
    try:
        response = http("GET", BASE + f"instances/{instance}/", headers=_headers(key), timeout=30)
    except Exception:
        return False
    if response.status_code == 404:
        return True
    if response.status_code != 200:
        return False
    try:
        data = response.json()
    except ValueError:
        return False
    if not isinstance(data, dict):
        return False
    info = data.get("instances", data.get("instance", data))
    if isinstance(info, list):
        info = info[0] if info else None
    if "instances" in data and not info:
        return True
    return isinstance(info, dict) and str(info.get("actual_status") or "") in ("destroying", "destroyed")


def destroy_with_retry(instance, key, *, attempts=6, delay=2.0, max_delay=60.0, confirms=3,
                       sleep=time.sleep, http=requests.request, log=print):
    """DELETE the instance with backoff and confirm with GET. Returns True when it is gone."""
    wait = delay
    for attempt in range(1, attempts + 1):
        try:
            response = http("DELETE", BASE + f"instances/{instance}/", headers=_headers(key), timeout=30)
            if response.status_code == 404:
                return True
            if response.status_code < 300:
                for _ in range(confirms):
                    if _gone(instance, key, http):
                        return True
                    sleep(2)
        except Exception:
            pass
        if attempt < attempts:
            log(f"Destroy attempt {attempt} for instance {instance} not confirmed; retrying in {wait:.0f}s")
            sleep(wait)
            wait = min(wait * 2, max_delay)
    log(f"Could not destroy instance {instance}. Destroy it yourself now: {manual_command(instance)}")
    return False


def pid_alive(pid):
    """False only when the process is known to be gone: a wrong False destroys a live rental, while after a
    wrong True the deadline still ends it."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes, k32.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
            return not ok or code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def runner_watch(pid):
    """A function like pid_alive for this one process. On Windows the process is held open from now on: its number then
    cannot pass to another program, which would look like a runner that is still alive."""
    if os.name != "nt":
        return pid_alive
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes, k32.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
    k32.WaitForSingleObject.argtypes, k32.WaitForSingleObject.restype = [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD
    handle = k32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
    if not handle:
        return pid_alive
    return lambda _pid: k32.WaitForSingleObject(handle, 0) != 0  # 0: it has ended; a failed call counts as alive


def _state(marker):
    try:
        with open(marker, encoding="utf-8") as stream:
            return stream.read().strip()
    except OSError:
        return ""


def watch(instance, key, pid, marker, deadline, *, poll=5.0, rounds=20, clock=time.time, sleep=time.sleep,
          alive=pid_alive, destroy=destroy_with_retry, log=print, mono=time.monotonic):
    """Wait for the runner; destroy the instance if it dies or the deadline passes. Returns exit code."""
    latest = mono() + max(0.0, deadline - clock())  # the same moment on a clock nobody can set back
    while True:
        if _state(marker) == "destroyed":
            return 0
        if clock() >= deadline or mono() >= latest:
            reason = "deadline passed"
            break
        if not alive(pid):
            reason = "runner process is gone"
            break
        sleep(poll)
    log(f"Reaper: {reason}; destroying instance {instance}")
    for round_ in range(rounds):
        if destroy(instance, key):
            try:
                with open(marker, "w", encoding="utf-8") as stream:
                    stream.write("destroyed")
            except OSError:
                pass
            return 0
        sleep(min(30 * (round_ + 1), 600))
        if _state(marker) == "destroyed":
            return 0
    log(f"Reaper gave up. Destroy it yourself now: {manual_command(instance)}")
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--deadline", type=float, required=True, help="epoch seconds")
    parser.add_argument("--poll", type=float, default=5.0)
    args = parser.parse_args(argv)
    key = os.environ.get("VAST_API_KEY", "")
    if not key:
        print("VAST_API_KEY is not set", file=sys.stderr)
        return 2
    if not args.instance.isdecimal():
        print("Instance id must be numeric", file=sys.stderr)
        return 2
    return watch(args.instance, key, args.pid, args.marker, args.deadline, poll=args.poll, alive=runner_watch(args.pid))


if __name__ == "__main__":
    sys.exit(main())
