"""Detached local reaper for the start of a Caption on vast.ai run (as the Merger's mqo/remote/reaper.py).

It covers the one stretch the instance's own watchdog can't: from the create call until the app has seen the
watchdog running on the instance. If the app process dies (or the deadline passes) before that, it destroys the
instance: nothing of the user's is on it yet. Once the app writes "armed" (or "done") to the marker file it exits.

    python -m captioner.vast_reaper --instance ID --pid PID --marker FILE --deadline EPOCH

The account key comes from the VAST_API_KEY environment variable, never from argv.
"""
import argparse
import os
import sys
import time

if __package__ in (None, ""):  # run as a file: make the package importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from captioner import vast  # noqa: E402

# The marker file is the handshake with the app: the app writes "active", this writes "watching" when it starts.
# The app writes "armed" once the instance's watchdog runs; this answers "disarmed" and exits (it never destroys
# after that). Before destroying it writes "destroying", then "destroyed". The app goes on only after "disarmed".
STOP_STATES = ("done", "destroyed", "disarmed")
REPLACE_RETRY_S = 3.0   # how long write() retries a swap refused because the other side is reading the marker
REPLACE_STEP_S = 0.05


def pid_alive(pid):
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def state(marker):
    try:
        with open(marker, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def write(marker, text):
    """Write the marker atomically (a file of its own, then swapped in). True when it worked.

    On Windows the swap fails (PermissionError) while the other process has the marker open for reading, which the
    app and the reaper both do every fraction of a second during the handshake: retry that for a few seconds."""
    tmp = f"{marker}.{os.getpid()}.{time.monotonic_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        end = time.monotonic() + REPLACE_RETRY_S
        while True:
            try:
                os.replace(tmp, marker)
                return True
            except PermissionError:
                if time.monotonic() >= end:
                    raise
                time.sleep(REPLACE_STEP_S)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def watch(instance, api, pid, marker, deadline, *, poll=5.0, rounds=20, clock=time.time, sleep=time.sleep,
          alive=pid_alive, log=print):
    """Wait until the app arms the run; destroy the instance if the app dies or the deadline passes first."""
    if state(marker) in ("", "active") and not write(marker, "watching"):
        log("Reaper: the marker file can't be written; the app will not go on")
    while True:
        st = state(marker)
        if st == "armed":
            write(marker, "disarmed")  # from here on this never destroys
            return 0
        if st in STOP_STATES:
            return 0
        if clock() >= deadline:
            reason = "the deadline passed before the instance's watchdog was confirmed"
            break
        if not alive(pid):
            reason = "the app is gone"
            break
        sleep(poll)
    write(marker, "destroying")  # the app sees this (or no "disarmed") and does not go on
    log(f"Reaper: {reason}; destroying instance {instance}")
    for n in range(rounds):
        if api.destroy(instance):
            write(marker, "destroyed")
            log(f"Reaper: instance {instance} destroyed")
            return 0
        sleep(min(30 * (n + 1), 600))
    log(f"Reaper gave up. Destroy instance {instance} on vast.ai now.")
    return 1


def start(instance, key, marker, deadline, log_path):
    """Start the reaper detached from the app (it outlives it). Returns the Popen."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, VAST_API_KEY=key)
    cmd = [sys.executable, "-m", "captioner.vast_reaper", "--instance", str(int(instance)), "--pid", str(os.getpid()),
           "--marker", str(marker), "--deadline", repr(float(deadline))]
    kwargs = dict(stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env, cwd=root, close_fds=True)
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    with open(log_path, "ab") as out:
        return subprocess.Popen(cmd, stdout=out, **kwargs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance", required=True)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--marker", required=True)
    p.add_argument("--deadline", type=float, required=True)
    args = p.parse_args(argv)
    key = os.environ.get("VAST_API_KEY", "")
    if not key or not args.instance.isdecimal():
        print("VAST_API_KEY missing or bad instance id", file=sys.stderr)
        return 2
    return watch(int(args.instance), vast.VastApi(key), args.pid, args.marker, args.deadline)


if __name__ == "__main__":
    sys.exit(main())
