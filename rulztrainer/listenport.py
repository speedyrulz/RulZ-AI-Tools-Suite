"""The port the WebUI listens on (webui.py --port, --strict-port). Standard library only."""
from __future__ import annotations

import socket
import sys
import time

STRICT_WAIT = 30.0  # seconds --strict-port waits for its port before it gives up


def port_is_free(host: str, port: int) -> bool:
    """Could the WebUI listen on this port now? Asked the way the server itself binds: on Linux and macOS with
    SO_REUSEADDR, so the connections a WebUI that has just ended leaves behind (the kernel keeps them for a minute)
    do not count, only a program that is listening there. Without it a WebUI restarted while a browser was connected
    found its own port "busy" and moved to the next one, where a reverse proxy (vast.ai's Instance Portal) never looks.
    Windows is asked without it: there the option would let the bind succeed on a port another program listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def free_port(host: str, start: int, tries: int = 10, strict: bool = False, wait: float = STRICT_WAIT,
              sleep=time.sleep) -> int:
    """The port to listen on: `start`, or the next free one after it. strict (--strict-port, behind a reverse proxy
    that only knows `start`): `start` or nothing; a busy port is waited for, then the WebUI ends with an error, which
    the service manager shows, instead of starting where nobody can reach it."""
    if strict:
        waited = 0.0
        while not port_is_free(host, start):
            if waited >= wait:
                raise SystemExit(f"Port {start} is still busy after {int(wait)} s and --strict-port allows no other. "
                                 "Is another RulZ AI Trainer WebUI running here?")
            if not waited:
                print(f"Port {start} is busy, waiting for it (--strict-port)...", flush=True)
            sleep(1.0)
            waited += 1.0
        return start
    for port in range(start, start + tries):
        if port_is_free(host, port):
            return port
        print(f"Port {port} is busy, trying {port + 1}...")
    raise SystemExit(f"No free port in range {start}-{start + tries - 1}")
