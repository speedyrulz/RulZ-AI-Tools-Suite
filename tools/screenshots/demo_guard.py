"""Two checks for the capture scripts: only clear a folder they made, and only talk to a server they started."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

MARK = "rulz-demo-folder.txt"


def own_folder(folder: Path) -> None:
    """Marks a new or empty folder as demo data. Stops when the folder holds anything and has no such mark."""
    if folder.exists() and any(folder.iterdir()) and not (folder / MARK).is_file():
        sys.exit(f"{folder} already holds files that no capture script made. Name a new folder.")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARK).write_text("Demo data of tools/screenshots. The capture scripts clear this folder.\n", encoding="utf-8")


def free_port(port: int) -> None:
    """Stops when a program already answers on the port: its pages would end up in the pictures."""
    with socket.socket() as s:
        s.settimeout(2)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"port {port} is already in use")
