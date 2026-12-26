#!/usr/bin/env python3
"""Asks the real Google Drive the six questions the Fleet's downloads to Drive depend on and Google's documentation
does not answer (docs/fleet-drive-contract.md, section 8). Run by hand, by the user, on this PC:

    python scripts/vast/drive_probe.py setup --client-file "C:\\path\\to\\client_secret_....json"
    python scripts/vast/drive_probe.py run

setup keeps your own Google client (an OAuth client of the type "Desktop app", in a Google Cloud project with the Google
Drive API turned on) and signs in through the browser. Without --client-file it asks for the client ID and the secret,
neither shown while typed. The sign-in is kept where the app looks for it (~/.rulztrainer/google_drive.json).

run answers each check with passed, failed or not clear. It uses small files of its own, in a folder of its own inside
the app's folder "RulZ AI Trainer" in My Drive, and deletes them at the end, also when a check fails. The app's folder
itself stays: the app uses it. Nothing secret is printed: no token, no secret, no upload address."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rulz_drive as rd  # noqa: E402

STEP = 256 * 1024  # Google takes pieces of a multiple of this
CHECKSUM_WAIT = 120.0
TRASH_WAIT = 30.0
PASSED, FAILED, UNCLEAR = "passed", "failed", "not clear"
CHECKS = {
    1: "a session address takes PUTs without a login, from another process",
    2: "an id asked for first is accepted by an upload session",
    3: "more bytes than declared are refused",
    4: "the SHA-256 checksum is there right after the upload",
    5: "a second session, never finished, leaves the finished file as it was",
    6: "a file whose folder was put in the trash counts as in the trash",
}

# The process that sends without a login: it knows the address and which bytes to make, nothing else. It answers with
# the HTTP status, whether a Range header came and its value; never with the address.
PUT_PROGRAM = r'''
import http.client, json, ssl, sys, urllib.parse
job = json.loads(sys.stdin.readline())
parts = urllib.parse.urlsplit(job["address"])
body = bytes(job["seed"] + i & 255 for i in range(251)) * (job["total"] // 251 + 1)
body = body[job["start"]:job["end"]]
try:
    if parts.scheme == "https":
        conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=60, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=60)
    conn.request("PUT", parts.path + "?" + parts.query, body=body, headers={
        "Content-Range": "bytes %d-%d/%d" % (job["start"], job["end"] - 1, job["total"])})
    answer = conn.getresponse()
    print(json.dumps({"status": answer.status, "range": answer.getheader("Range")}))
except Exception as e:
    print(json.dumps({"status": 0, "range": None, "error": type(e).__name__}))
'''
# what a Python process needs of the environment to start and to check Google's certificate: not the home folder
CHILD_ENV = ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATH", "TEMP", "TMP", "LD_LIBRARY_PATH", "SSL_CERT_FILE",
             "SSL_CERT_DIR")


def content(seed: int, total: int) -> bytes:
    """The bytes PUT_PROGRAM makes for a file."""
    return (bytes(seed + i & 255 for i in range(251)) * (total // 251 + 1))[:total]


def put_from_outside(address: str, seed: int, start: int, end: int, total: int) -> dict:
    """PUT bytes start..end of a file of `total` bytes from a separate process: {"status", "range"}. The address goes
    through its stdin; the process gets no token and nothing that says where one is."""
    job = json.dumps({"address": address, "seed": seed, "start": start, "end": end, "total": total}) + "\n"
    try:
        done = subprocess.run([sys.executable, "-I", "-c", PUT_PROGRAM], input=job.encode("ascii"),
                              capture_output=True, timeout=180, env={k: os.environ[k] for k in CHILD_ENV
                                                                     if k in os.environ},
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        answer = json.loads(done.stdout)
        return {"status": int(answer["status"]), "range": answer.get("range")}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return {"status": 0, "range": None}


class Probe:
    """The six checks over one connection. Every id is written down before Google is told to make it, so clean() finds
    all of them."""

    def __init__(self, drive: rd.Drive, *, put=put_from_outside, say=print, sleep=time.sleep, clock=time.monotonic):
        self.drive, self.put, self.say, self.sleep, self.clock = drive, put, say, sleep, clock
        self.results: dict[int, tuple[str, str]] = {}
        self.made: list[tuple[str, str, str]] = []  # (id, name, parent) of all this probe may have made
        self.root = self.folder = ""
        self.login = False  # Google wants a login for PUTs: the other checks are then done with one
        self.whole: tuple[str, str, int, str] | None = None  # the finished file: id, name, size, sha256

    # ------------------------------------------------ steps

    def note(self, check: int, result: str, text: str) -> None:
        self.results[check] = (result, text)

    def new(self, name: str, parent: str) -> str:
        fid = self.drive.new_id()
        self.made.append((fid, name, parent))
        return fid

    def new_folder(self, name: str, parent: str) -> str:
        fid = self.new(name, parent)
        self.drive.call("POST", f"{self.drive.google.api}/files", {"fields": "id"},
                        {"id": fid, "name": name, "mimeType": rd.FOLDER, "parents": [parent]})
        return fid

    def send(self, address: str, seed: int, start: int, end: int, total: int) -> dict:
        """One PUT: from the process without a login, or with this PC's login when Google wants one."""
        if not self.login:
            return self.put(address, seed, start, end, total)
        status, head, _ = self.drive._http("PUT", address, {
            "Authorization": f"Bearer {self.drive.token()}",
            "Content-Range": f"bytes {start}-{end - 1}/{total}"}, content(seed, total)[start:end])
        return {"status": status, "range": head.get("range")}

    def look(self, fid: str) -> dict | None:
        return self.drive.confirm([fid])[fid]

    # ------------------------------------------------ the checks

    def check_1_2(self) -> None:
        """A file of two pieces, for an id asked for first, sent without a login."""
        total, seed, name = STEP + 1000, 1, "whole.bin"
        sha = hashlib.sha256(content(seed, total)).hexdigest()
        fid = self.new(name, self.folder)
        try:
            address = self.drive.open_session(fid, name, self.folder, total)
        except rd.DriveError as e:
            self.note(2, FAILED if e.kind == "refused" else UNCLEAR, e.message)
            raise
        first = self.send(address, seed, 0, STEP, total)
        if first["status"] in (401, 403):
            self.note(1, FAILED, f"Google answered HTTP {first['status']}.")
            self.login = True
            first = self.send(address, seed, 0, STEP, total)
        last = self.send(address, seed, STEP, total, total) if first["status"] == 308 else first
        if not self.login:
            good = (first["status"], last["status"] in (200, 201)) == (308, True)
            text = f"HTTP {first['status']}, then {last['status']}."
            if good and first["range"] != f"bytes=0-{STEP - 1}":
                text += " The first answer did not say that all bytes arrived."
            self.note(1, PASSED if good else UNCLEAR, text)
        seen = self.look(fid)
        if seen is None:
            self.note(2, UNCLEAR, "The upload did not finish, so nothing shows the id.")
            return
        self.whole = (fid, name, total, sha)
        good = (seen["name"], seen["parent"]) == (name, self.folder)
        self.note(2, PASSED if good else FAILED, "The file has the id, the name and the folder it was given." if good
                  else "The file has the id, but another name or folder.")

    def check_3(self) -> None:
        """A session for 256 KiB is given 512 KiB."""
        name = "too_long.bin"
        fid = self.new(name, self.folder)
        address = self.drive.open_session(fid, name, self.folder, STEP)
        answer = self.send(address, 3, 0, 2 * STEP, 2 * STEP)
        seen = self.look(fid)
        if seen is not None:
            self.note(3, FAILED if seen["size"] != STEP else UNCLEAR,
                      f"HTTP {answer['status']}, and a file of {seen['size']} bytes is there.")
        elif 400 <= answer["status"] < 500:
            self.note(3, PASSED, f"HTTP {answer['status']}, and no file is there.")
        else:
            self.note(3, UNCLEAR, f"HTTP {answer['status']}; no file is there.")

    def check_4(self) -> None:
        if self.whole is None:
            return self.note(4, UNCLEAR, "No finished file to ask about.")
        fid, _, size, sha = self.whole
        start, pause = self.clock(), 0.5
        while True:
            seen, waited = self.look(fid), self.clock() - start
            if seen is not None and seen["sha256"]:
                if (seen["sha256"], seen["size"]) != (sha, size):
                    return self.note(4, FAILED, "The checksum or size is not that of the file that was sent.")
                return self.note(4, PASSED, "There at the first look, and right." if pause == 0.5
                                 else f"Right, but only there after about {waited:.0f} seconds.")
            if waited > CHECKSUM_WAIT:
                return self.note(4, FAILED, f"Not there after {CHECKSUM_WAIT:.0f} seconds.")
            self.sleep(pause)
            pause = min(10.0, pause * 2)

    def check_5(self) -> None:
        """Two sessions for one id: the first is finished, the second gets a piece and is left."""
        total, name = STEP + 1000, "twice.bin"
        fid = self.new(name, self.folder)
        one = self.drive.open_session(fid, name, self.folder, total)
        try:
            two = self.drive.open_session(fid, name, self.folder, total)
        except rd.DriveError as e:
            if e.kind != "refused":
                raise
            return self.note(5, PASSED, "Google does not open a second session for the same id.")
        first = self.send(one, 5, 0, total, total)
        sha = hashlib.sha256(content(5, total)).hexdigest()
        if first["status"] not in (200, 201):
            return self.note(5, UNCLEAR, f"The first upload did not finish (HTTP {first['status']}).")
        second = self.send(two, 6, 0, STEP, total)
        for _ in range(8):
            seen = self.look(fid)
            if seen is None or seen["sha256"]:
                break
            self.sleep(2.0)
        if seen is None or seen["size"] != total or (seen["sha256"] and seen["sha256"] != sha):
            return self.note(5, FAILED, f"The finished file changed (HTTP {second['status']} for the second session).")
        self.note(5, PASSED if seen["sha256"] else UNCLEAR, f"The file is as it was (HTTP {second['status']} for the "
                                                           "second session).")

    def check_6(self) -> None:
        inner = self.new_folder("in_the_trash", self.folder)
        name = "inside.bin"
        fid = self.new(name, inner)
        sent = self.send(self.drive.open_session(fid, name, inner, 1000), 7, 0, 1000, 1000)
        seen = self.look(fid)
        if sent["status"] not in (200, 201) or seen is None:
            return self.note(6, UNCLEAR, f"The file could not be made (HTTP {sent['status']}).")
        if seen["trashed"]:
            return self.note(6, UNCLEAR, "The file counted as in the trash before its folder was.")
        self.drive.call("PATCH", f"{self.drive.google.api}/files/{inner}", {"fields": "id"}, {"trashed": True})
        start = self.clock()
        while True:
            seen, waited = self.look(fid), self.clock() - start
            if seen is not None and seen["trashed"]:
                return self.note(6, PASSED, f"After {waited:.0f} seconds.")
            if waited > TRASH_WAIT:
                return self.note(6, FAILED, f"After {TRASH_WAIT:.0f} seconds it still counts as not in the trash."
                                 if seen else "Google says the file is gone.")
            self.sleep(2.0)

    # ------------------------------------------------ all of it

    def clean(self) -> bool:
        """Delete all this probe made, for good, each after Google's answer shows its name and folder. False when
        something may be left."""
        good = True
        for fid, name, parent in reversed(self.made):
            try:
                seen = self.look(fid)
                if seen is None:
                    continue
                if (seen["name"], seen["parent"]) != (name, parent):
                    good = False
                    continue
                self.drive.call("DELETE", f"{self.drive.google.api}/files/{fid}")
            except rd.DriveError as e:
                good = good and e.kind == "gone"
        return good

    def run(self) -> bool:
        """All six checks, then the cleaning up. True when all passed and nothing is left."""
        clean = True
        name = f"probe-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        stopped = ""
        try:
            self.root = self.drive.folder()
            self.folder = self.new_folder(name, self.root)
            for numbers, check in (((1, 2), self.check_1_2), ((4,), self.check_4), ((3,), self.check_3),
                                   ((5,), self.check_5), ((6,), self.check_6)):
                try:
                    check()
                except rd.DriveError as e:
                    for n in numbers:
                        self.results.setdefault(n, (UNCLEAR, e.message))
        except rd.DriveError as e:
            stopped = e.message
        finally:
            clean = self.clean()
        for n, what in CHECKS.items():
            result, text = self.results.get(n, (UNCLEAR, stopped or "Not reached."))
            self.say(f"{n}. {result}: {what}. {text}")
        self.say("The probe's files are deleted again." if clean else
                 f'Some of the probe\'s files may be left: delete the folder "{name}" in "{rd.ROOT_NAME}" in My Drive.')
        if self.results.get(1, ("",))[0] == FAILED:
            self.say("Check 1 failed: a rental cannot send to Drive without a login, so the direct way does not work.")
        return clean and all(self.results.get(n, ("",))[0] == PASSED for n in CHECKS)


def setup(drive: rd.Drive, client_file: str | None, *, ask=getpass.getpass, browser=webbrowser.open, say=print,
          show_address: bool = False) -> bool:
    """Keep the client, sign in through the browser. False when no browser could be opened."""
    if client_file:
        client_id, client_secret = rd.client_from_file(client_file)
    else:
        say("Paste the client ID, then the client secret, each followed by Enter. Neither is shown.")
        client_id, client_secret = ask("Client ID: "), ask("Client secret: ")
    drive.set_client(client_id, client_secret)
    with drive.sign_in() as sign:
        opened = browser(sign.address)
        if show_address:
            say(f"Open this address in a browser on this PC:\n{sign.address}")
        elif not opened:
            say("No browser could be opened: run it again with --show-address and open that address yourself.")
            return False
        say("Waiting for the sign-in in your browser (5 minutes at most) ...")
        sign.wait()
    say("Google Drive is connected. Next: python scripts/vast/drive_probe.py run")
    return True


def main(argv=None, *, drive: rd.Drive | None = None, **steps) -> int:
    ap = argparse.ArgumentParser(prog="drive_probe", description="Checks of the real Google Drive for the Fleet's "
                                                                 "downloads to it.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("setup", help="keep your Google client and sign in through the browser")
    p.add_argument("--client-file", metavar="JSON", help="the file Google gives for download when the client is made; "
                                                         "without it the client ID and secret are asked for")
    p.add_argument("--show-address", action="store_true", help="also print the sign-in page's address")
    sub.add_parser("run", help="the six checks")
    sub.add_parser("disconnect", help="end the sign-in and forget it on this PC")
    args = ap.parse_args(argv)
    drive = drive or rd.Drive()
    try:
        if args.command == "setup":
            return 0 if setup(drive, args.client_file, show_address=args.show_address, **steps) else 1
        if args.command == "disconnect":
            told = drive.disconnect()
            print("Google Drive is disconnected." + ("" if told else " Google could not be told: remove the app's access "
                                                                     "at myaccount.google.com/connections too."))
            return 0
        return 0 if Probe(drive, **steps).run() else 1
    except rd.DriveError as e:
        print(f"Not done: {e.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
