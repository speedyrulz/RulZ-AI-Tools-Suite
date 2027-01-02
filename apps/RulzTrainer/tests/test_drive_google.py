"""scripts/vast/rulz_drive.py and drive_probe.py against a Google that runs here: the sign-in, the file it is kept in,
folders, upload sessions, what Google says it holds, errors, and that no secret gets into a text, a log or a file it does
not belong in. No connection leaves this PC (any other than to 127.0.0.1 fails the test) and no browser is opened.
FakeGoogle is used by test_drive_agent.py, test_drive_lend.py and others too."""
import base64
import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import drive_probe  # noqa: E402
import rulz_drive as rd  # noqa: E402

CLIENT = "123456-abcdef.apps.googleusercontent.com"
SECRET = "GOCSPX-CLIENTSECRETVALUE"
REFRESH = "1//REFRESHTOKENVALUE"
SECRETS = ("CLIENTSECRETVALUE", "REFRESHTOKENVALUE", "ACCESSTOKENVALUE", "SESSIONVALUE", "AUTHCODEVALUE")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def leaks(text: str) -> list[str]:
    return [s for s in SECRETS if s in text]


@pytest.fixture(autouse=True)
def only_this_pc(monkeypatch):
    """Any connection but one to this PC fails the test."""
    real = socket.socket.connect

    def connect(self, address):
        assert address[0] in ("127.0.0.1", "::1"), f"a test tried to reach {address[0]}"
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


class FakeGoogle:
    """Google's token, Drive and upload addresses, and the public download address, as far as rulz_drive uses them.
    files: what "Drive" holds. requests: [(method, path without the query, query, headers, body)] of everything asked.

    A test's rental gets rulz_drive's real address; here(address) is the same one at this server."""

    def __init__(self):
        self.files, self.sessions, self.requests = {}, {}, []
        self.refresh, self.access, self.tokens = REFRESH, set(), 0
        self.user = "1001"  # the account that signs in next, and the one of every file that is added
        self.signed = {REFRESH: "1001"}  # refresh token -> its account
        self.over = set()  # refresh tokens that Google ended
        self.owner = {}  # access token -> its account
        self.codes = {}  # code -> (challenge, redirect address)
        self.token_error = None  # (status, error word) for every token request
        self.scope = rd.SCOPE
        self.faults = []  # (method, start of the path, answers left, status, reason or headers)
        self.put_faults = []  # for the next data PUTs, in order: None (as usual), ("drop", bytes kept), ("keep", bytes
        #                       kept, and 308), (status, reason)
        self.checksum_after = 0  # looks at a file before its checksum is said
        self.location = None  # another Location for new sessions
        self.quota = {"limit": str(10 ** 12), "usage": "5"}
        self.putlogin = False  # PUTs want a login
        self.accept_longer = False
        self.next = 0
        self.lost = []  # [method, end of the path, how often]: it is done, but the answer does not arrive
        self.withhold = 0  # looks at the public address that a shared file is not handed out for
        self.media_faults = []  # for the next downloads with the sign-in, in order: None, or the bytes before a drop
        self.spoil_copies = False  # a copy gets other bytes than its file
        self.lock = threading.RLock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def handle_any(self):
                fake.handle(self)

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = handle_any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda *a: None
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.google = rd.Google(sign_in=f"{self.base}/auth", token=f"{self.base}/token", revoke=f"{self.base}/revoke",
                                api=f"{self.base}/drive/v3", upload=f"{self.base}/upload/drive/v3/files",
                                lent=f"{self.base}/download")

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ---------------------------------------- answers

    def drop(self, h):
        h.close_connection = True
        h.connection.close()

    def answer(self, h, status, data=None, headers=None):
        body = data if isinstance(data, bytes) else b"" if data is None else json.dumps(data).encode()
        if getattr(h, "lose", False):
            return self.drop(h)
        h.send_response(status)
        for k, v in (headers or {}).items():
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def error(self, h, status, reason):
        self.answer(h, status, {"error": {"code": status, "message": f"SESSIONVALUE {reason} https://x/ACCESSTOKENVALUE",
                                          "errors": [{"domain": "global", "reason": reason, "message": "m"}]}})

    def handle(self, h):
        parts = urllib.parse.urlsplit(h.path)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
        if h.command == "PUT":
            return self.put(h, parts, query)
        body = h.rfile.read(int(h.headers.get("Content-Length") or 0))
        with self.lock:
            self.requests.append((h.command, parts.path, query, dict(h.headers), body))
            for f in self.faults:
                if f[0] == h.command and parts.path.startswith(f[1]) and f[2] > 0:
                    f[2] -= 1
                    if isinstance(f[4], dict):
                        return self.answer(h, f[3], {}, f[4])
                    return self.error(h, f[3], f[4])
            if parts.path == "/token":
                return self.token(h, dict(urllib.parse.parse_qsl(body.decode())))
            if parts.path == "/revoke":
                self.refresh = None
                return self.answer(h, 200, {})
            if parts.path == "/download":
                return self.public(h, query)
            if h.headers.get("Authorization", "")[7:] not in self.access:
                return self.error(h, 401, "authError")
            for f in self.lost:
                if f[0] == h.command and parts.path.endswith(f[1]) and f[2] > 0:
                    f[2] -= 1
                    h.lose = True
            h.account = self.owner.get(h.headers["Authorization"][7:], "1001")
            self.api(h, parts.path, query, json.loads(body) if body else {})

    def fault(self, method, path, count, status, reason=""):
        self.faults.append([method, path, count, status, reason])

    def token(self, h, form):
        if self.token_error:
            return self.answer(h, self.token_error[0], {"error": self.token_error[1], "error_description": REFRESH})
        if form.get("client_id") != CLIENT or form.get("client_secret") != SECRET:
            return self.answer(h, 401, {"error": "invalid_client"})
        out = {"token_type": "Bearer", "expires_in": 3599, "scope": self.scope}
        if form["grant_type"] == "authorization_code":
            challenge, redirect = self.codes.pop(form["code"], (None, None))
            digest = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).decode().rstrip("=")
            if challenge != digest or redirect != form["redirect_uri"]:
                return self.answer(h, 400, {"error": "invalid_grant"})
            self.refresh = out["refresh_token"] = REFRESH if self.user == "1001" else f"{REFRESH}_{self.user}"
            self.signed[self.refresh] = account = self.user
        elif self.refresh not in self.signed or form["refresh_token"] not in self.signed or form["refresh_token"] in self.over:
            return self.answer(h, 400, {"error": "invalid_grant"})
        else:
            account = self.signed[form["refresh_token"]]
        self.tokens += 1
        out["access_token"] = f"ya29.ACCESSTOKENVALUE{self.tokens}"
        self.access.add(out["access_token"])
        self.owner[out["access_token"]] = account
        self.answer(h, 200, out)

    # ---------------------------------------- Drive

    def trashed(self, fid):
        row = self.files.get(fid)
        return bool(row) and (row["trashed"] or self.trashed(row["parent"]))

    def view(self, fid, look=False, fields=""):
        """Google's row of a file. Of the marks and the time it is told only when fields names them, as at Google."""
        row = self.files[fid]
        out = {"id": fid, "name": row["name"], "parents": [row["parent"]], "trashed": self.trashed(fid),
               "mimeType": row["type"]}
        if row["type"] != rd.FOLDER:
            out["size"] = str(len(row["data"]))
            if row["looks"] >= self.checksum_after:
                out["sha256Checksum"] = sha(row["data"])
            row["looks"] += look
        if "appProperties" in fields and row["props"]:
            out["appProperties"] = dict(row["props"])
        if "createdTime" in fields:
            out["createdTime"] = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(row["created"]))
        return out

    def add(self, fid, name, parent, kind, data=b"", props=None):
        self.files[fid] = {"name": name, "parent": parent, "type": kind, "data": data, "trashed": False, "looks": 0,
                           "props": props or {}, "shared": False, "created": time.time(), "owner": self.user}

    def api(self, h, path, query, body):
        if path == "/drive/v3/files/generateIds":
            first, self.next = self.next + 1, self.next + int(query["count"])
            return self.answer(h, 200, {"ids": [f"file_id_{n:06d}" for n in range(first, self.next + 1)],
                                        "space": "drive"})
        if path == "/drive/v3/about":
            if query["fields"] == "user(permissionId)":
                return self.answer(h, 200, {"user": {"permissionId": h.account}})
            return self.answer(h, 200, {"storageQuota": self.quota})
        if path == "/upload/drive/v3/files" and h.command == "POST":
            return self.session(h, query, body)
        if path == "/drive/v3/files" and h.command == "POST":
            if body["id"] in self.files:
                return self.error(h, 409, "fileIdInUse")
            parent = (body.get("parents") or ["my_drive"])[0]
            if parent != "my_drive" and parent not in self.files:
                return self.error(h, 404, "notFound")
            self.add(body["id"], body["name"], parent, body["mimeType"], props=body.get("appProperties"))
            return self.answer(h, 200, {"id": body["id"]})
        if path == "/drive/v3/files":
            return self.answer(h, 200, self.listing(query, h.account))
        action = re.fullmatch(r"/drive/v3/files/([^/]+)/(copy|permissions)", path)
        fid = action.group(1) if action else path.rsplit("/", 1)[1]
        if fid not in self.files or self.files[fid]["owner"] != h.account:
            return self.error(h, 404, "notFound")
        if action:
            assert h.command == "POST"
            return self.copy(h, fid, body) if action.group(2) == "copy" else self.share(h, fid, body)
        if h.command == "GET" and query.get("alt") == "media":
            return self.media(h, fid)
        if h.command == "GET":
            return self.answer(h, 200, self.view(fid, look=True, fields=query.get("fields", "")))
        if h.command == "PATCH":
            assert set(body) == {"trashed"}, "an existing file is never changed"
            self.files[fid]["trashed"] = body["trashed"]
            return self.answer(h, 200, {"id": fid})
        self.delete(fid)
        self.answer(h, 204)

    def copy(self, h, fid, body):
        """files.copy: a new private file, with the marks of its source below its own."""
        assert set(body) <= {"id", "name", "parents", "appProperties"}
        if body["id"] in self.files:
            return self.error(h, 409, "fileIdInUse")
        if body["parents"][0] not in self.files:
            return self.error(h, 404, "notFound")
        source = self.files[fid]
        self.add(body["id"], body["name"], body["parents"][0], source["type"],
                 source["data"][::-1] + b"!" if self.spoil_copies else source["data"],
                 {**source["props"], **(body.get("appProperties") or {})})
        self.answer(h, 200, {"id": body["id"]})

    def share(self, h, fid, body):
        assert body == {"type": "anyone", "role": "reader", "allowFileDiscovery": False}
        self.files[fid]["shared"] = True
        self.answer(h, 200, {"id": "anyoneWithLink"})

    def shared(self) -> list[str]:
        """The ids of the files anyone could download now."""
        return [fid for fid, row in self.files.items() if row["shared"]]

    def here(self, address: str) -> str:
        """A lent file's address (rulz_drive.lent_address) at this server."""
        assert rd.lent_address_ok(address), address
        return self.google.lent + address[address.index("?"):]

    def public(self, h, query):
        """The public address. A file that is not there or not shared: 200 and a page of HTML, not a 404."""
        assert "Authorization" not in h.headers and "Cookie" not in h.headers
        row = self.files.get(query.get("id"))
        if row is None or not row["shared"] or self.withhold > 0:
            self.withhold -= bool(row and row["shared"])
            return self.answer(h, 200, b"<html>Sign in</html>", {"Content-Type": "text/html; charset=utf-8"})
        self.bytes(h, row["data"])

    def media(self, h, fid):
        self.bytes(h, self.files[fid]["data"], self.media_faults.pop(0) if self.media_faults else None)

    def bytes(self, h, data, keep=None):
        """data, or the part a Range asks for. keep: the connection drops after so many bytes of the answer."""
        asked = re.fullmatch(r"bytes=(\d+)-(\d*)", h.headers.get("Range") or "")
        first, last = (int(asked.group(1)), int(asked.group(2) or len(data) - 1)) if asked else (0, len(data) - 1)
        last = min(last, len(data) - 1)
        part = data[first:last + 1]
        head = {"Content-Type": "application/octet-stream"}
        if asked:
            head["Content-Range"] = f"bytes {first}-{last}/{len(data)}"
        if keep is None:
            return self.answer(h, 206 if asked else 200, part, head)
        h.send_response(206 if asked else 200)
        for k, v in {**head, "Content-Length": str(len(part))}.items():
            h.send_header(k, v)
        h.end_headers()
        h.wfile.write(part[:keep])
        h.wfile.flush()
        self.drop(h)

    def delete(self, fid):
        for child in [c for c, row in self.files.items() if row["parent"] == fid]:
            self.delete(child)
        self.files.pop(fid, None)

    def listing(self, query, account="1001"):
        q, fields = query["q"], query.get("fields", "")
        marks = re.findall(r"key='(\w+)' and value='([\w-]+)'", q)
        some = any if " or " in q else all
        found = [f for f, row in self.files.items() if not marks or some(row["props"].get(k) == v for k, v in marks)]
        rows = [self.view(f, look=True, fields=fields) for f in found if self.files[f]["owner"] == account]
        parent = re.search(r"'([^']+)' in parents", q)
        if parent:
            rows = [r for r in rows if r["parents"] == [parent.group(1)]]
        if "mimeType = " in q:
            rows = [r for r in rows if r["mimeType"] == rd.FOLDER]
        if "trashed = false" in q:
            rows = [r for r in rows if not r["trashed"]]
        name = re.search(r"name = '((?:[^'\\]|\\.)*)'", q)
        if name:
            rows = [r for r in rows if r["name"] == re.sub(r"\\(.)", r"\1", name.group(1))]
        at = int(query.get("pageToken") or 0)
        size = min(int(query.get("pageSize") or 100), getattr(self, "page", 1000))
        out = {"files": rows[at:at + size]}
        if at + size < len(rows):
            out["nextPageToken"] = str(at + size)
        return out

    # ---------------------------------------- upload sessions

    def session(self, h, query, body):
        assert query["uploadType"] == "resumable"
        if body["id"] in self.files:
            return self.error(h, 409, "fileIdInUse")
        if body["parents"][0] not in self.files:
            return self.error(h, 404, "notFound")
        key = f"SESSIONVALUE{len(self.sessions) + 1}"
        self.sessions[key] = {"id": body["id"], "name": body["name"], "parent": body["parents"][0], "data": b"",
                              "props": body.get("appProperties"),
                              "size": int(h.headers["X-Upload-Content-Length"]), "state": "open"}
        self.answer(h, 200, None, {"Location": self.location or
                                   f"{self.google.upload}?uploadType=resumable&upload_id={key}"})

    def put(self, h, parts, query):
        length = int(h.headers.get("Content-Length") or 0)
        content_range = h.headers.get("Content-Range")
        with self.lock:
            self.requests.append(("PUT", parts.path, query, dict(h.headers), b""))
            fault = self.put_faults.pop(0) if self.put_faults and (length or not content_range) else None
        if fault and fault[0] == "drop":
            data = h.rfile.read(min(length, fault[1]))
            with self.lock:
                self.sessions[query["upload_id"]]["data"] += data
            h.close_connection = True
            h.connection.close()
            return
        data = h.rfile.read(length)
        with self.lock:
            s = self.sessions.get(query.get("upload_id"))
            if fault and fault[0] != "keep":
                return self.error(h, *fault)
            if s is None or s["state"] == "gone":
                return self.error(h, 404, "notFound")
            if self.putlogin and h.headers.get("Authorization", "")[7:] not in self.access:
                return self.error(h, 401, "authError")
            m = re.fullmatch(r"bytes (?:(\d+)-(\d+)|\*)/(\d+)", content_range or "")
            if content_range and int(m.group(3)) != s["size"]:
                if not self.accept_longer:
                    return self.error(h, 400, "badRequest")
                s["size"] = int(m.group(3))
            if data and s["state"] == "open":
                assert int(m.group(1)) == len(s["data"]) and int(m.group(2)) - int(m.group(1)) + 1 == length
                assert length % (256 * 1024) == 0 or int(m.group(2)) + 1 == s["size"], "a piece of an odd size"
                s["data"] += data if fault is None else data[:fault[1]]
            whole = len(s["data"]) == s["size"] and (s["size"] or not content_range)
            if s["state"] == "open" and whole:
                if s["id"] in self.files:  # another session finished it: an existing file is never changed
                    return self.error(h, 409, "fileIdInUse")
                self.add(s["id"], s["name"], s["parent"], "application/octet-stream", s["data"], s["props"])
                s["state"] = "done"
            if s["state"] == "done":
                return self.answer(h, 200, {"id": s["id"], "name": s["name"]})
            self.answer(h, 308, None, {"Range": f"bytes=0-{len(s['data']) - 1}"} if s["data"] else None)

    def path_of(self, fid) -> str:
        row = self.files[fid]
        return (self.path_of(row["parent"]) + "/" if row["parent"] in self.files else "") + row["name"]

    def paths(self) -> list[str]:
        return sorted(self.path_of(f) for f, row in self.files.items())


@pytest.fixture
def google():
    fake = FakeGoogle()
    yield fake
    fake.close()


def connected(google, path) -> rd.Drive:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"client_id": CLIENT, "client_secret": SECRET, "refresh_token": REFRESH}))
    return rd.Drive(path, google=google.google, sleep=lambda s: None)


@pytest.fixture
def drive(google, tmp_path):
    return connected(google, tmp_path / "home" / "google_drive.json")


def upload(google, up, data):
    """The bytes into an upload session, as the instance sends them."""
    request = urllib.request.Request(up.address, data=data, method="PUT", headers={
        "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"})
    with urllib.request.urlopen(request) as answer:
        assert answer.status == 200


def put_file(google, drive, path, data):
    up = drive.begin(path, len(data), sha(data))
    upload(google, up, data)
    return up


# ---------------------------------------------------------------- the client and the file


def test_the_top_level_needs_the_standard_library_only():
    code = "import sys; sys.path.insert(0, sys.argv[1]); import rulz_drive; " \
           "print([m for m in sys.modules if m.split('.')[0] in ('rulztrainer', 'rulz_remote', 'psutil', 'yaml')])"
    import subprocess

    done = subprocess.run([sys.executable, "-I", "-c", code, str(REPO / "scripts" / "vast")], capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr


def test_the_client_is_checked_and_another_one_ends_the_sign_in(drive):
    for bad in (("x", SECRET), (CLIENT, "short"), (CLIENT, "has a space in it"), ("a b.apps.googleusercontent.com", SECRET)):
        with pytest.raises(rd.DriveError) as e:
            drive.set_client(*bad)
        assert e.value.kind == "local" and not leaks(str(e.value))
    drive.set_client(f" {CLIENT}\n", SECRET)
    assert drive.status()["state"] == "ready"  # the same client: still signed in
    drive.set_client("999-other.apps.googleusercontent.com", SECRET)
    assert drive.status() == {"state": "off", "client": True, "folder_url": ""}
    with pytest.raises(rd.DriveError) as e:
        drive.token()
    assert e.value.kind == "signed_out"


def test_the_client_file_google_gives_is_read(tmp_path):
    f = tmp_path / "client.json"
    f.write_text(json.dumps({"installed": {"client_id": CLIENT, "client_secret": SECRET}}))
    assert rd.client_from_file(f) == (CLIENT, SECRET)
    for text in ('{"web": {"client_id": "x", "client_secret": "GOCSPX-CLIENTSECRETVALUE"}}', "[]", "GOCSPX-CLIENTSECRETVALUE"):
        f.write_text(text)
        with pytest.raises(rd.DriveError) as e:
            rd.client_from_file(f)
        assert e.value.kind == "local" and not leaks("".join(traceback.format_exception(e.value)))
    with pytest.raises(rd.DriveError):
        rd.client_from_file(tmp_path / "none.json")


def test_the_file_is_written_whole_and_for_the_owner_only(tmp_path):
    path = tmp_path / "new" / "google_drive.json"
    d = rd.Drive(path)
    d.set_client(CLIENT, SECRET)
    assert json.loads(path.read_text()) == {"client_id": CLIENT, "client_secret": SECRET}
    assert not list(path.parent.glob("*.tmp")) and not list(path.parent.glob(".*.tmp"))
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o777 == 0o700
    path.write_text("{torn")
    with pytest.raises(rd.DriveError, match="damaged"):  # not "off": the sign-in in it may still be good at Google
        d.status()


def test_two_programs_changing_the_file_lose_nothing(tmp_path):
    path = tmp_path / "google_drive.json"

    def work(n):
        d = rd.Drive(path)  # an object of its own, as another program has
        for i in range(8):
            d._change(lambda data: data.update({f"k{n}_{i}": 1}))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(json.loads(path.read_text())) == 32


# ---------------------------------------------------------------- the sign-in


@pytest.fixture
def fresh(google, tmp_path):
    d = rd.Drive(tmp_path / "home" / "google_drive.json", google=google.google, sleep=lambda s: None)
    d.set_client(CLIENT, SECRET)
    return d


def browse(google, sign, **change):
    """What the browser does after the user allowed it: back to the listener with a code. (status, page)."""
    asked = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(sign.address).query).items()}
    google.codes["AUTHCODEVALUE"] = (asked["code_challenge"], asked["redirect_uri"])
    query = {"code": "AUTHCODEVALUE", "state": asked["state"], **change}
    return get(asked["redirect_uri"] + "/?" + urllib.parse.urlencode({k: v for k, v in query.items() if v is not None}))


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def port_of(sign):
    return urllib.parse.urlsplit(sign._redirect).port


def closed(sign):
    with socket.socket() as s:
        s.settimeout(3)
        return s.connect_ex(("127.0.0.1", port_of(sign))) != 0


def test_a_sign_in_keeps_the_refresh_token_and_closes_the_listener(google, fresh, capfd):
    sign = fresh.sign_in()
    assert fresh.status()["state"] == "waiting" and sign._server.server_address[0] == "127.0.0.1"
    asked = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(sign.address).query).items()}
    assert (asked["scope"], asked["code_challenge_method"], asked["response_type"], asked["access_type"]) == (
        rd.SCOPE, "S256", "code", "offline")
    assert re.fullmatch(r"http://127\.0\.0\.1:\d+", asked["redirect_uri"]) and len(asked["state"]) >= 32
    assert SECRET not in sign.address and sign._verifier not in sign.address
    status, page = browse(google, sign)
    assert status == 200 and "connected" in page and not leaks(page)
    assert sign.wait(10) and sign.state == "done" and closed(sign)
    assert fresh.status() == {"state": "ready", "client": True, "folder_url": ""}
    assert json.loads(fresh.path.read_text())["refresh_token"] == REFRESH
    assert fresh.token().startswith("ya29.") and google.tokens == 1  # the sign-in's own access token is used
    assert not leaks("".join(capfd.readouterr())) and not leaks(repr(sign) + repr(fresh) + json.dumps(fresh.status()))


def test_a_wrong_state_an_icon_and_a_second_answer_change_nothing(google, fresh):
    sign = fresh.sign_in()
    assert get(f"http://127.0.0.1:{port_of(sign)}/favicon.ico")[0] == 404
    for state in ("wrong", "", None, "\u00e9"):
        assert browse(google, sign, state=state)[0] == 400
    assert sign.state == "waiting" and "refresh_token" not in json.loads(fresh.path.read_text())
    sign._claimed = True  # an answer is being worked on: another with the right state is late
    assert browse(google, sign)[0] == 400
    sign._claimed = False
    assert browse(google, sign)[0] == 200 and sign.wait(10)


def test_an_idle_connection_does_not_hold_the_listener_up(google, fresh):
    sign = fresh.sign_in()
    with socket.create_connection(("127.0.0.1", port_of(sign))):  # a browser opens some it never uses
        assert browse(google, sign)[0] == 200
        assert sign.wait(10)


@pytest.mark.parametrize("change, words", [
    ({"code": None, "error": "access_denied"}, "not allowed"), ({"code": "stolen"}, "did not accept"),
    ({"code": None}, "could not be used")])
def test_a_sign_in_that_fails_says_so_and_keeps_what_was_there(google, fresh, change, words):
    fresh._change(lambda d: d.update(refresh_token="1//OLDER"))
    sign = fresh.sign_in()
    status, page = browse(google, sign, **change)
    assert words in page and not leaks(page)
    with pytest.raises(rd.DriveError, match=words):
        sign.wait(10)
    assert closed(sign) and json.loads(fresh.path.read_text())["refresh_token"] == "1//OLDER"


def test_a_sign_in_without_the_box_ticked_is_refused(google, fresh):
    google.scope = "openid"
    sign = fresh.sign_in()
    browse(google, sign)
    with pytest.raises(rd.DriveError, match="ticked"):
        sign.wait(10)
    assert fresh.status()["state"] == "off"


def test_a_sign_in_ends_by_itself_by_close_and_by_the_next_one(google, fresh, monkeypatch):
    monkeypatch.setattr(rd, "SIGN_IN_LIMIT", 0.2)
    sign = fresh.sign_in()
    with pytest.raises(rd.DriveError, match="too long"):
        sign.wait(10)
    assert closed(sign)
    monkeypatch.setattr(rd, "SIGN_IN_LIMIT", 300.0)
    first = fresh.sign_in()
    assert first.wait(0.01) is False
    second = fresh.sign_in()
    assert first.state == "failed" and closed(first) and second.state == "waiting"
    with second:
        pass
    assert second.state == "failed" and closed(second) and fresh.status()["state"] == "off"


def test_a_sign_in_cancelled_while_google_is_asked_keeps_nothing(google, fresh, monkeypatch):
    sign = fresh.sign_in()
    real = rd.Drive._form

    def slow(self, url, fields):
        out = real(self, url, fields)
        sign._closed = True  # closed between Google's answer and the file
        return out

    monkeypatch.setattr(rd.Drive, "_form", slow)
    browse(google, sign)
    with pytest.raises(rd.DriveError):
        sign.wait(10)
    assert "refresh_token" not in json.loads(fresh.path.read_text())


def test_disconnect_withdraws_the_token_also_when_google_is_away(google, drive):
    drive.folder("a")
    assert drive.disconnect() is True and google.refresh is None
    data = json.loads(drive.path.read_text())
    assert data == {"client_id": CLIENT, "client_secret": SECRET} and drive.status()["state"] == "off"
    d = connected(google, drive.path)
    google.fault("POST", "/revoke", 99, 503)
    assert d.disconnect() is False and "refresh_token" not in json.loads(d.path.read_text())


# ---------------------------------------------------------------- tokens and errors


def test_a_token_is_used_until_google_refuses_it_and_the_file_is_read_each_time(google, drive):
    first = drive.token()
    assert drive.token() == first and google.tokens == 1
    google.access.clear()  # ended early
    assert drive.confirm(["file_id_none"]) == {"file_id_none": None} and google.tokens == 2
    drive._change(lambda d: d.pop("refresh_token"))  # another program signed out
    with pytest.raises(rd.DriveError) as e:
        drive.token()
    assert e.value.kind == "signed_out"


def test_a_sign_in_google_ended_is_kept_as_again_until_the_next_one(google, drive):
    google.refresh = "1//another"
    with pytest.raises(rd.DriveError) as e:
        drive.folder()
    assert (e.value.kind, e.value.waits) == ("signed_out", True)
    assert rd.Drive(drive.path).status()["state"] == "again"  # every program sees it
    google.refresh = REFRESH
    sign = drive.sign_in()
    browse(google, sign)
    assert sign.wait(10) and drive.status()["state"] == "ready"


@pytest.mark.parametrize("status, word, kind", [
    (400, "invalid_grant", "signed_out"), (401, "invalid_client", "signed_out"), (401, "deleted_client", "signed_out"),
    (400, "admin_policy_enforced", "refused"), (400, "invalid_request", "refused"), (503, "x", "offline"), (429, "x", "rate")])
def test_token_errors_have_a_kind(google, drive, status, word, kind):
    google.token_error = (status, word)
    with pytest.raises(rd.DriveError) as e:
        drive.token()
    assert e.value.kind == kind and not leaks("".join(traceback.format_exception(e.value)))


@pytest.mark.parametrize("status, reason, kind", [
    (403, "storageQuotaExceeded", "quota"), (403, "userRateLimitExceeded", "rate"), (429, "rateLimitExceeded", "rate"),
    (500, "backendError", "offline"), (503, "x", "offline"), (401, "authError", "signed_out"), (404, "notFound", "gone"),
    (410, "x", "gone"), (403, "domainPolicy", "refused"), (400, "badRequest", "refused"),
    (403, "accessNotConfigured", "refused"), (302, {"Location": "https://example.com/ACCESSTOKENVALUE"}, "refused")])
def test_errors_have_a_kind_and_a_text_without_google_s_own(google, drive, status, reason, kind):
    google.fault("GET", "/drive/v3/files/generateIds", 99, status, reason)
    with pytest.raises(rd.DriveError) as e:
        drive.new_id()
    assert e.value.kind == kind and e.value.waits == (kind in ("quota", "rate", "offline", "signed_out"))
    assert not leaks("".join(traceback.format_exception(e.value)))


def test_a_short_trouble_is_asked_again(google, drive):
    google.fault("GET", "/drive/v3/files/generateIds", 2, 503)
    assert drive.new_id() == "file_id_000001"


def test_no_google_is_offline_and_names_no_address(tmp_path, google):
    d = connected(google, tmp_path / "x" / "google_drive.json")
    d.token()
    google.close()
    d.google = d.google._replace(api="http://127.0.0.1:1/drive/v3/SESSIONVALUE")
    with pytest.raises(rd.DriveError) as e:
        d.new_id()
    text = "".join(traceback.format_exception(e.value))
    assert e.value.kind == "offline" and not leaks(text) and "127.0.0.1" not in text


# ---------------------------------------------------------------- folders


def test_folders_are_made_once_and_kept_for_every_program(google, drive):
    fid = drive.folder("inst 1/my job/samples")
    assert google.paths() == ["RulZ AI Trainer", "RulZ AI Trainer/inst 1", "RulZ AI Trainer/inst 1/my job",
                              "RulZ AI Trainer/inst 1/my job/samples"]
    before = len(google.requests)
    assert drive.folder("inst 1/my job/samples") == fid and len(google.requests) == before  # seen a moment ago
    other = rd.Drive(drive.path, google=google.google)
    assert other.folder("inst 1/my job/samples") == fid and len(google.files) == 4
    root = next(f for f, row in google.files.items() if row["name"] == rd.ROOT_NAME)
    assert drive.status()["folder_url"] == f"https://drive.google.com/drive/folders/{root}"


def test_two_programs_make_one_folder(google, drive):
    ids = []

    def work():
        ids.append(rd.Drive(drive.path, google=google.google, sleep=lambda s: None).folder("inst/job"))

    threads = [threading.Thread(target=work) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(ids)) == 1 and len(ids) == 5 and len(google.files) == 3


@pytest.mark.parametrize("how", ["trash", "delete"])
def test_a_folder_in_the_trash_or_deleted_is_made_again_with_all_below(google, drive, how):
    old = drive.folder("inst/job")
    middle = google.files[old]["parent"]
    if how == "trash":
        google.files[middle]["trashed"] = True
    else:
        google.delete(middle)
    drive._fresh = {}  # looked at too long ago
    new = drive.folder("inst/job")
    assert new != old and google.path_of(new) == "RulZ AI Trainer/inst/job" and not google.trashed(new)
    assert json.loads(drive.path.read_text())["folders"]["inst/job"] == new


def test_a_folder_deleted_a_moment_ago_is_noticed_by_begin(google, drive):
    google.delete(drive.folder("inst"))
    up = drive.begin("inst/a.bin", 3, sha(b"abc"))
    assert google.path_of(up.parent) == "RulZ AI Trainer/inst"


def test_the_app_s_folder_is_found_again_after_a_new_sign_in_also_when_renamed(google, drive):
    fid = drive.folder("it's a \\ job".replace("\\ ", ""))
    root = google.files[fid]["parent"]
    google.files[root]["name"] = "My training"
    drive._change(lambda d: d.pop("folders"))
    drive._fresh = {}
    assert drive.folder("it's a job") == fid and drive.folder() == root


def test_a_folder_call_that_is_asked_twice_makes_one(google, drive, monkeypatch):
    real, once = FakeGoogle.api, []

    def lost(self, h, path, query, body):  # it is made, but the answer does not arrive
        if h.command == "POST" and path == "/drive/v3/files" and not once:
            once.append(1)
            self.add(body["id"], body["name"], "my_drive", body["mimeType"], props=body.get("appProperties"))
            return self.error(h, 503, "backendError")
        return real(self, h, path, query, body)

    monkeypatch.setattr(FakeGoogle, "api", lost)
    drive.folder()
    assert len(google.files) == 1


# ---------------------------------------------------------------- uploads


@pytest.mark.parametrize("path", ["", "a//b", "/a", "a/", "a/../b", ".", "a/./b", "a\\b", "a\0b", "a\nb", "a/\ud800",
                                  "a/ /b", "x" * 256, "/".join("a" * 31), None, 5])
def test_paths_that_could_mean_another_place_are_refused(google, drive, path):
    with pytest.raises(rd.DriveError) as e:
        drive.begin(path, 1, sha(b"a"))
    assert e.value.kind == "refused" and not google.requests


def test_begin_asks_for_the_id_first_and_every_upload_is_a_new_file(google, drive):
    drive.folder("inst/job")
    google.requests.clear()
    up = drive.begin("inst/job/lora.safetensors", 1000, sha(b"x"))
    assert [(m, p) for m, p, *_ in google.requests] == [("GET", "/drive/v3/files/generateIds"),
                                                       ("POST", "/upload/drive/v3/files")]
    _, _, query, headers, body = google.requests[1]
    assert json.loads(body) == {"id": up.id, "name": "lora.safetensors", "parents": [up.parent]}
    assert headers["X-Upload-Content-Length"] == "1000" and query == {"uploadType": "resumable"}
    assert "SESSIONVALUE" in up.address and not leaks(repr(up) + str(up) + json.dumps(up.entry()))
    again = drive.begin("inst/job/lora.safetensors", 1000, sha(b"x"))
    assert again.id != up.id and again.parent == up.parent


@pytest.mark.parametrize("where", ["https://evil.example.com/upload/drive/v3/files?upload_id=SESSIONVALUE", "/relative",
                                   "http://user@127.0.0.1/upload/drive/v3/files", "http://127.0.0.1:9/other"])
def test_a_session_address_anywhere_else_is_not_used(google, drive, where):
    google.location = where
    with pytest.raises(rd.DriveError) as e:
        drive.begin("a.bin", 1, sha(b"a"))
    assert e.value.kind == "offline" and not leaks(str(e.value))


def test_only_google_s_upload_address_counts():
    d = rd.Drive(Path("unused"))
    ok = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=x"
    assert d.address_ok(ok) and d.address_ok(ok.replace(".com/", ".com:443/"))
    for bad in (ok.replace("https", "http"), ok.replace("www.", "evil."), ok.replace(".com/", ".com.evil.com/"),
                ok.replace(".com/", ".com:444/"), ok.replace("files?", "filesystem?"), ok.replace("files?", "files/../x?"),
                ok.replace("www", "u:p@www"), ok + "\n", ok + "#x", None, 5, ""):
        assert not d.address_ok(bad), bad


# ---------------------------------------------------------------- what Google holds


def test_confirm_says_what_is_there_by_id_and_by_folder(google, drive):
    google.page = 2  # several pages
    ups = [put_file(google, drive, f"inst/job/{n}.bin", bytes([n]) * 50) for n in range(5)]
    folder = ups[0].parent
    google.files[ups[1].id]["trashed"] = True
    google.requests.clear()
    seen = drive.confirm([u.id for u in ups] + ["file_id_nothere"], folder)
    assert [problem_of(u, seen) for u in ups] == ["", "trashed", "", "", ""] and seen["file_id_nothere"] is None
    gets = [p for m, p, *_ in google.requests if m == "GET" and p != "/drive/v3/files"]
    assert gets == ["/drive/v3/files/file_id_nothere"]  # only the one the listing did not have
    assert seen[ups[0].id] == {**ups[0].entry(), "trashed": False, "folder": False}
    assert drive.confirm([ups[2].id])[ups[2].id] == seen[ups[2].id]
    assert drive._fresh == {}  # one was in the trash: the folders are looked at again


def problem_of(up, seen):
    return rd.problem(up.entry(), seen[up.id])


def test_confirm_never_takes_no_answer_for_not_there(google, drive):
    up = put_file(google, drive, "a.bin", b"abc")
    google.fault("GET", "/drive/v3/files/", 99, 503)
    with pytest.raises(rd.DriveError) as e:
        drive.confirm([up.id])
    assert e.value.kind == "offline"
    with pytest.raises(rd.DriveError):
        drive.confirm(["../about"])


def test_problem_names_each_difference():
    entry = {"id": "i" * 9, "name": "a", "parent": "p", "size": 3, "sha256": "a" * 64}
    seen = {**entry, "trashed": False, "folder": False}
    assert rd.problem(entry, seen) == ""
    for change, word in (({"trashed": True}, "trashed"), ({"name": "b"}, "moved"), ({"parent": "q"}, "moved"),
                         ({"folder": True}, "moved"), ({"size": 4}, "differs"), ({"sha256": "b" * 64}, "differs"),
                         ({"sha256": None}, "unsure"), ({"size": None}, "unsure"), ({"id": "j" * 9}, "missing"),
                         ({"size": 4, "sha256": None}, "differs")):
        assert rd.problem(entry, {**seen, **change}) == word
    assert rd.problem(entry, None) == "missing"
    # what Google did not say is never taken for good
    assert rd._seen({"id": "i" * 9})["trashed"] is True and rd._seen({"id": "i" * 9, "size": 3})["size"] is None
    assert rd._seen({"id": 5}) is None and rd._seen([]) is None


def test_remove_deletes_only_the_file_it_names(google, drive):
    up = put_file(google, drive, "inst/a.bin", b"abc")
    for name, parent in (("other", up.parent), (up.name, "file_id_other")):
        with pytest.raises(rd.DriveError) as e:
            drive.remove(up.id, name, parent)
        assert e.value.kind == "refused" and up.id in google.files
    folder = google.files[up.parent]
    with pytest.raises(rd.DriveError):  # a folder would take all below it along
        drive.remove(up.parent, folder["name"], folder["parent"])
    assert up.id in google.files
    assert drive.remove(up.id, up.name, up.parent) is True and up.id not in google.files
    assert drive.remove(up.id, up.name, up.parent) is False


def test_room(google, drive):
    assert drive.room() == 10 ** 12 - 5
    google.quota = {"usage": "5"}
    assert drive.room() is None


def test_the_secrets_go_where_they_belong_only(google, drive):
    up = put_file(google, drive, "inst/a.bin", b"abc")
    drive.confirm([up.id])
    drive.remove(up.id, up.name, up.parent)
    for method, path, query, headers, body in google.requests:
        text = json.dumps([query, headers]) + body.decode("latin-1")
        assert (REFRESH in urllib.parse.unquote(text)) == (path == "/token")
        assert (SECRET in text) == (path == "/token")
        if method == "PUT":
            assert "Authorization" not in headers
    saved = drive.path.read_text()
    assert "ACCESSTOKENVALUE" not in saved and "SESSIONVALUE" not in saved


# ---------------------------------------------------------------- the probe


@pytest.fixture
def probe(google, drive, monkeypatch):
    monkeypatch.setattr(drive_probe, "CHECKSUM_WAIT", 5.0)
    monkeypatch.setattr(drive_probe, "TRASH_WAIT", 5.0)
    said, clock = [], [0.0]

    def sleep(s):
        clock[0] += s

    p = drive_probe.Probe(drive, say=said.append, sleep=sleep, clock=lambda: clock[0])
    p.said = said
    return p


def results(probe):
    return {n: r[0] for n, r in probe.results.items()}


def test_the_probe_passes_and_leaves_only_the_app_s_folder(google, probe):
    assert probe.run() is True, probe.said
    assert results(probe) == {n: "passed" for n in range(1, 7)} and google.paths() == ["RulZ AI Trainer"]
    assert [s[:9] for s in probe.said[:6]] == [f"{n}. passed" for n in range(1, 7)]
    puts = [r for r in google.requests if r[0] == "PUT"]
    assert puts and not any("Authorization" in r[3] for r in puts)
    assert not leaks("\n".join(probe.said))


def test_the_probe_s_sender_gets_the_address_on_stdin_and_nothing_else(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        raise OSError

    monkeypatch.setattr(drive_probe.subprocess, "run", run)
    monkeypatch.setenv("SOME_TOKEN", "ACCESSTOKENVALUE")
    assert drive_probe.put_from_outside("https://x/SESSIONVALUE", 1, 0, 5, 5) == {"status": 0, "range": None}
    assert not leaks(" ".join(seen["cmd"])) and not leaks(json.dumps(seen["env"])) and "-I" in seen["cmd"]
    assert not {k.upper() for k in seen["env"]} & {"HOME", "USERPROFILE", "APPDATA"}
    assert json.loads(seen["input"]) == {"address": "https://x/SESSIONVALUE", "seed": 1, "start": 0, "end": 5, "total": 5}


def test_the_probe_says_when_google_wants_a_login_and_does_the_other_checks_with_one(google, probe):
    google.putlogin = True
    assert probe.run() is False
    assert results(probe) == {1: "failed", 2: "passed", 3: "passed", 4: "passed", 5: "passed", 6: "passed"}
    assert google.paths() == ["RulZ AI Trainer"] and "does not work" in probe.said[-1]


def test_the_probe_reports_a_longer_file_a_late_and_a_missing_checksum(google, probe):
    google.accept_longer = True
    google.checksum_after = 3
    assert probe.run() is False
    assert results(probe)[3] == "failed" and results(probe)[4] == "passed" and "only there after" in probe.results[4][1]
    google.checksum_after = 10 ** 6
    probe.results.clear(), probe.made.clear(), probe.said.clear()
    assert probe.run() is False and results(probe)[4] == "failed" and results(probe)[5] == "not clear"
    assert google.paths() == ["RulZ AI Trainer"]


def test_the_probe_cleans_up_after_a_check_that_broke(google, probe, monkeypatch):
    def broken():
        probe.new_folder("half", probe.folder)
        raise rd.DriveError("offline", "Google could not be reached (X).")

    monkeypatch.setattr(probe, "check_6", broken)
    assert probe.run() is False
    assert results(probe)[6] == "not clear" and results(probe)[1] == "passed" and google.paths() == ["RulZ AI Trainer"]

    def stopped():
        raise KeyboardInterrupt

    monkeypatch.setattr(probe, "check_6", stopped)
    with pytest.raises(KeyboardInterrupt):
        probe.run()
    assert google.paths() == ["RulZ AI Trainer"]


def test_the_probe_says_what_it_could_not_delete(google, probe):
    google.fault("DELETE", "/drive/v3/files/", 99, 403, "insufficientFilePermissions")
    assert probe.run() is False and "delete the folder" in "\n".join(probe.said)


def test_setup_from_a_file_and_from_the_hidden_prompt(google, tmp_path, capsys):
    d = rd.Drive(tmp_path / "home" / "google_drive.json", google=google.google, sleep=lambda s: None)
    f = tmp_path / "client.json"
    f.write_text(json.dumps({"installed": {"client_id": CLIENT, "client_secret": SECRET}}))

    def browser(address):
        sign = type("S", (), {"address": address})
        threading.Thread(target=browse, args=(google, sign)).start()
        return True

    assert drive_probe.main(["setup", "--client-file", str(f)], drive=d, browser=browser) == 0
    answers = iter([CLIENT, SECRET])
    assert drive_probe.main(["setup"], drive=d, browser=browser, ask=lambda text: next(answers)) == 0
    assert drive_probe.main(["setup", "--client-file", str(f)], drive=d, browser=lambda a: False) == 1
    assert drive_probe.main(["disconnect"], drive=d) == 0 and d.status()["state"] == "off"
    f.write_text("{}")
    assert drive_probe.main(["setup", "--client-file", str(f)], drive=d, browser=browser) == 1
    out = capsys.readouterr()
    assert "connected" in out.out and "Not done" in out.err and not leaks(out.out + out.err)
    assert CLIENT not in out.out + out.err
