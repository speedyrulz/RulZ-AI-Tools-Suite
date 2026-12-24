"""A small Hub on this computer: real HTTP for the real huggingface_hub, with a wait per request so that a test or a
measurement can tell requests sent together from requests sent one after the other."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

COMMIT = 'c' * 40


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


class Big(bytes):
    """The content of a file that a repo holds as LFS/Xet: its listing has the sha256."""


class FakeHub:
    """``files``: {repo id: {path: content}}. ``requests`` lists (method, path), ``most`` is the most at one time."""

    def __init__(self, files: dict[str, dict[str, bytes]], wait: float = 0.0) -> None:
        self.files, self.wait = files, wait
        self.requests: list[tuple[str, str]] = []
        self.commits: list[tuple[str, list[dict]]] = []
        # ``live``: a commit changes ``files`` and gives a new commit id, listings answer for the commit they are asked
        # about, and a commit made on another parent than the newest one is refused (412), as on the real Hub.
        self.live = False
        self.past: dict[str, dict[str, dict[str, bytes]]] = {}  # repo -> commit id -> its files
        # A subclass that also answers for buckets or big files (test_1170_upload_real.py) takes a request by answering.
        self.more = lambda handler, path, body: False
        self.ignored: set[str] = set()  # paths the repo's .gitignore leaves out
        self.live_private = True  # what a live repo says of itself
        self.wrong: set[str] = set()  # paths whose content is not what the listing says
        self.cut: set[str] = set()  # paths whose next answer breaks off in the middle
        self.auth: set[str | None] = set()  # the Authorization headers that came
        self.users: dict[str, str] = {}  # token -> user name; any other token is refused
        self.private: set[str] = set()  # repo ids
        self.ranges: list[tuple[str, str | None]] = []  # (file, its Range header) of the file requests
        self.ignore_range = ''  # 'all', or 'later' (only for ranges that do not start at 0): the whole file is sent
        self.padding: dict[str, int] = {}  # file -> zero bytes behind its content, sent while the reader takes them
        self.sent: dict[str, int] = {}  # a padded file -> the bytes that could be sent
        self.cdn = ''  # file requests are redirected to this other server
        self.status: dict[str, int] = {}  # file -> the error its requests get
        self.encoding = ''  # the Content-Encoding the file answers claim
        self.hold: dict[str, threading.Event] = {}  # a file (half of it is sent) or 'preupload' / 'commit': waits here
        self.held = threading.Event()  # an answer waits now
        self.now = self.most = 0
        self.ahead = 0.0  # seconds this Hub's clock shows more than the one of this PC
        self.allowed: int | None = None  # file requests per ``window`` seconds; the next ones get 429
        self.window, self.refused = 1.0, 0
        self.began, self.served = 0.0, 0
        lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            disable_nagle_algorithm = True

            def log_message(self, *a) -> None:
                pass

            def answer(self, body: bytes, code: int = 200, headers: dict | None = None) -> None:
                self.send_response(code)
                for k, v in {'Content-Length': str(len(body)), **(headers or {})}.items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != 'HEAD':
                    self.wfile.write(body)

            def date_time_string(self, timestamp=None) -> str:
                return super().date_time_string(time.time() + fake.ahead)

            def handle_one(self) -> None:
                body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                path = unquote(urlsplit(self.path).path)
                with lock:
                    fake.requests.append((self.command, path))
                    if path != '/api/agent-harnesses':  # the library's own question, never with a token
                        fake.auth.add(self.headers.get('Authorization'))
                    fake.now += 1
                    fake.most = max(fake.most, fake.now)
                try:
                    time.sleep(fake.wait)
                    self.route(path, body)
                finally:
                    with lock:
                        fake.now -= 1
            do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = handle_one  # noqa: N815

            def wait_for(self, name: str) -> None:
                if name in fake.hold:
                    fake.held.set()
                    fake.hold[name].wait(30)

            def route(self, path: str, body: bytes) -> None:
                parts = path.strip('/').split('/')
                if path == '/api/whoami-v2':
                    name = fake.users.get((self.headers.get('Authorization') or '').removeprefix('Bearer '))
                    return self.answer(json.dumps({'type': 'user', 'name': name}).encode(), 200 if name else 401)
                if fake.more(self, path, body):
                    return None
                if parts[:2] == ['api', 'validate-yaml']:
                    return self.answer(b'{"errors": [], "warnings": []}')
                if parts[0] == 'api':
                    repo, what = '/'.join(parts[2:4]), (parts[4] if len(parts) > 4 else '')
                    files = fake.files.get(repo)
                    if files is None:
                        return self.answer(b'{"error":"no"}', 404, {'X-Error-Code': 'RepoNotFound'})
                    if fake.live and what in {'paths-info', 'revision', 'commit'}:
                        head = fake.head(repo)
                        if what == 'revision':
                            return self.answer(json.dumps({'id': repo, 'sha': head, 'siblings': [],
                                                           'private': fake.live_private}).encode())
                        if what == 'paths-info' and parts[5] != 'main':
                            files = fake.past[repo][parts[5]]
                        if what == 'commit':
                            rows = [json.loads(x) for x in body.splitlines()]
                            if rows[0]['value'].get('parentCommit') not in (None, head):
                                return self.answer(b'{"error":"A commit has happened since"}', 412)
                            with lock:
                                fake.commits.append((repo, rows))
                                files.update({r['value']['path']: base64.b64decode(r['value']['content'])
                                              for r in rows if r['key'] == 'file'})
                            return self.answer(json.dumps({
                                'commitUrl': f'https://huggingface.co/{repo}/commit/{fake.head(repo)}',
                                'commitOid': fake.head(repo), 'success': True}).encode())
                    if what == 'paths-info':
                        form = json.loads(body) if body[:1] == b'{' else None
                        asked = form['paths'] if form else [unquote(x.split('=', 1)[1].replace('+', ' '))
                                                            for x in body.decode().split('&') if x.startswith('paths=')]
                        return self.answer(json.dumps([fake.info(files, p) for p in asked if p in files]).encode())
                    if what == 'tree':
                        under = '/'.join(parts[6:])
                        return self.answer(json.dumps([fake.info(files, p) for p in sorted(files)
                                                       if not under or p.startswith(under + '/')]).encode())
                    if what == 'commit':
                        with lock:
                            fake.commits.append((repo, [json.loads(x) for x in body.splitlines()]))
                        self.wait_for('commit')
                        return self.answer(json.dumps({'commitUrl': f'https://huggingface.co/{repo}/commit/{COMMIT}',
                                                       'commitOid': COMMIT, 'success': True}).encode())
                    if what == 'preupload':
                        self.wait_for('preupload')
                        return self.answer(json.dumps({'files': [
                            {'path': f['path'], 'uploadMode': 'regular', 'shouldIgnore': f['path'] in fake.ignored}
                            for f in json.loads(body)['files']]}).encode())
                    return self.answer(json.dumps({'id': repo, 'sha': COMMIT, 'siblings': [],
                                                   'private': repo in fake.private}).encode())
                if fake.allowed is not None:
                    with lock:
                        if time.monotonic() - fake.began >= fake.window:
                            fake.began, fake.served = time.monotonic(), 0
                        fake.served += 1
                        over = fake.served > fake.allowed
                        fake.refused += over
                    if over:
                        return self.answer(b'', 429, {'RateLimit': '"resolvers";r=0;t=1'})
                if parts[0] in ('datasets', 'spaces', 'buckets'):  # /buckets/u/b/resolve/<path>: no revision
                    parts = parts[1:] if parts[0] != 'buckets' else [*parts[1:4], '', *parts[4:]]
                repo, name = '/'.join(parts[0:2]), '/'.join(parts[4:])
                asked = self.headers.get('Range')
                with lock:
                    fake.ranges.append((name, asked))
                if fake.cdn:
                    return self.answer(b'', 302, {'Location': fake.cdn + self.path})
                if name in fake.status:
                    code = fake.status[name]  # the Hub's 401 says that the repo is not there
                    return self.answer(b'', code, {'X-Error-Code': 'RepoNotFound'} if code == 401 else None)
                data = fake.files.get(repo, {}).get(name)
                if data is None:
                    return self.answer(b'', 404, {'X-Error-Code': 'EntryNotFound'})
                if name in fake.padding:
                    return self.send_padded(name, data)
                if name in fake.cut:
                    fake.cut.discard(name)
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data[:2])
                    self.close_connection = True
                    return None
                if name in fake.hold and self.command == 'GET':
                    self.send_response(200)
                    for k, v in {'Content-Length': str(len(data)), 'ETag': f'"{blob_id(data)}"',
                                 'X-Repo-Commit': COMMIT}.items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(data[:len(data) // 2])
                    self.wait_for(name)
                    self.wfile.write(data[len(data) // 2:])
                    return None
                data = b'other' if name in fake.wrong else data
                headers = {'ETag': f'"{blob_id(data)}"', 'X-Repo-Commit': COMMIT}
                if fake.encoding:
                    headers['Content-Encoding'] = fake.encoding
                if asked and self.command == 'GET' and fake.ignore_range != 'all' and not (
                        fake.ignore_range == 'later' and not asked.startswith('bytes=0-')):
                    start, end = (int(x) for x in asked.removeprefix('bytes=').split('-'))
                    if start >= len(data):
                        return self.answer(b'', 416)
                    end = min(end, len(data) - 1)
                    headers['Content-Range'] = f'bytes {start}-{end}/{len(data)}'
                    return self.answer(data[start:end + 1], 206, headers)
                self.answer(data, headers=headers)

            def send_padded(self, name: str, data: bytes) -> None:
                self.send_response(200)
                self.send_header('Content-Length', str(len(data) + fake.padding[name]))
                self.end_headers()
                self.close_connection = True
                fake.sent[name] = 0
                try:
                    self.wfile.write(data)
                    left, zeros = fake.padding[name], bytes(65536)
                    while left > 0:
                        self.wfile.write(zeros[:left])
                        fake.sent[name] += min(left, len(zeros))
                        left -= len(zeros)
                except OSError:  # the reader hung up
                    pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 64
        self.server = Server(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def head(self, repo: str) -> str:
        """The commit id of what ``repo`` holds now (``live``)."""
        files = self.files[repo]
        oid = hashlib.sha1(repr(sorted(files.items())).encode()).hexdigest()
        self.past.setdefault(repo, {})[oid] = dict(files)
        return oid

    @staticmethod
    def info(files: dict, path: str) -> dict:
        data = files[path]
        if isinstance(data, Big):
            sha = hashlib.sha256(data).hexdigest()
            return {'type': 'file', 'path': path, 'size': len(data), 'oid': 'f' * 40, 'xetHash': 'a' * 64,
                    'lfs': {'oid': sha, 'size': len(data), 'pointerSize': 134}}
        return {'type': 'file', 'path': path, 'size': len(data), 'oid': blob_id(data)}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def committed(self) -> dict:
        """The last commit: {path: content} of the added files, and the deleted paths under None."""
        out: dict = {None: []}
        for line in self.commits[-1][1]:
            if line['key'] == 'file':
                out[line['value']['path']] = base64.b64decode(line['value']['content'])
            elif line['key'] == 'deletedFile':
                out[None].append(line['value']['path'])
        return out
