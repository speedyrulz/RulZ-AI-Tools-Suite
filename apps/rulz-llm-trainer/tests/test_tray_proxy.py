"""The tray icon asks this PC directly: with an HTTP proxy set, the proxy's error page for a port nobody listens on read
as "another program uses the port", and the app never started."""
import http.server
import socket
import sys
import threading
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rulz_tray  # noqa: E402


@contextmanager
def web_server(status, body):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def proxy(monkeypatch):
    """HTTP_PROXY names a proxy that answers every request with an error page."""
    for name in ('NO_PROXY', 'no_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy', 'REQUEST_METHOD'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, '_opener', None)  # urlopen keeps the proxies of its first call
    with web_server(503, b'<html>proxy error</html>') as port:
        monkeypatch.setenv('http_proxy', f'http://127.0.0.1:{port}')
        yield
    urllib.request._opener = None


def test_a_free_port_is_free_behind_a_proxy(proxy):
    with socket.socket() as s:  # bound but not listening: nothing answers here, and nobody else can take it
        s.bind(('127.0.0.1', 0))
        assert rulz_tray.http_answers(rulz_tray.local_url(s.getsockname()[1])) is False


def test_the_running_app_is_found_behind_a_proxy(proxy):
    with web_server(200, b'{"busy": true, "what": "x", "urls": []}') as port:
        assert rulz_tray.is_our_app(port) is True
        assert rulz_tray.http_answers(rulz_tray.local_url(port)) is True
        assert rulz_tray.fetch_status(port)['busy'] is True


def test_a_program_that_does_not_speak_http_has_the_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        s.listen(1)

        def answer():
            conn, _ = s.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b'220 mail server ready\r\n')

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        assert rulz_tray.http_answers(rulz_tray.local_url(s.getsockname()[1])) is True
        thread.join(5)


def test_a_free_port_is_not_asked_over_http(tmp_path, monkeypatch):
    """Windows needs 2 seconds to say that nobody listens, and the start asked twice over HTTP: 3 seconds each time."""
    asked, ran = [], []
    monkeypatch.setattr(rulz_tray, '_open_local', lambda url, timeout: asked.append(url) or 1 / 0)
    monkeypatch.setattr(rulz_tray, 'take_mutex', lambda name: (object(), False))
    monkeypatch.setattr(rulz_tray, 'create_quit_event', lambda name: 1)
    monkeypatch.setattr(rulz_tray, 'message_box', lambda text, title, flags: 0)
    monkeypatch.setattr(rulz_tray.Tray, 'run', lambda self: ran.append(1) or 0)
    monkeypatch.chdir(tmp_path)  # main() changes the folder
    with socket.socket() as s:  # bound but not listening
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        assert rulz_tray.port_listens(port) is False
        assert rulz_tray.main(['--name', 'App', '--port', str(port), '--log', str(tmp_path / 'app.log'), '--', 'prog']) == 0
    assert ran == [1] and asked == []
    with web_server(200, b'{}') as port:
        assert rulz_tray.port_listens(port) is True
