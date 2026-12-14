"""1.13.0 sign-ins (feature 9): the cookie filter, the sessions folder, the sign-in window (headless here), the
this-PC-only rule, and crawls that use a saved sign-in against a local site that needs a cookie."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.server
import io
import json
import threading
import time
from http.cookies import SimpleCookie
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright

from crawler_app import signin as signin_mod
from crawler_app.config import AppSettings
from crawler_app.crawler import load_page
from crawler_app.runs import RISKY_START_MESSAGE, SIGNED_OUT_MESSAGE, Run, RunOptions
from crawler_app.server import create_app, from_this_pc
from crawler_app.signin import (
    SigninError, SigninManager, check_sessions_dir, filter_state, forget_session, list_sessions, load_session_state,
    session_file, write_session,
)
from crawler_app.urls import cookie_domain_ok, looks_like_login, origin_ok, risky_link, signin_key

SECRET = "s3cr3t-cookie-value-7f2a"
LOCAL = "http://127.0.0.1:8000"
HERE = ("127.0.0.1", 50123)  # a client on this PC


# ---- a local site that needs a cookie ---------------------------------------------------------------------------


def _jpeg(color) -> bytes:
    im = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(im).ellipse((160, 96, 480, 384), fill=color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _small_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "red").save(buf, format="JPEG")
    return buf.getvalue()


_SMALL = _small_jpeg()


class _Site(http.server.BaseHTTPRequestHandler):
    hits: list[str] = []
    images = {"red1.jpg": _jpeg("red"), "red2.jpg": _jpeg((230, 0, 0)), "red3.jpg": _jpeg((210, 10, 10))}
    posts: list[tuple[str, bytes, str]] = []  # (path, body, content type) of every POST
    landings: list[tuple[str, str]] = []  # (Host, Sec-Fetch-Mode) of every GET of /xlanding

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).hits.append(self.path)
        type(self).posts.append((path, body, self.headers.get("Content-Type") or ""))
        if path == "/form":  # 307: the same method and body go on to /form2
            return self._send(307, headers=[("Location", "/form2")])
        if path == "/xform":  # 302 to another site's page
            port = self.server.server_address[1]
            return self._send(302, headers=[("Location", f"http://127.0.0.1:{port}/xlanding")])
        return self._html("posted")

    def log_message(self, *args) -> None:
        pass

    def _authed(self) -> bool:
        c = SimpleCookie(self.headers.get("Cookie") or "")
        return "sid" in c and c["sid"].value == SECRET

    def _send(self, status: int, body: bytes = b"", ctype="text/html", headers=()) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _html(self, body: str, headers=()) -> None:
        self._send(200, f"<!doctype html><html><body>{body}</body></html>".encode(), headers=headers)

    def _to_signin(self) -> None:
        self._send(302, headers=[("Location", "/signin?next=" + self.path)])

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        type(self).hits.append(self.path)
        port = self.server.server_address[1]
        if path == "/do-login":  # the user's sign-in: sets the session cookie (host-only)
            return self._html("Signed in.", headers=[("Set-Cookie", f"sid={SECRET}; Path=/; HttpOnly")])
        if path == "/xlanding":  # on the other site (127.0.0.1): no cookie needed
            type(self).landings.append((self.headers.get("Host") or "", self.headers.get("Sec-Fetch-Mode") or ""))
            return self._html("landed")
        if path == "/data":  # on the other site (127.0.0.1): no cookie needed
            return self._html("cross-site data")
        if path == "/real-small2.jpg":
            return self._send(200, _SMALL, "image/jpeg")
        if path in ("/nocookie", "/signin"):
            return self._html("<form>Sign in</form>")
        if path.startswith("/expired/"):  # a session the site no longer accepts
            return self._to_signin()
        # addresses that look harmless and redirect to a sign-out
        if path.startswith("/photo/"):
            return self._send(302, headers=[("Location", "/logout")])
        if path == "/chain":
            return self._send(302, headers=[("Location", "/hop2")])
        if path == "/hop2":
            return self._send(302, headers=[("Location", f"http://localhost:{port}/logout?from=chain")])
        if path == "/safe":
            return self._send(302, headers=[("Location", "/page2")])
        if path == "/meta":
            return self._html('<meta http-equiv="refresh" content="0;url=/logout?from=meta">')
        if path in ("/logout", "/account/delete", "/settings"):
            return self._html("done")
        if not self._authed():
            return self._send(403) if path.startswith("/img/") else self._to_signin()
        if path == "/":
            return self._html(
                '<img src="/img/red1.jpg">'
                f'<img src="http://127.0.0.1:{port}/img/red2.jpg">'  # another host: the cookie is not sent there
                '<a href="/page2">2</a><a href="/logout">out</a><a href="/account/delete?id=1">del</a>'
                '<a href="/settings?action=remove">rm</a>'
            )
        if path == "/page2":
            return self._html('<img src="/img/red3.jpg"><a href="/">home</a>')
        if path == "/extras":
            return self._html(
                '<img src="/pic/1.jpg">'  # 302 -> a picture too small for the crawler to download itself
                "<script>fetch('/form', {method: 'POST', body: 'a=1&b=2',"
                " headers: {'Content-Type': 'application/x-www-form-urlencoded'}})</script>"
                "<script>fetch('/cors')</script>"  # 302 to another site: a CORS-mode request, not followed
                '<img src="/xpic">'  # 302 to another site: a picture (no-cors) may follow it
                '<a href="/nav1">chain</a><a href="/formpage">form</a>'
            )
        if path == "/xformpage":  # a form sent by POST as a page load, redirected to another site
            return self._html('<form method="post" action="/xform"><input name="x" value="9"></form>'
                              "<script>document.forms[0].submit()</script>")
        if path == "/formpage":  # a form sent by POST as a page load, answered 307 to /form2
            return self._html('<form method="post" action="/form"><input name="f" value="1"></form>'
                              "<script>document.forms[0].submit()</script>")
        if path == "/cors":
            return self._send(302, headers=[("Location", f"http://127.0.0.1:{port}/data")])
        if path == "/xpic":
            return self._send(302, headers=[("Location", f"http://127.0.0.1:{port}/real-small2.jpg")])
        if path == "/pic/1.jpg":
            return self._send(302, headers=[("Location", "/real-small.jpg")])
        if path == "/real-small.jpg":
            return self._send(200, _SMALL, "image/jpeg")
        if path == "/nav1":
            return self._send(302, headers=[("Location", "/nav2")])
        if path == "/nav2":
            return self._send(301, headers=[("Location", "/landing")])
        if path == "/landing":
            return self._html('<img src="/img/red1.jpg">')
        if path == "/guarded":
            return self._html(
                '<img src="/photo/img.jpg"><iframe src="/photo/frame"></iframe>'
                "<script>fetch('/photo/x'); fetch('/sign-out/y')</script>"
                '<a href="/photo/2">p</a><a href="/chain">c</a><a href="/safe">s</a><a href="/meta">m</a>'
            )
        if path == "/start-expired":
            return self._html("".join(f'<a href="/expired/{i}">{i}</a>' for i in range(1, 6)))
        if path.startswith("/img/") and path[5:] in self.images:
            return self._send(200, self.images[path[5:]], "image/jpeg")
        return self._send(404)


@pytest.fixture(scope="module")
def site_port():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


async def _headless(pw):
    return await pw.chromium.launch()


def _settings(tmp_path) -> AppSettings:
    return AppSettings(
        output_dir=tmp_path / "out", sessions_dir=tmp_path / "sessions", queue_path=tmp_path / "queue.json",
        fetch_concurrency=2, max_scroll_steps=2,
    )


async def _until(pred, timeout=15.0):
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.05)


def _save_signin(sessions, url: str) -> None:
    """A sign-in saved the way the window does it (the cookie the site set on /do-login)."""
    host = urlsplit(url).hostname
    state = {"cookies": [{"name": "sid", "value": SECRET, "domain": host, "path": "/", "expires": -1,
                          "httpOnly": True, "secure": False, "sameSite": "Lax"}], "origins": []}
    write_session(sessions, signin_key(url), state)


# ---- the cookie filter ------------------------------------------------------------------------------------------


def _c(domain):
    return {"name": "n", "value": "v", "domain": domain, "path": "/"}


def test_sign_in_key():
    assert signin_key("https://WWW.Example.com:8443/a?b") == "example.com"
    assert signin_key("http://members.example.com/") == "members.example.com"
    assert signin_key("https://bücher.de/") == "xn--bcher-kva.de"
    assert signin_key("http://localhost:1234/") == "localhost"
    assert signin_key("http://www./") == "www"  # nothing left to drop
    for bad in ("ftp://example.com/", "file:///c:/x", "javascript:alert(1)", "https:///nohost"):
        with pytest.raises(ValueError):
            signin_key(bad)


def test_cookie_filter_keeps_the_site_and_safe_parents():
    host = "members.example.com"
    assert cookie_domain_ok("members.example.com", host)
    assert cookie_domain_ok(".members.example.com", host)
    assert cookie_domain_ok("img.members.example.com", host)  # a subdomain of the key
    assert cookie_domain_ok(".example.com", host)  # the parent the auth cookie usually lives on
    assert cookie_domain_ok("EXAMPLE.COM", host)
    # sign-in providers and other sites
    assert not cookie_domain_ok("accounts.google.com", host)
    assert not cookie_domain_ok(".google.com", host)
    assert not cookie_domain_ok("other.example.com", host)  # a sibling, not a parent
    assert not cookie_domain_ok("evilexample.com", host)
    assert not cookie_domain_ok("", host)
    # www. is dropped from the key, so the bare domain and its other subdomains belong to it
    assert cookie_domain_ok("example.com", "www.example.com")
    assert cookie_domain_ok("cdn.example.com", "www.example.com")


def test_cookie_filter_refuses_public_suffix_parents():
    assert not cookie_domain_ok(".com", "example.com")
    assert not cookie_domain_ok("com", "www.example.com")
    assert not cookie_domain_ok(".co.uk", "shop.example.co.uk")
    assert cookie_domain_ok(".example.co.uk", "shop.example.co.uk")
    assert not cookie_domain_ok(".github.io", "someone.github.io")
    assert not cookie_domain_ok(".com.au", "www.shop.com.au")
    assert not cookie_domain_ok(".blogspot.com", "me.blogspot.com")


def test_cookie_filter_ip_and_one_label_hosts_keep_only_their_own():
    assert cookie_domain_ok("127.0.0.1", "127.0.0.1")
    assert not cookie_domain_ok("0.0.1", "127.0.0.1")
    assert not cookie_domain_ok("localhost", "127.0.0.1")
    assert cookie_domain_ok("localhost", "localhost")
    assert not cookie_domain_ok("127.0.0.1", "localhost")


def test_filter_state_cookies_and_local_storage_origins():
    state = {
        "cookies": [_c(".example.com"), _c("accounts.google.com"), _c(".com"), "junk", {"name": "no domain"},
                    _c("members.example.com")],
        "origins": [
            {"origin": "https://members.example.com", "localStorage": [{"name": "t", "value": "1"}]},
            {"origin": "https://example.com:8443", "localStorage": []},
            {"origin": "https://accounts.google.com", "localStorage": [{"name": "g", "value": "2"}]},
            {"origin": "chrome-extension://abc", "localStorage": []},
            {"no": "origin"},
        ],
    }
    out = filter_state(state, "members.example.com")
    assert [c["domain"] for c in out["cookies"]] == [".example.com", "members.example.com"]
    assert [o["origin"] for o in out["origins"]] == ["https://members.example.com", "https://example.com:8443"]
    assert origin_ok("http://localhost:3000", "localhost") and not origin_ok("http://127.0.0.1:3000", "localhost")
    assert filter_state(None, "x.com") == {"cookies": [], "origins": []}


def test_risky_links_and_login_pages():
    for u in ("/logout", "/log-out", "/Log_Out/", "/signout.php", "/sign-out", "/user/sign_out", "/logoff",
              "/a?action=delete", "/account/remove/3", "/list/unsubscribe", "/deactivate-account", "/x/delete_all",
              "/LOGOUT?next=/"):
        assert risky_link("https://example.com" + u), u
    for u in ("/removed-scenes", "/gallery/deleted1", "/logouts-are-rare", "/photos/signouts", "/blog/2024"):
        assert not risky_link("https://example.com" + u), u
    for u in ("/login", "/users/sign_in", "/auth/", "/login.php?r=1", "/session/new", "/Sign-In", "/u/log-in/x"):
        assert looks_like_login("https://example.com" + u), u
    for u in ("/authors/", "/blog/login-tips", "/signing", "/session/old", "/"):
        assert not looks_like_login("https://example.com" + u), u


# ---- the sessions folder ----------------------------------------------------------------------------------------


def test_file_is_named_by_a_hash_and_forget_cannot_escape(tmp_path):
    sessions = tmp_path / "sessions"
    outside = tmp_path / "keep.json"
    outside.write_text("{}")
    for key in ("example.com", "con", "nul", "localhost:8080", "../../keep", "xn--bcher-kva.de"):
        path = write_session(sessions, key, {"cookies": [_c(key)], "origins": []})
        assert path.parent == sessions and len(path.stem) == 40 and all(ch in "0123456789abcdef" for ch in path.stem)
        assert path == session_file(sessions, key)
    (sessions / "junk.json").write_text("not json")
    (sessions / "other.json").write_text(json.dumps({"site": 3}))
    assert sorted(s["site"] for s in list_sessions(sessions)) == sorted(
        ["example.com", "con", "nul", "localhost:8080", "../../keep", "xn--bcher-kva.de"]
    )
    # a hostile site is only ever compared with the stored keys
    for hostile in ("..", "../keep", "..\\keep", "/etc/passwd", "C:\\keep.json", str(outside)):
        assert forget_session(sessions, hostile) is False
    assert outside.is_file()
    assert forget_session(sessions, "../../keep") is True  # it is a stored key: only its own file goes
    assert outside.is_file() and len(list(sessions.glob("*.json"))) == 7


def test_write_is_atomic(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    path = write_session(sessions, "example.com", {"cookies": [_c("example.com")], "origins": []})
    before = path.read_bytes()

    def refuse(*_):
        raise PermissionError("held")

    monkeypatch.setattr(signin_mod.os, "replace", refuse)
    with pytest.raises(PermissionError):
        write_session(sessions, "example.com", {"cookies": [], "origins": []})
    assert path.read_bytes() == before  # the old sign-in is untouched
    assert [p.name for p in sessions.iterdir()] == [path.name]  # and no .part file (it holds cookies) is left


def test_load_checks_the_stored_key_and_filters_again(tmp_path):
    sessions = tmp_path / "sessions"
    write_session(sessions, "example.com", {"cookies": [_c(".example.com"), _c("accounts.google.com")], "origins": []})
    state = load_session_state(sessions, "https://www.example.com/gallery")
    assert [c["domain"] for c in state["cookies"]] == [".example.com"]
    # a file whose stored key is another site is never used for this one
    doc = json.loads(session_file(sessions, "example.com").read_text())
    doc["site"] = "other.com"
    session_file(sessions, "example.com").write_text(json.dumps(doc))
    assert load_session_state(sessions, "https://example.com/") is None
    assert load_session_state(sessions, "https://nothing-saved.org/") is None


def test_sessions_inside_output_are_refused(tmp_path):
    out = tmp_path / "out"
    for inside in (out / "sessions", out, out / "a" / ".." / "b"):
        with pytest.raises(RuntimeError, match="inside the output folder"):
            check_sessions_dir(inside, out)
        with pytest.raises(RuntimeError):
            create_app(AppSettings(output_dir=out, sessions_dir=inside), service=object(), browser=object())
    check_sessions_dir(tmp_path / "sessions", out)  # beside it is fine


# ---- this PC only -----------------------------------------------------------------------------------------------


def test_from_this_pc():
    ok = {"host": "127.0.0.1:8000"}
    assert from_this_pc("127.0.0.1", ok)
    assert from_this_pc("::1", {"host": "[::1]:8000"})
    assert from_this_pc("127.0.0.1", {"host": "localhost"})
    assert not from_this_pc("192.168.1.20", ok)
    assert not from_this_pc("testclient", ok)
    assert not from_this_pc("127.0.0.1", {"host": "phone.lan:8000"})
    assert not from_this_pc("127.0.0.1", {"host": "127.0.0.1:80x"})
    for proxy in ("x-forwarded-for", "forwarded", "tailscale-user-login", "via", "x-real-ip"):
        assert not from_this_pc("127.0.0.1", {**ok, proxy: "1.2.3.4"})


SIGNIN_ROUTES = [
    ("post", "/api/signin/start", {"url": "http://localhost/"}),
    ("get", "/api/signin/state", None),
    ("post", "/api/signin/save", None),
    ("post", "/api/signin/cancel", None),
    ("get", "/api/signins", None),
    ("get", "/api/signins/check?url=localhost", None),
    ("post", "/api/signins/forget", {"site": "localhost"}),
]
TAG = {"id": "red_shape", "rubric": "a red shape"}


def _request(c, method, path, body, **kw):
    return getattr(c, method)(path, **({"json": body} if body is not None else {}), **kw)


def test_every_signin_route_and_search_with_signin_is_this_pc_only(tmp_path, fake_service):
    s = _settings(tmp_path)
    _save_signin(s.sessions_dir, "http://localhost/")
    out = s.output_dir / "old_run"
    out.mkdir(parents=True)
    (out / "matches.json").write_text(json.dumps({
        "format": 2, "source": "web", "start_url": "http://localhost/", "mode": "any",
        "tags": [{**TAG, "threshold": 0.8, "prompt": ""}], "status": "done", "matches": [],
        "options": {"url": "http://localhost/", "use_signin": True},
    }))
    app = create_app(s, service=fake_service, browser=object(), allowed_hosts=["*"], signin_launcher=_headless)
    search = {"url": "http://localhost/", "tags": [TAG], "use_signin": True}
    with TestClient(app, base_url=LOCAL) as far:  # client address "testclient": not this PC
        cases = [
            ({}, far),
            ({"headers": {"x-forwarded-for": "10.0.0.5"}}, TestClient(app, base_url=LOCAL, client=HERE)),
            ({}, TestClient(app, base_url="http://phone.lan:8000", client=HERE)),  # allowed host, not loopback
        ]
        for kw, c in cases:
            for method, path, body in SIGNIN_ROUTES:
                r = _request(c, method, path, body, **kw)
                assert r.status_code == 403, (path, kw)
                assert SECRET not in r.text
            assert c.post("/api/runs", json=search, **kw).status_code == 403
            assert c.post("/api/queue", json=search, **kw).status_code == 403
            assert c.post("/api/history/old_run/rerun-new", **kw).status_code == 403
        # without a sign-in, the same requests are not refused for it
        assert far.post("/api/queue", json={**search, "use_signin": False}).status_code == 200
        # a folder scan has no site: the flag is dropped, not refused
        folder = tmp_path / "pics"
        folder.mkdir()
        r = far.post("/api/queue", json={"folder": str(folder), "tags": [TAG], "use_signin": True})
        assert r.status_code == 200
        items = json.loads(s.queue_path.read_text("utf-8"))["items"]
        assert [it["request"]["use_signin"] for it in items] == [False, False]
        assert session_file(s.sessions_dir, "localhost").is_file()  # forget was refused


def test_queue_keeps_only_the_flag(tmp_path, fake_service):
    s = _settings(tmp_path)
    _save_signin(s.sessions_dir, "http://localhost/")
    app = create_app(s, service=fake_service, browser=object())
    with TestClient(app, base_url=LOCAL, client=HERE) as c:
        r = c.post("/api/queue", json={"url": "localhost", "tags": [TAG], "use_signin": True})
        assert r.status_code == 200, r.text
        assert json.loads(s.queue_path.read_text("utf-8"))["items"][0]["request"]["use_signin"] is True
        assert c.get("/api/signins/check", params={"url": "localhost:9999/x"}).json() == {"site": "localhost", "saved": True}
        assert c.get("/api/signins/check", params={"url": "example.org"}).json() == {"site": "example.org", "saved": False}
        assert c.get("/api/signins/check", params={"url": "ftp://x"}).status_code == 422
    text = s.queue_path.read_text(encoding="utf-8")
    assert SECRET not in text and "sid" not in text and '"use_signin": true' in text


# ---- the sign-in window -----------------------------------------------------------------------------------------


def test_window_save_refused_without_cookies_and_closing_writes_nothing(tmp_path, site_port):
    sessions = tmp_path / "sessions"

    async def go():
        mgr = SigninManager(sessions, _headless)
        try:
            st = await mgr.start(f"http://localhost:{site_port}/nocookie")
            assert st["active"] and st["open"] and st["site"] == "localhost" and st["cookies"] == 0
            with pytest.raises(SigninError) as e:
                await mgr.start(f"http://localhost:{site_port}/")
            assert e.value.status == 409
            with pytest.raises(SigninError) as e:
                await mgr.save()
            assert e.value.status == 400 and "No cookies" in e.value.message
            assert mgr.state()["open"]  # still open: the user can sign in and press Save again

            # the user signs in; a sign-in provider's cookie lands in the same browser
            page = mgr._context.pages[0]
            await page.goto(f"http://localhost:{site_port}/do-login")
            await mgr._context.add_cookies([
                {"name": "g", "value": "PROVIDER-VALUE", "domain": "accounts.google.com", "path": "/"},
                {"name": "x", "value": "IP-VALUE", "domain": "127.0.0.1", "path": "/"},
            ])
            popup = await mgr._context.new_page()  # a second tab (an OAuth popup): closing one tab is not closing
            await popup.close()
            await asyncio.sleep(0.3)
            assert mgr.state()["open"]

            await page.close()  # the user closes the window by hand
            await _until(lambda: mgr.state()["closed"])
            st = mgr.state()
            assert st["active"] and not st["open"] and st["cookies"] == 1
            assert not sessions.exists() or not list(sessions.iterdir())  # nothing written
            assert SECRET not in json.dumps(st)

            with pytest.raises(SigninError) as e:  # Save or Discard first
                await mgr.start(f"http://localhost:{site_port}/")
            assert e.value.status == 409

            assert await mgr.save() == {"saved": "localhost", "cookies": 1}
            text = session_file(sessions, "localhost").read_text(encoding="utf-8")
            assert SECRET in text and "PROVIDER-VALUE" not in text and "IP-VALUE" not in text
            assert mgr.state() == {"active": False, "site": None, "url": None, "open": False, "closed": False,
                                   "cookies": 0, "note": ""}

            # a second sign-in, closed by hand and discarded: the saved one is left as it was
            before = session_file(sessions, "localhost").read_bytes()
            await mgr.start(f"http://localhost:{site_port}/nocookie")
            await mgr._context.add_cookies([{"name": "sid", "value": "OTHER", "domain": "localhost", "path": "/"}])
            await mgr._context.pages[0].close()
            await _until(lambda: mgr.state()["closed"])
            assert mgr.state()["cookies"] == 1
            assert await mgr.cancel() == {"discarded": "localhost"}
            assert session_file(sessions, "localhost").read_bytes() == before
            assert await mgr.cancel() == {"discarded": None}
        finally:
            await mgr.aclose()

    asyncio.run(go())


def test_window_browser_gone_uses_the_last_snapshot(tmp_path, site_port):
    sessions = tmp_path / "sessions"

    async def go():
        mgr = SigninManager(sessions, _headless)
        try:
            await mgr.start(f"http://localhost:{site_port}/do-login")
            await _until(lambda: mgr.state()["cookies"] == 1)  # the ~2 s snapshot
            await mgr._browser.close()  # Chromium quit: the context cannot be read any more
            await _until(lambda: mgr.state()["closed"])
            assert not sessions.exists() or not list(sessions.iterdir())
            assert (await mgr.save())["cookies"] == 1
            assert load_session_state(sessions, f"http://localhost:{site_port}/")["cookies"][0]["value"] == SECRET
        finally:
            await mgr.aclose()

    asyncio.run(go())


def test_signin_routes(tmp_path, fake_service, site_port):
    s = _settings(tmp_path)
    app = create_app(s, service=fake_service, browser=object(), signin_launcher=_headless)
    with TestClient(app, base_url=LOCAL, client=HERE) as c:
        assert c.get("/api/signin/state").json()["active"] is False
        assert c.post("/api/signin/start", json={"url": "ftp://x"}).status_code == 422
        assert c.post("/api/signin/save").status_code == 409
        st = c.post("/api/signin/start", json={"url": f"http://localhost:{site_port}/nocookie"}).json()
        assert st["open"] and st["site"] == "localhost" and st["url"] == f"http://localhost:{site_port}/nocookie"
        assert c.post("/api/signin/start", json={"url": "http://example.com/"}).status_code == 409
        r = c.post("/api/signin/save")
        assert r.status_code == 400 and "No cookies" in r.json()["detail"]

        async def user_signs_in():
            await app.state.signin._context.pages[0].goto(f"http://localhost:{site_port}/do-login")

        c.portal.call(user_signs_in)
        r = c.post("/api/signin/save")
        assert r.status_code == 200 and r.json() == {"saved": "localhost", "cookies": 1}
        listed = c.get("/api/signins")
        assert SECRET not in listed.text
        (item,) = listed.json()["signins"]
        assert item["site"] == "localhost" and item["cookies"] == 1 and item["expires"] is None and item["saved"]
        assert c.get("/api/signins/check", params={"url": f"http://localhost:{site_port}/"}).json()["saved"] is True
        assert c.post("/api/signins/forget", json={"site": "../localhost"}).status_code == 404
        assert c.post("/api/signins/forget", json={"site": "localhost"}).json() == {"forgotten": "localhost"}
        assert c.get("/api/signins").json() == {"signins": []}

        c.post("/api/signin/start", json={"url": f"http://localhost:{site_port}/do-login"})
        assert c.post("/api/signin/cancel").json() == {"discarded": "localhost"}
        c.post("/api/signin/start", json={"url": f"http://localhost:{site_port}/do-login"})
    # the app stopped with a window open: closed, nothing written
    assert not list(s.sessions_dir.glob("*.json"))


# ---- crawling with a saved sign-in ------------------------------------------------------------------------------


async def _crawl(tmp_path, service, url, **kw) -> Run:
    opts = RunOptions(url=url, tag_id="red_shape", rubric="red", threshold=0.8, page_delay_s=0.0, max_pages=10, **kw)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        try:
            run = Run("s1", opts, _settings(tmp_path), service, browser)
            run.start()
            await asyncio.wait_for(run.wait(), 60)
            return run
        finally:
            await browser.close()


def test_crawl_finds_the_images_only_when_signed_in(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/"
    _Site.hits.clear()
    plain = asyncio.run(_crawl(tmp_path / "a", fake_service, url))
    assert plain.status == "done" and plain.stats["matches"] == 0  # sent to /signin, nothing found

    # asked for, but nothing saved: the run goes on without it and says so
    missing = asyncio.run(_crawl(tmp_path / "b", fake_service, url, use_signin=True))
    assert missing.stats["matches"] == 0
    assert any("no saved sign-in for localhost" in e for e in missing.errors)

    t = tmp_path / "c"
    _save_signin(t / "sessions", url)
    _Site.hits.clear()
    run = asyncio.run(_crawl(t, fake_service, url, use_signin=True))
    assert run.status == "done", run.message
    stems = sorted(m["file"].rsplit("_", 1)[0] for m in run.matches)
    # red2 is on 127.0.0.1: the browser does not send localhost's cookie there, so the site refuses it
    assert stems == ["red1", "red3"]
    assert any("red2.jpg" in e for e in run.errors)
    # links that could sign out or change the account were not followed, and are counted as filtered
    assert not [h for h in _Site.hits if h.startswith(("/logout", "/account", "/settings"))]
    assert run.stats["links_filtered"] >= 3 and run.stats["pages_crawled"] == 2

    # only the flag is in matches.json, the API's snapshot and the history answer
    text = (run.storage.folder / "matches.json").read_text(encoding="utf-8")
    assert SECRET not in text and '"use_signin": true' in text
    assert SECRET not in json.dumps(run.snapshot())
    assert not any(SECRET in p.read_text("utf-8", "replace") for p in run.storage.folder.rglob("*.json"))

    # the same address typed as 127.0.0.1 is another site: no sign-in for it
    other = asyncio.run(_crawl(t, fake_service, f"http://127.0.0.1:{site_port}/", use_signin=True))
    assert other.stats["matches"] == 0 and any("no saved sign-in for 127.0.0.1" in e for e in other.errors)


def test_crawl_stops_when_signed_out(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/start-expired"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True))
    assert run.status == "done" and run.message == SIGNED_OUT_MESSAGE
    expired = sorted(h for h in _Site.hits if h.startswith("/expired/"))
    assert expired == ["/expired/1", "/expired/2", "/expired/3"]  # stopped after three in a row
    assert sum("sent the crawl to a sign-in page" in e for e in run.errors) == 3
    assert json.loads((run.storage.folder / "matches.json").read_text("utf-8"))["message"] == SIGNED_OUT_MESSAGE

    # not signed in: a redirect to a sign-in page is just a page
    _Site.hits.clear()
    plain = asyncio.run(_crawl(tmp_path / "plain", fake_service, url))
    assert plain.message != SIGNED_OUT_MESSAGE


def test_rerun_keeps_the_flag(tmp_path):
    from crawler_app.server import run_in_from_meta

    meta = {"source": "web", "start_url": "http://localhost/", "tags": [{**TAG, "threshold": 0.8}],
            "options": {"url": "http://localhost/", "use_signin": True}}
    assert run_in_from_meta(meta).use_signin is True
    assert run_in_from_meta({**meta, "options": {"url": "http://localhost/"}}).use_signin is False


def test_signed_in_picture_addresses_that_could_sign_out_are_dropped():
    from crawler_app.crawler import ImageCandidate
    from crawler_app.runs import _without_risky

    c = ImageCandidate(url="https://x.example/delete/5", page="https://x.example/", fallbacks=("https://x.example/img/5.jpg",), guesses=1)
    kept = _without_risky(c)
    assert kept is not None and kept.urls == ("https://x.example/img/5.jpg",) and kept.guesses == 0
    assert _without_risky(ImageCandidate(url="https://x.example/logout", page="https://x.example/")) is None
    assert _without_risky(ImageCandidate(url="https://x.example/i.png?do=logout", page="https://x.example/")) is None
    plain = ImageCandidate(url="https://x.example/a.jpg", page="https://x.example/")
    assert _without_risky(plain) is plain


# ---- Codex review fixes: redirects, the start address, the queue, public suffixes ---------------------------------


def test_public_suffix_keys_are_refused(tmp_path):
    for url in ("https://www.github.io/", "https://github.io/x", "http://co.uk/", "https://www.co.uk", "http://www.com/",
                "http://www.localhost:8000/"):
        with pytest.raises(ValueError, match="shared by many"):
            signin_key(url)
    assert signin_key("https://someone.github.io/") == "someone.github.io"
    assert not cookie_domain_ok("github.io", "www.github.io")
    assert not cookie_domain_ok("www.github.io", "www.github.io")  # no accept path skips the check
    assert not cookie_domain_ok("other.github.io", "www.github.io")
    assert not origin_ok("https://github.io", "www.github.io")
    assert not origin_ok("https://other.github.io", "www.github.io")
    assert cookie_domain_ok("someone.github.io", "someone.github.io")
    assert not cookie_domain_ok("other.github.io", "someone.github.io")
    # www.<one label>: the key would be "com"; nothing is kept
    for d in ("accounts.google.com", ".com", "com", "www.com"):
        assert not cookie_domain_ok(d, "www.com")
    assert not cookie_domain_ok("x.localhost", "www.localhost")
    assert signin_key("http://nas/") == "nas" and cookie_domain_ok("nas", "nas")  # a PC on the network is fine

    async def go():
        mgr = SigninManager(tmp_path / "sessions", _headless)
        with pytest.raises(SigninError) as e:
            await mgr.start("www.github.io")
        assert e.value.status == 422 and "shared by many" in e.value.message
        assert mgr.state()["active"] is False
        await mgr.aclose()

    asyncio.run(go())
    with TestClient(create_app(_settings(tmp_path), service=object(), browser=object()), base_url=LOCAL,
                    client=HERE) as c:
        assert c.post("/api/signin/start", json={"url": "https://www.github.io/"}).status_code == 422
        assert c.get("/api/signins/check", params={"url": "github.io"}).status_code == 422


def test_signed_in_crawl_never_requests_a_risky_address_through_a_redirect(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/guarded"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True))
    assert run.status == "done", run.message
    risky = [h for h in _Site.hits if h.startswith(("/logout", "/sign-out"))]
    # not by a navigation (HTTP redirect, a chain of them, meta refresh), an image or iframe, the page's own
    # fetch(), nor by the crawler's image download (/photo/img.jpg is also a picture candidate)
    assert risky == [], _Site.hits
    assert "/photo/img.jpg" in _Site.hits and "/photo/2" in _Site.hits and "/hop2" in _Site.hits
    # a harmless redirect is still followed: /safe -> /page2 (red3), and its link home (red1)
    assert sorted(m["file"].rsplit("_", 1)[0] for m in run.matches) == ["red1", "red3"]  # /page2 links home
    assert any("not opened" in e and "/logout" in e for e in run.errors)
    assert any("refused" in e and "photo/img.jpg" in e for e in run.errors)


def test_unsigned_crawl_still_follows_redirects_as_before(tmp_path, fake_service, site_port):
    _Site.hits.clear()
    # not signed in: /guarded itself redirects to /signin; the guard is not installed, so nothing is refused
    run = asyncio.run(_crawl(tmp_path, fake_service, f"http://localhost:{site_port}/guarded"))
    assert run.status == "done" and not any("not opened" in e for e in run.errors)


def test_a_risky_start_address_is_not_opened(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/logout?next=/"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True))
    assert run.status == "done" and run.message == RISKY_START_MESSAGE
    assert not [h for h in _Site.hits if h.startswith("/logout")]


def test_queue_resume_skip_and_cancel_from_another_device(tmp_path, fake_service):
    from types import SimpleNamespace

    s = _settings(tmp_path)
    app = create_app(s, service=fake_service, browser=object(), allowed_hosts=["*"])
    with TestClient(app, base_url=LOCAL, client=HERE) as here:
        far = TestClient(app, base_url=LOCAL)  # client "testclient": another device
        assert here.post("/api/queue/pause").status_code == 200
        assert here.post("/api/queue", json={"url": "localhost", "tags": [TAG], "use_signin": True}).status_code == 200
        r = far.post("/api/queue/resume")
        assert r.status_code == 403 and "saved sign-in" in r.json()["detail"]
        assert far.post("/api/queue/skip").status_code == 403
        assert app.state.queue_runner.store.paused is True

        # the queue's running search, cancelled from another device, would let the signed-in one start next
        # Any search cancelled from another device while the queue is not paused would let the signed-in one start
        # next; a paused queue starts nothing, so then Cancel is allowed. A paused signed-in search is resumed only
        # from this PC.
        store = app.state.queue_runner.store
        runs = app.state.manager.runs
        runs["r1"] = SimpleNamespace(finished=False, cancel=lambda: None, status="running",
                                     wait_bounded=lambda: asyncio.sleep(0, True), opts=SimpleNamespace(use_signin=False))
        runs["r2"] = SimpleNamespace(finished=False, status="paused", opts=SimpleNamespace(use_signin=True))
        store.paused = False  # r1 and r2 are not finished: the runner starts nothing
        assert far.post("/api/runs/r1/cancel").status_code == 403
        r = far.post("/api/runs/r2/resume")
        assert r.status_code == 403 and "this PC" in r.json()["detail"]
        store.paused = True
        assert far.post("/api/runs/r1/cancel").status_code == 200
        runs.clear()

        # without a signed-in search waiting, another device may resume as before
        waiting = store.items[0]["id"]
        assert here.post("/api/queue/remove", json={"id": waiting}).status_code == 200
        assert here.post("/api/queue", json={"url": "localhost", "tags": [TAG]}).status_code == 200
        assert far.post("/api/queue/pause").status_code == 200
        assert far.post("/api/queue/resume").status_code == 200
        # (this PC itself may always resume: not run here, it would start the search on a stand-in browser)


def test_manager_keeps_the_newest_snapshot_and_closes_every_browser(tmp_path):
    mgr = SigninManager(tmp_path / "sessions", _headless)
    mgr._gen = 1
    newer, older = {"cookies": [_c("a.com")], "origins": []}, {"cookies": [], "origins": []}
    mgr._keep(1, 2, newer)
    mgr._keep(1, 1, older)  # a slow earlier snapshot ends last: it does not replace the newer one
    assert mgr._snapshot is newer
    mgr._keep(0, 9, older)  # an earlier sign-in's: ignored
    assert mgr._snapshot is newer

    closed = []

    class FakeBrowser:
        def __init__(self, name):
            self.name = name

        async def close(self):
            closed.append(self.name)

    # a hand-closed window whose close() was cut off (its watcher cancelled by Save or Discard) is still closed
    mgr._browser, mgr._closing = FakeBrowser("open"), {FakeBrowser("closing")}
    asyncio.run(mgr._reset())
    assert sorted(closed) == ["closing", "open"] and not mgr._closing


def test_shutdown_while_a_window_is_opening_leaves_no_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(signin_mod, "STEP_TIMEOUT_S", 0.3)

    async def go():
        gate = asyncio.Event()
        launched = []

        async def slow(pw):
            await gate.wait()
            b = await pw.chromium.launch()
            launched.append(b)
            return b

        mgr = SigninManager(tmp_path / "sessions", slow)
        start = asyncio.create_task(mgr.start("http://localhost:1/"))
        await asyncio.sleep(0.5)  # Playwright started, the launcher waiting
        await mgr.aclose()  # gives up waiting for the start after STEP_TIMEOUT_S
        gate.set()
        with pytest.raises(SigninError) as e:
            await start
        assert e.value.status == 503
        # either the launch failed (shutdown stopped Playwright under it) or the browser it made was closed
        assert all(not b.is_connected() for b in launched)
        assert mgr._pw is None and mgr.state()["active"] is False
        with pytest.raises(SigninError):
            await mgr.start("http://localhost:1/")

    asyncio.run(go())


def test_signed_in_redirects_keep_methods_and_ask_once(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/extras"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    _Site.posts.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True))
    assert run.status == "done", run.message
    # (a) the page's own fetch() POST, answered 307: /form2 gets the same method, body and content type, once
    assert _Site.posts.count(("/form", b"a=1&b=2", "application/x-www-form-urlencoded")) == 1, _Site.posts
    assert _Site.posts.count(("/form2", b"a=1&b=2", "application/x-www-form-urlencoded")) == 1, _Site.posts
    # the same for a form sent by POST as a page load
    assert _Site.posts.count(("/form", b"f=1", "application/x-www-form-urlencoded")) == 1, _Site.posts
    assert _Site.posts.count(("/form2", b"f=1", "application/x-www-form-urlencoded")) == 1, _Site.posts
    # redirects are Chromium's own: a picture redirected to another site is followed, once by the page
    assert _Site.hits.count("/xpic") == 1 and _Site.hits.count("/real-small2.jpg") == 1, " ".join(_Site.hits)
    # (b) a picture whose address redirects: the page asks for the final file once
    assert _Site.hits.count("/pic/1.jpg") == 1 and _Site.hits.count("/real-small.jpg") == 1, _Site.hits
    # (c) a page-load redirect chain (302 then 301) lands on the right address: its picture is listed as found there
    (match,) = run.matches
    assert match["file"].startswith("red1") and match["page"] == f"http://localhost:{site_port}/landing"


def test_signed_in_form_post_redirected_to_another_site_lands_there_by_get(tmp_path, fake_service, site_port):
    url = f"http://localhost:{site_port}/xformpage"
    _save_signin(tmp_path / "sessions", url)
    _Site.hits.clear()
    _Site.posts.clear()
    _Site.landings.clear()
    run = asyncio.run(_crawl(tmp_path, fake_service, url, use_signin=True, max_depth=0))
    assert run.status == "done", run.message
    # the form was sent once; the other site's page was only ever asked for with GET
    assert [p for p in _Site.posts if p[0] == "/xform"] == [("/xform", b"x=9", "application/x-www-form-urlencoded")]
    assert not [p for p in _Site.posts if p[0] == "/xlanding"]
    # the browser itself went there (Chromium's own redirect: a navigation to 127.0.0.1), once
    assert _Site.landings == [(f"127.0.0.1:{site_port}", "navigate")], _Site.landings


# ---- the signed-in request guard: Chromium's own interception (per-page CDP Fetch + context.route net) -----------
# Each test drives a guarded page against _Hops and asserts on that server's own log: no risky address ever arrives.


HELD_S = 2.0  # how long _Hops holds /held before it answers


class _Hops(http.server.BaseHTTPRequestHandler):
    log: list[tuple[str, str, str, bytes]] = []  # (method, host, path, body) of every request that reached the server

    def log_message(self, *args) -> None:
        pass

    def _go(self, method: str) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        host = (self.headers.get("Host") or "").split(":")[0]
        type(self).log.append((method, host, self.path, body))
        if (self.headers.get("Upgrade") or "").lower() == "websocket":
            return self._echo_web_socket()
        port = self.server.server_address[1]
        a, b = f"http://127.0.0.1:{port}", f"http://localhost:{port}"
        path = urlsplit(self.path).path
        redirects = {
            "/n1": (302, "/n2"), "/n2": (302, "/logout?nav"),
            "/i1": (302, "/i2"), "/i2": (302, "/logout?img"),
            "/f1": (302, "/logout?fetch"),
            "/fr1": (302, f"{a}/logout?xdoc"),
            "/rx": (302, f"{a}/logout?xhop"),
            "/r-logout": (302, "/logout?open2"),
            "/p307": (307, "/p2"),
            "/prgpost": (302, "/done"),
            "/rel1": (302, "/dir/page"),
            "/bs": (302, "\\logout?bs"),
            "/safe-b": (302, "/logout?base"),
            "/bs2": (302, f"{a}\\logout?bs2"),
            "/bs3": (302, "/lo\tgout?bs3"),
            "/badport": (302, "http://127.0.0.1:notaport/x"),
            "/emptyloc": (302, " \t "),
        }
        if path == "/held":  # answered only after the page that asked is gone: a redirect to a sign-out
            time.sleep(HELD_S)
            redirects = {"/held": (302, "/logout?held")}
        if path in redirects:
            status, loc = redirects[path]
            self.send_response(status)
            self.send_header("Location", loc)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        pages = {
            "/imgpage": "<img src='/i1'><img src='/plain?img-done'>",
            "/fetchpage": "<script>fetch('/f1').catch(() => {}).finally(() => fetch('/plain?fetch-done'))</script>",
            "/framepage": f"<iframe src='{b}/xframe'></iframe><iframe src='{b}/fr1'></iframe>",
            "/xframe": (  # served by the other site (localhost): its own requests
                f"<img src='{a}/logout?ximg'><img src='{b}/rx?ximg2'>"
                f"<script>fetch('{a}/logout?xfetch', {{mode: 'no-cors'}}).catch(() => {{}});"
                "fetch('/rx?xfetch2', {mode: 'no-cors'}).catch(() => {});"
                "fetch('/plain?xframe-done').catch(() => {})</script>"
            ),
            "/openpage": (
                f"<a id=l target=_blank href='{a}/logout?link'>x</a>"
                f"<script>window.open('{a}/logout?open1'); window.open('{a}/r-logout');"
                "fetch('/plain?open-done'); setTimeout(() => document.getElementById('l').click(), 50)</script>"
            ),
            "/formblank": (
                "<form target=_blank method=post action='/logout?form1'><input name=a value=1></form>"
                "<script>document.forms[0].submit()</script>"
            ),
            "/formblank2": (
                "<form target=_blank method=get action='/plain'><input name=landed value=1></form>"
                "<script>document.forms[0].submit()</script>"
            ),
            "/postpage": "<script>fetch('/p307', {method: 'POST', body: 'a=1'})</script>",
            "/prg": "<form method=post action='/prgpost'><input name=q value=7></form><script>document.forms[0].submit()</script>",
            "/done": "done",
            "/dir/page": "<img src='pic.jpg'>",
            "/plain": "ok",
            "/logout": "signed out",
            "/p2": "posted",
            "/beaconpage": (  # (the iframe gives a Request of another frame)
                "<iframe src='/plain?inner'></iframe><script>onload = () => {"
                "navigator.sendBeacon('/held?b', 'x');"
                "fetch('/held?k', {keepalive: true}).catch(() => {});"
                "fetch(new Request('/held?r', {keepalive: true})).catch(() => {});"
                "fetch(new frames[0].Request('/held?xr', {keepalive: true})).catch(() => {});"
                "const d = Object.getOwnPropertyDescriptor(window, 'fetch');"
                "fetch('/plain?beacon-' + ('fetchLater' in window) + '-' + typeof WebSocketStream + '-'"
                " + (d && d.writable && d.configurable ? 'plain' : 'locked'))}</script>"
            ),
            "/pingpage": (  # a beacon and a link's ping, the link inside an open shadow root
                "<div id=h></div><script>const r = document.getElementById('h').attachShadow({mode: 'open'});"
                "r.innerHTML = \"<a id=p href='/plain?pinged-nav' ping='/held?ping'>x</a>\";"
                "navigator.sendBeacon('/held?b2', 'x'); r.getElementById('p').click()</script>"
            ),
            "/iframeform": (
                "<iframe name=hid></iframe>"
                "<form target=hid method=post action='/plain?into-frame'><input name=z value=1></form>"
                "<script>document.forms[0].submit()</script>"
            ),
            "/namedwin": (
                "<a id=a target=somewin href='/plain?named'>x</a>"
                "<script>document.getElementById('a').click()</script>"
            ),
            "/xwspage": f"<iframe src='{b}/xws'></iframe>",
            "/xws": (  # served by the other site (localhost): WebSockets to the first site
                f"<script>const bad = new WebSocket('ws://127.0.0.1:{port}/logout-ws?x');"
                f"const ok = new WebSocket('ws://127.0.0.1:{port}/echo-ws?x'); ok.onopen = () => ok.send('hi');"
                f"ok.onmessage = (e) => fetch('{a}/plain?xws-echo-' + e.data, {{mode: 'no-cors'}})</script>"
            ),
            "/basepage": (  # every link opens in a new window, says <base>; the link's address redirects to a sign-out
                "<base target=_blank><a id=a href='/safe-b'>x</a>"
                "<script>setTimeout(() => { document.getElementById('a').click(); fetch('/plain?base-done') }, 50)"
                "</script>"
            ),
            "/popchain": "<script>window.open('/r-logout'); window.open('/n1'); fetch('/plain?pop-done')</script>",
            "/workerpage": (  # a page with a fallback for browsers that do not allow workers
                "<script>let n = 0; const done = (how) => { if (++n === 2) fetch('/plain?worker-' + how) };"
                "const w = new Worker('/w.js'); w.onerror = () => done('fallback');"
                "new SharedWorker('/sw.js').addEventListener('error', () => done('fallback-shared'));"
                "fetch('/plain?worker-went-on')</script>"
            ),
            "/wspage": (
                "<script>const ws = (p) => new WebSocket('ws://' + location.host + p);"
                "const bad = ws('/logout-ws'); bad.onclose = () => fetch('/plain?ws-refused');"
                "const ok = ws('/echo-ws'); ok.onopen = () => ok.send('hi');"
                "ok.onmessage = (e) => fetch('/plain?ws-echo-' + e.data);"
                "fetch('/plain?wss-' + typeof WebSocketStream)</script>"
            ),
        }
        if path == "/dir/pic.jpg":
            data, ctype = _SMALL, "image/jpeg"
        elif path in pages:
            data, ctype = f"<!doctype html><html><body>{pages[path]}</body></html>".encode(), "text/html"
        else:
            data, ctype = b"", "text/plain"
        self.send_response(200 if path in pages or path == "/dir/pic.jpg" else 404)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _echo_web_socket(self) -> None:
        """A WebSocket handshake, then one text frame echoed back."""
        key = self.headers.get("Sec-WebSocket-Key") or ""
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept.decode())
        self.end_headers()
        self.wfile.flush()
        try:
            head = self.rfile.read(2)
            n = head[1] & 127
            mask = self.rfile.read(4)
            data = bytes(c ^ mask[i % 4] for i, c in enumerate(self.rfile.read(n)))
            self.wfile.write(bytes([0x81, len(data)]) + data)
            self.wfile.flush()
            self.rfile.read(1)  # until the browser closes it
        except (OSError, IndexError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        self._go("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._go("POST")


@pytest.fixture(scope="module")
def hops_port():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hops)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def _risky_hits() -> list[tuple[str, str, str, bytes]]:
    return [e for e in _Hops.log if "logout" in e[2] and not e[2].startswith("/r-logout")]


def _paths() -> list[str]:
    return [e[2] for e in _Hops.log]


def _with_guard(tmp_path, service, body, timeout=45.0) -> Run:
    """Runs `body(run)` with a signed-in run's guarded browser context (the same setup as a crawl's); bounded."""
    async def go() -> Run:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch()
            try:
                opts = RunOptions(url="http://127.0.0.1/", tag_id="red_shape", rubric="red", threshold=0.8,
                                  use_signin=True)
                run = Run("g", opts, _settings(tmp_path), service, browser)
                run._context = await browser.new_context(service_workers="block")
                run._signed_in = True
                await run._install_guard()
                await asyncio.wait_for(body(run), timeout)
                return run
            finally:
                await browser.close()

    _Hops.log.clear()
    return asyncio.run(go())


async def _own_page(run: Run):
    """A page opened the way load_page opens one, with its guard set up before it loads anything."""
    run._expect_own_page = True
    page = await run._context.new_page()
    await run._guard_page(page)
    return page


async def _open(run: Run, url: str, done: str):
    page = await _own_page(run)
    try:
        await page.goto(url, wait_until="commit", timeout=10_000)
    except Exception:  # noqa: BLE001 - a navigation the guard blocked
        pass
    await _until(lambda: any(done in p for p in _paths()), timeout=10)
    await asyncio.sleep(0.5)  # anything still in flight would show now
    return page


def test_guard_blocks_risky_hops_of_navigations_pictures_and_fetches(tmp_path, fake_service, hops_port):
    a = f"http://127.0.0.1:{hops_port}"

    async def body(run):
        page = await _own_page(run)
        with pytest.raises(Exception):  # noqa: B017 - 302 -> 302 -> /logout: the last hop is blocked
            await page.goto(f"{a}/n1", timeout=10_000)
        assert "/n2" in _paths()
        await _open(run, f"{a}/imgpage", "img-done")
        await _until(lambda: "/i2" in _paths(), timeout=10)
        await _open(run, f"{a}/fetchpage", "fetch-done")
        assert "/f1" in _paths()

    run = _with_guard(tmp_path, fake_service, body)
    assert _risky_hits() == [], _Hops.log
    assert any("not opened" in e and "/logout?nav" in e and "(a redirect from" in e and "/n2" in e for e in run.errors)
    assert sum("/logout?nav" in e for e in run.errors) == 1  # told once per address
    assert run.stats["links_filtered"] >= 3


def test_guard_covers_a_cross_site_frame_and_its_own_requests(tmp_path, fake_service, hops_port):
    async def body(run):
        await _open(run, f"http://127.0.0.1:{hops_port}/framepage", "xframe-done")
        await _until(lambda: _paths().count("/rx?ximg2") + _paths().count("/rx?xfetch2") == 2, timeout=10)
        assert "/fr1" in _paths()

    _with_guard(tmp_path, fake_service, body)
    assert _risky_hits() == [], _Hops.log
    assert ("GET", "localhost", "/xframe", b"") in _Hops.log  # the frame itself came from the other site


def test_guard_stops_popups_and_closes_foreign_pages(tmp_path, fake_service, hops_port):
    async def body(run):
        page = await _open(run, f"http://127.0.0.1:{hops_port}/openpage", "open-done")
        await asyncio.sleep(0.5)  # the link click comes 50 ms later
        assert run._context.pages == [page]

    _with_guard(tmp_path, fake_service, body)
    assert _risky_hits() == [], _Hops.log
    assert "/r-logout" not in _paths()  # window.open does nothing at all


def test_guard_keeps_the_crawl_page_when_a_form_opens_a_new_window(tmp_path, fake_service, hops_port):
    """An auto-submitted target=_blank form (an ad, say) opens a window that is not the crawler's: nothing of it leaves
    the browser, it is closed, and the crawl's page stays where it is."""
    a = f"http://127.0.0.1:{hops_port}"

    async def body(run):
        page = await _own_page(run)
        for path in ("/formblank", "/formblank2"):
            await page.goto(a + path, timeout=10_000)
            await asyncio.sleep(1.0)
            await _until(lambda: run._context.pages == [page], timeout=10)
            assert page.url == a + path

    _with_guard(tmp_path, fake_service, body)
    assert _risky_hits() == [], _Hops.log
    assert "/plain?landed=1" not in _paths(), _Hops.log


def test_guard_lets_chromium_redirect_posts_pages_and_relative_pictures(tmp_path, fake_service, hops_port):
    a = f"http://127.0.0.1:{hops_port}"
    found: list = []

    async def body(run):
        await _open(run, f"{a}/postpage", "/p2")
        page = await _own_page(run)
        await page.goto(f"{a}/prg", timeout=10_000)
        await page.wait_for_url(f"{a}/done", timeout=10_000)  # the page knows its real address
        run._expect_own_page = True  # as Run._crawl does before load_page
        found.append(await load_page(run._context, f"{a}/rel1", 10, 0, on_page=run._guard_page))

    _with_guard(tmp_path, fake_service, body)
    assert [e for e in _Hops.log if e[2] in ("/p307", "/p2")] == [("POST", "127.0.0.1", "/p307", b"a=1"),
                                                                    ("POST", "127.0.0.1", "/p2", b"a=1")]
    assert [e for e in _Hops.log if e[2] in ("/prgpost", "/done")] == [("POST", "127.0.0.1", "/prgpost", b"q=7"),
                                                                        ("GET", "127.0.0.1", "/done", b"")]
    (result,) = found
    assert result.url == f"{a}/dir/page"
    assert [c.url for c in result.images] == [f"{a}/dir/pic.jpg"]
    assert "/dir/pic.jpg" in _paths()  # the browser read the relative address against the redirected page


def test_guard_fails_a_request_when_the_check_raises(tmp_path, fake_service, hops_port, monkeypatch):
    import crawler_app.runs as runs_mod

    real = runs_mod.risky_link

    def broken(url):
        if "/plain?boom" in url:
            raise RuntimeError("check failed")
        return real(url)

    monkeypatch.setattr(runs_mod, "risky_link", broken)

    async def body(run):
        page = await _own_page(run)
        t0 = time.monotonic()
        with pytest.raises(Exception, match="ERR_BLOCKED_BY_CLIENT"):  # noqa: B017
            await page.goto(f"http://127.0.0.1:{hops_port}/plain?boom", timeout=10_000)
        assert time.monotonic() - t0 < 5  # failed at once, not left hanging until the timeout
        page = await _own_page(run)  # (the first one shows Chromium's error page)
        await page.goto(f"http://127.0.0.1:{hops_port}/plain?fine", timeout=10_000)  # the guard still works

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?boom" not in _paths() and "/plain?fine" in _paths()


def test_guard_setup_failure_means_the_page_is_not_loaded(tmp_path, fake_service, hops_port):
    from crawler_app.crawler import PageError

    class _NoEnable:
        def on(self, *_):
            pass

        async def send(self, method, params=None):
            raise RuntimeError(f"{method} refused")

        async def detach(self):
            pass

    async def body(run):
        async def no_session(page):
            raise RuntimeError("no CDP here")

        async def bad_session(page):
            return _NoEnable()

        for fake, why in ((no_session, "no CDP here"), (bad_session, "Fetch.enable refused")):
            run._context.new_cdp_session = fake
            run._expect_own_page = True
            with pytest.raises(PageError, match=f"could not watch the page's requests \\({why}\\)"):
                await load_page(run._context, f"http://127.0.0.1:{hops_port}/plain?unguarded", 10, 0,
                                on_page=run._guard_page)
        assert run._context.pages == []  # load_page closed it

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?unguarded" not in _paths()


def test_guarded_get_reads_locations_as_a_browser_does(tmp_path, hops_port):
    from playwright.async_api import Error as PlaywrightError

    from crawler_app.crawler import RiskyAddress, guarded_get, redirect_target

    assert redirect_target("http://h/a", 302, {"location": "\\logout"}) == "http://h/logout"
    assert redirect_target("http://h/a", 302, {"location": " /lo\tg\nout "}) == "http://h/logout"
    assert risky_link("http://h\\logout") and risky_link("http://h/log\tout") and risky_link("\\\\h\\sign-out")
    with pytest.raises(ValueError):
        redirect_target("http://h/a", 302, {"location": "http://h:port/"})

    async def go():
        async with async_playwright() as pw:
            api = await pw.request.new_context()
            try:
                for path in ("/bs", "/bs2", "/bs3"):
                    with pytest.raises(RiskyAddress):
                        await guarded_get(api, f"http://127.0.0.1:{hops_port}{path}", risky_link)
                with pytest.raises(PlaywrightError, match="cannot be read"):  # not a ValueError past the caller
                    await guarded_get(api, f"http://127.0.0.1:{hops_port}/badport", risky_link)
            finally:
                await api.dispose()

    _Hops.log.clear()
    asyncio.run(go())
    assert _risky_hits() == [], _Hops.log


def test_guard_keeps_the_crawl_page_when_a_base_target_link_opens_a_new_window(tmp_path, fake_service, hops_port):
    async def body(run):
        page = await _open(run, f"http://127.0.0.1:{hops_port}/basepage", "base-done")
        await _until(lambda: run._context.pages == [page], timeout=10)
        assert page.url.endswith("/basepage")

    _with_guard(tmp_path, fake_service, body)
    assert _risky_hits() == [], _Hops.log
    assert "/safe-b" not in _paths(), _Hops.log  # the new window never asked for it, so never reached its redirect


def test_guard_blocks_every_request_of_a_popup_that_gets_through(tmp_path, fake_service, hops_port, monkeypatch):
    """With SIGNED_IN_JS out of the way, real popups open: not one of their requests leaves the browser, so they
    never reach a redirect step (Codex's case: a <base target=_blank> link to /safe-b, which redirects to /logout)."""
    import crawler_app.runs as runs_mod

    monkeypatch.setattr(runs_mod, "SIGNED_IN_JS", "(() => {})();")
    placed: list[tuple[str, str]] = []  # (address, what request.frame.page gave) for every request of the net
    real = Run._guard_net

    async def spy(self, route):
        try:
            page = route.request.frame.page
            what = "own" if page in self._own_pages else ("none" if page is None else "foreign")
        except Exception as e:  # noqa: BLE001
            what = f"raised {type(e).__name__}"
        placed.append((urlsplit(route.request.url).path, what))
        await real(self, route)

    monkeypatch.setattr(Run, "_guard_net", spy)

    async def body(run):
        page = await _open(run, f"http://127.0.0.1:{hops_port}/basepage", "base-done")
        await _open(run, f"http://127.0.0.1:{hops_port}/popchain", "pop-done")
        await _until(lambda: run._context.pages == [] or all(p in run._own_pages for p in run._context.pages), 10)
        assert page.is_closed() or page in run._own_pages

    _with_guard(tmp_path, fake_service, body)
    assert not {"/safe-b", "/r-logout", "/n1", "/n2"} & set(urlsplit(p).path for p in _paths()), _Hops.log
    assert _risky_hits() == [], _Hops.log
    popup_firsts = [w for p, w in placed if p in ("/safe-b", "/r-logout", "/n1")]
    assert popup_firsts and all(w != "own" for w in popup_firsts), placed


def test_guard_refuses_workers_so_a_page_falls_back(tmp_path, fake_service, hops_port):
    async def body(run):
        await _open(run, f"http://127.0.0.1:{hops_port}/workerpage", "/plain?worker-went-on")
        await _until(lambda: any(x.startswith("/plain?worker-fallback") for x in _paths()), timeout=10)

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?worker-went-on" in _paths(), _paths()  # nothing thrown: the rest of the script ran
    assert any(x.startswith("/plain?worker-fallback") for x in _paths()), _paths()  # both reported an error
    assert "/w.js" not in _paths() and "/sw.js" not in _paths(), _Hops.log


def test_guard_checks_web_sockets(tmp_path, fake_service, hops_port):
    async def body(run):
        await _open(run, f"http://127.0.0.1:{hops_port}/wspage", "ws-echo-hi")  # a safe WebSocket works as before
        await _until(lambda: "/plain?ws-refused" in _paths(), timeout=10)
        # a page the crawler did not open (its content set without a request) gets no WebSocket at all
        run._expect_own_page = True  # (so that it stays open for the test)
        other = await run._context.new_page()
        run._expect_own_page = False
        await other.set_content(f"<script>const s = new WebSocket('ws://127.0.0.1:{hops_port}/echo-ws?foreign');"
                                "s.onclose = () => { document.title = 'closed' }</script>")
        await other.wait_for_function("document.title === 'closed'", timeout=10_000)

    run = _with_guard(tmp_path, fake_service, body)
    assert "/plain?wss-undefined" in _paths(), _paths()  # WebSocketStream (unseen by route_web_socket) is gone
    assert "/logout-ws" not in _paths() and "/echo-ws?foreign" not in _paths(), _Hops.log
    assert _paths().count("/echo-ws") == 1
    assert any("not opened" in e and "/logout-ws" in e for e in run.errors)


def test_guard_sends_nothing_after_the_page_is_gone(tmp_path, fake_service, hops_port):
    """Beacons and pings never go out (a shadow-DOM link's ping too), and keepalive fetches, a Request of another frame
    included, are plain ones: answered (302 to /logout) only after the page closed, nothing reaches /logout."""
    async def body(run):
        await _open(run, f"http://127.0.0.1:{hops_port}/pingpage", "/plain?pinged-nav")
        page = await _open(run, f"http://127.0.0.1:{hops_port}/beaconpage", "beacon-")
        await _until(lambda: all(f"/held?{q}" in _paths() for q in ("k", "r", "xr")), timeout=10)
        await page.close()
        await asyncio.sleep(HELD_S + 2.5)  # the held answers go out now, to a closed page

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?beacon-false-undefined-plain" in _paths(), _paths()  # fetch can still be wrapped by the site
    assert not {"/held?b", "/held?b2", "/held?ping"} & set(_paths()), _Hops.log
    assert _risky_hits() == [], _Hops.log


def test_guard_lets_a_form_post_into_a_frame_of_the_page(tmp_path, fake_service, hops_port):
    a = f"http://127.0.0.1:{hops_port}"

    async def body(run):
        page = await _own_page(run)
        await page.goto(f"{a}/iframeform", timeout=10_000)
        await _until(lambda: ("POST", "127.0.0.1", "/plain?into-frame", b"z=1") in _Hops.log, timeout=10)
        await page.wait_for_function("document.querySelector('iframe').contentWindow.location.search"
                                     " === '?into-frame'", timeout=10_000)
        await asyncio.sleep(0.3)
        assert page.url == f"{a}/iframeform"  # the crawl's page stayed where it was
        await page.goto(f"{a}/namedwin", timeout=10_000)  # a name that is no frame: a new window, blocked and closed
        await _until(lambda: run._context.pages == [page], timeout=10)
        assert page.url == f"{a}/namedwin"

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?named" not in _paths(), _Hops.log


def test_guard_owns_only_the_new_page_when_the_last_close_hung(tmp_path, fake_service, hops_port, monkeypatch):
    """Page 1's close timed out (it is still open) and it opens a popup while page 2 is being made: the popup never
    becomes the crawler's own, page 2 is not closed, and page 1 loses its place."""
    import crawler_app.runs as runs_mod

    monkeypatch.setattr(runs_mod, "SIGNED_IN_JS", "(() => {})();")  # so that page 1 can open a real popup
    a = f"http://127.0.0.1:{hops_port}"

    async def body(run):
        page1 = await _own_page(run)
        await page1.goto(f"{a}/plain?p1", timeout=10_000)
        run._expect_own_page = True  # load_page is making page 2 now
        await page1.evaluate(f"window.open('{a}/plain?late-popup')")
        await _until(lambda: len(run._context.pages) == 2, timeout=10)
        page2 = await run._context.new_page()
        await asyncio.sleep(0.2)  # every "page" event has been handled
        await run._guard_page(page2)
        assert run._own_pages == {page2} and not run._expect_own_page
        await _until(lambda: run._context.pages == [page2], timeout=15)  # popup and page 1 closed, page 2 kept
        await page2.goto(f"{a}/plain?p2", timeout=10_000)

    _with_guard(tmp_path, fake_service, body)
    assert "/plain?late-popup" not in _paths() and "/plain?p2" in _paths(), _Hops.log


def test_guard_checks_web_sockets_of_a_cross_site_frame(tmp_path, fake_service, hops_port):
    async def body(run):
        await _open(run, f"http://127.0.0.1:{hops_port}/xwspage", "xws-echo-hi")

    run = _with_guard(tmp_path, fake_service, body)
    assert ("GET", "localhost", "/xws", b"") in _Hops.log
    assert "/logout-ws?x" not in _paths() and _paths().count("/echo-ws?x") == 1, _Hops.log
    assert any("not opened" in e and "/logout-ws?x" in e for e in run.errors)


def test_backslashes_are_slashes_only_before_the_query_and_an_empty_location_fails(hops_port):
    from playwright.async_api import Error as PlaywrightError

    from crawler_app.crawler import guarded_get, redirect_target
    from crawler_app.urls import whatwg_clean

    assert whatwg_clean("https://h\\a\\b?sig=a\\b#c\\d") == "https://h/a/b?sig=a\\b#c\\d"
    assert whatwg_clean("https://h/p#frag\\x?y\\z") == "https://h/p#frag\\x?y\\z"
    assert redirect_target("https://h/a", 302, {"location": "/img.jpg?sig=a\\b"}) == "https://h/img.jpg?sig=a\\b"
    with pytest.raises(ValueError):
        redirect_target("https://h/a", 302, {"location": " \t\r\n "})

    async def go():
        async with async_playwright() as pw:
            api = await pw.request.new_context()
            try:
                # the header arrives empty (HTTP trims it): no redirect, the answer itself, asked once
                try:
                    resp = await guarded_get(api, f"http://127.0.0.1:{hops_port}/emptyloc", risky_link)
                    assert resp.status == 302
                    await resp.dispose()
                except PlaywrightError as e:  # or refused as unreadable: never a loop
                    assert "cannot be read" in str(e) or "Parse Error" in str(e)
            finally:
                await api.dispose()

    _Hops.log.clear()
    asyncio.run(go())
    assert _paths() == ["/emptyloc"]  # asked once, not over and over
