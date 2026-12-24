"""Pure URL / srcset / file-type helpers (no I/O, unit-tested)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

TRACKING_PARAMS = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "ref_src", "_ga", "yclid"}

# Links with these extensions are files, not pages, so the crawler never opens them.
NON_PAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".ico", ".avif", ".heic", ".tif", ".tiff",
    ".pdf", ".zip", ".rar", ".7z", ".gz", ".tar", ".exe", ".msi", ".dmg", ".apk", ".iso",
    ".mp4", ".webm", ".mov", ".avi", ".mkv", ".mp3", ".wav", ".ogg", ".flac",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv", ".txt", ".xml", ".json", ".rss",
    ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
}


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k.startswith("utm_") or k in TRACKING_PARAMS


def _clean_netloc(scheme: str, host: str, port: int | None) -> str:
    default = {"http": 80, "https": 443}[scheme]
    if ":" in host:  # an IPv6 address: urlsplit drops its brackets, the URL needs them back
        host = f"[{host}]"
    return host if port in (None, default) else f"{host}:{port}"


def normalize_page_url(url: str, base: str | None = None) -> str | None:
    """Absolute http(s) page URL without fragment, credentials or tracking params; None if not crawlable.
    Query parts are kept verbatim (never re-encoded) so they still match what the server expects."""
    try:
        p = urlsplit(urljoin(base, url.strip()) if base else url.strip())
        scheme = p.scheme.lower()
        if scheme not in ("http", "https") or not p.hostname:
            return None
        netloc = _clean_netloc(scheme, p.hostname.lower(), p.port)
    except ValueError:
        return None
    query = "&".join(q for q in p.query.split("&") if q and not _is_tracking(q.split("=", 1)[0]))
    return urlunsplit((scheme, netloc, p.path or "/", query, ""))


def normalize_image_url(url: str, base: str | None = None) -> str | None:
    """Absolute http(s) or data: image URL with the fragment dropped. The query is untouched
    (CDN signatures live there)."""
    url = (url or "").strip()
    if not url:
        return None
    if url[:5].lower() == "data:":
        return url
    try:
        p = urlsplit(urljoin(base, url) if base else url)
        scheme = p.scheme.lower()
        if scheme not in ("http", "https") or not p.hostname:
            return None
        netloc = _clean_netloc(scheme, p.hostname.lower(), p.port)
    except ValueError:
        return None
    return urlunsplit((scheme, netloc, p.path or "/", p.query, ""))


def site_key(url: str) -> str:
    """Host used for the same-site check; `www.example.com` and `example.com` are the same site."""
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


# ---- 1.13.0: sign-ins (see signin.py) ------------------------------------------------------------------------

# Public suffixes of more than one label that a cookie must never be shared across. There is no public-suffix
# library here, so this short list holds the common ones only; one-label suffixes (.com, .uk, .io) are refused by
# the two-label rule in cookie_domain_ok. A parent domain in this list is never kept, so a session saved for
# shop.example.co.uk never carries a cookie set for .co.uk.
MULTI_LABEL_PUBLIC_SUFFIXES = frozenset({
    # country second levels
    "co.uk", "org.uk", "me.uk", "ac.uk", "gov.uk", "ltd.uk", "plc.uk", "net.uk", "sch.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "asn.au", "id.au",
    "co.nz", "org.nz", "net.nz", "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "co.kr", "or.kr",
    "com.br", "net.br", "org.br", "com.cn", "net.cn", "org.cn", "com.hk", "com.tw", "com.sg", "com.my",
    "co.in", "net.in", "org.in", "co.za", "org.za", "com.mx", "com.ar", "com.tr", "com.ua", "co.il", "com.pl",
    "co.id", "co.th", "com.vn", "com.ph",
    # hosting platforms whose subdomains belong to different people
    "github.io", "gitlab.io", "blogspot.com", "herokuapp.com", "netlify.app", "vercel.app", "pages.dev",
    "workers.dev", "appspot.com", "web.app", "firebaseapp.com", "azurewebsites.net", "cloudfront.net",
    "s3.amazonaws.com", "neocities.org", "glitch.me", "fly.dev", "onrender.com",
})


def _ascii_host(host: str) -> str:
    """Lower case, no trailing dot, an international name as punycode. ValueError when it cannot be encoded."""
    host = host.strip().rstrip(".").lower()
    if not host:
        raise ValueError("no host name")
    if host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError as e:
        raise ValueError(f"cannot read the host name {host!r}") from e


def _is_ip(host: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def signin_host(url: str) -> str:
    """The host name of an http(s) address as cookies see it: lower case, punycode, no port, no trailing dot.
    ValueError for anything else."""
    try:
        p = urlsplit((url or "").strip())
        host = p.hostname
    except ValueError as e:
        raise ValueError("not a website address") from e
    if p.scheme.lower() not in ("http", "https") or not host:
        raise ValueError("give an http or https website address")
    return _ascii_host(host)


def signin_key(url: str) -> str:
    """What a saved sign-in belongs to: the address's host (signin_host) without a leading "www.". ValueError
    for an address that is not an http(s) website, and for one whose key would be a public suffix (www.github.io:
    a sign-in there would take in every github.io site)."""
    host = signin_host(url)
    key = host[4:] if host.startswith("www.") and len(host) > 4 else host
    if _suffix_key(host, key):
        raise ValueError(f"{key} is shared by many different sites; sign in at the site's own address (name.{key})")
    return key


def _suffix_key(host: str, key: str) -> bool:
    """A sign-in key that is a public suffix: one in MULTI_LABEL_PUBLIC_SUFFIXES, or a one-label key reached by
    dropping "www." (www.com gives "com"). A one-label host typed as it is (localhost, a PC on the network) is fine."""
    return key in MULTI_LABEL_PUBLIC_SUFFIXES or ("." not in key and key != host)


def cookie_domain_ok(domain: str, host: str) -> bool:
    """Whether a cookie set for `domain` belongs to the sign-in made at `host` (signin_host): its domain is the
    host itself, a subdomain of the host's sign-in key (www. dropped), or a parent domain the host lies under that
    is not a public suffix (two labels at least, not in MULTI_LABEL_PUBLIC_SUFFIXES). So `.example.com` is kept
    for members.example.com, a sign-in provider's (accounts.google.com) is not. An IP address or a one-label host
    (localhost) only keeps its own cookies."""
    try:
        d = _ascii_host((domain or "").lstrip("."))
        host = _ascii_host(host)
    except ValueError:
        return False
    key = host[4:] if host.startswith("www.") and len(host) > 4 else host
    # No accept path below skips this: a public suffix is never a cookie domain or a sign-in key (see signin_key).
    if d in MULTI_LABEL_PUBLIC_SUFFIXES or _suffix_key(host, key):
        return False
    if d == host:
        return True
    if _is_ip(host) or _is_ip(d) or "." not in host:
        return False
    if d == key or d.endswith("." + key):
        return True
    return host.endswith("." + d) and d.count(".") >= 1 and d not in MULTI_LABEL_PUBLIC_SUFFIXES


def origin_ok(origin: str, host: str) -> bool:
    """cookie_domain_ok for a localStorage origin ("https://example.com:8443"): http(s) only."""
    try:
        return cookie_domain_ok(signin_host(origin), host)
    except ValueError:
        return False


# Links a signed-in crawl never follows: they could sign the user out or change the account. Whole words or path
# segments only ("delete_account", "/logout.php" and "?action=remove" count, "removed" and "deleted-scenes" do not),
# case-insensitive, in the path or the query.
_RISKY_LINK = re.compile(
    r"(?<![a-z0-9])(?:log[-_]?out|sign[-_]?out|log[-_]?off|delete|remove|unsubscribe|deactivate)(?![a-z0-9])"
)


_URL_TABS = str.maketrans("", "", "\t\r\n")


def whatwg_clean(url: str) -> str:
    """An address as a browser reads it (the WHATWG URL rules Chromium and Playwright follow): tabs and line breaks
    anywhere are dropped, leading and trailing spaces and control characters too, and a backslash before the query or
    fragment counts as a slash. So `https://site\\logout` is https://site/logout, not a host named "site\\logout",
    while `?sig=a\\b` keeps its backslash."""
    url = (url or "").translate(_URL_TABS).strip("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f"
                                              "\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d"
                                              "\x1e\x1f ")
    cut = min((i for i in (url.find("?"), url.find("#")) if i >= 0), default=len(url))
    return url[:cut].replace("\\", "/") + url[cut:]


_DOT = re.compile(r"(?:\.|%2e)", re.IGNORECASE)


def remove_dot_segments(path: str) -> str:
    """A path as a browser asks for it: `.` and `..` segments (also written %2e) are worked out, empty ones (`//`) are
    kept. So `/open/../private/a.jpg` is /private/a.jpg, whatever address it was written as."""
    out: list[str] = []
    segments = path.split("/")[1:] if path.startswith("/") else path.split("/")
    for i, seg in enumerate(segments):
        dots = _DOT.sub(".", seg)
        if dots == "..":
            if out:
                out.pop()
        elif dots != ".":
            out.append(seg)
            continue
        if i == len(segments) - 1:
            out.append("")  # `/a/..` and `/a/.` are folders
    return "/" + "/".join(out)


_HTTP = re.compile(r"(https?):", re.IGNORECASE)


def browser_url(url: str, base_scheme: str = "") -> str:
    """whatwg_clean, plus the slashes of an http(s) address as a browser reads them: however many come before the
    host (none, `http:/host`, `///host`), they count as two. `http:path` with `base_scheme` http is a relative path."""
    url = whatwg_clean(url)
    if m := _HTTP.match(url):
        rest = url[m.end():]
        if m.group(1).lower() == base_scheme and not rest.startswith("//"):
            return rest
        return f"{m.group(1).lower()}://{rest.lstrip('/')}"
    return "//" + url.lstrip("/") if url.startswith("//") else url


def resolve_url(base: str, ref: str) -> str:
    """`ref` (a redirect's Location) against `base`, as a browser does it. urljoin drops the empty segments of a
    relative path (`img//a.jpg`) and leaves `..` in an absolute one. ValueError when it cannot be read."""
    base = browser_url(base)
    b = urlsplit(base)
    ref = browser_url(ref, b.scheme)
    p, r = urlsplit(urljoin(base, ref)), urlsplit(ref)
    if p.scheme not in ("http", "https"):
        return p.geturl()
    if r.netloc or r.path.startswith("/"):
        path = r.path
    elif r.path:
        path = b.path.rpartition("/")[0] + "/" + r.path
    else:
        path = b.path
    return urlunsplit((p.scheme, p.netloc, remove_dot_segments(path), p.query, p.fragment))


def url_origin(url: str) -> str:
    """scheme://host[:port] with the host in lower case and no default port: one site, one robots.txt."""
    p = urlsplit(browser_url(url))
    scheme = p.scheme.lower()
    user, at, host = p.netloc.rpartition("@")
    netloc = user + at + host.lower()
    default = {"http": ":80", "https": ":443"}.get(scheme)
    if default and netloc.endswith(default):
        netloc = netloc[: -len(default)]
    return f"{scheme}://{netloc}"


# A file of these kinds is a page's script, style, font, picture or video, not an action: its name may say "logout"
# (logout-modal.chunk.js, remove-bg.png) and blocking it can break the page. Only its query can make it risky.
_STATIC_FILE = re.compile(r"\.(?:js|mjs|css|map|woff2?|ttf|otf|png|jpe?g|gif|webp|avif|svg|ico|mp4|webm)$")


def risky_link(url: str) -> bool:
    """A link a signed-in crawl must not open (sign out, delete, remove, unsubscribe, deactivate). Read as a browser
    reads it (whatwg_clean); an address that cannot be read counts as risky. A static file (_STATIC_FILE: its last path
    segment's ending) whose name is more than a risky word is not risky by that name; its folders and query still
    count (`/account/delete/5.jpg`, `/a.js?action=logout`, `/logout.js` stay risky)."""
    try:
        p = urlsplit(whatwg_clean(url))
    except ValueError:
        return True
    path = unquote(p.path).lower()
    folders, _, last = path.rpartition("/")
    # A name with path parameters (`/logout;x=1.js`) is read differently by servers: it gets no exception.
    if ";" not in last and _STATIC_FILE.search(last):
        # A static file is let through by its name only when the name is more than a risky word with an ending
        # (`logout-modal.chunk.js`, not `logout.js` or `sign_out.json.js`): its folders and query are still checked.
        stem = last.split(".", 1)[0]
        if not _RISKY_LINK.fullmatch(stem):
            last = ""
    return bool(_RISKY_LINK.search(folders + "/" + last + "?" + unquote(p.query).lower()))


_LOGIN_SEGMENTS = frozenset({"login", "log-in", "log_in", "signin", "sign-in", "sign_in", "auth"})


def looks_like_login(url: str) -> bool:
    """An address whose path has a sign-in page as a whole segment: /login, /users/sign_in, /auth/, /login.php,
    /session/new. Not /authors/ or /blog/login-tips."""
    try:
        path = unquote(urlsplit(url).path).lower()
    except ValueError:
        return False
    segs = [s for s in path.split("/") if s]
    stems = [s.split(".", 1)[0] for s in segs]
    if any(s in _LOGIN_SEGMENTS for s in stems):
        return True
    return any(a == "session" and b == "new" for a, b in zip(stems, stems[1:]))


def page_key(url: str) -> str:
    """What makes two page URLs the same page for the crawl: the site (www or not), port, path and
    query, but not http vs https. A link to `http://www.example.com/a` is the page already read at
    `https://example.com/a`."""
    p = urlsplit(url)
    default = {"http": 80, "https": 443}.get(p.scheme.lower())
    port = f":{p.port}" if p.port not in (None, default) else ""
    return f"{site_key(url)}{port}{p.path or '/'}?{p.query}"


def path_scope(url: str) -> str:
    """Folder a crawl stays inside when limited to the start page's path, always ending in "/".
    `/gallery/cats` and `/gallery/cats/` both mean the cats folder; `/gallery/cats/index.html` too."""
    path = urlsplit(url).path or "/"
    if not path.endswith("/"):
        last = path.rsplit("/", 1)[1]
        path = path[: -len(last)] if "." in last else path + "/"
    return path


def in_path_scope(url: str, scope: str) -> bool:
    """True if `url` is the scope folder itself or anything below it."""
    path = urlsplit(url).path or "/"
    return path.startswith(scope) or path == scope.rstrip("/")


def looks_like_page(url: str) -> bool:
    return PurePosixPath(urlsplit(url).path.lower()).suffix not in NON_PAGE_EXTS


def _pattern_matches(text: str, pattern: str) -> bool:
    """`pattern` ("*" = any run of characters) found anywhere in `text`: its pieces between the stars
    must appear in order. Plain string search on purpose (no regular expressions, no fnmatch)."""
    pos = 0
    for part in pattern.split("*"):
        if part:
            at = text.find(part, pos)
            if at < 0:
                return False
            pos = at + len(part)
    return True


def link_allowed(url: str, include: Iterable[str] = (), exclude: Iterable[str] = ()) -> bool:
    """Whether a crawl may follow the link `url`. Case-insensitive, against the whole address. A pattern
    without "*" matches if it appears anywhere in the address; "*" matches any run of characters. With
    include patterns the link must match at least one; a link matching any exclude pattern is dropped,
    which wins over include. Empty patterns are ignored; no patterns at all allow every link."""
    text = url.lower()
    inc = [p.lower() for p in include if p]
    exc = [p.lower() for p in exclude if p]
    if any(_pattern_matches(text, p) for p in exc):
        return False
    return not inc or any(_pattern_matches(text, p) for p in inc)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".avif", ".heic", ".tif", ".tiff"}

# Query keys that only ask a CDN to shrink or re-encode the image.
_RESIZE_PARAMS = {
    "w", "h", "width", "height", "resize", "fit", "crop", "dpr", "q", "quality", "size",
    "maxwidth", "maxheight", "mw", "mh", "scale", "thumbnail", "imwidth",
}
# ... and only when the value reads as a size or a mode: `?q=<words>`, `?h=<hash>` and the like say which picture it is.
_NUMBER_VALUE = re.compile(
    r"\d{1,5}(?:\.\d+)?(?:px|%|x|p)?|auto(?::\w+)?|low|medium|high|best|max|both|down|up|canvas", re.IGNORECASE
)
_QUALITY_KEYS = {"q", "quality", "dpr"}  # never more than three digits
_BOX_KEYS = {"size", "resize", "crop", "fit", "thumbnail"}
_BOX_TOKEN = (
    r"(?:[wh]?\d{1,5}(?:\.\d+)?(?:px|xw|xh|w|h|%)?"
    r"|auto|true|false|yes|no|none|cover|contain|crop|max|min|clip|clamp|fill|fillmax|facearea|scale|down|pad|stretch"
    r"|inside|outside|bounds|fit|fixed|exact|limit|width|height|faces?|edges|entropy|attention|smart|focalpoint|focal"
    r"|point|top|bottom|left|right|cent(?:er|re)|middle|north|south|east|west"
    r"|xx?s|s|m|l|x{1,3}l|tiny|mini|icon|pico|thumb|thumbnail|small|compact|medium|normal|large|grande|big|huge|full"
    r"|original|master|square|portrait|landscape)"
)
# An "x" separates only in front of a digit: with one way to read each value, a long one can't make this slow.
_BOX_VALUE = re.compile(
    rf"(?:x(?=\d))?{_BOX_TOKEN}(?:(?:[,:;*|\s_-]+|x(?=\d)){_BOX_TOKEN})*x?[!<>^]?", re.IGNORECASE
)
_WIKIMEDIA_THUMB = re.compile(r"^https?://(?:upload|thumb)\.wikimedia\.org/(.+?)/thumb/(.+)/[^/]+$")
_WP_SIZE = re.compile(r"-(?:\d{2,5}x\d{2,5}|scaled)(?=\.\w{3,4}$)", re.IGNORECASE)
_SHOPIFY_SIZE = re.compile(
    r"_(?:\d+x\d*|\d*x\d+|pico|icon|thumb|small|compact|medium|large|grande|master)(?:_crop_\w+)?(?:@\dx)?(?=\.\w{3,4}$)",
    re.IGNORECASE,
)
_GOOGLE_SIZE_SEG = re.compile(r"/[swh]\d+(?:-[a-z0-9-]+)?/(?=[^/]+$)")
_GOOGLE_SIZE_TAIL = re.compile(r"=[swh]\d+[^/]*$")


def looks_like_image_file(url: str) -> bool:
    if url[:5].lower() == "data:":  # its text is not an address ("data://[x" cannot even be split)
        return False
    try:
        return PurePosixPath(urlsplit(url).path.lower()).suffix in IMAGE_EXTS
    except ValueError:
        return False


def _is_resize_param(part: str) -> bool:
    """A query part (`w=400`) that only sets the size, crop or quality, not one that says which picture it is."""
    key, _, value = part.partition("=")
    key, value = key.lower(), unquote(value)
    if key not in _RESIZE_PARAMS:
        return False
    if not value:
        return True
    if key in _BOX_KEYS:
        value = re.sub(r"^\*[:x,]|[:x,]\*$", "", value)  # 640:* is a width with the height left free
        return bool(_BOX_VALUE.fullmatch(value))
    if key in _QUALITY_KEYS and re.match(r"\d{4}", value):
        return False
    return bool(_NUMBER_VALUE.fullmatch(value))


def original_candidates(url: str) -> list[str]:
    """Best guesses at the full-size original of a resized image URL, most likely first (empty if the
    URL doesn't look resized). Each guess is only tried; the fetcher falls back to `url` itself."""
    if url[:5].lower() == "data:":
        return []
    p = urlsplit(url)
    host = (p.hostname or "").lower()
    out: list[str] = []

    def add(u: str) -> None:
        if u != url and u not in out:
            out.append(u)

    if m := _WIKIMEDIA_THUMB.match(urlunsplit((p.scheme, p.netloc, p.path, "", ""))):
        add(f"https://upload.wikimedia.org/{m.group(1)}/{m.group(2)}")
    if host.endswith(("googleusercontent.com", "blogspot.com", "bp.blogspot.com")):
        path = _GOOGLE_SIZE_SEG.sub("/s0/", p.path)
        path = _GOOGLE_SIZE_TAIL.sub("=s0", path)
        add(urlunsplit((p.scheme, p.netloc, path, p.query, "")))
    if "shopify" in host or "/cdn/shop/" in p.path:
        path = _SHOPIFY_SIZE.sub("", p.path)
        query = "&".join(q for q in p.query.split("&") if q and not _is_resize_param(q))
        add(urlunsplit((p.scheme, p.netloc, path, query, "")))
    if _WP_SIZE.search(p.path):
        add(urlunsplit((p.scheme, p.netloc, _WP_SIZE.sub("", p.path), p.query, "")))
    if p.query:
        parts = [q for q in p.query.split("&") if q]
        kept = [q for q in parts if not _is_resize_param(q)]
        if len(kept) != len(parts):
            add(urlunsplit((p.scheme, p.netloc, p.path, "&".join(kept), "")))
    return out


_DESCRIPTOR = re.compile(r"^(\d+(?:\.\d+)?)([wx])$")
_SRCSET_URL = re.compile(r"[^\s,]\S*")  # commas and whitespace before a URL are skipped, commas inside it are not


def parse_srcset(srcset: str) -> list[tuple[str, float]]:
    """[(url, score)], split the way the HTML standard does it: a URL runs up to the next whitespace, so
    commas inside it (Cloudinary's `c_scale,w_800`, data: URLs) belong to it, and only trailing commas
    end it; its descriptors run up to the next comma. A `w` descriptor scores its width; an `x`
    descriptor scores 1000 px per x, so mixed sets still rank sensibly. No descriptor counts as 1x."""
    out: list[tuple[str, float]] = []
    s = srcset or ""
    i, n = 0, len(s)
    while found := _SRCSET_URL.search(s, i):
        url, i = found.group(), found.end()
        descriptors = ""
        if url.endswith(","):
            url = url.rstrip(",")
        else:
            end = s.find(",", i)
            end = n if end == -1 else end
            descriptors, i = s[i:end], end + 1
        score = 1000.0
        for d in descriptors.split():
            if m := _DESCRIPTOR.match(d.lower()):
                score = float(m.group(1)) * (1 if m.group(2) == "w" else 1000)
                break
        out.append((url, score))
    return out


def is_svg_url(url: str | None) -> bool:
    """An SVG address (a data: URL or a path ending .svg/.svgz): vector images are never fetched, so they
    must not count toward the image budget. .ico and .cur are not here: Pillow reads them. A malformed
    address (e.g. "http://[bad/x") is not one."""
    if not url:
        return False
    if url[:15].lower() == "data:image/svg+":
        return True
    try:
        return urlsplit(url).path.lower().endswith((".svg", ".svgz"))
    except ValueError:
        return False


def best_from_srcsets(srcsets: list[str]) -> str | None:
    """The largest candidate across several srcset strings (an <img> plus its <picture> sources). SVG
    entries are passed over: they are never fetched, and a raster entry of the same picture may follow. A
    data: entry (usually a lazy loader's placeholder) is taken only when there is no other."""
    best: tuple[str, tuple[bool, float]] | None = None
    for s in srcsets:
        for url, score in parse_srcset(s):
            if is_svg_url(url):
                continue
            rank = (url[:5].lower() != "data:", score)
            if best is None or rank > best[1]:
                best = (url, rank)
    return best[0] if best else None


_CSS_URL = re.compile(r"""url\(\s*(['"]?)(.*?)\1\s*\)""")


def css_urls(value: str) -> list[str]:
    return [m.group(2) for m in _CSS_URL.finditer(value or "") if m.group(2)]


def _ftyp_brands(data: bytes) -> set[bytes]:
    """Major and compatible brands of an ISO-BMFF (AVIF/HEIF) file's ftyp box."""
    size = int.from_bytes(data[:4], "big")
    end = min(len(data), size if 16 <= size <= 1024 else 64)
    return {data[8:12]} | {data[k : k + 4] for k in range(16, end - 3, 4)}


# Formats Pillow (the engine) can decode. SVG and ICO are deliberately not here.
def sniff_image(data: bytes, heif_ok: bool = False, avif_ok: bool | None = None) -> tuple[str, str] | None:
    """(extension, mime) from the file's leading bytes, or None if the engine can't decode it.
    AVIF needs Pillow's own AVIF support or pillow-heif (`avif_ok`, default: same as heif_ok); HEIC
    needs pillow-heif (`heif_ok`)."""
    avif_ok = heif_ok if avif_ok is None else avif_ok
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg", "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png", "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif", "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    if data[:2] == b"BM":
        return ".bmp", "image/bmp"
    if data[4:8] == b"ftyp":
        brands = _ftyp_brands(data)
        # An AVIF file may carry "mif1" as its major brand and "avif" only among the compatible ones.
        if brands & {b"avif", b"avis"}:
            return (".avif", "image/avif") if avif_ok else None
        if heif_ok and brands & {b"heic", b"heix", b"mif1", b"msf1", b"heim", b"heis"}:
            return ".heic", "image/heic"
    return None


def file_stem(url: str, max_len: int = 40) -> str:
    """Safe filename stem from the URL's last path segment: [a-z0-9_-] only, never empty."""
    if url[:5].lower() == "data:":
        return "inline"
    if re.match(r"^[a-z][a-z0-9+.-]*://", url, re.IGNORECASE):
        name = PurePosixPath(unquote(urlsplit(url).path)).stem.lower()
    else:  # a local file path (folder scans)
        name = PureWindowsPath(url).stem.lower()
    name = re.sub(r"[^a-z0-9_-]+", "-", name).strip("-_")
    return (name[:max_len].rstrip("-_")) or "image"


def slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].rstrip("-") or "x"
