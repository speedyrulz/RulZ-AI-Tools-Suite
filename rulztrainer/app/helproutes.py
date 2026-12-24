"""The new UI's help (phase 7, docs/new-ui-contract.md "Phase 7"): the topic files and the settings' long texts under
rulztrainer/app/help/, read and checked here, and the read-only routes that serve them. api.mount calls register()
before its catch-all.

The content (written by hand; tests/test_help_content.py checks it):
- help/topics/<id>.md: front matter between two `---` lines (YAML: id, title, group, families, settings, replaces,
  dropped, summary; order optional), then the body in restricted Markdown: no HTML, no images, links only to
  `topic:<id>`, `setting:<key>` and the two external addresses the classic manual has (ALLOWED_URLS).
- help/settings.json: {key: {"long": markdown, "topics": [topic ids]}}, the same restricted Markdown.

GET /help/topics, /help/topics/{id}, /help/settings/{key} and /help/index answer from any device (nothing in them is
private, and nothing token-like may be in them: load() refuses such a file). An id or key is matched against what was
loaded, never joined to a path. The content is read once and read again when a file under help/ changes (its names,
sizes and times). Every route is a plain def (the worker pool, never the event loop)."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from starlette.requests import Request
from starlette.responses import Response

from .answers import JSONResponse
from .security import ApiError

HELP_DIR = Path(__file__).with_name("help")
GROUPS = ("Getting started", "Train", "Models", "Datasets", "Runs", "Compare", "vast.ai", "Reference")
ALLOWED_URLS = ("https://cloud.vast.ai/manage-keys/", "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x")
META_KEYS = ("id", "title", "group", "families", "settings", "replaces", "dropped", "summary")
OPTIONAL_KEYS = ("order",)
TOPIC_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SETTING_KEY = re.compile(r"^[a-z_][a-z0-9_]{0,79}$")
MAX_FILE = 512 * 1024  # one topic file or settings.json (a larger one is refused, not read)

_FENCE = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.M | re.S)
_CODE = re.compile(r"`[^`\n]*`")
_HTML = re.compile(r"<[A-Za-z/!?]")  # (a tag has no space after <: "rank < min" is prose)
_IMAGE = re.compile(r"!\[")
_LINK = re.compile(r"\[([^\]\n]*)\]\(([^)\s]*)(?:\s+\"[^\"]*\")?\)")
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")
_URL = re.compile(r"https?://[^\s)<>\]`\"']+")
_REFDEF = re.compile(r"^[ \t]*\[[^\]\n]+\]:", re.M)  # a reference-style link definition: "[name]: target"
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
# what looks like a token or a key: a Hugging Face token, a long hex string (Civitai keys are 32 hex digits, vast.ai's
# 64), a long run of upper- and lower-case letters and digits mixed (base64, other API keys; a path or a repo name has
# - _ or . in it, which ends the run)
_TOKENS = (re.compile(r"\bhf_[A-Za-z0-9]{10,}"), re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{32,}(?![0-9A-Za-z])"),
           re.compile(r"(?<![A-Za-z0-9+/=_-])(?=[A-Za-z0-9+/=]*[0-9])(?=[A-Za-z0-9+/=]*[a-z])(?=[A-Za-z0-9+/=]*[A-Z])"
                      r"[A-Za-z0-9+/=]{32,}"))


class HelpError(ValueError):
    """A help file is malformed."""


def token_like(text: str) -> list[str]:
    """The parts of a text that look like a token or a key (none may be in the help), each described by its line and
    length only: nothing of its value."""
    found = []
    for pat in _TOKENS:
        for m in pat.finditer(text or ""):
            found.append(f"a token-like string of {len(m.group(0))} characters on line {_line(text, m.start())}")
    return found


def _line(text: str, pos: int) -> int:
    return (text or "").count("\n", 0, pos) + 1


def _blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def strip_code(text: str) -> str:
    """The text with fenced blocks and code spans (where <placeholders> may stand) blanked out: the same length and
    lines, so a position in it is a position in the text."""
    return _CODE.sub(_blank, _FENCE.sub(_blank, text or ""))


def links(text: str) -> list[str]:
    """Every link target of a Markdown text ([x](target) and <https://...>), code left out."""
    return [target for _, target in _link_spots(text)]


def _link_spots(text: str) -> list[tuple[int, str]]:
    """(position, target) of every link, code left out."""
    plain = strip_code(text)
    return sorted([(m.start(), m.group(2)) for m in _LINK.finditer(plain)]
                  + [(m.start(), m.group(1)) for m in _AUTOLINK.finditer(plain)])


def markdown_problems(text: str, where: str) -> list[str]:
    """What the restricted Markdown refuses in a text: HTML, images, a reference-style link definition, a link that is
    not topic:<id> / setting:<key> / an allowed address, a bare address that is not allowed, anything token-like. Each
    problem names the line, never the text found there (it is printed by the loader). (Whether a topic: or setting:
    link leads somewhere is Content.problems', which knows the topics and keys.)"""
    out = []
    text = text or ""
    plain = strip_code(text)
    no_auto = _AUTOLINK.sub(_blank, plain)
    for pat, what in ((_HTML, "HTML is not allowed"), (_IMAGE, "images are not allowed"),
                      (_REFDEF, "reference-style link definitions are not allowed")):
        for m in pat.finditer(no_auto):
            out.append(f"{where} line {_line(text, m.start())}: {what}")
    for pos, target in _link_spots(text):
        if target.startswith(("topic:", "setting:")) or target in ALLOWED_URLS:
            continue
        out.append(f"{where} line {_line(text, pos)}: a link target is not topic:<id>, setting:<key> or one of the "
                   "allowed addresses")
    for m in _URL.finditer(text):
        if m.group(0).rstrip(".,;:") not in ALLOWED_URLS:
            out.append(f"{where} line {_line(text, m.start())}: an address is not one of the allowed ones")
    out += [f"{where}: {tok}" for tok in token_like(text)]
    return out


@dataclass
class Topic:
    id: str
    title: str
    group: str
    families: list[str] | str
    settings: list[str]
    replaces: list[str]
    dropped: list[dict]
    summary: str
    body: str
    order: int = 0
    file: str = ""

    def listing(self) -> dict:
        """What the topic list shows; families null for every family ("all" in the front matter)."""
        return {"id": self.id, "title": self.title, "group": self.group,
                "families": None if self.families == "all" else list(self.families), "summary": self.summary}

    def headings(self) -> list[str]:
        return _HEADING.findall(_FENCE.sub(" ", self.body))


def parse_topic(text: str, name: str = "") -> Topic:
    """A topic file's text as a Topic; HelpError for a malformed one (the front matter's shape, not its links)."""
    text = text.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise HelpError(f"{name}: does not start with a --- front matter line")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise HelpError(f"{name}: the front matter has no closing --- line")
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError as e:
        raise HelpError(f"{name}: the front matter is not YAML ({type(e).__name__})") from None
    if not isinstance(meta, dict):
        raise HelpError(f"{name}: the front matter is not a mapping")
    missing = [k for k in META_KEYS if k not in meta]
    extra = [k for k in meta if k not in META_KEYS + OPTIONAL_KEYS]
    if missing or extra:
        raise HelpError(f"{name}: front matter missing {missing}, {len(extra)} unknown field(s) (allowed: "
                        f"{list(META_KEYS + OPTIONAL_KEYS)})")

    def text_of(key: str) -> str:
        v = meta[key]
        if not isinstance(v, str) or not v.strip():
            raise HelpError(f"{name}: {key} must be a non-empty text")
        return v.strip()

    def list_of(key: str) -> list[str]:
        v = meta[key] if meta[key] is not None else []
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            raise HelpError(f"{name}: {key} must be a list of texts")
        return [x.strip() for x in v]

    tid = text_of("id")
    if not TOPIC_ID.match(tid):
        raise HelpError(f"{name}: id is not lower-case letters, digits and - (64 at most)")
    group = text_of("group")
    if group not in GROUPS:
        raise HelpError(f"{name}: group is not one of {list(GROUPS)}")
    families = meta["families"]
    if families != "all":
        families = list_of("families")
    settings = list_of("settings")
    bad = [k for k in settings if not SETTING_KEY.match(k)]
    if bad:
        raise HelpError(f"{name}: settings has {len(bad)} entr{'y' if len(bad) == 1 else 'ies'} that are not setting "
                        "keys")
    dropped = meta["dropped"] if meta["dropped"] is not None else []
    if not isinstance(dropped, list) or not all(
            isinstance(d, dict) and set(d) == {"item", "reason"} and isinstance(d["item"], str) and d["item"]
            and isinstance(d["reason"], str) and d["reason"].strip() for d in dropped):
        raise HelpError(f"{name}: dropped must be a list of {{item, reason}} (both non-empty texts)")
    order = meta.get("order", 0)
    if isinstance(order, bool) or not isinstance(order, int):
        raise HelpError(f"{name}: order must be a whole number")
    body = text[end + 5:].strip("\n")
    if not body.strip():
        raise HelpError(f"{name}: the body is empty")
    return Topic(id=tid, title=text_of("title"), group=group, families=families, settings=settings,
                 replaces=list_of("replaces"), dropped=[dict(d) for d in dropped], summary=text_of("summary"),
                 body=body, order=order, file=name)


@dataclass
class Content:
    """The help as loaded: topics by id, the settings' texts by key, and what was refused while loading (a file that
    could not be read or parsed is left out; its problem is listed)."""
    topics: dict[str, Topic] = field(default_factory=dict)
    settings: dict[str, dict] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    rev: str = ""

    def ordered(self) -> list[Topic]:
        return sorted(self.topics.values(), key=lambda t: (GROUPS.index(t.group), t.order, t.title.lower(), t.id))

    def problems(self, schema_keys: set[str] | None = None) -> list[str]:
        """Every problem of the content as it is (the loading errors, the Markdown's, links that lead nowhere, a
        topic's settings that are not keys, a settings entry's topics that do not exist). schema_keys: the settings
        that exist (None: the keys of settings.json and the topics' settings are trusted)."""
        out = list(self.errors)
        keys = set(schema_keys) if schema_keys is not None else None

        def check_links(text: str, where: str) -> None:
            for pos, target in _link_spots(text):
                if target.startswith("topic:") and target[6:] not in self.topics:
                    name = target if TOPIC_ID.match(target[6:]) else "topic:<malformed>"
                    out.append(f"{where} line {_line(text, pos)}: link to unknown topic {name!r}")
                elif target.startswith("setting:") and keys is not None and target[8:] not in keys:
                    name = target if SETTING_KEY.match(target[8:]) else "setting:<malformed>"
                    out.append(f"{where} line {_line(text, pos)}: link to unknown setting {name!r}")

        for t in self.ordered():
            where = f"topics/{t.file or t.id + '.md'}"
            out += markdown_problems(t.body, where)
            out += markdown_problems(t.title + "\n" + t.summary, where + " (title/summary)")
            check_links(t.body + "\n" + t.summary, where)
            if keys is not None:
                out += [f"{where}: setting {k!r} is not in the schema" for k in t.settings if k not in keys]
        for key, entry in self.settings.items():
            where = f"settings.json[{key}]"
            if keys is not None and key not in keys:
                out.append(f"{where}: not a setting of the schema")
            out += markdown_problems(entry["long"], where)
            check_links(entry["long"], where)
            out += [f"{where}: topic {t if TOPIC_ID.match(t) else '<malformed>'!r} does not exist"
                    for t in entry["topics"] if t not in self.topics]
        return out

    def index(self) -> dict:
        """The search index: per topic its listing, headings and words (one text: lower-case, unique, space-separated;
        nothing token-like)."""
        topics = []
        for t in self.ordered():
            text = " ".join([t.title, t.summary, t.body])
            words = sorted({w.lower().strip(".+-") for w in _WORD.findall(text)} - {""})
            words = [w for w in words if len(w) >= 2 and not token_like(w)]
            topics.append({**t.listing(), "headings": t.headings(), "words": " ".join(words)})
        return {"rev": self.rev, "topics": topics}


def _read(path: Path) -> str:
    if path.stat().st_size > MAX_FILE:
        raise HelpError(f"{path.name}: larger than {MAX_FILE // 1024} KB")
    return path.read_text(encoding="utf-8")


def parse_settings(text: str) -> dict[str, dict]:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise HelpError(f"settings.json: not JSON ({type(e).__name__})") from None
    if not isinstance(data, dict):
        raise HelpError("settings.json: not an object")
    out = {}
    for key, entry in data.items():
        if not isinstance(key, str) or not SETTING_KEY.match(key):
            raise HelpError("settings.json: an entry's name is not a setting key")
        if not isinstance(entry, dict) or set(entry) != {"long", "topics"} or not isinstance(entry["long"], str) \
                or not isinstance(entry["topics"], list) or not all(isinstance(t, str) for t in entry["topics"]):
            raise HelpError(f"settings.json[{key}]: must be {{\"long\": text, \"topics\": [ids]}}")
        out[key] = {"long": entry["long"], "topics": list(entry["topics"])}
    return out


def signature(help_dir: Path) -> str:
    """What changes when a help file does: the topic files' names, sizes and times, and settings.json's."""
    parts = []
    for p in sorted((help_dir / "topics").glob("*.md")) + [help_dir / "settings.json"]:
        try:
            st = p.stat()
        except OSError:
            continue
        parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def load(help_dir: Path = HELP_DIR) -> Content:
    """Read the help under help_dir. A topic file that holds token-like text (scanned first, before anything is
    parsed or logged), cannot be read or parsed, breaks the restricted Markdown, or whose id is not its file name is
    left out; so is a settings entry that holds token-like text or breaks the Markdown; a settings.json that cannot be
    parsed gives no settings texts. Each problem goes to errors, naming the file, the field or the line, never a value
    found in the file."""
    help_dir = Path(help_dir)
    content = Content(rev=signature(help_dir))
    for path in sorted((help_dir / "topics").glob("*.md")):
        try:
            raw = _read(path)
        except (OSError, UnicodeDecodeError, HelpError) as e:
            content.errors.append(str(e) if isinstance(e, HelpError) else f"{path.name}: {type(e).__name__}")
            continue
        secret = token_like(raw)
        if secret:
            content.errors.append(f"{path.name}: {secret[0]}: left out")
            continue
        try:
            topic = parse_topic(raw, path.name)
        except HelpError as e:
            content.errors.append(str(e))
            continue
        if path.stem != topic.id:
            content.errors.append(f"{path.name}: its id does not match the file name (the file must be named <id>.md)")
            continue
        refused = markdown_problems(topic.body, f"{path.name} (body)") \
            + markdown_problems(topic.title + "\n" + topic.summary, f"{path.name} (title/summary)")
        if refused:
            content.errors += [f"{r}: left out" for r in refused]
            continue
        content.topics[topic.id] = topic
    try:
        raw = _read(help_dir / "settings.json")
        settings = parse_settings(raw)
    except FileNotFoundError:
        settings = {}
    except (OSError, UnicodeDecodeError, HelpError) as e:
        content.errors.append(str(e) if isinstance(e, HelpError) else f"settings.json: {type(e).__name__}")
        settings = {}
    for key, entry in settings.items():
        refused = markdown_problems(entry["long"], f"settings.json[{key}]")
        if refused:
            content.errors += [f"{r}: left out" for r in refused]
            continue
        content.settings[key] = entry
    return content


class HelpStore:
    """The help, loaded once and loaded again when a file under help/ changes."""

    def __init__(self, help_dir: Path = HELP_DIR):
        self.help_dir = Path(help_dir)
        self._lock = threading.Lock()
        self._content: Content | None = None

    def get(self) -> Content:
        sig = signature(self.help_dir)
        with self._lock:
            if self._content is None or self._content.rev != sig:
                self._content = load(self.help_dir)
                for problem in self._content.errors:
                    print(f"[help] {problem}", flush=True)
            return self._content


def register(api, ui, *, no_store: dict) -> None:
    """The /help routes (read-only, any device). ui.hooks.help_dir (when given) replaces help/ (tests, the demo)."""
    help_dir = getattr(ui.hooks, "help_dir", None)
    store = HelpStore(Path(help_dir) if help_dir else HELP_DIR)
    ui.help = store

    def reply(data, status: int = 200, headers: dict | None = None) -> Response:
        return JSONResponse(data, status_code=status, headers=headers or no_store)

    def etagged(request: Request, data: dict) -> Response:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        etag = '"' + hashlib.sha256(body).hexdigest()[:32] + '"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        match = request.headers.get("if-none-match") or ""
        if etag in [t.strip().removeprefix("W/") for t in match.split(",")]:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    @api.get("/help/topics")
    def api_help_topics(request: Request) -> Response:
        """{"groups", "topics": [{"id", "title", "group", "families", "summary"}]} in group order."""
        c = store.get()
        return etagged(request, {"groups": list(GROUPS), "topics": [t.listing() for t in c.ordered()]})

    @api.get("/help/topics/{topic_id}")
    def api_help_topic(topic_id: str) -> Response:
        """{"id", "title", "group", "families", "summary", "settings", "markdown"}; 404 for an unknown id."""
        topic = store.get().topics.get(topic_id) if TOPIC_ID.match(topic_id or "") else None
        if topic is None:
            raise ApiError(404, "help", "No such help topic.")
        return reply({**topic.listing(), "settings": topic.settings, "markdown": topic.body})

    @api.get("/help/settings/{key}")
    def api_help_setting(key: str) -> Response:
        """{"key", "long", "topics": [topic ids]} (only topics that exist); 404 when the setting has no long text."""
        c = store.get()
        entry = c.settings.get(key) if SETTING_KEY.match(key or "") else None
        if entry is None:
            raise ApiError(404, "help", "No help text for this setting.")
        topics = [t for t in entry["topics"] if t in c.topics]
        return reply({"key": key, "long": entry["long"], "topics": topics})

    @api.get("/help/index")
    def api_help_index(request: Request) -> Response:
        """The search index (Content.index): {"rev", "topics": [{listing, "headings", "words" (one text)}]}."""
        c = store.get()
        return etagged(request, c.index())
