"""Core orchestration. Usable directly as a library, or through the FastAPI app in server.py."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence, TypeVar

import httpx

from .cache import ResultCache, TagResult, rubric_hash
from .config import Settings
from .decode_gate import DecodeGate, decode_pixels
from .llm import LlamaClient, ModelError, ModelServerDown, ModelTimeout
from .preprocess import ImageError, ImageTooSmall, PreparedImage, decode_b64, fetch_url, prepare_image
from .rubrics import enforce_adult_subject, normalize_tag_id

# Bump when the expansion prompt or post-processing changes so old cached rubrics are not reused.
EXPANSION_VERSION = "v2"
# Part of the result-cache key: bump when the meaning of a cached confidence changes.
# "p1" = confidence is the model's probability of its answer, not the number it wrote.
SCORING_VERSION = "p1"
# Part of the raw-bytes -> prepared-hash key: bump when prepare_image's output for the same input changes.
# "r3" = 16-bit grayscale is scaled to 8 bits instead of clipped to white, and MIN_SHORT_EDGE joined the key.
# "r4" = palette and 1-bit images are resized smoothly (were nearest-neighbour). Other images prepare to the
# same bytes as under r3 (checked on Pillow 12.2 and 13.0), so they only get decoded once more and keep
# their cached verdicts; palette and 1-bit images are judged again.
PREPARE_VERSION = "r4"

T = TypeVar("T")


def b64_size(n_bytes: int) -> int:
    """Characters of base64 for n_bytes bytes (padded)."""
    return (n_bytes + 2) // 3 * 4


def b64_limit(max_bytes: int) -> int:
    """Longest data_b64 accepted for an image of at most max_bytes: its base64 size plus room for a
    data: prefix and line breaks (4% on top: CRLF every 64 characters is 3.1%). The decoded size is
    checked again afterwards, so this slack never lets a bigger image through."""
    size = b64_size(max_bytes)
    return size + size // 25 + 128


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

log = logging.getLogger("image_detection.service")


@dataclass(frozen=True)
class ImageInput:
    id: str
    data_b64: str | None = None
    url: str | None = None
    mime: str | None = None  # informational; the decoder sniffs the real format
    data: bytes | None = None  # raw bytes, for in-process callers (skips the base64 round trip)
    sha256: str | None = None  # SHA-256 hex of `data` if the caller already has it (saves hashing it again)
    # A dict the caller makes for one picture it sends in several calls (one per description, a caption and a box):
    # the prepared picture is kept in it, so the picture is decoded and re-encoded once. It lives as long as the input.
    shared: dict[Any, Any] | None = field(default=None, compare=False, repr=False)
    go: asyncio.Event | None = field(default=None, compare=False, repr=False)  # no model call starts while it is cleared


@dataclass(frozen=True)
class Tag:
    id: str
    rubric: str


def _first_leaf(eg: BaseExceptionGroup) -> BaseException:
    exc: BaseException = eg
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return exc


def _chunks(seq: Sequence, n: int) -> list[Sequence]:
    return [seq[i : i + n] for i in range(0, len(seq), n)]


@dataclass(eq=False)
class _Waiting:
    key: str | None
    exclude: set[int]
    slot: asyncio.Future


class LlamaPool:
    """Spreads model calls over one or more llama-servers (e.g. one per GPU), `parallel` at a time
    on each, least busy first, the calls for one picture on one slot where possible. A server that stops answering is skipped for a while and the call is
    retried on another; only when every server is down does the caller see ModelServerDown. A server
    that takes the request but times out is treated the same while another is left to try; after the
    last one it stays a ModelTimeout, which fails only that image."""

    DOWN_FOR_S = 15.0

    def __init__(self, clients: Sequence[LlamaClient], parallel: int):
        self.clients = list(clients)
        self.parallel = max(1, parallel)
        self.busy = [0] * len(self.clients)
        self._down_until = [0.0] * len(self.clients)
        self._next = 0
        self._waiting: list[_Waiting] = []
        self._keyless = 0  # how many of them have no picture key
        self._keyless_last = False  # the last slot went to one of those
        self._running: Counter[str] = Counter()  # picture -> calls at work on it
        self._holds: list[list[str]] = [[] for _ in self.clients]  # per server: the pictures its free slots hold, oldest first

    def _free(self, exclude: set[int], now: float) -> list[int]:
        """The servers a call may use that have a free slot."""
        left = [i for i in range(len(self.clients)) if i not in exclude]
        live = [i for i in left if self._down_until[i] <= now]
        # every one recently down: try anyway, it may be back
        return [i for i in live or left if self.busy[i] < self.parallel]

    def _pick(self) -> tuple[int, list[int]] | None:
        """The waiting call that is next (its place in line) and the servers it may go to, best ones only."""
        now = time.monotonic()  # read once: a server's down mark must not run out halfway
        anywhere = self._free(set(), now)
        best: tuple[int, int, list[int]] | None = None  # (how good, place in line, servers)
        for n, w in enumerate(self._waiting):
            free = self._free(w.exclude, now) if w.exclude else anywhere
            if not free:
                continue
            if w.key is None:
                rank = 3 if self._keyless_last else 0
            elif holding := [i for i in free if w.key in self._holds[i]]:
                rank, free = 1, holding
            else:
                rank = 2 if w.key not in self._running else 4
            if best is None or rank < best[0]:
                best = (rank, n, free)
                if rank == 0 or (rank == 1 and (self._keyless_last or not self._keyless)):
                    break  # nothing further back can be better
        return best and best[1:]

    def _hand_out(self) -> None:
        """Gives the free slots to the waiting calls. A slot goes first to a call for the picture it still holds: the
        server then keeps its work on that picture and reads only the new question. Else to a call for a picture that
        no slot is working on (another question for one that is waits for its slot), else to the first in line. No slot
        stays free while a call waits. Calls without a picture key (a checklist being written, a caption) take turns
        with these, so a search with many descriptions doesn't hold them up."""
        if all(b >= self.parallel for b in self.busy):
            return
        # A cancelled call is still in line until its task runs: a slot given to it would be lost.
        self._waiting = [w for w in self._waiting if not w.slot.done()]
        self._keyless = sum(w.key is None for w in self._waiting)
        while self._waiting and (found := self._pick()):
            place, free = found
            w = self._waiting.pop(place)
            self._keyless_last = w.key is None
            self._keyless -= w.key is None
            n = len(self.clients)  # least busy; ties go round-robin so idle servers share the work
            i = min(free, key=lambda k: (self.busy[k], (k - self._next) % n))
            self._next = (i + 1) % n
            self.busy[i] += 1
            # llama-server takes the free slot whose text starts most like the new one, else the one used longest ago.
            held = self._holds[i]
            if w.key in held:
                held.remove(w.key)
            elif len(held) > self.parallel - self.busy[i]:
                held.pop(0)
            if w.key is not None:
                self._running[w.key] += 1
            w.slot.set_result(i)

    async def _acquire(self, exclude: set[int], key: str | None) -> int:
        w = _Waiting(key, exclude, asyncio.get_running_loop().create_future())
        self._waiting.append(w)
        self._hand_out()
        try:
            return await w.slot
        except asyncio.CancelledError:
            if w.slot.done() and not w.slot.cancelled():
                self._release(w.slot.result(), key)  # given in the same moment
            else:
                self._waiting = [x for x in self._waiting if x is not w]
            raise

    def _release(self, i: int, key: str | None) -> None:
        self.busy[i] -= 1
        if key is not None:
            self._running[key] -= 1
            if not self._running[key]:
                del self._running[key]
            self._holds[i].append(key)
        self._hand_out()

    async def call(
        self, fn: Callable[[LlamaClient], Awaitable[T]], key: str | None = None, go: asyncio.Event | None = None
    ) -> T:
        """`key`: what the call's prompt starts with (the picture), see _hand_out. `go`: no call starts while it is
        cleared (a paused run); one that gets its turn then gives it back and waits."""
        tried: set[int] = set()
        while True:
            i = await self._acquire(tried, key)
            if go is not None and not go.is_set():
                self._release(i, key)
                await go.wait()
                tried.clear()  # a server that was down before the pause may be back
                continue
            try:
                return await fn(self.clients[i])
            except ModelServerDown:
                self._down_until[i] = time.monotonic() + self.DOWN_FOR_S
                tried.add(i)
                if len(tried) == len(self.clients):
                    raise
                log.warning("model server %s is down; retrying on another", self.clients[i].url)
            except ModelTimeout:
                # Connected but no answer (a stalled server). Keep it out of rotation for a while and
                # retry elsewhere; with none left, the image fails on its own (never ModelServerDown,
                # which would pause the caller's whole run).
                tried.add(i)
                if len(tried) == len(self.clients):
                    raise
                self._down_until[i] = time.monotonic() + self.DOWN_FOR_S
                log.warning("model server %s did not answer in time; retrying on another", self.clients[i].url)
            finally:
                self._release(i, key)


class DetectionService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llama: LlamaClient | None = None,
        llamas: Sequence[LlamaClient] | None = None,
        cache: ResultCache | None = None,
        fetch_client: httpx.AsyncClient | None = None,
    ):
        self.s = settings or Settings()
        if llamas:
            self.llamas = list(llamas)
        elif llama:
            self.llamas = [llama]
        else:
            self.llamas = [LlamaClient(self.s, url=u) for u in self.s.llama_urls]
        self.llama = self.llamas[0]
        self.pool = LlamaPool(self.llamas, self.s.llama_parallel)
        self.cache = cache or ResultCache(self.s.cache_path, self.s.cache_max_rows)
        self._fetch = fetch_client or httpx.AsyncClient()
        self._owns_fetch = fetch_client is None
        self._fetch_slots = asyncio.Semaphore(self.s.fetch_concurrency)
        self.decode_gate = DecodeGate()  # the crawler's fingerprinting draws from it too

    async def aclose(self) -> None:
        for c in self.llamas:
            await c.aclose()
        if self._owns_fetch:
            await self._fetch.aclose()
        self.cache.close()

    # ---- public API ------------------------------------------------------------------

    async def classify(
        self, images: Sequence[ImageInput], tags: Sequence[Tag], threshold: float | None = None
    ) -> dict[str, dict[str, Any]]:
        """Returns {caller_id: {"status", "cached", "tags"|"message"}}.
        Raises ModelServerDown if llama-server is unreachable when a model call is needed."""
        threshold = self.s.default_threshold if threshold is None else threshold
        model_id = await self._model_id()
        if self.s.confidence_from_logprobs:
            model_id = f"{model_id}|{SCORING_VERSION}"  # cache key only
        try:
            async with asyncio.TaskGroup() as tg:
                tasks = {img.id: tg.create_task(self._process_image(img, tags, threshold, model_id)) for img in images}
        except ExceptionGroup as eg:
            down = eg.subgroup(ModelServerDown)
            if down is None:
                raise
            self._forget_model_id()
            raise _first_leaf(down) from None
        return {img_id: t.result() for img_id, t in tasks.items()}

    async def expand_tag(self, text: str) -> dict[str, str]:
        normalized = " ".join(text.strip().lower().split())
        if not normalized:
            raise ValueError("tag text is empty")
        key = f"{EXPANSION_VERSION}:{normalized}"
        model_id = await self._model_id()
        hit = self.cache.get_expansion(key, model_id)
        if hit:
            return {"id": hit[0], "rubric": hit[1]}
        async def call(c: LlamaClient) -> tuple[tuple[str, str], str | None]:
            out = await c.expand_tag(text.strip())
            try:
                return out, await c.model_id()  # the server that really answered
            except Exception:  # noqa: BLE001 - a good answer is never thrown away (or the server marked down) for this
                return out, None

        try:
            (raw_id, rubric), answered_by = await self.pool.call(call)
        except ModelServerDown:
            self._forget_model_id()
            raise
        tag_id = normalize_tag_id(raw_id)
        rubric = enforce_adult_subject(text, rubric)
        if answered_by is not None:  # stored under the model that wrote it (see _run_chunk)
            self.cache.put_expansion(key, answered_by, tag_id, rubric)
        return {"id": tag_id, "rubric": rubric}

    async def refine_rubric(
        self, rubric: str, wrong: Sequence[tuple[str, str]], tag_text: str = ""
    ) -> str:
        """A tighter checklist: one text call to the same model as expand_tag. `wrong`: (kind, evidence)
        pairs for pictures a person marked wrong, kind "false_positive" or "missed". Not cached."""
        if not rubric.strip():
            raise ValueError("the checklist is empty")
        if not wrong:
            raise ValueError("nothing is marked wrong")

        async def call(c: LlamaClient) -> str:
            return await c.refine_rubric(rubric, wrong)

        try:
            new = await self.pool.call(call)
        except ModelServerDown:
            self._forget_model_id()
            raise
        return enforce_adult_subject(tag_text, new) if tag_text else new

    async def _prepared_for_model(self, image: ImageInput | PreparedImage) -> PreparedImage:
        """The picture as the model sees it (EXIF-rotated, at most max_edge, JPEG or PNG). No minimum size
        here: the caller (the training export) has its own."""
        if isinstance(image, PreparedImage):
            return image
        return await self._prepare(image, await self._raw(image), 1)

    async def _prepare(self, img: ImageInput, data: bytes, min_short_edge: int) -> PreparedImage:
        """prepare_image in a worker thread; once per picture and settings when the input has a `shared` dict. Every
        call of that input gets the result, or the same error."""
        args = (self.s.max_edge, min_short_edge, self.s.jpeg_quality)
        if img.shared is None:
            return await self._decode(data, args)
        task = img.shared.get(args)
        if task is None:
            task = img.shared[args] = asyncio.create_task(self._decode(data, args))
            # Looked at here too: with every caller cancelled, asyncio would warn about an error nobody retrieved.
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return await asyncio.shield(task)  # shield: one call being cancelled must not take it from the others

    async def _decode(self, data: bytes, args: tuple[int, int, int]) -> PreparedImage:
        return await self.decode_gate.run(decode_pixels(data), prepare_image, data, *args)

    async def caption(self, image: ImageInput | PreparedImage, prompt: str) -> str:
        """A caption for one picture (the training export): one model call through the same slot gate as
        classify, temperature 0, never cached. Returns "" when the model refuses or answers nothing (the
        caller counts that picture as refused); a failed call raises ModelError, an unreadable picture
        ImageError, an unreachable server ModelServerDown."""
        if not prompt.strip():
            raise ValueError("the caption prompt is empty")
        prepared = await self._prepared_for_model(image)

        async def call(c: LlamaClient) -> str:
            return await c.caption(prepared, prompt.strip())

        try:
            return await self.pool.call(call)
        except ModelServerDown:
            self._forget_model_id()
            raise

    async def subject_box(
        self, image: ImageInput | PreparedImage
    ) -> tuple[float, float, float, float] | None:
        """The box around the main subject as 0..1 fractions of the picture (x1, y1, x2, y2), relative to the
        EXIF-rotated picture (as prepare_image rotates it); None when the model's answer has no valid box.
        Same gate, errors and temperature as caption."""
        prepared = await self._prepared_for_model(image)

        async def call(c: LlamaClient) -> tuple[float, float, float, float] | None:
            return await c.subject_box(prepared)

        try:
            return await self.pool.call(call)
        except ModelServerDown:
            self._forget_model_id()
            raise

    async def health(self) -> dict[str, Any]:
        ups = await asyncio.gather(*(c.is_up() for c in self.llamas))
        up = any(ups)
        model = None
        if up:
            try:
                model = await self._model_id()
            except ModelServerDown:
                up = False
        if model and model.lower().endswith(".gguf"):
            model = model[: -len(".gguf")]
        slots = 0
        if up:
            free = await asyncio.gather(*(c.slots_free() for c, u in zip(self.llamas, ups) if u))
            busy = [b for b, u in zip(self.pool.busy, ups) if u]
            slots = sum(max(0, self.s.llama_parallel - b) if f is None else f for f, b in zip(free, busy))
        return {
            "model": model,
            "server": "up" if up else "down",
            "slots_free": slots,
            "servers": [{"url": c.url, "up": u} for c, u in zip(self.llamas, ups)],
            "stats": {
                "model_calls": sum(c.stats.calls for c in self.llamas),
                "retries": sum(c.stats.retries for c in self.llamas),
                "failures": sum(c.stats.failures for c in self.llamas),
            },
        }

    # ---- internals -------------------------------------------------------------------

    async def _model_id(self) -> str:
        """All servers run the same model; ask the first one that answers. Those whose id is known go first (else in
        order), so a stalled first server doesn't hold up every call until its request times out."""
        err: ModelServerDown | None = None
        for c in sorted(self.llamas, key=lambda c: not c._model_id):
            try:
                return await c.model_id()
            except ModelServerDown as e:
                err = e
        raise err or ModelServerDown("no model server configured")

    def _forget_model_id(self) -> None:
        # The server may come back with a different model; re-read the id next time.
        if not self.s.model_id:
            for c in self.llamas:
                c._model_id = None

    async def _raw(self, img: ImageInput) -> bytes:
        if img.data is not None:
            return img.data
        if img.data_b64:
            # base64 is 4 characters per 3 bytes; a little extra for line breaks and a data: prefix
            if len(img.data_b64) > b64_limit(self.s.max_image_bytes):
                raise ImageError("image too large")
            data = await asyncio.to_thread(decode_b64, img.data_b64)
            if len(data) > self.s.max_image_bytes:  # the length check above leaves room for line breaks
                raise ImageError("image too large")
            return data
        if img.url:
            async with self._fetch_slots:
                return await fetch_url(self._fetch, img.url, self.s.fetch_timeout_s, self.s.max_image_bytes)
        raise ImageError("image has neither data_b64 nor url")

    def _prep_key(self) -> str:
        """Everything that changes the prepared bytes, or whether there are any, for the same raw bytes. The
        minimum size is in it because a fully cached image skips prepare_image and its size check."""
        return f"{PREPARE_VERSION}|{self.s.max_edge}|{self.s.jpeg_quality}|{self.s.min_short_edge}"

    def _known_results(
        self, raw_hash: str, hashes: dict[str, str], model_id: str
    ) -> tuple[str | None, dict[str, TagResult]]:
        """(prepared hash, cached results) for raw bytes seen before, so a fully cached image skips
        the decode and resize."""
        prepared_hash = self.cache.get_prepared(raw_hash, self._prep_key())
        if prepared_hash is None:
            return None, {}
        return prepared_hash, self.cache.get_many(prepared_hash, hashes.values(), model_id)

    async def _run_chunk(
        self, prepared: PreparedImage, chunk: Sequence[Tag], model_id: str, go: asyncio.Event | None = None
    ) -> dict[str, TagResult]:
        pairs = [(t.id, t.rubric) for t in chunk]
        async def call(c: LlamaClient) -> tuple[tuple[dict[str, TagResult], set[str]], str | None]:
            out = await c.classify(prepared, pairs)
            try:
                return out, await c.model_id()  # the server that really answered (cached per client)
            except Exception:  # noqa: BLE001 - a good answer is never thrown away (or the server marked down) for this
                return out, None

        (results, missing), answered_by = await self.pool.call(call, prepared.sha256, go)
        # The servers may run different models (one was already running on its port when the app
        # started), so the verdicts are stored under the model that gave them, not under the first
        # server's. Lookups still use the first server's id: a miss only costs a call, never a wrong answer.
        if answered_by is not None:
            if self.s.confidence_from_logprobs:
                answered_by = f"{answered_by}|{SCORING_VERSION}"
            # Only fully answered tags are cached; a "missing" key is not a real answer.
            self.cache.put_many(
                prepared.sha256,
                answered_by,
                {rubric_hash(t.rubric): results[t.id] for t in chunk if t.id not in missing},
            )
        return results

    async def _process_image(
        self, img: ImageInput, tags: Sequence[Tag], threshold: float, model_id: str
    ) -> dict[str, Any]:
        """Anything but ModelServerDown fails only this image: one bad file must never take the rest of
        the request (and a crawler's whole run) down with it."""
        try:
            return await self._process_image_unguarded(img, tags, threshold, model_id)
        except ModelServerDown:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("unexpected error preparing or classifying %s", img.id)
            return {"status": "error", "cached": False, "message": f"internal error: {type(e).__name__}: {e}"}

    async def _process_image_unguarded(
        self, img: ImageInput, tags: Sequence[Tag], threshold: float, model_id: str
    ) -> dict[str, Any]:
        hashes = {t.id: rubric_hash(t.rubric) for t in tags}
        try:
            data = await self._raw(img)
        except ImageError as e:
            return {"status": "error", "cached": False, "message": str(e)}

        if img.sha256 and img.data is not None:
            raw_hash = img.sha256
        else:
            raw_hash = await asyncio.to_thread(_sha256, data)
        known, hits = self._known_results(raw_hash, hashes, model_id)
        if known is None or len(hits) < len(set(hashes.values())):
            try:
                prepared = await self._prepare(img, data, self.s.min_short_edge)
            except ImageTooSmall as e:
                return {"status": "skipped", "cached": False, "message": str(e)}
            except ImageError as e:
                return {"status": "error", "cached": False, "message": str(e)}
            if prepared.sha256 != known:
                self.cache.put_prepared(raw_hash, self._prep_key(), prepared.sha256)
                hits = self.cache.get_many(prepared.sha256, hashes.values(), model_id)
        else:
            prepared = None  # every tag cached: no decode needed

        raw: dict[str, TagResult] = {t.id: hits[hashes[t.id]] for t in tags if hashes[t.id] in hits}
        todo = [t for t in tags if t.id not in raw]

        if todo:
            chunks = _chunks(todo, self.s.max_tags_per_call)
            outcomes = await asyncio.gather(
                *(self._run_chunk(prepared, c, model_id, img.go) for c in chunks), return_exceptions=True
            )
            errors: list[str] = []
            for outcome in outcomes:
                if isinstance(outcome, ModelServerDown):
                    raise outcome
                if isinstance(outcome, ModelError):
                    errors.append(str(outcome))
                elif isinstance(outcome, BaseException):
                    log.exception("unexpected error classifying %s", img.id, exc_info=outcome)
                    errors.append(f"internal error: {type(outcome).__name__}")
                else:
                    raw.update(outcome)
            if errors:
                return {"status": "error", "cached": False, "message": "; ".join(errors)}

        return {
            "status": "ok",
            "cached": not todo,
            "tags": {
                t.id: {
                    "match": raw[t.id].match and raw[t.id].confidence >= threshold,
                    "confidence": round(raw[t.id].confidence, 4),
                    "evidence": raw[t.id].evidence,
                }
                for t in tags
            },
        }
