"""Client for llama-server's OpenAI-compatible endpoint, with defensive output parsing."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Sequence

import httpx

from .cache import TagResult
from .config import Settings
from .preprocess import PreparedImage
from .prompts import (
    BOX_MAX_TOKENS,
    BOX_PROMPT,
    BOX_SCALE,
    BOX_SLACK,
    CAPTION_MAX_TOKENS,
    EXPAND_SCHEMA,
    EXPAND_SYSTEM_PROMPT,
    EXPAND_USER_TEMPLATE,
    REFINE_SCHEMA,
    RETRY_SUFFIX,
    SYSTEM_PROMPT,
    build_classify_schema,
    build_refine_message,
    build_user_message,
)

log = logging.getLogger("image_detection.llm")

MISSING = TagResult(match=False, confidence=0.0, evidence="missing")


class ModelServerDown(Exception):
    """llama-server is unreachable or not ready. The service maps this to HTTP 503."""


class ModelError(Exception):
    """A single model call failed (timeout, bad output twice, HTTP error). Fails only that image."""


class ModelTimeout(ModelError):
    """The server took the request but didn't answer in time (it may be stalled). Still fails only that image;
    with several servers the pool first retries it on another one."""


class OutputParseError(Exception):
    pass


@dataclass
class Stats:
    calls: int = 0
    retries: int = 0
    failures: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)

    def note_retry(self, reason: str) -> None:
        self.retries += 1
        self.by_reason[reason] = self.by_reason.get(reason, 0) + 1


_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


def extract_json_object(text: str) -> Any:
    """Strip markdown fences, then parse the substring from the first '{' to the last '}'."""
    text = _FENCE_RE.sub("", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise OutputParseError("no JSON object in output")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise OutputParseError(f"invalid JSON: {e}") from e


def _coerce_tag(value: Any) -> TagResult | None:
    if not isinstance(value, dict):
        return None
    match = value.get("match")
    conf = value.get("confidence")
    if isinstance(match, str):
        match = {"true": True, "false": False}.get(match.strip().lower())
    if not isinstance(match, bool):
        return None
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        return None
    conf = min(1.0, max(0.0, conf))
    evidence = value.get("evidence", "")
    evidence = evidence if isinstance(evidence, str) else str(evidence)
    return TagResult(match=match, confidence=conf, evidence=evidence[:120])


def parse_classify_output(text: str, tag_ids: Sequence[str]) -> tuple[dict[str, TagResult], set[str]]:
    """Returns ({tag_id: result}, missing_ids). Missing/malformed tag entries become MISSING;
    the other tags stand. Raises OutputParseError if there is no usable JSON at all."""
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        raise OutputParseError("top level is not an object")
    results = obj.get("results", obj)  # tolerate the model dropping the wrapper
    if not isinstance(results, dict):
        raise OutputParseError("'results' is not an object")
    out: dict[str, TagResult] = {}
    missing: set[str] = set()
    for tag_id in tag_ids:
        parsed = _coerce_tag(results.get(tag_id))
        if parsed is None:
            out[tag_id] = MISSING
            missing.add(tag_id)
        else:
            out[tag_id] = parsed
    return out, missing


_MATCH_KEY_RE = re.compile(r'"match"\s*:\s*$')


def _value_probability(tok: dict, piece: str) -> float | None:
    """P(true) from one value token's log-probabilities, normalised over true/false. None if neither word is
    among them."""
    listed = tok.get("top_logprobs")
    alts = listed or [{"token": piece, "logprob": tok.get("logprob", 0.0)}]
    p_true = p_false = 0.0
    seen_true = seen_false = False
    probs: list[float] = []
    for alt in alts:
        try:
            p = math.exp(float(alt.get("logprob", -math.inf)))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isnan(p):
            continue
        probs.append(p)
        word = (alt.get("token") or "").strip().lower()
        if word == "true":
            p_true, seen_true = p_true + p, True
        elif word == "false":
            p_false, seen_false = p_false + p, True
    if not (seen_true or seen_false):
        return None
    if not (seen_true and seen_false):
        # Only one answer was observed. Normalising it by itself would always say 1.0, so give the other
        # one its largest possible probability instead: no more than what the listed tokens leave over,
        # and (top_logprobs are the most likely tokens) no more than the least likely listed one. With
        # only the chosen token known, that is 1 - p, and the confidence is p itself.
        missing = max(0.0, 1.0 - sum(probs))
        if listed:
            missing = min(missing, min(probs))
        if seen_true:
            p_false = missing
        else:
            p_true = missing
    total = p_true + p_false
    return p_true / total if total > 0 else None


def match_probabilities(tokens: Sequence[dict] | None, tag_ids: Sequence[str]) -> dict[str, float]:
    """P(match is true) per tag, read from the log-probabilities of the token generated right after
    each "match": key and normalised over true/false. Tags whose value token isn't found are left out."""
    out: dict[str, float] = {}
    text = ""
    for tok in tokens or ():
        piece = tok.get("token") or ""
        if _MATCH_KEY_RE.search(text[-40:]):
            p = _value_probability(tok, piece)
            owner = max(tag_ids, key=lambda t: text.rfind(f'"{t}"'), default=None)
            if owner is not None and p is not None and text.rfind(f'"{owner}"') >= 0 and owner not in out:
                out[owner] = p
        text += piece
    return out


def apply_probabilities(
    results: dict[str, TagResult], missing: set[str], probs: dict[str, float]
) -> dict[str, TagResult]:
    """Replace the written confidence with the probability of the answer the model gave."""
    out = dict(results)
    for tag_id, p in probs.items():
        if tag_id in out and tag_id not in missing:
            r = out[tag_id]
            out[tag_id] = TagResult(r.match, round(p if r.match else 1.0 - p, 4), r.evidence)
    return out


class LlamaClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None, url: str | None = None):
        self.s = settings
        self.url = (url or settings.llama_url).rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=settings.request_timeout_s, trust_env=False)
        self._owns_client = client is None
        self.stats = Stats()
        self._model_id: str | None = settings.model_id
        self._seen_down = False

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ---- low level -------------------------------------------------------------------

    async def _chat(self, body: dict) -> tuple[str, str, list[dict] | None]:
        """POST /v1/chat/completions. Returns (content, finish_reason, token logprobs if requested)."""
        try:
            resp = await self._client.post(
                f"{self.url}/v1/chat/completions", json=body, timeout=self.s.request_timeout_s
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadError) as e:
            raise ModelServerDown(f"{type(e).__name__}: {e}") from e
        except httpx.TimeoutException as e:  # connected, but no answer: a busy or stalled server
            raise ModelTimeout(f"model request timed out after {self.s.request_timeout_s:.0f}s") from e
        except httpx.HTTPError as e:
            raise ModelError(f"model request failed: {type(e).__name__}: {e}") from e
        if resp.status_code == 503:  # llama-server answers 503 while the model is loading
            raise ModelServerDown("model server is loading")
        if resp.status_code >= 400:
            raise ModelError(f"model server HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            choice = data["choices"][0]
            logprobs = (choice.get("logprobs") or {}).get("content")
            return choice["message"].get("content") or "", choice.get("finish_reason") or "", logprobs
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ModelError(f"unexpected model server response: {e}") from e

    # ---- classify --------------------------------------------------------------------

    async def classify(self, image: PreparedImage, tags: Sequence[tuple[str, str]]) -> tuple[dict[str, TagResult], set[str]]:
        """One model call for one image and <= MAX_TAGS_PER_CALL (id, rubric) pairs.
        Retries once on unparseable or truncated output."""
        tag_ids = [t for t, _ in tags]
        user_text = build_user_message(tags)
        schema = build_classify_schema(tag_ids)
        max_tokens = self.s.max_tokens_for(len(tags))

        want_probs = self.s.confidence_from_logprobs

        def body(text: str, mt: int) -> dict:
            extra = {"logprobs": True, "top_logprobs": 5} if want_probs else {}
            return {
                "model": "qwen3-vl-8b",
                "temperature": 0,
                "max_tokens": mt,
                **extra,
                "response_format": {"type": "json_schema", "json_schema": {"name": "filters", "schema": schema}},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image.data_url}},
                            {"type": "text", "text": text},
                        ],
                    },
                ],
            }

        self.stats.calls += 1
        content, finish, logprobs = await self._chat(body(user_text, max_tokens))
        reason = self._check(content, finish, tag_ids)
        if reason is None:
            return self._scored(content, logprobs, tag_ids)

        self.stats.note_retry(reason)
        log.warning("classify retry (%s) image=%s tags=%s output=%r", reason, image.sha256[:12], tag_ids, content[:200])
        retry_tokens = max_tokens * 2 if reason == "truncated" else max_tokens
        self.stats.calls += 1
        content, finish, logprobs = await self._chat(body(user_text + RETRY_SUFFIX, retry_tokens))
        reason2 = self._check(content, finish, tag_ids)
        if reason2 is None:
            return self._scored(content, logprobs, tag_ids)
        self.stats.failures += 1
        raise ModelError(f"model output unusable after retry ({reason2})")

    @staticmethod
    def _scored(content: str, logprobs: list[dict] | None, tag_ids: Sequence[str]) -> tuple[dict[str, TagResult], set[str]]:
        results, missing = parse_classify_output(content, tag_ids)
        return apply_probabilities(results, missing, match_probabilities(logprobs, tag_ids)), missing

    @staticmethod
    def _check(content: str, finish: str, tag_ids: Sequence[str]) -> str | None:
        if finish == "length":
            return "truncated"
        try:
            _, missing = parse_classify_output(content, tag_ids)
        except OutputParseError:
            return "parse"
        if tag_ids and len(missing) == len(tag_ids):  # every tag missing, e.g. {"results":{}}: no answer at all
            return "parse"
        return None

    # ---- rubric expansion ------------------------------------------------------------

    async def expand_tag(self, text: str) -> tuple[str, str]:
        body = {
            "model": "qwen3-vl-8b",
            "temperature": 0,
            "max_tokens": 500,
            "response_format": {"type": "json_schema", "json_schema": {"name": "rubric", "schema": EXPAND_SCHEMA}},
            "messages": [
                {"role": "system", "content": EXPAND_SYSTEM_PROMPT},
                {"role": "user", "content": EXPAND_USER_TEMPLATE.format(tag=text.replace('"', "'"))},
            ],
        }
        last_err: Exception | None = None
        for _ in range(2):
            content, finish, _ = await self._chat(body)
            try:
                obj = extract_json_object(content)
                tag_id, rubric = obj["id"], obj["rubric"]
                if isinstance(tag_id, str) and isinstance(rubric, str) and rubric.strip() and finish != "length":
                    return tag_id, " ".join(rubric.split())
                last_err = OutputParseError("empty or truncated rubric")
            except (OutputParseError, KeyError, TypeError) as e:
                last_err = e
            body["max_tokens"] *= 2
            body["messages"][1]["content"] += RETRY_SUFFIX
        raise ModelError(f"rubric expansion failed: {last_err}")

    async def refine_rubric(self, rubric: str, wrong: Sequence[tuple[str, str]]) -> str:
        """One text call: a tighter version of `rubric` given the model's own evidence for pictures a person
        marked wrong ((kind, evidence) pairs, see prompts.build_refine_message)."""
        body = {
            "model": "qwen3-vl-8b",
            "temperature": 0,
            "max_tokens": 800,
            "response_format": {"type": "json_schema", "json_schema": {"name": "rubric", "schema": REFINE_SCHEMA}},
            "messages": [
                {"role": "system", "content": EXPAND_SYSTEM_PROMPT},
                {"role": "user", "content": build_refine_message(rubric, wrong)},
            ],
        }
        last_err: Exception | None = None
        for _ in range(2):
            content, finish, _ = await self._chat(body)
            try:
                text = extract_json_object(content)["rubric"]
                if isinstance(text, str) and text.strip() and finish != "length":
                    return " ".join(text.split())
                last_err = OutputParseError("empty or truncated checklist")
            except (OutputParseError, KeyError, TypeError) as e:
                last_err = e
            body["max_tokens"] *= 2
            body["messages"][1]["content"] += RETRY_SUFFIX
        raise ModelError(f"checklist suggestion failed: {last_err}")

    # ---- captions and subject boxes (1.13.0, the training export) ---------------------------------

    def _vision_body(self, image: PreparedImage, text: str, max_tokens: int) -> dict:
        return {
            "model": "qwen3-vl-8b",
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image.data_url}},
                        {"type": "text", "text": text},
                    ],
                }
            ],
        }

    async def caption(self, image: PreparedImage, prompt: str) -> str:
        """One model call: a caption for the picture, whitespace collapsed to one line. "" when the model
        refuses or says nothing (see clean_caption). Retried once, with more room, when the answer is empty
        or was cut off before any full sentence."""
        max_tokens = CAPTION_MAX_TOKENS
        for attempt in range(2):
            self.stats.calls += 1
            content, finish, _ = await self._chat(self._vision_body(image, prompt, max_tokens))
            cut = finish == "length"
            text = clean_caption(content, cut_off=cut)
            fragment = cut and text[-1:] not in (".", "!", "?")  # cut off before its first full sentence ended
            if (text and not fragment) or is_refusal(content):  # a refusal at temperature 0 would be the same again
                return text
            if attempt == 0:
                self.stats.note_retry("cut-off caption" if text else "empty caption")
                max_tokens *= 2
        return text  # after the retry: the best there is (a fragment, or "")

    async def subject_box(self, image: PreparedImage) -> tuple[float, float, float, float] | None:
        """One model call: the box around the main subject as 0..1 fractions (x1, y1, x2, y2), or None when
        the answer holds no usable box (also after one retry)."""
        max_tokens = BOX_MAX_TOKENS
        for attempt in range(2):
            self.stats.calls += 1
            content, finish, _ = await self._chat(self._vision_body(image, BOX_PROMPT, max_tokens))
            box = parse_box(content)
            if box is not None:
                return box
            # Only a cut-off answer is worth asking again (with more room): the same request at temperature 0
            # gives the same answer.
            if attempt == 0 and finish == "length":
                self.stats.note_retry("no box")
                max_tokens *= 2
                continue
            return None
        return None

    # ---- server info -----------------------------------------------------------------

    async def is_up(self) -> bool:
        try:
            r = await self._client.get(f"{self.url}/health", timeout=3)
            up = r.status_code == 200
        except httpx.HTTPError:
            up = False
        if not up:
            self._seen_down = True
        elif self._seen_down:
            # Back after being down: it may have been restarted with another model, so read the id again
            # (the cache key must not reuse the old model's answers).
            self._seen_down = False
            self._model_id = self.s.model_id
        return up

    async def slots_free(self) -> int | None:
        try:
            r = await self._client.get(f"{self.url}/slots", timeout=3)
            if r.status_code != 200:
                return None
            slots = r.json()
            return sum(1 for s in slots if not s.get("is_processing"))
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return None

    async def model_id(self) -> str:
        """GGUF filename of the loaded model (cache key component). Raises ModelServerDown if unknown."""
        if self._model_id:
            return self._model_id
        try:
            r = await self._client.get(f"{self.url}/props", timeout=5)
            if r.status_code == 200:
                path = r.json().get("model_path")
                if path:
                    self._model_id = PurePath(path.replace("\\", "/")).name
                    return self._model_id
            r = await self._client.get(f"{self.url}/v1/models", timeout=5)
            if r.status_code == 200:
                mid = r.json()["data"][0]["id"]
                self._model_id = PurePath(mid.replace("\\", "/")).name
                return self._model_id
        except httpx.HTTPError as e:
            raise ModelServerDown(f"{type(e).__name__}: {e}") from e
        except (ValueError, KeyError, IndexError, TypeError):
            pass
        raise ModelServerDown("could not determine model id from llama-server")


# ---- captions and boxes (1.13.0) -----------------------------------------------------------------------

_REFUSAL_RE = re.compile(
    r"^\W*(?:i['’]?m sorry|i am sorry|sorry\b|i can(?:'|’)?t|i cannot|i can not|i am unable|i['’]?m unable|"
    r"i['’]?m not able|i am not able|unable to|as an ai\b)",
    re.IGNORECASE,
)
REFUSAL_MAX_CHARS = 300  # a long text that merely starts with "I cannot" is a caption; a refusal is short


def is_refusal(text: str) -> bool:
    """A short answer that opens like a refusal ("I'm sorry, but I can't ..."), not a caption."""
    t = text.strip()
    return bool(t) and len(t) <= REFUSAL_MAX_CHARS and _REFUSAL_RE.match(t) is not None


def clean_caption(text: str, cut_off: bool = False) -> str:
    """The caption as one line of text; "" for an empty answer or a refusal. An answer cut off by the token
    limit is trimmed back to its last full sentence (kept as it is when it has none)."""
    t = " ".join(text.split())
    if not t or is_refusal(t):
        return ""
    if cut_off:
        end = max(t.rfind(". "), t.rfind("! "), t.rfind("? "))
        if t[-1:] in ".!?":
            return t
        t = t[: end + 1] if end > 0 else t
    return t


def parse_box(text: str) -> tuple[float, float, float, float] | None:
    """(x1, y1, x2, y2) as 0..1 fractions from the model's {"box": [x1, y1, x2, y2]} in 0..1000 coordinates, or
    None: not JSON, not four numbers, a coordinate more than BOX_SLACK outside 0..1000 (a pixel answer, not a
    box), or no area (x2 <= x1 or y2 <= y1). Coordinates a little outside 0..1000 are clamped to the edge."""
    try:
        obj = extract_json_object(text)
    except OutputParseError:
        return None
    raw = obj.get("box", obj.get("bbox", obj.get("bbox_2d"))) if isinstance(obj, dict) else None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    vals: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        if v < -BOX_SLACK or v > BOX_SCALE + BOX_SLACK:
            return None
        vals.append(min(BOX_SCALE, max(0.0, float(v))) / BOX_SCALE)
    x1, y1, x2, y2 = vals
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2
