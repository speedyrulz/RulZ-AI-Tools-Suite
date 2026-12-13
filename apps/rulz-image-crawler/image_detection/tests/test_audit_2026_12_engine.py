"""Audit 2026-12: verdicts are cached under the model of the server that gave them."""

from __future__ import annotations

import asyncio

import httpx
from test_service import RUBRIC_A, FakeLlama, png_b64

from image_detection.cache import rubric_hash
from image_detection.config import Settings
from image_detection.llm import LlamaClient
from image_detection.preprocess import prepare_image
from image_detection.service import SCORING_VERSION, DetectionService, ImageInput, Tag


class _NoProps(FakeLlama):
    """A server whose model id cannot be read (the id is asked for after it has answered)."""

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/props", "/v1/models"):
            raise httpx.ConnectError("connection refused", request=request)
        return super().handler(request)


def _two_models(tmp_path, second=FakeLlama):
    first, other = FakeLlama(), second()
    first.model_path = "C:/models/First-Q8_0.gguf"
    other.model_path = "C:/models/Second-Q4_K_M.gguf"
    s = Settings(cache_path=tmp_path / "cache.sqlite3", llama_parallel=1)
    clients = [
        LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(f.handler)), url=f"http://llama{i}")
        for i, f in enumerate((first, other))
    ]
    return (first, other), DetectionService(s, llamas=clients)


def _key(svc, name):
    return f"{name}|{SCORING_VERSION}" if svc.s.confidence_from_logprobs else name


def _cached(svc, data, model_name):
    prepared = prepare_image(data, svc.s.max_edge, svc.s.min_short_edge, svc.s.jpeg_quality)
    return svc.cache.get_many(prepared.sha256, [rubric_hash(RUBRIC_A)], _key(svc, model_name))


def test_a_verdict_is_cached_under_the_model_that_gave_it(tmp_path):
    import base64

    (first, second), svc = _two_models(tmp_path)
    data = base64.b64decode(png_b64())
    tag = [Tag("red_disc", RUBRIC_A)]

    async def go():
        svc.pool.busy[0] = svc.pool.parallel  # the first server is busy: the call goes to the second
        return await svc.classify([ImageInput("a", data_b64=png_b64())], tag)

    out = asyncio.run(go())
    assert out["a"]["status"] == "ok" and len(first.requests) == 0 and len(second.requests) == 1
    assert _cached(svc, data, "Second-Q4_K_M.gguf")  # stored as the second model's answer...
    assert not _cached(svc, data, "First-Q8_0.gguf")  # ...and not as the first model's

    # a later look-up under the first server's id finds nothing, so the image is judged again
    svc.pool.busy[0] = 0
    again = asyncio.run(svc.classify([ImageInput("a", data_b64=png_b64())], tag))
    assert again["a"]["cached"] is False and len(first.requests) + len(second.requests) == 2
    asyncio.run(svc.aclose())


def test_a_good_answer_is_kept_when_the_model_id_cannot_be_read_afterwards(tmp_path):
    (first, second), svc = _two_models(tmp_path, second=_NoProps)
    # The first server answers /props once for classify's own look-up; the second one can never say.
    svc.pool.busy[0] = svc.pool.parallel
    out = asyncio.run(svc.classify([ImageInput("a", data_b64=png_b64())], [Tag("red_disc", RUBRIC_A)]))
    assert out["a"]["status"] == "ok" and out["a"]["tags"]["red_disc"]["match"]
    assert svc.pool._down_until[1] == 0.0  # not marked down for it
    assert svc.cache._db.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0  # nothing cached for the chunk
    asyncio.run(svc.aclose())


def test_an_expansion_is_cached_under_the_model_that_wrote_it(tmp_path):
    (first, second), svc = _two_models(tmp_path)
    reply = '{"id":"red_disc","rubric":"SUBJECT: a red disc. REQUIRE: red."}'
    second.queue = [reply]

    async def go():
        svc.pool.busy[0] = svc.pool.parallel  # the first server is busy: the call goes to the second
        return await svc.expand_tag("red discs")

    out = asyncio.run(go())
    assert out["id"] == "red_disc" and len(first.requests) == 0 and len(second.requests) == 1
    key = "v2:red discs"
    assert svc.cache.get_expansion(key, "Second-Q4_K_M.gguf")
    assert svc.cache.get_expansion(key, "First-Q8_0.gguf") is None
    asyncio.run(svc.aclose())


def test_an_expansion_is_returned_but_not_cached_when_the_model_id_cannot_be_read(tmp_path):
    (first, second), svc = _two_models(tmp_path, second=_NoProps)
    second.queue = ['{"id":"red_disc","rubric":"SUBJECT: a red disc. REQUIRE: red."}']
    svc.pool.busy[0] = svc.pool.parallel
    out = asyncio.run(svc.expand_tag("red discs"))
    assert out["id"] == "red_disc" and svc.pool._down_until[1] == 0.0
    assert svc.cache._db.execute("SELECT COUNT(*) FROM expansions").fetchone()[0] == 0
    asyncio.run(svc.aclose())
