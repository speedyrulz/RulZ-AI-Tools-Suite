"""Optimization audit of 2026-12, the engine: a picture sent in several calls is prepared once, a stalled server does
not hold up the others, and the label evaluation reads its pictures a batch at a time."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image
from test_service import FakeLlama

from image_detection import service as service_mod
from image_detection.config import Settings
from image_detection.llm import LlamaClient
from image_detection.service import DetectionService, ImageInput, Tag


def png(size=(300, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "red").save(buf, "PNG")
    return buf.getvalue()


def service(tmp_path, *fakes) -> DetectionService:
    s = Settings(cache_path=tmp_path / "cache.sqlite3")
    clients = [LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(f.handler)), url=f"http://llama{n}")
               for n, f in enumerate(fakes)]
    return DetectionService(s, llamas=clients)


@pytest.fixture
def prepared(monkeypatch):
    """The settings of every prepare_image call."""
    calls, real = [], service_mod.prepare_image

    def counted(data, *args):
        calls.append(args)
        return real(data, *args)

    monkeypatch.setattr(service_mod, "prepare_image", counted)
    return calls


def test_a_picture_sent_once_per_description_is_prepared_once(tmp_path, prepared):
    async def go(shared):
        svc = service(tmp_path / str(shared), FakeLlama())
        img = ImageInput("a", data=png(), shared={} if shared else None)
        outs = await asyncio.gather(*(svc.classify([img], [Tag(t, f"rubric {t}")]) for t in ("x", "y", "z")))
        await svc.aclose()
        return [o["a"] for o in outs]

    for shared in (True, False):
        (tmp_path / str(shared)).mkdir()
    together = asyncio.run(go(True))
    assert len(prepared) == 1
    alone = asyncio.run(go(False))
    assert len(prepared) == 4  # without `shared`, as before
    assert together == alone and [set(o["tags"]) for o in together] == [{"x"}, {"y"}, {"z"}]


def test_a_picture_that_cannot_be_used_is_the_same_answer_for_every_description(tmp_path, prepared):
    async def go(data):
        svc = service(tmp_path, FakeLlama())
        img = ImageInput("a", data=data, shared={})
        outs = await asyncio.gather(*(svc.classify([img], [Tag(t, "r")]) for t in ("x", "y")))
        await svc.aclose()
        return [o["a"]["status"] for o in outs]

    assert asyncio.run(go(png((20, 20)))) == ["skipped", "skipped"]
    assert asyncio.run(go(b"not a picture")) == ["error", "error"]
    assert len(prepared) == 2


def test_a_cancelled_call_leaves_the_shared_picture_to_the_others(tmp_path):
    async def go():
        svc = service(tmp_path, FakeLlama())
        img, data = ImageInput("a", shared={}), png()
        first, second = (asyncio.ensure_future(svc._prepare(img, data, 1)) for _ in range(2))
        await asyncio.sleep(0)
        first.cancel()
        out = await second
        assert first.cancelled() and (out.width, out.height) == (300, 200)
        await svc.aclose()

    asyncio.run(go())


def test_a_stalled_first_server_is_asked_for_its_model_only_until_another_answers(tmp_path):
    class Stalled(FakeLlama):
        asked = 0

        def handler(self, request):
            type(self).asked += 1
            raise httpx.ReadTimeout("timed out", request=request)

    async def go():
        svc = service(tmp_path, Stalled(), FakeLlama())
        ids = [await svc._model_id() for _ in range(5)]
        await svc.aclose()
        return ids

    assert asyncio.run(go()) == ["Test-Q8_0.gguf"] * 5
    assert Stalled.asked == 1


def test_eval_reads_a_batch_at_a_time_and_names_missing_pictures(tmp_path, monkeypatch, capsys):
    script = Path(__file__).parents[1] / "scripts" / "eval_labeled.py"
    spec = importlib.util.spec_from_file_location("eval_labeled_speed", script)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    names = [f"{n}.png" for n in range(70)]
    for n in names:
        (tmp_path / n).write_bytes(png((8, 8)))

    (tmp_path / "labels.json").write_text(json.dumps({"tags": {"x": "r"}, "images": {n: ["x"] for n in names}}), encoding="utf-8")
    read, at_post, sent = [], [], []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: (read.append(p.name), real(p))[1])

    def answer(request):
        body = json.loads(request.content)
        at_post.append(len(read))
        sent.extend(i["id"] for i in body["images"])
        return httpx.Response(200, json={"results": {
            i["id"]: {"status": "ok", "tags": {"x": {"match": True, "confidence": 0.9, "evidence": ""}}}
            for i in body["images"]}})

    client = httpx.Client
    monkeypatch.setattr(ev.httpx, "Client", lambda **kw: client(
        transport=httpx.MockTransport(answer), base_url=kw.get("base_url", "http://e")))
    monkeypatch.setattr("sys.argv", ["eval_labeled.py", "--dir", str(tmp_path)])
    ev.main()
    assert sent == names and at_post == [64, 70]
    (tmp_path / "3.png").unlink()
    with pytest.raises(SystemExit):
        ev.main()
    assert "3.png" in capsys.readouterr().err and len(sent) == 70
