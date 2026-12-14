"""1.13.0: the engine's caption and subject-box calls for the training export. A fake llama-server, no GPU."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import httpx
import pytest
from PIL import Image
from test_service import FakeLlama

from image_detection.config import Settings
from image_detection.llm import LlamaClient, ModelError, ModelServerDown, clean_caption, is_refusal, parse_box
from image_detection.preprocess import ImageError
from image_detection.prompts import BOX_PROMPT, CAPTION_PROMPT
from image_detection.service import DetectionService, ImageInput


def _svc(tmp_path, fake):
    s = Settings(cache_path=tmp_path / "cache.sqlite3", llama_url="http://llama")
    llama = LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)))
    return DetectionService(s, llama=llama)


def _img(size=(400, 300), fmt="PNG", exif_orientation=None) -> ImageInput:
    buf = io.BytesIO()
    im = Image.new("RGB", size, "red")
    kw = {}
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kw["exif"] = exif
    im.save(buf, fmt, **kw)
    return ImageInput(id="a", data=buf.getvalue())


def _sent_image_size(request: dict) -> tuple[int, int]:
    url = request["messages"][0]["content"][0]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


# ---- box parsing -----------------------------------------------------------------------------------------


def test_a_good_box_is_read_as_fractions_of_the_0_1000_scale():
    assert parse_box('{"box": [100, 250, 600, 750]}') == (0.1, 0.25, 0.6, 0.75)
    assert parse_box('Sure:\n```json\n{"box": [0, 0, 1000, 1000]}\n```') == (0.0, 0.0, 1.0, 1.0)
    assert parse_box('{"box": [100.5, 200, 300.5, 400]}') == (0.1005, 0.2, 0.3005, 0.4)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no box here",
        "{not json}",
        '{"box": null}',
        '{"box": "100,200,300,400"}',
        '{"box": [1, 2, 3]}',  # three numbers
        '{"box": [1, 2, 3, 4, 5]}',
        '{"box": [1, 2, "x", 4]}',
        '{"box": [true, 2, 300, 400]}',
        '{"box": [[1, 2], [3, 4], 5, 6]}',
        '{"other": [1, 2, 3, 4]}',
        "[1, 2, 3, 4]",
    ],
)
def test_a_malformed_box_is_none(text):
    assert parse_box(text) is None


def test_a_reversed_or_empty_box_is_none():
    assert parse_box('{"box": [600, 100, 100, 700]}') is None  # x2 < x1
    assert parse_box('{"box": [100, 700, 600, 100]}') is None  # y2 < y1
    assert parse_box('{"box": [100, 100, 100, 700]}') is None  # no width
    assert parse_box('{"box": [100, 100, 600, 100]}') is None  # no height


def test_a_box_far_outside_0_1000_is_none_and_one_a_little_outside_is_clamped():
    assert parse_box('{"box": [1200, 800, 3000, 2500]}') is None  # a pixel answer, not a box
    assert parse_box('{"box": [-500, 0, 400, 400]}') is None
    assert parse_box('{"box": [-20, 10, 1030, 990]}') == (0.0, 0.01, 1.0, 0.99)
    assert parse_box('{"box": [1010, 0, 1040, 500]}') is None  # clamped to 1000 on both: no width left


# ---- captions --------------------------------------------------------------------------------------------


def test_clean_caption_makes_one_line_and_drops_refusals():
    assert clean_caption("  A woman\nin a red coat.\n\nShe smiles.  ") == "A woman in a red coat. She smiles."
    assert clean_caption("") == "" and clean_caption("   \n ") == ""
    for refusal in ("I'm sorry, but I can't describe this image.", "I cannot help with that.", "Sorry, I can't do that."):
        assert is_refusal(refusal) and clean_caption(refusal) == ""
    long_caption = "I can't tell the exact place, but " + "a woman stands by a lake. " * 20
    assert not is_refusal(long_caption) and clean_caption(long_caption) != ""
    assert not is_refusal("A sorry-looking dog sits in the rain.")


def test_a_caption_cut_off_by_the_token_limit_is_trimmed_to_its_last_sentence():
    assert clean_caption("A man walks. He wears a hat. The sky is", cut_off=True) == "A man walks. He wears a hat."
    assert clean_caption("A man walks. He wears a hat.", cut_off=True) == "A man walks. He wears a hat."
    assert clean_caption("A man walks without any full stop", cut_off=True) == "A man walks without any full stop"


def test_caption_sends_the_picture_and_the_prompt_in_one_call_at_temperature_0(tmp_path):
    fake = FakeLlama()
    fake.queue.append("A red square on a white wall.")
    out = asyncio.run(_svc(tmp_path, fake).caption(_img(), CAPTION_PROMPT))
    assert out == "A red square on a white wall."
    assert len(fake.requests) == 1
    body = fake.requests[0]
    assert body["temperature"] == 0 and "response_format" not in body
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "image_url" and parts[1] == {"type": "text", "text": CAPTION_PROMPT}


def test_a_refusal_comes_back_empty_without_a_retry(tmp_path):
    fake = FakeLlama()
    fake.queue.append("I'm sorry, but I can't help with describing this image.")
    assert asyncio.run(_svc(tmp_path, fake).caption(_img(), "describe")) == ""
    assert len(fake.requests) == 1


def test_an_empty_answer_is_retried_once_with_more_room(tmp_path):
    fake = FakeLlama()
    fake.queue.extend(["", "A caption at last."])
    out = asyncio.run(_svc(tmp_path, fake).caption(_img(), "describe"))
    assert out == "A caption at last." and len(fake.requests) == 2
    assert fake.requests[1]["max_tokens"] == 2 * fake.requests[0]["max_tokens"]
    fake2 = FakeLlama()
    fake2.queue.extend(["", "  "])
    assert asyncio.run(_svc(tmp_path, fake2).caption(_img(), "describe")) == ""
    assert len(fake2.requests) == 2


def test_an_empty_prompt_is_refused(tmp_path):
    with pytest.raises(ValueError):
        asyncio.run(_svc(tmp_path, FakeLlama()).caption(_img(), "  "))


def test_caption_errors_are_the_engines_usual_ones(tmp_path):
    fake = FakeLlama()
    fake.down = True
    with pytest.raises(ModelServerDown):
        asyncio.run(_svc(tmp_path, fake).caption(_img(), "describe"))
    fake = FakeLlama()
    fake.stalled = True
    with pytest.raises(ModelError):
        asyncio.run(_svc(tmp_path, fake).caption(_img(), "describe"))
    with pytest.raises(ImageError):
        asyncio.run(_svc(tmp_path, FakeLlama()).caption(ImageInput(id="x", data=b"not an image"), "describe"))


def test_caption_and_box_go_through_the_slot_gate(tmp_path):
    fake = FakeLlama()
    fake.queue.extend(["A caption.", '{"box": [0, 0, 500, 500]}'])
    svc = _svc(tmp_path, fake)
    seen = []
    real = svc.pool.call

    async def spy(fn):
        seen.append(svc.pool.busy[0])
        return await real(fn)

    svc.pool.call = spy

    async def go():
        await svc.caption(_img(), "describe")
        await svc.subject_box(_img())

    asyncio.run(go())
    assert seen == [0, 0] and svc.pool.busy == [0]  # each call took a slot (busy is counted inside) and gave it back


# ---- subject boxes ---------------------------------------------------------------------------------------


def test_subject_box_asks_for_the_box_and_returns_fractions(tmp_path):
    fake = FakeLlama()
    fake.queue.append(json.dumps({"box": [200, 100, 800, 900]}))
    assert asyncio.run(_svc(tmp_path, fake).subject_box(_img())) == (0.2, 0.1, 0.8, 0.9)
    assert len(fake.requests) == 1 and fake.requests[0]["temperature"] == 0
    assert fake.requests[0]["messages"][0]["content"][1]["text"] == BOX_PROMPT


def test_only_a_cut_off_box_answer_is_retried_with_more_room(tmp_path):
    fake = FakeLlama()  # cut off by the token limit: asked once more, with twice the room
    fake.queue.extend([('{"box": [10, 10', "length"), '{"box": [10, 10, 900, 900]}'])
    assert asyncio.run(_svc(tmp_path, fake).subject_box(_img())) == (0.01, 0.01, 0.9, 0.9)
    assert len(fake.requests) == 2 and fake.requests[1]["max_tokens"] == 2 * fake.requests[0]["max_tokens"]
    fake = FakeLlama()  # a whole but unusable answer: the same request at temperature 0 would say the same
    fake.queue.extend(['{"box": [900, 10, 10, 900]}', '{"box": [10, 10, 900, 900]}'])
    assert asyncio.run(_svc(tmp_path, fake).subject_box(_img())) is None
    assert len(fake.requests) == 1


def test_a_caption_cut_off_before_its_first_sentence_ended_is_asked_again_with_more_room(tmp_path):
    fake = FakeLlama()
    fake.queue.extend([("A man walks along a long road under a", "length"), "A man walks along a road."])
    assert asyncio.run(_svc(tmp_path, fake).caption(_img(), CAPTION_PROMPT)) == "A man walks along a road."
    assert len(fake.requests) == 2 and fake.requests[1]["max_tokens"] == 2 * fake.requests[0]["max_tokens"]


def test_subject_box_server_down_is_model_server_down(tmp_path):
    fake = FakeLlama()
    fake.down = True
    with pytest.raises(ModelServerDown):
        asyncio.run(_svc(tmp_path, fake).subject_box(_img()))


def test_the_model_sees_the_exif_rotated_picture(tmp_path):
    fake = FakeLlama()
    fake.queue.extend(["A caption.", '{"box": [0, 0, 500, 500]}'])
    svc = _svc(tmp_path, fake)
    photo = _img(size=(400, 200), fmt="JPEG", exif_orientation=6)  # stored landscape, shown portrait

    async def go():
        await svc.caption(photo, "describe")
        await svc.subject_box(photo)

    asyncio.run(go())
    assert [_sent_image_size(r) for r in fake.requests] == [(200, 400), (200, 400)]
