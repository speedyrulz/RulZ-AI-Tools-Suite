"""1.12.0: the checklist suggestion (Review and teach): one text call with the current checklist and the
model's own evidence for the pictures a person marked wrong."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from test_service import RUBRIC_A, FakeLlama

from image_detection.config import Settings
from image_detection.llm import LlamaClient, ModelError, ModelServerDown
from image_detection.prompts import (
    REFINE_EVIDENCE_MAX,
    REFINE_EXAMPLES_BUDGET,
    REFINE_MAX_EXAMPLES,
    REFINE_RUBRIC_MAX,
    build_refine_message,
)
from image_detection.service import DetectionService

NEW = "SUBJECT: an adult. REQUIRE: red. EXCLUDE: pink; blue; children. FALSE IF: no disc visible."


def _svc(tmp_path, fake):
    s = Settings(cache_path=tmp_path / "cache.sqlite3", llama_url="http://llama")
    llama = LlamaClient(s, httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)))
    return DetectionService(s, llama=llama)


def _user_text(fake) -> str:
    return fake.requests[-1]["messages"][1]["content"]


def test_the_model_sees_the_checklist_and_the_evidence_of_each_mistake(tmp_path):
    fake = FakeLlama()
    fake.queue.append(json.dumps({"rubric": NEW}))
    svc = _svc(tmp_path, fake)
    out = asyncio.run(svc.refine_rubric(
        RUBRIC_A, [("false_positive", "pink disc near a lamp"), ("missed", "dark red disc in shade")]
    ))
    assert out == NEW
    text = _user_text(fake)
    assert RUBRIC_A in text and "pink disc near a lamp" in text and "dark red disc in shade" in text
    # told apart by what kind of mistake it was
    fp_part, missed_part = text.split("REJECTED but that DO match")
    assert "pink disc near a lamp" in fp_part and "dark red disc in shade" in missed_part
    assert len(fake.requests) == 1  # one call


def test_an_unusable_answer_is_tried_once_more_then_refused(tmp_path):
    fake = FakeLlama()
    fake.queue.extend(["not json at all", "still not json"])
    svc = _svc(tmp_path, fake)
    with pytest.raises(ModelError):
        asyncio.run(svc.refine_rubric(RUBRIC_A, [("false_positive", "x")]))
    assert len(fake.requests) == 2


def test_nothing_marked_wrong_or_an_empty_checklist_is_a_value_error(tmp_path):
    svc = _svc(tmp_path, FakeLlama())
    with pytest.raises(ValueError):
        asyncio.run(svc.refine_rubric(RUBRIC_A, []))
    with pytest.raises(ValueError):
        asyncio.run(svc.refine_rubric("  ", [("missed", "x")]))


def test_a_model_server_that_is_down_raises_model_server_down(tmp_path):
    fake = FakeLlama()
    fake.down = True
    svc = _svc(tmp_path, fake)
    with pytest.raises(ModelServerDown):
        asyncio.run(svc.refine_rubric(RUBRIC_A, [("missed", "x")]))


def test_a_person_description_keeps_the_adult_rule(tmp_path):
    fake = FakeLlama()
    fake.queue.append(json.dumps({"rubric": "SUBJECT: a woman. REQUIRE: red hair. EXCLUDE: orange hair. FALSE IF: hidden."}))
    out = asyncio.run(_svc(tmp_path, fake).refine_rubric(RUBRIC_A, [("missed", "x")], "women with red hair"))
    assert "adult" in out.lower() and "children or teenagers" in out


def test_the_prompt_is_capped_in_examples_evidence_and_checklist():
    wrong = [("false_positive", "e" * 500) for _ in range(80)] + [("missed", "m" * 500) for _ in range(80)]
    text = build_refine_message("R" * 5000, wrong)
    assert len(text) - len(build_refine_message("", wrong)) <= REFINE_RUBRIC_MAX  # the checklist is cut
    lines = [ln for ln in text.splitlines() if ln.startswith("- ") and ("e" * 20 in ln or "m" * 20 in ln)]
    assert len(lines) <= REFINE_MAX_EXAMPLES
    assert all(len(ln) - 2 <= REFINE_EVIDENCE_MAX for ln in lines)
    assert sum(len(ln) - 2 for ln in lines) <= REFINE_EXAMPLES_BUDGET
    assert len(text) < 2000 + REFINE_EXAMPLES_BUDGET + 2500  # fits 4,096 tokens with room
