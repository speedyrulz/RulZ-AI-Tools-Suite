"""Prompts and JSON schemas, verbatim from the build spec."""

from __future__ import annotations

import json
from typing import Sequence

SYSTEM_PROMPT = """You are an image filter. You receive one image and a numbered list of filters. For each filter, decide whether the image satisfies it, using only what is clearly visible in the image.

Rules:
- Judge each filter independently of the others.
- A filter that describes a person is satisfied only if at least one person in the image meets ALL of its conditions. The conditions must hold for the same person, not be spread across different people.
- Judge apparent sex, age and physical features from appearance alone.
- If the relevant part of the image is not visible, too small, blurred, cropped out, or covered, answer false with low confidence. Do not infer from context, captions, clothing, setting, or what is typical.
- Confidence is your estimate that a careful human would agree with your answer, from 0.0 to 1.0.
- Evidence is at most 12 words naming what you saw that decided the answer.
- Respond with a single JSON object and nothing else: no prose, no markdown fences, no explanation."""

RETRY_SUFFIX = "\n\nReturn only the JSON object."

EXPAND_SYSTEM_PROMPT = (
    "You write precise visual checklists for an image classifier. Given a short tag, produce a rubric "
    "the classifier can apply to a single image using only what is visible. Output JSON only."
)

EXPAND_USER_TEMPLATE = """Tag: "{tag}"

Write the rubric with four labeled parts on one line each:
SUBJECT: who or what must be present.
REQUIRE: every condition that must be visibly true, all for the same subject.
EXCLUDE: common near-misses that must NOT count.
FALSE IF: situations where the answer is false because the evidence is not visible.

Guidance:
- If the tag describes people and does not mention a boy, girl, child or kid, the SUBJECT must be an adult, and EXCLUDE must list children or teenagers. If it does mention one, keep the child as the subject.
- EXCLUDE must name at least three specific near-misses the classifier would otherwise accept: neighbouring colors or sizes, the other sex, look-alike objects, things that only make the feature appear present.
- A rubric about a body part must state a minimum visible size.

Example for the tag "men with blonde hair":
{{"id":"man_blonde_hair","rubric":"SUBJECT: an adult who appears male. REQUIRE: scalp hair is visible; the hair color is blonde, from pale yellow to golden. EXCLUDE: children or teenagers; light brown, grey or white hair; dyed unnatural colors; a blonde beard with non-blonde scalp hair; a blonde person who appears female. FALSE IF: the head is out of frame or the hair is covered by a hat, hood or helmet."}}

Also produce a snake_case id of at most 4 words.
Return exactly: {{"id":"...","rubric":"SUBJECT: ... REQUIRE: ... EXCLUDE: ... FALSE IF: ..."}}"""


def build_user_message(tags: Sequence[tuple[str, str]]) -> str:
    """tags: (id, rubric) pairs, at most MAX_TAGS_PER_CALL of them."""
    lines = ["Filters:"]
    for i, (tag_id, rubric) in enumerate(tags, start=1):
        lines.append(f'{i}. id="{tag_id}" — {rubric}')
    example = {
        "results": {tag_id: {"match": False, "confidence": 0.0, "evidence": ""} for tag_id, _ in tags}
    }
    lines.append("")
    lines.append("Return exactly this shape, one entry per filter id, nothing else:")
    lines.append(json.dumps(example, separators=(",", ":")))
    return "\n".join(lines)


def build_classify_schema(tag_ids: Sequence[str]) -> dict:
    tag_schema = {
        "type": "object",
        "properties": {
            "match": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "evidence": {"type": "string", "maxLength": 80},
        },
        "required": ["match", "confidence", "evidence"],
    }
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "object",
                "properties": {tag_id: tag_schema for tag_id in tag_ids},
                "required": list(tag_ids),
            }
        },
        "required": ["results"],
    }


EXPAND_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "maxLength": 60},
        "rubric": {"type": "string", "maxLength": 1200},
    },
    "required": ["id", "rubric"],
}


# ---- checklist refinement (Review and teach) ----------------------------------------------------
# One text call: the current checklist plus the model's own evidence text for each picture a person marked
# wrong. Sizes keep the whole prompt inside the 4,096-token context of one model slot.
REFINE_RUBRIC_MAX = 2000  # characters of the current checklist
REFINE_MAX_EXAMPLES = 50
REFINE_EVIDENCE_MAX = 120  # characters of one evidence text
REFINE_EXAMPLES_BUDGET = 4000  # characters of evidence text in all

REFINE_USER_TEMPLATE = """Current checklist:
{rubric}

An image classifier used this checklist. A person looked at its results and marked the mistakes below.
Each line is what the classifier wrote about one picture.

Pictures the classifier ACCEPTED but that do NOT match (false positives):
{false_positives}

Pictures the classifier REJECTED but that DO match (missed):
{missed}

Rewrite the checklist so these mistakes are avoided and what was already right stays right. Keep the four labeled parts:
SUBJECT: who or what must be present.
REQUIRE: every condition that must be visibly true, all for the same subject.
EXCLUDE: near-misses that must NOT count. Add the look-alikes the false positives show.
FALSE IF: situations where the answer is false because the evidence is not visible.

Guidance:
- Change only what the mistakes call for; do not make the checklist longer than 1500 characters.
- Do not mention these examples or the word "classifier" in the new checklist.
Return exactly: {{"rubric":"SUBJECT: ... REQUIRE: ... EXCLUDE: ... FALSE IF: ..."}}"""

REFINE_SCHEMA = {
    "type": "object",
    "properties": {"rubric": {"type": "string", "maxLength": 2000}},
    "required": ["rubric"],
}


def build_refine_message(rubric: str, wrong: Sequence[tuple[str, str]]) -> str:
    """wrong: (kind, evidence) pairs, kind "false_positive" or "missed". Capped here as well (the caller
    already picked the examples): at most REFINE_MAX_EXAMPLES, each evidence cut to REFINE_EVIDENCE_MAX
    characters, all together at most REFINE_EXAMPLES_BUDGET; the checklist is cut to REFINE_RUBRIC_MAX."""
    budget = REFINE_EXAMPLES_BUDGET
    lines: dict[str, list[str]] = {"false_positive": [], "missed": []}
    for kind, evidence in list(wrong)[:REFINE_MAX_EXAMPLES]:
        text = " ".join(str(evidence).split())[:REFINE_EVIDENCE_MAX] or "(no evidence text)"
        if kind not in lines or len(text) > budget:
            continue
        budget -= len(text)
        lines[kind].append(f"- {text}")
    return REFINE_USER_TEMPLATE.format(
        rubric=" ".join(rubric.split())[:REFINE_RUBRIC_MAX],
        false_positives="\n".join(lines["false_positive"]) or "- (none)",
        missed="\n".join(lines["missed"]) or "- (none)",
    )


# 1.13.0: the training export (captions and subject boxes). Measured on Qwen3-VL-8B (2026-12-14): asked for a
# box it answers in 0-1000 coordinates relative to the image, and a caption asked for together with the box
# comes out about 30% shorter, so the two are separate calls.
CAPTION_PROMPT = (
    "Write one detailed caption for this image for training an image model: describe the main subject, "
    "their appearance, clothing, pose, expression, the setting and the lighting, in plain sentences. "
    "No lists, no preamble."
)
BOX_PROMPT = (
    'Find the main subject of this image. Answer only with JSON: {"box": [x1, y1, x2, y2]}, '
    "the box around the main subject."
)
BOX_SCALE = 1000.0  # the model's box coordinates run 0..BOX_SCALE across the image, whatever its pixel size
BOX_SLACK = 50.0  # a coordinate this far outside 0..BOX_SCALE is clamped to the edge; further is not a box
CAPTION_MAX_TOKENS = 512
BOX_MAX_TOKENS = 80
