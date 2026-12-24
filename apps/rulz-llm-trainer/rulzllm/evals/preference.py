"""Preference accuracy (M4 contract 2, item 2): how often the model gives the chosen answer of a held-out pair a higher
log-probability than the rejected one. It needs no sampling and no judge, only the pairs LLM Suite's Writing export
keeps in `pairs.jsonl` (`{"prompt": [messages], "chosen": text, "rejected": text, "meta": {"id", "source"}}`; a
`prompt` that is one string counts as one user message).

    pairs, refused = read_pairs("pairs.jsonl")
    held, counts = split_by_training(pairs, cfg, build)     # never a pair whose request the run trained on
    enc, refused = encode_pairs(tokenizer, held, max_tokens=16384)
    result = score_pairs(model, info, enc, device)          # no grad, the loss head training uses

Which pairs: never one whose request the run trains on. A pair belongs to the request its `meta.id` names (LLM Suite
writes the same id into the `train.jsonl` row it exported for that request; without it the prompt messages and the
chosen text identify the row). `split_by_training` looks that request up in the run's own split (`build.train` /
`build.held_out`, the data layer's, by sample id): trained requests are left out, held-out ones are scored, and a request
with no training sample at all (not exported, refused, or the file is not beside a data source) is scored and labelled
evaluation-only (`unmatched`). A run that continues from an earlier one also leaves out every request that run (or one
before it) trained, by the ids and prompts in `build.history`; of a row that is in no data file any more, that is the
prompt of its last answer. This holds for every pairs file, wherever it sits.

Scoring a pair: the prompt is rendered with the chat template and the generation prompt, the completion is the
assistant message rendered after it (the training rule: the span between the generation prompt and the message's end
token; a pair whose template does not render the prompt as a token prefix of the whole conversation is refused); the
log-probability of a completion is minus `loss_sum` of the completion's tokens given the prompt (the same chunked or
Liger head as training, no gradient). Per pair: chosen_logp, rejected_logp, their token counts, margin = chosen -
rejected. The accuracy is the share of pairs with margin > 0 (a tie is not a win), the margin the mean of those; the
per-token variants compare chosen_logp / chosen_tokens with rejected_logp / rejected_tokens (a verbose answer is not
penalised for being long).

A step's result is `preference/step-<N>.json` (written whole): {step, accuracy, margin, n, accuracy_per_token,
margin_per_token, seconds, errors, pairs: [{id, chosen_logp, rejected_logp, chosen_tokens, rejected_tokens, margin,
correct}]}. Step 0 is what the run started from: the base model (the LoRA switched off) or an earlier run's adapter.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from ..data import rows
from .probes import _first_line, eval_mode, is_oom, lora_disabled

log = logging.getLogger("rulzllm")

PREF_DIR = "preference"
STEP_FILE = "step-{}.json"
REFUSE_JSON = "not valid JSON"
REFUSE_NOT_OBJECT = "not a JSON object"
REFUSE_FIELDS = "needs a prompt (messages or text) and chosen and rejected texts"
REFUSE_TEMPLATE = "chat template refused it"
REFUSE_UNSTABLE = "template not prefix-stable"
REFUSE_LONG = "longer than data.max_tokens"
REFUSE_EMPTY = "an answer has no tokens"
IGNORE = -100


class PairsError(ValueError):
    """A pairs file that cannot be used at all (missing or unreadable)."""


@dataclass
class Pair:
    id: str  # meta.id (a request id: several pairs may share it), else a hash of the row
    prompt: list[dict]
    chosen: str
    rejected: str
    tools: list | None
    file: str  # the file's name


@dataclass
class Encoded:
    id: str
    chosen_ids: list[int]
    chosen_labels: list[int]
    rejected_ids: list[int]
    rejected_labels: list[int]


def pref_dir(job) -> Path:
    return Path(job) / PREF_DIR


def step_path(job, step: int) -> Path:
    return pref_dir(job) / STEP_FILE.format(int(step))


# ------------------------------------------------------------------------------------------------ reading
def read_pairs(path) -> tuple[list[Pair], Counter]:
    """The pairs of a pairs.jsonl (or a JSON array), and the refused rows by reason. Raises PairsError when the file
    is missing or unreadable."""
    from rulzllm.data.formats import fix_tool_calls, hash_problem, iter_json_rows, plain_messages

    p = Path(path)
    if not p.is_file():
        raise PairsError(f"eval.pairs: {p} is not a file")
    pairs: list[Pair] = []
    refused: Counter = Counter()
    try:
        for index, obj, err in iter_json_rows(p):
            if err or not isinstance(obj, dict):
                refused[err or REFUSE_NOT_OBJECT] += 1
                continue
            prompt, chosen, rejected = obj.get("prompt"), obj.get("chosen"), obj.get("rejected")
            if isinstance(prompt, str) and prompt.strip():
                prompt = [{"role": "user", "content": prompt}]
            if (not isinstance(prompt, list) or not prompt or not isinstance(chosen, str) or not chosen.strip()
                    or not isinstance(rejected, str) or not rejected.strip()
                    or any(not isinstance(m, dict) or not isinstance(m.get("role"), str) for m in prompt)):
                refused[REFUSE_FIELDS] += 1
                continue
            fixed = plain_messages(prompt)  # as the training rows, so split_by_training can match the two
            if not isinstance(fixed, str):
                fixed = fix_tool_calls(fixed)
            if isinstance(fixed, str):
                refused[fixed] += 1
                continue
            problem = hash_problem(obj) or hash_problem(fixed)  # (fixed: its arguments are parsed, a few levels deeper)
            if problem:
                refused[problem] += 1
                continue
            meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
            pid = meta.get("id")
            if pid in (None, ""):
                pid = hashlib.sha256(json.dumps([prompt, chosen, rejected], sort_keys=True,
                                                ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
            tools = obj.get("tools") if isinstance(obj.get("tools"), list) and obj.get("tools") else None
            pairs.append(Pair(id=str(pid), prompt=fixed, chosen=chosen, rejected=rejected, tools=tools,
                              file=p.name))
    except (OSError, UnicodeDecodeError) as e:
        raise PairsError(f"cannot read {p}: {e}") from None
    return pairs, refused


def _prompt_hash(prompt: list[dict]):
    """The sha256 object of a prompt's messages, one after the other: the next message only adds to it, so every
    prefix of a long session is hashed in one pass (training_index)."""
    h = hashlib.sha256()
    for m in prompt:
        rows.add(h, m)
    return h


def _trained_spans(labels) -> int:
    """How many separate stretches of a sample's tokens are trained: one per trained answer."""
    return sum(1 for i, x in enumerate(labels) if x != IGNORE and (i == 0 or labels[i - 1] == IGNORE))


def training_index(cfg, build) -> tuple[dict[str, set], dict[str, set], dict[str, set]]:
    """What the run's own split did with every request of its data sources: ({meta.id: {"train" | "held"}}, {prompt
    messages + answer text: {...}}, {prompt messages + tools, without the answer: {...}}); the keys are rows.key's of
    the messages before the answer (_prompt_hash) and the answer's text or the tools. A source row is a request's
    training sample when its id (the data layer's sample id: file name, line, content) is in `build.train` ("train") or
    `build.held_out` ("held"). A row whose sample was left out because another row gives the same one (data.duplicates:
    drop) is on that one's side (rulzllm.data.rows). Rows that were refused or dropped are in neither and are not
    listed. The rows carry `meta.id` (LLM Suite's request id, the same one its pairs carry); the second table answers
    for rows without it (the prompt messages and the answer's text), and the third catches a request trained on with
    another answer than the pair's chosen one (an edited or regenerated answer in train.jsonl): the same prompt (and
    tools) means the model has seen this request.

    A row's earlier answers count too when the run trains them: with more than one trained span in the sample, a
    sample that does not end with a trained answer, or a cut one (its last answer need not be the row's), every
    assistant message is listed with the messages before it, as for a row whose own sample was left out. That may list
    an earlier answer the template rule left untrained: a pair too few, never a trained one scored. One span is the
    last answer alone (Qwen3 on plain chat)."""
    from rulzllm.data import formats, sample_id

    train = {s.sample_id: s for s in build.train}
    held = {s.sample_id: s for s in build.held_out}
    by_id: dict[str, set] = {}
    by_text: dict[str, set] = {}
    by_prompt: dict[str, set] = {}
    noted = (getattr(build, "rows", None) or {}).get("rows", ())
    side = {(r[0], r[1]): "held" if r[7] == "held_out" else "train" for r in noted  # (rows.COLUMNS)
            if r[7] != rows.LEFT_OUT}  # (one an earlier run had on both sides: build.history knows it)
    for at, sc in enumerate(cfg.data.sources):
        if formats.resolve(sc.path, sc.kind)[0] == "text":  # (no rows to match: not read)
            continue
        src = formats.read_source(sc.path, sc.kind)
        for row in src.rows:
            sid = sample_id(src.name, row.index, row.content_hash)
            st = "train" if sid in train else "held" if sid in held else side.get((at, row.index))
            if st is None or not row.messages:
                continue
            rid = row.meta.get("id") if isinstance(row.meta, dict) else None
            if rid not in (None, ""):
                by_id.setdefault(str(rid), set()).add(st)
            sample = train.get(sid) or held.get(sid)
            earlier = (sample is None or sample.cut is not None or sample.labels[-1] == IGNORE
                       or _trained_spans(sample.labels) > 1)
            h = _prompt_hash([])
            for i, m in enumerate(row.messages):
                if m.get("role") == "assistant" and (earlier or i == len(row.messages) - 1):
                    by_prompt.setdefault(rows.key(h, row.tools or None), set()).add(st)
                    if isinstance(m.get("content"), str):
                        by_text.setdefault(rows.key(h, m["content"]), set()).add(st)
                rows.add(h, m)
    return by_id, by_text, by_prompt


def split_by_training(pairs: list[Pair], cfg, build) -> tuple[list[Pair], dict]:
    """The pairs that may be scored, by what the run's training split did with their request (a pair whose answer the
    model trained on would flatter every checkpoint): a request whose training sample is in `build.train` is left out
    ("trained"), one whose sample is in `build.held_out` is scored ("held_out"), one with no training sample at all
    (not exported, refused or dropped by the data layer, or from a file of its own) is scored as evaluation-only
    ("unmatched"). The match is meta.id, the prompt messages and
    the chosen text, or the prompt (and tools) alone: a pair whose prompt a training sample has is "trained" whatever
    answer that sample holds. Returns (the scored pairs, {trained,
    held_out, unmatched}). With train and held-out both matching one request, train wins. What an earlier run trained
    (build.history) is "trained" as well."""
    by_id, by_text, by_prompt = training_index(cfg, build)
    history = getattr(build, "history", None)
    before = history.sides["trained"] if history is not None else {"id": (), "asked": ()}
    scored, counts = [], {"trained": 0, "held_out": 0, "unmatched": 0}
    for p in pairs:
        h = _prompt_hash(p.prompt)
        asked = rows.key(h, p.tools or None)
        st = (set(by_id.get(p.id, ())) | set(by_text.get(rows.key(h, p.chosen), ()))
              | set(by_prompt.get(asked, ())))
        if "train" in st or p.id in before["id"] or asked[:32] in before["asked"]:  # (as rows.content_keys cuts it)
            counts["trained"] += 1
        else:
            counts["held_out" if "held" in st else "unmatched"] += 1
            scored.append(p)
    return scored, counts


def evaluation_only(pairs_path, cfg) -> bool:
    """True when the pairs file is not in the folder of any of the run's data sources (nothing of it is training data:
    every pair is scored)."""
    folder = Path(pairs_path).resolve().parent
    for s in cfg.data.sources:
        sp = Path(s.path)
        try:
            here = sp.resolve() if sp.is_dir() else sp.resolve().parent
        except OSError:
            continue
        if here == folder:
            return False
    return True


def sha256_files(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        try:
            h.update(Path(p).read_bytes())
        except OSError:
            h.update(b"?")
        h.update(b"\x00")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ encoding
def _encode_side(tokenizer, prompt: list[dict], tools, text: str, max_tokens: int, pieces=None):
    """(ids, labels) of the prompt + one assistant answer with only the answer's tokens labelled, or a reason."""
    from rulzllm.data.template import Renderer, TemplateError, answer_start

    messages = [*prompt, {"role": "assistant", "content": text}]
    r = Renderer(tokenizer, messages, tools, pieces=pieces)
    try:
        a = r.render(len(messages) - 1, True)
        full = r.render(len(messages), False)
        found = answer_start(r, len(messages) - 1, full)
    except TemplateError:
        return REFUSE_TEMPLATE
    if found is None:
        return REFUSE_EMPTY if len(full) <= len(a) else REFUSE_UNSTABLE
    start, block = found
    ids = list(full[:start] + block + full[start:])  # (block: what the prompt has and the message lacks, Gemma 4)
    if len(ids) > int(max_tokens):
        return REFUSE_LONG
    start += len(block)
    return ids, [IGNORE] * start + ids[start:]


def encode_pairs(tokenizer, pairs: list[Pair], *, max_tokens: int) -> tuple[list[Encoded], Counter]:
    """Token ids and answer-only labels of both answers of every pair; the pairs the template or the length refuse
    are left out and counted by reason."""
    from rulzllm.data.template import Pieces

    out: list[Encoded] = []
    refused: Counter = Counter()
    pieces = Pieces(tokenizer)
    one: dict[int, int] = {}  # equal token ids as one int object (as rulzllm.data.SharedInts: a quarter of the RAM)
    for p in pairs:
        pieces.forget()  # (the two answers share the prompt's)
        sides = [_encode_side(tokenizer, p.prompt, p.tools, t, max_tokens, pieces) for t in (p.chosen, p.rejected)]
        bad = next((s for s in sides if isinstance(s, str)), None)
        if bad is not None:
            refused[bad] += 1
            continue
        (ci, cl), (ri, rl) = [(list(map(one.setdefault, a, a)), list(map(one.setdefault, b, b))) for a, b in sides]
        out.append(Encoded(id=p.id, chosen_ids=ci, chosen_labels=cl, rejected_ids=ri, rejected_labels=rl))
    return out, refused


# ------------------------------------------------------------------------------------------------ scoring
def logprob(model, info, ids: list[int], labels: list[int], device, *, loss: str | None = None,
            chunk: int | None = None) -> tuple[float, int]:
    """(log-probability of the labelled tokens given everything before them, their count): minus loss_sum, the head
    training uses (`loss` / `chunk`: memory.loss and memory.ce_chunk of the run; a model without the memory settings
    attached, the helper's, would otherwise fall back to Liger with 1024-token chunks whatever the run says). No
    gradient; the model in eval mode."""
    from rulzllm.model import hidden_states, loss_sum

    x = torch.tensor([ids], dtype=torch.long, device=device)
    y = torch.tensor([labels], dtype=torch.long, device=device)
    h = hidden_states(model, x, None)
    nll, n = loss_sum(model, info, h, y, loss=loss, chunk=chunk)
    return -float(nll), int(n)


# rope types whose frequencies depend on the whole input's length: padding the shorter answer would change its scores
_LENGTH_DEPENDENT_ROPE = ("dynamic", "longrope")


def padding_safe(model) -> bool:
    """Whether padding the shorter answer of a pair to the longer one's length leaves its scores alone: not when the
    model's rope scaling depends on the input's length (dynamic NTK, LongRoPE), which a batch of two would change."""
    seen, todo = set(), [getattr(model, "config", None)]
    inner = getattr(model, "base_model", None) or getattr(model, "model", None)
    todo.append(getattr(inner, "config", None))
    while todo:
        cfg = todo.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        for key in ("rope_scaling", "rope_parameters"):
            rope = getattr(cfg, key, None)
            if isinstance(rope, dict):
                kinds = {str(rope.get("rope_type") or rope.get("type") or "")}
                kinds |= {str(v.get("rope_type") or v.get("type") or "") for v in rope.values() if isinstance(v, dict)}
                if kinds & set(_LENGTH_DEPENDENT_ROPE):
                    return False
        for sub in ("text_config", "language_config", "llm_config"):
            todo.append(getattr(cfg, sub, None))
    return True


def logprob_pair(model, info, e: Encoded, device, *, loss: str | None = None, chunk: int | None = None
                 ) -> tuple[tuple[float, int], tuple[float, int]]:
    """((chosen_logp, n), (rejected_logp, n)) of one pair with the two answers run through the decoder as ONE batch of
    two rows (the shorter right-padded with token 0 and -100 labels). Causal attention: a real position never sees
    the padding after it, so no mask is needed (attention_mask=None, the plain causal path logprob() uses too), and
    each row's own hidden states go through the same loss head, alone, exactly as logprob() does (same chunks, same
    order). Only the decoder's matmuls see a batch of two instead of two batches of one, so a GPU kernel may round
    differently in the last digits."""
    from rulzllm.model import hidden_states, loss_sum

    sides = ((e.chosen_ids, e.chosen_labels), (e.rejected_ids, e.rejected_labels))
    width = max(len(ids) for ids, _ in sides)
    x = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in sides], dtype=torch.long, device=device)
    h = hidden_states(model, x, None)
    out = []
    for i, (ids, labels) in enumerate(sides):
        y = torch.tensor([labels], dtype=torch.long, device=device)
        nll, n = loss_sum(model, info, h[i:i + 1, :len(ids)], y, loss=loss, chunk=chunk)
        out.append((-float(nll), int(n)))
    return out[0], out[1]


def summarize(rows: list[dict]) -> dict:
    """accuracy, margin, per-token accuracy and margin over the scored pair rows."""
    n = len(rows)
    if n == 0:
        return {"accuracy": None, "margin": None, "n": 0, "accuracy_per_token": None, "margin_per_token": None}
    wins = sum(1 for r in rows if r["margin"] > 0)
    pt = [r["chosen_logp"] / max(r["chosen_tokens"], 1) - r["rejected_logp"] / max(r["rejected_tokens"], 1)
          for r in rows]
    return {"accuracy": wins / n, "margin": sum(r["margin"] for r in rows) / n, "n": n,
            "accuracy_per_token": sum(1 for x in pt if x > 0) / n, "margin_per_token": sum(pt) / n}


def score_pairs(model, info, encoded: list[Encoded], device, *, step: int, lora=None, lora_on: bool = True,
                should_stop: Callable[[], None] | None = None, on_oom: Callable[[], None] | None = None,
                loss: str | None = None, chunk: int | None = None, batch: bool = False) -> dict:
    """Score every pair (the base with `lora_on` False) and return the step's result (module docstring). A pair that
    runs out of memory is left out and counted in `errors`; `should_stop` raises to abandon the step. `loss` and
    `chunk`: the run's memory.loss / memory.ce_chunk (logprob). `batch`: run a pair's two answers as one batch of
    two (logprob_pair); a pair that runs out of memory that way is run again one answer at a time (as without
    `batch`) before it is counted as skipped, and the rest of the step runs one answer at a time too."""
    import contextlib

    rows, errors, t0 = [], 0, time.perf_counter()
    batch = batch and padding_safe(model)
    with eval_mode(model), torch.no_grad(), (contextlib.nullcontext() if lora_on else lora_disabled(lora)):
        for e in encoded:
            if should_stop is not None:
                should_stop()
            what = None
            try:
                done = batch_oom = None
                if batch:
                    try:
                        done = logprob_pair(model, info, e, device, loss=loss, chunk=chunk)
                    except Exception as err:  # noqa: BLE001  (the pair is retried one answer at a time)
                        if not is_oom(err):
                            raise
                        batch_oom = True
                if batch_oom:  # out of the except block: its traceback no longer holds the batch's GPU tensors
                    batch = False  # pairs this long do not fit two at a time: the rest of the step goes one by one
                    if on_oom is not None:
                        on_oom()
                if done is not None:
                    (c_lp, c_n), (r_lp, r_n) = done
                else:
                    c_lp, c_n = logprob(model, info, e.chosen_ids, e.chosen_labels, device, loss=loss, chunk=chunk)
                    r_lp, r_n = logprob(model, info, e.rejected_ids, e.rejected_labels, device, loss=loss,
                                        chunk=chunk)
            except Exception as err:  # noqa: BLE001  (out of memory is counted and skipped; the rest raised)
                if not is_oom(err):
                    raise
                what = _first_line(err)
            if what is not None:
                errors += 1
                if on_oom is not None:
                    on_oom()
                log.warning("Pair %s skipped at step %d: out of GPU memory (%s)", e.id, step, what)
                continue
            rows.append({"id": e.id, "chosen_logp": c_lp, "rejected_logp": r_lp, "chosen_tokens": c_n,
                         "rejected_tokens": r_n, "margin": c_lp - r_lp, "correct": c_lp > r_lp})
    return {"step": int(step), **summarize(rows), "seconds": round(time.perf_counter() - t0, 3), "errors": errors,
            "pairs": rows}


def write_step(job, result: dict) -> Path:
    from rulzllm.common.atomic import writing

    path = step_path(job, result["step"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with writing(path) as tmp:
        Path(tmp).write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------ reading back
def done_steps(job) -> list[int]:
    d = pref_dir(job)
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        name = p.name
        if name.startswith("step-") and name.endswith(".json") and name[5:-5].isdigit():
            out.append(int(name[5:-5]))
    return sorted(out)


def read_step(job, step: int) -> dict | None:
    try:
        data = json.loads(step_path(job, step).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def preference_status(job) -> tuple[list[list], list[list]]:
    """(status.json `preference`: [[step, accuracy, margin, n]], the per-token rows [[step, accuracy_per_token,
    margin_per_token]]) from the step files, ascending."""
    main, per_token = [], []
    for s in done_steps(job):
        d = read_step(job, s)
        if d is None or not d.get("n"):
            continue
        main.append([s, d["accuracy"], d["margin"], d["n"]])
        per_token.append([s, d.get("accuracy_per_token"), d.get("margin_per_token")])
    return main, per_token
