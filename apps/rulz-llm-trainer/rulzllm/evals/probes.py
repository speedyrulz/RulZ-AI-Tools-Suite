"""Probes (M4 contract 2, item 1): fixed prompts the model answers at checkpoints, so a run can be judged by reading
what it says and not only by its loss.

    probes, info = load_probes("probes.jsonl", tokenizer, max_tokens=16384, default_new=256)
    summary = answer_probes(model, tokenizer, probes, step=0, device=dev, stop_ids=stop_ids(tokenizer, model),
                            out_dir=job / "probes", lora=lora, lora_on=False)      # the base: step 0

A probes file is JSONL (or one JSON array): `{"id", "messages" or "prompt", "max_new_tokens"?, "tools"?}`. `prompt` is
one user message; `messages` are OpenAI chat messages (tool-call arguments as JSON strings or objects: the data layer's
rule); `tools` go into the chat template (RE sessions). Each probe is rendered with the model's own chat template and
the generation prompt, answered by greedy decoding (an argmax at every token: nothing is drawn from any random
generator, so a probe never moves the training's), with the KV cache through our quantized model: a manual loop over
the model's own forward with `logits_to_keep=1`, so even a 16k prompt only ever makes one row of logits (transformers'
`generate` is not used: its sampling defaults come from the model's generation_config.json). The loop is the same for
a one-card model, the primary copy of Two copies and a split model (the DeviceMover's hooks move what each layer
receives; the cache is a plain Python object they leave alone).

The base model is the same model with the LoRA switched off (`lora_disabled`: every adapter's alpha, so its scale, is
0 while the block runs; the weights are never touched and no second model is loaded). The base's answers are
`probes/step-0.jsonl` (in a run that continues from an earlier one it is that run's adapter that answers for step 0,
with the LoRA on); a checkpoint's are `probes/step-<N>.jsonl`, one row per probe:

    {"id", "step", "text", "tokens", "seconds", "finish", "prompt_tokens"} (+ "reason" when finish is refused / oom)

`text` is the answer without its end token; `tokens` counts the generated tokens including that end token. `finish`:
`stop` (the model ended its turn), `length` (max_new_tokens reached), `refused` (prompt + answer budget over
data.max_tokens: the probe is never run, the row says why), `oom` (the card ran out of memory: skipped, recorded).
A step's file is written whole when every probe is done (a run cut short leaves no half file).
"""
from __future__ import annotations

import contextlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

log = logging.getLogger("rulzllm")

PROBES_DIR = "probes"
STEP_FILE = "step-{}.jsonl"
PROMPTS_FILE = "prompts.jsonl"  # <job>/probes/prompts.jsonl: what each probe asked, so the answers stand alone
FINISHES = ("stop", "length", "refused", "oom")
REFUSE_NO_PROMPT = "no prompt or messages"
REFUSE_BAD_MESSAGES = "messages is not a list of objects with a role"
REFUSE_BAD_TOOLS = "tools is not a list"
REFUSE_BAD_NEW = "max_new_tokens is not a whole number from 1 to 8192"
REFUSE_DUPLICATE = "duplicate probe id"
REFUSE_TEMPLATE = "chat template refused it"


class ProbeFileError(ValueError):
    """A probes file that cannot be used at all (missing, unreadable, no usable probe)."""


@dataclass
class Probe:
    id: str
    messages: list[dict]
    tools: list | None
    max_new_tokens: int
    ids: list[int] | None = None  # the rendered prompt (with the generation prompt)
    refused: str | None = None  # why it is never run (too long for data.max_tokens)


def probes_dir(job) -> Path:
    return Path(job) / PROBES_DIR


def step_path(job, step: int) -> Path:
    return probes_dir(job) / STEP_FILE.format(int(step))


# ------------------------------------------------------------------------------------------------ which checkpoints
def probes_due(step: int, *, save_every: int, probe_every: int, total: int) -> bool:
    """Whether the checkpoint at `step` gets its probes answered (eval.probe_every): the base (step 0), the run's last
    checkpoint and any checkpoint that is not on the save_every grid (a STOP's) always; otherwise every probe_every-th
    checkpoint of the grid (step / save_every). One rule for the trainer and the helper, a function of the step alone,
    so a resume and a helper that skipped ahead agree."""
    if step <= 0 or probe_every <= 1 or save_every <= 0:
        return True
    if (total and step >= total) or step % save_every != 0:
        return True
    return (step // save_every) % int(probe_every) == 0


# ------------------------------------------------------------------------------------------------ reading
def _read_rows(path: Path):
    from rulzllm.data.formats import iter_json_rows

    try:
        yield from iter_json_rows(path)
    except (OSError, UnicodeDecodeError) as e:
        raise ProbeFileError(f"cannot read {path}: {e}") from None


def load_probes(path, tokenizer, *, max_tokens: int, default_new: int) -> tuple[list[Probe], dict]:
    """The probes of a file, rendered with the tokenizer's chat template. Returns (probes, {read, refused: {reason:
    n}, long: n}): a bad row is refused and counted (never fatal); a probe whose prompt + answer budget exceeds
    `max_tokens` is kept with `refused` set (its row says so every time). Raises ProbeFileError for a missing file or
    one with no usable probe."""
    from rulzllm.data.formats import fix_tool_calls, hash_problem, plain_messages
    from rulzllm.data.template import TemplateError, render_ids

    p = Path(path)
    if not p.is_file():
        raise ProbeFileError(f"eval.probes: {p} is not a file")
    probes: list[Probe] = []
    refused: dict[str, int] = {}
    seen: set[str] = set()
    read = 0

    def refuse(reason: str) -> None:
        refused[reason] = refused.get(reason, 0) + 1

    for index, obj, err in _read_rows(p):
        read += 1
        if err or not isinstance(obj, dict):
            refuse(err or "not a JSON object")
            continue
        problem = hash_problem(obj)  # (in the id or a tool too: the step files could not be written)
        if problem:
            refuse(problem)
            continue
        if isinstance(obj.get("messages"), list):
            messages = obj["messages"]
            if not messages or any(not isinstance(m, dict) or not isinstance(m.get("role"), str) for m in messages):
                refuse(REFUSE_BAD_MESSAGES)
                continue
            messages = plain_messages(messages)  # as the training rows
            fixed = messages if isinstance(messages, str) else fix_tool_calls(messages)
            if isinstance(fixed, str):
                refuse(fixed)
                continue
            messages = fixed
        elif isinstance(obj.get("prompt"), str) and obj["prompt"].strip():
            messages = [{"role": "user", "content": obj["prompt"]}]
        else:
            refuse(REFUSE_NO_PROMPT)
            continue
        tools = obj.get("tools")
        if tools in (None, [], ""):
            tools = None
        elif not isinstance(tools, list):
            refuse(REFUSE_BAD_TOOLS)
            continue
        new = obj.get("max_new_tokens", default_new)
        if not isinstance(new, int) or isinstance(new, bool) or not 1 <= new <= 8192:
            refuse(REFUSE_BAD_NEW)
            continue
        pid = str(obj["id"]) if obj.get("id") not in (None, "") else f"probe-{index}"
        if pid in seen:
            refuse(REFUSE_DUPLICATE)
            continue
        try:
            ids = render_ids(tokenizer, messages, tools, add_generation_prompt=True)
        except TemplateError:
            refuse(REFUSE_TEMPLATE)
            continue
        seen.add(pid)
        probe = Probe(id=pid, messages=messages, tools=tools, max_new_tokens=int(new), ids=ids)
        if len(ids) + int(new) > int(max_tokens):
            probe.refused = (f"prompt {len(ids)} + answer {int(new)} tokens exceed data.max_tokens {int(max_tokens)}; "
                             f"shorten the prompt or its max_new_tokens")
        probes.append(probe)
    if not probes:
        raise ProbeFileError(f"eval.probes: {p} has no usable probe (read {read}, refused "
                             f"{json.dumps(refused) if refused else 'none'})")
    return probes, {"read": read, "refused": refused, "long": sum(1 for x in probes if x.refused)}


def write_prompts(job, plist: list[Probe]) -> Path:
    """`probes/prompts.jsonl`: one row per probe in file order, {"id" (the id the answer rows use), "messages" (the chat
    messages as parsed from the probes file, before the chat template), "tools" (only when the probe has them)}. Written
    whole (temporary file, then replaced) and kept as it is when it is already there: the folder it sits in belongs to
    one probes file (manifest.json), a changed file starts a fresh folder first."""
    from rulzllm.common.atomic import writing

    path = probes_dir(job) / PROMPTS_FILE
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in plist:
        row = {"id": p.id, "messages": p.messages}
        if p.tools:
            row["tools"] = p.tools
        rows.append(json.dumps(row, ensure_ascii=False))
    with writing(path) as tmp:
        Path(tmp).write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------ the base model
@contextlib.contextmanager
def lora_disabled(lora):
    """The model without its LoRA while the block runs: every adapter's alpha (so its scale) is 0, the base's output
    is then exactly what it was (the adapter adds a zero in fp32 before the one rounding). The alphas are put back
    whatever happens. `lora` None: nothing to switch off."""
    if lora is None:
        yield
        return
    saved = {name: m.alpha for name, m in lora.layers.items()}
    try:
        for m in lora.layers.values():
            m.alpha = 0.0
        yield
    finally:
        for name, m in lora.layers.items():
            m.alpha = saved[name]


@contextlib.contextmanager
def eval_mode(model):
    """The model in eval mode while the block runs, its training flag put back after."""
    was = model.training
    model.eval()
    try:
        yield
    finally:
        if was:
            model.train()


# ------------------------------------------------------------------------------------------------ generating
def stop_ids(tokenizer, model=None) -> set[int]:
    """The ids that end an answer: the tokenizer's end token and the model's generation_config end tokens."""
    out: set[int] = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        out.add(int(tokenizer.eos_token_id))
    gen = getattr(model, "generation_config", None)
    eos = getattr(gen, "eos_token_id", None)
    for e in (eos if isinstance(eos, (list, tuple)) else [eos]):
        if e is not None:
            out.add(int(e))
    return out


def _forward(model, ids: torch.Tensor, cache):
    """One forward with the KV cache and only the last position's logits. transformers 5.25 calls the cache argument
    `cache` (`past_key_values` is a deprecated alias that warns on every call); an older name or a model whose forward
    has no logits_to_keep is retried the old way."""
    for cache_kw in ("cache", "past_key_values"):
        try:
            return model(input_ids=ids, use_cache=True, logits_to_keep=1, **{cache_kw: cache})
        except TypeError as e:
            text = str(e)
            if "logits_to_keep" in text:
                return model(input_ids=ids, use_cache=True, **{cache_kw: cache})
            if cache_kw not in text:
                raise
    raise TypeError(f"{type(model).__name__}.forward takes neither cache nor past_key_values")


def _cache_of(out):
    """The KV cache a forward returned (`cache` in transformers 5.25, `past_key_values` before)."""
    c = getattr(out, "cache", None)
    return c if c is not None else getattr(out, "past_key_values", None)


@torch.no_grad()
def greedy(model, prompt_ids: list[int], *, max_new: int, stop: set[int], device,
           should_stop: Callable[[], None] | None = None) -> tuple[list[int], str]:
    """Greedy continuation of `prompt_ids`: (the generated ids, "stop" | "length"). The model must be in eval mode.
    The generated ids include the end token when the model ended its turn. `should_stop` is called at every token (it
    raises to abandon the answer)."""
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = _forward(model, x, None)
    cache = _cache_of(out)
    new: list[int] = []
    finish = "length"
    for _ in range(int(max_new)):
        if should_stop is not None:
            should_stop()
        nxt = int(out.logits[0, -1].argmax())
        new.append(nxt)
        if nxt in stop:
            finish = "stop"
            break
        if len(new) >= max_new:
            break
        out = _forward(model, torch.tensor([[nxt]], dtype=torch.long, device=device), cache)
        cache = _cache_of(out)
    return new, finish


def is_oom(e: BaseException) -> bool:
    """Out of GPU memory in either form torch raises it (the trainer's own rule, kept here so this module stands alone)."""
    if isinstance(e, torch.OutOfMemoryError):
        return True
    text = str(e).lower()
    return isinstance(e, RuntimeError) and ("out of memory" in text or "cublas_status_alloc_failed" in text
                                             or "cudnn_status_alloc_failed" in text)


def _first_line(e: BaseException, limit: int = 200) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:limit]


def answer_probes(model, tokenizer, probes: list[Probe], *, step: int, device, stop: set[int], out_dir,
                  lora=None, lora_on: bool = True, should_stop: Callable[[], None] | None = None,
                  on_oom: Callable[[], None] | None = None) -> dict:
    """Answer every probe (the base with `lora_on` False) and write `<out_dir>/step-<step>.jsonl` whole. Returns
    {step, count, seconds, refused, oom, path}. A probe that runs out of memory is recorded (finish oom) and the
    next one goes on; `on_oom` frees what the failed pass held. `should_stop` raises to abandon the whole step (no
    file is written then)."""
    from rulzllm.common.atomic import writing

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / STEP_FILE.format(int(step))
    rows, t_all, n_oom = [], time.perf_counter(), 0
    with eval_mode(model), (contextlib.nullcontext() if lora_on else lora_disabled(lora)):
        for pr in probes:
            if should_stop is not None:
                should_stop()
            row = {"id": pr.id, "step": int(step), "text": "", "tokens": 0, "seconds": 0.0, "finish": "refused",
                   "prompt_tokens": len(pr.ids or [])}
            if pr.refused:
                row["reason"] = pr.refused
                rows.append(row)
                continue
            t0, what = time.perf_counter(), None
            try:
                new, finish = greedy(model, pr.ids, max_new=pr.max_new_tokens, stop=stop, device=device,
                                     should_stop=should_stop)
            except Exception as e:  # noqa: BLE001  (out of memory is recorded and skipped; the rest raised)
                if not is_oom(e):
                    raise
                what = _first_line(e)
            if what is not None:  # (out of the except block: its traceback no longer pins the pass's tensors)
                n_oom += 1
                if on_oom is not None:
                    on_oom()
                row.update(finish="oom", reason=f"out of GPU memory ({what})", seconds=round(time.perf_counter() - t0, 3))
                rows.append(row)
                log.warning("Probe %s at step %d skipped: out of GPU memory (%s)", pr.id, step, what)
                continue
            shown = new[:-1] if finish == "stop" else new
            row.update(text=tokenizer.decode(shown, skip_special_tokens=False), tokens=len(new), finish=finish,
                       seconds=round(time.perf_counter() - t0, 3))
            rows.append(row)
    with writing(path) as tmp:
        Path(tmp).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    seconds = round(time.perf_counter() - t_all, 3)
    return {"step": int(step), "count": len(rows), "seconds": seconds, "refused": sum(
        1 for r in rows if r["finish"] == "refused"), "oom": n_oom, "path": str(path)}


# ------------------------------------------------------------------------------------------------ reading back
def read_step(job, step: int) -> list[dict]:
    """The rows of `probes/step-<step>.jsonl` ([] when absent or unreadable)."""
    try:
        text = step_path(job, step).read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for line in text.split("\n"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def done_steps(job) -> list[int]:
    """Steps whose probe file is there, ascending (a file only ever appears whole)."""
    d = probes_dir(job)
    if not d.is_dir():
        return []
    out = []
    for p in d.iterdir():
        name = p.name
        if name.startswith("step-") and name.endswith(".jsonl") and name[5:-6].isdigit():
            out.append(int(name[5:-6]))
    return sorted(out)


def probes_status(job) -> dict | None:
    """status.json `probes`: {done_steps, last_step, count (probes in the last file), seconds (time spent answering,
    every step), refused (rows in the last file that were not run)}; None while no step is done."""
    steps = done_steps(job)
    if not steps:
        return None
    seconds, last = 0.0, []
    for s in steps:
        rows = read_step(job, s)
        seconds += sum(float(r.get("seconds") or 0.0) for r in rows)
        last = rows
    return {"done_steps": steps, "last_step": steps[-1], "count": len(last), "seconds": round(seconds, 3),
            "refused": sum(1 for r in last if r.get("finish") in ("refused", "oom"))}
