"""The one answer to "what is the trigger word?", for everything that asks (after Fizgig's 235e7432, where each tool that
met {trigger} filled it in by a rule of its own).

- A picture (picture_trigger) has the word its caption was given: its dataset's trigger, else the run's. LoRA Isolation
  trains a joined word ("gwelt", a man: "gweltman") and writes it on the picture (dataset.Item.trigger).
- A run (run_trigger) has its trigger word, else the first word set on a dataset: what a prompt of the run says when it
  names no dataset (sample prompts, the automatic test, self-training, the reward stage, the preset prompts, workflows).

A saved config holds the words as they were typed, never the joined ones (isolation.prompt_triggers tells those). Light:
no torch, so the workflow commands can read it."""
from __future__ import annotations

from pathlib import Path


def _word(text) -> str:
    return " ".join(str(text or "").split())


def dataset_triggers(cfg) -> list[str]:
    """The trigger words set on the datasets themselves, in order, each once. cfg: a TrainConfig, or a saved config or
    the form's values as a dict."""
    rows = cfg.get("datasets") if isinstance(cfg, dict) else getattr(cfg, "datasets", None)
    words = (_word(row.get("trigger")) for row in rows if isinstance(row, dict)) if isinstance(rows, (list, tuple)) else ()
    return [w for w in dict.fromkeys(words) if w]


def form_trigger(w) -> str:
    """run_trigger of a form, from its controls by key (webui's widgets, the headless form's Controls)."""
    return run_trigger({k: getattr(w.get(k), "value", None) for k in ("trigger_word", "datasets")})


def run_trigger(cfg) -> str:
    """The run's trigger word, else the first dataset's that has one ("" for none). cfg as dataset_triggers."""
    own = cfg.get("trigger_word") if isinstance(cfg, dict) else getattr(cfg, "trigger_word", "")
    return _word(own) or next(iter(dataset_triggers(cfg)), "")


def picture_trigger(cfg, item) -> str:
    """The trigger word of one training picture (dataset.Item), written as its caption has it ("" for none)."""
    if getattr(item, "trigger", None) is not None:
        return item.trigger
    for spec in cfg.dataset_specs():
        if spec.trigger and str(Path(spec.path)) == item.dataset:
            return spec.trigger
    return cfg.trigger_word
