"""sample_sigmas: the exact noise levels the training samples visit, typed by hand (after ai-toolkit's
toolkit/sample_sigmas.py; ComfyUI's ManualSigmas node takes the same kind of list).

"1.0, 0.75, 0.5, 0.25" is a 4-step render: one model call at each level, 1 = pure noise, then the step to 0, which is
added by itself. The numbers are used as they are: the model's own schedule, its shift and sample_steps play no part.

Only training samples ask for it (Trainer._sample_jobs). Likeness probes, held-out readings, self-training pictures and
LoRA tests keep the model's own schedule, so their scores stay comparable between runs. The families it is refused
for, and why, are in capabilities.py."""
from __future__ import annotations

import math
import re

EXAMPLE = "1.0, 0.75, 0.5, 0.25"
START = 0.9  # a list that starts below this is warned about: the picture starts from pure noise (level 1)
# levels from 0 to 1 with a decimal comma ("0,75"; the 1 and the 0 of "1,0" read the same on their own) and what
# separates them. A 0 that runs straight into a number has one reading only, so a long text is matched in one pass
_LEVEL = r"(?:0,0*[1-9]\d*|0\.\d*|1\.0*|1|0+(?!,0*[1-9]))"
_DECIMAL_COMMAS = re.compile(rf"[\s,;]*{_LEVEL}(?:[\s,;]+{_LEVEL})*[\s,;]*")


def text_of(value) -> str:
    """The setting as the one line of text the forms and the config file hold: a YAML list, a bare number and an empty
    value included."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value).strip()


def _decimal_commas(text: str) -> bool:
    """Whether the text can only be levels written with decimal commas, as "1,0, 0,75" and "0,9 0,5" are. Read as a list,
    75 would put it on the 0-1000 scale: every sample at almost no noise. "1000,750,500", "1,0.5" and "0,1" are lists."""
    if not _DECIMAL_COMMAS.fullmatch(text) or not re.search(r"(?<![\d.])0,0*[1-9]", text):
        return False
    plain = [float(x) for x in re.split(r"[\s,;]+", text) if x]
    return max(plain) > 1.0 or plain not in (sorted(plain), sorted(plain, reverse=True))


def parse(value) -> tuple[float, ...]:
    """The levels a render steps through, from high to low with the final 0 (n + 1 values for n steps), or () when the
    setting is empty. ai-toolkit's rules: a list with a value above 1 is on the 0-1000 timestep scale, values are held
    to 0..1, sorted from high to low, and duplicates and zeros go (the 0 is added). Raises ValueError, also on a list
    written with decimal commas."""
    text = text_of(value)
    inner = text[1:-1] if text[:1] == "[" and text[-1:] == "]" else text
    if not inner.strip():
        return ()
    if _decimal_commas(inner):
        raise ValueError(f"sample_sigmas {text!r} is written with a decimal comma: use points, such as {EXAMPLE} (a comma "
                         "goes between two levels)")
    try:
        levels = [float(x) for x in inner.replace(",", " ").split()]
    except ValueError:
        levels = [math.nan]
    if not levels or not all(math.isfinite(x) for x in levels):
        raise ValueError(f"sample_sigmas {text!r}: give noise levels separated by commas, from 1 (noise) down, such as "
                         f"{EXAMPLE} (or timesteps, such as 1000, 750, 500, 250); empty is off")
    if max(levels) > 1.0:
        levels = [x / 1000.0 for x in levels]
    levels = sorted({min(1.0, x) for x in levels if x > 0.0}, reverse=True)
    if not levels:
        raise ValueError(f"sample_sigmas {text!r}: at least one noise level must be above 0 (the final 0 is added by "
                         "itself); empty is off")
    return (*levels, 0.0)


def shown(levels) -> str:
    """The levels for a log line or a page: "1, 0.75, 0.5, 0.25, 0"."""
    return ", ".join(f"{x:.6g}" for x in levels)


def low_start(levels) -> str:
    """What is wrong with a list that starts below START, for the pages and the run's log; "" when nothing is."""
    if not levels or levels[0] >= START:
        return ""
    return (f"sample_sigmas starts at {levels[0]:g}, but a sample starts from pure noise (level 1), so the model is told "
            "less noise than there is and samples come out wrong: start the list at 1 (or 1000)")
