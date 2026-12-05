"""Sample prompt lines with flags (after Fizgig, 2 Dec 2026): a line may end in kohya-style flags, `a photo of ohwx
--seed 77`. The line is kept as written in cfg.sample_prompts (so a saved config round-trips); everything that reads
the prompt's TEXT (the text encoder, the cache, the fused isolation words, the person scorer, the render job) takes
it without the flags, and a prompt with its own seed renders on it at every sample point.

Where the prompt ends: at the first flag, a run of whitespace followed by `--` and a letter (`--seed`, `--d`, `--n`,
any other). Fizgig cuts at the first ` --` of any kind; here a `--` that no letter follows (`a cat -- happy`,
`a --- b`, `a cat--happy`) is part of the prompt, so ordinary dashes in a sentence keep it whole. The flags after
the cut: `--seed N`, `--seed=N` and kohya's `--d N` set the seed (the first one that holds a whole number of 0 or
more); every other flag is dropped, its value with it."""
import re

_FLAG = re.compile(r"\s--(?=[A-Za-z])")
_SEED = re.compile(r"^(?:seed|d)(?:\s*=\s*|\s+)(\d+)\s*$", re.IGNORECASE)


def cut(line: str) -> tuple[str, str]:
    """(the prompt text, the flags after it as written, with the whitespace before the first one; "" for none). A line
    without flags comes back exactly as written, so its text (and text-cache key) is what it was before flags."""
    line = str(line or "")
    m = _FLAG.search(line)
    if m is None:
        return line, ""
    return line[:m.start()].strip(), line[m.start():]


def split_line(line: str) -> tuple[str, int | None]:
    """(the prompt without its flags, the seed of its own or None)."""
    text, tail = cut(line)
    for part in tail.split("--")[1:] if tail else ():
        m = _SEED.match(part.strip())
        if m:
            return text, int(m.group(1))
    return text, None


def prompt_text(line: str) -> str:
    """The prompt of a line, without its flags."""
    return cut(line)[0]


def texts(lines) -> list[str]:
    """The prompts of lines, without their flags (one for one)."""
    return [prompt_text(x) for x in lines]


def map_text(line: str, fn) -> str:
    """The line with fn applied to its prompt text only: the flags stay as written."""
    text, tail = cut(line)
    return fn(text) + (" " + tail.strip() if tail else "")


def seed_for(i: int, own: int | None, sample_seed: int, walk: bool) -> int:
    """The seed of sample prompt i: its own (--seed), else the run's sample seed, plus i with Walk seed on."""
    return int(own) if own is not None else int(sample_seed) + (i if walk else 0)


def seeds(lines, sample_seed: int, walk: bool) -> list[int]:
    """The seed of each line (i counts every line, so the others keep the seed they had without the flags)."""
    return [seed_for(i, split_line(x)[1], sample_seed, walk) for i, x in enumerate(lines)]
