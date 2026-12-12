"""The new UI's help content (phase 7: rulztrainer/app/help/, read by helproutes.py).

Two kinds of checks:
- the format (always strict): every topic file parses, its links lead somewhere, no HTML, images, other addresses or
  token-like text; `replaces` names only real classic headings; topic settings are schema keys;
- the coverage (strict at ship time): every classic manual heading (webui.HELP) is in some topic's `replaces`, every
  schema setting has a long text and existing topics, and the loss test (every backticked name, number with a unit and
  address of a replaced classic section appears in the topics that replace it, or in their `dropped` list).

The coverage checks run on example data (a fixture) on every run, so the checks themselves are tested. On the real
content they skip with a count of what is missing until the content is finished; RULZ_HELP_STRICT=1 (or STRICT_DEFAULT
= True below, the switch to flip when phase 7 ships) makes them fail instead. When a later change adds a setting or a
manual heading, the failure text names it: write its long text in help/settings.json (or a topic's `replaces`)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import help_sources  # noqa: E402
from rulztrainer.app import helproutes, schema  # noqa: E402

STRICT_DEFAULT = True  # coverage is enforced (phase 7 shipped the full content); RULZ_HELP_STRICT=1 does the same
STRICT = os.environ.get("RULZ_HELP_STRICT") == "1" or STRICT_DEFAULT
HELP = APP / "rulztrainer" / "app" / "help"

# ---------------------------------------------------------------- the checks (used on real and example data)

def norm(text: str) -> str:
    """Text as the loss test compares it: white space collapsed, emphasis marks and backticks gone, no space between a
    number and its unit."""
    text = text.replace(" ", " ").replace("**", "").replace("`", "")
    text = re.sub(r"\s+", " ", text)
    # Only a real unit is joined to its number: "5 GB" -> "5GB", but "ltx-2 split_files" or "mp4 with" stay apart.
    return re.sub(r"(\d)\s+(?=(?:GB|MB|KB|TB|GiB|MiB|ms|s|min|h|px|MP|fps|x|×|%|B|M|k|K|W)(?![\w]))", r"\1", text)


def found(item: str, text: str) -> bool:
    """Whether a loss item is in a (normalized) text as a whole: an item that starts or ends with a letter or digit must
    not be part of a longer word or number there ("5 GB" is not in "15 GB", "60 s" not in "60 steps", "5GB" not in
    "1.5GB")."""
    item = norm(item).strip()
    left = r"(?<![\w.])" if item[:1].isalnum() else ""
    right = r"(?![\w])" if item[-1:].isalnum() else ""
    return re.search(left + re.escape(item) + right, text) is not None


def heading_problems(content: helproutes.Content, sections: list[dict]) -> list[str]:
    titles = {s["title"] for s in sections}
    replaced = {r for t in content.topics.values() for r in t.replaces}
    return [f"classic heading {t!r} is in no topic's `replaces`" for t in sorted(titles - replaced)]


def unknown_replaces(content: helproutes.Content, sections: list[dict]) -> list[str]:
    titles = {s["title"] for s in sections}
    return [f"topics/{t.id}.md: replaces {r!r}, which is not a classic heading" for t in content.topics.values()
            for r in t.replaces if r not in titles]


def setting_problems(content: helproutes.Content, keys: list[str]) -> list[str]:
    out = []
    for key in keys:
        entry = content.settings.get(key)
        if entry is None or not entry["long"].strip():
            out.append(f"setting {key!r} has no long text in help/settings.json: add {{\"long\", \"topics\"}} for it")
        elif not entry["topics"]:
            out.append(f"setting {key!r} names no topic in help/settings.json")
        else:
            out += [f"setting {key!r}: topic {t!r} does not exist" for t in entry["topics"] if t not in content.topics]
    return out


def loss_problems(content: helproutes.Content, sections: list[dict]) -> list[str]:
    out = []
    for s in sections:
        topics = [t for t in content.topics.values() if s["title"] in t.replaces]
        if not topics:
            continue  # (heading_problems reports it)
        text = norm("\n".join(f"{t.title}\n{t.summary}\n{t.body}" for t in topics))
        dropped = {d["item"] for t in topics for d in t.dropped}
        for item in help_sources.loss_items(s["body"]):
            if item in dropped or found(item, text):
                continue
            out.append(f"{s['title']!r}: {item!r} is in no replacing topic ({', '.join(t.id for t in topics)}) and "
                       "not in their `dropped`")
    return out


def coverage(content: helproutes.Content, sections: list[dict], keys: list[str]) -> list[str]:
    return heading_problems(content, sections) + setting_problems(content, keys) + loss_problems(content, sections)


def report(problems: list[str], what: str) -> None:
    """Fail (strict) or skip (still being written) with the problems' count and the first ones."""
    if not problems:
        return
    head = "\n".join(problems[:25])
    text = f"{what}: {len(problems)} problem(s)\n{head}" + ("\n..." if len(problems) > 25 else "")
    if STRICT:
        pytest.fail(text)
    pytest.skip(f"the help content is not finished yet (RULZ_HELP_STRICT=1 makes this fail). {text}")


# ---------------------------------------------------------------- the real content

@pytest.fixture(scope="module")
def real():
    return helproutes.load(HELP)


@pytest.fixture(scope="module")
def sections():
    return help_sources.classic_sections()


@pytest.fixture(scope="module")
def schema_keys():
    return [e["key"] for e in schema.load_entries()]


def test_the_classic_manual_has_its_headings(sections):
    """49 headings today (48 ## and the FIBO edit-training ###); the coverage below follows whatever is there."""
    assert len(sections) >= 49
    assert "FIBO 2.0 (Bria) / Edit training (since 4.22.0)" in {s["title"] for s in sections}
    assert len({s["title"] for s in sections}) == len(sections)


def test_the_real_content_is_well_formed(real, sections, schema_keys):
    """Strict now: a topic file that does not parse, a link to nowhere, HTML, an image, another address, token-like
    text, a setting that is not in the schema, or a `replaces` that names no classic heading."""
    assert real.topics, "help/topics/ has no topic"
    problems = real.problems(set(schema_keys)) + unknown_replaces(real, sections)
    assert not problems, "\n".join(problems)


def test_no_help_file_holds_token_like_text():
    """Read raw (not parsed), so a file the loader refuses is scanned too."""
    for f in HELP.rglob("*"):
        if f.is_file():
            assert not helproutes.token_like(f.read_text(encoding="utf-8")), f


def test_every_classic_heading_is_replaced(real, sections):
    report(heading_problems(real, sections), "classic headings")


def test_every_setting_has_a_long_text(real, schema_keys):
    report(setting_problems(real, schema_keys), "settings")


def test_loss_nothing_of_a_replaced_section_is_lost(real, sections):
    report(loss_problems(real, sections), "loss test")


def test_the_token_rule_passes_the_classic_texts(sections):
    """The token check must not refuse what the classic manual and the schema's hints really say."""
    text, _ = help_sources.help_text()
    assert helproutes.token_like(text) == []
    for e in schema.load_entries():
        assert helproutes.token_like(e["label"] + " " + e["hint"]) == [], e["key"]


def test_help_files_ship_with_the_release():
    """The Trainer ships as source: the release is apps/RulzTrainer of the app/rulz-trainer branch (git subtree split,
    .github/workflows/app-branches.yml), downloaded by the launcher as GitHub's zipball (git archive). So every file
    under help/ must be one git keeps (not ignored) and git archive keeps (no export-ignore), like settings_schema.json
    beside it. (The app runs from its folder; pyproject.toml's package data is not what ships it.)"""
    git = shutil.which("git")
    if git is None or subprocess.run([git, "-C", str(APP), "rev-parse"], capture_output=True).returncode != 0:
        pytest.skip("no git checkout here")
    files = [p for p in HELP.rglob("*") if p.is_file()] + [APP / "rulztrainer" / "app" / "settings_schema.json"]
    assert any(p.suffix == ".md" for p in files) and (HELP / "settings.json") in files
    rel = [str(p.relative_to(APP)).replace("\\", "/") for p in files]
    ignored = subprocess.run([git, "-C", str(APP), "check-ignore", "--no-index", *rel], capture_output=True, text=True)
    assert ignored.stdout.strip() == "", f"ignored by git: {ignored.stdout}"
    attrs = subprocess.run([git, "-C", str(APP), "check-attr", "export-ignore", "--", *rel], capture_output=True,
                           text=True).stdout
    assert all(line.endswith(": unspecified") for line in attrs.strip().splitlines()), attrs
    tracked = set(subprocess.run([git, "-C", str(APP), "ls-files", "--", "rulztrainer/app/help"], capture_output=True,
                                 text=True).stdout.split("\n")) - {""}
    untracked = sorted(set(rel) - tracked - {"rulztrainer/app/settings_schema.json"})
    assert not untracked, ("not tracked by git, so not in the release (commit them with the change): "
                           + ", ".join(untracked[:10]) + (" ..." if len(untracked) > 10 else ""))


# ---------------------------------------------------------------- example data: the checks themselves

EXAMPLE_SECTIONS = [
    {"title": "Block swap", "body": "Keeps `block_swap` blocks in RAM; about 15 GB less, 20% slower. See "
                                    "https://cloud.vast.ai/manage-keys/ for keys."},
    {"title": "Compile", "body": "Turns on `torch.compile` (a few minutes at the start)."},
]
EXAMPLE_KEYS = ["block_swap", "compile"]


def topic_text(tid="block-swap", replaces=("Block swap",), body=None, dropped=(), settings=("block_swap",),
               group="Train", summary="Frozen blocks stream from RAM."):
    body = body if body is not None else (
        "Keeps `block_swap` blocks in RAM: about 15 GB less GPU memory, 20 % slower. The key page is "
        "[vast.ai keys](https://cloud.vast.ai/manage-keys/); see [Compile](topic:compile) and "
        "[the setting](setting:block_swap).")
    meta = {"id": tid, "title": tid.replace("-", " ").title(), "group": group, "families": "all",
            "settings": list(settings), "replaces": list(replaces), "dropped": [dict(d) for d in dropped],
            "summary": summary}
    return "---\n" + json.dumps(meta, indent=1) + "\n---\n" + body + "\n"


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "help"
    (root / "topics").mkdir(parents=True)
    (root / "topics" / "block-swap.md").write_text(topic_text(), encoding="utf-8")
    (root / "topics" / "compile.md").write_text(topic_text(
        "compile", ("Compile",), "`torch.compile` takes a few minutes at the start.", settings=("compile",)),
        encoding="utf-8")
    (root / "settings.json").write_text(json.dumps({
        "block_swap": {"long": "Blocks kept in RAM. [More](topic:block-swap)", "topics": ["block-swap"]},
        "compile": {"long": "Compiles the model.", "topics": ["compile"]}}), encoding="utf-8")
    return root


def test_example_content_passes_every_check(example):
    c = helproutes.load(example)
    assert c.errors == [] and set(c.topics) == {"block-swap", "compile"}
    assert c.problems(set(EXAMPLE_KEYS)) == []
    assert coverage(c, EXAMPLE_SECTIONS, EXAMPLE_KEYS) == []


def test_example_coverage_finds_a_missing_heading_and_setting(example):
    (example / "topics" / "compile.md").unlink()
    (example / "settings.json").write_text(json.dumps({"block_swap": {"long": "x", "topics": ["block-swap"]}}),
                                           encoding="utf-8")
    c = helproutes.load(example)
    problems = coverage(c, EXAMPLE_SECTIONS, EXAMPLE_KEYS)
    assert any("'Compile' is in no topic" in p for p in problems)
    assert any("'compile' has no long text" in p and "add" in p for p in problems)
    assert any("link to unknown topic 'topic:compile'" in p for p in c.problems(set(EXAMPLE_KEYS)))


def test_example_loss_test_catches_a_lost_item_and_honours_dropped(example):
    lossy = topic_text(body="Keeps `block_swap` blocks in RAM: about 15 GB less GPU memory.")
    (example / "topics" / "block-swap.md").write_text(lossy, encoding="utf-8")
    lost = loss_problems(helproutes.load(example), EXAMPLE_SECTIONS)
    assert {re.search(r": '(.+?)' is in no", p).group(1) for p in lost} == {"20%", "https://cloud.vast.ai/manage-keys/"}
    kept = topic_text(body="Keeps `block_swap` blocks in RAM: about 15 GB less GPU memory.",
                      dropped=[{"item": "20%", "reason": "measured once only"},
                               {"item": "https://cloud.vast.ai/manage-keys/", "reason": "on the vast.ai topic"}])
    (example / "topics" / "block-swap.md").write_text(kept, encoding="utf-8")
    assert loss_problems(helproutes.load(example), EXAMPLE_SECTIONS) == []


def test_example_comparisons_in_prose_are_not_html(example):
    body = "The rank must stay < min(in, out), and 2 > 1."
    (example / "topics" / "compile.md").write_text(topic_text("compile", ("Compile",), body, settings=("compile",)),
                                                   encoding="utf-8")
    assert helproutes.load(example).problems(set(EXAMPLE_KEYS)) == []


def test_the_classic_texts_pass_the_markdown_rules(sections, schema_keys):
    """What writers copy from: the classic sections pass the restricted Markdown, and every schema key is a key
    settings.json can hold (one bad key would make the loader drop the whole file)."""
    for s in sections:
        assert helproutes.markdown_problems(s["body"], s["title"]) == []
    assert all(helproutes.SETTING_KEY.match(k) for k in schema_keys)


@pytest.mark.parametrize("body,needle", [
    ("Some <b>bold</b> text.", "HTML"),
    ("A picture ![x](topic:compile).", "images"),
    ("See [here](https://example.com/x).", "not topic:"),
    ("Bare https://example.com/page here.", "not one of the allowed"),
    ("A key hf_" + "aB3dE5gH7jK9mN1pQ3sT" + " here.", "token-like"),
    ("[x](topic:nowhere)", "unknown topic"),
    ("[x](setting:no_such_key)", "unknown setting"),
])
def test_example_markdown_rules(example, body, needle):
    (example / "topics" / "compile.md").write_text(topic_text("compile", ("Compile",), body, settings=("compile",)),
                                                   encoding="utf-8")
    c = helproutes.load(example)
    problems = c.problems(set(EXAMPLE_KEYS))
    assert any(needle in p for p in problems), problems


def test_example_loss_test_matches_whole_items_only(example):
    """A number inside a longer one, or a unit that is the start of a longer word, does not count."""
    near = topic_text(body="Keeps `block_swap` blocks in RAM: about 115 GB less GPU memory, 20 % slower. See "
                           "[keys](https://cloud.vast.ai/manage-keys/).")
    (example / "topics" / "block-swap.md").write_text(near, encoding="utf-8")
    lost = loss_problems(helproutes.load(example), EXAMPLE_SECTIONS)
    assert len(lost) == 1 and "'15 GB'" in lost[0]
    assert found("60 s", norm("after 60 s")) and not found("60 s", norm("after 60 steps"))
    assert not found("5 GB", norm("1.5 GB")) and found("`control/`", norm("a control/ folder"))


def test_example_placeholders_in_code_are_not_html(example):
    body = "Files are named `edit_<stem>_step<step>.png`.\n\n```\npython -m x --tag <tag>\n```"
    (example / "topics" / "compile.md").write_text(topic_text("compile", ("Compile",), body, settings=("compile",)),
                                                   encoding="utf-8")
    assert helproutes.load(example).problems(set(EXAMPLE_KEYS)) == []


@pytest.mark.parametrize("change,needle", [
    (lambda t: t.replace('"group": "Train"', '"group": "Elsewhere"'), "group"),
    (lambda t: t.replace('"summary"', '"summery"'), "front matter missing"),
    (lambda t: t.replace("---\n", "", 1), "does not start"),
    (lambda t: t.replace('"id": "compile"', '"id": "other"'), "<id>.md"),
    (lambda t: t.replace('"dropped": []', '"dropped": [{"item": "x"}]'), "dropped"),
    (lambda t: t.replace('"id": "compile"', '"id": "../x"'), "id"),
])
def test_example_malformed_topics_are_left_out_with_a_reason(example, change, needle):
    f = example / "topics" / "compile.md"
    f.write_text(change(topic_text("compile", ("Compile",), "Text.", settings=("compile",))), encoding="utf-8")
    c = helproutes.load(example)
    assert "compile" not in c.topics
    assert any(needle in e for e in c.errors), c.errors


def test_example_index_has_words_and_nothing_token_like(example):
    idx = helproutes.load(example).index()
    t = next(x for x in idx["topics"] if x["id"] == "block-swap")
    assert "ram" in t["words"].split() and t["summary"] and t["group"] == "Train"
    assert not any(helproutes.token_like(x["words"]) for x in idx["topics"])


def test_the_pack_builder_never_clears_a_folder_it_did_not_make(tmp_path):
    """scripts/help_sources.py: a non-empty folder without its marker is refused untouched; with the marker only its
    own .md packs go."""
    mine = tmp_path / "user"
    mine.mkdir()
    (mine / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(help_sources.OutRefused):
        help_sources.prepare(mine)
    assert [p.name for p in mine.iterdir()] == ["notes.txt"]
    out = tmp_path / "packs"
    help_sources.prepare(out)
    (out / "sections" / "01-x.md").write_text("pack", encoding="utf-8")
    (out / "settings" / "training").mkdir()
    (out / "settings" / "training" / "rank.md").write_text("pack", encoding="utf-8")
    (out / "settings" / "training" / "writer-notes.txt").write_text("keep", encoding="utf-8")
    (out / "index.md").write_text("pack", encoding="utf-8")
    help_sources.prepare(out)
    assert not (out / "sections" / "01-x.md").exists() and not (out / "index.md").exists()
    assert not (out / "settings" / "training" / "rank.md").exists()
    assert (out / "settings" / "training" / "writer-notes.txt").read_text(encoding="utf-8") == "keep"
    assert (out / help_sources.MARKER).is_file()
