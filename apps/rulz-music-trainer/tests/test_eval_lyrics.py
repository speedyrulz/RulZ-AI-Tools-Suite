"""tools/eval_lyrics.py: normalisation, word and character error rate, pooling, folder scan. No models."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import conftest  # noqa: F401  (sets up sys.path and hides the GPU)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_lyrics as ev  # noqa: E402


def test_normalize():
    assert ev.normalize("[Verse 1]\nDon't STOP, believin'!\n\n[Chorus]\nHold on... (hold on)") == \
        "dont stop believin hold on hold on"
    assert ev.normalize("Café — NAÏVE  résumé") == "café naïve résumé"  # accents kept, case folded
    assert ev.normalize("Don’t") == "dont"  # typographic apostrophe too
    assert ev.normalize("ＡＢＣ １２３") == "abc 123"  # full-width forms
    assert ev.normalize("[Instrumental]") == "" and ev.normalize("") == "" and ev.normalize(None) == ""
    assert ev.normalize("a-b/c_d") == "a b c d"


def test_words_split_cjk_characters():
    assert ev.words("hello 你好世界") == ["hello", "你", "好", "世", "界"]
    assert ev.words("こんにちは") == list("こんにちは")
    assert ev.words("[Chorus] la la") == ["la", "la"]


def test_edit_distance():
    assert ev.edit_distance([], []) == 0
    assert ev.edit_distance(list("abc"), []) == 3 and ev.edit_distance([], list("ab")) == 2
    assert ev.edit_distance(list("kitten"), list("sitting")) == 3
    assert ev.edit_distance("the cat sat".split(), "the cat sat".split()) == 0
    assert ev.edit_distance("the cat sat".split(), "the bat sat down".split()) == 2


def test_score_known_values():
    s = ev.score("the quick brown fox", "the quick brown dog")
    assert s["word_edits"] == 1 and s["ref_words"] == 4 and s["wer"] == 0.25
    assert s["char_edits"] == 2 and s["ref_chars"] == len("the quick brown fox") and \
        s["cer"] == pytest.approx(2 / 19)
    full = ev.score("a b c d", "")
    assert full["wer"] == 1.0 and full["word_edits"] == 4
    over = ev.score("a b", "a b c d")  # insertions can push the rate above 1
    assert over["wer"] == 1.0
    assert ev.score("a b", "a b c d e")["wer"] == 1.5


def test_score_ignores_case_punctuation_and_section_tags():
    s = ev.score("[Verse 1]\nHello, world!\n[Chorus]\nLa la", "hello world\nla la")
    assert s["wer"] == 0.0 and s["cer"] == 0.0


def test_empty_reference():
    assert ev.score("[Instrumental]", "[Instrumental]")["wer"] == 0.0
    s = ev.score("", "invented words")
    assert s["wer"] == 1.0 and s["ref_words"] == 0 and s["word_edits"] == 2


def test_overall_pools_edits_over_reference_words():
    short = ev.score("a b", "x y")  # 100 %
    long = ev.score(" ".join("w%d" % i for i in range(98)), " ".join("w%d" % i for i in range(98)))  # 0 %
    total = ev.overall([short, long])
    assert total["wer"] == pytest.approx(2 / 100)  # not the mean of 1.0 and 0.0
    assert total["songs"] == 2 and total["ref_words"] == 100
    assert ev.overall([])["wer"] == 0.0


def make_folder(tmp_path):
    folder = tmp_path / "songs"
    (folder / "sub").mkdir(parents=True)
    for name, ref in (("one.wav", "the quick brown fox"), ("sub/two.mp3", "[Verse]\nla la la"), ("v2.final.flac", "x y")):
        audio = folder / name
        audio.write_bytes(b"x")
        audio.with_name(audio.with_suffix("").name + ".ref.txt").write_text(ref, encoding="utf-8")
    (folder / "no_reference.wav").write_bytes(b"x")  # skipped
    (folder / "stray.ref.txt").write_text("orphan", encoding="utf-8")  # a reference with no audio: ignored
    return folder


def test_find_pairs(tmp_path):
    folder = make_folder(tmp_path)
    assert [a.relative_to(folder).as_posix() for a, _ in ev.find_pairs(folder)] == ["one.wav", "sub/two.mp3",
                                                                                    "v2.final.flac"]
    assert all(r.name.endswith(".ref.txt") for _, r in ev.find_pairs(folder))
    with pytest.raises(FileNotFoundError):
        ev.find_pairs(tmp_path / "nope")


def test_evaluate_with_a_fake_transcriber_and_table(tmp_path, capsys):
    folder = make_folder(tmp_path)
    answers = {"one.wav": "the quick brown dog", "two.mp3": "la la la", "v2.final.flac": ""}
    result = ev.evaluate(folder, lambda path: answers[path.name])
    by_name = {s["name"]: s for s in result["songs"]}
    assert by_name["one.wav"]["wer"] == 0.25 and by_name["sub/two.mp3"]["wer"] == 0.0
    assert by_name["v2.final.flac"]["wer"] == 1.0 and by_name["one.wav"]["hypothesis"] == "the quick brown dog"
    assert result["overall"]["ref_words"] == 9 and result["overall"]["word_edits"] == 3
    assert result["overall"]["wer"] == pytest.approx(3 / 9)
    text = ev.table(result)
    assert "overall" in text and "25.0%" in text and "sub/two.mp3" in text
    json.dumps(result)  # serialisable as it is
    with pytest.raises(ValueError, match="no audio file"):
        (tmp_path / "empty").mkdir()
        ev.evaluate(tmp_path / "empty", lambda p: "")


def test_read_reference_handles_bom_and_utf16(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfhello")
    (tmp_path / "b.txt").write_bytes("héllo".encode("utf-16"))
    assert ev.read_reference(tmp_path / "a.txt") == "hello" and ev.read_reference(tmp_path / "b.txt") == "héllo"


def test_main_writes_json_and_closes_the_model(tmp_path, monkeypatch, capsys):
    folder = make_folder(tmp_path)
    closed = []
    monkeypatch.setattr(ev, "make_transcriber", lambda kind, device, precision, cache: (
        lambda path: "la la la", lambda: closed.append(kind)))
    out = tmp_path / "result.json"
    assert ev.main([str(folder), "--transcriber", "whisper", "--device", "cpu", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["transcriber"] == "whisper" and len(data["songs"]) == 3 and closed == ["whisper"]
    assert "overall" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        ev.main([str(folder), "--transcriber", "bogus"])
