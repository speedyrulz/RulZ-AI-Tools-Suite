import json

import numpy as np
import pytest
import soundfile as sf

from rulzmusic.train import read_sidecars
from rulzmusic.webui import dataset


def wav(path, seconds=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros((int(8000 * seconds), 1), dtype="float32"), 8000)
    return path


@pytest.fixture
def ds(tmp_path):
    root = tmp_path / "ds"
    wav(root / "a.wav", 60)
    wav(root / "sub" / "b.wav", 30)
    wav(root / ".hidden" / "c.wav")
    wav(root / ".x.wav")
    (root / "a.caption.txt").write_text("warm pad", encoding="utf-8")
    (root / "a.lyrics.txt").write_text("la\nla", encoding="utf-8")
    (root / "sub" / "b.json").write_text(json.dumps({"caption": "bells", "bpm": 120, "keyscale": "C major"}))
    return root


def test_songs_summary_skip_hidden_and_read_sidecars(ds):
    rows = dataset.load_songs(ds)
    assert [r["rel"] for r in rows] == ["a.wav", "sub/b.wav"]
    s = dataset.summarize(rows)
    assert s["songs"] == 2 and s["minutes"] == pytest.approx(1.5, abs=0.01)
    assert s["with_lyrics"] == 1 and s["with_captions"] == 2
    assert rows[1]["bpm"] == 120 and rows[1]["keyscale"] == "C major"


def test_cache_estimate_and_formatting():
    assert dataset.estimate_cache_bytes(10, 5) == int((16 + 15) * 1024 * 1024)
    assert dataset.human_bytes(31 * 1024 * 1024) == "31.0 MB"
    assert dataset.fmt_clock(75.4) == "1:15"


def test_save_writes_utf8_lf_no_bom_and_trainer_reads_it_back(ds):
    audio = ds / "sub" / "b.wav"
    written = dataset.save_sidecars(audio, ds, "caf\u00e9 beat\r\nsecond line\r\n", "[verse]\r\nl\u00e4\r\n\r\n")
    assert {p.name for p in written} == {"b.caption.txt", "b.lyrics.txt"}
    raw = (ds / "sub" / "b.caption.txt").read_bytes()
    assert raw == "caf\u00e9 beat\nsecond line\n".encode("utf-8") and not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert (ds / "sub" / "b.lyrics.txt").read_bytes() == "[verse]\nl\u00e4\n".encode("utf-8")
    side = read_sidecars(audio)
    assert side["caption"] == "caf\u00e9 beat\nsecond line" and side["lyrics"] == "[verse]\nl\u00e4"
    assert side["bpm"] == 120  # the JSON sidecar is untouched
    assert json.loads((ds / "sub" / "b.json").read_text())["caption"] == "bells"


def test_save_only_writes_what_changed_and_never_creates_empty_files(ds):
    audio = ds / "a.wav"
    before = (ds / "a.caption.txt").stat().st_mtime_ns
    assert dataset.save_sidecars(audio, ds, "warm pad\r\n", "la\r\nla") == []  # same text, CRLF input
    assert (ds / "a.caption.txt").stat().st_mtime_ns == before
    assert dataset.save_sidecars(ds / "sub" / "b.wav", ds, "", "") == []
    assert not (ds / "sub" / "b.lyrics.txt").exists() and not (ds / "sub" / "b.caption.txt").exists()
    assert [p.name for p in dataset.save_sidecars(audio, ds, "warm pad", "")] == ["a.lyrics.txt"]
    assert read_sidecars(audio)["lyrics"] == ""  # an empty lyrics file wins


def test_save_replaces_a_crlf_file_with_lf(ds):
    (ds / "a.caption.txt").write_bytes(b"old\r\ntext\r\n")
    dataset.save_sidecars(ds / "a.wav", ds, "new\ntext", "la\nla")
    assert (ds / "a.caption.txt").read_bytes() == b"new\ntext\n"


def test_save_refuses_files_outside_the_dataset_or_not_audio(ds, tmp_path):
    outside = wav(tmp_path / "other" / "o.wav")
    with pytest.raises(ValueError):
        dataset.save_sidecars(outside, ds, "x", "y")
    with pytest.raises(ValueError):
        dataset.save_sidecars(ds / ".." / "other" / "o.wav", ds, "x", "y")
    (ds / "n.txt").write_text("x")
    with pytest.raises(FileNotFoundError):
        dataset.save_sidecars(ds / "n.txt", ds, "x", "y")
    assert not (tmp_path / "other" / "o.caption.txt").exists()


def test_nothing_is_written_by_loading(ds):
    before = sorted(p.name for p in ds.rglob("*"))
    dataset.load_songs(ds)
    assert sorted(p.name for p in ds.rglob("*")) == before


def test_rights_round_trip_keeps_other_keys(ds):
    assert dataset.read_rights(ds) == {"source": "unknown", "note": ""}
    (ds / dataset.RIGHTS_FILE).write_text(json.dumps({"keep": 1}))
    dataset.save_rights(ds, "licensed", " CC-BY 4.0 ")
    assert dataset.read_rights(ds) == {"source": "licensed", "note": "CC-BY 4.0"}
    assert json.loads((ds / dataset.RIGHTS_FILE).read_text())["keep"] == 1
    with pytest.raises(ValueError):
        dataset.save_rights(ds, "stolen", "")
    (ds / dataset.RIGHTS_FILE).write_text("{broken")
    assert dataset.read_rights(ds)["source"] == "unknown"
    with pytest.raises(ValueError, match="not valid JSON"):  # refused, never replaced
        dataset.save_rights(ds, "own", "")
    assert (ds / dataset.RIGHTS_FILE).read_text() == "{broken"
    (ds / dataset.RIGHTS_FILE).unlink()
    dataset.save_rights(ds, "own", "")
    assert dataset.read_rights(ds)["source"] == "own"


def test_folder_title():
    assert dataset.folder_title("D:/music/My Style/") == "My-Style"
    assert dataset.folder_title("D:/") == "my-style"
