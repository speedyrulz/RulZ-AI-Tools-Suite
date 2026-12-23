import json

import numpy as np
import soundfile as sf

from rulzmusic.prep import health


def tone(seconds=10.0, rate=48000, amp=0.5, channels=2, freq=440.0):
    t = np.arange(int(seconds * rate)) / rate
    left = amp * np.sin(2 * np.pi * freq * t)
    right = amp * np.sin(2 * np.pi * freq * 1.01 * t)
    wave = np.stack([left, right])[:channels].astype(np.float32)
    return wave


def codes(issues):
    return {i["code"] for i in issues}


def test_clean_song_has_no_audio_issues():
    issues, facts = health.check_wave(tone(), 48000)
    assert issues == []
    assert facts["seconds"] == 10.0 and facts["channels"] == 2


def test_clipping_needs_runs_not_single_peaks():
    w = tone(amp=2.0)
    w = np.clip(w, -1, 1)
    assert "clipping" in codes(health.check_wave(w, 48000)[0])
    w = tone(amp=0.5)
    w[:, ::1000] = 1.0  # single full-scale peaks
    assert "clipping" not in codes(health.check_wave(w, 48000)[0])


def test_quiet_low_rate_mono_short_long():
    assert "quiet" in codes(health.check_wave(tone(amp=0.05), 48000)[0])
    assert "low_rate" in codes(health.check_wave(tone(rate=22050), 22050)[0])
    mono = health.check_wave(tone(channels=1), 48000)[0]
    assert "fake_stereo" in codes(mono)
    same = tone()
    same[1] = same[0]
    assert "fake_stereo" in codes(health.check_wave(same, 48000)[0])
    short = health.check_wave(tone(seconds=2), 48000)[0]
    assert "too_short" in codes(short) and short[0]["severity"] == "error"
    assert "long" in codes(health.check_wave(tone(seconds=12, rate=8000), 8000, long_seconds=10)[0])
    assert "long" not in codes(health.check_wave(tone(seconds=12, rate=8000), 8000, long_seconds=0)[0])


def test_silence_at_edges_and_inside():
    w = tone(seconds=20)
    w[:, : 4 * 48000] = 0
    w[:, 10 * 48000: 16 * 48000] = 0
    issue = next(i for i in health.check_wave(w, 48000)[0] if i["code"] == "silence")
    assert "start" in issue["text"] and "middle" in issue["text"] and "end" not in issue["text"]
    silent = np.zeros((2, 48000 * 8), dtype=np.float32)
    issue = next(i for i in health.check_wave(silent, 48000)[0] if i["code"] == "silence")
    assert issue["severity"] == "error"


def test_folder_report_text_checks_and_cache(tmp_path, monkeypatch):
    root = tmp_path / "ds"
    root.mkdir()
    for name in ("a", "b", "c", "d"):
        sf.write(str(root / f"{name}.wav"), tone(seconds=6, rate=16000).T, 16000)
        (root / f"{name}.caption.txt").write_text("pop, synth, upbeat", encoding="utf-8")
    (root / "a.lyrics.txt").write_text("[Verse]\nhello there", encoding="utf-8")
    (root / "b.lyrics.txt").write_text("[verse]\nHello   there", encoding="utf-8")
    (root / "d.json").write_text("{not json", encoding="utf-8")
    sf.write(str(root / "broken.wav"), tone(seconds=6, rate=16000).T, 16000)
    (root / "broken.wav").write_bytes(b"RIFF0000WAVEjunk")
    (root / ".hidden.wav").write_bytes(b"")

    report = health.check_folder(root)
    assert set(report["songs"]) == {"a.wav", "b.wav", "c.wav", "d.wav", "broken.wav"}
    assert "unreadable" in codes(report["songs"]["broken.wav"]["issues"])
    assert report["songs"]["broken.wav"]["issues"][0]["severity"] == "error"
    assert "no_caption" in codes(report["songs"]["broken.wav"]["issues"])
    assert "no_lyrics" in codes(report["songs"]["c.wav"]["issues"])
    assert "bad_sidecar" in codes(report["songs"]["d.wav"]["issues"])
    assert "low_rate" in codes(report["songs"]["a.wav"]["issues"])
    assert codes(report["dataset"]) == {"shared_caption", "shared_lyrics"}
    assert report["decoded"] == 5 and report["counts"]["error"] >= 2
    stored = json.loads((root / health.HEALTH_FILE).read_text(encoding="utf-8"))
    assert stored["version"] == health.VERSION

    # A second check decodes nothing; a changed song is decoded again.
    calls = []
    real = health.decode
    monkeypatch.setattr(health, "decode", lambda p: calls.append(p) or real(p))
    again = health.check_folder(root)
    assert again["decoded"] == 0 and calls == []
    assert again["songs"]["a.wav"]["issues"] == report["songs"]["a.wav"]["issues"]
    sf.write(str(root / "c.wav"), tone(seconds=7, rate=48000).T, 48000)
    third = health.check_folder(root)
    assert third["decoded"] == 1 and "low_rate" not in codes(third["songs"]["c.wav"]["issues"])
    assert health.last_report_counts(root)["error"] >= 1
    sf.write(str(root / "e.wav"), tone(seconds=6).T, 48000)
    assert health.last_report_counts(root) is None  # a new song: the stored report is out of date
    assert "dataset:" in health.format_report(third)


def test_stop_does_not_store(tmp_path):
    root = tmp_path / "ds"
    root.mkdir()
    sf.write(str(root / "a.wav"), tone(seconds=6).T, 48000)
    report = health.check_folder(root, stop=lambda: True)
    assert report["stopped"] and report["checked"] == 0
    assert not (root / health.HEALTH_FILE).exists()


def test_cli_exit_code(tmp_path, capsys):
    root = tmp_path / "ds"
    root.mkdir()
    sf.write(str(root / "a.wav"), tone(seconds=6).T, 48000)
    (root / "a.caption.txt").write_text("x", encoding="utf-8")
    assert health.main([str(root)]) == 0
    assert "1 songs checked" in capsys.readouterr().out
    sf.write(str(root / "b.wav"), tone(seconds=1).T, 48000)
    assert health.main([str(root), "--json"]) == 1


# ---- the Dataset page's card and the wizard's line ---------------------------------------------------------------

def test_health_long_seconds_per_family():
    from rulzmusic.webui import dataset

    assert dataset.health_long_seconds({"family": "acestep15"}) == 240.0
    assert dataset.health_long_seconds({"family": "stableaudio3"}) == 0.0
    assert dataset.health_long_seconds(None) == 240.0


def test_wizard_health_note(tmp_path):
    from rulzmusic.webui import wizard_page

    root = tmp_path / "ds"
    root.mkdir()
    sf.write(str(root / "a.wav"), tone(seconds=6).T, 48000)
    assert "Not health-checked yet" in wizard_page.health_note(str(root))
    health.check_folder(root)
    assert wizard_page.health_note(str(root)) == "Health check: no problems found."
    sf.write(str(root / "b.wav"), tone(seconds=1).T, 48000)
    health.check_folder(root)
    assert "1 problem and" in wizard_page.health_note(str(root))
