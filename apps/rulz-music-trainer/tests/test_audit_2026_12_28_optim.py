"""Optimization audit of 28 December 2026: code nothing used is gone."""


def test_unused_code_is_gone():
    from rulzmusic import prep
    from rulzmusic.core.stage import Family, Stage
    from rulzmusic.core.window import Window
    from rulzmusic.families import FAMILIES, get_family
    from rulzmusic.webui import prep as webprep

    assert not hasattr(Family, "license_note") and not hasattr(Stage, "probe")
    assert not any(hasattr(get_family(name), "license_note") for name in FAMILIES)
    assert not hasattr(Window, "to_seconds") and not hasattr(Window, "from_seconds")
    assert not hasattr(prep, "TRANSCRIBERS")
    assert not hasattr(webprep, "progress_text") and not hasattr(webprep, "STATE_WORDS")
