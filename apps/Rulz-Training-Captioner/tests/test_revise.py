"""Revise existing captions (2.6.0, after Fizgig's #466): the model is handed each image's caption, without the
prefix, suffix and trigger word, and asked to correct it against the image; an image without a caption is captioned
anew, the tick makes Caption All take captioned images too, and the vast.ai runner gets the same per-image prompt."""
import pytest

from captioner import backend
from captioner.config import DEFAULT_SETTINGS

# no_network (autouse) also clears the run records: the vast.ai run started below would otherwise make the next
# test's window ask about it in a box nobody can answer
from test_vast import FakeApi, FakeRemote, job_for, make_engine, no_network, results_for, start_engine  # noqa: E402,F401
from test_window import _image  # noqa: E402


@pytest.mark.parametrize("text, want", [
    ("ohwx, a woman in a red dress, film photo", "a woman in a red dress"),  # prefix and suffix off
    ("a woman in a red dress", "a woman in a red dress"),
    ("zwx, a woman", "a woman"),  # the trigger word at the start
    ("a woman, zwx", "a woman"),  # ... or the end
    ("ohwx, , film photo", ""),  # nothing left: captioned anew
    ("zwx", ""),
    ("", ""),
])
def test_the_caption_handed_over(text, want):
    assert backend.caption_to_revise(text, "ohwx, ", ", film photo", "zwx") == want


def _s(**kw):
    return dict(DEFAULT_SETTINGS, **kw)


def test_fill_for_image_adds_the_caption_to_the_user_message(tmp_path):
    p = _image(tmp_path / "a.png")
    s = _s(prefix="{trigger}, ", trigger="ohwx", revise_from={p: "ohwx, a {blue} vase"})
    system, user, s2 = backend.fill_for_image(p, "sys", "Describe {trigger}.", s)
    assert system == "sys" and user.startswith("Describe ohwx.\n\n")
    assert backend.REVISE_RULE.format(kind="picture", caption="a {blue} vase") in user  # its braces kept
    assert s2["prefix"] == "ohwx, "  # the job still writes the prefix in front of the reply


def test_no_caption_or_no_tick_changes_nothing(tmp_path):
    p, q = _image(tmp_path / "a.png"), _image(tmp_path / "b.png")
    assert backend.fill_for_image(p, "sys", "Describe.", _s(revise_from={q: "a vase"}))[1] == "Describe."
    assert backend.fill_for_image(p, "sys", "Describe.", _s())[1] == "Describe."


def test_an_empty_user_message_keeps_the_default_request(tmp_path):
    p = _image(tmp_path / "a.png")
    user = backend.fill_for_image(p, "", "", _s(revise_from={p: "a vase"}))[1]
    assert user.startswith("Describe this image.\n\n") and '"a vase"' in user


def test_caption_all_with_revise_takes_captioned_images_and_hands_their_captions_over(win, monkeypatch, tmp_path):
    a, b = _image(tmp_path / "a.png"), _image(tmp_path / "b.png")
    win.model.add_paths([a, b])
    win.model.items[0]["caption"] = "ohwx, a cat"
    got = []
    monkeypatch.setattr(win, "_start_local_job", lambda rows, paths, system, user, s, label: got.append((paths, s)))
    win.s.update(backend="managed")
    win.skip.setChecked(True)
    win.caption("all")
    assert got[-1][0] == [b]  # skip on, revise off: only the image without a caption
    assert "revise_from" not in got[-1][1]
    win.revise.setChecked(True)
    assert not win.skip.isEnabled()
    win.caption("all")
    paths, s = got[-1]
    assert sorted(paths) == sorted([a, b]) and s["revise_from"] == {a: "ohwx, a cat"}
    assert "revise_from" not in win.s  # the snapshot never reaches the saved settings
    win.model.items[1]["unreadable"] = True  # a caption file that couldn't be read is never revised over
    win.caption("all")
    assert got[-1][0] == [a]
    assert win.s["revise_existing"] is True


def test_the_vast_runner_gets_each_images_revise_prompt(tmp_path):
    paths = [_image(tmp_path / "a.png"), _image(tmp_path / "b.png")]
    remote = FakeRemote(results_for(["000000", "000001"]))
    e = make_engine(FakeApi(), remote)
    start_engine(e, dict(job_for(paths), system="sys", user="Describe.",
                         s=_s(revise_from={paths[0]: "a red vase"})))
    prompts = remote.manifest["prompts"]
    assert prompts["000000"][1].startswith("Describe.\n\n") and '"a red vase"' in prompts["000000"][1]
    assert prompts["000001"] == ["sys", "Describe."]
