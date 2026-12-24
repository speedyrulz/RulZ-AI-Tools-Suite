"""Fixes of the third audit (2026-12) in the WebUI's pages and its start. Each test fails on the code before its fix."""
import json
import socket

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_audit2_webui import count, labels, one  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402,F401  (pytest fixtures)

from rulzmusic.webui import app as webapp  # noqa: E402
from rulzmusic.webui import runconfig as rc  # noqa: E402


@pytest.mark.anyio
@pytest.mark.parametrize("meta", [{"bpm": float("nan")}, {"bpm": float("inf")}, {"caption": ["rock", "fast"], "keyscale": 5}])
async def test_an_odd_song_file_does_not_cut_off_the_song_list(env, meta):  # noqa: F811
    ds = env["ds"]
    (ds / "zz.wav").write_bytes((ds / "song.wav").read_bytes())
    (ds / "song.caption.txt").unlink()
    (ds / "song.json").write_text(json.dumps(meta), encoding="utf-8")
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        assert await wait_until(lambda: "zz.wav" in labels(user) and "song.wav" in labels(user))
        [search] = [e for e in user.find(kind=ui.input).elements if "Filter" in str(e._props)]
        search.set_value("zz")
        assert await wait_until(lambda: "song.wav" not in labels(user) and "zz.wav" in labels(user))


@pytest.mark.anyio
async def test_cancelling_stable_audios_licence_in_the_wizard_keeps_yue2s(env):  # noqa: F811
    st = env["state"]
    st.form.update(dataset=str(env["ds"]))
    async with simulate() as user:
        await user.open("/train")
        one(user, "family").set_value("yue2")
        assert await wait_until(lambda: count(user, marker="yue2-accept"))
        user.find(marker="yue2-accept").click()
        assert await wait_until(lambda: st.form["family"] == "yue2" and st.form["license_accepted"] is True)
        await user.open("/wizard")
        one(user, "wizard-family").set_value("stableaudio3")
        assert await wait_until(lambda: count(user, marker="sa3-license-cancel"))
        user.find(marker="sa3-license-cancel").click()
        assert await wait_until(lambda: not count(user, marker="sa3-license-cancel"))
        assert st.form["family"] == "yue2" and st.form["license_accepted"] is True


def test_a_negative_seed_is_refused_on_the_train_page(tmp_path):
    form = {**rc.form_defaults(), "dataset": str(tmp_path), "seed": -1}
    assert any("seed must be 0 or above" in e for e in rc.validate(form)[0])
    assert not any("seed must be" in e for e in rc.validate({**form, "seed": 0})[0])


# ---------------------------------------------------------------- the start

@pytest.mark.parametrize("port", ["0", "70000", "-1"])
def test_a_port_that_does_not_exist_is_refused(port, capsys):
    with pytest.raises(SystemExit):
        webapp.main([f"--port={port}"])
    assert "between 1 and 65535" in capsys.readouterr().err


@pytest.mark.parametrize("host", ["nosuch.invalid", "192.0.2.1"])
def test_a_host_that_is_not_this_computer_is_not_called_a_busy_port(host, capsys):
    with pytest.raises(SystemExit):
        webapp.main(["--host", host, "--port", "7999"])
    err = capsys.readouterr().err
    assert host in err and "busy" not in err


def test_a_busy_port_is_still_called_busy(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(SystemExit):
            webapp.main(["--port", str(s.getsockname()[1])])
    assert "busy" in capsys.readouterr().err


def test_an_ipv6_address_is_asked_as_one():
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
            port = s.getsockname()[1]
    except OSError:
        pytest.skip("this computer has no IPv6")
    assert webapp._port_free("::1", port)


@pytest.mark.anyio
async def test_the_readme_page_has_its_pictures_and_section_links(env):  # noqa: F811
    import re

    async with simulate() as user:
        await user.open("/readme")
        html = "".join(str(e._props) for e in user.find(kind=ui.markdown).elements)
        links, ids = set(re.findall(r'href="#([^"]+)"', html)), set(re.findall(r'<h\d id="([^"]+)"', html))
        assert links and links <= ids, links - ids
        pictures = set(re.findall(r'src="(docs/[^"]+)"', html))
        assert pictures
        for src in pictures:
            assert (await user.http_client.get("/" + src)).status_code == 200


def test_every_address_of_a_name_must_be_free(monkeypatch):
    with socket.socket() as busy, socket.socket() as other:
        for s in (busy, other):
            s.bind(("127.0.0.1", 0))
        busy.listen()
        taken, free = busy.getsockname(), other.getsockname()
        other.close()
        entry = (socket.AF_INET, socket.SOCK_STREAM, 0, "")
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(*entry, free), (*entry, taken)])
        assert not webapp._port_free("localhost", taken[1])
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(*entry, ("192.0.2.1", free[1])), (*entry, free)])
        assert webapp._port_free("localhost", free[1])  # one address is not this computer's: the other one serves


def test_an_empty_host_listens_everywhere():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert webapp._port_free("", port)


def test_a_number_too_large_for_a_float_does_not_hide_the_runs(tmp_path):
    from rulzmusic.webui import jobs, monitor_page

    for name, text in (("good", '{"state": "done", "step": 5}'), ("odd", '{"state": "done", "step": 1' + "0" * 400 + "}"),
                       ("late", '{"state": "done", "updated": 1e300}')):
        (tmp_path / name).mkdir()
        (tmp_path / name / "status.json").write_text(text, encoding="utf-8")
    runs = {r["name"]: r for r in jobs.list_runs(tmp_path)}
    assert set(runs) == {"good", "odd", "late"} and runs["good"]["step"] == 5 and runs["odd"]["step"] == 0
    assert monitor_page.fmt_when(runs["late"]["updated"]) == ""
