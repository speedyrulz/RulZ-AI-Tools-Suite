"""Numbers a request may hold that int() or float() refuses are answered with a sentence, never a 500: a whole number
no float holds, and a superscript digit ("²".isdigit() is True, int("²") fails)."""
from test_app_runs_api import get, post, world  # noqa: F401 (world: the fixture)

from rulztrainer.app import testroutes

HUGE = 10 ** 400


def test_an_ema_width_no_float_holds_is_refused(world):  # noqa: F811
    rid = world.info["runs"]["finished"]["id"]
    r = post(world, f"/runs/{rid}/ema", {"confirm": True, "sigma": HUGE})
    assert r.status_code == 400, r.text


def test_an_intruder_setting_no_float_holds_is_refused(tmp_path, monkeypatch):
    import test_intruder_routes as I

    w = I.make_world(tmp_path, monkeypatch)
    r = I.post(w, "/intruders", I.body("run:x::x.safetensors", lambdas=HUGE))
    assert r.status_code == 400 and r.json()["message"] == "lambdas: the field's text.", r.text


def test_a_superscript_step_in_the_test_loras_link_is_left_out(world):  # noqa: F811
    rid = world.info["runs"]["finished"]["id"]
    r = get(world, f"/tests/options?runs={rid}&steps={rid}:%C2%B2")
    assert r.status_code == 200, r.text
    assert testroutes.step_of("\u00b2") is None and testroutes.step_of("000500") == 500


def test_a_step_of_thousands_of_digits_in_the_test_loras_link_is_left_out(world):  # noqa: F811
    rid = world.info["runs"]["finished"]["id"]
    r = get(world, f"/tests/options?runs={rid}&steps={rid}:{'9' * 5000}")
    assert r.status_code == 200, r.text
