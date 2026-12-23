"""Text no answer could hold (half of an emoji), and a path no disk can hold, are refused, not a 500 now or later."""
import json

from fastapi.testclient import TestClient
from test_app_runs_api import BASE, HERE, get, isolated_home, post, rows, world  # noqa: F401 (fixtures)

HALF = chr(0xD83D)  # (the first half of an emoji, as a browser cuts one)


def send(world, method, path, body):
    client = TestClient(world.client.app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    return client.request(method, "/api/v1" + path, content=json.dumps(body),
                          headers={**world.token, "content-type": "application/json"})


def test_a_label_with_half_an_emoji_does_not_break_the_run_list(world):
    rid = world.info["runs"]["finished"]["id"]
    r = send(world, "PATCH", f"/runs/{rid}", {"label": "My run " + HALF})
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    assert rid in rows(world)
    assert send(world, "PATCH", f"/runs/{rid}", {"label": "My run \U0001F600"}).status_code == 200
    assert rows(world)[rid]["label"] == "My run \U0001F600"


def test_other_bodies_with_half_an_emoji_are_refused(world):
    for path, body in (("/suggested-prompts", {"trigger": HALF}), ("/runs/remove", {"ids": [HALF]}),
                       ("/compare/score-folders/check", {"folders": [{"path": "/" + HALF}]}),
                       ("/draft/reset", {HALF: 1})):
        assert send(world, "POST", path, body).status_code == 400, path
