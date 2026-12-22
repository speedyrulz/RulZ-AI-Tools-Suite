"""Test LoRAs on an instance: a job trained twice there is the newest run's (its files are the ones in the job folder)."""
import json

from test_test_routes import draft_of, isolated_home, start, webui, world  # noqa: F401 (fixtures)

NEW = "vast-4242-vast-run-20261129-180000"


def test_a_job_run_twice_on_an_instance_is_tested_as_the_newest_run(world, monkeypatch):
    hist = world.root / "history"
    rec = json.loads((hist / f"{NEW}.json").read_text(encoding="utf-8"))
    old = {**rec, "id": "vast-4242-vast-run-20261101-000000", "started": rec["started"] - 86400}
    (hist / f"{old['id']}.json").write_text(json.dumps(old), encoding="utf-8")
    sent = []

    def start_remote(remote_of, iid, spec, *a, **k):
        sent.append(spec)
        return {"started": False, "test_id": None, "message": "not sent"}

    monkeypatch.setattr(webui, "lt_start_remote", start_remote)
    r = start(world, draft_of(world, keys=["job:vast-run::vast-run.safetensors"], target="4242"))
    assert sent, r.text
    assert [c["run_id"] for c in sent[0]["contestants"]] == [NEW]
