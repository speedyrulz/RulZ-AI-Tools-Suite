"""Send to in the new UI (docs/send-to-contract.md): GET /api/v1/sendto, the inbox's Use as dataset and Dismiss, the
`send_studio` flag of a run's saved files and POST /api/v1/runs/{id}/send-to-studio, on the demo's fake runs
(scripts/demo_runs.py, a temporary folder) with a send folder of the test's own.

Checked: a page that is not on this PC sees no path and cannot act; the first answer counts (two tabs at once add the folder
once); the app's own refusal keeps the entry; nothing in the draft changes by itself; Send to RulZ Render runs the same copy as
Copy to ComfyUI and then names the run's own file and the name ComfyUI lists the copy by; what ComfyUI cannot load as saved is
refused before anything is copied. The launcher is never started: the send's `start` is a function of the test's, and
tests/conftest.py makes explorer.exe impossible to start. No GPU, no network."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402

from rulztrainer import rulz_sendto as rs  # noqa: E402
from rulztrainer import sendto  # noqa: E402
from rulztrainer.app import actions, api, live, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
FAR = ("192.168.1.5", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
NAME = "finished-elena_best.safetensors"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


def make_world(tmp_path, monkeypatch, with_send=True, launcher=True):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    started: list = []
    send = tmp_path / "send"
    (send / "requests").mkdir(parents=True)
    (send / "inbox" / "rulz-trainer").mkdir(parents=True)
    if launcher:
        (send / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(send))
    svc = sendto.SendTo(module=rs, start=started.append, interval=0.02)
    hooks.sendto = svc if with_send else None
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, ping_every=0.2))
    return SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, app=app, svc=svc, started=started, send=send,
                           client=TestClient(app, base_url=BASE, client=HERE),
                           far=TestClient(app, base_url=BASE, client=FAR),
                           token={security.TOKEN_HEADER: ui.tokens.issue()})


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def get(world, path, client=None, **kw):
    return (client or world.client).get("/api/v1" + path, **kw)


def post(world, path, body=None, client=None, headers=None):
    return (client or world.client).post("/api/v1" + path, json={} if body is None else body,
                                         headers={**world.token, **(headers or {})})


def sent_folder(world, tmp_path, name="cats", sender="training-captioner") -> str:
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    world.svc.add(rs.Arrival(sender, rs.Request(sender, "rulz-trainer", "folder", (str(folder),), 1765780000000)))
    return str(folder)


def requests(world) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((world.send / "requests").iterdir())]


# ---------------------------------------------------------------- the inbox


def test_the_inbox_is_empty_and_quiet_without_send_to(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, with_send=False)
    assert get(w, "/sendto").json() == {"local": True, "receiving": False, "inbox": [], "version": 0}
    assert post(w, "/sendto/inbox/abc/use").status_code == 503
    assert post(w, "/sendto/inbox/abc/dismiss").status_code == 503


def test_a_folder_that_arrived_is_listed_for_a_page_on_this_pc_only(world, tmp_path):
    folder = sent_folder(world, tmp_path)
    here = get(world, "/sendto").json()
    assert here["local"] is True and here["receiving"] is True and here["version"] >= 1
    (entry,) = here["inbox"]
    assert entry["path"] == folder and entry["from"] == "RulZ Training Captioner" and entry["problem"] is None
    assert set(entry) == {"id", "sender", "from", "path", "problem"}
    for far in (get(world, "/sendto", client=world.far), get(world, "/sendto", headers=PROXIED)):
        body = far.json()
        assert far.status_code == 200 and body["local"] is False and body["inbox"] == []
        assert folder not in far.text and entry["id"] not in far.text  # no path, no way to act
    assert get(world, "/sendto").json()["inbox"] == [entry]  # still there for a page opened later, also meanwhile


def test_the_local_only_routes_are_registered_and_refuse_a_remote_or_proxied_page(world, tmp_path):
    folder = sent_folder(world, tmp_path)
    entry_id = world.svc.entries(True)[0]["id"]
    for method, path in (("POST", "/sendto/inbox/{entry_id}/use"), ("POST", "/sendto/inbox/{entry_id}/dismiss"),
                         ("POST", "/runs/{run_id}/send-to-studio")):
        assert (method, "/api/v1" + path) in security.LOCAL_ONLY_ROUTES
        url = path.replace("{entry_id}", entry_id).replace("{run_id}", world.info["runs"]["finished"]["id"])
        for client, headers in ((world.far, {}), (world.client, PROXIED)):
            r = client.request(method, "/api/v1" + url, json={"name": NAME}, headers={**world.token, **headers})
            assert r.status_code == 403 and r.json()["error"] == "local_only", (url, headers)
    r = world.client.post(f"/api/v1/sendto/inbox/{entry_id}/use", json={})  # no token
    assert r.status_code in (401, 403) and r.json().get("error") != "gone"
    assert [e["path"] for e in world.svc.entries(True)] == [folder]  # nothing answered it


def test_use_as_dataset_adds_the_folder_once_and_changes_nothing_in_the_draft(world, tmp_path):
    folder = sent_folder(world, tmp_path)
    entry_id = world.svc.entries(True)[0]["id"]
    draft_before = get(world, "/draft").json()
    r = post(world, f"/sendto/inbox/{entry_id}/use")
    assert r.status_code == 200 and r.json()["ok"] is True
    added = r.json()["added"]
    assert Path(added).name == "cats" or Path(folder).name in added
    assert r.json()["message"] == sendto.added_text(added) and "other datasets and settings are unchanged" in r.json()["message"]
    # the dataset list has it (the page then ticks it), the draft is as it was
    assert any(Path(d["path"]).name == "cats" for d in get(world, "/train/datasets").json()["datasets"])
    assert get(world, "/draft").json() == draft_before
    assert get(world, "/sendto").json()["inbox"] == []
    again = post(world, f"/sendto/inbox/{entry_id}/use")
    assert again.status_code == 409 and again.json()["error"] == "gone"
    assert "already answered" in again.json()["message"]


def test_the_apps_own_refusal_keeps_the_entry_so_it_can_be_dismissed(world, tmp_path):
    datasets = world.root / "datasets"  # the datasets folder itself: the add refuses it
    datasets.mkdir(exist_ok=True)
    world.svc.add(rs.Arrival("training-captioner", rs.Request("training-captioner", "rulz-trainer", "folder",
                                                              (str(datasets),), 1765780000000)))
    entry_id = world.svc.entries(True)[0]["id"]
    r = post(world, f"/sendto/inbox/{entry_id}/use")
    assert r.status_code == 400 and r.json()["error"] == "dataset"
    assert "datasets folder" in r.json()["message"]
    assert [e["id"] for e in get(world, "/sendto").json()["inbox"]] == [entry_id]  # still there, the same entry
    d = post(world, f"/sendto/inbox/{entry_id}/dismiss")
    assert d.status_code == 200 and d.json() == {"ok": True, "already": False}
    assert get(world, "/sendto").json()["inbox"] == []
    assert post(world, f"/sendto/inbox/{entry_id}/dismiss").json() == {"ok": True, "already": True}


def test_a_failed_add_brings_the_entry_back(world, tmp_path, monkeypatch):
    folder = sent_folder(world, tmp_path)
    entry_id = world.svc.entries(True)[0]["id"]

    def boom(path):
        raise OSError("the dataset list is locked")

    monkeypatch.setattr(world.hooks, "add_dataset_folder", boom)
    r = post(world, f"/sendto/inbox/{entry_id}/use")
    assert r.status_code == 400 and "locked" in r.json()["message"]
    assert [(e["id"], e["path"]) for e in get(world, "/sendto").json()["inbox"]] == [(entry_id, folder)]


def test_a_folder_that_is_gone_is_the_apps_own_not_a_folder_refusal(world, tmp_path):
    gone = tmp_path / "vanished"
    gone.mkdir()
    world.svc.add(rs.Arrival("training-captioner", rs.Request("training-captioner", "rulz-trainer", "folder",
                                                              (str(gone),), 1765780000000)))
    entry_id = world.svc.entries(True)[0]["id"]
    gone.rmdir()
    r = post(world, f"/sendto/inbox/{entry_id}/use")
    assert r.status_code == 400 and r.json()["message"].startswith("Not a folder: ")
    assert len(get(world, "/sendto").json()["inbox"]) == 1


def test_two_tabs_clicking_at_the_same_moment_add_it_once(world, tmp_path, monkeypatch):
    sent_folder(world, tmp_path)
    entry_id = world.svc.entries(True)[0]["id"]
    real, calls, gate = world.hooks.add_dataset_folder, [], threading.Barrier(2)

    def slow(path):
        calls.append(path)
        threading.Event().wait(0.1)  # the add takes a moment; the other tab clicks inside it
        return real(path)

    monkeypatch.setattr(world.hooks, "add_dataset_folder", slow)
    out = []

    def click():
        client = TestClient(world.app, base_url=BASE, client=HERE)
        gate.wait()
        out.append(client.post(f"/api/v1/sendto/inbox/{entry_id}/use", json={}, headers=world.token))

    threads = [threading.Thread(target=click) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.status_code for r in out) == [200, 409] and len(calls) == 1
    assert get(world, "/sendto").json()["inbox"] == []


def test_a_message_shows_as_a_dismissable_line_and_has_no_folder_to_use(world):
    world.svc.add(rs.Arrival("training-captioner", problem="RulZ Training Captioner sent something that cannot be used: "
                                                            "it is damaged."))
    (entry,) = get(world, "/sendto").json()["inbox"]
    assert entry["path"] is None and "damaged" in entry["problem"]
    assert post(world, f"/sendto/inbox/{entry['id']}/use").status_code == 400
    assert post(world, f"/sendto/inbox/{entry['id']}/dismiss").json()["already"] is False


def test_a_hand_over_through_the_poller_reaches_the_page_and_a_running_training_does_not_matter(world, tmp_path):
    cats = tmp_path / "cats"
    cats.mkdir()
    at = 1_765_780_000_000
    import time

    at = int(time.time() * 1000)
    name = f"{at:013d}-training-captioner-0a1b2c3d.json"
    data = {"version": 1, "from": "training-captioner", "to": "rulz-trainer", "kind": "folder",
            "paths": [str(cats)], "at": at}
    (world.send / "inbox" / "rulz-trainer" / name).write_text(json.dumps(data), encoding="utf-8")
    assert world.svc.poll_once() == 1  # (a run going on changes nothing: the poll is the process's, not a page's)
    assert [e["path"] for e in get(world, "/sendto").json()["inbox"]] == [str(cats)]
    assert list((world.send / "inbox" / "rulz-trainer").iterdir()) == []


# ---------------------------------------------------------------- Send to RulZ Render


def lora_file(world, name=NAME) -> Path:
    """The demo's file is a stub with one tensor: a real (tiny) LoRA instead, as the trainer saves one."""
    folder = Path(world.info["runs"]["finished"]["folder"])
    demo_runs.demo_lora(folder / name, 1)
    return folder / name


def comfy(world, tmp_path, sub="", subfolders=False) -> Path:
    folder = tmp_path / "ComfyUI" / "models" / "loras" / sub
    folder.mkdir(parents=True, exist_ok=True)
    r = world.client.put("/api/v1/settings/comfyui", json={"folder": str(folder), "subfolders": subfolders},
                         headers=world.token)
    assert r.status_code == 200, r.text
    return folder


def send(world, name=NAME, how=None, client=None, headers=None):
    body = {"name": name} | ({"how": how} if how else {})
    return post(world, f"/runs/{world.info['runs']['finished']['id']}/send-to-studio", body, client=client,
                headers=headers)


def test_the_saved_files_say_whether_send_to_studio_is_offered(world, tmp_path):
    rid = world.info["runs"]["finished"]["id"]
    assert get(world, f"/runs/{rid}/saved").json()["send_studio"] is True
    assert get(world, f"/runs/{rid}/saved", client=world.far).json()["send_studio"] is False  # not on this PC
    assert get(world, f"/runs/{rid}/saved", headers=PROXIED).json()["send_studio"] is False
    (world.send / "launcher.lnk").unlink()
    world.svc._available_at = float("-inf")
    assert get(world, f"/runs/{rid}/saved").json()["send_studio"] is False  # no launcher to ask
    world.hooks.sendto = None
    assert get(world, f"/runs/{rid}/saved").json()["send_studio"] is False


def test_send_to_studio_copies_as_copy_to_comfyui_does_and_then_asks_the_launcher(world, tmp_path):
    run_file = lora_file(world)
    folder = comfy(world, tmp_path)
    r = send(world)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sent"] is True and body["result"] == "copied" and body["message"] == sendto.ASKED
    assert body["lora"] == NAME and [Path(p).name for p in body["copied"]] == [NAME]
    assert (folder / NAME).read_bytes() == run_file.read_bytes()  # the copy is there
    (req,) = requests(world)
    assert req["kind"] == "lora" and req["from"] == "rulz-trainer" and req["to"] == "rulz-studio"
    assert req["lora"] == NAME
    assert req["paths"] == [str(run_file)]  # the run's own file, as an absolute local path
    assert world.started == [world.send / "launcher.lnk"]  # the launcher's shortcut, through the injected start
    assert rs.is_valid_request(req)


def test_the_name_is_below_the_folder_called_loras_also_for_a_subfolder_and_a_family_folder(world, tmp_path, monkeypatch):
    lora_file(world)
    folder = comfy(world, tmp_path, sub="krea2")  # the configured folder is .../models/loras/krea2
    assert send(world).json()["lora"] == f"krea2/{NAME}"
    assert (folder / NAME).is_file()
    # a folder per family (Copy to ComfyUI's own setting) under the loras folder itself
    monkeypatch.setattr(actions, "_job_arch", lambda f: "zimage")
    comfy(world, tmp_path, subfolders=True)
    assert send(world).json()["lora"] == f"zimage/{NAME}"
    assert (tmp_path / "ComfyUI" / "models" / "loras" / "zimage" / NAME).is_file()
    assert [r["lora"] for r in requests(world)] == [f"krea2/{NAME}", f"zimage/{NAME}"]


def test_a_second_send_of_the_same_file_is_fine_and_a_different_one_asks_the_same_question(world, tmp_path):
    lora_file(world)
    folder = comfy(world, tmp_path)
    assert send(world).json()["result"] == "copied"
    again = send(world)
    assert again.status_code == 200 and again.json()["result"] == "same" and again.json()["sent"] is True
    assert len(requests(world)) == 2
    (folder / NAME).write_bytes(b"other contents")
    clash = send(world)
    assert clash.status_code == 409 and clash.json()["error"] == "exists"
    assert len(requests(world)) == 2  # nothing asked of the launcher before the question is answered
    assert (folder / NAME).read_bytes() == b"other contents"


def test_keep_both_sends_the_name_the_copy_got(world, tmp_path):
    run_file = lora_file(world)
    folder = comfy(world, tmp_path)
    (folder / NAME).write_bytes(b"other contents")
    r = send(world, how="both")
    assert r.status_code == 200
    kept = r.json()["lora"]
    assert kept != NAME and kept.endswith(".safetensors") and (folder / kept).is_file()
    assert (folder / NAME).read_bytes() == b"other contents"
    assert requests(world)[-1]["lora"] == kept and requests(world)[-1]["paths"] == [str(run_file)]
    r = send(world, how="replace")  # (replace: the file is overwritten and its own name is sent)
    assert r.status_code == 200 and r.json()["lora"] == NAME and (folder / NAME).read_bytes() == run_file.read_bytes()


def test_without_a_comfyui_folder_nothing_is_sent(world, tmp_path):
    lora_file(world)
    r = send(world)
    assert r.status_code == 409 and r.json()["error"] == "comfyui_folder"
    assert requests(world) == [] and world.started == []


@pytest.mark.parametrize("make, text", [
    ("whole model", "holds no LoRA layers"),
    ("delta by name", "delta file"),
    ("pair", "pair of expert files"),
    ("lone expert", "pair of expert files"),
])
def test_what_cannot_be_loaded_is_refused_before_anything_is_copied(world, tmp_path, make, text):
    folder = Path(world.info["runs"]["finished"]["folder"])
    comfy_folder = comfy(world, tmp_path)
    name = "finished-elena_best.safetensors"  # (the demo's own stub: one tensor called w, no LoRA layers)
    if make == "delta by name":
        demo_runs.demo_lora(folder / "finished-elena_finetune.safetensors", 3)
        name = "finished-elena_finetune.safetensors"
    elif make in ("pair", "lone expert"):
        demo_runs.demo_lora(folder / "fx_high_noise.safetensors", 4)
        if make == "pair":
            demo_runs.demo_lora(folder / "fx_low_noise.safetensors", 5)
        name = "fx_high_noise.safetensors"
    r = send(world, name=name)
    assert r.status_code == 409 and r.json()["error"] == "refused" and text in r.json()["message"], r.text
    assert list(comfy_folder.iterdir()) == []  # nothing was copied
    assert requests(world) == [] and world.started == []


def test_a_family_comfyui_cannot_load_as_saved_is_refused_with_the_existing_note(world, tmp_path, monkeypatch):
    from rulztrainer import comfycopy

    lora_file(world)
    folder = comfy(world, tmp_path)
    for arch in ("fibo2", "pan2"):
        monkeypatch.setattr(actions, "_job_arch", lambda f, arch=arch: arch)
        r = send(world)
        assert r.status_code == 409 and r.json()["error"] == "refused"
        assert comfycopy.family_note(arch) in r.json()["message"] and r.json()["message"].startswith("Not sent to RulZ Render.")
    assert list(folder.iterdir()) == [] and requests(world) == []
    # Copy to ComfyUI itself still copies them (and says the note), as before
    assert post(world, f"/runs/{world.info['runs']['finished']['id']}/comfyui", {"name": NAME}).json()["note"]


def test_a_run_folder_the_contract_cannot_name_is_refused_before_the_copy(world, tmp_path, monkeypatch):
    lora_file(world)
    folder = comfy(world, tmp_path)
    monkeypatch.setattr(world.svc, "path_problem", lambda f: "This LoRA's folder cannot be handed over (x).")
    r = send(world)
    assert r.status_code == 409 and r.json()["error"] == "refused" and "cannot be handed over" in r.json()["message"]
    assert list(folder.iterdir()) == [] and requests(world) == []


def test_a_send_that_fails_after_the_copy_says_the_file_is_in_comfyui(world, tmp_path):
    lora_file(world)
    folder = comfy(world, tmp_path)

    def broken(link):
        raise OSError("no explorer")

    world.svc._start = broken
    r = send(world)
    assert r.status_code == 409 and r.json()["error"] == "send_to"
    assert r.json()["message"].startswith(f"{NAME} was copied to ComfyUI, but it was not sent to RulZ Render.")
    assert "Could not open the launcher" in r.json()["message"]
    assert (folder / NAME).is_file() and requests(world) == []  # the request does not stay behind


def test_without_the_launcher_or_send_to_nothing_is_copied(world, tmp_path):
    lora_file(world)
    folder = comfy(world, tmp_path)
    (world.send / "launcher.lnk").unlink()
    world.svc._available_at = float("-inf")
    r = send(world)
    assert r.status_code == 409 and r.json()["error"] == "send_to" and "launcher" in r.json()["message"]
    world.hooks.sendto = None
    assert send(world).status_code == 409
    assert list(folder.iterdir()) == []


def test_a_page_that_is_not_on_this_pc_cannot_send_or_copy_through_it(world, tmp_path):
    lora_file(world)
    folder = comfy(world, tmp_path)
    for client, headers in ((world.far, {}), (world.client, PROXIED)):
        r = send(world, client=client, headers=headers)
        assert r.status_code == 403 and r.json()["error"] == "local_only"
    assert list(folder.iterdir()) == [] and requests(world) == []


def test_bad_bodies_are_answered_not_crashes(world, tmp_path):
    lora_file(world)
    comfy(world, tmp_path)
    assert send(world, name="nope.safetensors").status_code == 404
    assert post(world, f"/runs/{world.info['runs']['finished']['id']}/send-to-studio", {"name": 3}).status_code == 400
    assert post(world, f"/runs/{world.info['runs']['finished']['id']}/send-to-studio", {"name": NAME, "how": "x"}
                ).status_code == 400
    assert post(world, "/runs/history:nope/send-to-studio", {"name": NAME}).status_code == 404
    assert requests(world) == []


# ---------------------------------------------------------------- how the WebUI wires it

def test_the_main_block_makes_the_service_before_the_hooks_are_built_and_only_on_a_windows_pc():
    """Hooks(sendto=SENDTO) is read when new_ui_hooks() runs, so the service must exist by then (every route test above
    injects its own, so only the source order shows a mistake), it starts and stops with the server, and nothing of Send to
    is imported at the top of webui.py or on a vast.ai instance."""
    text = (ROOT / "webui.py").read_text(encoding="utf-8")
    main = text[text.index('if __name__ in {"__main__", "__mp_main__"}:'):]
    made, hooks = main.index("SENDTO = SendTo()"), main.index("mount_new_ui(app, new_ui_hooks()")
    assert made < hooks
    guard = main.rindex("if VAST_INSTANCE is None", 0, made)
    assert 'sys.platform == "win32"' in main[guard:made] and "from rulztrainer.sendto import SendTo" in main[guard:made]
    assert "app.on_startup(SENDTO.start)" in main[made:hooks] and "app.on_shutdown(SENDTO.stop)" in main[made:hooks]
    head = text[:text.index('if __name__ in {"__main__", "__mp_main__"}:')]
    top = [ln for ln in head.splitlines() if ln.startswith(("import ", "from "))]
    assert not [ln for ln in top if "sendto" in ln]  # (the ones inside functions run when a button is pressed)
    assert "sendto=SENDTO" in head[head.index("def new_ui_hooks"):]


def test_the_name_comes_from_the_folder_the_copy_really_used_not_from_settings_read_again(world, tmp_path, monkeypatch):
    """The ComfyUI folder is changed (a second window, the settings page) while the copy runs: the name sent to Studio is
    still the one below the folder the copy went into, and the public answer has no extra field for it."""
    from rulztrainer import comfycopy

    lora_file(world)
    used = comfy(world, tmp_path, sub="krea2")
    elsewhere = tmp_path / "Other" / "models" / "loras"
    elsewhere.mkdir(parents=True)
    real = comfycopy.copy_lora

    def copy_then_change_settings(src, target, *a, **k):
        res = real(src, target, *a, **k)
        comfycopy.save_settings(world.hooks.comfy_settings_path, {"comfy_loras": str(elsewhere), "comfy_subfolders": False})
        return res

    monkeypatch.setattr(comfycopy, "copy_lora", copy_then_change_settings)
    r = send(world)
    assert r.status_code == 200, r.text
    assert r.json()["lora"] == f"krea2/{NAME}" and (used / NAME).is_file()
    assert requests(world)[-1]["lora"] == f"krea2/{NAME}"
    assert set(r.json()) == {"ok", "result", "targets", "copied", "note", "card", "sent", "lora",
                             "message"}  # (no folder field)
    monkeypatch.setattr(comfycopy, "copy_lora", real)
    plain = post(world, f"/runs/{world.info['runs']['finished']['id']}/comfyui", {"name": NAME}).json()
    assert set(plain) == {"ok", "result", "targets", "copied", "note", "card"}
