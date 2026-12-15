"""Send to in RulZ AI Trainer (rulztrainer/sendto.py, docs/send-to-contract.md): the in-memory inbox and its poller, the
atomic accept, the name ComfyUI lists a copied LoRA by, and what is refused before a LoRA goes to RulZ Studio.

Every send folder is a temporary one (RULZ_SEND_DIR; tests/conftest.py blanks it for the rest of the run and makes
explorer.exe impossible to start), the launcher is never started (a send gets a `start` of its own), and no GPU is used."""
import json
import os
import threading
import time
from pathlib import Path

import pytest

from rulztrainer import rulz_sendto as rs
from rulztrainer import sendto
from rulztrainer.sendto import SendTo, SendToError

safetensors_torch = pytest.importorskip("safetensors.torch")
torch = pytest.importorskip("torch")


# ---------------------------------------------------------------- a send folder as the launcher leaves it


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "send"
    (root / "requests").mkdir(parents=True)
    (root / "inbox" / "rulz-trainer").mkdir(parents=True)
    (root / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(root))
    return root


def hand_over(root: Path, path="F:\\cats", *, kind="folder", sender="training-captioner", token="0a1b2c3d", at=None,
              raw=None, to="rulz-trainer") -> Path:
    at = int(time.time() * 1000) if at is None else at
    data = {"version": 1, "from": sender, "to": to, "kind": kind, "paths": [path], "at": at}
    target = root / "inbox" / "rulz-trainer" / f"{at:013d}-{sender}-{token}.json"
    target.write_bytes(raw if raw is not None else json.dumps(data).encode("utf-8"))
    return target


def real_dir(tmp_path, name="cats") -> str:
    """A folder that exists, as a path the contract accepts (the temporary folder's own drive path)."""
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    return str(d)


def arrival(path, sender="training-captioner", kind="folder"):
    return rs.Arrival(sender, rs.Request(sender, "rulz-trainer", kind, (path,), 1765780000000))


def service(**kw) -> SendTo:
    return SendTo(module=rs, interval=0.02, **kw)


# ---------------------------------------------------------------- the name ComfyUI lists a copy by


@pytest.mark.parametrize("configured, target, name", [
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras\\krea2\\x.safetensors", "krea2/x.safetensors"),
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras\\x.safetensors", "x.safetensors"),
    # the configured folder is a subfolder of loras: the name starts below the folder called loras
    ("C:\\ComfyUI\\models\\loras\\krea2", "C:\\ComfyUI\\models\\loras\\krea2\\x.safetensors", "krea2/x.safetensors"),
    ("C:\\ComfyUI\\models\\loras\\krea2", "C:\\ComfyUI\\models\\loras\\krea2\\wan\\x.safetensors",
     "krea2/wan/x.safetensors"),
    # a WSL folder is only used for the name
    ("\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras",
     "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras\\krea2\\x.safetensors", "krea2/x.safetensors"),
    ("\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras\\krea2",
     "\\\\wsl.localhost\\Ubuntu-24.04\\home\\jeff\\ComfyUI\\models\\loras\\krea2\\x.safetensors", "krea2/x.safetensors"),
    # no folder called loras: the configured folder is the loras folder
    ("D:\\my lora files", "D:\\my lora files\\x.safetensors", "x.safetensors"),
    ("D:\\my lora files", "D:\\my lora files\\krea2\\x.safetensors", "krea2/x.safetensors"),
    # the name of the folder is compared without case, and slashes and a trailing one do not matter
    ("C:/ComfyUI/models/LoRAs/", "C:\\ComfyUI\\models\\LORAS\\krea2\\x.safetensors", "krea2/x.safetensors"),
    # several folders called loras: the one under models, else the last
    ("C:\\loras\\ComfyUI\\models\\loras", "C:\\loras\\ComfyUI\\models\\loras\\krea2\\x.safetensors", "krea2/x.safetensors"),
    ("C:\\ComfyUI\\models\\loras\\old\\loras", "C:\\ComfyUI\\models\\loras\\old\\loras\\x.safetensors",
     "old/loras/x.safetensors"),
    ("D:\\loras\\x\\loras", "D:\\loras\\x\\loras\\y.safetensors", "y.safetensors"),
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras\\krea2\\my lora \u00e9.safetensors",
     "krea2/my lora \u00e9.safetensors"),
])
def test_lora_name(configured, target, name):
    assert sendto.lora_name(configured, target) == name
    assert rs.valid_lora_name(name)


def test_the_name_is_text_work_only(monkeypatch):
    """A \\\\wsl.localhost folder is not on this PC's drives: nothing may ask the file system about it."""
    def refuse(*a, **k):
        raise AssertionError("the file system was asked")

    for fn in ("exists", "isdir", "isfile", "realpath", "abspath"):
        monkeypatch.setattr(os.path, fn, refuse)
    monkeypatch.setattr(Path, "resolve", refuse)
    monkeypatch.setattr(Path, "exists", refuse)
    assert sendto.lora_name("\\\\wsl.localhost\\U\\home\\models\\loras",
                            "\\\\wsl.localhost\\U\\home\\models\\loras\\a\\x.safetensors") == "a/x.safetensors"


@pytest.mark.parametrize("configured, target", [
    ("C:\\ComfyUI\\models\\loras", "C:\\Elsewhere\\x.safetensors"),  # not below the folder
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras"),  # the folder itself
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\x.safetensors"),  # beside it
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras\\a:b\\x.safetensors"),  # a name the contract refuses
    ("C:\\ComfyUI\\models\\loras", "C:\\ComfyUI\\models\\loras\\" + "a" * 400 + ".safetensors"),  # too long
])
def test_a_name_that_cannot_be_given_is_refused(configured, target):
    with pytest.raises(SendToError) as e:
        sendto.lora_name(configured, target)
    assert e.value.text


# ---------------------------------------------------------------- what is refused before a LoRA is copied


def save(path: Path, names, metadata=None) -> Path:
    safetensors_torch.save_file({n: torch.zeros(2, 2) for n in names}, str(path), metadata=metadata or {})
    return path


LORA_KEYS = ["diffusion_model.blocks.0.attn.to_q.lora_A.weight", "diffusion_model.blocks.0.attn.to_q.lora_B.weight"]


def test_a_lora_of_this_trainer_goes(tmp_path):
    f = save(tmp_path / "job_000200.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})
    assert sendto.studio_refusal([f], "krea2") is None
    assert sendto.studio_refusal([f], "") is None


def test_a_lora_from_another_trainer_goes_by_its_tensor_names(tmp_path):
    f = save(tmp_path / "other.safetensors", ["lora_unet_a.lora_up.weight", "lora_unet_a.lora_down.weight"])
    assert sendto.studio_refusal([f], "") is None


def test_an_extracted_fine_tune_lora_is_a_lora(tmp_path):
    """The delta's own metadata value is "deltas"; an extracted LoRA carries the same key with another value."""
    f = save(tmp_path / "ft_000100.safetensors", LORA_KEYS,
             {"rulztrainer_version": "0.1.0", "rulztrainer_finetune": "extracted at step 100, cycle 1"})
    assert sendto.studio_refusal([f], "krea2") is None


def test_a_delta_file_is_refused_by_its_name_its_metadata_and_its_tensors(tmp_path):
    by_name = save(tmp_path / "job_finetune.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})
    by_meta = save(tmp_path / "d1.safetensors", ["a.delta"], {"rulztrainer_finetune": "deltas"})
    by_keys = save(tmp_path / "d2.safetensors", ["blocks.0.attn.to_q.delta", "blocks.1.attn.to_q.delta"])
    for f in (by_name, by_meta, by_keys):
        text = sendto.studio_refusal([f], "krea2")
        assert text and "delta" in text and f.name in text and "extract" in text, f.name
        assert text.endswith("(python -m rulztrainer.extract_finetune).")


def test_a_whole_model_is_not_a_lora(tmp_path):
    f = save(tmp_path / "model.safetensors", ["model.diffusion_model.blocks.0.attn.q.weight", "vae.decoder.weight"])
    text = sendto.studio_refusal([f], "krea2")
    assert text and "no LoRA layers" in text and "model.safetensors" in text and "Send one of the run's LoRA" in text


def test_a_file_that_is_not_safetensors_says_so(tmp_path):
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"not a safetensors file at all")
    text = sendto.studio_refusal([f], "krea2")
    assert text and "could not be read" in text and "x.safetensors" in text
    assert "Traceback" not in text
    assert sendto.studio_refusal([tmp_path / "gone.safetensors"], "krea2").startswith("gone.safetensors could not be read")


def test_an_expert_pair_and_one_expert_are_refused_before_anything_is_read(tmp_path):
    hi, lo = tmp_path / "j_high_noise.safetensors", tmp_path / "j_low_noise.safetensors"  # (neither exists)
    both = sendto.studio_refusal([hi, lo], "wan22_14b")
    assert both == sendto.PAIR and "needs both" in both and "Copy to ComfyUI" in both
    assert sendto.studio_refusal([hi], "wan22_14b") == sendto.PAIR  # a lone expert's file
    assert sendto.studio_refusal([lo], "wan22_14b") == sendto.PAIR
    assert sendto.studio_refusal([], "wan22_14b") == sendto.PAIR


def test_the_families_comfyui_cannot_load_as_saved_use_the_existing_notes(tmp_path):
    from rulztrainer import comfycopy

    f = save(tmp_path / "job.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})
    fibo = sendto.studio_refusal([f], "fibo2")
    assert fibo.startswith("Not sent to RulZ Studio. ") and comfycopy.family_note("fibo2") in fibo
    assert "diffusers" in fibo
    pan = sendto.studio_refusal([f], "pan2")
    assert comfycopy.family_note("pan2") in pan and pan.endswith("Use Copy to ComfyUI and load it in a ComfyUI build "
                                                                "with PAN 2 support.")
    assert sendto.studio_refusal([f], "PAN2") == pan  # (the family is compared without case, as family_note does)
    assert sendto.studio_refusal([f], "zimage") is None


def test_a_file_with_no_tensors_is_not_a_lora_even_with_this_trainers_metadata(tmp_path):
    f = save(tmp_path / "empty.safetensors", [], {"rulztrainer_version": "0.1.0"})
    text = sendto.studio_refusal([f], "krea2")
    assert text and "no LoRA layers" in text and "empty.safetensors" in text


def test_a_file_shorter_than_its_header_says_is_unreadable(tmp_path):
    """A half-written copy: the header names data the file does not hold. Only the header is read to find out."""
    f = save(tmp_path / "half.safetensors", LORA_KEYS, {"rulztrainer_version": "0.1.0"})
    assert sendto.studio_refusal([f], "krea2") is None
    whole = f.read_bytes()
    f.write_bytes(whole[:-5])
    text = sendto.studio_refusal([f], "krea2")
    assert text and "could not be read" in text and "shorter than its header says" in text and "half.safetensors" in text
    with pytest.raises(ValueError):
        sendto.read_header(f)
    f.write_bytes(whole)  # (the whole file reads again)
    assert sendto.studio_refusal([f], "krea2") is None


def test_the_header_reader_reads_no_tensor_and_refuses_what_is_not_a_header(tmp_path):
    f = save(tmp_path / "a.safetensors", LORA_KEYS, {"k": "v"})
    head = sendto.read_header(f)
    assert head["__metadata__"] == {"k": "v"} and set(head) == {"__metadata__", *LORA_KEYS}
    for raw in (b"", b"short", b"\xff" * 8 + b"x", (0).to_bytes(8, "little") + b"{}",
                (2).to_bytes(8, "little") + b"[]"):
        (tmp_path / "bad.safetensors").write_bytes(raw)
        with pytest.raises((ValueError, OSError)):
            sendto.read_header(tmp_path / "bad.safetensors")


# ---------------------------------------------------------------- the inbox


def test_an_arrival_waits_in_the_inbox_for_a_page_on_this_pc_only(tmp_path):
    svc = service()
    assert svc.add(arrival("F:\\cats"))
    (entry,) = svc.entries(True)
    assert entry["path"] == "F:\\cats" and entry["from"] == "RulZ Training Captioner" and entry["problem"] is None
    assert entry["sender"] == "training-captioner" and len(entry["id"]) == 16
    assert svc.entries(False) == []  # a remote page sees neither the folder nor the id
    assert sendto.banner_text(entry) == "Folder sent from RulZ Training Captioner: F:\\cats"


def test_equal_folders_are_one_entry_and_ten_at_most_wait(tmp_path):
    svc = service()
    assert svc.add(arrival("F:\\cats")) and not svc.add(arrival("F:\\cats"))
    assert not svc.add(arrival("f:\\CATS"))  # (Windows paths: no case)
    v = svc.version
    assert not svc.add(arrival("F:\\cats")) and svc.version == v  # a merged arrival changes nothing
    for i in range(12):
        svc.add(arrival(f"F:\\set{i}"))
    paths = [e["path"] for e in svc.entries(True)]
    assert len(paths) == sendto.MAX_ENTRIES and paths[-1] == "F:\\set11" and "F:\\cats" not in paths
    assert paths == [f"F:\\set{i}" for i in range(2, 12)]  # the oldest went


def test_a_hand_over_that_failed_its_check_is_a_message_that_can_be_dismissed():
    svc = service()
    text = "RulZ Training Captioner sent something that cannot be used: the folder is not there any more."
    assert svc.add(rs.Arrival("training-captioner", problem=text))
    assert not svc.add(rs.Arrival("training-captioner", problem=text))
    (entry,) = svc.entries(True)
    assert entry["path"] is None and entry["problem"] == text and sendto.banner_text(entry) == text
    assert svc.dismiss(entry["id"]) and svc.entries(True) == [] and not svc.dismiss(entry["id"])
    assert not svc.add(rs.Arrival("training-captioner"))  # nothing in it: dropped


def test_a_kind_this_app_does_not_take_is_a_message_not_a_folder():
    svc = service()
    svc.add(arrival("F:\\cats\\a.jpg", kind="pictures"))
    (entry,) = svc.entries(True)
    assert entry["path"] is None and "cannot use here" in entry["problem"]


def test_the_version_counts_every_change():
    svc = service()
    v = svc.version
    svc.add(arrival("F:\\a"))
    (entry,) = svc.entries(True)
    assert svc.version == v + 1
    claimed = svc.claim(entry["id"])
    assert svc.version == v + 2
    svc.restore(claimed)
    assert svc.version == v + 3
    svc.entries(True), svc.entries(False)
    assert svc.version == v + 3  # (looking changes nothing)


def test_claim_is_the_atomic_answer_and_restore_puts_it_back_where_it_was():
    svc = service()
    for p in ("F:\\a", "F:\\b", "F:\\c"):
        svc.add(arrival(p))
    ids = {e["path"]: e["id"] for e in svc.entries(True)}
    got = svc.claim(ids["F:\\b"])
    assert got["path"] == "F:\\b" and svc.claim(ids["F:\\b"]) is None  # the second caller gets nothing
    assert [e["path"] for e in svc.entries(True)] == ["F:\\a", "F:\\c"]
    svc.restore(got)
    assert [e["path"] for e in svc.entries(True)] == ["F:\\a", "F:\\b", "F:\\c"]
    assert svc.entries(True)[1]["id"] == ids["F:\\b"]  # the same entry: a tab that holds its id can still answer it
    svc.restore(got)  # twice: nothing doubles
    assert len(svc.entries(True)) == 3
    assert svc.claim("nope") is None and not svc.dismiss("nope")


def test_a_restored_entry_survives_with_the_inbox_at_its_limit():
    """The entry being tried again is the oldest of a full inbox: it must not be dropped by its own restore."""
    svc = service()
    for i in range(sendto.MAX_ENTRIES):
        svc.add(arrival(f"F:\\set{i}"))
    first = svc.entries(True)[0]
    got = svc.claim(first["id"])
    svc.add(arrival("F:\\new"))  # (full again while the first is being answered)
    assert len(svc.entries(True)) == sendto.MAX_ENTRIES
    svc.restore(got)
    ids = [e["id"] for e in svc.entries(True)]
    assert first["id"] in ids and svc.entries(True)[0]["id"] == first["id"]  # still there, still first
    assert len(ids) == sendto.MAX_ENTRIES + 1  # (above the limit until the next arrival drops the oldest)
    svc.add(arrival("F:\\later"))
    assert len(svc.entries(True)) == sendto.MAX_ENTRIES


def test_use_folder_keeps_the_entry_when_the_add_fails_at_a_full_inbox():
    svc = service()
    for i in range(sendto.MAX_ENTRIES):
        svc.add(arrival(f"F:\\set{i}"))
    first = svc.entries(True)[0]
    used = svc.use_folder(first["id"], lambda p: (False, "no", ""))
    assert used.status == "refused"
    assert svc.entries(True)[0]["id"] == first["id"] and len(svc.entries(True)) == sendto.MAX_ENTRIES


def test_restore_does_not_double_an_equal_folder_that_came_meanwhile():
    svc = service()
    svc.add(arrival("F:\\a"))
    got = svc.claim(svc.entries(True)[0]["id"])
    svc.add(arrival("F:\\a"))  # the same folder again, while the first is being answered
    svc.restore(got)
    assert [e["path"] for e in svc.entries(True)] == ["F:\\a"]


def test_use_folder_adds_once_and_two_callers_at_the_same_moment_add_it_once():
    svc = service()
    svc.add(arrival("F:\\cats"))
    entry_id = svc.entries(True)[0]["id"]
    added, gate = [], threading.Barrier(2)

    def add(path):
        added.append(path)
        time.sleep(0.05)  # the add takes a moment: the second caller must find the entry gone, not claimed twice
        return True, "", "datasets\\cats"

    results = []

    def click():
        gate.wait()
        results.append(svc.use_folder(entry_id, add))

    threads = [threading.Thread(target=click) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert added == ["F:\\cats"]
    assert sorted(r.status for r in results) == ["added", "gone"]
    assert next(r for r in results if r.status == "added").text == "datasets\\cats"
    assert next(r for r in results if r.status == "gone").text == sendto.ALREADY_ANSWERED
    assert svc.entries(True) == []


def test_use_folder_puts_the_entry_back_when_the_add_refuses_or_fails():
    svc = service()
    svc.add(arrival("F:\\cats"))
    entry_id = svc.entries(True)[0]["id"]
    used = svc.use_folder(entry_id, lambda p: (False, "That folder holds the datasets folder.", ""))
    assert used == sendto.Used("refused", "That folder holds the datasets folder.")
    assert [e["id"] for e in svc.entries(True)] == [entry_id]  # still there, still the same, so it can be dismissed

    def boom(path):
        raise OSError("disk gone")

    used = svc.use_folder(entry_id, boom)
    assert used.status == "refused" and "disk gone" in used.text
    assert [e["id"] for e in svc.entries(True)] == [entry_id]
    assert svc.use_folder(entry_id, lambda p: (True, "", "datasets\\cats")).status == "added"
    assert svc.entries(True) == [] and svc.use_folder(entry_id, lambda p: (True, "", "x")).status == "gone"


def test_a_message_has_no_folder_to_use():
    svc = service()
    svc.add(rs.Arrival("training-captioner", problem="Something cannot be used."))
    entry_id = svc.entries(True)[0]["id"]
    called = []
    used = svc.use_folder(entry_id, lambda p: called.append(p) or (True, "", ""))
    assert used.status == "refused" and not called and len(svc.entries(True)) == 1


# ---------------------------------------------------------------- the poller


def wait_for(cond, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_the_poller_takes_a_hand_over_at_once_and_stops_cleanly(folder, tmp_path):
    cats = real_dir(tmp_path)
    inbox = folder / "inbox" / "rulz-trainer"
    svc = service()
    assert not svc.running()
    svc.start()
    svc.start()  # once
    assert svc.running() and sum(t.name == "rulz-sendto" for t in threading.enumerate()) == 1
    hand_over(folder, cats)
    assert wait_for(lambda: svc.entries(True))
    assert svc.entries(True)[0]["path"] == cats
    assert list(inbox.iterdir()) == []  # taken, read and deleted: nothing is left to a second window
    svc.stop()
    assert not svc.running() and not any(t.name == "rulz-sendto" for t in threading.enumerate())
    hand_over(folder, real_dir(tmp_path, "dogs"), token="1a2b3c4d")
    time.sleep(0.15)
    assert len(list(inbox.iterdir())) == 1  # a stopped poller takes nothing
    svc.stop()  # twice: harmless


def test_the_poller_takes_files_while_the_app_is_busy_and_merges_equal_folders(folder, tmp_path):
    cats = real_dir(tmp_path)
    svc = service()
    hand_over(folder, cats, token="aaaaaaaa")
    hand_over(folder, cats, token="bbbbbbbb", at=int(time.time() * 1000) + 1)
    assert svc.poll_once() == 1  # two files, one folder
    assert [e["path"] for e in svc.entries(True)] == [cats]
    assert list((folder / "inbox" / "rulz-trainer").iterdir()) == []


def test_a_hand_over_that_fails_its_check_shows_a_message(folder, tmp_path):
    svc = service()
    hand_over(folder, str(tmp_path / "not there"))
    hand_over(folder, "relative\\path", token="1a1a1a1a", at=int(time.time() * 1000) + 1)
    hand_over(folder, "x", raw=b"{broken", token="2b2b2b2b", at=int(time.time() * 1000) + 2)
    svc.poll_once()
    problems = [e["problem"] for e in svc.entries(True)]
    assert len(problems) == 3 and all(p and "RulZ Training Captioner" in p for p in problems)
    assert all(e["path"] is None for e in svc.entries(True))
    assert any("not there any more" in p for p in problems)


def test_nothing_polls_without_a_send_folder(monkeypatch):
    monkeypatch.setenv("RULZ_SEND_DIR", "")
    svc = service()
    assert svc.poll_once() == 0 and not svc.can_receive() and not svc.can_send()
    svc.start()
    time.sleep(0.1)
    svc.stop()
    assert svc.entries(True) == []


def test_a_poll_that_raises_does_not_end_the_poller(folder, tmp_path):
    cats = real_dir(tmp_path)

    class Flaky:
        def __init__(self):
            self.calls = 0

        def can_receive(self):
            return True

        def available(self):
            return False

        def display_name(self, who):
            return who

        def poll(self, app_id):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("the disk")
            return [arrival(cats)]

    mod = Flaky()
    svc = SendTo(module=mod, interval=0.02)
    svc.start()
    assert wait_for(lambda: svc.entries(True))
    svc.stop()
    assert mod.calls >= 2


def test_a_look_stuck_on_a_dead_drive_holds_back_neither_later_looks_nor_the_page_nor_the_shutdown(monkeypatch):
    """poll() checks that paths exist; on a dead drive that call can hang. Every look runs on a thread of its own, so the
    next looks still take what arrives, reading the inbox never waits, and stop() gives up after STOP_WAIT seconds."""
    release = threading.Event()
    entered = threading.Event()

    class Stuck:
        def __init__(self):
            self.calls = 0

        def can_receive(self):
            return True

        def available(self):
            return True

        def display_name(self, who):
            return who

        def poll(self, app_id):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                release.wait(30)  # the first look never comes back
                return []
            return [arrival("F:\\later")] if self.calls == 2 else []

    monkeypatch.setattr(sendto, "STOP_WAIT", 0.3)
    svc = SendTo(module=Stuck(), interval=0.02)
    svc.start()
    try:
        assert entered.wait(5)
        assert wait_for(lambda: svc.entries(True))  # a later look took the hand-over while the first was stuck
        assert [e["path"] for e in svc.entries(True)] == ["F:\\later"]
        assert svc.looking() >= 1
        began = time.monotonic()
        svc.stop()
        assert time.monotonic() - began < 2.0 and not svc.running()
    finally:
        release.set()


def test_stuck_looks_are_capped(monkeypatch):
    release = threading.Event()

    class AllStuck:
        def can_receive(self):
            return True

        def available(self):
            return True

        def poll(self, app_id):
            release.wait(30)
            return []

    monkeypatch.setattr(sendto, "STOP_WAIT", 0.2)
    svc = SendTo(module=AllStuck(), interval=0.01)
    svc.start()
    try:
        assert wait_for(lambda: svc.looking() == sendto.MAX_LOOKS)
        time.sleep(0.15)
        assert svc.looking() == sendto.MAX_LOOKS  # no more than that pile up
        began = time.monotonic()
        svc.stop()
        assert time.monotonic() - began < 2.0
    finally:
        release.set()


def test_the_shared_module_is_not_imported_until_it_is_needed():
    svc = SendTo()
    assert svc._module is None and not svc._loaded
    assert svc.module() is rs
    assert SendTo(module=None).module() is rs  # (None: the default module)


def test_the_launcher_look_follows_the_shortcut(folder):
    svc = service()
    assert svc.can_send() and svc.can_receive()
    (folder / "launcher.lnk").unlink()
    svc._available_at = float("-inf")  # (the 3-second belief is over)
    assert not svc.can_send() and svc.can_receive()


# ---------------------------------------------------------------- sending


def test_a_lora_is_sent_as_a_request_and_the_shortcut_is_opened_by_the_injected_start(folder, tmp_path):
    started = []
    svc = SendTo(module=rs, start=started.append)
    run_file = tmp_path / "out" / "job" / "job_000200.safetensors"
    run_file.parent.mkdir(parents=True)
    run_file.write_bytes(b"x")
    name = svc.send_lora(run_file, "krea2/job_000200.safetensors")
    (request,) = list((folder / "requests").iterdir())
    assert request.name == name
    data = json.loads(request.read_text(encoding="utf-8"))
    assert data["kind"] == "lora" and data["from"] == "rulz-trainer" and data["to"] == "rulz-studio"
    assert data["lora"] == "krea2/job_000200.safetensors"
    assert data["paths"] == [os.path.abspath(str(run_file))]  # the run's own file, not the copy in ComfyUI
    assert started == [folder / "launcher.lnk"]
    assert rs.parse_request(data).kind == "lora"


def test_a_send_that_fails_says_why_and_leaves_no_request(folder, tmp_path):
    def broken(link):
        raise OSError("no explorer")

    svc = SendTo(module=rs, start=broken)
    with pytest.raises(SendToError) as e:
        svc.send_lora(tmp_path / "a.safetensors", "a.safetensors")
    assert "Could not open the launcher" in e.value.text
    assert list((folder / "requests").iterdir()) == []
    (folder / "launcher.lnk").unlink()
    with pytest.raises(SendToError) as e:
        SendTo(module=rs, start=lambda link: None).send_lora(tmp_path / "a.safetensors", "a.safetensors")
    assert "launcher is not set up" in e.value.text


def test_a_run_folder_the_contract_cannot_name_is_found_before_the_copy(folder):
    svc = SendTo(module=rs, start=lambda link: None)
    assert svc.path_problem("F:\\out\\job\\a.safetensors") is None
    assert "cannot be handed over" in svc.path_problem("\\\\server\\share\\a.safetensors")
    assert "Copy to ComfyUI" in svc.path_problem("a.pt")


def test_the_words_both_uis_show():
    assert sendto.ASKED == "Asked the launcher to open this in RulZ Studio"
    assert sendto.added_text("datasets\\cats").startswith("Added datasets\\cats to the datasets ticked for the next run.")
    assert "other datasets and settings are unchanged" in sendto.added_text("x")
