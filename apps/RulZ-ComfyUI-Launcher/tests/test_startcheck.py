"""The drive and folder check. The generated script runs in a real bash with temporary folders, links and a
stand-in mounts file; wsl.exe is never started and Windows is a fake."""
from __future__ import annotations

import base64
import os
import random
import sys
import time

import pytest

from conftest import BASH, needs_bash
from rulz_comfy_launcher import startcheck as sc
from rulz_comfy_launcher.startcheck import (
    DRIVE_NOT_MOUNTED, FOLDER_MISSING, LOW_SPACE, Request, Target, WindowsFs, findings, group,
    mounts_a_drive, read_once,
)

linux_only = pytest.mark.skipif(sys.platform == "win32" or BASH is None,
                                reason="needs Linux bash, stat, realpath and timeout")


def req(targets, comfy="/tmp", key="a", **kwargs):
    return Request(key, comfy, tuple(targets), **kwargs)


def out(path, label="output folder", kind="output", **kwargs):
    return Target(label, path, kind, **kwargs)


def record(number=0, exists=1, is_dir=1, parent=1, drive="-", mounted="-", free=10 ** 12, total=10 ** 13,
           device="5", path="/x"):
    encoded = base64.b64encode(path.encode()).decode()
    return f"RCLSC1 {number} {exists} {is_dir} {parent} {drive} {mounted} {free} {total} {device} {encoded} END\n"


def kinds(found, key="a"):
    return [f.kind for f in found[key]]


def mounts_file(tmp_path, *points):
    file = tmp_path / "mounts"
    lines = ["rootfs / ext4 rw 0 0"]
    for point in points:
        escaped = point.replace("\\", "\\134").replace(" ", "\\040").replace("\t", "\\011")
        lines.append(f"X:\\134 {escaped} 9p rw 0 0")
    file.write_text("\n".join(lines) + "\n")
    return str(file)


def look(requests, **kwargs):
    kwargs.setdefault("command", [BASH, "-s"])
    kwargs.setdefault("timeout_seconds", 15)
    return read_once(requests, **kwargs)


# -- findings from records ------------------------------------------------------------
def test_unmounted_drive_refuses_and_hides_the_rest():
    request = req([out("/mnt/f/output")])
    raw = record(exists=0, is_dir=0, parent=0, drive="f", mounted=0, free=1, path="/mnt/f/output")
    [finding] = findings([request], raw)["a"]
    assert finding.kind == DRIVE_NOT_MOUNTED and finding.refusal and finding.key == "drive:F"
    assert "Drive F: is not mounted in WSL" in finding.text and "/mnt/f/output" in finding.text
    assert "wsl --shutdown" in finding.text and "mount -t drvfs F: /mnt/f" in finding.text


def test_one_drive_finding_per_drive_and_request():
    requests = [req([out("/mnt/f/o"), out("/mnt/f/t", "temp folder", "temp"), out("/mnt/g/i")]),
                req([out("/mnt/f/o")], key="b")]
    raw = "".join(record(i, 0, 0, 0, d, 0) for i, d in enumerate("ffgf"))
    found = findings(requests, raw)
    assert [f.key for f in found["a"]] == ["drive:F", "drive:G"]
    assert [f.key for f in found["b"]] == ["drive:F"]


@pytest.mark.parametrize("mounted", ["1", "?", "-"])
def test_no_drive_finding_unless_surely_unmounted(mounted):
    assert findings([req([out("/mnt/f/o")])], record(drive="f", mounted=mounted))["a"] == []


def test_mount_command_makes_it_a_warning():
    request = req([out("/mnt/f/o")], pre_commands="sudo mount -t drvfs F: /mnt/f")
    [finding] = findings([request], record(drive="f", mounted=0))["a"]
    assert finding.kind == DRIVE_NOT_MOUNTED and not finding.refusal
    assert "start commands of this configuration mount a drive" in finding.text
    assert "wsl --shutdown" not in finding.text


@pytest.mark.parametrize("text", [
    "mount /mnt/f", "sudo mount -t drvfs F: /mnt/f", "sudo -u root mount -a", "/usr/bin/mount --all",
    "mountpoint -q /mnt/f || sudo mount -t drvfs F: /mnt/f", "if ! timeout 5 mount /mnt/f; then echo no; fi",
    "cd ~ && mount.drvfs F: /mnt/f", "sudo mount \\\n  -t drvfs F: /mnt/f", "A=1 mount \"$MP\" 2>/dev/null",
    "echo pw | sudo -S mount /mnt/f", "true; (mount /mnt/f)",
    "wsl.exe -u root mount -t drvfs F: /mnt/f", "wsl.exe -d Ubuntu -u root -e mount /mnt/f",
    "/mnt/c/Windows/System32/wsl.exe --user root -- mount -a", "sudo mount.cifs //nas/share /mnt/z -o ro",
    "sshfs u@h:/d /mnt/z", "rclone mount r: /mnt/g --daemon", "sudo sh -c 'mount -t drvfs F: /mnt/f'",
    "bash -lc 'cd / && sudo mount /mnt/f'",
])
def test_mount_commands(text):
    assert mounts_a_drive(text)


@pytest.mark.parametrize("text", [
    "", "# sudo mount /mnt/f", "echo 'mount /mnt/f'", 'echo "please; mount /mnt/f"', "mount",
    "mount | grep drvfs", "mount -l -t drvfs", "umount /mnt/f", "source ~/mount.sh", "./mount-f.sh",
    "export MOUNT=1", "mountpoint /mnt/f", "mount 2>/dev/null", "echo 'open quote mount /x",
    "wsl.exe -u root umount /mnt/f", "wsl.exe -l", "rclone copy a: /mnt/g", "sh -c 'echo mount /mnt/f'",
    "bash mount.sh -c 'mount /mnt/f'", "sh -c", "wsl.exe -u",
])
def test_not_mount_commands(text):
    assert not mounts_a_drive(text)


def test_missing_folders():
    targets = [out("o"), Target("temp folder", "t", "temp"), Target("models folder", "m", "models"),
               Target("input folder", "i", "input"), Target("input folder", "d", "input", created=True)]
    raw = "".join(record(i, 0, 0, 1, path=f"/c/{t.path}") for i, t in enumerate(targets))
    found = findings([req(targets)], raw)["a"]
    assert [f.path for f in found] == ["/c/m", "/c/i"]
    assert all(f.kind == FOLDER_MISSING and not f.refusal for f in found)


def test_the_temp_folder_is_made_with_all_above_it():
    raw = record(exists=0, is_dir=0, parent=0)
    assert findings([req([Target("temp folder", "t", "temp")])], raw)["a"] == []


def test_a_refusal_says_that_scripts_are_not_seen():
    target = [out("/mnt/f/o")]
    raw = record(drive="f", mounted=0)
    [plain] = findings([req(target)], raw)["a"]
    [script] = findings([req(target, pre_commands="~/drives.sh")], raw)["a"]
    assert plain.refusal and script.refusal
    assert "script" not in plain.text and "write the mount command itself" in script.text


def test_created_folder_without_parent_is_missing():
    [finding] = findings([req([out("o")])], record(exists=0, is_dir=0, parent=0))["a"]
    assert finding.kind == FOLDER_MISSING and finding.text == "The output folder /x does not exist."


def test_file_and_unknown():
    [finding] = findings([req([out("o")])], record(is_dir=0))["a"]
    assert "is not a folder" in finding.text
    assert findings([req([out("o")])], record(exists="?", is_dir=0, parent=0))["a"] == []


def test_low_space_once_per_drive_and_only_for_written_folders():
    gb = 1024 ** 3
    targets = [out("/mnt/f/o"), Target("temp folder", "/mnt/f/t", "temp"), out("/home/o"),
               Target("temp folder", "/home/t", "temp"), Target("models folder", "/mnt/g/m", "models")]
    raw = (record(0, drive="f", mounted=1, free=5 * gb, path="/mnt/f/o")
           + record(1, drive="f", mounted=1, free=5 * gb, path="/mnt/f/t")
           + record(2, free=5 * gb, device="7", path="/home/o")
           + record(3, free=5 * gb, device="7", path="/home/t")
           + record(4, drive="g", mounted=1, free=gb, path="/mnt/g/m"))
    found = findings([req(targets)], raw)["a"]
    assert [f.kind for f in found] == [LOW_SPACE, LOW_SPACE]
    assert found[0].key == "space:F:" and "drive F:" in found[0].text and "5.0 GB" in found[0].text
    assert not found[1].refusal
    assert findings([req(targets)], raw, low_gb=0)["a"] == []
    assert findings([req(targets)], raw, low_gb=4)["a"] == []


def test_key_does_not_change_with_the_numbers():
    request = req([out("/o")])
    assert (findings([request], record(free=1))["a"][0].key
            == findings([request], record(free=2000))["a"][0].key)


@pytest.mark.parametrize("raw", [
    "", "junk\n", "wsl: There is no distribution with the supplied name.\n", "RCLSC1 0 1 1\n",
    record(0, 0, 0, 0, "f", 0).replace(" END\n", ""), record(0, 0, 0, 0, "f", 0)[:30],
    record(99, 0, 0, 0, "f", 0), "RCLSC1 0 0 0 0 f 0 1 1 1 !!!! END\n", None,
])
def test_junk_gives_nothing(raw):
    assert findings([req([out("o")])], raw) == {"a": []}


def test_half_an_answer_gives_the_complete_records():
    request = req([out("/mnt/f/o"), out("/mnt/g/o")])
    raw = record(0, 0, 0, 0, "f", 0) + record(1, 0, 0, 0, "g", 0)[:25]
    assert [f.key for f in findings([request], raw)["a"]] == ["drive:F"]


def test_grouping_and_refused_calls():
    requests = [req([out("o")], key="a"), req([out("o")], key="b", distro="U"),
                req([out("o")], key="c"), req([out("o")], key="w", windows=True)]
    assert [[r.key for r in g] for g in group(requests)] == [["a", "c"], ["b"], ["w"]]
    assert read_once(requests) == ""
    assert read_once([]) == ""
    assert read_once([req([out("o")])], 0) == ""
    assert read_once([req([out("")])]) == ""


def test_no_program_and_failing_program():
    assert read_once([req([out("o")])], 2, command=["/no/such/program"]) == ""
    raw = read_once([req([out("o")])], 5, command=[sys.executable, "-c", "import sys; sys.exit(3)"])
    assert findings([req([out("o")])], raw) == {"a": []}


def test_default_command_is_one_wsl_call(monkeypatch):
    seen = []
    monkeypatch.setattr(sc, "_run", lambda command, script, timeout, env: seen.append((command, script)) or "")
    read_once([req([out("o")], distro="Ubuntu", user="me"), req([out("p")], key="b", distro="Ubuntu", user="me")])
    [(command, script)] = seen
    assert command[1:] == ["-d", "Ubuntu", "-u", "me", "--exec", "bash", "-s"]
    assert "rsc 0 /tmp/o" in script and "rsc 1 /tmp/p" in script


# -- the script in a real bash --------------------------------------------------------
NASTY = ["plain", "with space", "it's", 'say "hi"', "-dash", "--", "new\nline", "tab\there", "uni é € 中",
         "$(echo pwned)", "`echo pwned`", "$HOME", "a;b&c|d>e", "back\\slash", "~x", "*", "[a]?", "END",
         "x\nRCLSC1 0 0 0 0 f 0 1 1 1 eA== END", "trail\\"]


@linux_only
def test_nasty_names_come_back_exactly(tmp_path):
    rng = random.Random(1)
    alphabet = "ab -'\"$`\\;&|*?()[]{}<>!#~=%\n\té"
    names = list(NASTY)
    while len(names) < 60:
        name = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))).strip()
        if name not in ("", ".", "..") and name not in names:
            names.append(name)
    for name in names[::2]:
        (tmp_path / name).mkdir()
    # Each relative to the ComfyUI folder and, for every other one, as a full path.
    targets = [out(name if i % 4 < 2 else str(tmp_path / name)) for i, name in enumerate(names)]
    request = req(targets, comfy=str(tmp_path))
    records = sc._parse(look([request], path_timeout=10))
    assert len(records) == len(names)
    for i, name in enumerate(names):
        assert records[i].path == os.path.join(os.path.realpath(tmp_path), name), repr(name)
        assert records[i].is_dir == (i % 2 == 0)
    assert not (tmp_path / "pwned").exists()


@linux_only
def test_nasty_comfy_folder_home_and_links(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "ho me"))
    comfy = tmp_path / "ho me" / "Com'fy\nUI"
    (comfy / "real").mkdir(parents=True)
    (comfy / "link").symlink_to(comfy / "real")
    (comfy / "file").write_text("x")
    (comfy / "gone").symlink_to("/mnt/q/elsewhere")
    targets = [out("link"), out("~/ho"), out("~"), out("file"), out("gone"), out("new/deep")]
    request = req(targets, comfy="~/Com'fy\nUI")
    records = sc._parse(look([request], mounts=mounts_file(tmp_path)))
    real = os.path.realpath(comfy)
    assert records[0].path == real + "/real" and records[0].is_dir
    assert records[1].path == os.path.realpath(tmp_path / "ho me" / "ho")
    assert records[2].path == os.path.realpath(tmp_path / "ho me")
    assert records[3].exists == "1" and not records[3].is_dir
    assert records[4].path == "/mnt/q/elsewhere" and records[4].drive == "q" and records[4].mounted == "0"
    assert records[5].exists == "0" and not records[5].parent_is_dir
    assert records[0].free > 0 and records[0].total >= records[0].free and records[5].free > 0


@linux_only
def test_mount_points(tmp_path):
    targets = [out(p) for p in ("/mnt/q/o", "/mnt/r", "/mnt/s/a b/o", "/mnt/s/other", "/mnt/long/o",
                                "/mnt/Q/o", "/mnt/t/o")]
    mounts = mounts_file(tmp_path, "/mnt/q", "/mnt/s/a b", "/mnt/tt")
    records = sc._parse(look([req(targets)], mounts=mounts))
    assert [(records[i].drive, records[i].mounted) for i in range(7)] == [
        ("q", "1"), ("r", "0"), ("s", "1"), ("s", "0"), ("", "-"), ("Q", "0"), ("t", "0")]


@linux_only
@pytest.mark.parametrize("name", ["missing", "empty"])
def test_unreadable_mounts_never_refuse(tmp_path, name):
    (tmp_path / "empty").write_text("")
    request = req([out("/mnt/q/o", kind="models")])
    found = findings([request], look([request], mounts=str(tmp_path / name)))
    assert DRIVE_NOT_MOUNTED not in kinds(found)


@linux_only
def test_real_end_to_end(tmp_path):
    (tmp_path / "models").mkdir()
    request = req([out("output"), Target("models folder", "models", "models"),
                   Target("custom nodes folder", "nodes", "custom_nodes"), out("/mnt/q/out")],
                  comfy=str(tmp_path))
    found = findings([request], look([request], mounts=mounts_file(tmp_path)), low_gb=10 ** 9)["a"]
    assert [f.kind for f in found] == [LOW_SPACE, FOLDER_MISSING, DRIVE_NOT_MOUNTED]


def fake_tool(tmp_path, monkeypatch, name, body):
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    tool = folder / name
    # bash, not sh: dash would drop the exported function on the way through.
    tool.write_text("#!/bin/bash\n" + body)
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


@linux_only
@pytest.mark.parametrize("ignore_term", [False, True])
def test_a_hanging_path_does_not_hold_the_others_back(tmp_path, monkeypatch, ignore_term):
    trap = "trap '' TERM\n" if ignore_term else ""
    fake_tool(tmp_path, monkeypatch, "stat",
              f'for a; do case $a in *HANG*) {trap}exec sleep 20;; esac; done\nexec /usr/bin/stat "$@"\n')
    (tmp_path / "HANG").mkdir()
    (tmp_path / "ok").mkdir()
    request = req([out("HANG"), out("ok")], comfy=str(tmp_path))
    start = time.monotonic()
    raw = look([request], path_timeout=1, timeout_seconds=15)
    assert time.monotonic() - start < 8
    assert list(sc._parse(raw)) == [1]


@linux_only
def test_the_overall_limit_keeps_what_had_arrived(tmp_path, monkeypatch):
    # As with a process stuck in the kernel: the per-path limit does not help.
    fake_tool(tmp_path, monkeypatch, "timeout", 'shift 3\nexec "$@"\n')
    fake_tool(tmp_path, monkeypatch, "stat",
              'for a; do case $a in *HANG*) exec sleep 6;; esac; done\nexec /usr/bin/stat "$@"\n')
    (tmp_path / "HANG").mkdir()
    (tmp_path / "ok").mkdir()
    request = req([out("HANG"), out("ok")], comfy=str(tmp_path))
    start = time.monotonic()
    raw = look([request], timeout_seconds=2)
    assert time.monotonic() - start < 4
    assert list(sc._parse(raw)) == [1]


@needs_bash
def test_a_program_that_never_answers():
    start = time.monotonic()
    assert read_once([req([out("o")])], 0.5, command=[sys.executable, "-c", "import time; time.sleep(30)"]) == ""
    assert time.monotonic() - start < 3


# -- Windows --------------------------------------------------------------------------
GB = 1024 ** 3


def fake_fs(dirs, files=(), drives=("C",), free=500 * GB, real=None, slow=()):
    dirs = {d.lower() for d in dirs} | {f"{d}:\\".lower() for d in drives}
    files = {f.lower() for f in files}

    def exists(path):
        if any(s in path for s in slow):
            time.sleep(5)
        return path.lower() in dirs | files

    return WindowsFs(exists=exists, isdir=lambda p: p.lower() in dirs, realpath=real or (lambda p: p),
                     usage=lambda p: (1000 * GB, 1000 * GB - free, free), device=lambda p: 1)


def win(targets, fs, comfy="C:\\ComfyUI", low_gb=20, **kwargs):
    request = req(targets, comfy=comfy, windows=True, **kwargs)
    return findings([request], read_once([request], 10, windows_fs=fs), low_gb)["a"]


def test_windows_missing_drive_folder_and_space():
    fs = fake_fs(["C:\\ComfyUI"], free=GB)
    found = win([out("F:\\out"), out("F:/temp", "temp folder", "temp"),
                 Target("models folder", "models", "models"), out("output")], fs, pre_commands="mount -a")
    assert [f.kind for f in found] == [DRIVE_NOT_MOUNTED, FOLDER_MISSING, LOW_SPACE]
    assert found[0].refusal and found[0].text.startswith("Drive F: does not exist")
    assert "WSL" not in found[0].text and found[1].path == "C:\\ComfyUI\\models"
    assert "drive C:" in found[2].text


def test_windows_paths():
    fs = fake_fs(["C:\\ComfyUI", "C:\\out"], files=["C:\\file"])
    assert win([out("\\out"), out('"C:\\out"')], fs) == []
    assert [f.kind for f in win([out("C:\\file")], fs)] == [FOLDER_MISSING]
    # Not looked at: a share, a path on another drive's current folder, nothing.
    assert win([out("\\\\nas\\share\\o"), out("//nas/share"), out("F:out"), out("")], fs) == []
    assert win([out("o")], fs, comfy="\\\\nas\\ComfyUI") == []


def test_windows_resolved_links():
    fs = fake_fs(["C:\\ComfyUI"], real=lambda p: "\\\\?\\F:\\out" if p.endswith("output") else p)
    [finding] = win([out("output")], fs)
    assert finding.kind == DRIVE_NOT_MOUNTED and "Drive F:" in finding.text
    # A volume without a letter: the user's path stays, and its space is looked at.
    fs = fake_fs(["C:\\ComfyUI", "C:\\ComfyUI\\models", "C:\\ComfyUI\\output"], free=GB,
                 real=lambda p: "\\\\?\\Volume{1b2c}\\" + p.rsplit("\\", 1)[-1])
    [finding] = win([Target("models folder", "models", "models"), out("output")], fs)
    assert finding.kind == LOW_SPACE and finding.path == "C:\\ComfyUI\\output"
    # A mapped drive resolves to its share: the letter the user wrote stays.
    fs = fake_fs(["Z:\\out"], drives=("C", "Z"), real=lambda p: "\\\\nas\\share\\out")
    assert win([out("Z:\\out")], fs) == []


def test_windows_slow_and_failing_paths():
    fs = fake_fs(["C:\\ComfyUI"], slow=("slow",))
    start = time.monotonic()
    request = req([out("slow", kind="models"), out("gone", kind="models")], comfy="C:\\ComfyUI", windows=True)
    found = findings([request], read_once([request], 1, windows_fs=fs))["a"]
    assert time.monotonic() - start < 3
    assert [f.path for f in found] == ["C:\\ComfyUI\\gone"]

    def broken(path):
        raise OSError("no")

    assert win([out("o")], WindowsFs(exists=broken)) == []
