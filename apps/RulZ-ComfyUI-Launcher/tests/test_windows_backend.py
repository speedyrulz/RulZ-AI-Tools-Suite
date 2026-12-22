"""Configurations that run ComfyUI installed on Windows itself: the model, the pure start plan (winlaunch.py),
the Windows argument splitter, and the WSL forms that must stay byte-identical. No process is started here
(see test_windows_instance.py for that)."""
from __future__ import annotations

import hashlib
import json
import ntpath
import subprocess
import sys

import pytest

from rulz_comfy_launcher import ctrlc, rcl, winlaunch
from rulz_comfy_launcher.command import (EXIT_NO_FOLDER, EXIT_NO_GPU, EXIT_NO_MAIN, EXIT_NO_PYTHON, EXIT_NO_SMI,
                                         EXIT_PORT_BUSY, build_launch_script, launch_signature, preview_command,
                                         split_windows, split_words, tail_args, validate)
from rulz_comfy_launcher.model import (BACKEND_WINDOWS, BACKEND_WSL, GPU_AUTO, GPU_CPU, GPU_LEAST, GPU_SELECT,
                                       GpuRef, OptionState, Profile)


# ---------------------------------------------------------------- WSL stays exactly as it was
def _wsl_profiles():
    return {
        "default": Profile(id="p1", name="Default"),
        "select": Profile(id="p2", name="Sel", distro="Ubuntu-24.04", user="jeff", comfy_dir="/home/jeff/ComfyUI",
                          gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa", "RTX 5090"), GpuRef("GPU-bbbb", "RTX 4090")],
                          options={"--preview-method": OptionState(True, "auto")},
                          extra_args="--output-directory '/mnt/d/out dir' --foo"),
        "env": Profile(id="p3", name="Env", env=[["CUDA_HOME", "/usr/local/cuda"], ["PATH", "$CUDA_HOME/bin:$PATH"]],
                       pre_commands="source ~/my-env.sh\necho hi", gpu_mode=GPU_CPU, listen="0.0.0.0"),
        "keep": Profile(id="p4", name="Keep", keep_running=True, gpu_mode=GPU_LEAST, port=8190),
    }


# Taken from the code before Windows configurations existed (launcher 2.0.0).
GOLDEN = {
    "default": ("8b0f5526dde9aac46d0c2c93ef14484047119db8", "ca788166ef8192159dbdb246fe6f82714c49dc92",
                "venv/bin/python main.py --port 8188"),
    "select": ("5fc5808a9401e8b9e3fce27ef0699be8535198a2", "af70e2c7f5adc3f1fb51912325bf7085fe0248a1",
               "CUDA_DEVICE_ORDER=PCI_BUS_ID venv/bin/python main.py --port 8188 --cuda-device 0,1 "
               "--preview-method auto --output-directory '/mnt/d/out dir' --foo"),
    "env": ("4dae42f6b6ebdea097859384f6d1e72acc76c017", "127e9b8cec94a16b1488d5d43eac02b381fddce4",
            "venv/bin/python main.py --port 8188 --listen 0.0.0.0 --cpu"),
    "keep": ("c8162001636fa644e7a9d589f95cf7b1ee6e1db2", "e4c13f8f5fce7d51991ced03ea6ca73be69d5011",
             "CUDA_DEVICE_ORDER=PCI_BUS_ID venv/bin/python main.py --port 8190 --cuda-device '(picked at start)'"),
}


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_wsl_script_signature_and_preview_are_byte_identical(key, catalog):
    profile = _wsl_profiles()[key]
    script_sha, signature, preview = GOLDEN[key]
    assert hashlib.sha1(build_launch_script(profile, catalog).encode()).hexdigest() == script_sha
    assert launch_signature(profile, catalog) == signature
    assert preview_command(profile, catalog, {"GPU-aaaa": 0, "GPU-bbbb": 1}) == preview


def test_wsl_to_dict_only_gains_the_backend_key():
    data = Profile(id="p1", name="Default").to_dict()
    assert data["backend"] == BACKEND_WSL
    assert list(data)[-1] == "backend" and len(data) == 24   # 23 keys in 2.0.0


# ---------------------------------------------------------------- the model
def test_old_files_load_as_wsl():
    old = Profile(name="Old").to_dict()
    del old["backend"]
    p = Profile.from_dict(old)
    assert p.backend == BACKEND_WSL and not p.is_windows
    assert Profile.from_dict({"backend": "macos"}).backend == BACKEND_WSL
    assert Profile.from_dict({"backend": None}).backend == BACKEND_WSL


def test_windows_profile_round_trip_keeps_empty_python_and_no_wsl_defaults():
    p = Profile(name="Win", backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="", keep_running=True)
    again = Profile.from_dict(json.loads(json.dumps(p.to_dict())))
    assert again.is_windows and again.comfy_dir == "C:\\ComfyUI" and again.python == ""
    assert again.keep_running is True   # the saved flag is kept (it is only ignored on Windows)
    bare = Profile.from_dict({"backend": "windows"})
    assert bare.comfy_dir == "" and bare.python == ""


# ---------------------------------------------------------------- the Windows splitter
@pytest.mark.parametrize("text, words", [
    ("--output-directory D:\\out", ["--output-directory", "D:\\out"]),
    ('--output-directory "D:\\my out\\x"', ["--output-directory", "D:\\my out\\x"]),
    ('"C:\\a b\\\\" next', ["C:\\a b\\", "next"]),
    ('a\\\\\\"b', ['a\\"b']),
    ('"a""b"', ['a"b']),
    ('""', [""]),
    ("  a   b  ", ["a", "b"]),
    ("\\\\server\\share\\x", ["\\\\server\\share\\x"]),
])
def test_split_windows(text, words):
    assert split_windows(text) == words
    assert split_words(text, windows=True) == words


def test_split_windows_unclosed_quote():
    with pytest.raises(ValueError):
        split_windows('a "b')
    assert split_windows('a "b c', strict=False) == ["a", "b c"]


@pytest.mark.parametrize("words", [
    ["D:\\out", "a b", 'q"uote', "trail\\", "tr ail\\", "", "\\\\srv\\x", "x\\\\\"y"],
])
def test_split_windows_reverses_list2cmdline(words):
    assert split_windows(subprocess.list2cmdline(words)) == words


def test_tail_args_keep_backslashes_on_windows_only(catalog):
    win = Profile(backend=BACKEND_WINDOWS, extra_args="--output-directory D:\\out")
    wsl = Profile(extra_args="--output-directory D:\\out")
    assert tail_args(win, catalog) == ["--output-directory", "D:\\out"]
    assert tail_args(wsl, catalog) == ["--output-directory", "D:out"]   # POSIX rules, as before


def test_windows_preview_is_windows_quoted(catalog):
    p = Profile(backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="", gpu_mode=GPU_SELECT,
                gpus=[GpuRef("GPU-b")], extra_args='--output-directory "D:\\my out"')
    text = preview_command(p, catalog, {"GPU-b": 1}, python="C:\\ComfyUI\\venv\\Scripts\\python.exe")
    assert text == ('set CUDA_DEVICE_ORDER=PCI_BUS_ID && C:\\ComfyUI\\venv\\Scripts\\python.exe main.py '
                    '--port 8188 --cuda-device 1 --output-directory "D:\\my out"')
    assert preview_command(Profile(backend=BACKEND_WINDOWS, python=""), catalog) == "python.exe main.py --port 8188"


# ---------------------------------------------------------------- validation
def test_validate_windows(catalog):
    ok = Profile(name="W", backend=BACKEND_WINDOWS, comfy_dir="C:\\ComfyUI", python="")
    assert [i for i in validate(ok, catalog) if i.level == "error"] == []
    unc = Profile(name="W", backend=BACKEND_WINDOWS, comfy_dir="\\\\nas\\ai\\ComfyUI")
    assert [i for i in validate(unc, catalog) if i.level == "error"] == []
    linux = Profile(name="W", backend=BACKEND_WINDOWS, comfy_dir="~/ComfyUI")
    assert any("full Windows path" in i.message for i in validate(linux, catalog))
    quote = Profile(name="W", backend=BACKEND_WINDOWS, comfy_dir="C:\\C", extra_args='--x "D:\\y')
    assert any("unclosed quote" in i.message for i in validate(quote, catalog))
    # A backslash before the end is fine on Windows; the same text is fine for WSL too.
    fine = Profile(name="W", backend=BACKEND_WINDOWS, comfy_dir="C:\\C", extra_args="--x D:\\y\\")
    assert not any("quote" in i.message for i in validate(fine, catalog))
    # WSL still needs its python.
    assert any("Python interpreter is empty" in i.message for i in validate(Profile(name="L", python=""), catalog))


# ---------------------------------------------------------------- finding Python
class FakeFs:
    def __init__(self, files=(), dirs=(), listing=None):
        self.files = {ntpath.normcase(ntpath.normpath(f)) for f in files}
        self.dirs = {ntpath.normcase(ntpath.normpath(d)) for d in dirs}
        self.listing = listing or {}

    def isfile(self, path):
        return ntpath.normcase(ntpath.normpath(path)) in self.files

    def isdir(self, path):
        return ntpath.normcase(ntpath.normpath(path)) in self.dirs

    def listdir(self, path):
        return self.listing.get(ntpath.normcase(ntpath.normpath(path)), [])


def test_find_python_venv_then_dot_venv_then_portable():
    fs = FakeFs(files=["C:\\C\\venv\\Scripts\\python.exe", "C:\\C\\.venv\\Scripts\\python.exe"])
    choice = winlaunch.find_python("C:\\C", "", fs.isfile, fs.listdir)
    assert choice.path == "C:\\C\\venv\\Scripts\\python.exe" and not choice.embedded
    fs = FakeFs(files=["C:\\C\\.venv\\Scripts\\python.exe"])
    assert winlaunch.find_python("C:\\C", "", fs.isfile, fs.listdir).path == "C:\\C\\.venv\\Scripts\\python.exe"
    fs = FakeFs(files=["D:\\P\\python_embeded\\python.exe"])
    choice = winlaunch.find_python("D:\\P\\ComfyUI", "", fs.isfile, fs.listdir)
    assert choice.path == "D:\\P\\python_embeded\\python.exe" and choice.embedded
    assert winlaunch.python_args(choice) == ["D:\\P\\python_embeded\\python.exe", "-s"]


def test_find_python_missing_lists_where_it_looked():
    fs = FakeFs()
    choice = winlaunch.find_python("C:\\C", "", fs.isfile, fs.listdir)
    assert not choice.found
    assert choice.looked == ("C:\\C\\venv\\Scripts\\python.exe", "C:\\C\\.venv\\Scripts\\python.exe",
                             "C:\\python_embeded\\python.exe")
    text = winlaunch.python_missing_text(choice, "")
    assert text.startswith("Python was not found. Looked for C:\\C\\venv\\Scripts\\python.exe")


def test_find_python_override_full_or_inside_the_folder():
    fs = FakeFs(files=["E:\\py\\python.exe", "C:\\C\\env\\python.exe"],
                listing={ntpath.normcase("E:\\py"): ["python.exe", "python312._pth"]})
    full = winlaunch.find_python("C:\\C", "E:\\py\\python.exe", fs.isfile, fs.listdir)
    assert full.path == "E:\\py\\python.exe" and full.embedded   # a ._pth file: an embedded Python
    inside = winlaunch.find_python("C:\\C", "env\\python.exe", fs.isfile, fs.listdir)
    assert inside.path == "C:\\C\\env\\python.exe" and not inside.embedded
    missing = winlaunch.find_python("C:\\C", "nope\\python.exe", fs.isfile, fs.listdir)
    assert not missing.found
    assert winlaunch.python_missing_text(missing, "nope\\python.exe") == \
        "Python was not found: C:\\C\\nope\\python.exe"
    # An override is used as given: no fallback to a venv that exists.
    fs2 = FakeFs(files=["C:\\C\\venv\\Scripts\\python.exe"])
    assert not winlaunch.find_python("C:\\C", "other.exe", fs2.isfile, fs2.listdir).found


# ---------------------------------------------------------------- the environment
def test_child_environment_scrubs_and_merges_case_insensitively():
    base = {"PATH": "C:\\Windows", "PYTHONHOME": "x", "PYTHONPATH": "y", "_MEIPASS2": "z", "_PYI_APPLICATION_HOME": "a",
            "QT_PLUGIN_PATH": "b", "QML2_IMPORT_PATH": "c", "Keep": "me"}
    env = winlaunch.child_environment(base, [["Path", "D:\\bin"], ["CUDA_HOME", "%CUDA%"], ["bad name", "v"],
                                             ["MULTI", "a\nb"], ["Keep", "new"]])
    assert env == {"Path": "D:\\bin", "Keep": "new", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                   "CUDA_HOME": "%CUDA%"}


def test_child_environment_drops_the_frozen_launchers_folders_from_path():
    base = {"PATH": 'C:\\App\\_internal;C:\\Windows;"C:\\App\\_internal\\torch\\lib";C:\\App\\_internalx;'}
    env = winlaunch.child_environment(base, [], bundle_dir="C:\\App\\_internal\\")
    assert env["PATH"] == "C:\\Windows;C:\\App\\_internalx;"
    assert winlaunch.child_environment(base, [], bundle_dir="")["PATH"] == base["PATH"]
    # Run from source there is no bundle: PATH is kept.
    assert winlaunch.child_environment(base)["PATH"] == base["PATH"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL search")
def test_bundle_dll_folder_is_cleared_only_while_a_child_starts(monkeypatch, tmp_path):
    import ctypes
    from ctypes import wintypes

    from rulz_comfy_launcher import winjob

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetDllDirectoryW.argtypes = [wintypes.DWORD, wintypes.LPWSTR]
    k32.GetDllDirectoryW.restype = wintypes.DWORD
    k32.SetDllDirectoryW.argtypes = [wintypes.LPCWSTR]
    k32.SetDllDirectoryW.restype = wintypes.BOOL

    def current():
        buffer = ctypes.create_unicode_buffer(32768)
        return buffer.value if k32.GetDllDirectoryW(len(buffer), buffer) else ""

    assert current() == ""   # a test run is not frozen
    with winjob.bundle_dlls_cleared():   # not frozen: nothing is touched
        assert current() == ""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    k32.SetDllDirectoryW(str(tmp_path))
    try:
        with winjob.bundle_dlls_cleared():
            assert current() == ""
            child = subprocess.run([sys.executable, "-c", "import ctypes; b = ctypes.create_unicode_buffer(500); "
                                    "ctypes.windll.kernel32.GetDllDirectoryW(500, b); print(repr(b.value))"],
                                   capture_output=True, text=True, timeout=60)
        assert child.stdout.strip() == "''"
        assert current() == str(tmp_path)
    finally:
        k32.SetDllDirectoryW(None)


# ---------------------------------------------------------------- nvidia-smi
def test_parse_gpu_map():
    text = "0, GPU-aaaa, NVIDIA GeForce RTX 5090\r\n1, GPU-bbbb, NVIDIA GeForce RTX 4090\nnoise\n"
    assert winlaunch.parse_gpu_map(text) == {"GPU-aaaa": (0, "NVIDIA GeForce RTX 5090"),
                                             "GPU-bbbb": (1, "NVIDIA GeForce RTX 4090")}


# ---------------------------------------------------------------- the start plan
SMI = "0, GPU-aaaa, NVIDIA GeForce RTX 5090\n1, GPU-bbbb, NVIDIA GeForce RTX 4090\n"


def _plan(profile, catalog, fs=None, busy=False, smi=(True, SMI), base=None):
    fs = fs or FakeFs(files=["C:\\C\\main.py", "C:\\C\\venv\\Scripts\\python.exe"], dirs=["C:\\C"])
    probes = []

    def port_busy(host, port):
        probes.append((host, port))
        return busy

    plan = winlaunch.plan_start(profile, catalog, base or {"PATH": "C:\\Windows"}, isdir=fs.isdir,
                                isfile=fs.isfile, listdir=fs.listdir, port_busy=port_busy,
                                gpu_query=lambda: smi)
    plan.probes = probes
    return plan


def _win(**kw):
    kw.setdefault("comfy_dir", "C:\\C")
    kw.setdefault("python", "")
    return Profile(name="W", backend=BACKEND_WINDOWS, **kw)


def test_plan_checks_in_order_with_the_launch_script_exit_codes(catalog):
    assert _plan(_win(), catalog, fs=FakeFs()).exit_code == EXIT_NO_FOLDER
    plan = _plan(_win(), catalog, fs=FakeFs(dirs=["C:\\C"]))
    assert plan.exit_code == EXIT_NO_MAIN and plan.lines == ["ERROR: there is no main.py in C:\\C"]
    plan = _plan(_win(port=8301, listen="0.0.0.0"), catalog, busy=True)
    assert plan.exit_code == EXIT_PORT_BUSY and plan.probes == [("127.0.0.1", 8301)]
    assert plan.lines[-1] == "ERROR: port 8301 is already in use. Another ComfyUI may be running on it."
    select = dict(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-bbbb")])
    plan = _plan(_win(**select), catalog, smi=(False, "driver gone"))
    assert plan.exit_code == EXIT_NO_SMI and plan.lines[-1] == "ERROR: nvidia-smi failed: driver gone"
    plan = _plan(_win(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-zzzz")]), catalog)
    assert plan.exit_code == EXIT_NO_GPU and plan.lines[-1] == "ERROR: GPU GPU-zzzz was not found."
    plan = _plan(_win(), catalog, fs=FakeFs(files=["C:\\C\\main.py"], dirs=["C:\\C"]))
    assert plan.exit_code == EXIT_NO_PYTHON and plan.lines[-1].startswith("ERROR: Python was not found.")
    assert plan.argv == []


def test_plan_args_for_each_gpu_mode(catalog):
    py = "C:\\C\\venv\\Scripts\\python.exe"
    auto = _plan(_win(gpu_mode=GPU_AUTO), catalog)
    assert auto.exit_code == 0 and auto.argv == [py, "-u", "main.py", "--port", "8188"] and auto.cwd == "C:\\C"
    assert auto.lines == [f"command: {py} main.py --port 8188"] and "CUDA_DEVICE_ORDER" not in auto.env
    cpu = _plan(_win(gpu_mode=GPU_CPU), catalog)
    assert cpu.argv[-1] == "--cpu"
    sel = _plan(_win(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-bbbb"), GpuRef("GPU-aaaa")]), catalog)
    assert sel.argv[3:] == ["--port", "8188", "--cuda-device", "1,0"]
    assert sel.lines[:2] == ["GPU 1 (PCI bus order): NVIDIA GeForce RTX 4090",
                             "GPU 0 (PCI bus order): NVIDIA GeForce RTX 5090"]
    assert sel.env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    least = _plan(_win(gpu_mode=GPU_LEAST), catalog)   # not resolved before the start: every card
    assert "--cuda-device" not in least.argv
    assert least.lines[0] == 'No card was picked for "Least used GPU", so ComfyUI sees every card.'


def test_plan_cuda_order_wins_over_the_profile_and_env_is_scrubbed(catalog):
    p = _win(gpu_mode=GPU_SELECT, gpus=[GpuRef("GPU-aaaa")],
             env=[["CUDA_DEVICE_ORDER", "FASTEST_FIRST"], ["MY_VAR", "1"]])
    plan = _plan(p, catalog, base={"PATH": "x", "PYTHONPATH": "bad"})
    assert plan.env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and plan.env["MY_VAR"] == "1"
    assert "PYTHONPATH" not in plan.env and plan.env["PYTHONUNBUFFERED"] == "1"


def test_plan_portable_uses_dash_s_and_keeps_backslashes(catalog):
    fs = FakeFs(files=["D:\\P\\ComfyUI\\main.py", "D:\\P\\python_embeded\\python.exe"], dirs=["D:\\P\\ComfyUI"])
    p = _win(comfy_dir='"D:\\P\\ComfyUI"', extra_args="--output-directory D:\\out")
    plan = _plan(p, catalog, fs=fs)
    assert plan.argv == ["D:\\P\\python_embeded\\python.exe", "-s", "-u", "main.py", "--port", "8188",
                         "--output-directory", "D:\\out"]
    assert "--windows-standalone-build" not in plan.argv


# ---------------------------------------------------------------- the signature of a Windows configuration
def test_windows_signature_follows_what_a_windows_start_uses(catalog):
    p = _win()
    sig = launch_signature(p, catalog)
    for change in (dict(distro="Other"), dict(user="x"), dict(pre_commands="echo"), dict(keep_running=True)):
        q = p.snapshot()
        for k, v in change.items():
            setattr(q, k, v)
        assert launch_signature(q, catalog) == sig, change
    for change in (dict(comfy_dir="D:\\C"), dict(python="x.exe"), dict(port=9000), dict(extra_args="--x"),
                   dict(env=[["A", "1"]]), dict(gpu_mode=GPU_CPU)):
        q = p.snapshot()
        for k, v in change.items():
            setattr(q, k, v)
        assert launch_signature(q, catalog) != sig, change
    wsl = p.snapshot()
    wsl.backend = BACKEND_WSL
    assert launch_signature(wsl, catalog) != sig


# ---------------------------------------------------------------- the Ctrl+C helper behind rcl
def test_rcl_passes_the_hidden_option_to_the_helper(monkeypatch):
    seen = []
    monkeypatch.setattr(ctrlc, "send_ctrl_c", lambda pid: seen.append(pid) or 0)
    assert rcl.main(["--send-ctrl-c", "1234"]) == 0 and seen == [1234]
    assert rcl.main(["--send-ctrl-c", "x"]) == ctrlc.EXIT_BAD_ARGS
    assert rcl.main(["--send-ctrl-c"]) == ctrlc.EXIT_BAD_ARGS and seen == [1234]


def test_helper_command_from_source_uses_console_python():
    command = ctrlc.helper_command(42)
    assert command[-2:] == ["--send-ctrl-c", "42"]
    assert command[1].endswith("rcl_main.py")
    assert not command[0].lower().endswith("pythonw.exe")
