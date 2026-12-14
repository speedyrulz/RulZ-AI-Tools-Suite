"""Runs inside the RulZ AI Trainer's own Python (standard library plus the trainer's own modules).

    python _trainer_helper.py validate <trainer_root> <config.yaml>
    python _trainer_helper.py queue <trainer_root> <config.yaml> <label>
    python _trainer_helper.py comfy-target <trainer_root> <src.safetensors> <arch> <filename>
    python _trainer_helper.py comfy-copy <trainer_root> <src> <target> <new|replace|keep_both>

Prints one line for the caller and exits 0 (fine) or 1 (refused). The trainer's code does every read and write, so the
formats stay owned by the trainer. The two comfy-* commands print exactly one JSON object and never load a TrainConfig.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

COMFY_MISSING = "Copy to ComfyUI needs RulZ AI Trainer 4.14.0 or newer."
COMFY_NO_FOLDER = ("No ComfyUI folder set. Set it once with Copy to ComfyUI in RulZ AI Trainer, or install ComfyUI "
                   "through the RulZ ComfyUI Launcher.")


def _launcher_config_path():
    # mirrors JobFiles.launcher_config_path in apps/RulzTrainer/webui.py (webui.py is too heavy to import)
    return Path(os.environ.get("APPDATA") or Path.home()) / "RulZ ComfyUI Launcher" / "config.json"


def _wsl_user(distro):
    # mirrors JobFiles.wsl_user in apps/RulzTrainer/webui.py
    try:
        proc = subprocess.run(["wsl", "-d", distro, "whoami"], capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    name = proc.stdout.decode("utf-8", errors="replace").strip() if proc.returncode == 0 else ""
    return name if re.fullmatch(r"[A-Za-z0-9._-]+", name) else None


def _emit(obj):
    print(json.dumps(obj))
    return 0 if obj.get("ok") else 1


def _comfy_module(root):
    sys.path.insert(0, str(root))
    try:
        from rulztrainer import comfycopy
    except Exception:  # noqa: BLE001
        return None
    return comfycopy


def _source_problem(src):
    p = Path(src)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        return "The checkpoint to copy must be an existing .safetensors file."
    return ""


def comfy_target(argv):
    root, src, arch, filename = Path(argv[2]), argv[3], argv[4], argv[5]
    cc = _comfy_module(root)
    if cc is None:
        return _emit({"ok": False, "message": COMFY_MISSING})
    problem = _source_problem(src)
    if problem:
        return _emit({"ok": False, "message": problem})
    try:
        settings = cc.load_settings(root / ".rulz_settings.json")
        folder, found_by = (settings.get("comfy_loras") or "").strip(), "trainer"
        if not folder:
            found = cc.detect(_launcher_config_path(), _wsl_user)
            folder, found_by = (found[0] if found else ""), "launcher"
        if not folder:
            return _emit({"ok": False, "message": COMFY_NO_FOLDER})
        target = cc.target_path(folder, arch, filename, settings.get("comfy_subfolders", True))
        if not target.exists():
            state = "new"
        else:
            state = "same" if cc.same_file(src, target) else "differs"
        return _emit({"ok": True, "state": state, "target": str(target), "folder": str(folder),
                      "found_by": found_by, "note": cc.family_note(arch) or ""})
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"{type(e).__name__}: {e}"})


def _place_no_clobber(tmp, final):
    """Move tmp to final, raising FileExistsError (and leaving tmp) when final exists. Windows' rename refuses an
    existing name; on POSIX rename would replace it, so a hard link (which refuses one) is used, with a checked rename
    only where the file system has no hard links."""
    if os.name == "nt":
        os.rename(tmp, final)
        return
    try:
        os.link(tmp, final)
    except FileExistsError:
        raise
    except OSError:
        if os.path.lexists(final):
            raise FileExistsError(str(final))
        os.rename(tmp, final)
        return
    os.unlink(tmp)


def comfy_copy(argv):
    root, src, target, how = Path(argv[2]), argv[3], argv[4], argv[5]
    cc = _comfy_module(root)
    if cc is None:
        return _emit({"ok": False, "message": COMFY_MISSING})
    problem = _source_problem(src)
    if problem:
        return _emit({"ok": False, "message": problem})
    if how not in ("new", "replace", "keep_both"):
        return _emit({"ok": False, "message": f"Unknown copy mode {how}."})
    try:
        if how == "replace":
            final = Path(target)
            return _emit({"ok": True, "result": cc.copy_lora(src, final, overwrite=True), "target": str(final)})
        final = Path(target)
        if final.exists() and cc.same_file(src, final):
            return _emit({"ok": True, "result": "same", "target": str(final)})
        # new / keep_both: copy to a file of our own, then put it in place in one step that refuses a name already
        # taken, so a file that appears meanwhile (another tab, the trainer's own copy) is never replaced
        tmp = final.with_name(f"{final.name}.{os.getpid()}.copying")
        try:
            cc.copy_lora(src, tmp, overwrite=True)
            for _ in range(20):
                if how == "keep_both":
                    final = cc.free_name(Path(target))
                try:
                    _place_no_clobber(tmp, final)
                    return _emit({"ok": True, "result": "copied", "target": str(final)})
                except FileExistsError:
                    if how != "keep_both":
                        if cc.same_file(src, final):
                            return _emit({"ok": True, "result": "same", "target": str(final)})
                        raise
            return _emit({"ok": False, "message": "Could not find a free file name."})
        finally:
            if tmp.exists():
                tmp.unlink()
    except FileExistsError:
        return _emit({"ok": False, "message": "A different file already has that name."})
    except OSError as e:
        return _emit({"ok": False, "message": f"Could not copy: {e}"})
    except Exception as e:  # noqa: BLE001
        return _emit({"ok": False, "message": f"{type(e).__name__}: {e}"})


def main(argv):
    if len(argv) >= 6 and argv[1] == "comfy-target":
        return comfy_target(argv)
    if len(argv) >= 6 and argv[1] == "comfy-copy":
        return comfy_copy(argv)
    if argv[1] in ("comfy-target", "comfy-copy"):
        return _emit({"ok": False, "message": "Missing arguments."})
    command, root, cfg_path = argv[1], Path(argv[2]), argv[3]
    sys.path.insert(0, str(root))
    try:
        from rulztrainer.config import TrainConfig
    except Exception as e:  # noqa: BLE001
        print(f"Could not import the trainer from {root}: {type(e).__name__}: {e}")
        return 1
    try:
        cfg = TrainConfig.load(cfg_path)
        cfg.validate()
    except Exception as e:  # noqa: BLE001
        print(f"{type(e).__name__}: {e}")
        return 1
    if command == "validate":
        print(f"Valid: {cfg.job_name or '(no job name)'} on {getattr(cfg, 'model_arch', '?')}")
        return 0
    if command == "queue":
        from rulztrainer.train_queue import TrainQueue

        queue = TrainQueue(root / "output" / "_queue.json")
        entry = queue.add(cfg.to_dict(), argv[4] if len(argv) > 4 else "")
        print(f"Queued {entry['job']} (id {entry['id']}) in {root / 'output' / '_queue.json'}")
        return 0
    print(f"Unknown command {command}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
