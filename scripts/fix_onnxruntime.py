"""Keep one onnxruntime in the trainer's Python: the GPU build, whole. install.sh and install.bat run it after the
requirements.

insightface 1.0 and later (2026) ask for the CPU build `onnxruntime`, and requirements.txt asks for `onnxruntime-gpu`.
Both wheels write the same onnxruntime/ package folder, so with both installed their files are mixed and the import
fails ("cannot import name 'set_default_logger_callback' from 'onnxruntime.capi._pybind_state'"): face scoring is then
off. With onnxruntime-gpu installed and the CPU build beside it (or an import that fails), this uninstalls both and
installs the same onnxruntime-gpu version again without its dependencies (they are installed already), once a dry run
has shown the install can be done (else it changes nothing). Nothing else is touched, and an install without
onnxruntime-gpu (the CPU build alone, say) is left as it is. Every install brings the
CPU build back (insightface asks for it), so every install repairs it again; run on its own, it repairs an existing
install.

    python scripts/fix_onnxruntime.py            # fixes the Python that runs it
    python scripts/fix_onnxruntime.py --uv uv    # uninstalls and installs with uv (vast.ai's images), pip when it fails

Exit status 1 when it is still not right afterwards (both builds installed, or an import that fails: the installers
then warn), else 0.
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from importlib import metadata

CPU, GPU = "onnxruntime", "onnxruntime-gpu"
# a fresh Python: this one may hold a half-imported copy, and the files change under it
CHECK = "import onnxruntime as o; print(', '.join(o.get_available_providers()))"


def installed(name: str, path: list[str] | None = None) -> str | None:
    """The installed version of the distribution `name` (onnxruntime_gpu and onnxruntime-gpu are one name), or None.
    path: the folders to look in (this Python's sys.path when None)."""
    found = metadata.distributions(name=name) if path is None else metadata.distributions(name=name, path=list(path))
    for dist in found:
        return dist.version
    return None


def import_check(python: str, run=subprocess.run) -> tuple[bool, str]:
    """Whether `import onnxruntime` works in a new `python`, and its execution providers or the error's last line."""
    try:
        r = run([python, "-c", CHECK], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return False, str(e)
    if r.returncode == 0:
        return True, (r.stdout or "").strip() or "no providers listed"
    err = (r.stderr or "").strip().splitlines()
    return False, err[-1] if err else f"exit status {r.returncode}"


def tools(python: str, uv: str | None) -> list[tuple[str, list[str], list[str]]]:
    """(name, uninstall command without its packages, install command without its package) for each installer, in
    the order they are tried: uv first when it was given, pip next."""
    out = []
    if uv:
        out.append(("uv", [uv, "pip", "uninstall", "--python", python],
                    [uv, "pip", "install", "--python", python, "--no-deps", "--reinstall"]))
    out.append(("pip", [python, "-m", "pip", "uninstall", "-y"],
                [python, "-m", "pip", "install", "--no-deps", "--force-reinstall"]))
    return out


def first_that_works(commands: list[tuple[str, list[str]]], run=subprocess.run) -> bool:
    """Runs each (installer, command) until one exits 0 (its output shown as it goes). False when none did."""
    for name, cmd in commands:
        print(f"   {name}: {' '.join(cmd)}", flush=True)
        try:
            if run(cmd).returncode == 0:
                return True
        except OSError as e:
            print(f"   {name} could not run: {e}", flush=True)
    return False


def repair(python: str, cpu: str | None, gpu: str, uv: str | None, run=subprocess.run) -> bool:
    """Uninstalls onnxruntime (when there) and onnxruntime-gpu, then installs onnxruntime-gpu `gpu` alone (any
    version when that one cannot be had any more). Nothing is uninstalled before a dry run shows that the install can
    be done (the package index answers, a wheel for this Python exists): without one, a working import (one build's
    files won throughout) would be left with no onnxruntime at all. True when an install went through."""
    ways = tools(python, uv)
    specs = [f"{GPU}=={gpu}", GPU]
    while specs and not first_that_works([(name, install + ["--dry-run", specs[0]]) for name, _, install in ways], run):
        specs.pop(0)
    if not specs:
        print("   onnxruntime-gpu cannot be installed now (no package index, or no wheel for this Python): "
              "nothing was uninstalled", flush=True)
        return False
    packages = ([CPU] if cpu else []) + [GPU]
    if not first_that_works([(name, uninstall + packages) for name, uninstall, _ in ways], run):
        print("   onnxruntime could not be uninstalled", flush=True)
        return False
    for spec in specs:  # (the dry run's, then any version)
        if first_that_works([(name, install + [spec]) for name, _, install in ways], run):
            return True
    print("   onnxruntime-gpu could not be installed again", flush=True)
    return False


def main(argv: list[str] | None = None, *, run=subprocess.run, find=installed, python: str | None = None) -> int:
    ap = argparse.ArgumentParser(description="Keep one onnxruntime in this Python: the GPU build, whole.")
    ap.add_argument("--uv", default="", help="uv to uninstall and install with (pip when it fails)")
    args = ap.parse_args(argv)
    python = python or sys.executable
    gpu = find(GPU)
    if gpu is None:
        print("onnxruntime: no onnxruntime-gpu installed, nothing to do")
        return 0
    cpu = find(CPU)
    ok, info = import_check(python, run)
    if cpu is None and ok:
        print(f"onnxruntime: onnxruntime-gpu {gpu} alone (providers: {info})")
        return 0
    if cpu is not None:
        why = (f"the CPU build onnxruntime {cpu} is installed beside onnxruntime-gpu {gpu} (insightface asks for it) "
               f"and they overwrite each other's files")
    else:
        why = f"onnxruntime-gpu {gpu} does not import ({info})"
    print(f"onnxruntime: {why}: installing onnxruntime-gpu {gpu} alone again", flush=True)
    repaired = repair(python, cpu, gpu, args.uv or None, run)
    importlib.invalidate_caches()  # (importlib.metadata keeps what it read of site-packages until then)
    ok, info = import_check(python, run)
    left = [n for n in (CPU, GPU) if find(n) is not None]
    if ok and left == [GPU]:
        print(f"onnxruntime: onnxruntime-gpu {find(GPU)} alone (providers: {info})")
        return 0
    print(f"onnxruntime: {'repaired but ' if repaired else ''}still not right: installed {', '.join(left) or 'none'}; "
          f"import {'works' if ok else 'fails: ' + info}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
