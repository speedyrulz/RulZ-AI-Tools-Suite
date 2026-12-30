"""Makes the package lists the app installs: requirements-win.txt, build-win.txt for the few packages that only exist as
source, and one kernels-<generation>.txt per generation of cards.

    python make_lock.py <WanGP folder>

The folder must hold the WanGP version that wangp.json names. Needs uv on the PATH (or in the variable UV) and the
internet. Works on any system: the lists are always for Windows x64 and the Python version in wangp.json.

WanGP names most of its packages without a version, so without these lists every install would be a different one. PyTorch
is not in them: its packages come from PyTorch's own server, which wangp.json names with their versions.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLATFORM = "x86_64-pc-windows-msvc"


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def fits(filename, tag):
    """Whether a file of a package can be used on Windows x64 with this Python: its wheels, or its source."""
    if not filename.endswith(".whl"):
        return filename.endswith((".tar.gz", ".zip", ".tar.bz2"))
    python, abi, platform = filename[:-4].split("-")[-3:]
    if not set(platform.split(".")) & {"any", "win_amd64"}:
        return False
    if abi == "none":
        return bool(set(python.split(".")) & {"py3", tag, f"py{tag[2:]}"})
    minor = min(int(p[3:]) for p in python.split(".") if re.fullmatch(r"cp3\d+", p)) if "cp3" in python else 99
    return abi == tag or (abi == "abi3" and minor <= int(tag[3:]))


def files_of(name):
    request = urllib.request.Request(
        f"https://pypi.org/simple/{name}/", headers={"Accept": "application/vnd.pypi.simple.v1+json"}
    )
    with urllib.request.urlopen(request, timeout=60) as answer:
        return {f["hashes"].get("sha256"): f for f in json.load(answer)["files"]}


class Lists:
    def __init__(self, wangp, pins):
        self.wangp = wangp
        self.pins = pins
        self.tag = "cp" + "".join(pins["python"].split(".")[:2])

    def compile(self, wanted, *options):
        """uv's answer for these requirements: {package: (requirement, [hashes])}."""
        with tempfile.TemporaryDirectory() as folder:
            constraints = Path(folder, "torch.txt")
            constraints.write_text("\n".join(self.pins["torch"]["packages"]), encoding="utf-8")
            more = Path(folder, "more.in")
            more.write_text("\n".join(wanted), encoding="utf-8")
            own = [] if "--no-deps" in options else [str(self.wangp / "requirements.txt")]
            leave_out = [f"--no-emit-package={p.split('==')[0]}" for p in self.pins["torch"]["packages"]]
            command = [
                os.environ.get("UV", "uv"), "pip", "compile", *own, str(more), "--constraints", str(constraints),
                "--python-version", self.pins["python"], "--python-platform", PLATFORM, "--generate-hashes",
                "--no-header", "--no-annotate", "--no-config", "--quiet", *leave_out, *options,
            ]
            text = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, cwd=folder).stdout
        out = {}
        for block in re.split(r"\n(?=\S)", text.strip()):
            if block.startswith("#"):
                continue
            first, *hashes = block.replace("\\", "").split("--hash=sha256:")
            requirement = first.strip()
            name = normal(re.split(r"[=@ ]", requirement)[0])
            out[name] = (requirement, [h.strip() for h in hashes])
        return out

    def write(self, target, packages, title):
        """Only the files Windows can use are listed, wheels before source."""
        lines, total, source = [], 0, []
        for name, (requirement, hashes) in sorted(packages.items()):
            if " @ " in requirement:
                url = requirement.split(" @ ")[1].split(" ;")[0]
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as answer:
                    total += int(answer.headers["Content-Length"])
                kept = hashes
            else:
                known = files_of(name)
                files = [known[h] for h in hashes if h in known and fits(known[h]["filename"], self.tag)]
                wheels = [f for f in files if f["filename"].endswith(".whl")]
                if not files:
                    sys.exit(f"{requirement} has no file for Windows and Python {self.pins['python']}.")
                if not wheels:
                    source.append(name)
                kept = sorted(f["hashes"]["sha256"] for f in wheels or files)
                total += max(f.get("size") or 0 for f in wheels or files)
            lines.append(" \\\n".join([requirement, *(f"    --hash=sha256:{h}" for h in kept)]))
        head = [
            f"# {title}",
            f"# WanGP {self.pins['wangp']['version']}, Python {self.pins['python']}, Windows x64. Made by make_lock.py, not by hand.",
            f"# bytes: {total}",
        ]
        if source:
            head.append(f"# from source: {' '.join(source)}")
        target.write_text("\n".join([*head, *lines]) + "\n", encoding="utf-8", newline="\n")
        print(f"{target.name}: {len(lines)} packages, {total / 1e6:.0f} MB to download, from source: {', '.join(source) or 'none'}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    wangp = Path(sys.argv[1]).resolve()
    pins = json.loads((HERE / "wangp.json").read_text(encoding="utf-8"))
    head = (wangp / "wgp.py").read_text(encoding="utf-8")[:65536]
    found = re.search(r'^WanGP_version\s*=\s*"([^"]+)"', head, re.M)
    if not found or found[1] != pins["wangp"]["version"]:
        sys.exit(f"This folder holds WanGP {found[1] if found else '(unknown)'}, not {pins['wangp']['version']}.")
    lists = Lists(wangp, pins)
    base = lists.compile([])
    lists.write(HERE / "requirements-win.txt", base, "The packages of WanGP's requirements.txt and what they need, without PyTorch.")
    lists.write(HERE / "build-win.txt", lists.compile(["setuptools", "wheel"], "--no-deps"), "What builds the packages that only exist as source.")
    for generation, wanted in pins["kernels"].items():
        kernels = lists.compile(wanted, "--no-deps")
        # What the kernels need themselves has to be in the first list: both are installed without looking for more.
        together = lists.compile(wanted)
        missing = [r for n, (r, _) in together.items() if n not in kernels and base.get(n, ("",))[0] != r]
        if missing:
            sys.exit(f"The kernels for RTX {generation} need other packages than the first list has: {', '.join(missing)}")
        lists.write(HERE / f"kernels-{generation}.txt", kernels, f"The compiled parts WanGP uses on cards of the RTX {generation} generation.")


if __name__ == "__main__":
    main()
