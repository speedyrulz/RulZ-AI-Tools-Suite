#!/usr/bin/env bash
# The job of a run on the user's own vast.ai instance: own_supervisor.py starts it as `own_job.sh <run folder> <python>`,
# with the environment it needs, and ends it. It does what bootstrap.sh does on a rental after the upload, but every path
# is in the run folder, and it starts, stops or ends nothing else on the machine.
set -euo pipefail

root=${1:?the run folder is missing}
py=${2:?the python of the image is missing}
[[ "$root" =~ ^/root/mqo-own/[0-9a-f]{8}$ && -d "$root" && ! -L "$root" ]] || { echo "not a run folder: $root"; exit 1; }
[[ "$(cat "$root/.mqo-own-run")" == "${root##*/}" && "${MQO_OWN_RUN:-}" == "${root##*/}" ]] || { echo "not this run's folder: $root"; exit 1; }
fail() { echo "$*"; exit 1; }
cd "$root"
comfy=$root/ComfyUI
venv=$root/venv

# Fail fast: a Blackwell GPU (capability >= 12.0) and a working CUDA op, before any install.
cat > "$root/gpucheck.py" <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit('PyTorch %s sees no GPU on this instance' % torch.__version__)
cap = torch.cuda.get_device_capability(0)
if cap < (12, 0):
    sys.exit('GPU capability %s.%s is below 12.0' % cap)
x = torch.randn(64, 64, device='cuda')
if not bool(((x @ x).sum()).isfinite()):
    sys.exit('CUDA matmul returned a non-finite value')
torch.cuda.synchronize()
print('gpu ok', torch.cuda.get_device_name(0), cap, torch.__version__)
PY
"$py" "$root/gpucheck.py"

command -v git > /dev/null || fail "git is not installed on this instance"
repo=$("$py" -c 'import json; print(json.load(open("job.json"))["vast"].get("comfy_repo") or "https://github.com/speedyrulz/ComfyUI")')
ref=$("$py" -c 'import json; print(json.load(open("job.json"))["vast"].get("comfy_ref") or "master")')
git clone --depth 1 --branch "$ref" -- "$repo" "$comfy"
"$py" -m venv --system-site-packages "$venv" || fail "could not make a Python environment with $py (is its venv module installed?)"

# The image's Python may be an environment itself; a new one then does not see its packages. Add them behind our own, so
# that the image's torch is used. pip never changes packages outside our environment.
"$py" - "$venv" <<'PY'
import glob, os, subprocess, sys
from importlib import metadata
venv = sys.argv[1]
site = str(metadata.distribution('torch').locate_file(''))
seen = subprocess.run([venv + '/bin/python', '-c', 'from importlib import metadata as m; print(m.version("torch"))'],
                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True).stdout.strip()
if seen != metadata.version('torch'):
    for folder in glob.glob(os.path.join(venv, 'lib', 'python3*', 'site-packages')):
        with open(os.path.join(folder, 'mqo-image.pth'), 'w') as f:
            f.write('import site; site.addsitedir(%r)\n' % os.path.abspath(site))
PY

# Keep the image's torch stack: drop it from ComfyUI's requirements and pin what is installed.
"$py" - "$root" <<'PY'
import re, sys
from importlib import metadata
root = sys.argv[1]
names = ('torch', 'torchvision', 'torchaudio')
pins = []
for n in names:
    try:
        pins.append('%s==%s' % (n, metadata.version(n).split('+')[0]))
    except metadata.PackageNotFoundError:
        print('warning: %s is not installed in the image' % n)
open(root + '/constraints.txt', 'w').write('\n'.join(pins) + '\n')
drop = re.compile(r'\s*(torch|torchvision|torchaudio)\s*($|[<>=!~;\[ #])', re.I)
lines = open(root + '/ComfyUI/requirements.txt').read().splitlines()
open(root + '/requirements.txt', 'w').write('\n'.join(l for l in lines if not drop.match(l)) + '\n')
open(root + '/torch.before', 'w').write(metadata.version('torch'))
PY
"$venv/bin/python" -m pip install -c "$root/constraints.txt" -r "$root/requirements.txt"
"$venv/bin/python" -m mqo.remote.install_packs "$comfy/custom_nodes" "$venv/bin/python" "$root/constraints.txt"
if "$venv/bin/python" -c 'import json,sys; sys.exit(not json.load(open("job.json")).get("verify", {}).get("lpips", False))'; then
    "$venv/bin/python" -m pip install -c "$root/constraints.txt" lpips
fi
# Buckets (a model source or build.upload) need a newer huggingface_hub.
if grep -q hf-bucket job.json && ! "$venv/bin/python" -c 'import sys, huggingface_hub as h; sys.exit(not hasattr(h, "download_bucket_files"))'; then
    "$venv/bin/python" -m pip install -c "$root/constraints.txt" -U "huggingface_hub>=1.5"
fi
after=$("$venv/bin/python" -c 'from importlib import metadata; print(metadata.version("torch"))')
[[ "$after" == "$(cat "$root/torch.before")" ]] || fail "torch changed during install: $after"
"$venv/bin/python" "$root/gpucheck.py"
workflow=$("$venv/bin/python" -c 'import json; print(json.load(open("job.json"))["workflow"])')
CUDA_VISIBLE_DEVICES= "$venv/bin/python" -m mqo node-packs --comfy-root "$comfy" --workflow "$workflow" --check > "$root/node-packs.json" || fail "workflow node preflight failed; see missing node types above"
echo running > "$root/status.job" && mv -f "$root/status.job" "$root/status"
"$venv/bin/python" -m mqo run job.json --force-local
