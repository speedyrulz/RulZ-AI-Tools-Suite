#!/usr/bin/env bash
# Runs on the vast.ai instance (started by the create call's onstart). Keep it small:
# vast.ai limits onstart to 4048 characters and the runner sends it gzip+base64 packed.
set -euo pipefail

work=/root/mqo-work
mkdir -p "$work"
echo starting > "$work/status"
fail() { echo "failed" > "$work/status"; echo "$*" >> "$work/progress.log"; exit 1; }
PY=$(command -v python3 || command -v python) || fail "no python on the image"

# Guest-side watchdog: destroys this instance after min(MQO_MAX_HOURS, MQO_MAX_USD / MQO_RATE_DPH)
# hours, with retries, using the instance-scoped key vast.ai injects (not the account key).
cat > "$work/watchdog.py" <<'PY'
import os, re, sys, time, urllib.error, urllib.request

BASE = 'https://console.vast.ai/api/v0/'


def parse_id(raw):
    # CONTAINER_ID may be numeric or carry a "C." prefix; the REST path needs the number.
    match = re.fullmatch(r'(?:C\.)?(\d+)', (raw or '').strip())
    return match.group(1) if match else None


def parse_key(raw):
    raw = (raw or '').strip()
    return raw if re.fullmatch(r'[\x21-\x7e]{8,}', raw) else None


def limit_seconds(env):
    hours = float(env['MQO_MAX_HOURS'])
    usd, rate = float(env['MQO_MAX_USD']), float(env['MQO_RATE_DPH'])
    if not (0 < hours < 1e6 and usd > 0 and rate > 0):
        raise ValueError('bad limits')
    return min(hours, usd / rate) * 3600


def request(method, instance, key):
    req = urllib.request.Request(BASE + 'instances/' + instance + '/', method=method,
                                 headers={'Authorization': 'Bearer ' + key})
    return urllib.request.urlopen(req, timeout=30)


def gone(instance, key):
    try:
        request('GET', instance, key).close()
    except urllib.error.HTTPError as exc:
        return exc.code == 404
    except Exception:
        return False
    return False


def destroy(instance, key, attempts=10**6, sleep=time.sleep):
    delay = 5
    for _ in range(attempts):
        try:
            request('DELETE', instance, key).close()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return True
        except Exception:
            pass
        sleep(5)
        if gone(instance, key):
            return True
        sleep(delay)
        delay = min(delay * 2, 300)
    return False


def main():
    instance = parse_id(os.environ.get('CONTAINER_ID'))
    key = parse_key(os.environ.get('CONTAINER_API_KEY'))
    if not instance or not key:
        print('watchdog: CONTAINER_ID / CONTAINER_API_KEY missing or malformed', file=sys.stderr)
        return 2
    try:
        seconds = limit_seconds(os.environ)
    except (KeyError, ValueError):
        print('watchdog: MQO_MAX_HOURS / MQO_MAX_USD / MQO_RATE_DPH missing or invalid', file=sys.stderr)
        return 2
    if '--validate' in sys.argv:
        print('watchdog: ok, limit %.0f s' % seconds)
        return 0
    time.sleep(seconds)
    ok = destroy(instance, key)
    print('watchdog: destroy %s' % ('confirmed' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
PY
"$PY" "$work/watchdog.py" --validate || fail "watchdog cannot start (see vast.ai env vars); refusing to run without a kill switch"
setsid nohup "$PY" "$work/watchdog.py" >> "$work/watchdog.log" 2>&1 < /dev/null &
disown

trap 'echo failed > "$work/status"' ERR
while [[ ! -f "$work/ready" ]]; do sleep 5; done
cd "$work"
exec >> "$work/progress.log" 2>&1

# Fail fast: a Blackwell GPU (capability >= 12.0) and a working CUDA op, before any install.
cat > "$work/gpucheck.py" <<'PY'
import sys, torch
cap = torch.cuda.get_device_capability(0)
if cap < (12, 0):
    sys.exit('GPU capability %s.%s is below 12.0' % cap)
x = torch.randn(64, 64, device='cuda')
if not bool(((x @ x).sum()).isfinite()):
    sys.exit('CUDA matmul returned a non-finite value')
torch.cuda.synchronize()
print('gpu ok', torch.cuda.get_device_name(0), cap, torch.__version__)
PY
"$PY" "$work/gpucheck.py"

repo=$("$PY" -c 'import json; print(json.load(open("job.json"))["vast"].get("comfy_repo") or "https://github.com/speedyrulz/ComfyUI")')
ref=$("$PY" -c 'import json; print(json.load(open("job.json"))["vast"].get("comfy_ref") or "master")')
git clone --depth 1 --branch "$ref" "$repo" /root/ComfyUI
"$PY" -m venv --system-site-packages /root/mqo-venv

# Keep the image's torch stack: drop it from ComfyUI's requirements and pin what is installed.
"$PY" - <<'PY'
import re
from importlib import metadata
names = ('torch', 'torchvision', 'torchaudio')
pins = []
for n in names:
    try:
        pins.append('%s==%s' % (n, metadata.version(n).split('+')[0]))
    except metadata.PackageNotFoundError:
        print('warning: %s is not installed in the image' % n)
open('/root/mqo-work/constraints.txt', 'w').write('\n'.join(pins) + '\n')
drop = re.compile(r'\s*(torch|torchvision|torchaudio)\s*($|[<>=!~;\[ #])', re.I)
lines = open('/root/ComfyUI/requirements.txt').read().splitlines()
open('/root/mqo-work/requirements.txt', 'w').write('\n'.join(l for l in lines if not drop.match(l)) + '\n')
open('/root/mqo-work/torch.before', 'w').write(metadata.version('torch'))
PY
/root/mqo-venv/bin/python -m pip install -c "$work/constraints.txt" -r "$work/requirements.txt"
/root/mqo-venv/bin/python -m mqo.remote.install_packs
if /root/mqo-venv/bin/python -c 'import json,sys; sys.exit(not json.load(open("job.json")).get("verify", {}).get("lpips", False))'; then
    /root/mqo-venv/bin/python -m pip install -c "$work/constraints.txt" lpips
fi
# Buckets (a model source or build.upload) need a newer huggingface_hub.
if grep -q hf-bucket job.json && ! /root/mqo-venv/bin/python -c 'import sys, huggingface_hub as h; sys.exit(not hasattr(h, "download_bucket_files"))'; then
    /root/mqo-venv/bin/python -m pip install -c "$work/constraints.txt" -U "huggingface_hub>=1.5"
fi
after=$(/root/mqo-venv/bin/python -c 'from importlib import metadata; print(metadata.version("torch"))')
[[ "$after" == "$(cat "$work/torch.before")" ]] || fail "torch changed during install: $after"
/root/mqo-venv/bin/python "$work/gpucheck.py"
workflow=$(/root/mqo-venv/bin/python -c 'import json; print(json.load(open("job.json"))["workflow"])')
CUDA_VISIBLE_DEVICES= /root/mqo-venv/bin/python -m mqo node-packs --comfy-root /root/ComfyUI --workflow "$workflow" --check > "$work/node-packs.json" || fail "workflow node preflight failed; see missing node types above"
echo running > "$work/status"
/root/mqo-venv/bin/python -m mqo run job.json --force-local
echo complete > "$work/status"
