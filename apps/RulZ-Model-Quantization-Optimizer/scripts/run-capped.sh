#!/usr/bin/env bash
# Linux only: run `mqo` under a kernel-enforced memory cap (cgroup MemoryMax, no swap).
#
#   scripts/run-capped.sh run examples/flux2-klein-9b/job.json
#   MQO_MEM_MAX=40G scripts/run-capped.sh calibrate job.json
#
# The cap is a backstop behind mqo's own RAM guard: if mqo ever leaks, the kernel kills just
# this process tree instead of the machine going down. Environment:
#   MQO_MEM_MAX  memory cap, default 48G (anything systemd accepts: 48G, 40000M, ...)
#   MQO_PYTHON   python to use, default ~/ComfyUI/venv/bin/python
set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
mem_max="${MQO_MEM_MAX:-48G}"
py="${MQO_PYTHON:-$HOME/ComfyUI/venv/bin/python}"

if ! command -v systemd-run >/dev/null 2>&1; then
    echo "run-capped: systemd-run is not installed, so no memory cap can be set. Refusing to run." >&2
    exit 87
fi
if ! systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true >/dev/null 2>&1; then
    echo "run-capped: 'systemd-run --user --scope' does not work here (no user systemd session?)." >&2
    echo "run-capped: refusing to run without a memory cap. Run 'systemctl --user status' to see why." >&2
    exit 87
fi
if [ ! -x "$py" ]; then
    echo "run-capped: python not found or not executable: $py (set MQO_PYTHON)" >&2
    exit 87
fi

# No cd: relative job paths stay relative to where the user ran this. PYTHONPATH finds mqo.
exec systemd-run --user --scope -q -p "MemoryMax=${mem_max}" -p MemorySwapMax=0 \
    env -u CUDA_DEVICE_ORDER "PYTHONPATH=${root}${PYTHONPATH:+:$PYTHONPATH}" "$py" -m mqo "$@"
