#!/bin/bash
# supervisor wrapper for the RulZ Music Trainer WebUI on vast.ai base images (installed by provision_music.sh).
# Binds to localhost:17880; the Instance Portal's Caddy proxies external port 7880 to it with authentication.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"      # /etc/environment (template vars such as HF_TOKEN) and ${WORKSPACE}/.env
. "${utils}/exit_portal.sh" "RulzMusic"   # only start when the app is listed in /etc/portal.yaml

cd "${WORKSPACE:-/workspace}/RulzMusicTrainer"
# models and downloads on the workspace volume, so a restarted instance does not fetch them again
export HF_HOME="${WORKSPACE:-/workspace}/.hf_home"
# the WebUI runs on a rented instance: the PC-only vast.ai pages (Rent GPUs, Send) stay hidden
export VAST_INSTANCE=1
# the Instance Portal proxies the WebUI under the instance's own address, whose Host name the local-only check would
# refuse; the port is bound to localhost and the portal's login is in front of it
export RULZ_MUSIC_ALLOWED_HOSTS="*"
# compiled kernels on the workspace volume, so a restarted instance does not compile from scratch again
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${WORKSPACE:-/workspace}/.cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORKSPACE:-/workspace}/.cache/triton}"
exec venv/bin/python webui.py --host 127.0.0.1 --port "${RULZMUSIC_PORT:-17880}"
