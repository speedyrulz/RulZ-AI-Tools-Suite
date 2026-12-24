#!/bin/bash
# RulZ Music Trainer provisioning for vast.ai: the PROVISIONING_SCRIPT of the template (first boot, after supervisor is
# up), and what the app pipes over ssh into a running instance that was not made from the template ("Install RulZ Music
# Trainer on it"). Safe to run twice: it updates what is there and does the rest again.
#
#   - clones (or updates) the repo into ${WORKSPACE}/RulzMusicTrainer (persistent instance disk)
#   - makes its own python environment (venv) that sees the image's packages (its torch is reused) and installs the
#     requirements into it, without the torch lines
#   - registers the WebUI as a supervisor service behind the Instance Portal (external port 7880 -> local 17880,
#     Caddy adds the portal's token/basic auth)
#   - writes ${WORKSPACE}/RulzMusicTrainer/.provisioned LAST: nothing waits on it before the install is whole
#
# Variables (template or account environment):
#   RULZMUSIC_REPO     the git repository (default the suite's)
#   RULZMUSIC_BRANCH   the branch (default app/music-trainer: the app on its own, at the branch's root)
#   RULZMUSIC_SUBDIR   empty for app/music-trainer; for a branch of the whole suite the app's folder in it
#                      (apps/rulz-music-trainer): the branch is then cloned into ${WORKSPACE}/RulzMusicTrainer.src and
#                      ${WORKSPACE}/RulzMusicTrainer is a link to the folder in it. The caller must not create
#                      ${WORKSPACE}/RulzMusicTrainer itself: with a sub-folder it has to be that link.
#   RULZMUSIC_MODEL_BUCKET   optional Hugging Face Storage Bucket (namespace/name): its files are synced into
#                      ${WORKSPACE}/RulzMusicTrainer/models/bucket in the background (log: models/bucket_download.log,
#                      marker models/bucket/.download_complete), see download_models_music.sh. Also RULZMUSIC_MODEL_DIR
#                      and RULZMUSIC_MODEL_INCLUDE; HF_TOKEN (private bucket) comes from the account environment.
# The log is ${WORKSPACE}/RulzMusicTrainer/provision.log once that exists (what came before is copied in).
set -eo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_URL="${RULZMUSIC_REPO:-https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git}"
BRANCH="${RULZMUSIC_BRANCH:-app/music-trainer}"
SUBDIR="${RULZMUSIC_SUBDIR:-}"
SUBDIR="${SUBDIR#/}"
SUBDIR="${SUBDIR%/}"
DIR="${WORKSPACE}/RulzMusicTrainer"
HF_HOME_DIR="${WORKSPACE}/.hf_home"
SERVICE="rulzmusic"

# Nothing may be written into ${DIR} before the clone (git clone wants an empty or missing folder, and with a
# sub-folder ${DIR} must become a link): the log starts in a temporary file and moves in when the folder is there.
TMPLOG="$(mktemp /tmp/provision_music.XXXXXX.log)"
exec > >(tee -a "${TMPLOG}") 2>&1

echo "== RulZ Music Trainer provisioning: ${REPO_URL} (${BRANCH}${SUBDIR:+, folder ${SUBDIR}}) -> ${DIR}"

update_checkout() {  # $1: an existing checkout
    git -C "$1" remote set-url origin "${REPO_URL}"
    git -C "$1" fetch --quiet --depth 1 origin "${BRANCH}" \
        && git -C "$1" checkout --quiet --force -B "${BRANCH}" FETCH_HEAD \
        || echo "[WARN] could not update the existing checkout; keeping it"
}

if [ -z "${SUBDIR}" ]; then
    if [ -d "${DIR}/.git" ]; then
        update_checkout "${DIR}"
    elif [ -e "${DIR}" ] && [ -n "$(ls -A "${DIR}" 2>/dev/null)" ]; then
        echo "[ERROR] ${DIR} exists and is not a git checkout; move it away and run this again." >&2
        exit 1
    else
        rm -rf "${DIR}"
        git clone --quiet --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${DIR}"
    fi
else
    SRC="${DIR}.src"
    if [ -d "${SRC}/.git" ]; then
        update_checkout "${SRC}"
    elif [ -e "${SRC}" ] && [ -n "$(ls -A "${SRC}" 2>/dev/null)" ]; then
        # MT: same refusal as ${DIR} above: a non-empty folder that is not a checkout is never deleted
        echo "[ERROR] ${SRC} exists and is not a git checkout; move it away and run this again." >&2
        exit 1
    else
        rm -rf "${SRC}"
        git clone --quiet --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${SRC}"
    fi
    if [ ! -d "${SRC}/${SUBDIR}" ]; then
        echo "[ERROR] ${SUBDIR} is not a folder of ${BRANCH}." >&2
        exit 1
    fi
    if [ -e "${DIR}" ] && [ ! -L "${DIR}" ]; then
        echo "[ERROR] ${DIR} exists and is not a link: move it away and run this again (it has to be the link to ${SRC}/${SUBDIR})." >&2
        exit 1
    fi
    ln -sfn "${SRC}/${SUBDIR}" "${DIR}"
fi

# the clone is there: the log goes into the install folder from here on
rm -f "${DIR}/.provisioned"  # a run in progress is not an install
cat "${TMPLOG}" >> "${DIR}/provision.log"
exec > >(tee -a "${DIR}/provision.log") 2>&1
cd "${DIR}"
mkdir -p datasets models output "${HF_HOME_DIR}"

echo "== Making the python environment (venv; it sees the image's packages, so its torch is reused)"
if [ -x /venv/main/bin/python ]; then
    BASE_PYTHON=/venv/main/bin/python
else
    BASE_PYTHON="$(command -v python3 || command -v python)"
    echo "[WARN] /venv/main/bin/python is not here: using ${BASE_PYTHON}; it needs torch installed"
fi
if [ ! -x venv/bin/pip ] || ! venv/bin/python -m pip --version >/dev/null 2>&1; then  # none, or its making was cut off
    "${BASE_PYTHON}" -m venv --clear --system-site-packages venv
fi

echo "== Installing the requirements into the venv (without the torch lines)"
REQ="$(mktemp /tmp/rulzmusic_req.XXXXXX.txt)"
grep -v -i "^torch" requirements.txt > "${REQ}" || true
venv/bin/python -m pip install -q -r "${REQ}"
rm -f "${REQ}"
venv/bin/python -c "import torch, transformers, nicegui, librosa; print('imports ok: torch', torch.__version__, 'transformers', transformers.__version__)"

echo "== Registering the WebUI with supervisor"
if [ -d /opt/supervisor-scripts ] && [ -d /etc/supervisor/conf.d ]; then
    install -m 0755 "scripts/vast/${SERVICE}-webui.sh" "/opt/supervisor-scripts/${SERVICE}-webui.sh"
    install -m 0644 "scripts/vast/${SERVICE}.conf" "/etc/supervisor/conf.d/${SERVICE}.conf"
    if [ -s /etc/portal.yaml ] && ! grep -qi rulzmusic /etc/portal.yaml; then
        echo "[WARN] 'RulzMusic' is not in /etc/portal.yaml: the service will skip startup. Add"
        echo "       'localhost:7880:17880:/:RulzMusic' to the template's PORTAL_CONFIG (and -p 7880:7880 to its ports)."
    fi
    CTL="$(command -v supervisorctl || true)"
    [ -z "${CTL}" ] && [ -x /usr/local/bin/supervisorctl ] && CTL=/usr/local/bin/supervisorctl
    if [ -n "${CTL}" ]; then
        "${CTL}" reread && "${CTL}" update
    else
        echo "[WARN] no supervisorctl here: start the WebUI yourself (scripts/vast/${SERVICE}-webui.sh)"
    fi
else
    echo "[WARN] this image has no supervisor: the WebUI is not registered as a service"
fi

if [ -n "${RULZMUSIC_MODEL_BUCKET:-}" ]; then
    # the models come in the background: nothing here waits for them (a run can use them once .download_complete is there)
    BUCKET_LOG="${DIR}/models/bucket_download.log"
    echo "== Downloading models from bucket ${RULZMUSIC_MODEL_BUCKET} in the background (log: ${BUCKET_LOG})"
    nohup bash scripts/vast/download_models_music.sh > "${BUCKET_LOG}" 2>&1 &
fi

touch "${DIR}/.provisioned"
echo "== RulZ Music Trainer ready: open it from the Instance Portal (or the instance's external port for 7880)"
