#!/bin/bash
# RulzTrainer provisioning for vast.ai (PROVISIONING_SCRIPT of the template; runs once on first boot of an instance
# built from vastai/pytorch or vastai/base-image, after supervisor is up).
#
#   - fetches (or updates) the repo into ${WORKSPACE}/RulzTrainer (persistent instance disk)
#   - installs the requirements into the image's /venv/main (its torch is reused)
#   - registers the WebUI as a supervisor service behind the Instance Portal (external port 7870 -> local 17870,
#     Caddy adds the portal's token/basic auth)
#   - with RULZ_MODEL_BUCKET set, downloads that Hugging Face Storage Bucket into models/bucket in the background
#     (log: models/bucket_download.log, marker models/bucket/.download_complete), see download_models.sh
#
# The image runs this again when it fails (three tries, then once more on every restart of the instance), so every
# step can be repeated: a step that was done is done again without harm, a step that was cut off is finished.
#
# Variables (template or account environment): RULZ_REPO, RULZ_BRANCH (default app/rulz-trainer), HF_TOKEN (gated
# models), RULZ_MODEL_BUCKET (e.g. speedyrulz/MOSS-Image-bucket), RULZ_MODEL_DIR, RULZ_MODEL_INCLUDE.
set -eo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_URL="${RULZ_REPO:-https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git}"
BRANCH="${RULZ_BRANCH:-app/rulz-trainer}"  # RulzTrainer on its own, split from the suite's apps/RulzTrainer
DIR="${WORKSPACE}/RulzTrainer"
# Only the trainer's branch is ever fetched. The repository holds every app of the suite and a few hundred branches,
# and a plain `git clone --branch` downloads all of them: 168 MB against 14 MB (2026-12).
REFSPEC="+refs/heads/${BRANCH}:refs/remotes/origin/${BRANCH}"

SECONDS=0
step_started=0
took() {  # the seconds since the last call, for the log: a slow start shows which step it was
    echo "   (${1}: $((SECONDS - step_started)) s)"
    step_started=${SECONDS}
}

echo "== RulZ AI Trainer provisioning: ${REPO_URL} (${BRANCH}) -> ${DIR}"
# git refuses a repository in a folder that another user owns (one that came with a volume, say). The image trusts
# every repository it finds in the workspace when it boots; this one may not have been there yet.
git config --global --get-all safe.directory 2>/dev/null | grep -qxF "${DIR}" \
    || git config --global --add safe.directory "${DIR}" || true
if [ -d "${DIR}/.git" ] && git -C "${DIR}" rev-parse --verify --quiet HEAD >/dev/null; then
    # An existing checkout (the disk of a restarted instance, a volume). One of the old RulzTrainer repository moves
    # over: the branch continues its history. Files changed here are kept: then it only warns.
    git -C "${DIR}" remote set-url origin "${REPO_URL}"
    git -C "${DIR}" fetch --quiet --no-tags origin "${REFSPEC}" && git -C "${DIR}" checkout --quiet "${BRANCH}" \
        && git -C "${DIR}" merge --quiet --ff-only "origin/${BRANCH}" \
        || echo "[WARN] could not update the existing checkout; keeping it"
else
    # No checkout yet. Made in place, not with `git clone`: that refuses a folder which already holds files (a
    # dataset uploaded before the install got this far, an earlier try that was cut off), and then no try could work.
    mkdir -p "${DIR}"
    git -C "${DIR}" init --quiet
    git -C "${DIR}" remote remove origin 2>/dev/null || true
    git -C "${DIR}" remote add -t "${BRANCH}" origin "${REPO_URL}"
    # Only the newest commit: the branch's history grows with every release (the new UI's built files are kept in
    # it), and an instance never needs it. A later update (the branch above) fetches just the new commits on top of
    # this one and fast-forwards as before. Only here: a depth-limited fetch into a checkout that has the full history
    # leaves a tip without parents, and `merge --ff-only` would refuse it.
    git -C "${DIR}" fetch --quiet --no-tags --depth 1 origin "${REFSPEC}"
    git -C "${DIR}" checkout --quiet --force -B "${BRANCH}" "origin/${BRANCH}"
fi
mkdir -p "${DIR}/datasets" "${DIR}/models" "${DIR}/output"
took "code"

echo "== Installing requirements into /venv/main (keeps the image's torch)"
. /venv/main/bin/activate
cd "${DIR}"
bash install.sh system
took "requirements"

echo "== Registering the WebUI with supervisor"
install -m 0755 scripts/vast/rulztrainer.sh /opt/supervisor-scripts/rulztrainer.sh
install -m 0644 scripts/vast/rulztrainer.conf /etc/supervisor/conf.d/rulztrainer.conf
if [ -s /etc/portal.yaml ] && ! grep -qi rulztrainer /etc/portal.yaml; then
    echo "[WARN] 'RulzTrainer' is not in /etc/portal.yaml: the service will skip startup. Add"
    echo "       'localhost:7870:17870:/:RulzTrainer' to the template's PORTAL_CONFIG (and -p 7870:7870 to its ports)."
fi
supervisorctl reread && supervisorctl update

if [ -n "${RULZ_MODEL_BUCKET:-}" ]; then
    LOG="${DIR}/models/bucket_download.log"
    echo "== Downloading models from bucket ${RULZ_MODEL_BUCKET} in the background (log: ${LOG})"
    nohup bash scripts/vast/download_models.sh > "${LOG}" 2>&1 &
fi
echo "== RulZ AI Trainer ready after ${SECONDS} s: open it from the Instance Portal (or the instance's external port for 7870)"
