#!/bin/bash
# Copied from rulztrainer 4.22.0 scripts/vast/download_models.sh
# Adapted for RulZ Music Trainer: RULZMUSIC_ names, MT folders, no compile cache
#
# Download model files from a Hugging Face Storage Bucket into the RulzMusicTrainer models folder.
#
#   RULZMUSIC_MODEL_BUCKET=speedyrulz/music-models-bucket bash scripts/vast/download_models_music.sh
#
# provision_music.sh runs this in the background on first boot when RULZMUSIC_MODEL_BUCKET is set; you can rerun it any
# time (it syncs: files that are already complete are skipped, new or changed ones are fetched). The bucket's folder
# layout is kept, so a bucket with ace-step/... and stable-audio-3/... lands as models/bucket/ace-step/...
#
# Variables:
#   RULZMUSIC_MODEL_BUCKET    namespace/name of the bucket (required), or a full hf://buckets/... path with a prefix
#   RULZMUSIC_MODEL_DIR       destination (default: ${WORKSPACE}/RulzMusicTrainer/models/bucket)
#   RULZMUSIC_MODEL_INCLUDE   optional space-separated patterns to fetch only some files, e.g. "vae/* text_encoder/*"
#   HF_TOKEN                  needed only for a private bucket (read from the environment, never written anywhere)
set -eo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
BUCKET="${RULZMUSIC_MODEL_BUCKET:-${1:-}}"
DEST="${RULZMUSIC_MODEL_DIR:-${WORKSPACE}/RulzMusicTrainer/models/bucket}"
if [ -z "${BUCKET}" ]; then
    echo "[ERROR] set RULZMUSIC_MODEL_BUCKET (e.g. speedyrulz/music-models-bucket)"
    exit 1
fi
case "${BUCKET}" in
    hf://*) SRC="${BUCKET}" ;;
    *) SRC="hf://buckets/${BUCKET}" ;;
esac

# MT: the app's own venv (made by provision_music.sh), else the image's /venv/main
if [ -f "${WORKSPACE}/RulzMusicTrainer/venv/bin/activate" ]; then
    . "${WORKSPACE}/RulzMusicTrainer/venv/bin/activate"
elif [ -f /venv/main/bin/activate ]; then
    . /venv/main/bin/activate
fi
if ! hf buckets --help >/dev/null 2>&1; then
    echo "== Upgrading huggingface_hub (the installed version has no bucket support)"
    pip install --quiet --upgrade "huggingface_hub[hf_xet]"
fi
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

args=()
set -f  # the patterns are for the bucket, not for the files in this folder
for pat in ${RULZMUSIC_MODEL_INCLUDE:-}; do
    args+=(--include "${pat}")
done
set +f

mkdir -p "${DEST}"
rm -f "${DEST}/.download_complete"
echo "== Syncing ${SRC} -> ${DEST} ($(date))"
for attempt in 1 2 3; do
    if hf buckets sync "${SRC}" "${DEST}" "${args[@]}"; then
        date > "${DEST}/.download_complete"
        echo "== Model download complete ($(date)):"
        (cd "${DEST}" && find . -type f ! -name '.download_complete' -printf '   %p  %s bytes\n' | sort)
        exit 0
    fi
    echo "[WARN] sync attempt ${attempt} failed; retrying in ${RULZMUSIC_RETRY_SLEEP:-15} s"  # MT: sleep can be set (tests)
    sleep "${RULZMUSIC_RETRY_SLEEP:-15}"
done
echo "[ERROR] model download failed after 3 attempts; rerun: bash ${BASH_SOURCE[0]}"
exit 1
