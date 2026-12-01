#!/usr/bin/env bash
# Print the vast.ai CLI command that creates the RulZ Music Trainer template. It does NOT run it: read it, then run it
# yourself (or paste it) when you want the template to exist.
#
#   pip install vastai && vastai set api-key <your key>      # once (https://cloud.vast.ai/cli/)
#   bash scripts/vast/create_template_music.sh               # prints the command
#
# What the template does: stock vastai/pytorch image (CUDA 12.8 build, so RTX 30/40/50 hosts), Jupyter + SSH launch
# mode, and PROVISIONING_SCRIPT = scripts/vast/provision_music.sh from the app's branch, which installs the app into
# /workspace on first boot and registers the WebUI behind the Instance Portal (external port 7880, with the portal's
# authentication). Models are downloaded by the runs themselves into /workspace/.hf_home, hence the disk size.
#
# MODEL_BUCKET=<namespace/name> adds RULZMUSIC_MODEL_BUCKET to the template: first boot then syncs that Hugging Face
# Storage Bucket into /workspace/RulzMusicTrainer/models/bucket in the background (see download_models_music.sh).
# Secrets never go into the template: put HF_TOKEN (gated models) into your account's environment variables at
# https://cloud.vast.ai/account/ ("Environment Variables"); they are injected into every instance.
set -eo pipefail

NAME="${NAME:-RulZ Music Trainer}"
# The image and its tag go in separately: vast.ai joins them, so a tag inside IMAGE as well became
# "vastai/pytorch:cuda-12.8.1-auto:cuda-12.8.1-auto" and every start failed with "invalid reference format".
IMAGE="${IMAGE:-vastai/pytorch}"
IMAGE_TAG="${IMAGE_TAG:-cuda-12.8.1-auto}"
# TEMPLATE=<hash id> prints `vastai update template <hash id> ...` instead, to repair an existing template.
TEMPLATE="${TEMPLATE:-}"
DISK="${DISK:-120}"
REPO="${REPO:-https://github.com/speedyrulz/RulZ-AI-Tools-Suite}"
BRANCH="${BRANCH:-app/music-trainer}"  # the app on its own, split from the suite's apps/rulz-music-trainer
MODEL_BUCKET="${MODEL_BUCKET:-}"  # e.g. speedyrulz/music-models-bucket: synced into models/bucket on first boot
PROVISION_URL="${PROVISION_URL:-https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/${BRANCH}/scripts/vast/provision_music.sh}"
PORTAL="localhost:1111:11111:/:Instance Portal|localhost:7880:17880:/:RulzMusic|localhost:8080:18080:/:Jupyter|localhost:8080:8080:/terminals/1:Jupyter Terminal"
ENV_OPTS="-p 1111:1111 -p 7880:7880 -p 8080:8080 -p 22:22 -e OPEN_BUTTON_PORT=7880 -e PROVISIONING_SCRIPT=${PROVISION_URL} -e RULZMUSIC_REPO=${REPO}.git -e RULZMUSIC_BRANCH=${BRANCH} -e PORTAL_CONFIG='${PORTAL}'"
[ -n "${MODEL_BUCKET}" ] && ENV_OPTS="${ENV_OPTS} -e RULZMUSIC_MODEL_BUCKET=${MODEL_BUCKET}"
ONSTART="/opt/instance-tools/bin/entrypoint.sh"
SEARCH="${SEARCH:-gpu_ram>=16 num_gpus=1 disk_space>=${DISK} inet_down>=200 cuda_max_good>=12.8 rented=False}"
README_TEXT="RulZ Music Trainer: ACE-Step 1.5 and Stable Audio 3 LoRA trainer with a WebUI. First boot installs the trainer (several minutes, watch the provisioning log in the Instance Portal); then open RulZ Music Trainer from the portal. Set HF_TOKEN in your account environment variables for gated models. Datasets: send them from the app, or upload with Jupyter into /workspace/RulzMusicTrainer/datasets; results are in /workspace/RulzMusicTrainer/output."

if [ -n "$TEMPLATE" ]; then verb=(update template "$TEMPLATE"); else verb=(create template); fi
cmd=(vastai "${verb[@]}" --name "$NAME" --image "$IMAGE" --image_tag "$IMAGE_TAG"
     --env "$ENV_OPTS"
     --onstart-cmd "$ONSTART"
     --search_params "$SEARCH"
     --disk_space "$DISK" --jupyter --jupyter-lab --ssh --direct
     --href "$REPO" --repo "$REPO"
     --desc "ACE-Step 1.5 and Stable Audio 3 LoRA trainer (WebUI) - RulZ Music Trainer"
     --readme "$README_TEXT")

printf '%q ' "${cmd[@]}"; echo
