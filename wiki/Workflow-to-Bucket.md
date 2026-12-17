# RulZ Workflow to Bucket Helper

A small web app that turns a ComfyUI workflow into a ready-to-download Hugging Face Storage Bucket for a cloud GPU pod.
Upload a workflow JSON and type a bucket name. The app finds every model and custom node pack the workflow needs and
builds a public bucket `<you>/<name>` with:

- `ComfyUI/models/<folder>/<file>`: every model, in the folder its loader expects
- `ComfyUI/user/default/workflows/<workflow>.json`: the workflow
- `ComfyUI/custom_nodes/install_custom_nodes.sh`: clones every custom node pack and installs its requirements
- `README.md`: the exact command to download the bucket into `/workspace/` and run the install script

It runs inside WSL, next to your ComfyUI, and you use it in your browser on Windows.

## Recent versions

- **0.1.0**: first release in the suite (launcher 1.38.0). It is in the launcher's **ComfyUI** category,
  installed from source.

## Install and start

1. In the launcher, open **RulZ Workflow to Bucket Helper** and press **Install**. Setup creates a Python environment
   inside your default WSL distro (`~/.venvs/comfy-wf2bucket`) and installs what it needs.
2. Press **Launch**. A console window starts the app in WSL and your browser opens <http://localhost:7865> once it
   answers. Close the console window to stop it.

To use a WSL distro other than the default one, set `WF2BUCKET_DISTRO` (for example `Ubuntu-24.04`) first.
`WF2BUCKET_PORT` changes the port.

## Settings

- **ComfyUI folder**: `~/ComfyUI` in WSL by default (`COMFYUI_DIR`, or the field on the page). It is only read,
  never changed.
- **Hugging Face login**: the token from `hf auth login` (run inside WSL) is used by default. A token pasted into the
  page stays in the browser and is never written to disk or logged by the app.

## How it works

1. **Analyze**: reads the workflow and finds its model files and custom node packs.
2. **Candidates**: lists Hugging Face sources for every model, with size, downloads and whether it is gated. Only an
   exact file name with the same size as your local file is picked for you; you confirm or change every row (copy
   from Hugging Face, upload from your PC, or skip). **Verify SHA256** compares your local file with the one online.
3. **Plan**: a dry run that shows every destination path, its source and the sizes. Nothing is written.
4. **Build**: creates the bucket (it asks first if the bucket exists; nothing in a bucket is ever deleted) and copies
   or uploads each item. Files of the same size already in the bucket are skipped, and one failing item does not stop
   the others. Gated models need a licence tick per item.

The bucket is **public**: anyone with its name can download what you put in it.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Workflow-to-Bucket-Helper/README.md#readme)
