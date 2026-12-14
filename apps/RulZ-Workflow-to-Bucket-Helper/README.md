# RulZ Workflow to Bucket Helper

A small local web app. Upload a ComfyUI workflow JSON, type a bucket name, and it builds a public
Hugging Face Storage Bucket `<you>/<name>` that you can download into `/workspace/` on a cloud GPU pod:

- `ComfyUI/models/<folder>/<file>`: every model the workflow uses, in the folder its loader expects
- `ComfyUI/user/default/workflows/<workflow>.json`: the workflow
- `ComfyUI/custom_nodes/install_custom_nodes.sh`: git-clones every custom node pack and installs its requirements
- `README.md`: the exact command to download the bucket and run the install script

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install it is
through the suite's launcher. Guide: [the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Workflow-to-Bucket).

## Quick start

The app runs inside WSL, next to your ComfyUI, and you use it in your browser on Windows.

### With the RulZ AI Tools Suite launcher

Open *RulZ Workflow to Bucket Helper* in the launcher and click **Install**. Setup creates a Python environment inside
your default WSL distro (`~/.venvs/comfy-wf2bucket`) and installs the requirements. Then click **Launch**: a console
window starts the app in WSL and your browser opens <http://localhost:7865> once it answers. Close the console window to
stop the app.

### Windows

Double-click **`start-windows.bat`**. It does the same as Launch above. To use a WSL distro other than the default one,
set `WF2BUCKET_DISTRO` (for example `Ubuntu-24.04`) first.

### Inside WSL or Linux

```
bash run.sh
```

Then open <http://localhost:7865>. The first run creates `~/.venvs/comfy-wf2bucket` (on Ubuntu it needs
`sudo apt install python3-venv`), installs `requirements.txt` (latest `huggingface_hub`: the bucket APIs are new) and
starts uvicorn on 127.0.0.1:7865. `WF2BUCKET_PORT` changes the port.

## Settings

- **ComfyUI folder**: `~/ComfyUI` in WSL by default (`COMFYUI_DIR`, or the field on the page). It is only read, never
  changed.
- **Hugging Face login**: the token from `hf auth login` (run inside WSL) is used by default. A token pasted into the
  page is sent in an `X-HF-Token` header per request, kept only in the browser (localStorage, if "remember" is ticked)
  and never written to disk or logged by the backend.

## How it works

1. **Analyze**: parses the workflow (UI, subgraph and API formats), finds model files (folder from
   `properties.models[].directory`, then the loader node table, then where the file lives locally) and custom nodes
   (core nodes are read from the local ComfyUI source; packs are resolved from `aux_id`, the Comfy registry via
   `cnr_id`, ComfyUI-Manager's `extension-node-map.json`, then a scan of local `custom_nodes`).
2. **Candidates**: for every model it lists Hugging Face sources (URL in the workflow, ComfyUI-Manager `model-list.json`,
   Hub search) with size, downloads and gated flag. Only an exact filename with the same size as your local file
   (or an exact URL in the workflow) is pre-selected. You confirm or change every row (HF copy, upload from local, skip).
   "Verify SHA256" hashes the local file and compares it with the repo file.
3. **Plan** (dry run): every destination path, its source, sizes and totals. Nothing is written.
4. **Build**: creates the public bucket (asks first if it exists; nothing in a bucket is ever deleted), then per item
   does a server-side copy (`HfApi.copy_files`, Xet files only; others are downloaded and re-uploaded by the library) or a
   local upload. Same-size files already in the bucket are skipped; one failing item does not stop the others.
   Gated repos need a per-item licence tick.

Custom node code is not copied when a pack has a git repo. A pack found only locally with no git remote is uploaded
(without `.git`, `__pycache__`, `*.pyc`) and its requirements are installed by the script. Untick "pin custom node
versions" to clone the latest instead of the pinned commit.

## CLI dry run

```
python -m wf2bucket plan <workflow.json> [--bucket NAME] [--user HF_USER] [--no-pin] [--offline] [--full]
```

Prints the plan as JSON (with real Hub lookups unless `--offline`). It never writes to Hugging Face.

## Tests

```
~/.venvs/comfy-wf2bucket/bin/pip install -r requirements-dev.txt
~/.venvs/comfy-wf2bucket/bin/python -m pytest
```

Tests use fakes and fixtures; they do not touch the network or the Hub.
