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

The app runs on Windows and you use it in your browser. It needs Python 3.10 or newer
([python.org](https://www.python.org/downloads/), tick "Add python.exe to PATH").

### With the RulZ AI Tools Suite launcher

Open *RulZ Workflow to Bucket Helper* in the launcher and click **Install**. Setup creates a Python environment in the
app folder (`.venv`) and installs the requirements. Then click **Launch**: a console window starts the app and your
browser opens <http://localhost:7865> once it answers. Close the console window to stop the app.

### Windows

Double-click **`start-windows.bat`**. It does the same as Launch above: on the first start, and whenever
`requirements.txt` changes, it runs `setup.bat` first. `WF2BUCKET_PORT` changes the port. When a coding agent starts
the app to test it, it sets `RULZ_BACKGROUND=1`, and then no browser tab opens by itself.

### Linux

```
bash run.sh
```

Then open <http://localhost:7865>. The first run creates `~/.venvs/comfy-wf2bucket` (on Ubuntu it needs
`sudo apt install python3-venv`), installs `requirements.txt` (latest `huggingface_hub`: the bucket APIs are new) and
starts uvicorn on 127.0.0.1:7865. `WF2BUCKET_PORT` changes the port. This also works inside WSL, if you prefer it there.

### Moving from the WSL version (0.1.0)

Up to 0.1.0 the app ran inside WSL. Now it runs on Windows, so:

- log in to Hugging Face once on Windows (below): the login made inside WSL is not seen from Windows;
- a ComfyUI inside WSL still works: **Find** on the page lists the ComfyUI folders of the RulZ ComfyUI Launcher as
  `\\wsl.localhost\<distro>\home\<you>\ComfyUI`, or type that path. Reading and uploading through WSL is slower than
  from a Windows drive;
- the old Python environment inside WSL is no longer used. Remove it in WSL with `rm -rf ~/.venvs/comfy-wf2bucket`.

## Settings

- **ComfyUI folder**: `C:\ai\ComfyUI` on Windows by default, else `ComfyUI` in your home folder (`~/ComfyUI` on Linux).
  `COMFYUI_DIR` or the field on the page sets another one; a `ComfyUI_windows_portable` folder is read from its
  `ComfyUI` subfolder. **Find** lists the ComfyUI folders found on this PC, including those of the RulZ ComfyUI Launcher
  inside WSL (this can start WSL, a few seconds). The folder is only read, never changed.
- **Hugging Face login**: the token from `hf auth login` is used by default. On Windows run
  `.venv\Scripts\hf.exe auth login` in the app folder once (any Hugging Face login on Windows works, and so does the
  `HF_TOKEN` environment variable). A token pasted into the page is sent in an `X-HF-Token` header per request, kept
  only in the browser (localStorage, if "Remember token" is ticked) and never written to disk or logged by the backend.
- **Custom node versions**: read from each pack's `.git` folder, with Git when it is installed and as plain text
  when it is not (or when Git refuses a folder inside WSL as "dubious ownership"; that check is never turned off).
- **Only its own page**: the app answers only its own page at <http://localhost:7865> (or 127.0.0.1). Other web pages
  cannot use it, so they cannot make it read a folder or build a bucket with your Hugging Face login.

## How it works

1. **Analyze**: parses the workflow (UI, subgraph and API formats), finds model files (folder from
   `properties.models[].directory`, then the loader node table, then where the file lives locally) and custom nodes
   (core nodes are read from the local ComfyUI source; packs are resolved from `aux_id`, the Comfy registry via
   `cnr_id`, ComfyUI-Manager's `extension-node-map.json`, then a scan of local `custom_nodes`).

   The H3 Music Video node saves only the name of its project in the workflow, so its models are read from that project
   in the ComfyUI folder (`user/h3_motion_context/music_video`); H3 Motion Context Nexus keeps them in its own settings.
   The packs those two nodes use when they are switched on (Spectrum, the KJNodes speed patches, ComfyUI-GGUF for a GGUF
   model) are listed with the custom nodes.

   The project itself (song, lyrics, shots) is not put in the bucket, nor are models set for one extra GPU only or the
   LLM that writes ideas.
2. **Candidates**: for every model it lists Hugging Face sources (URL in the workflow, ComfyUI-Manager `model-list.json`,
   every repository of Comfy-Org, Hub search by repository name) with size, downloads and gated flag.
   Only an exact filename with the same size as your local file (or an exact URL in the workflow) is pre-selected. You confirm or change every row (HF copy, upload from local, skip).
   "Verify SHA256" hashes the local file and compares it with the repo file.
3. **Plan** (dry run): every destination path, its source, sizes and totals. Nothing is written.
4. **Build**: creates the public bucket (asks first if it exists; nothing in a bucket is ever deleted), then per item
   does a server-side copy (`HfApi.copy_files`, Xet files only; others are downloaded and re-uploaded by the library) or a
   local upload. Same-size files already in the bucket are skipped; one failing item does not stop the others.
   Gated repos need a per-item licence tick.

Custom node code is not copied when a pack has a git repo. A pack found only locally with no git remote is uploaded
(without `.git`, `__pycache__`, `*.pyc`) and its requirements are installed by the script. Untick "Pin custom node
versions" to clone the latest instead of the pinned commit.

## CLI dry run

```
python -m wf2bucket plan <workflow.json> [--bucket NAME] [--user HF_USER] [--no-pin] [--offline] [--full]
```

Prints the plan as JSON (with real Hub lookups unless `--offline`). It never writes to Hugging Face.

## Tests

On Windows, in the app folder:

```
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

On Linux use `~/.venvs/comfy-wf2bucket/bin/pip` and `~/.venvs/comfy-wf2bucket/bin/python` instead. Tests use fakes and
fixtures; they do not touch the network or the Hub.
