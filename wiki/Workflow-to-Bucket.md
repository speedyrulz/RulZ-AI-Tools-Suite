# RulZ Workflow to Bucket Helper

A small web app that turns a ComfyUI workflow into a ready-to-download Hugging Face Storage Bucket for a cloud GPU pod.
Upload a workflow JSON and type a bucket name. The app finds every model and custom node pack the workflow needs and
builds a public bucket `<you>/<name>` with:

- `ComfyUI/models/<folder>/<file>`: every model, in the folder its loader expects
- `ComfyUI/user/default/workflows/<workflow>.json`: the workflow
- `ComfyUI/custom_nodes/install_custom_nodes.sh`: clones every custom node pack and installs its requirements
- `README.md`: the exact command to download the bucket into `/workspace/` and run the install script

It runs on Windows and you use it in your browser. A ComfyUI inside WSL works too.

## Recent versions

- **0.2.10**: the page has the black and red colours of the other RulZ apps.
- **0.2.9**: the README written to the bucket says *1 model file* or *2 model files* instead of *model file(s)*.
- **0.2.8**: fixes from an audit of the screens. An error says what happened and what to do, instead of `{}` or *Failed to
  fetch*. Before adding to an existing bucket, the question says which files are replaced. The page fits a narrow window,
  and the line beside **Build bucket** says when the build has ended and how many errors it had. The keyboard stays on
  **Analyze**, **Find** and **Verify SHA256** after they finish, and screen readers hear results and errors.
- **0.2.7**: models in any repository of **Comfy-Org** are found by their file name, also when the repository has a quite
  different name (such as those in `Comfy-Org/MiniMax-H3`), so they are copied on Hugging Face instead of uploaded from
  your PC. The packs that an H3 Music Video or Nexus node has switched on, such as Spectrum, are in the pack list.

<details>
<summary>Versions 0.1.0 to 0.2.6</summary>

- **0.2.6**: the models of the **H3 Music Video** and **H3 Motion Context Nexus** nodes are listed. Before, a workflow with
  only such a node showed no models. When the project of a music video is not in the ComfyUI folder, the page says so.
- **0.2.5**: one unreadable entry in the model list of ComfyUI-Manager is passed over. Since 0.2.3 the entries after it were
  missed too.
- **0.2.4**: speed fixes from an audit. **Analyze** takes a third to half less time, because it looks up the custom-node packs
  while it searches for the models.
- **0.2.3**: speed fixes from an audit. **Analyze** finds the downloads of missing models faster, because the searches
  on Hugging Face run side by side, and from the second time on it reads only new and changed custom-node files. The
  model list of ComfyUI-Manager is loaded once per analysis, and a known download can no longer be missed while that
  list is still loading. One package less to install.
- **0.2.2**: fixes from an audit of the screens. The progress and result of a build stay visible when you choose another
  workflow. After you change the token, the page no longer shows the account of the old one, and it checks the new one
  when you leave the box. Without a login it says what to do. A line beside **Build bucket** says why it is off, and the
  fields have names for screen readers.
- **0.2.1**: fixes from an audit. A different model with the same file name (such as `model.safetensors`) in another folder is
  no longer uploaded in place of the one the workflow names. The install script finishes its work when it is run again
  after a failure (build the bucket again to get the new script). An answer that comes late no longer replaces what you
  chose since, a dead model link no longer stops the analysis, and the analysis is faster.
- **0.2.0** (launcher 1.50.0): runs on Windows instead of inside WSL. Setup makes a Python environment in the app
  folder, the ComfyUI folder is `C:\ai\ComfyUI` by default, and **Find** lists the ComfyUI folders on this PC,
  including the RulZ ComfyUI Launcher's folders inside WSL. When a coding agent starts the app to test it, it sets
  `RULZ_BACKGROUND=1`, and the app then opens no browser tab by itself.
- **0.1.0**: first release in the suite (launcher 1.38.0). It is in the launcher's **ComfyUI** category,
  installed from source.

</details>

## Install and start

It needs Python 3.10 or newer.

1. In the launcher, open **RulZ Workflow to Bucket Helper** and press **Install**. Setup creates a Python environment
   in the app folder (`.venv`) and installs what it needs.
2. Press **Launch**. A console window starts the app and your browser opens <http://localhost:7865> once it
   answers. Close the console window to stop it.

`WF2BUCKET_PORT` changes the port.

### Coming from 0.1.0 (the WSL version)

- Log in to Hugging Face once on Windows (see Settings): the login made inside WSL is not seen from Windows.
- Your ComfyUI inside WSL still works: press **Find**, or type `\\wsl.localhost\<distro>\home\<you>\ComfyUI`.
  Reading and uploading through WSL is slower than from a Windows drive.
- The old Python environment inside WSL is no longer used: remove it in WSL with `rm -rf ~/.venvs/comfy-wf2bucket`.

## Settings

- **ComfyUI folder**: `C:\ai\ComfyUI` by default, else `ComfyUI` in your home folder (`COMFYUI_DIR`, or the field
  on the page). **Find** lists the ComfyUI folders on this PC, including the RulZ ComfyUI Launcher's folders inside
  WSL (this can start WSL). A `ComfyUI_windows_portable` folder is read from its `ComfyUI` subfolder. The folder is
  only read, never changed.
- **Hugging Face login**: the token from `hf auth login` on Windows is used by default: run
  `.venv\Scripts\hf.exe auth login` in the app folder once, or set `HF_TOKEN`. A token pasted into the page stays
  in the browser and is never written to disk or logged by the app.
- **Custom node versions** are read from each pack's `.git` folder, with Git or, without it, as plain text.
- Only the app's own page can use it: other web pages cannot make it read a folder or build a bucket.

## How it works

1. **Analyze**: reads the workflow and finds its model files and custom node packs. An H3 Music Video node saves only the
   name of its project in the workflow, so its models are read from that project in your ComfyUI folder. The project
   itself (song, lyrics and shots) is not put in the bucket.
2. **Candidates**: lists Hugging Face sources for every model, with size, downloads and whether it is gated. Only an
   exact file name with the same size as your local file is picked for you; you confirm or change every row (copy
   from Hugging Face, upload from your PC, or skip). **Verify SHA256** compares your local file with the one online.
3. **Plan**: a dry run that shows every destination path, its source and the sizes. Nothing is written.
4. **Build**: creates the bucket (it asks first if the bucket exists; nothing in a bucket is ever deleted) and copies
   or uploads each item. Files of the same size already in the bucket are skipped, and one failing item does not stop
   the others. Gated models need a licence tick per item.

The bucket is **public**: anyone with its name can download what you put in it.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Workflow-to-Bucket-Helper/README.md#readme)
