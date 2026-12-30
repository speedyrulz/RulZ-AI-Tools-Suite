# Code layout and ownership

Python package `mqo/` (Model Quantization Optimizer). It runs inside a ComfyUI venv
(locally the Windows one at `C:\ai\ComfyUI\venv`, remotely a fresh clone on vast.ai) and
imports ComfyUI in-process. Run it as `python -m mqo <command> ...` from the project root, where
`python` is that venv's (`C:\ai\ComfyUI\venv\Scripts\python.exe`).

| Path | Owner | Purpose |
| --- | --- | --- |
| `mqo/__main__.py`, `mqo/cli.py` | core | argparse CLI: `inspect`, `calibrate`, `measure`, `build`, `verify`, `run`, `depth`, `blocks`, `own-stop` |
| `mqo/comfy_env.py` | core | Put ComfyUI on `sys.path`, set args (`--cpu` / `--cuda-device N`) before any comfy import, init nodes |
| `mqo/formats.py` | core | Quantize/dequantize a weight to `int8_convrot` / `w6a8` / `nvfp4` with ComfyUI's own code; byte sizes; allowed-format rules |
| `mqo/width_layers.py` | core | The layers whose width ComfyUI reads to recognise a model, which never get w6a8 or nvfp4 (no torch; used by `formats`, `optimize`, `build` and `sensitivity`) |
| `mqo/inspect_model.py` | core | List quantizable Linear layers (name, block, kind, shape, params) |
| `mqo/calibrate.py` | core | Run the job's ComfyUI workflow in-process with forward hooks; save sampled layer inputs to disk |
| `mqo/measure.py` | core | Per-layer error + timing per format; writes `report.json` |
| `mqo/build.py` | core | Apply `recipe.json`, write a ComfyUI-loadable mixed `.safetensors` |
| `mqo/verify.py` | core | Render bf16 vs mixed with the workflow; SSIM/LPIPS; writes `verify.json` |
| `mqo/depth.py` | core | The block-removal test: skip blocks at sampled steps, compare with the full model; writes `depth.json` (no torch at import) |
| `mqo/blocks.py` | core | Remove blocks from a `.safetensors` file and renumber LoRAs to fit (no torch) |
| `mqo/pipeline.py` | core | `run_local(job: dict, job_dir: Path) -> Path` : resolve files, calibrate, measure, (build+verify if job has `recipe`), return run folder |
| `mqo/config.py` | remote | Load `.env` / environment secrets (`VAST_API_KEY`, `HF_TOKEN`, `CIVITAI_TOKEN`) |
| `mqo/sources.py` | remote | `resolve_source(source: str, dest_dir: Path, name: str | None = None, *, models_root: Path | None = None) -> Path` and `resolve_job_files(job: dict, models_root: Path) -> dict` |
| `mqo/remote/vast.py` | remote | `run_vast(job_path: Path, job: dict, out_dir: Path, *, dry_run: bool = False) -> Path` |
| `mqo/remote/bootstrap.sh` | remote | Runs on the instance: clone ComfyUI fork, install deps, run `python -m mqo run job.json --force-local`, watchdog |
| `mqo/remote/own.py` | remote | A run on an instance you already rent (`run_own`) and `own-stop`; rents, stops and destroys nothing |
| `mqo/remote/own_supervisor.py`, `mqo/remote/own_job.sh` | remote | The part of such a run that works on the instance, inside the run's own folder |
| `mqo/remote/transfer.py` | remote | Inputs, tokens, checks, estimate and file moves, shared by rentals and runs on your own instance |
| `mqo/app/server.py` | app | `python -m mqo app`: the local server (127.0.0.1, token per start), the Edge app window, single instance |
| `mqo/app/jobs.py` | app | Job records, the local queue, launch, stop (CTRL_BREAK / SIGINT and a stop file), log parsing for step and cost |
| `mqo/app/guide.py` | app | The guided **New job** page's `/api/guide/*`: reads workflows and models, checks a job, applies the page's changes and saves the file (no torch) |
| `mqo/workflow.py` | core | Finding the model loader of an API workflow and patching it; used by the engine and the app (no torch) |
| `mqo/app/child.py` | app | Entry point of each job: runs `mqo.cli.main`, turns a stop into `KeyboardInterrupt`, writes `pid` and `exit_code` |
| `mqo/app/vastacct.py` | app | The vast.ai account for the app: instances, balance, destroy (standard library only) |
| `mqo/app/static/` | app | The page: RulZ design system, comfortable density, no build step |
| `dashboard/index.html` | dashboard | The tools page (job builder, mix, verify): the app's **Mix** and **Verify** pages, and a claude.ai Artifact on its own (only there with its job builder) |
| `mqo/app/static/tools-*.{js,css}` | app | The app's look for the tools page and its bridge to the app (open, save, run) |
| `tests/test_core_*.py` | core | unittest, CPU-only |
| `tests/test_sources.py`, `tests/test_vast.py` | remote | unittest, network mocked |
| `tests/test_app.py`, `tests/test_guide.py`, `tests/app_fake.py` | app | unittest; jobs run a stand-in for `mqo.cli.main` |
| `tests/test_own_app.py` | app | unittest: the app's side of a run on your own instance; no job process, no network |

`cli.py run job.json` calls `mqo.remote.vast.run_vast` when `job["target"] == "vast"`, runs on your own instance when
it is `"instance"` (see CONTRACTS.md), and calls `mqo.pipeline.run_local` when it is `"local"` or with `--force-local`. `pipeline.run_local` calls
`mqo.sources.resolve_job_files` to get local paths for the model and `extra_files`.

Tests use the standard library `unittest` (pytest may not be installed in the venv):
`C:\ai\ComfyUI\venv\Scripts\python.exe -m unittest discover -s tests -v` from the project root.
# Custom node packs

`mqo/packs.py` discovers workflow node providers and selects safe pack files;
`mqo/remote/install_packs.py` extracts and installs them on a rental.

