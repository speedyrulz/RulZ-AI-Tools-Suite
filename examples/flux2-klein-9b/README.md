# Example: Flux 2 Klein 9B (local, RTX 5060 Ti)

- `workflow_api.json`: a plain text-to-image workflow in ComfyUI API format, core nodes only
  (no LoRAs, no custom nodes), so the base model is measured on its own. It matches the
  settings of the "Flux 2 Klein T2I" workflow: euler, simple scheduler, 4 steps, CFG 1, the
  `qwen3-8b-heretic-v1.4_klein9b_int8_convrot` text encoder (type `flux2`) and
  `flux2-vae_small`, at 1024x1024.
- `job.json`: 6 prompts x 4 steps for calibration, int8_convrot, w6a8 and nvfp4 measured with
  benchmarks, verify on seeds 11-13. It runs on torch device 1 (the RTX 5060 Ti) and writes
  results to `runs/flux2-klein-9b-mix/` in this repo (git-ignored).

The job expects the model, text encoder and VAE under `C:/ai/ComfyUI/models`. Run it in PowerShell while
no ComfyUI server is using the 5060 Ti:

```powershell
cd "path\to\RulZ Model Quantization Optimizer"
C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo run examples\flux2-klein-9b\job.json --dry-run
C:\ai\ComfyUI\venv\Scripts\python.exe -m mqo run examples\flux2-klein-9b\job.json
```

This job holds the 18.2 GB UNet and the 10.2 GB text encoder once each during calibration. mqo's RAM
guard stops the run (exit 86) before the machine runs out of memory; `local.max_ram_gb` and
`local.min_free_ram_gb` in the job tune that. Leave `CUDA_DEVICE_ORDER` unset: in torch's default GPU
order, device 1 is the 5060 Ti. On Linux, run it through `scripts/run-capped.sh`, which also adds a
kernel memory cap.

Then load `runs/flux2-klein-9b-mix/report.json` in the dashboard, export a `recipe.json`
next to `job.json`, add `"recipe": "recipe.json"` to the job and run it again to build and
verify the mixed model (written to `models/diffusion_models/flux2klein/`).
