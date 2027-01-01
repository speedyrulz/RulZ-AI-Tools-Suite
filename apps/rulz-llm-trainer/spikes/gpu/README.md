# M0 GPU measurement scripts

Three scripts for the plan's items M0.5 (layer memory), M0.6 (quantization quality) and M0.8 (Windows health check).
They were written and dry-run on the CPU only. Nothing here has run on a GPU yet: the orchestrator runs them with the
owner's yes (this PC's cards) or on a rented card.

All commands run from `apps/rulz-llm-trainer` (the folder that holds `rulzllm/` and `spikes/`). On this PC use the
app's venv python, `venv/Scripts/python` (made by `install.bat`); below it is written as `python`.

| Script | Plan item | What it answers |
| --- | --- | --- |
| `layer_memory.py` | M0.5 | Memory and time of one decoder layer's LoRA step at 4k-24k tokens for bf16 / int8 / 4-bit bases, the loss head, and a whole-model estimate for one card and a two-card split |
| `quality.py` | M0.6 | Held-out loss gap of int8 and 4-bit bases against bf16, before and after a 200-step LoRA run |
| `windows_check.py` | M0.8 | Does the single-card stack work here: CUDA build, triton-windows, the int8 W8A8 kernels, Gated DeltaNet, Liger, a LoRA run |

Shared code: `_common.py` (GPU selection, free-memory guard, JSON), `families.py` (one decoder layer per family,
quantizing it, LoRA), `lossheads.py` (chunked and Liger cross-entropy). Real `config.json` files of the six target
models are in `configs/` (downloaded from the Hub; config files only, no weights).

## Rules every script follows

- `--gpu N` picks the card by PCI bus order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, then only card N is visible), so N is the
  nvidia-smi index. Each script prints the card's name, UUID and capability at the start. On a rented single-card box
  leave `--gpu` out.
- Each script refuses to start when the card has less free memory than it needs (`--min-free-gib`; `layer_memory.py`
  needs its cap, 15 GiB by default; `quality.py` 6; `windows_check.py` 3). On this PC other programs often hold VRAM
  on the 5060 Ti: check `nvidia-smi` first.
- `--dry-run` hides every GPU (`CUDA_VISIBLE_DEVICES=-1`), uses tiny shapes on the CPU and marks memory numbers as not
  measurements. Always start dry runs with `CUDA_VISIBLE_DEVICES=-1` (an empty value does not hide GPUs on Windows).
- Results go to `results/` next to the scripts (git-ignored) as JSON, with a markdown table where it makes sense.
  `layer_memory.py` writes a `.partial.json` after every step, so an out-of-memory crash or a stop loses little.

## Tests (CPU only)

    CUDA_VISIBLE_DEVICES=-1 venv/Scripts/python -m pytest spikes/gpu -q

(`conftest.py` forces `CUDA_VISIBLE_DEVICES=-1` itself.) About 80 seconds. They check the loss heads against a full
cross-entropy, that our per-layer inputs reproduce each family's own `TextModel.forward` (all five families, tiny
configs), the quantized layers, the estimate arithmetic, and a dry run of each script.

## layer_memory.py

Per config and base format: builds ONE layer of each kind from the real config (random weights, bf16, then int8 =
`quant.py` W8A8 or 4-bit = nvfp4 storage dequantized on the fly, `nvfp4_matmul` off so it runs on both cards), LoRA rank
16 on every Linear of the layer (routed experts and router frozen; Linears whose smaller side is below 16 are skipped
and listed), batch 1, bf16 activations, allocator capped at `--cap-gib` (15).

A step is: forward under non-reentrant checkpoint with the checkpointed input offloaded to pinned RAM (`actoffload`),
then recompute + backward. Peaks are read around each phase.

The loss head is measured on its own (embedding + final norm + lm_head + chunked CE, and Liger's fused CE when it runs;
Gemma's final logit soft-cap and Granite's logit scaling are applied).

Configs (aliases, or any repo id / config.json path): `qwen3-8b`, `granite-4.1-8b`, `qwen3.6-27b`, `gemma-4-31b`,
`qwen3.6-35b-a3b`, `gemma-4-26b-a4b` (repo ids `Qwen/Qwen3-8B`, `ibm-granite/granite-4.1-8b`, `Qwen/Qwen3.6-27B`,
`google/gemma-4-31B-it`, `Qwen/Qwen3.6-35B-A3B`, `google/gemma-4-26B-A4B-it`). Default: all six.

Rented card (one command per card; run the dense ones and the MoE ones as two commands if one card is needed for
each, or all in one):

    python spikes/gpu/layer_memory.py --out-dir results/layer_memory
    python spikes/gpu/layer_memory.py --config qwen3-8b granite-4.1-8b --base-format int8 4bit    # a subset
    python spikes/gpu/layer_memory.py --cap-gib 15 --card-gib 15 15                               # the defaults

For a rented 32-96 GB card the 15 GiB cap makes it behave like this PC's 16 GB cards. To see what is needed without
a cap, use `--cap-gib 90`. The estimate's `--card-gib 15 15` (per-card limits used for the "fits" columns) is
independent of the cap.

This PC (own yes needed; one card at a time; 5060 Ti first; use `--cap-gib` a little under the free memory):

    python spikes/gpu/layer_memory.py --gpu 0 --cap-gib 14 --config qwen3-8b qwen3.6-27b --out-dir results/pc-gpu0
    python spikes/gpu/layer_memory.py --gpu 1 --cap-gib 15 --config qwen3-8b qwen3.6-27b --out-dir results/pc-gpu1

Offline (no GPU): re-run the estimate from saved JSON with other limits:

    python spikes/gpu/layer_memory.py --estimate-only results/layer_memory --card-gib 15 14.5 --out-dir results/est2

Tiled MLP: `--tile-mlp 0 2048` measures each layer twice, untiled and with the MLP (dense MLP, Qwen3.6's whole MoE
block with router, Gemma 4's dense MLP and its routed experts) run in slices of 2048 tokens, each slice under its own
non-reentrant checkpoint. Results are keyed `int8` and `int8@tile2048`; every table has a "tile MLP" column.

The rerun with tiling (rented card; one command, about twice the layer steps of an untiled run):

    python spikes/gpu/layer_memory.py --config qwen3.6-27b gemma-4-31b qwen3.6-35b-a3b gemma-4-26b-a4b qwen3-8b         --base-format int8 4bit --seq-lens 8192 16384 24576 --tile-mlp 0 2048 --loss-impl liger         --out-dir results/layer_memory_tiled

Add `--loss-impl both --ce-chunk 1024` to also measure the chunked head at 1024 tokens per chunk. `--loss-impl liger`
(the default) falls back to chunked where Liger cannot run.

Useful options: `--seq-lens 4096 8192 16384 24576` (default), `--lora-rank 16`, `--loss-impl liger|chunked|both`,
`--ce-chunk 1024` (default; 4096 ran out of memory on 16 GB), `--int8-backward
bf16|int8`, `--iters 2`, `--reserved` (estimate from allocator-reserved peaks, includes fragmentation).

Expected runtime (a guess, not measured): 30-90 minutes for all six configs on a 5090-class card; a layer step of the
35B MoE at 24k tokens runs its 256 experts in a python loop. An out-of-memory length is recorded as a result and the
longer lengths of that layer are skipped.

## quality.py

Model `Qwen/Qwen3-0.6B` (Apache-2.0, about 1.2 GB), data `databricks/databricks-dolly-15k` (CC BY-SA 3.0, one 13 MB
file, downloaded to the Hugging Face cache; used for measurement only), ChatML text, loss on the response tokens, 256
held-out samples, 200 LoRA steps (rank 16, alpha 32, lr 2e-4, batch 4 x up to 512 tokens, seed 1234). The same seed,
data order and LoRA init for every format.

    python spikes/gpu/quality.py --out results/quality.json                 # rented card
    python spikes/gpu/quality.py --gpu 1 --out results/quality-pc-gpu1.json   # this PC, own yes needed

Other small models work too (`--model Qwen/Qwen3-1.7B` is 3.4 GB, over the 2 GB brief limit). About 10-20 minutes for
the three formats (a guess).

## windows_check.py

    python spikes/gpu/windows_check.py --gpu 0      # RTX 5060 Ti
    python spikes/gpu/windows_check.py --gpu 1      # RTX 4060 Ti

One line per check (`PASS`, `FAIL`, `SKIP` with the reason), JSON in `results/windows_check.json`, exit code 1 when any
check fails. `--only deltanet lora` runs a subset. Target: under 10 minutes (the checks are small; the first run
compiles triton kernels).

## Other machines

The scripts use only `transformers` 5.25.1, `torch` 2.14 (cu130), `peft`, `safetensors`, `accelerate`, `triton`
(`triton-windows` on Windows), `flash-linear-attention`, `liger-kernel`, `huggingface_hub`, `numpy` and the copied
`rulzllm/common` modules. On a Linux rental create a venv with those pins (versions: see the app's
`requirements.txt`), copy `apps/rulz-llm-trainer/rulzllm` and `apps/rulz-llm-trainer/spikes/gpu`,
and run from the folder that holds both. The venv here also has the `kernels` package installed, which transformers
5.25 uses for `use_kernels` (default on); `quality.py` passes `use_kernels=False`.

The app's screenshots are taken with `tools/screenshots/capture_llm_trainer.py` (from the repo root). It looks for a
`.venv` folder by default: after a normal install, pass `--webui-python apps/rulz-llm-trainer/venv/Scripts/python.exe`.
