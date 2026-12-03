# RulZ LLM Trainer

A LoRA trainer for local language models, with a WebUI. It is a sister app of RulZ AI Trainer and RulZ Music Trainer and
installs and runs on its own.

Version 0.1 trains LoRA adapters on one 16 GB NVIDIA card. You give it a dataset, including long agent sessions
exported from RulZ LLM Suite, pick a base model from Hugging Face, and it trains with the base loaded in bf16, int8 or
4-bit. Finished adapters export as GGUF so RulZ LLM Suite can load them.

Two cards, DPO, full fine-tune and MoE models are planned.

## Install

Install it from the RulZ AI Tools Suite launcher, or clone `app/llm-trainer` and run `install.bat`. Setup needs Python
3.12 and downloads CUDA PyTorch and libraries (about 4 GB). `run_webui.bat` opens the WebUI on port 7890.

Base models come from Hugging Face, for example Qwen3-8B (about 16 GB). Git is optional: it fetches llama.cpp's
converter for GGUF export.

This is a short page. The full guide, with screenshots, comes with the next release.
