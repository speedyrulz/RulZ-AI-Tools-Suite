"""RulZ LLM Trainer WebUI: a NiceGUI front end that checks the data, writes a run config, starts the trainer process
(`python -m rulzllm.train <config> --job-dir <dir>`) and watches its `status.json`. Adapted from RulZ Music Trainer's
WebUI, kept to one local machine."""
from rulzllm import __version__

APP_NAME = "RulZ LLM Trainer"
WEBUI_VERSION = __version__
