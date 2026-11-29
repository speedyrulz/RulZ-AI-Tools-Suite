"""RulZ Music Trainer WebUI: a NiceGUI front end that prepares a dataset, writes a run config, starts the trainer
process (`python -m rulzmusic.train <config> --job-dir <dir>`) and watches its `status.json`. See _research/m2-contract.md
for how the two sides talk."""
from rulzmusic import __version__

APP_NAME = "RulZ Music Trainer"
WEBUI_VERSION = __version__
