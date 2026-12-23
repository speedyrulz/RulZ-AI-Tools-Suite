---
id: google-colab
title: Training on Google Colab
group: vast.ai
families:
- all
settings: []
replaces: []
dropped: []
summary: Pack a run into Google Drive, train it with a notebook on a Google GPU, and copy the results back to this PC.
---
Google Colab lends you a GPU in a browser notebook, with free or paid compute units. Your PC packs the run into Google Drive, the notebook trains it, and your PC copies the results back.

## Steps

- Set the run up on Train, then press **Google Colab**.
- Pick a folder in Google Drive and press **Pack the run**. It holds the settings, the datasets and your own model files.
- When Google Drive has uploaded it, press **Open the notebook**. Pick a GPU under **Runtime**, **Change runtime type**, then press **Run all**.
- When it is done, press **Copy to this PC** in the same window.

Without Google Drive for desktop, upload the package at drive.google.com yourself. When the run is done, download `RulzTrainer/output` and your run's folder in it, and unpack it into the `output` folder beside `runs`.

## When Colab ends the session

Press **Run all** again. The run goes on from the newest training state on Drive. Keep **Save training state** on, with a save every few hundred steps. A configuration race and a full fine-tune keep no state and start again.

## Tokens and private files

No token or password is put into the package. For gated or private downloads, add the Colab secrets `HF_TOKEN`, `CIVITAI_TOKEN` or `RULZ_ZIP_PASSWORD` (the key icon in the notebook). The pictures of a normal dataset are in the package as they are.

## Compute units

The notebook releases the GPU as soon as everything is on Drive, also after a failed training, so an idle session uses no units.
