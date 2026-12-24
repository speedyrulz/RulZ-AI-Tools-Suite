# Datasets

The **Datasets** page (the database icon) writes training data with your own models: many inputs through one prompt, one or more models, and your verdict on each output. The result is a folder RulZ LLM Trainer can read. *(0.74.0)*

## Making a run

1. **Inputs**: type one per line, or open a `.jsonl`, `.csv` or `.txt` file. In a `.jsonl` or `.csv` file each field (column) becomes a `{{field}}` you can use in the prompt; a line of text is `{{input}}`.
2. **Prompt**: the request for each input, with `{{fields}}` where the input goes. An optional **system prompt** goes first.
3. **Models**: one to four models on this PC or at OpenRouter, each with its own temperature and reply length.
4. **Outputs per input and model**: one to four.

**Start** writes the outputs one at a time in the background, model by model, so each model loads once.

- Between outputs a chat or another job can use the model; when something else holds it, the run waits.
- **Stop after this one** and **Stop now** keep what is done. **Continue** goes on where a stopped run, or one cut short by closing the app, left off.

## Reviewing

Each output can be **kept**, **rejected** or **edited** (your text is kept next to the model's). The filters show the undecided, kept, rejected, and failed or cut-off outputs. Failed and cut-off ones can be written again.

## Export

**Export training data…** writes into a new folder:

| File | What is in it |
| --- | --- |
| `train.jsonl` | The kept outputs (your edited text where you edited), as chat rows. The undecided ones can be included. |
| `pairs.jsonl` | Preference pairs: each kept output over each rejected one for the same input, and your edits over the model's text. |
| `manifest.json` | What the run was: its name, the models and their settings, and the counts. |

Cut-off outputs are left out, and email addresses are replaced. This is the format [RulZ LLM Trainer](LLM-Trainer) reads.

Runs are kept in `%APPDATA%\RulZ LLM Suite\datasets\`.
