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

Since 0.97.0 the app also flags outputs by itself, without a model; the **Flagged** filter shows them:

- **Duplicate**: the same text as an earlier output for the same input. The same answer for *different* inputs is not flagged.
- **Looks like a refusal**: the output opens with something like "I'm sorry, but I can't help with that". **Reject refusals** rejects all undecided ones at once, with **Undo**.
- **Cut off**: the reply limit was reached.

A flag never changes your verdict. Duplicates and cut-off outputs need no rejecting: the export leaves them out.

## Suggestions from a judge model

*(0.102.0)* **Judge…** lets a model read the undecided outputs and suggest **Keep** or **Reject**, with a one-line reason. Choose the model and write what it should judge on. Outputs flagged as a duplicate, a refusal or cut off are skipped.

- A suggestion is never a verdict. **Accept** takes one, **Accept suggested keeps** and **Accept suggested rejects** take all of them in the run, with **Undo**. The export looks only at your verdicts.
- The filters **Suggested keep** and **Suggested reject** show what the judge thinks, so you can check before accepting.
- Judging runs in the background, one output at a time, and a chat gets the model between two outputs. **Stop judging** keeps the suggestions made so far, and **Judge…** goes on with the rest. A run is either written or judged, not both at once.
- When you change what to judge on, older suggestions are shown as out of date and can't be accepted until they are judged again.
- Editing an output, or writing it again, removes its suggestion.
- A judge from **OpenRouter** gets the prompts and outputs as they are written here. The dialog says how many would be sent, and nothing is sent before you agree.

A judge can be wrong, and a model tends to favour its own outputs. Check some suggestions before accepting all of them.

## Export

**Export training data…** writes into a new folder:

| File | What is in it |
| --- | --- |
| `train.jsonl` | The kept outputs (your edited text where you edited), as chat rows. The undecided ones can be included. |
| `pairs.jsonl` | Preference pairs: each kept output over each rejected one for the same input, and your edits over the model's text. |
| `manifest.json` | What the run was: its name, the models and their settings, and the counts. |

Cut-off outputs are left out, and email addresses are replaced. Since 0.97.0:

- A cut-off output you rejected is no longer written as the bad side of a pair. Before, that could teach a model that long answers are worse. If you exported pairs from a run with rejected cut-off outputs, export it again.
- The same text for one input is written as a training row at most once, and a text you kept is never also a rejected one.
- With the undecided outputs included, one with the same text as an output you rejected is left out.

This is the format [RulZ LLM Trainer](LLM-Trainer) reads.

Runs are kept in `%APPDATA%\RulZ LLM Suite\datasets\`.
