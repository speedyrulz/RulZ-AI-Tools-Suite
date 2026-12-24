# Ask AI

The **Ask AI** tab sends what the app knows about your model, and your own results, to a coding assistant on your PC,
and shows its answer. Use it for a second opinion on a recommendation or a run.

![Ask AI: provider, context preview, question and answer](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/trainer-optimizer/screenshots/04-ask-ai.png)

The answer is advice, not an order. The assistant sees only the text the app sends, not your images. (Sending a run's sample images is a separate
button on the Runs tab, see [Ask AI to look at your images](Trainer-Optimizer-Run-Analysis#ask-ai-to-look-at-your-images).)

## What you need

One of these command line tools, installed and signed in once:

| Provider | Install, then sign in |
| --- | --- |
| **Claude Code** | Install Claude Code, then run `claude` once in a terminal and sign in |
| **Codex** | Install the Codex CLI, then run `codex login` |
| **Grok Build** | Install Grok Build, then run `grok` once and sign in |
| **Antigravity (agy)** | Install the Antigravity CLI, then run `agy` once and sign in |

The app finds each one on your `PATH`. A provider that isn't found shows **(not installed)** in the list, and the line
under it says what to do. Each of these tools uses its own account, so its own usage limits apply.

The app can't sign in for you. If a tool is not signed in or is out of quota, the tab says so instead of showing a
cryptic error.

## Ask a question

1. Choose the **Provider**. The tab starts on the default provider from Settings (with **None** there, nothing is
   selected: pick one).
2. Optionally type a **Model** name. Empty uses the tool's own default. It is passed to the tool as `--model` (or `-m`
   for Codex and Grok Build), so use a model id that tool accepts, for example one with letters, digits, `.`, `_`, `:`,
   `/`, `-`, `[` and `]` only. The box starts with the model you set for that provider in Settings; a name typed on
   this tab is not saved.
3. Tick what to include: **Include the dataset summary**, **Include the recommendation**, **Include the run analysis**.
   Each one is only there if you have made it on the other tabs in this session.
4. Type a question, or click one of the starting questions (review the starting settings, why a run lost likeness,
   which checkpoint to pick, the biggest risk in the recipe).
5. Click **Ask**. It can take a few minutes. The app waits up to ten minutes.

The answer appears below with how long it took and the exact command that ran.

## Read-only

The app writes one file, `advisor_context.md`, into a fresh temporary folder, runs the tool there, and deletes the
folder afterwards. The tool is told to read that file, answer the question at its end, and not edit or create files.
Each tool is also started in its read-only or planning mode:

| Provider | Command |
| --- | --- |
| Claude Code | `claude -p "<instruction>" --permission-mode plan --output-format text` |
| Codex | `codex exec --sandbox read-only --skip-git-repo-check "<instruction>"` |
| Grok Build | `grok -p "<instruction>" --permission-mode plan --output-format plain` |
| Antigravity | `agy -p "<instruction>" --mode plan --output-format text` |

The working folder is empty apart from the context file, so your dataset and run folders are not exposed.

## What is sent

Open **Context that will be sent** to read it before you ask. It is plain Markdown:

- a short instruction, including what the confidence ratings mean
- the model's knowledge: summary, facts, the base recipe, how to evaluate, known flaws and fixes, open questions, each
  with its confidence and sources
- optional: the dataset summary (counts, captions, median size, aspect ratios, near-duplicate and small-image counts,
  trigger word, warnings)
- optional: the recommendation (goals, steps, the settings table, warnings)
- optional: the run analysis (job name, model, whether it finished, a few key settings, the likeness table, the
  detected findings and the fixes you proposed)
- your question

**Not sent:** your images, your captions and your folder paths. A folder shows as "(local folder)", and a file by its
name only.

**Sent as they are:** the trigger word, the job name and anything you type in the question. If one of them is a person's
name, the AI service sees it. If you leave the trigger box empty, the app makes the trigger from the first dataset
folder's name, so type a neutral one if that folder is named after a person.

The text goes to the AI service behind the tool you chose, the same as anything else you type into that tool. Don't
ask if you wouldn't use that tool for it.

## When it fails

| Message | What to do |
| --- | --- |
| Not installed (`...` not found on PATH) | Install the tool and sign in, then restart this app so it finds it |
| Not signed in | Run the tool once in a terminal and sign in |
| Reports a quota or rate limit | Try again later, or choose another provider |
| Did not finish in time | The ten-minute limit passed. Try a shorter question, or leave out a section |
| Returned no answer | Try again, or use another provider |

The tool's own output is shown under the message.
