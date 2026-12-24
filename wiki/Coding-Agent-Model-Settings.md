# Model Settings

*New in 0.7.0; thinking, GPU split, draft tuning and the memory estimate added in 0.8.0.* You can choose the model and tune it without leaving the Coding Agent.

## Switching models

Click the **model name in the top bar** to open a menu of the models in RulZ LLM Suite. Models that are already loaded ("ready") are listed first and start right away. A model that isn't loaded is loaded by RulZ on the first request.

The menu's models are greyed out while a task is running, and a task always finishes with the model it started with. The same choice is also in **Settings → AI model**; a model picked there during a task is used from the next task.

While the [queue](Coding-Agent-Projects-and-Tasks#the-queue) runs, the model, the server address and the API key can't be changed. Pause the queue first (since 0.29.0).

**Model settings…** at the bottom of the menu opens Settings. Under the model picker, click **Model settings** to expand it. It has two parts.

## How it writes

These settings change how the model writes its answers. They're **saved per model** in the Coding Agent, and an empty box uses the recommended value shown in grey.

| Setting | What it does |
| --- | --- |
| **Creativity (temperature)** | Lower gives more predictable code, higher gives more varied answers. Range 0 to 2. |
| **Top P** | Only considers the likeliest words that together add up to this share. Range 0 to 1. |
| **Top K** | Only considers this many of the likeliest words. 0 means no limit. |
| **Repeat penalty** | Values above 1 discourage the model from repeating itself. |
| **Longest answer (tokens)** | The upper limit for one reply or tool call. Default 16384. The agent also keeps it within what's left of the context. |

### Thinking

For models that can reason before answering: whether they think and how much.

<details>
<summary>More details</summary>

For models that can reason before answering, such as Qwen3 or Gemma 4. Coder models usually can't, so these settings do nothing for them.

| Setting | What it does |
| --- | --- |
| **Think before answering** | **Model's default**, **On** or **Off**. |
| **Reasoning effort** | Minimal to Max, for models whose template takes one. **Template's default** leaves it to the model. |
| **Thinking budget (tokens)** | The most it may think before it must answer. Empty means no limit, and 0 skips thinking entirely, so no thoughts show (a warning next to the field says so since 0.10.0). |
| **When the budget runs out, add** | An optional nudge such as "Time to answer." Shown once a budget is set. |

**Off** wins over the effort and the budget. These are sent the same way RulZ LLM Suite's chat sends them. To see what the model thought, open the **Thinking** box above its reply ([Projects and Tasks](Coding-Agent-Projects-and-Tasks#thinking)).

Whether that box stays open after the answer starts is not a per-model setting: it's the **Keep thinking open after the answer** switch near the top of **Settings** (since 0.11.0), and it applies to every model.

**Recommended values:** Qwen3-Coder models use Qwen's published settings (temperature 0.7, top P 0.8, top K 20, repeat penalty 1.05). Other models use RulZ LLM Suite's defaults. **Back to recommended** clears your values for that model.

- When RulZ LLM Suite has its own Coding values for the model, the button is **Use LLM Suite's Coding values** instead, and it keeps your **Longest answer**.
- Changes apply from the agent's next step. (Summaries of older conversation keep a fixed low temperature.)

</details>

## How it loads

How RulZ LLM Suite loads the model: context length, GPU offload, flash attention and more. Shared with the LLM Suite's own settings.

<details>
<summary>More details</summary>

These settings decide how RulZ LLM Suite loads the model. They're **saved in RulZ LLM Suite** as that model's load defaults, the same ones its **My Models** page uses, so both apps always agree.

| Setting | What it does |
| --- | --- |
| **Context length** | How much the agent can keep in mind at once. Empty means as much as fits in memory. The hint shows the model's maximum. Bigger projects need more. |
| **GPU layers** | How much of the model goes on the graphics card: **Auto**, **All**, or a number. |
| **Expert offload (MoE)** | Shown only for mixture-of-experts models, with RulZ LLM Suite 0.14.0 or later. **All experts on CPU** keeps the model's expert weights in system RAM and the rest on the graphics card; **First N layers…** does that for the first N layers. A big MoE model runs much faster this way than with fewer GPU layers. Pair it with **GPU layers: All**. The memory estimate counts the experts as RAM. |
| **Flash attention** | Faster and uses less memory on most GPUs. Auto, On or Off. |
| **Memory cache type (K / V)** | `q8_0` roughly halves the cache's memory with little quality loss. A quantized V cache needs flash attention. |
| **Speed up with a draft model** | Uses the model's draft sidecar (MTP) for speculative decoding, if it has one. The hint says so when the model has none. |

</details>

### GPU split

Shown when you have two or more graphics cards.

- **All, automatically** lets llama.cpp spread the model over every GPU.
- **One GPU only** puts it all on the GPU you pick.
- **Fill GPU0 first**, **Fill GPU1 first** and so on (since 0.32.0, Android 0.24.0; needs RulZ LLM Suite 0.83.0 or later) puts as many whole layers as fit on that GPU, the rest on the other GPUs, and what is still left in system RAM.
  - **Most VRAM to use on GPU0 (GB)** sets a limit from 0.5 to 1024 GB; empty means **Auto**, which uses the GPU's free memory minus a 5% margin.
  - Below it you see where the layers would go, for example "28 layers on GPU0, 9 on GPU1, 4 in system RAM".
- **Custom split** shows a slider per GPU.
  - The sliders always add up to 100%, and moving one rescales the others.
  - Next to each slider, RulZ's estimate shows how much that GPU will hold against its free memory, in red if it won't fit.
  - A new custom split starts in proportion to each card's memory.

### Draft model (MTP)

Which draft model speeds up the answers, and its settings.

<details>
<summary>More details</summary>

Shown when **Speed up with a draft model** is on and the model has a draft, or there are draft files to pick from. The switch's hint says what **Automatic** uses.

**Draft model** (RulZ LLM Suite 0.3.9 or later) picks which draft RulZ uses:

- **Automatic**: what RulZ found with the model. That's its built-in MTP layers if it has them, or else a draft file in the same folder.
- **Built-in MTP layers**: many Qwen 3.5 and later "MTP" models carry these inside the model file, so no separate file is needed.
- **A draft file** from anywhere in RulZ's models folder, shown with its folder. This lets other quantizations of the same model share one `mtp-*.gguf`.

The draft must come from the same base model, or it won't load or will only slow things down. **Run the draft on** is hidden for built-in layers, because they run on the model's own weights.


| Setting | What it does |
| --- | --- |
| **Tokens to draft per step** | More can be faster if most drafted tokens are accepted. RulZ LLM Suite defaults to 2. |
| **Fewest tokens worth drafting** | Skips drafting below this. |
| **Least draft confidence** | Stops drafting when the draft is less sure than this (0 to 1). |
| **Draft sampling** | Auto, Greedy or Probabilistic. |
| **Run the draft on** | Auto, GPU or CPU. |
| **Draft cache type (K / V)** | The draft's own KV cache types. |

</details>

### Memory estimate

A badge shows whether the model with these settings fits on your GPU, before you save anything.

<details>
<summary>More details</summary>

Under the settings, a badge shows RulZ's estimate: **Fits in VRAM**, **Partly on CPU (slower)**, **Likely out of memory** or **VRAM unknown**, with how much goes on the GPU and in RAM. It updates shortly after each change ("with these changes") without saving anything.

Changes wait until you press **Save** (or **Save and restart model** when the model is loaded), because saving restarts a loaded model and it's unavailable for a moment. This can't be done while a task is running. Press Stop or wait first. **Cancel** throws away unsaved changes.

The line next to the button shows whether the model is loaded and with how much context. "Using RulZ LLM Suite defaults" means this model has no saved settings of its own yet.

**Requirement:** load settings need **RulZ LLM Suite 0.3.5 or later**, the GPU split, draft tuning and memory estimate need **0.3.7 or later**, expert offload needs **0.14.0 or later**, and **Fill GPU n first** needs **0.83.0 or later**.

- With 0.3.5 or 0.3.6 those controls are hidden, and only the settings you change are sent.
- With an older version, this section says to update it. You can still change these settings on RulZ LLM Suite's My Models page. (Technical details: [load-config endpoint](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite-Local-API-Server#load-settings-from-other-apps).)

</details>

## Settings per mode

Normal tasks use the model's Coding settings from RulZ LLM Suite; reverse-engineering tasks use its Reverse engineering settings.

<details>
<summary>More details</summary>

Since **0.23.0**, with RulZ LLM Suite 0.35.0 or later, the agent uses the [settings per mode](LLM-Suite-Loading-Models#settings-per-mode) you gave the model there:

- A normal task uses **Coding**; a reverse-engineering, practice or batch task uses **Reverse engineering**.
- **Sampling**: for Coding, values you set under *How it writes* win over the Suite's. For Reverse engineering the Suite's are used as they are. The longest answer is always this app's.
- **System prompt**: the mode's prompt is added after the agent's own instructions. The safety rules come first.
- **Load settings**: **Settings for** (under *How it loads*) shows and changes each mode's.
  - When the model is loaded with other settings than the mode has, a bar above the message box offers **Reload with ... settings**.
  - **Keep as is** hides it until the model is loaded again.
  - Nothing reloads by itself, and not while a task or a batch run goes.

The settings are read once when a task starts, and the conversation says in one line what was used.

</details>

## Models on a rented computer

Models that RulZ LLM Suite runs on [vast.ai](LLM-Suite-vast-ai) are marked **on a rental** in the model lists. Your messages, the PDFs you attach, the files the agent reads and what its tools return are sent to that computer.

- A rental's model is used only when you choose it yourself, never as a stand-in. Every other request tells LLM Suite not to answer on a rental.
- If it is gone, or a model you chose as a local one runs on a rental now, the app says so and waits until you choose.
- Its load settings are read-only here. Loading and unloading stay on LLM Suite's vast.ai page.
- A [batch run](Coding-Agent-Extra-Tools-MCP#practice-tasks-and-batch-runs) there asks first, for every run.
- Since 0.29.0, [Get help from another model](Coding-Agent-Projects-and-Tasks#get-help-from-another-model) and **Start queue** ask for your yes first when the model is on a rental.

## OpenRouter models

Since 0.24.0, with RulZ LLM Suite 0.36.0 or later, the model list also shows [OpenRouter](LLM-Suite-OpenRouter) models, the ones you allowed for other apps in the Suite.

They are marked **OpenRouter, Free** or **OpenRouter, Paid**, and a warning says that your messages, the PDFs you attach, the files the agent reads and what its tools return are sent to OpenRouter and may cost money.

- An OpenRouter model is used only when you choose it yourself, never as a stand-in. If it is no longer listed (for example the key was removed), the app says so and waits until you choose.
- It has no load settings here. Its context limit is set on RulZ LLM Suite's OpenRouter page, and the app points you there when a task needs a bigger context.
- A **Cost** readout next to the Memory meter shows what the task has cost so far, from OpenRouter's own numbers (it is hidden while there is no cost). Requests that were cut off are not in it; RulZ LLM Suite's OpenRouter page has them. RulZ LLM Suite's daily spending limit applies.
- When the Suite's daily limit, the key, the credits or the rate limit refuse a request, the task ends at once with the server's sentence and is not tried again, because a retry could cost money. A [batch run](Coding-Agent-Extra-Tools-MCP#practice-tasks-and-batch-runs) stops and keeps the rest of its tasks for later.
- A batch run on an OpenRouter model asks first, for every run, and never moves to another model by itself.
- Since 0.29.0, [Get help from another model](Coding-Agent-Projects-and-Tasks#get-help-from-another-model) and **Start queue** ask first when the model is at OpenRouter.

## From the phone

Since [RulZ Coding Agent for Android](Coding-Agent-Android-App#model-and-settings) 0.3.0, the phone has the same Model settings (**Settings → AI model → Model settings**), except **Expert offload (MoE)**, which is only here; a value set here is kept when the phone saves other changes.

- Tapping the model under the project name opens a quick switch.
- Changes made there are saved on the computer, so both stay in sync.
- Older phone versions can only pick the model; their tasks still use the settings saved here.
