# AI Tagging and Search

*New in 1.5.0. Optional, and off until you turn it on.*

A vision AI model can describe your photos in more detail than the face models, and check them for anything you name, such as `red sweater`. RulZ talks to an AI server you choose. **While AI is off, RulZ never sends a photo anywhere.**

## Choose a server

Off by default. Pick your own OpenAI-compatible server with a vision model (Ollama, LM Studio, vLLM or llama-server), or Training Captioner's server.

<details>
<summary>More details</summary>

Open **Library ▸ AI tagging and search** (or choose **AI settings...** from the **AI** button on the Photos page) and pick one:

| Option | What it uses |
| --- | --- |
| **Off** | Nothing (the default). |
| **My own server** | Any OpenAI-compatible server: Ollama (`http://127.0.0.1:11434/v1`, the default), LM Studio (`http://127.0.0.1:1234/v1`), vLLM or a running llama-server. See below. |
| **Training Captioner's server** | The server you already set up in the [[Rulz Training Captioner|Training-Captioner]]. See below. |

**My own server**

- Type the model name or press **Load models**. It must be a vision model; for Ollama, for example, `qwen2.5vl:7b` or `gemma3` (install with `ollama pull qwen2.5vl:7b`).
- Several addresses separated by commas share the work.
- Fill in **Server address**, **Model** and **API key** (the key only if your server needs one). Changes are saved as you type.
- The key is stored as plain text in `ai_settings.json` in the data folder. It is sent only to the address you typed, not to one that server forwards to.

**Training Captioner's server** (for power users)

- RulZ reads the Captioner's server settings and never changes them.
- With an external server (Ollama, LM Studio...) it uses the same address and model.
- With the Captioner's llama.cpp setup, RulZ uses the Captioner's llama-server while it runs, and waits for it if it is still loading its model.
- Otherwise it starts its own copy on its own ports (from 8190), which closes with RulZ, with **Stop AI server**, or when you switch AI off or to another server. Two copies of the model need twice the VRAM.

**Test connection** sends a small red test picture and checks that the model names its colour, so you know it can see images.

If the server is on **another computer**, the card says so in red, and RulZ asks before sending the first photo to each such server, every time RulZ starts.

</details>

## Tag photos with AI

Use the **AI** button on the Photos page, the selection bar, a photo's right-click menu, or **Tag with AI** in the viewer. Pick this photo, the selected photos, the photos shown, or all photos.

The model lists what it sees: people and their clothing, objects, places, weather, colours and the kind of picture. The tags show in the [[Photo Viewer|Image-Organizer-Photo-Viewer]] (click one to search for it), and the search box finds photos by any word of a tag: `sweater` finds `red sweater`, and `dogs` finds `dog`.

## Look for something

From the same places, choose **Look for...** and type what to look for, for example `red sweater`. To look for several things, separate them with commas. The model answers YES or NO for each photo. When you start from the Photos page, the matches show up there as they are found.

## What is kept

- Tags and YES/NO answers are stored in your library, so nothing is asked twice. Searching for the same text later shows the results straight away, and the dialog's button reads **Show results** (nothing is sent).
- Photos already tagged or checked are skipped unless you tick **Tag again** / **Check again**.
- An edited photo counts as not tagged or checked yet. A deleted photo takes its results with it.
- **Forget the selected search** (in the Look for dialog) and **Clear AI results...** (Library) remove results.
- Unclear answers (neither YES nor NO, "not sure" or "yes, maybe", a reply cut off) and failed requests are not kept, so the next run asks again.

## Searching AI results

The normal search box finds AI results too (see [[Search and Filters|Image-Organizer-Search-and-Filters]]):

- Someone's full name, and groups made only of expressions, directions or poses (`smiling`), still mean what they did.
- Other words are looked up in your Look for searches and AI tags, as written (`woman in red dress`), before matching one word or part of a name: `car` finds the tag "car", not Carl.
- `Mom, red sweater` finds photos with Mom where the AI found a red sweater.
- Text in quotes, like `“smiling”`, means only the AI's results for exactly that text.
- For a Look for search, a NO answer wins over a tag with the same words.

## Advanced settings

**Advanced...** has three tabs. **Tagging** holds the instructions (system prompt), the request, **Tags kept per photo** and a token limit. **Look for** holds the instructions, the question and a token limit. **Model and server** holds **Temperature**, **Image size sent** (1024 px by default), **Requests at a time**, **Reply timeout**, **Turn off thinking (recommended)** and the first port for RulZ's own llama-server (8190 by default).

> **Warning:** RulZ reads the model's replies by their format. Tagging must reply with a comma-separated list, and Look for with a reply that starts with YES or NO. Changing the prompts can make every reply unreadable.

The page is locked until you tick *I understand*, and saving lists what changed and asks again. `{query}` in the Look for question is replaced by what you look for. **Restore defaults** puts the built-in prompts back. Results saved before a change stay as they are.

## Running jobs

One AI job runs at a time. Its progress shows in the sidebar with **Stop**; requests already sent finish first, and everything found so far is kept. With several things to look for, each photo is checked for all of them before the next one, so a stopped job has checked some of the photos for everything.

When a Look for job has finished, **Show results** in the sidebar searches the Photos page for its description (the first one, if the job had several) and **Dismiss** hides the box. It can run while a library scan runs.

If a server doesn't accept the connection within 10 seconds, RulZ counts it as down: with several addresses the others take over its photos, and when none answers the job stops. A server that refuses 5 photos in a row and a plain test picture too (wrong model name or key, a model that doesn't fit in memory) also counts as down. Model replies and llama-server messages go to `ai.log` in the library data folder.
