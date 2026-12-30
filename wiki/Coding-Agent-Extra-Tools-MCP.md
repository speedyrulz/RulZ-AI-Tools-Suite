# Extra Tools (MCP)

Tool servers you set up in RulZ LLM Suite (on its **MCP** page, saved in `%APPDATA%\RulZ LLM Suite\mcp.json`) work in the Coding Agent too, with nothing to set up twice. An example is [REA](https://www.npmjs.com/package/rea-agents) for reverse engineering.

**Settings → Extra tools** lists them and shows whether each is running. **Start now** starts them. Otherwise they start the first time the agent needs one.

Ask for them by name: "use REA to study the app in C:\Apps\Viewer".

## Recording tasks for reverse-engineering training

Off by default: RulZ LLM Suite records each task exactly as the model saw it, to fine-tune the model later.

<details>
<summary>More details</summary>

**Settings → Record tasks for reverse-engineering training** (off by default) has RulZ LLM Suite record each task exactly as the model saw it, for fine-tuning the model to get better at reverse engineering. The tasks show on the Suite's [Reverse Engineering](LLM-Suite-Reverse-Engineering#sessions-from-other-apps) page, labelled *RulZ Coding Agent*. Grade them there and export the good ones as `train.jsonl`.

- Each model turn carries an `x-rulz-re-session: agent-<task id>` header. The task's title, project folder and request are sent once.
- The agent's note-tidying summaries are not recorded.
- Needs RulZ LLM Suite 0.13.0 or later; older versions ignore it. The Suite also records them only while **Record sessions from other apps** is on in its Reverse Engineering settings (it is by default). Leave it off for normal coding.
- The Suite's built-in **calc** tool and RE instructions are only in the Suite's own Reverse Engineering mode. To give the agent calc, add it to `mcp.json`.

</details>

## Reverse engineering tasks

The **Reverse engineering** button runs the same analyse and clone tasks as RulZ LLM Suite's Reverse Engineering page, in the open project. These tasks are recorded in the Suite by default (**Record for training**), even when the setting above is off.

<details>
<summary>More details</summary>

Since 0.18.0, the **Reverse engineering** button in the top bar (and a card on a new project's first screen) starts the same tasks as RulZ LLM Suite's [Reverse Engineering](LLM-Suite-Reverse-Engineering) page, run by the agent in the open project. It needs RulZ LLM Suite 0.15.0 and the REA tools set up there.

- **Start a task**:
  - **Analyse** a program or folder (**File…** or **Folder…**) with the Suite's question templates, such as Overview, License check or Network, or your own question.
  - **Clone** it: specific pieces (with the Suite's presets) or the whole program, as new code in the language you pick. The code is written into the project, with a `NOTES.md` and a `README.md`.
- **Practice**: the RE training kit's tasks, with how often each was tried and solved.
  - Filter by family or by **Not solved yet**.
  - **Start** has the Suite copy the task's program into a fresh work folder.
  - When the agent finishes, its `ANSWER:` line is checked, and the chat says whether it was solved or failed (with the right answer).
  - Since 0.22.0 this tab also has the kit folder, family tiles, batch runs and a scoreboard; see [below](#practice-tasks-and-batch-runs).
- **Done**: every RE session the Suite knows, both its own chats and other apps' tasks, with kind, grade, source and tool rounds. Filter by grade.

**Record for training** (on by default) records these tasks in the Suite even when **Record tasks for reverse-engineering training** is off, and practice tasks are graded there automatically.

- Analyse and clone tasks are graded by you on the Suite's page.
- The top of the window shows how many sessions are solved and whether recording is on in RulZ LLM Suite (its **Record sessions from other apps** option, which both kinds of recording need); the refresh button reloads the lists.

</details>

### Practice tasks and batch runs

The **Practice** tab runs the RE training kit's tasks, one at a time or as a scored batch, like the Suite's own practice panel.

**Nobody approves anything in a batch run:** what would ask for your OK is allowed. Only use kits you trust, because the agent runs their programs on this computer.

<details>
<summary>More details</summary>

Since 0.22.0 (with RulZ LLM Suite 0.27.0) the **Practice** tab works like the Suite's [Practice tasks](LLM-Suite-Reverse-Engineering#practice-tasks) panel. From the top:

- **Kit folder**: type a folder or pick one. Saving it changes RulZ LLM Suite's kit folder too, so both apps use the same kit. It must be a folder on this computer.
- **Family tiles**: one per task family, with *solved / total solved · tried*. Click one to show only that family (in the list and in the batch run); click it again to show all.
- **Start next task**: starts the next task nobody has solved yet, the one tried least first.
- **Batch run**: works through practice tasks one after another in the open project, each graded by the Suite. Set **At most** (empty means all), **Tries per task**, **Minutes per task** (a task that runs longer is stopped and counts as timed out), **Only unsolved**, the family and an optional **Label** (for example *base* or *lora-v2*), then **Start batch run**.
  - While it runs you see which task it is on, how long it has taken and the score so far. **Stop after this task** lets the current task finish; **Stop now** stops it, and that task counts as not tried. Pressing **Stop** on a single task skips to the next one.
  - After three tasks in a row that fail with a network error, a timeout or a server-side failure (RulZ LLM Suite was closed, say), the run stops, and those tasks count as not tried. Check RulZ LLM Suite and start a new run (since 0.35.0).
  - When the Suite says that one task can't be prepared, that task shows the Suite's reason and the run goes on.
  - The run lives in the computer's app, so it carries on when the phone disconnects. While it runs, other tasks, undo and redo, opening or closing a project and changing the kit folder are refused.
  - **Nobody approves anything in a batch run.**
    - Tools that would ask for your OK are allowed for that task, questions to you get the answer "decide this yourself", and an agent that gets stuck ends that task as a failed try (since 0.35.0; before, as an error that was not scored, so newer scores can be a little lower).
    - Commands the [safety rules](Coding-Agent-Approvals-and-Safety) refuse are still refused.
    - Only use batch runs with kits you trust: the agent runs their programs on this computer.
- **Scoreboard**: every saved run, newest first (200 kept), with its label, model, score (solved of graded tries), tasks solved, median tool rounds and time. Open one for the per-family scores and each task's result, with the answer given and the right one. **Remove** deletes a run (not while it runs).

Since **0.23.0** the counts, **failed** tries and **Only unsolved** are those of the model in use (RulZ LLM Suite 0.34.0 or later; before that all models count together).

- A batch run on a model on a [rented computer](Coding-Agent-Model-Settings#models-on-a-rented-computer) needs a yes, for every run, and stops when the model moves to a rental during the run.
- Since 0.34.0 a batch run stops when another model is picked or loaded meanwhile, because its results are for one model.

</details>

### Skills

RE tasks can use the Suite's skills: written methods for kinds of reverse-engineering work.

<details>
<summary>More details</summary>

Since 0.26.0 (with RulZ LLM Suite 0.44.0) RE tasks can use the Suite's [skills](LLM-Suite-Reverse-Engineering#skills): written methods for kinds of reverse-engineering work (the 22 bundled REAP skills plus your own skills folder, set in the Suite).

- The task's instructions list the skills, and the model loads the one that fits with the `load_skill` tool. It only returns the skill's text, so it never asks for your OK, in batch runs and with rented or OpenRouter models too.
- **Analyse** and **Clone** tasks get skills when the Suite's **Offer skills to the model** option is on.
- **Practice** tasks and batch runs have a **Skills** switch, off by default, so practice results stay comparable with earlier runs. A batch run saves it and shows a *skills* badge on the scoreboard. With Skills on, a task or run that can't read the skills (an older Suite, a failed read) doesn't start: it never runs without them.
- The list is read once when a task starts, and running a task again keeps its setting.

</details>

## How tools are offered

Some servers have hundreds of tools (REA alone has 207, about 240K tokens of descriptions), so none are sent up front. Instead, the model gets two tools:
- `find_tools` searches the available tools by keyword.
- `load_tools` loads the ones it needs, which are offered from the next step.

Loaded tools may use 15% of the context. When they'd go over that, the oldest are unloaded first. The servers' own advice to the model is added to the system prompt.

## Approvals

- A server's ordinary tools ask **once per task**, with an **Allow for this task** option.
- Tools the server marks as **destructive** (running or instrumenting programs, installing to a phone, and so on) ask separately, one tool at a time. **Allow for this task** on one of them covers only that tool; **Allow** asks again next time.
- **Hands-off** skips the question only for ordinary tools.
