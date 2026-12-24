# Coding Practice

*New in 0.31.0. Not yet tried with a real model.* **Coding practice** measures how well the model in use builds small web pages on its own. Use it to compare models, and to compare the same model with different settings. Open it with the trophy button at the top of a project, or on the start page.

## What it measures

A built-in kit of **8 tasks**:

- **6 build tasks** that start from an empty folder: a counter, a to-do list, a temperature converter, a tip calculator, tabs, and a sign-up form check.
- **2 fix tasks** that start from a small page with a bug: a cart total, and a filter that drops the last item.

## Starting a run

1. Open **Coding practice** (the trophy button).
2. Choose **all tasks**, just the **build** tasks or the **fix** tasks (a family), or **one task**.
3. Choose **1 to 3 tries** per task.
4. Start the run.

A run **keeps the model busy the whole time**, like a batch run, so it keeps the graphics card working. Models on a rented computer or at OpenRouter need their switch on first, for every run, the same yes as for batch runs.

<details>
<summary>More details</summary>

**Each task** runs on its own, with no one to ask, for at most **15 minutes**. It may only read and change files in its own folder and look at its own page (a file in that folder, never a web address, not even one on this computer).

**What practice tasks can't do:**

- Run commands (whatever your approval level).
- Use tool servers (MCP), or skills.
- Read files outside their folder, or look at other programs' pages or web addresses.

**How a task is graded:** after the task, anything it started and **Run my app** are stopped (if they can't be stopped, the task counts as could not grade). Then the app grades the folder itself, outside your project: it opens the page in a hidden window and clicks through the task's own checks. A task is:

- **works**,
- **broken**, or
- **could not grade** (the check window failed). A task that could not grade, and errors, are shown but **not counted**.

**What stops a run:**

- You press **Stop after this task** or **Stop now**.
- The model, where it runs, the server address or its settings change during the run.
- The model's settings can't be read within 30 seconds.
- Three tasks in a row fail with a server or connection error.
- A rental or OpenRouter refuses the model.
- A task doesn't stop within a minute of its time limit.
- The app closes.

A run that ended early shows as **stopped**, with the reason.

</details>

## The scoreboard

The scoreboard shows, for build and fix tasks, how many were solved out of how many were tried, and the average time per task. There is **one row per combination of**:

- the model,
- its settings (mode, sampling, **reply length**, context size and **your instructions**),
- and the version of the task kit.

Skills and tool servers are always off in practice. Project notes are not part of a row, because practice folders start empty. Runs of different kit versions are never mixed.

## While a run is going

Nothing else runs while a practice run goes: no task, no queue, no batch run, no [GitHub save](Coding-Agent-Run-and-Share#save-to-github).

<details>
<summary>More details</summary>

- The practice task can't be stopped, answered or changed from the project or from the phone. **Stop** the run in Coding practice instead.
- The settings the run depends on are **locked**: the server, the model and its load settings and mode, sampling, reply length, your instructions, the approval level and the like. The theme and phone access can still be changed.
- Switching project is locked too.
- The app stays on the server address the run started with. If RulZ LLM Suite stops answering there, tasks fail as server errors instead of moving to another address.

</details>

## Folders and your project

Each task runs in a fresh folder, `coding-practice\<run>\<task>-<try>`, in the app's data folder. It opens like a project but never shows in your recent projects. **Open folder** shows it.

<details>
<summary>More details</summary>

- **Your own project opens again** when the run ends. If the app closes or crashes during a run, it opens again the next time the app starts. If the note of which project to reopen can't be read, no run starts until you open your project yourself and delete `coding-return.json` in the app's data folder.
- **Pages stay in their folder.** A practice page can load nothing but the files in its own folder. Since 0.37.1 it also runs no background scripts (web workers), because they could read other files on the computer.
- **Kept for 30 days.** Practice folders, with their Undo history, are deleted when the app starts 30 days after the run. The scores stay.
- **Removing a run** deletes its folders at once (not while one of them is the open project). Anything that can't be deleted then, such as a locked file, is deleted at the next start.

</details>

## On the phone

The [Android app](Coding-Agent-Android-App) (0.22.0, needs RulZ Coding Agent 0.31.0 on the computer) has a **Coding practice** sheet in the Project menu. It shows the computer's scoreboard and its runs, **read only**. Runs are started and stopped on the computer only.

See also [Approvals and Safety](Coding-Agent-Approvals-and-Safety#save-to-github-and-coding-practice) for what practice tasks may do.
