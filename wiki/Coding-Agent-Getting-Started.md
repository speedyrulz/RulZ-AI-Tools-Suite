# Getting Started

## What you need

- Windows 10 or 11.
- [RulZ LLM Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/rulz-llm-suite) with at least one model. **Qwen3-Coder** works best. A larger context length (32K or more) lets the agent take on bigger projects.
- Optional: [Git for Windows](https://git-scm.com/download/win), which makes Undo faster and more exact. Without it, files are copied aside instead.

## 1. Start the RulZ server

In RulZ LLM Suite, open the **Developer** page and click **Start server**. If LM Studio is also running, it uses port 1234, so set RulZ to port **1235**. The Coding Agent looks on both ports.

## 2. Install the Coding Agent

The easiest way is the **RulZ AI Tools Suite** launcher: click **RulZ Coding Agent** (under **LLM**) and then **Install**. It runs the setup for you and shows an **Update** button when a new version is out (see [Installing and Updating Apps](Installing-and-Updating-Apps)).

Or download `RulZ-Coding-Agent-Setup-<version>.exe` from [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) and run it. The installer isn't code-signed, so Windows SmartScreen may warn about an unrecognized app the first time: choose **More info → Run anyway**.

To run from source instead, install [Node.js](https://nodejs.org) 22.12 or newer, then use `install.bat` and then `run.bat` (`run.bat dev` starts with hot reload, `run.bat build` rebuilds first).

## 3. The first-run wizard

![First-run wizard](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-coding-agent/docs/screenshots/first-run-wizard.png)

The wizard:
1. finds RulZ LLM Suite,
2. lets you pick a model,
3. explains approvals (see [Approvals and Safety](Coding-Agent-Approvals-and-Safety)),
4. creates your first project. New projects go in `C:\coding` by default. Click **Choose folder** to put one somewhere else, or change the default under **Settings → Show details → New projects go in**.

## 4. Ask for something

Type what you want and press **Enter**. **Shift+Enter** starts a new line, and **Esc** or **Stop** stops the agent at any moment, even mid-command.

Good first requests:
- "Make a to-do list app with a window, where I can tick items off."
- "Make a website that shows a clock in big numbers."
- "Make a Python script that renames all photos in a folder by the date they were taken."

## Choosing the look

The sun/moon button in the top bar switches between dark and light. **Settings → Look** also offers **Same as Windows**.
