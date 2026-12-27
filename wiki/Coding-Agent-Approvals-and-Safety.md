# Approvals and Safety

![Approval prompt before a command](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-coding-agent/docs/screenshots/approval.png)

## Approval levels

Choose a level in the first-run wizard or in **Settings → When should I ask you first?**

| Level | Asks before |
| --- | --- |
| Careful | every file change and every command |
| **Balanced** (default) | every command and every delete. File edits run freely, because Undo covers them. |
| Hands-off | deletes and risky commands only |

**Exception:** in a reverse-engineering [batch run](Coding-Agent-Extra-Tools-MCP#practice-tasks-and-batch-runs) nobody is asked. What would ask is allowed; what is always refused stays refused. Only use batch runs with kits you trust.

## Always asks, at every level

- deleting anything (deleted files go to the Recycle Bin)
- installing software for the whole computer (since 0.35.0 also `gem install`, `go install` of a package with a version, `uv tool install`, and global Bun or .NET tools)
- using admin rights
- touching anything outside the project folder, also when the path is written as Linux tools do (`/mnt/c/…`, `/c/…`)
- changing Windows settings
- closing other programs
- sending anything to the internet (`git push`, publishing; since 0.35.0 also a value put in a web address, such as `https://example.com/?q=$name`, but not in this computer's own addresses)

When a command does several of these, the question names them all, and **Allow for this task** covers only those (since 0.15.0).

## Always asks, every time

Code that is hidden or put together while it runs can't be checked before it runs, so it is asked about every time, even after **Allow for this task** (since 0.15.0):

- an encoded script (`powershell -enc …`) that can't be decoded, or that comes from a variable or a file (`powershell -enc $x`, since 0.35.0)
- `Invoke-Expression`/`iex`
- a command whose name is built from pieces
- programs or scripts downloaded from the internet
- a delete that may work out a place above the project while it runs (since 0.31.1)

An encoded script that can be decoded is checked as what it really runs, like any other command.

<details>
<summary>What counts as a name built from pieces</summary>

Since 0.19.0 that also covers:

- names put together with `+=`, `-replace`, `-split`, `.Substring()`, reversing, character codes or a wildcard lookup (`Get-Command *-Computer`)
- an alias set to such a name
- a name called after `return` or inside another PowerShell's `-Command "…"`
- cmd's own variables (`cmd /c "set a=…&& call %a%…"`)

</details>

## Saved checks

*New in 0.28.0.* Saving a [saved check](Coding-Agent-Run-and-Share#saved-checks) needs no approval. Trying out its page the first time asks at the careful level, like the agent's own page checks (one question per run when the app runs them).

Starting your app for a check is asked like any command: at balanced and careful, and every time when the command has risks.

<details>
<summary>More about that question</summary>

- It is never remembered, and **Allow for this task** on these questions counts only once.
- It never covers the agent's own commands.
- A start command the safety rules refuse never runs, and a check that needed it says it could not run.
- If the start script (the `package.json` scripts, or the file the command names) changes between your yes and the start, the app is not started.

</details>

## The queue and other-model help

*New in 0.29.0.* The [queue](Coding-Agent-Projects-and-Tasks#the-queue) approves nothing for you: every request is an ordinary task, so commands, questions and pauses wait for you exactly as at your approval level. Choose hands-off if you will be away.

[Get help from another model](Coding-Agent-Projects-and-Tasks#get-help-from-another-model) and **Start queue** both ask for your yes first when the model is on a rented computer or at OpenRouter, because your code and messages then go there. The app checks that yes itself, whatever the screen sends.

## Save to GitHub and Coding practice

*New in 0.31.0.*

- **[Save to GitHub](Coding-Agent-Run-and-Share#save-to-github)** runs on this computer only, never from the phone, and the AI model is not involved.
  - It saves to a private repository under your account, never makes one public and never forces a push.
  - Before anything is sent it checks every file for passwords and keys and stops if it finds one, and databases and `.env` files are never saved.
  - Nothing is sent until you press **Save to GitHub** in its dialog.
- **[Coding practice](Coding-Agent-Coding-Practice)** tasks run with no one to ask, so they are limited instead:
  - Each may only read and change files in its own fresh folder and look at its own page.
  - They can't run commands or use tool servers, whatever your approval level, and skills are off.
  - Models on a rented computer or at OpenRouter need the same yes as batch runs, because your prompts then go there.

## Always refuses

Some things the agent never does, whatever you allow: formatting disks, deleting outside the project, emptying the Recycle Bin (`Clear-RecycleBin`, or deleting its folder), editing the registry, turning off security software and more.

No text check can catch every way to work out a path, so still read a delete question before you say yes.

<details>
<summary>More details</summary>

The agent refuses these and explains why:
- formatting or repartitioning disks
- deleting outside the project, including in the folders of Linux itself when a command runs in WSL
- emptying the Recycle Bin, where deleted files wait, with `Clear-RecycleBin` or by deleting its folder (since 0.35.0)
- editing the registry
- turning off security software
- shutting down, restarting or signing out of the PC
- changing the user accounts on the PC
- downloading and running scripts unchecked; since 0.35.0 also a download piped into PowerShell, cmd, bash, Node.js, Python or another common interpreter

It sees through how a command is written: quotes, escape characters (`` ` `` and `^`), aliases, line breaks, typographic dashes and encoded scripts (since 0.15.0).

What "outside the project" also covers:

| Since | Also covered |
| --- | --- |
| 0.25.0 | Paths written with forward slashes from the root of the drive (`/Users/me`, `"/Program Files/x"`, or a folder of your own such as `/Projects` when it is there). |
| 0.25.0 | The root of the drive itself (`cd \`, `Get-ChildItem /`), `..` after a value (`$pwd\..`), a parent folder looked up while the command runs (`Split-Path $pwd`, `(Get-Item .).Parent`), and drive-relative paths such as `C:Windows`. |
| 0.27.0 | The drive root or the temp folder looked up while the command runs (`(Get-Item .).Root`, `$pwd.Drive.Root`, `[IO.Path]::GetPathRoot($pwd)`, `[IO.Path]::GetTempPath()`). |
| 0.31.1 | The drive, a parent folder or your user folder cut out of the current folder's path (`$pwd.Path.Substring(0,3)`, `%cd:~0,3%`, `${PWD%/*}`). |
| 0.31.1 | The same in Node and Python one-liners (`os.path.dirname(os.getcwd())`, `process.cwd().slice(0,3)`). |
| 0.35.0 | The temp folder and Windows' own folders reached from Node and Python one-liners (`os.tmpdir()`, `tempfile.gettempdir()`, `process.env.APPDATA`), and your user folder (`os.homedir()`). |

A web address inside a one-line script (`fetch('/api/users')`) is not taken for a folder, unless a folder of that name is really there at the root of the drive (`/Users` always is): put the delete and such a script in two commands.

</details>

## The question itself

The **Is this OK?** question says what the agent wants to do, names any risks, and quotes the agent's reason. **Show details** shows the exact command, or the file and its new text. Then choose:

- **Allow**: just this once.
- **Allow for this task**: the same kind of action (or the same risks) won't be asked about again until the task ends. Questions that are asked every time don't have this button (since 0.31.2, and Android 0.23.2).
- **Don't allow**: the agent is told no and carries on without it, or asks you what you'd like instead.

The question starts on **Don't allow**, and its buttons wait a moment before they work, so a key you press while typing can never approve anything. **Esc** or closing the question means no.

## Built-in guards

Checks that hold at every level: file tools only work inside the project folder, commands have a time limit, and **Run my app** never starts a command the agent would refuse.

<details>
<summary>More details</summary>

- **Path guard:** file tools only work inside the project folder. `..`, absolute paths elsewhere, and links that lead out are rejected.
  - Files inside `.git` folders can't be written, under any name (including Windows short names like `GIT~1`).
  - Names Windows keeps for devices (`nul`, `con`, `aux.txt`, `com1`…), names with a `:` (hidden file streams) and names ending in a dot can't be written either (since 0.25.0): such a file can't be deleted the usual way and breaks `git add`.
- **Commands** run in PowerShell in the project folder, with a time limit (10 minutes by default; change it in **Settings → Show details → Time limit for one command**).
  - The agent can give a single command its own limit, up to an hour.
  - If PowerShell finishes but a program it started keeps running and holding on to its output, that program is stopped after a few seconds and the agent is told to start it as a background command instead, so a command can't hang.
- **Run my app** never starts a command the agent would refuse, whoever wrote it. The way to run the app that the AI works out is also turned down when it hides what it runs, and a page it names must be an `.html` file in the project (since 0.19.0). See [Run and Share](Coding-Agent-Run-and-Share#run-my-app).
- **A command that can't be stopped** (Stop, or its time limit, couldn't end it) is given up after 5 seconds and reported as left running, so the task carries on; the app stops it the next time it starts (since 0.19.0).
- **Page checks** open only local pages or the project's own HTML files, in a hidden, sandboxed window. Internet addresses, network file addresses (`file://server/…`, since 0.35.0), downloads, pop-ups and permission requests are blocked.
- **[Trying out a desktop app](Coding-Agent-Run-and-Share#trying-out-desktop-apps)** (since 0.41.0) asks every time, at every level, even in Hands-off. Your yes counts for one start of the app as its code is at that moment. The app really runs, with your rights: only its data folder is replaced by an empty one.
- **Extra tools:** a tool server's ordinary tools ask once per task (with **Allow for this task**). Tools the server marks as destructive ask separately, one tool at a time, even in Hands-off: **Allow for this task** on one of them covers only that tool. See [Extra Tools (MCP)](Coding-Agent-Extra-Tools-MCP).

</details>
