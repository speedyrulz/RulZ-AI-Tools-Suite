# Projects and Tasks

A **project** is a folder on your computer. Each request you send is a **task**: the agent works on it step by step until it's done, needs your answer, or you stop it.

## Your projects

The start screen has two parts:

- **New project**: type a name and click **Create**. The folder goes in your projects folder (see [Getting Started](Coding-Agent-Getting-Started#3-the-first-run-wizard)), or click **Choose folder** to put it somewhere else. A folder of that name that already has files in it isn't reused: pick another name, or open it as an existing folder.
- **Your projects**: the projects you opened recently. Click one to open it. **Open existing folder** works on any folder, such as an app you already have. The **×** next to a project only removes it from the list; its folder is kept.

The arrow at the top left of a project goes back to this screen (not while a task is running).

Text you typed but didn't send stays with its project when you leave it or the phone opens another one (since 0.35.0). It is gone when the app closes.

## The workspace

The conversation on the left; the task's progress, its steps and the files it changed on the right.

<details>
<summary>More details</summary>

![Workspace](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-coding-agent/docs/screenshots/conversation-light.png)

| Area | What it shows |
| --- | --- |
| **Conversation** (left) | What you asked and what the agent says, in plain words. |
| **Task** (top right) | Which task the Steps and Files changed show: the latest one, or pick an earlier one from the list. |
| **Plan** (right, above Steps) | *New in 0.20.0.* The agent's own checklist for a bigger task, ticked off as it goes. See [The plan](#the-plan). |
| **Steps** (right) | Each action, such as "Installing the pieces your app needs", with a status icon. Click a step to see the exact command and its output. |
| **Files changed** | Every file the task created, changed or deleted. Click one to see the changes. |
| **Memory** (under the message box) | How full the model's context is, for example "23% of 100K", using the exact token counts RulZ reports. |
| **Drafts** (next to Memory) | *New in 0.10.0.* When the model drafts tokens ahead (a [draft model or MTP](Coding-Agent-Model-Settings#draft-model-mtp)): the share of drafted tokens it accepted and about how much writing time that saved. Hidden when the task didn't draft. |
| **Model** (top bar) | The model in use and whether it's ready. Click it to switch ([Model Settings](Coding-Agent-Model-Settings)). |

While the server reads a long request (more than about 4,000 tokens), the status line shows how far it has got, for example *Reading the project notes… 40%* (since 0.19.0).

</details>

### The plan

For a longer task the agent first writes a short checklist and ticks it off as it works.

<details>
<summary>More details</summary>

*New in 0.20.0.* For a task that takes more than three or four steps, the agent first writes itself a short checklist in plain words, such as "Build the main window", "Add the buttons", "Check that it works". It shows as **Plan** above the steps, with a count like "2 of 5 done":

- a tick: done,
- a spinner: the step it is working on,
- an empty circle: not started yet.

The agent updates the list whenever it finishes a step or changes its mind, so the list can change during a task. Small tasks have no plan. The plan is saved with the task: pick an earlier task under **Task** to see its plan again.

The plan is the agent's own note of what it means to do, not proof that it was done. A step still shown as started (a dot instead of a tick) after the task ended was never ticked off; read the agent's last message and try your app.

On a long task the plan also helps the agent itself: when older parts of the conversation are [summarised](#long-conversations), it gets its unfinished checklist back, so it knows what is left.

</details>

### Drafts

With a draft model, shows how many of the model's guesses were right and how much time that saved.

<details>
<summary>More details</summary>

*New in 0.10.0.* With a draft model or built-in MTP layers, the model guesses a few tokens ahead and keeps the guesses that turn out right. The **Drafts** readout shows that for the selected task (or the latest one): the acceptance rate, for example "94% accepted", and the time saved. Hover over it for the drafted, accepted and generated token counts and the writing time. The numbers are saved with the task.

The time saved is an estimate. Until the Coding Agent has seen this model write without drafting, it shows an upper limit ("≤ 3.1 s saved"), because the server doesn't report what drafting itself costs. Turn **Speed up with a draft model** off for one task and it learns the model's plain speed, after which the figure is exact and can even say "slower" when drafting doesn't pay off.

![A changed file as a diff](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-coding-agent/docs/screenshots/file-diff.png)

</details>

## PDFs

Since **0.23.0** you can attach PDFs to the message that starts a task: the paperclip in the message box, or drop them on it. Up to 10 per message, 50 MB each. The text may be empty.

- The agent reads them with its `read_pdf` tool, in parts for long ones, and can search them. It reads PDFs in the project the same way.
- Text only: scanned pages without text can't be read.
- Attached PDFs are copied into the app's data folder.
  - Deleting the message removes them, and **Run again** keeps them.
  - PDFs you attached but never sent are cleared when you open the project again after a day.
  - Ones uploaded from the phone and never sent are removed when the project closes while the phone is still connected (since 0.31.3).
- Practice tasks don't get the tool.
- With a model on a [rented computer](Coding-Agent-Model-Settings#models-on-a-rented-computer), what is read goes there.

## Pictures

*New in 0.29.0.* You can attach pictures to the message that starts a task, with the same paperclip as for PDFs (or drop them on the message box). PNG, JPEG or WebP, up to 4 per message, 10 MB each.

- The model must be able to see images. If it can't, the message is refused with a sentence that says so, and nothing is sent.
- A picture is checked by what is in the file, not by its name. It is scaled down to at most 1,536 pixels on its long side and saved again, so camera and place data (GPS) are not kept. A WebP is saved as a PNG or JPEG.
- The model sees the pictures of the task you send them with. In later tasks a picture is replaced by a line of text. Each picture counts as about 1,000 tokens of the model's memory.
- Pictures are kept in the app's data folder, not in the conversation or your project. They are removed when the message is deleted, with **Run again**, or when older history is folded into a summary. Pictures you attached but never sent are removed about a day after the project opens.
- Pictures can only be attached on this computer. The [Android app](Coding-Agent-Android-App#working-on-a-project) shows them as name chips.
- The agent can also see a [screenshot of your page](Coding-Agent-Run-and-Share#page-screenshots) when the model can see images.

## Thinking

Models that reason before answering show their thinking in a box above each reply, live, folding away when they start answering.

<details>
<summary>More details</summary>

Models that reason before they answer (such as Qwen3, Gemma 4, gpt-oss or DeepSeek-R1) get a **Thinking…** box above each of their replies in the conversation:

- It **opens and fills in live** while the model thinks, so you can follow its reasoning as it works.
- It **folds away** once the model starts answering (or moves straight on to a step), and then reads **Thought process**. To leave it open instead, turn on **Settings → Keep thinking open after the answer** (since 0.11.0); you can still fold it by hand.
- **Click it** to open or close it at any time, including for earlier replies. The thinking is saved with the project's conversation.
- Models that write their thinking inline as `<think>…</think>` get the same box; that text no longer appears in the reply.
- Once thoughts start arriving, the box replaces the **Thinking…** status line, so it isn't shown twice.
- If thinking is turned off for the model, or its **Thinking budget** is 0, nothing is thought, and the status says *Working… (thinking is off in the model settings)* instead (since 0.10.0).
- The thinking is **only shown to you**. It is never sent back to the model, so it doesn't use up the model's memory.

Coder models usually don't think, so they show no box. To turn thinking on or off or limit how long it lasts, see [Model Settings → Thinking](Coding-Agent-Model-Settings#thinking). The [Android app](Coding-Agent-Android-App) shows it too, since its 0.4.0.

</details>

## Adding a note while it works

Type while a task runs and the note reaches the agent before its next step.

<details>
<summary>More details</summary>

Since 0.12.0 you can type in the message box while a task runs, for example to say "use blue" or to tell it something it is thinking about that you already know.

- **Enter** (or **Add note**) puts the note in the conversation **before the agent's next step**. Until then it waits above the message box, where **×** cancels it.
- **Ctrl+Enter** (or **Now**, or the arrow on a waiting note) also **cuts the model's current reply short**, so the note applies at once. The cut reply stays in the conversation, and the agent gets a quote of its thinking so far with your note, so it carries on instead of starting over.
- A command or tool that is running is **never** cut by a note; the note goes in as soon as it finishes. Only **Stop** ends a running command.
- Notes show in the conversation where the agent read them, marked *Note added while I was working* (or *stopped my reply to add this*).
- A note sent while the agent is writing its final answer makes it keep going, so it can act on the note.
- If the task ends before a note was read, a notice shows the note that wasn't sent.

When the agent asks you a question, the box answers the question instead. If the question comes while you are typing, the first **Enter** only tells you to read it; a second **Enter** sends your text as the answer (since 0.35.0).

</details>

## Working with messages

Hover a message to copy it, or edit and re-run your latest request.

<details>
<summary>More details</summary>

Since 0.13.0, hover a message in the conversation for its buttons. They are unavailable while a task runs (except Copy).

- **Copy** copies the text of your request or of the agent's reply (without its thinking).
- **Remember this** (0.37.3, on your own messages) opens **Notes** with the text added at the end. Trim it and press **Save**; nothing is kept until you do.
- **Edit** and **Run again** appear on your latest request.
  - Edit lets you change the wording first.
  - If that task changed files, they are put back first (the same as **Undo last task**) and a notice says so; if there is no restore point, the agent refuses instead of dropping your changes.
  - History keeps the first try, marked as undone.
- **Delete** on a request removes it, the notes you added while it ran and the agent's replies from the conversation, and the agent forgets them.
  - History still lists the task and its steps.
  - A request whose file changes are still in your project can't be deleted: undo it first, or the agent would forget what it did to your files.
  - Notes are deleted with their request.
- **Delete** on a reply removes just that reply. The steps it took stay.

Deleting asks for confirmation and can't be undone.

</details>

## The queue

*New in 0.29.0.* Line up several requests for the open project and let the agent work through them one after another while you do something else. Type a request and press **Add to queue** (beside **Send**, also while a task is running) instead of sending it.

The **Queue** list above the message box shows each request and its state: waiting, running, done, stopped or failed. A request that has started a task has a button to show that task in the conversation. Requests that have not started can be moved up or down and removed.

<details>
<summary>More details</summary>

- **Start queue** runs the waiting requests in order. Each one is an ordinary task, with its own restore point and **Undo last task**.
- Nothing is approved for you. At the careful and balanced levels every command waits for your yes, a question waits for your answer and a pause waits for you, here or on the phone. Choose hands-off if you will be away. The conversation says so when the queue starts.
- After a task that finished, the next request starts at once.
  - The queue **pauses**, and says why, when a task was stopped or failed, when the model's replies kept getting cut off, or when the [saved checks](Coding-Agent-Run-and-Share#saved-checks) after it found something broken or could not run.
  - Later requests usually build on earlier ones, so have a look, then press **Start again** to go on with the next request.
  - The one that failed is not run again; add it again if you want it.
- When the problem was not the request's own (the connection or the server, the model could not be used, or a rented computer or OpenRouter refused), the queue also pauses, but **Start again** runs that request again.
- **Pause** pauses once the running task has finished. **Stop queue** stops it now and pauses. **Clear finished** takes the done, stopped and failed requests off the list. When the list is done, the conversation says "The queue is finished."
- While the queue runs, also between two requests, anything that would start other work is refused with "The queue is running. Pause it first."
  - Refused: typing a task, Undo, Redo, Delete, Run again, Fix this, Share my app, Check my app, Fix these, Run now in Checks, batch runs and opening another project.
  - Still works: answering approvals and questions, notes, Stop and adding to the queue.
- Settings stay open, but the model, the server address and the API key can only be changed once the queue is paused.
- With a model on a [rented computer](Coding-Agent-Model-Settings#models-on-a-rented-computer) or at [OpenRouter](Coding-Agent-Model-Settings#openrouter-models), **Start queue** asks for your yes first, every time.
  - Before each request the model is checked again, and the queue pauses if it moved off this computer without that yes.
- The computer is kept from going to sleep while the queue runs. The screen may still turn off.
- Up to 30 requests of up to 4,000 characters each, text only (no attachments). The list is saved with the project. If the app is closed while the queue runs, it opens paused, and the request that was running is marked stopped. It never carries on by itself.
- The phone can add requests to the queue, start, pause and stop it. See the [Android app](Coding-Agent-Android-App#working-on-a-project).
- **Known limit:** a task that ends by asking you something in its last message (instead of using the question tool) counts as done, and the queue goes on with the next request.

</details>

## Stopping

**Stop** or **Esc** stops the task right away, even in the middle of a command, and kills the command's whole process tree. Whatever was done so far is kept, and **Undo last task** can remove it.

**Esc** in an open dialog or menu only closes it; it stops the task only when nothing else is open (since 0.15.0).

## Just ask and Plan first

*New in 0.37.4.* The picker beside the paperclip says what your message is for:

- **Build** changes files and runs things to do what you ask, as always.
- **Just ask** reads your project and answers. It changes nothing and runs nothing, so the answer comes from the code, not from trying the app out.
- **Plan first** reads your project, asks you up to three questions, and writes a numbered plan. **Review plan** opens the plan in a box where you can change it. **Build this** then builds it, with the same attachments as your request. Nothing is built before that.

<details>
<summary>More details</summary>

- Both can only read: the tools that change files, run commands or open pages are not given to the model, and are refused if it tries anyway. Your tool servers and saved checks stay out of it too.
- They need no restore point, and **Undo last task** passes over them.
- The picker stays where you put it, so you can ask several things in a row. It goes back to **Build** after **Build this** and when you open another project.
- **Edit** and **Run again** keep the kind of request. An edited build request keeps its approved plan.
- **Add to queue** is for Build requests only.
- After switching between Build and the other two, the first reply can take longer in a long project, because the model has to read the conversation again.
- The picker is on the computer only. On the phone, right after a question or a plan, **Undo last task** is not available until the next Build request; use the computer for it.

</details>

## Second look

*New in 0.38.0.* **Second look** appears under your latest finished task when it changed files. The model reads what it changed once more, in a fresh request without the conversation, so it isn't just agreeing with itself. The report lists what was done, what is missing and likely bugs.

- **Fix these** starts a normal task for the problems it found. That task checks each one in the code first and fixes only what is real. Nothing is fixed by itself.
- **Look again** makes a new report in place of the old one.

> [!NOTE]
> The report comes from reading the code. The app is not run, so a problem can be missed and a finding can be wrong. To have the app tried out, use [Check my app](Coding-Agent-Run-and-Share#check-my-app).

<details>
<summary>More details</summary>

- It compares the changes with your request (or the plan you approved), what you added or answered during the task, and your notes for the project.
- **Not finished** means that the model's answer was cut off or unclear, or that none of the changed files could be shown to it. That says nothing about whether the work is right. The report says why; **Look again** often helps when the answer was the problem.
- Private files such as `.env` are never sent to the model, and lines that look like a password or key are hidden from it. Private files, pictures and other files that are not text, and files that don't fit in the model's memory are listed under the report.
- Without Git on your computer the agent can't see which files commands made. The report then says so.
- It uses the model you have selected at that moment, with your settings for it. That can be another model than the one that did the task. With a paid OpenRouter model, its cost counts toward the task.
- It changes nothing and is not a task of its own, so **Edit**, **Run again** and **Undo last task** keep working. While it runs you can't start another task in the project, but you can run your app, add to the queue or press **Stop**.
- The report goes when you undo the task or run it again.
- It is not offered for Just ask, Plan first, Check my app, Share, reverse-engineering, practice and batch tasks, and it is on the computer only.

</details>

## Tell me when you need me

*New in 0.37.3.* When you are in another window, a Windows notification and a flashing taskbar button tell you that the agent needs your OK, has a question, is stuck or is done.

- A queue, batch run or practice run tells you once, at its end or when a problem stops it, not after every task. What you stopped yourself says nothing.
- The notification names the project and never shows code or commands. Clicking it only brings the window up; it never answers anything.
- Turn it off with **Settings → Tell me when you need me**.
- Windows shows notifications for the installed app. Started with `run.bat`, you may only see the flashing button.

The phone has its own notifications: see [Android App](Coding-Agent-Android-App).

## Undo and History

**Undo last task** puts the project back as it was before the last task; **History** can take it back to before any earlier task.

Without [Git for Windows](https://git-scm.com/download/win), what the agent's commands change can't be undone.

<details>
<summary>More details</summary>

- **Undo last task** puts the project back exactly as it was before the last task, after you confirm. Press it again to go further back. Since 0.37.3 it passes over tasks that changed nothing, such as **Check my app** (this needs Git for Windows; Undo on the phone still takes the very last task). If **Run my app** is running, it is stopped first, and the preview window closes.
- **History** lists the project's tasks (the latest 60), newest first, with when it ran, how many files it changed, and whether it was stopped, didn't finish or was undone.
  - Click a task to see its steps and changed files.
  - **Go back to before this** on any task puts the project back to how it was then. It undoes that task and every later one in a single step, after a confirmation that lists them.

**Bring it back** (since 0.40.0) is a button on the newest Undo notice. It returns what that Undo removed: the files, the saved checks with their results, and the [Second look](#second-look) report.

- After several undos, bring them back one at a time, newest first. This also works after a restart, for the last 20 undos.
- If you changed files after the undo, or something is in the way, it names the files and changes nothing.
- A new task that can change files ends it, also when that task failed or was stopped. **Just ask** and **Plan first** don't.
- It isn't offered after **Run again** or after editing a request, because the new try starts right away.
- Deleting an undone request gives up its way back, and that of the undos before it. The dialog says so first. On the phone such a delete is refused.
- It needs Git for Windows, and is only in the computer's window.

The agent is told what was undone or brought back at the start of its next task.

Your own Git repositories are never touched: restore points live in a private repository in the app's data folder, not in a `.git` inside your project.

Package, build and cache folders (`node_modules`, `dist`, `out`, `target`, `.venv`, `venv`, `coverage`, `__pycache__`, `.next`, `.cache` and similar), `*.log` files, files over 50 MB and very big folders your `.gitignore` lists are left out, so Undo does not bring them back. Since 0.34.0 Undo leaves such files as they are, also when the task made one small enough to fit; before, it could delete them.

Since 0.15.0:
- Your project's `.gitignore` doesn't decide what is kept, because it often lists files that matter, such as `.env` or a data folder. Only a whole ignored folder with more than 1,000 files or 100 MB (build output) stays out.
- Files are put back byte for byte: `.gitattributes` can't change their line endings.
- A folder inside the project that has a Git repository of its own (after `git init web` or `cargo new app`) is covered file by file, and its own `.git` is left alone.

Since 0.35.0:
- A file that another program has locked is left out, and the rest of the task can still be undone. Before, one such file switched Undo off for the whole task.
- When Undo can't remove a new file because another program still has it open, it names the file. Close that program and undo again.
- Your own global Git hooks don't run on restore points, so they can't break Undo.
- Without Git for Windows, Undo says when a task's backup is missing or damaged, and puts none of that task's files back. Before, it could say it had worked.
- When the disk fills up while the agent writes a file, the file's old content is put back, or the agent is told that the file is incomplete.

Since 0.42.3 the restore points are packed about a minute after the last task, once many new ones have come, so they take far less room. None is given up for it, and packing waits until the disk has enough free room.

Since 0.19.0:
- The agent won't delete a folder that has a Git repository of its own (its files can still go one by one).
- A new task can't start while Undo, **Go back to before this** or a redo is putting files back.
- Without Git for Windows, the files the agent changes with its file tools are copied aside before it changes them; what its commands change can only be undone with Git installed. The Undo notice says so.

</details>

## When the agent gets stuck

The agent pauses and asks whether to keep going, try another way, or stop when it:
- makes the same call three times in a row (updates to its [plan](#the-plan) in between don't count as something different),
- only updates its plan four times in a row without doing any work (since 0.20.0),
- fails five times in a row, or
- reaches the step limit (40 by default; change it in **Settings → Show details → Most steps per task**).

Choose **Keep going**, **Try another way** (you can type what to try instead) or **Stop**. At the step limit the choice is only **Keep going**, which allows the same number of steps again, or **Stop**.

### Get help from another model

*New in 0.29.0.* When the agent is stuck (it goes round in circles, or fails five times in a row), the pause also offers **Get help from another model**. It does not appear at the step limit.

- Pick one of the other models in the list and confirm. That model carries on this task from where it is, for the rest of this task only. The conversation notes "Switched to ... for the rest of this task."
- Your model setting is not changed, so the next task uses your usual model again.
- A model on a [rented computer](Coding-Agent-Model-Settings#models-on-a-rented-computer) or at [OpenRouter](Coding-Agent-Model-Settings#openrouter-models) (which costs money) shows the same warning as the model list and needs your yes. The app checks that yes itself.
- If the model can't be loaded, the task stays with its first model and asks you again.
- A task that is being recorded for [reverse-engineering training](Coding-Agent-Extra-Tools-MCP#recording-tasks-for-reverse-engineering-training) stops recording at the switch, so a training sample never mixes two models.
- Not offered in batch runs, practice tasks, **Check my app**, saved checks or phone notifications (on the phone, use the pause card in the app).

## Saving

The conversation, tasks and queue are saved by themselves. If that fails (a full disk, say), the conversation warns you once, with the reason (since 0.35.0). Until saving works again, new messages, tasks and restore points are lost when the app closes.

<details>
<summary>After a crash or with a damaged file</summary>

Since 0.35.0:
- If the window crashes, it loads again by itself, and a running task goes on. After more than two crashes in a minute the app asks what to do.
- A project file with damaged parts still opens. Those parts are left out, and a copy of the file is kept next to it as `.corrupt-<time>`.

</details>

## Long conversations

Requests stay under about 80% of the model's context. Older tool results are shortened first. If that isn't enough, older turns are summarised. Your current task, the safety rules and your [Notes](Coding-Agent-Notes-and-Instructions) are never dropped. If the model is loaded with 16K context or less, the agent says once that bigger projects need more. You can raise it in [Model Settings](Coding-Agent-Model-Settings#how-it-loads).
