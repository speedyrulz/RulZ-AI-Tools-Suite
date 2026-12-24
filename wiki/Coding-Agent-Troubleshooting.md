# Troubleshooting

## "I can't find RulZ LLM Suite"

- Open RulZ LLM Suite, go to the **Developer** page and click **Start server**, then come back to this window. Since 0.34.2 it looks again at once; before, click **Try again**.
- If LM Studio is running, it holds port 1234. Set RulZ to **1235** and start the server again. The Coding Agent checks both ports.
- If RulZ runs on another port or computer, click **Use a different address** (or open **Settings → Show details**) and enter its address in **RulZ LLM Suite address**.

## It found LM Studio instead

Something else answered on the port. Set RulZ LLM Suite's port to **1235** on its Developer page and click **Start server**.

## It asks for an API key

RulZ's server is protected with a key. Copy it from RulZ LLM Suite's **Developer** page and paste it in when asked, or in **Settings → Show details → API key**.

## "The model could not be loaded"

RulZ couldn't load the model, usually because it doesn't fit in memory. Try a smaller context length, **GPU layers: Auto**, or a `q8_0` memory cache in [Model Settings → How it loads](Coding-Agent-Model-Settings#how-it-loads). Or pick a smaller model.

## "The conversation got too long for the model"

Raise the **context length** in [Model Settings](Coding-Agent-Model-Settings#how-it-loads), or start a fresh task. Your [Notes](Coding-Agent-Notes-and-Instructions) carry over. Since 0.19.0, when the server says a request is too long, the agent first tries once more with a smaller one by itself.

## "My replies kept getting cut off"

The model's answers kept hitting the server's length limit before they were finished, so the agent stopped the task after the third time (since 0.19.0; before, it could go on for good). Raise the **context length** in [Model Settings](Coding-Agent-Model-Settings#how-it-loads), or ask for the work in smaller pieces (one file at a time).

## "This version of RulZ LLM Suite cannot change load settings from here"

Update RulZ LLM Suite to 0.3.5 or later, or change the settings on its My Models page.

## "A task is running" when saving load settings

Saving restarts the model, which would cut off its answer. Wait for the task to finish, or press **Stop**, then save.

## "Failed to parse tool call arguments as JSON"

The model's reply was cut off in the middle of a tool call, and the server rejected every request after that because the broken call was still in the conversation. Update to 0.18.1 or later, which sends such calls repaired. The stuck task then carries on: send another message, or use **Run again** on your latest request ([Working with messages](Coding-Agent-Projects-and-Tasks#working-with-messages)).

## The agent keeps repeating itself or stops early

- Check the Memory meter. If it's nearly full, raise the context length.
- In [How it writes](Coding-Agent-Model-Settings#how-it-writes), try **Back to recommended** (it is called **Use LLM Suite's Coding values** when the Suite has its own for the model). A very low temperature can make some models loop.
- Qwen3-Coder gives the best results.

## I don't see the GPU split or draft settings

- The **GPU split** only shows with two or more GPUs.
- **Fill GPU n first** needs RulZ LLM Suite **0.83.0 or later** and RulZ Coding Agent **0.32.0 or later** (on the phone: Android app 0.24.0).
- The **draft** settings only show when **Speed up with a draft model** is on and the model has a draft, or there's a draft file to pick. With RulZ LLM Suite older than 0.3.9, a model whose MTP layers are built into the file shows "This model has no draft (MTP) head". Update RulZ LLM Suite to use them.
- The GPU split and the draft settings need RulZ LLM Suite **0.3.7 or later**; choosing a **Draft model** needs **0.3.9 or later**.

## It only says "Thinking…" and no thoughts appear

Open [Model Settings → Thinking](Coding-Agent-Model-Settings#thinking) for the model in use. A **Thinking budget** of 0, or **Think before answering** set to Off, makes the model skip thinking completely. Clear the budget field (no limit) or set a number, and switch thinking to **Model's default** or **On**. Since 0.10.0 the status line says *thinking is off in the model settings* when this is the cause.

## Thinking settings change nothing

The model's chat template must support thinking. Coder models such as Qwen3-Coder don't think, so these settings have no effect on them.

## Undo says new files are still there

Another program has those files open, so they couldn't be removed. The other files were put back. Close that program and undo again (since 0.35.0).

## "3 tasks in a row failed with a server or connection error"

A batch run or a Coding practice run stopped, usually because RulZ LLM Suite was closed or its server stopped. Start the server again, then start a new run.

- In a [batch run](Coding-Agent-Extra-Tools-MCP#practice-tasks-and-batch-runs) (since 0.35.0) those tasks count as not tried.
- In [Coding practice](Coding-Agent-Coding-Practice) they show as errors and are not counted in the score.

## "I couldn't save this project"

The project's history could not be written, usually because the disk is full (the message gives the reason, since 0.35.0). Until saving works again, new messages, tasks and restore points are lost when the app closes, so free some space first. The message shows once, and again only if saving fails after it worked in between.

## "The backup of the task is missing or damaged"

Without Git for Windows, Undo uses copies of the files. Some of that task's copies are gone, so none of its files were put back (since 0.35.0; before, Undo could say it had worked). Install [Git for Windows](https://git-scm.com/download/win) for safer restore points in later tasks.

## My settings went back to the defaults

The settings file couldn't be read (it was cut short or damaged). Since 0.15.0 it is kept as `settings.json.corrupt-<time>` in `%APPDATA%\RulZ Coding Agent` instead of being overwritten, so you can copy your instructions or API key back out of it. Project history files are kept the same way, and since 0.35.0 a project file with damaged parts still opens, without those parts.

## "Choose it again" or "Not on a rental now" in the top bar

A model on a rented computer or on OpenRouter is only used when you choose it yourself, and it is never swapped for another model. If it is gone from the list, or a model you chose as a local one now runs on a rental, the app says so and waits. Open the model menu and choose a model. See [Model Settings](Coding-Agent-Model-Settings#models-on-a-rented-computer).

## A task on an OpenRouter model ended with a sentence about a limit, key or credits

RulZ LLM Suite's daily spending limit, the key, the credits or the rate limit refused the request. The task ends with the server's own sentence and is not tried again, because a retry could cost money. The sentence says what to do (usually something to change on the Suite's OpenRouter page); then start the task again. See [OpenRouter models](Coding-Agent-Model-Settings#openrouter-models).

## The phone can't connect

See [Phone Access](Coding-Agent-Phone-Access) and [Android App](Coding-Agent-Android-App#pair-with-the-computer). Make sure Tailscale is connected on both devices, that RulZ Coding Agent is running on the computer with **Let my phone connect** on, and that Windows was allowed to let the app use your networks.

- If **Settings → Phone access** says *Tailscale isn't connected on this computer*, start Tailscale and sign in. The app checks again every 15 seconds, so you don't need to switch phone access off and on.
- *Port 7420 is already used by another program*: close that program. Phone access tries again by itself.
- *The pairing code doesn't match*: the code was changed on the computer (**Make a new code**), or typed wrong. Scan the QR code in **Settings → Phone access** again.
- *Too many wrong codes*: after 10 wrong pairing codes, that device is locked out for 10 minutes. Check the code (the eye button in Settings shows it), wait, and tap **Try again** on the phone.
- *This app needs an update* or *The computer needs an update*: the phone app and RulZ Coding Agent are too far apart in version. Update the one it names. After updating the computer, open the phone app again or tap **Try again** (since phone app 0.24.6).

## "This needs RulZ LLM Suite 0.15.0 or later"

The **Reverse engineering** window gets its tasks and sessions from RulZ LLM Suite. Update RulZ LLM Suite to 0.15.0 or later, then click the refresh button in the window.
