# Send to: shared contract

**Send to** hands pictures, a dataset folder or a LoRA from one RulZ app to the next. The sending app leaves a request
file, the launcher checks it and asks the user, and then leaves a hand-over file for the receiving app. The apps share
no code at run time; each uses a copy of the same small module.

| From | To | What is sent |
| --- | --- | --- |
| RulZ Image Crawler (`rulz-image-crawler`) | `image-preparer` | The run's kept pictures (`pictures`) |
| RulZ Image Organizer (`image-organizer`) | `image-preparer` | The selected photos (`pictures`), or a finished training set (`folder`) |
| RulZ Image Tournament (`image-tournament`) | `image-preparer` | The champion (`pictures`, one file) |
| RulZ Image Preparer (`image-preparer`) | `training-captioner` | The output folder of a finished Save all (`folder`) |
| Rulz Training Captioner (`training-captioner`) | `rulz-trainer` | An exported dataset, or the one folder the list comes from (`folder`) |
| RulZ AI Trainer (`rulz-trainer`) | `rulz-studio` | A LoRA that was copied to ComfyUI (`lora`) |

The launcher accepts exactly these pairs and kinds and refuses every other one.

## Rules

- **No path on a command line, no port, no web link.** Requests are files that only a program running as this Windows
  user can write. A web page cannot make one.
- **The launcher always asks**, with the sender, the receiver and the path. There is no "do not ask again".
- **Nothing is moved, copied, changed or deleted** by the hand-over. The receiver only opens what is already there.
- **Only the launcher creates the shared folders.** An app that finds no folder has no launcher to ask: it hides the
  button.
- A WebUI offers and accepts Send to only for a browser on this PC. The page names a run or a file the server already
  knows, never a path.

## Where

`<send>` is the folder `RULZ_SEND_DIR` names; when that variable is set and blank there is none (tests, demos); else on
Windows `%APPDATA%\RulZ AI Tools Suite\send`; else none. Development, demo and test runs of the launcher use a folder
of their own.

```
<send>\launcher.lnk                  made by the launcher: its exe with --rulz-send
<send>\requests\<name>.json          sender -> launcher
<send>\inbox\<receiver id>\<name>.json   launcher -> receiver
```

`<name>` is `<at>-<sender id>-<random>`: milliseconds since 1970 (13 digits) and 8 random hex digits. Every file is
written as `<name>.json.tmp` and renamed.

## File format (requests and hand-overs)

UTF-8 JSON without a BOM, at most 8 MB:

```json
{
  "version": 1,
  "from": "rulz-image-crawler",
  "to": "image-preparer",
  "kind": "pictures",
  "paths": ["F:\\cats\\a.jpg", "F:\\cats\\b.jpg"],
  "at": 1765780000000
}
```

| Field | Meaning |
| --- | --- |
| `kind` | `folder` (exactly one folder), `pictures` (1 to 20000 files), `lora` (exactly one `.safetensors`) |
| `paths` | Absolute paths on this PC, as the path rule below |
| `version`, `at` | Whole numbers. `at` is when this file was written: a hand-over gets a time of its own, because a question can stay open for long |
| `lora` | Only with kind `lora`: the name ComfyUI lists it by, relative to its `loras` folder, with `/`. `paths` then holds the trained file in the run's own folder, because the ComfyUI folder is often a `\\wsl.localhost` path |
| `background` | Optional, and counts only when it is `true`: the sender runs with `RULZ_BACKGROUND` (a coding agent is testing it). The launcher keeps it in the hand-over and starts the receiver with `RULZ_BACKGROUND=1` (minimized, without focus); the receiver adds what arrived without coming forward. Other fields that a reader does not know are ignored |

### The path rule

A path is accepted only when all of this holds; every reader checks it on the text, before the file system is asked:

- it starts with a drive letter, `:` and `\`, and something follows (a whole drive is refused)
- it uses `\` only, never `/`, and has no empty part, so no `\\server`, `\\?\` or `\\.\` either
- no part is `.` or `..`, and none ends with a dot or a space
- it has no control character and none of `< > : " | ? *` after the drive, so no `a.jpg:stream`
- no part is a device name (`CON`, `PRN`, `AUX`, `NUL`, `COM0` to `COM9`, `LPT0` to `LPT9`), with or without an extension
- it is at most 1024 characters long
- for `pictures` it ends in `.jpg .jpeg .png .webp .bmp .gif .tif .tiff .heic .heif .avif .jxl`; for `lora` in
  `.safetensors` (upper or lower case)

A mapped drive letter (`Z:`) passes: it can lead to a network drive, which the user connected themselves.

The LoRA name (`lora`) is 1 to 400 characters, ends in `.safetensors`, does not start with `/`, has no `\`, no control
character, no `:` and no empty, `.` or `..` part.

`tests/fixtures/send-to.json` holds good and bad cases. Every reader and writer in every language runs them.

## Sending

1. The button shows only when `<send>\launcher.lnk` exists.
2. Write the request. Then start `%SystemRoot%\explorer.exe` with the shortcut's path as its only argument. Never start
   the launcher directly: it would be a child of the app, and quitting the app could end the launcher and every program
   the launcher started (the Crawler's job object does exactly that).
3. Say "Asked the launcher to open this in <app>".

A sender that runs with `RULZ_BACKGROUND` (1, true, yes or on, any case) adds `"background": true`. The launcher still asks.

## The launcher

1. `--rulz-send` (the first copy, or a second copy handing `{ send: true }` to the first) reads `requests`. A request
   older than 5 minutes, a file that is not a valid request, or a pair that is not in the table is deleted. Each request
   is deleted as soon as it is read, before the question. At most 10 wait; two equal ones become one.
2. It checks the receiver: installed, set up, not being updated, and able to receive. An app that can receive ships the
   file `rulz-receive.json`, `{ "version": 1, "kinds": ["folder", "pictures"] }`, at the place the catalog names
   (versions do not tell: a source install's version is a commit). If something is missing, the app's page opens with
   the reason, such as "Update RulZ Image Preparer first".
3. It checks that the paths exist and are of the right sort, and asks. A link or junction counts as what it leads to.
   Every look at a drive has a time limit.
4. After a yes it writes the hand-over file and makes sure the app is running:
   - **Trainer, Render** (one copy each): start it as Launch does. A running copy comes forward.
   - **Preparer, Captioner** (a second start opens a second window): when one runs already, wait up to 8 seconds for it
     to take the file; otherwise start the app. A copy the launcher itself started less than 60 seconds ago is still
     coming up, and is not started again.
5. It waits for the file to be taken (up to 3 minutes). If nobody takes it, the launcher deletes it and says so on the
   app's page. A launcher that was started only for this quits once the file is taken.

The question is never a blocking one: the launcher goes on working behind it. One question shows at a time.

| Launcher mode | A send |
| --- | --- |
| waiting (still starting) | Held, then as below |
| headless (this copy was started by the shortcut) | Asks without opening the window. The 10-second limit of an app start does not apply while a question or a wait is open. Done or "No": quits as after an app start. Refused or not taken: opens the window on the app's page |
| resident (tray) and window | Asks; the window stays as it is. Refused or not taken: the window comes up on the app's page |
| quitting | Dropped |

A quit while the question is open counts as "No" and is not held up. A quit during a wait removes the hand-over file if
the app was not started yet, else leaves it (it expires).

Development, demo and test runs never write into the real `send` folder, so they cannot replace the real shortcut.

## Receiving

1. Look in `<send>\inbox\<own id>` after start and every 2 seconds. Take a file **at once**, also while busy, by
   renaming it to `<name>.json.taken`.
   - Create that name exclusively first: on Windows several renames of one file that start together can all succeed, and
     only the caller that created the name may go on. Read it, delete it, and keep it in memory until it can be shown.
   - (Taking late would make the launcher open a second window.) Look on a thread of its own, never on the window's
     thread or an event loop.
   - A look that is stuck on a dead drive must not hold back the next one, and closing the app waits for it about a
     second at most.
2. Delete files older than 10 minutes (the launcher deletes what nobody looked at after a day). Check everything again: `version`, `to`, `kind`, the path rule, and that the
   paths exist. The launcher counts a taken file as arrived, so a file that fails the check must show a message.
3. Show what arrived; never throw away what is open:
   - **Preparer**: adds the pictures to the list, after a save or a dialog that is open.
   - **Captioner**: adds the folder, with its subfolders, to the list.
   - **Trainer**: keeps the folder in memory and shows "Folder sent from <app>" with **Use as dataset** and **Dismiss**
     in both UIs, on local pages only. Nothing in the draft changes before the click. The first answer counts for every
     tab.
   - **Render**: opens Create, reads the server's LoRA list again and adds the LoRA by its name. When the server does
     not list it, or the recipe's model does not fit, it says so. It never starts a render.

## Copies of the module

`rulz_sendto.py` is the same file in every Python app (not `rulz_send.py`: the trainers have an unrelated script of that
name). `tests/sendTo.test.ts` checks that the copies are identical.
