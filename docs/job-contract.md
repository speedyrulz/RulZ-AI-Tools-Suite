# Job contract, version 1

How a RulZ app does one step of a workflow without its window. The **runner** (see `workflow-pilot-plan.md`) starts the
app's **job command**, reads its lines, and checks the files it leaves. Every app follows the same rules, so the runner
knows this contract and nothing about the Trainer's queue or the Crawler's web API.

Good and bad cases for all of it: `tests/fixtures/job-contract.json`. Every app runs them in its own tests, as with
`send-to.json`. A change the other side would notice raises `contract`. (The fields a rental got in stage 5 did not: no app
had rented for a workflow before.)

| Kind | App (catalog id) | Input | Result |
| --- | --- | --- | --- |
| `crawl` | `rulz-image-crawler` | none: a website or a folder is a setting | Pictures |
| `prepare` | `image-preparer` | Pictures | Cropped and cleaned pictures |
| `caption` | `training-captioner` | Pictures | The pictures, each with its caption |
| `dataset-check` | `rulz-trainer` | Pictures with captions | The **final dataset**, and whether it is good enough |
| `train` | `rulz-trainer` | The final dataset | The saves of the LoRA |
| `lora-test` | `rulz-trainer` | The saves | Test pictures, scores, the best save and strength |
| `rental-end` | the app that rented | none | What became of each rental |

## The command

```
<python> -m <module> options --kind KIND
<python> -m <module> check   --kind KIND --request REQ.json
<python> -m <module> run     --kind KIND --request REQ.json --out DIR --watch-stdin
```

- Started in the app's folder with the app's own Python, `RULZ_BACKGROUND=1` and `PYTHONUTF8=1`. It never opens a
  window or a browser.
- The catalog names the module, the kinds and the file `rulz-jobs.json` in the app's folder, as it does for
  `rulz-receive.json`: `{ "version": 1, "kinds": ["caption"] }`. File or kind missing: "Update Rulz Training Captioner
  first". A higher version: "Update RulZ AI Tools Suite first".

| Verb | Does | Must not |
| --- | --- | --- |
| `options` | Lists what the user saved in the app and may pick: prompts, training configs, test sets | Load a model, use a GPU, use the network |
| `check` | Says what is missing and what the job will need. Ends within 60 seconds | The same, except that it may ask vast.ai whether the key works. It never rents |
| `run` | Does the step | Go past the approval in the request |

`check` runs twice: for every step when the workflow starts, where `"input": "later"` says the pictures do not exist yet,
and again right before the step with the real folder.

## Output

At its start the command keeps a private copy of the original stdout and points file descriptor 1 at stderr, so nothing a
library prints can mix in. Its own lines go to the private copy: UTF-8, one JSON object per line, at most 64 KB, each with
the prefix `@rulz-job `. Everything else goes to the log.

| Event | Fields | Meaning |
| --- | --- | --- |
| `options` | `lists`: name -> list of `{ "name", "value" }` | `value` is the whole content, not a reference to it. May be printed several times: lists with the same name are joined |
| `check` | `contract`, `version`, `problems` (list of `{ "code", "message" }`), `needs` `{ "vramMb", "diskMb" }` | No problems: the step can run. `needs` may be 0, never missing |
| `progress` | `text`, optional `done` and `total`, optional `secondsLeft` | What it is doing now |
| `item` | `id`, `state` (`done` or `left-out`), `file` when done, `reason` when left out | One picture, save or test picture is ready |
| `rental` | `key`, `label`, `state`, `instance`, `gpu`, `pricePerHour`, `diskPerDay`, `mostTraffic`, `startedAt`, `timerEndsAt`, optional `held` | A rental changed, see Rentals |
| `note` | `level` (`info`, `warning` or `waiting`), `message` | For the run page. `waiting` says what it waits for; the next `progress` ends it |
| `error` | `code`, `message`, `retry` | Always the last line, exit code 2 |
| `done` | none | Always the last line, exit code 0 |

Texts are one plain sentence for the user, without a stack trace, a key or a token. Times are milliseconds since 1970.
The runner ignores events and fields it does not know. A line with the prefix that is not valid is logged and ignored.

| Exit code | Last line | Means |
| --- | --- | --- |
| 0 | `done` | Finished, **if** for `run` a valid `result.json` is there too |
| 2 | `error` | Failed, with a reason |
| 3 | anything | Stopped or let go, as asked |
| anything else, or the last line does not fit the code | | Crashed |

| Error code | When |
| --- | --- |
| `bad-request` | The request breaks this contract, or has a setting the app does not know |
| `missing` | A model file, a key or a program has to be installed first |
| `nothing-left` | No item is left to work on |
| `busy` | The app is open and cannot share its data, or another command still works in `--out` |
| `no-offer` | No machine fitted the approval for as long as it was allowed to look |
| `over-limit` | The machine or the work would go past the approval |
| `rental-unclear` | It is not known whether vast.ai rented the machine |
| `rental-left` | A machine may still be running: it could not be stopped or deleted, vast.ai did not confirm it, or this PC could not write down that it did (then with `retry`) |
| `files-missing` | Not every result could be fetched. The machine is stopped and costs its disk |
| `job-lost` | The long job it followed is gone |
| `failed` | Anything else |

`retry` is true when the same command may work later without a change.

## The request

UTF-8 JSON, at most 8 MB, written by the runner.

```json
{
  "contract": 1,
  "kind": "caption",
  "workflow": "2026-12-20-mira_v1",
  "input": {
    "folder": "D:\\workflows\\2026-12-20-mira_v1\\steps\\3-prepare",
    "leaveOut": ["0007"],
    "captions": {}
  },
  "where": { "place": "this-pc", "gpu": "GPU-5f0c1a2b-0000-0000-0000-000000000000" },
  "settings": { "prompt": { "name": "Character, short", "value": "Describe the person." }, "trigger": "mira_v1" }
}
```

- **`input`** is always the `--out` folder of an earlier step, with its `result.json`. `leaveOut` holds the ids the user
  unticked and `captions` the texts the user corrected, by id. The command checks every file it uses against its SHA-256.
  `crawl` and `rental-end` have `null`. `"later"` is for `check` only.
- **`where`** is `this-pc` with the card's UUID (`null` when the kind uses no GPU), or `vast` with the approval below.
  `crawl`, `prepare`, `dataset-check` and `rental-end` are always `this-pc`. A card is never named by its number: numbers
  differ between programs.
- **`settings`** has exactly the fields of its kind. A missing or unknown field is `bad-request`, so a setting is never
  silently ignored. It holds the content of a saved prompt or config, taken from `options` when the user approved, so a
  later change in the app does not change an approved workflow.
- Absolute paths follow the path rule of `docs/send-to-contract.md`. `workflow` and names of LoRAs are 1 to 64 letters,
  digits, `_` and `-`, starting with a letter or digit. Trigger words are 1 to 100 characters without control characters.
- No key, token or password, ever. The command reads the shared key files itself. `options` leaves them out of configs.

| Kind | Settings |
| --- | --- |
| `crawl` | `source`: `{ "website": "https://..." }` or `{ "folder": "D:\\..." }`; `keep` (own words, empty for all); `most` 1 to 5000, the pictures that are *kept*; `signIn` true or false |
| `prepare` | `cropAround` (empty for the whole picture); `notFound`: `leave-out` or `keep-whole`; `cleanUp`: `none`, `light` or `strong` |
| `caption` | `prompt` (from `options`); `trigger`. On a rented machine the model is part of the approval, see "Rentals" |
| `dataset-check` | `fewest` 1 to 5000; `flaggedPercent` 0 to 100; `trigger` |
| `train` | `config` (from `options`); `name`; `trigger` |
| `lora-test` | `prompts` (from `options`); `strengths` 1 to 10 numbers above 0, up to 2; `references`: folders, may be empty; `trigger` |
| `rental-end` | `rentals`: 1 to 20 times `{ "key", "steps" }`, where `steps` are the `--out` folders of every step that used the machine; `then`: `stop`, `delete`, `delete-anyway` or `dismiss` |

A corrected caption or an unticked picture changes no earlier folder. `dataset-check` writes the dataset as it will be
trained, pictures and corrected captions together, and checks exactly that. `train` reads only this. When its verdict is
`look`, the user either goes on with it as it is, or corrects more: then `dataset-check` is run again with the new
`leaveOut` and `captions`.

## The `--out` folder

Only the command writes here, except for `STOP`. A folder belongs to one step with **one `input` and one `settings`**: other
pictures, other corrections or other settings need a new folder. Only `where` may differ from one start to the next.

| File | Written by | What |
| --- | --- | --- |
| the result files | command | Pictures, captions, saves |
| `items.jsonl` | command | What is finished, for Resume |
| `job.json` | command | The long job and everything it started, see below |
| `job.lock` | command | Held open and locked while it runs. A second command waits 60 seconds for it, then ends with `busy` |
| `result.json` | command | Written last, right before `done` |
| `STOP` | runner | Asks for an end |
| `.work` | command | A private folder for half-done work that Resume needs. Gone once the step is finished |

- Every file is written as `<name>.part` beside its place and then renamed. `items.jsonl` is the exception: lines are
  added, and a last line that is cut off is ignored. Of two lines with the same id the last one counts (a caption that was
  written again).
- Files are copies, never links: a later program that changes one must not change the input too.
- Results are only written here. What an app keeps for its own jobs today (the Trainer's run folder, the Crawler's
  history, logs, caches) stays where it is.
- Names inside the folder are relative, with `/`, without `..`, a drive, or a character the path rule forbids. The runner
  opens no file by any other name.

The first line of `items.jsonl` is `{ "contract": 1, "work": "<SHA-256 of input and settings>" }`. A command that finds another
`work` there ends with `bad-request`. Every further line is an item as in `result.json`, plus `source`: the SHA-256 of the
picture it was made from, or `null`.

```json
{
  "contract": 1,
  "kind": "caption",
  "version": "1.21.0",
  "items": [
    { "id": "0001", "state": "done", "file": "0001.png", "sha256": "<64 hex>", "from": "0001",
      "caption": { "file": "0001.txt", "sha256": "<64 hex>", "problems": [] } },
    { "id": "0002", "state": "left-out", "from": "0002", "reason": "No person was found in it." }
  ],
  "summary": {}
}
```

- `id`: 1 to 64 letters, digits, `_` and `-`, unique in the list. A picture keeps its id from step to step; more pictures
  from one get `0001-2`. `from` is the id in the step before, `null` for `crawl`, `train` and `lora-test`.
- **Every item of the input appears**, done or left out with a reason. Nothing disappears silently. Items in `leaveOut`
  have the reason `left out by you`.
- `summary` per kind: `dataset-check` has `verdict` (`ok`, `look` or `stop`) and `reasons`. `train` has `best`, the id of the
  best save, or `null`, and `config`, the `file` and `sha256` of the settings it was trained with, for the test. `lora-test` has `best` with `save`, `strength` and `score`, or `null` without reference photos, and its
  items have `save`, `strength` (0 for "without") and `prompt`. `rental-end` has `rentals`, each with `key`, `state` and `missing`,
  the files that are only on the machine. The
  other kinds have `{}`.
- The runner accepts a step only when every file in the list exists with its SHA-256.

## Stop, pause, let go, Resume, run again

| What happens | What the runner does | What the command does |
| --- | --- | --- |
| **Stop** | Writes `STOP` into `--out` | Finishes the item in hand, ends its long job and everything it started, frees the GPU, ends its rental as below, exit 3 |
| **The runner is gone** | Nothing: its end of stdin closes | Short work ends as for Stop. A **long job is let go**: it carries on. Exit 3 |
| **Resume** | Removes `STOP`, then starts the same command with the same `--out` | Keeps finished items, finds its long job again, carries on |
| **Run again** | Starts the command with a **new** `--out` (`steps/6-train-2`). Only when `job.json` of the old one has no open job and each of its rentals is settled, see Which file counts | Begins from nothing |
| **Pause** | Local `crawl`, `prepare` and `caption`: Stop now, Resume later. Every other step runs to its end, then the workflow pauses. A `held` rental counts as an open job: the pause comes after the test that uses it | Nothing new |

- **`STOP` is already there at the start**: start nothing. End the long job if `job.json` names one, then exit 3. So a
  long job that was let go can still be stopped.
- **The runner waits** for an end: 60 seconds, 10 minutes when `job.json` has an open job, or 30 minutes when the step has a
  rental, its own or one it uses. Then it ends that process tree, but never a program named in `job.json`, starts the
  command once more with `STOP` still there, and tells the user if that does not end with 3.
- **What a Stop may leave behind.** Exit 3 after a Stop means that nothing of the step runs any more. A rental or a training run
  that may still be running is never a 3, but `rental-left` or `failed`, with a sentence that says what it is. The one exception
  is a rental that was `held` before the Stop came, or that `train` holds because of the Stop: it runs, and the runner ends it at once.
- **What `train` saved before a Stop** is copied into `--out/saved-so-far` once the training has ended, as far as it is on this PC.
  It is no result: there is no line in `items.jsonl` and no `result.json`, and a Resume that finishes removes the folder.
- **The rental after a Stop.** The files on a machine can be compared with this PC only while it runs, so one that is stopped can
  never be proven and is not deleted. What the command does before its 3 depends on `then`, after the work was ended and its
  files were fetched:
  - `delete` (`train` and `lora-test`): it proves the files and deletes the machine itself: `deleted`. With a file missing, or no
    proof after at most 19 minutes, it stops it: `stopped`. All of it fits into the runner's 30 minutes.
  - `hold` (`train`): it hands the machine over running. The rental gets `"held": true`, the job is `ended`, and there is no
    `result.json`. The runner starts `rental-end` with the `then` of the test. `train` does this only when `STOP` is in `--out`, stdin
    is open (somebody is there to end the machine), every file arrived, the machine runs and its `hours` are not over. Else it
    stops the machine.
  - `stop`: it stops it.
- `--watch-stdin`: a daemon thread notices that stdin closed. On Windows it polls the pipe and never waits in a read, as
  `apps/RulzTrainer/docs/score-contract.md` explains.
- **An item counts as finished** when its line in `items.jsonl` has the `source` the picture has now, and its file has the
  SHA-256 in that line. `where` does not count: a picture is not captioned twice because it is now done elsewhere.

## Long jobs

Training, and anything on a rental, may outlive the command. `job.json` is the truth about it; the lines on stdout are
only news and may have been missed.

```json
{
  "contract": 1,
  "key": "rulz-flow-9f3a51c27be04d18",
  "state": "asked",
  "programs": [{ "pid": 1234, "startedAt": 1797780000000, "exe": "python.exe" }],
  "rentals": [
    { "key": "rulz-flow-9f3a51c27be04d18", "label": "rulz-trainer-1a2b3c4d", "state": "asked", "instance": null,
      "gpu": "RTX 4090", "pricePerHour": 0.71, "diskPerDay": 0.5, "mostTraffic": 0.5,
      "startedAt": 1797780000000, "timerEndsAt": null }
  ]
}
```

1. **Before** anything is started, the command writes `job.json` with a new random start key (`rulz-flow-` and 16 hex
   digits) and the state `asked`. The key becomes part of the job itself, such as a file in the folder of the training run. A rental
   keeps the label format of its app, which the app's own rules depend on; `job.json` ties that label to the key, also before
   the rent.
2. When the job is seen it becomes `started`, at its end `ended`. `asked` and `started` are an **open** job. It is `ended` only
   when each of its rentals is `stopped`, `deleted`, `none` or `held`.
3. A command that finds an open job looks for the key and follows that job. It never starts a second one beside it.
4. `asked` and the key is not found: a queue on this PC can be read for certain, so the job is started with the same key.
   A **rent is never sent again**, see "Not known whether it was rented".
5. After a Stop the job is `ended`. Resume then starts a new one with a new key, from the last saved state where the app
   can, and says in a `note` which it is.
   - The rentals of the old job stay in `rentals`: they cost money, and a stopped one still does. While one of them is
     `held` no new job is started.
   - One that was handed over after a Stop is ended by the runner before it starts `train` again: the app then writes
     what became of it into `rentals`, without `held`, and starts the new job.
   - Such a training is not done, though its last rental was `held`.
   - Nor is a new job started when there are 20, the most a `job.json` can list: the command then ends with `failed`
     before it writes a new job, and the step has to be made again.

**Programs.** What has to outlive the command (the Trainer's WebUI) is started detached, outside its process tree, and
listed in `programs`.

At `done` and at Stop the command ends the ones it started itself, unless they now do something else too, such as
another run in the queue. A program counts as the same one only when process id, start time and exe all match.

Programs that were already running are never ended. `startedAt` is the start time Windows reports for the program, not
the time the app wrote it down: more than a second off, and the runner cannot tell for certain which program is meant.

`job.json` says `ended`, or does not exist, before a `done` and before a 3. The one exception is a job that is let go because
the runner is gone. So a `done` or a 3 may leave a machine running only when it is `held`.

Every other program a command starts (a model server, a browser) must end with the command, also when the command is ended by
force: it is put into a Windows job object with "kill on close", or it is listed in `programs`. Otherwise it would keep the GPU
with nobody knowing of it.

## Rentals

The app that rents also stops and deletes. The runner never does; it reads, adds up and tells. `where` carries what the
user approved:

```json
{
  "place": "vast",
  "rental": {
    "gpus": ["RTX 4090", "RTX 5090"],
    "pricePerHour": 0.8,
    "hours": 8,
    "diskGb": 100,
    "mostTraffic": 0.5,
    "lookHours": 6,
    "mostCost": 8,
    "then": "hold"
  }
}
```

- `pricePerHour` and `hours` are the approved maximum; `hours` counts all the time one rental runs, also after a second
  start. `mostCost` is what is **still free** of the user's limit. The runner works it out right before the step: the limit,
  less what was spent, less the worst case of every other rental: its price (the disk is in it) up to its timer, and its traffic. `then`:
  `delete`, `stop` or, for `train` only, `hold`.
- `mostTraffic` is the most the uploads and downloads of one rental may cost, in dollars, 0 to 1000. It is counted inside the
  worst case. An offer whose price per GB times the planned GB is above it is not taken.
- **`model`**, for `caption` only and required there: the model the machine downloads, `{ "name", "value" }` from the
  list `model` in the app's `options`. A model file of this PC cannot be used on a rented machine.
  - `name` is for people and says which card and how much disk the model needs. Only `value` counts: it names
    repository, files and sizes, and the app takes it only when it is exactly one of its own list, never a free address.
  - One that is not in the list any more is `missing`. Every other kind refuses `model`:

  ```json
  {
    "name": "Qwen3.5 9B, Q8 (16 GB card, about 31 GB disk)",
    "value": { "key": "9b-q8", "repo": "someone/some-model-GGUF", "file": "model-Q8_0.gguf", "mmproj": "mmproj-BF16.gguf",
               "size": 9527501344, "mmprojSize": 921704896 }
  }
  ```
- **On a machine an earlier step held** the whole approval is `"rental": { "use": "<start key>", "then": "delete" }`, or with
  `stop`. Nothing new is rented and the limit is not asked again: this machine was counted in full, up to its timer, when it
  was rented. The timer is never moved or started anew. Work that does not fit the time left is `over-limit`, before it
  starts.
- **In `workflow.json`** that key is not known yet, so the test says `"use": "step:<id>"` with the id of the training. The
  runner puts the start key from that step's `job.json` there when it writes the request. The `check` when the workflow
  starts comes before that machine is rented, so it gets `"use": "later"`. As with `input`, `"later"` is for `check` only.
  `step:` in a request is `bad-request`, and a start key or `"later"` in a workflow is refused too.
- **A workflow with `hold`** is valid only when the very next step is a `lora-test` that has the training as its `input` and
  names it in `use`. Not even a review may come between, since the machine costs money meanwhile. A `use` that names
  anything else is refused.
- **The command picks the offer** right before the rent: within the approval, never from the ignored list, a favorite
  first when it costs at most 15% more.
  - The worst case must fit into `mostCost`: the price for `hours` and the 30 minutes below, plus `mostTraffic`.
    vast.ai's price per hour has the disk in it. What the disk of a stopped machine costs is shown per day and is
    outside the limit.
  - A price that is not known, the disk's and the traffic's too, does not fit. Nothing fits: look again, for `lookHours`
    at most, then `no-offer`.
- **A machine that is of no use may be replaced** by the same command, under a new start key: only once the first one is ended for certain,
  and what all of them can cost together stays within `mostCost`.
- **The machine ends its own GPU time.** A timer of `hours` and 30 minutes starts with the machine itself, not at the first
  contact. The command ends the work at `hours`; the 30 minutes are there to fetch the files, and every price shown to the
  user counts them. If the timer is not running at the first contact, the command ends the rental: `failed`.
- **`delete` only when every file is on this PC** and its SHA-256 fits: every result of every step that used the machine, by
  the app's own list of what it made there. Otherwise the machine is stopped, with the error `files-missing` naming what is
  missing and the price per day.
- **Only the user starts a stopped machine again**, in the app, to get such files. The Resume of the step that made them, or
  the next `rental-end`, then fetches them and ends the machine.
- **`hold`** is for `train` before `lora-test`: the machine and its timer stay as they are. The command gives the rental
  `"held": true`, then its job is `ended`. From then on the machine is the runner's to see to: it must start either the test
  with `use`, or `rental-end`. After a Stop `train` holds its machine for `rental-end` only, see "The rental after a
  Stop". When a workflow ends in any way, is stopped or is closed, it starts `rental-end` for every rental that is not
  `deleted` or `none`.
- A `rental` line is printed at every change, the first one **before** the rent is sent. `job.json` is always written first:
  when that fails, nothing is printed and nothing is rented.

A rental has the same fields in its line and in `rentals` of `job.json`:

```json
{ "key": "rulz-flow-9f3a51c27be04d18", "label": "rulz-trainer-1a2b3c4d", "state": "running", "instance": 123456,
  "gpu": "RTX 4090", "pricePerHour": 0.71, "diskPerDay": 0.5, "mostTraffic": 0.5,
  "startedAt": 1797780000000, "timerEndsAt": 1797810600000, "held": true }
```

| Field | What |
| --- | --- |
| `key` | The start key of the job that rented it. It names the rental everywhere. One key is never used for two machines, and is never twice in one `job.json` |
| `label` | The name it has at vast.ai |
| `state`, `instance` | See below |
| `gpu` | The kind of card, as in the offer |
| `pricePerHour` | In dollars, always above 0. The offer's price until the one in the contract is read; the app raises it when the contract says more |
| `diskPerDay` | What its disk costs per day, in dollars. 0 means that it costs nothing. An app that does not know the price must send `null`, never 0 |
| `mostTraffic` | Copied from the approval |
| `startedAt` | The time right before the rent is sent, since it may cost money from then on. Already there when it is `asked`. `null` only for `none` |
| `timerEndsAt` | The latest its own timer lets it run, the 30 minutes included. `null` while that is not known, never when it is `running` |
| `held` | `true`, or left out. Only while it is `running`, for a `train` whose approval said `"then": "hold"`, and only for the machine that has the `key` of the job itself |

Only the request says whether a rental may be held, so `job.json` is checked together with it. Without it, with one that
cannot be read, or with another approval, a held rental makes the file invalid, and the job counts as one that may still run.

The test finds its machine by the key of the training's job. So a machine of an earlier job of the step, listed under its old
key, is never held, also when it was started again. A training that needs a machine to hold rents it in a new job.

| Rental state | Means | `instance` |
| --- | --- | --- |
| `asked` | The rent is about to be sent | `null` |
| `unclear` | Sent, but no answer, and no machine with the label was found | `null` |
| `none` | The user confirmed that there is no such machine | `null` |
| `starting`, `running` | It exists and costs its full price | number |
| `stopped` | It costs its disk only | number |
| `deleted` | vast.ai no longer lists it | number |

**`rental-end`** fetches nothing. What it does depends on `then`:

| `then` | Does | Who may ask for it |
| --- | --- | --- |
| `stop` | Stops the machine | The runner |
| `delete` | Deletes it when it runs and every file is on this PC, else stops it and lists what is missing. One that is stopped already cannot prove its files: it stays stopped, and costs its disk, until the user decides. Only when the app proved them before the machine was stopped, or never sent it anything, is it deleted all the same | The runner |
| `delete-anyway` | Deletes it with the files on it, for good | **Only the user**, in a question that names the machine and the missing files |
| `dismiss` | Closes a rental that is `asked` or `unclear` and was not found once more: state `none` | **Only the user**, after looking at vast.ai |

**Not known whether it was rented.** The command searches vast.ai's list for the label, for up to 10 minutes. Found: it is
this rental, and the step goes on. Not found: `rental-unclear`. Until that is settled no step rents anything. Every Resume
searches again, and so does `rental-end`, which ends a machine it finds. Only `dismiss` ends the search, and the job is then
`ended`.

`rentals` in `job.json` holds every rental of the step, those of its earlier jobs too. The runner adds up the cost from them
and from vast.ai's own list, and takes the higher one. What becomes of a held machine later is in the `job.json` of the
test or of `rental-end`, under the same `key`: nobody writes into the folder of the training any more. Both write the rental
into their own `job.json` before they do anything to the machine.

**Which file counts.** One rental may be in the `job.json` of several commands of a workflow: the training, its test, every
`rental-end`, and later attempts of them. For each `key`:

1. `deleted` or `none` in any of them is final. It counts, whatever the others say.
2. Otherwise the `job.json` with that key that was written last counts, by the time of the file.

A rental is **settled** when the state that counts is `stopped`, `deleted` or `none`. So a training whose own file still says
`held` can be made again once its test or `rental-end` says that the machine is stopped or deleted. A file that cannot be read
settles nothing: the step it belongs to counts as one with an open job.

## What the runner checks

1. `rulz-jobs.json`, then `check`. Problems are shown with their step; nothing starts.
2. Free GPU memory on the card against `needs.vramMb`, free disk space against `needs.diskMb`.
3. Exit code and last line, then `result.json`, then every file. `result.json` is written last and whole, so the runner may accept
   it when it was cut off before it saw the `done`. It removes an old one before it starts the command. A finished item comes from one that was finished in the input, not left out there.
4. After a GPU step, that the memory is free again.

## What this changes in the Trainer's own rules

`apps/RulzTrainer/docs/vast-send-contract.md` stays in force. These points are added to it in stage 5, with its tests:

| Its rule | Added |
| --- | --- |
| 1, a click for `rent`, `start` and `destroy` | The approval of a workflow is that click, within its limits. `delete-anyway` and `dismiss` are clicks of their own |
| 2, the label `rulz-trainer-<8 hex>` and one open intent at a time | Unchanged. `job.json` holds the label beside the start key |
| 6, the after-run action belongs to the `SendManager` | Still so. The job command hands it the choice, with `hold` as a new one that does nothing and keeps the timer. `rental-end` asks the same code |
| 6, a LoRA test on the machine turns `destroy` into `stop` | Not for a workflow whose test files are on this PC |
| 7, the watchdog stops an idle machine | A second timer for `hours` and 30 minutes, started by the machine itself |
