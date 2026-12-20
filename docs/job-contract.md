# Job contract, version 1

How a RulZ app does one step of a workflow without its window. The **runner** (see `workflow-pilot-plan.md`) starts the
app's **job command**, reads its lines, and checks the files it leaves. Every app follows the same rules, so the runner
knows this contract and nothing about the Trainer's queue or the Crawler's web API.

Good and bad cases for all of it: `tests/fixtures/job-contract.json`. Every app runs them in its own tests, as with
`send-to.json`. A change the other side would notice raises `contract`.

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
| `options` | `lists`: name -> list of `{ "name", "value" }` | `value` is the whole content, not a reference to it |
| `check` | `contract`, `version`, `problems` (list of `{ "code", "message" }`), `needs` `{ "vramMb", "diskMb" }` | No problems: the step can run. `needs` may be 0, never missing |
| `progress` | `text`, optional `done` and `total`, optional `secondsLeft` | What it is doing now |
| `item` | `id`, `state` (`done` or `left-out`), `file` when done, `reason` when left out | One picture, save or test picture is ready |
| `rental` | `key`, `state`, `instance`, `gpu`, `pricePerHour`, `diskPerDay`, `timerEndsAt` | A rental changed, see Rentals |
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
| `rental-left` | The step is over, but a machine could not be stopped or deleted |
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
| `crawl` | `source`: `{ "website": "https://..." }` or `{ "folder": "D:\\..." }`; `keep` (own words, empty for all); `most` 1 to 5000; `signIn` true or false |
| `prepare` | `cropAround` (empty for the whole picture); `notFound`: `leave-out` or `keep-whole`; `cleanUp`: `none`, `light` or `strong` |
| `caption` | `prompt` (from `options`); `trigger` |
| `dataset-check` | `fewest` 1 to 5000; `flaggedPercent` 0 to 100; `trigger` |
| `train` | `config` (from `options`); `name`; `trigger` |
| `lora-test` | `prompts` (from `options`); `strengths` 1 to 10 numbers above 0, up to 2; `references`: folders, may be empty; `trigger` |
| `rental-end` | `keys`: 1 to 20 start keys; `then`: `delete` or `stop` |

A corrected caption or an unticked picture changes no earlier folder. `dataset-check` writes the dataset as it will be
trained, pictures and corrected captions together, and checks exactly that. `train` reads only this.

## The `--out` folder

Only the command writes here, except for `STOP`. A folder belongs to one step with one set of settings.

| File | Written by | What |
| --- | --- | --- |
| the result files | command | Pictures, captions, saves |
| `items.jsonl` | command | One line for every finished item, for Resume |
| `job.json` | command | The long job and everything it started, see below |
| `job.lock` | command | Held open and locked while it runs. A second command waits 60 seconds for it, then ends with `busy` |
| `result.json` | command | Written last, right before `done` |
| `STOP` | runner | Asks for an end |

- Every file is written as `<name>.part` beside its place and then renamed. `items.jsonl` is the exception: lines are
  added, and a last line that is cut off is ignored.
- Files are copies, never links: a later program that changes one must not change the input too.
- Results are only written here. What an app keeps for its own jobs today (the Trainer's run folder, the Crawler's
  history, logs, caches) stays where it is.
- Names inside the folder are relative, with `/`, without `..`, a drive, or a character the path rule forbids. The runner
  opens no file by any other name.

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
  best save, or `null`. `lora-test` has `best` with `save`, `strength` and `score`, or `null` without reference photos, and its
  items have `save`, `strength` (0 for "without") and `prompt`. `rental-end` has `rentals`, each with `key` and `state`. The
  other kinds have `{}`.
- The runner accepts a step only when every file in the list exists with its SHA-256.

## Stop, pause, let go, Resume, run again

| What happens | What the runner does | What the command does |
| --- | --- | --- |
| **Stop** | Writes `STOP` into `--out` | Finishes the item in hand, ends its long job and everything it started, frees the GPU, ends its rental as the approval says, exit 3 |
| **The runner is gone** | Nothing: its end of stdin closes | Short work ends as for Stop. A **long job is let go**: it carries on. Exit 3 |
| **Resume** | Removes `STOP`, then starts the same command with the same `--out` | Keeps finished items, finds its long job again, carries on |
| **Run again** | Starts the command with a **new** `--out` (`steps/6-train-2`). Only when `job.json` of the old one has no open job | Begins from nothing |
| **Pause** | Local `crawl`, `prepare` and `caption`: Stop now, Resume later. Every other step runs to its end, then the workflow pauses | Nothing new |

- **`STOP` is already there at the start**: start nothing. End the long job if `job.json` names one, then exit 3. So a
  long job that was let go can still be stopped.
- **The runner waits** for an end: 60 seconds, or 10 minutes when `job.json` has an open job. Then it ends that process
  tree, starts the command once more with `STOP` still there, and tells the user if that does not end with 3.
- **Stop that did not fully work is not a 3.** If a rental or a training run could not be ended, it is `rental-left` or
  `failed`, with a sentence that says what is still running.
- `--watch-stdin`: a daemon thread notices that stdin closed. On Windows it polls the pipe and never waits in a read, as
  `apps/RulzTrainer/docs/score-contract.md` explains.
- **An item counts as finished** when its line in `items.jsonl` has the same source SHA-256 and the same hash of
  `settings` as now, and its file has the SHA-256 in that line. `where` does not count: the same picture is not captioned
  twice because it is now done elsewhere.

## Long jobs

Training, and anything on a rental, may outlive the command. `job.json` is the truth about it; the lines on stdout are
only news and may have been missed.

```json
{
  "contract": 1,
  "key": "rulz-flow-9f3a51c27be04d18",
  "state": "asked",
  "programs": [{ "pid": 1234, "startedAt": 1797780000000, "exe": "python.exe" }],
  "rentals": []
}
```

1. **Before** anything is started, the command writes `job.json` with a new random start key (`rulz-flow-` and 16 hex
   digits) and the state `asked`. The key becomes part of the job itself: the queue entry of the Trainer, the label of the
   rental.
2. When the job is seen it becomes `started`, at its end `ended`. `asked` and `started` are an **open** job.
3. A command that finds an open job looks for the key and follows that job. It never starts a second one beside it.
4. `asked` and the key is not found: a queue on this PC can be read for certain, so the job is started with the same key.
   A **rent is never sent again**: it ends with `rental-unclear`.
5. After a Stop the job is `ended`. Resume then starts a new one with a new key, from the last saved state where the app
   can, and says in a `note` which it is.

**Programs.** What has to outlive the command (the Trainer's WebUI) is started detached, outside its process tree, and
listed in `programs`. At `done` and at Stop the command ends the ones it started itself, unless they now do something else
too, such as another run in the queue. A program counts as the same one only when process id, start time and exe all
match. Programs that were already running are never ended.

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
    "lookHours": 6,
    "mostCost": 8,
    "then": "hold",
    "use": null
  }
}
```

- `pricePerHour` and `hours` are the approved maximum. `mostCost` is what is **still free** of the user's limit, worked out by
  the runner right before the step. `then`: `delete`, `stop` or `hold`. `use`: the start key of a machine an earlier step
  held, or `null` for a new one.
- **The command picks the offer** right before the rent: within the approval, never from the ignored list, a favorite first
  when it costs at most 15% more. Price x hours + disk for that time must fit into `mostCost`. Nothing fits: look again, for
  `lookHours` at most, then `no-offer`.
- **The machine ends its own GPU time.** A timer of at most `hours` starts with the machine itself, not at the first
  contact. If it is not running at the first contact, the command ends the rental: `failed`.
- **`delete` only when every file is on this PC** and its SHA-256 fits. Otherwise the machine is stopped, with the error
  `rental-left` naming what is missing and the price per day.
- **`hold`** is for `train` before `lora-test`: the machine and its timer stay as they are. The runner must then start either
  the test with `use`, or `rental-end`. It starts `rental-end` for every key that is not `deleted` when the workflow ends in any
  way, is stopped or closed. `rental-end` fetches nothing: with files missing on this PC it stops the machine and says so.
- A `rental` line is printed at every change, the first one **before** the rent is sent.

| Rental state | Means | `instance` |
| --- | --- | --- |
| `asked` | The rent is about to be sent | `null` |
| `unclear` | Sent, but no answer, and no machine with the label was found | `null` |
| `starting`, `running` | It exists and costs its full price | number |
| `stopped` | It costs its disk only | number |
| `deleted` | vast.ai no longer lists it | number |

`rentals` in `job.json` holds the same fields for every rental of the step. The runner adds up the cost from them and from
vast.ai's own list, and takes the higher one.

## What the runner checks

1. `rulz-jobs.json`, then `check`. Problems are shown with their step; nothing starts.
2. Free GPU memory on the card against `needs.vramMb`, free disk space against `needs.diskMb`.
3. Exit code and last line, then `result.json`, then every file.
4. After a GPU step, that the memory is free again.
