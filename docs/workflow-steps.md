# The apps' job commands

How stage 2 of `workflow-pilot-plan.md` is built: the commands with which the Image Crawler, the Image Preparer, the Training
Captioner and the AI Trainer do their step of a workflow without a window. The commands run on this PC; the Trainer's
`train` and `lora-test` can work on a rented vast.ai machine ("On a rented machine" below). `job-contract.md` has the
rules; this has the design. For whoever changes one of these commands or adds one.

| App | Module | Kinds | Python (in the app's folder) |
| --- | --- | --- | --- |
| RulZ Image Crawler | `crawler_app.jobs` | `crawl` | `.venv` |
| RulZ Image Preparer | `rulz.jobs` | `prepare` | `.venv` |
| Rulz Training Captioner | `captioner.jobs` | `caption` | `.venv` |
| RulZ AI Trainer | `rulztrainer.jobs` | `dataset-check`, `train`, `lora-test`, `rental-end` | `venv` |

Each app has `rulz-jobs.json` in its folder, and the launcher's catalog names file, module, Python and kinds.

## The shared part: `rulz_job.py`

One file, **the same in all four apps but for line endings** (as `rulz_sendto.py`), next to `rulz_sendto.py`, whose path rule it uses. Only
Python's own library, Python 3.10 or newer. A test in the launcher compares the four copies. It knows the contract and nothing
about any app; an app adds one class for each kind.

```python
class JobError(Exception):            # ends the command with an `error` line and exit 2
    def __init__(self, code: str, message: str, retry: bool = False)
class Stopped(Exception)              # raised by check_stop(); ends the command with exit 3

@dataclass
class Check:                          # what `check` answers
    problems: list[tuple[str, str]]   # (code, message)
    vram_mb: int = 0
    disk_mb: int = 0

class Step:                           # one kind of one app
    kind: str
    def needs_card(self, request: dict) -> bool            # these settings need a graphics card (default False)
    def can_rent(self, request: dict) -> bool              # it can do this on a rented machine (default False: refused)
    def options(self) -> dict[str, list[dict]]             # name -> [{"name", "value"}]
    def check(self, request: dict, source: Source | None) -> Check     # source is None for "later" and for crawl
    def run(self, job: Job) -> dict                        # the summary
    def end(self, job: Job) -> None                        # ends an open long job; only kinds that have one

def main(steps: list[type[Step]], version: str, argv: list[str] | None = None) -> NoReturn

# helpers
def spawn(args, **kw) -> subprocess.Popen                  # no window, output to the log, ends with the command
def spawn_detached(args, *, cwd=None, env=None, log=None) -> Program   # outlives the command: list it in job.json
def program(pid: int) -> Program | None                    # pid, startedAt (ms), exe, command line
def find_programs(*marks: str) -> list[Program]            # running programs whose command line holds every mark
def end_program(p: Program | dict, wait: float = 10.0) -> bool   # ends it and its children, after checking who it is
def free_port() -> int
def cards() -> dict[str, Card]                             # UUID -> Card(name, total_mb, free_mb), from nvidia-smi
```

`main` does everything that is the same for all: the arguments, the private stdout, the request and its check, the card, the
lock, `STOP`, stdin, `items.jsonl`, `result.json`, the last line and the exit code. An app's class imports its heavy
libraries inside its methods, never at the top: `main` sets the card in the environment first.

**What a step works with** (`Job`): `request`, `settings`, `out`, `gpu`, `source`, `finished` (id -> item, only those whose
source and files are still right), `progress()`, `note()`, `check_stop()`, `wait(seconds)`, `stopping` and `let_go`,
`place(name, bytes or path)` (writes `.part`, flushes, renames, answers the SHA-256), `done(id, file, item, caption=...,
problems=..., **more)` (`file` written with `place` first), `leave_out(id, reason, item)`, `work` (a private folder
`.work` inside `--out`, deleted after `result.json` was written), and for long jobs `long`: `open`, `key`, `app`,
`programs`, `ask(**app)` (new key, state `asked`; the rentals of earlier jobs stay listed), `started(*programs)`, `ended()`,
`running()` (the programs of `job.json` that still run, by id, start time and program file), and `rentals` (every rental of the
step). `job.rental(key, **changes)` adds a rental to `job.json` or changes the one with that key, and only then prints its line:
the first call has every field, a later one only what changed. `held=True` leaves the machine for the next step, `held=False`
takes that back; only the machine rented under `job.long.key` can be held. When it raises, nothing was printed: do not rent.
`ask()` ends the command with `failed` when 20 rentals are listed already. On a rented machine `gpu` is `None`, `needs_card` is not
asked, and this PC's cards stay hidden.

**What it reads** (`Source`): the items of the step before that are finished and not unticked, each with its id, its file and
its caption with the user's correction already applied. `read(item)` gives the bytes after checking the SHA-256; a file
that changed is `failed`, with its name.

Rules it enforces, so that no app can forget them:

1. **Nothing it started can outlive it.** For `run` it puts *itself* into a Windows job object with "kill on close" before
   anything else. Everything it starts, and what those start (a browser, a model server), is in it too and ends with
   the command, also when that is ended by force. What must live on (the training) is started with a function of its own
   that breaks away and is listed in `job.json`. If the job object cannot be made, or Windows refuses the breaking away, the
   command ends with `failed` and starts nothing. Tried on 2026-12-20 with an installed app's own Python, whose `python.exe` is only a
   starter for the real one: after a normal end and after either of the two was ended by force nothing was left, the
   program that broke away lived on, and the exit codes arrived.
2. **Every picture is accounted for.** At the end it goes through the input: unticked ones are `left out by you`, those left
   out before keep their reason, and a picture the step said nothing about is an error, not a silent gap.
3. It checks its own `result.json` against the contract before it writes it.
4. `STOP` and the end of stdin are noticed by one thread and asked for with `check_stop()` between two items.
5. An exception becomes one plain sentence. The stack trace goes to the log (stderr) only.
6. It ends with `os._exit` after everything is flushed, so a thread that hangs in a library cannot keep it alive.

**An item may get a second line** in `items.jsonl` (a caption that was written again): the last line of an id counts.

The card comes as a UUID and is put into `CUDA_VISIBLE_DEVICES` as it is, with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The program then sees
one card, number 0. `check` asks `nvidia-smi` whether the card is there. A kind that needs a card and gets `null` is a
problem in `check` and `bad-request` in `run`.

## Collect: `crawl`

Uses the Crawler's own classes (`RunManager`, `RunOptions`, `DetectionService`) **inside the command**. No second web server: no
ports, no tokens, and the user's queue (`queue.json`) and history are not touched. Sign-ins and the store of answers already
given are the app's own, so a picture that was judged once is not judged again.

- **The model server** is `llama-server`, started by the command on a free port with the same options as
  `start_llama_server.ps1` (a test compares them) and only on the chosen card. A server that already runs is not used.
- **`keep` is empty**: everything is kept, with no model and no card. The engine needs a description, so the command gives it
  a stand-in that says yes.
- **`keep` has words**: they are turned into a rule once (`expand_tag`) and the rule is kept in `.work`, so Resume judges by the same
  one.
- **`most` is the number of pictures that are kept.** In the app the limit counts pictures *found*. The command stops the search
  as soon as enough are kept. So that a search with few hits ends too: at most 20 times `most` pictures (no more than
  10,000) and 200 pages, 3 links deep. Reaching one of these is a `note`.
- `robots.txt` is treated as the app does by default, and a `note` says how.
- **Resume**: a search cannot go on after its program ended. The command starts a new one that skips what the earlier one
  saw (`skip_seen_from`) and puts the pictures of all together. Pictures with the same content appear once.
- The model server dies: it is started again once, then `failed` with `retry`.
- Results are copies of the originals, byte for byte, as `0001.<type>`. Types the next steps cannot read are left out with a reason.

## Prepare: `prepare`

The work of the window's loops moves into `rulz/batch.py` without Qt: `crop_one` and `save_one`. The window's `SaveAll` and
`CropAll` keep their names and call it, so both make the same files.

| Setting | Means |
| --- | --- |
| `cropAround` empty | The whole picture. No model and no card |
| `cropAround` with words | SAM finds it, with the window's defaults: confidence 0.5, all matches in one crop, 10% space around, between 2:3 and 3:2 |
| `notFound` | `leave-out`: left out, "No <words> was found in it." `keep-whole`: the whole picture, cleaned up |
| `cleanUp` `light` | Color 20, JPEG 20, detail 0 |
| `cleanUp` `strong` | Color 50, JPEG 50, detail 25 |

The clean-up is always the "Balanced" one, which needs no card. The command reads none of the window's saved settings. A TIFF comes out as
`.png` and a `.jpe` or `.jfif` file as `.jpg`. A HEIC, HEIF or AVIF picture comes out as `.jpg` (quality 97), or as
`.png` when it has transparency. Other types stay what they were. What the app cannot read is left out with the reason.

## Caption: `caption`

`ServerManager` and `CaptionEngine` as they are, with a `QCoreApplication` and no window: the signals are connected directly and only put
into a queue that the command reads.

- **The prompt's value** is everything that shapes the text: `system`, `user`, `temperature`, `max_tokens`, `max_image_side`,
  `disable_thinking`, `thinking_budget`, `single_line`, `prefix` and `suffix`. `options` takes them from the saved prompts and the app's settings. So a
  later change in the app changes no approved workflow. The model and its server are the ones set in the app when the step runs.
- `options` and `check` **read** the app's files and never write them. (`load_prompts` and `load_settings` repair and create files,
  so the command has its own reader.) Keys and tokens are never put into a line.
- The app's setting for `llama-server` may point to a place that is gone. Then the copy in the app's folder is used.
- An app that is set to an external server has no model the command could put on the chosen card: a problem in `check`.
- The picture is copied into `--out` first and captioned there; `<id>.txt` lies beside it.
- A caption the user corrected is taken as it is, without asking the model.
- When all are written, `check.py` looks at them together. Flagged ones are written again **once**; the new one is kept unless it
  has more problems. What is still flagged is in `problems`.
- Stop: no new picture is begun. A picture that takes longer than 40 seconds more is dropped with its server.

## Check: `dataset-check`

Writes the final dataset into `--out` (each picture as `<id>.<type>`, its caption with the user's corrections as `<id>.txt`), then runs
`datacheck.run_check` on exactly that, on the CPU. What `run_check` leaves there (`.rulz_cache`) is removed.

- **The verdict comes from the two numbers the user set, and from nothing else**: fewer pictures than `fewest` is `stop`; more than
  `flaggedPercent` of the captions with problems is `look`; else `ok`. Corrected captions are checked again for the trigger word only.
- Duplicates, small pictures, pictures without a face and everything `run_check` warns about are listed in `reasons`, also with `ok`.
- A part of the check that could not run (a small model is missing and there is no network) is a `note` and a reason, never an `ok` without a word.

## Train: `train`

**The command starts the training itself, not through the Trainer's queue.** The plan had a hidden WebUI and the queue. Read in the
code on 2026-12-20, that way was worse: a WebUI that starts with runs waiting pauses the user's queue; quitting its tray
icon ends the training; its start routes work on the user's own draft; and the card can only be chosen for the whole
WebUI. Started directly, the run is still the Trainer's: it lies in the Trainer's `output` folder, so **Runs** lists it, and it is
recorded in `.webui_job.json`, from which an open or a later WebUI picks it up, shows it and starts nothing beside it.

How it starts, so that there is never a second one:

1. The config: the approved one, with the dataset, the name, the trigger word, `output_dir`, `device` `cuda:0` and, on Resume, the last
   saved state. A name that is taken becomes `<name>_001`, as in the app. Everything the WebUI refuses to start and that can be asked without it is
   asked here (`validate`, `first_checks`, `check_state_paths`, `link_problem`, missing files). These can take a minute, so they come before the lock.
2. Wait, with a `waiting` note, while `.webui_job.json` names a live run, a LoRA test runs, or runs wait in a queue that is not
   paused: those are the user's and come first. (A WebUI that is just about to start one would find the workflow's run in its way,
   and pause the queue with an error.) An open WebUI looks every 3 seconds, so when nothing runs and nothing starts for a minute, none is
   open, and the waiting runs are no reason to wait.
3. Take the queue's lock (`QueueLock`, strict), look at all three again, and settle the name.
4. `job.json`: state `asked`, the key, and the run's folder. The key is also written into the run's folder.
5. Start `python -m rulztrainer.train --config <folder>\config.yaml`, broken away from the command's job object, with the card in its environment.
6. `.webui_job.json` at once, then `job.json` with the state `started` and the program. Give the lock back.

What is left: a click on **Start** in an open WebUI takes no such lock. If it falls into the moment between 3 and 6, both run, and one will run
out of GPU memory and say so.

**Finding it again.** A program counts only when its process id, start time and command line (`rulztrainer.train` with this config file)
fit. For `asked` without a program, the running programs are searched for that command line; none, and the folder shows no
start: it is started with the same key.

**Out of GPU memory.** An open WebUI starts such a run again by itself with lighter settings. It must not do that to a workflow's run (one with
a key in its folder): the approved card is only in the environment of the command's own start, so the WebUI's start could land on
another one. The step fails with the Trainer's sentence instead.

| The run | What the command does |
| --- | --- |
| `stage` is `finished` | Copies every save into `--out`, then `done`. Fewer steps than planned and no `STOP` from the workflow: the user stopped it in the Trainer. The saves count, with a `note` |
| `error` is set | `failed` with the Trainer's sentence |
| Gone without either, while it was followed | `failed`, `retry` |
| Gone without either, found on Resume (the PC was off) | The old job is `ended`. A new one with a new key goes on from the newest complete `state_*`, in the same folder; a `note` says from which step. None: from the beginning |
| Stop | `STOP` into the run's folder. Not yet at its first step: ended after 30 seconds. Else it saves and ends; after 8 minutes it is ended by force with its children. Only then `ended` and 3 |
| The runner is gone | Exit 3 at once, the training goes on |

- **The dataset is copied** to `<out>\dataset`: the Trainer keeps its caches beside the pictures, and no earlier folder may change.
- **`options`** lists the saved recipes and the configs of earlier runs, newest first, only with what differs from the defaults and without what belongs to
  one run: datasets, names, folders, reference photos, states. The old trigger word in prompts becomes `{trigger}`. A config that needs a second
  card is listed with that in its name and refused by `check`.
- Saves keep their names. Ids: `step-000500`, `final`. `summary.best` is the Trainer's own best, or `null`. `summary.config` names a copy of the
  config with its SHA-256: the test needs it.

## Test: `lora-test`

Writes a spec for `rulztrainer.loratest` and runs it as a part of the command, so it ends with it. It is listed with the Trainer's own tests.

- `prompts.value` is `{ "prompts": [{ "text", "kind" }], "seeds": [1, 2] }`, with `{trigger}` in the texts. `options` takes them from earlier tests and from the sample
  prompts of earlier runs. Strength 0, "without", is always added.
- It waits, as `train` does, while a training or another test runs.
- **Resume**: `loratest` begins again from nothing today. It gets a way to keep the pictures that are in `results.json` and still exist.
- `best` is the test's own winner. Without reference photos, or when no LoRA is better than none, it is `null`, and a `note` says which.

## On a rented machine

`where.place` is `vast`. The command stays on this PC. The renting, the sending, the hour limit, the proof before a delete and
the delete itself are the Trainer's own (`scripts/vast`: `Market`, `SendManager`, `Fleet`), the same code as its Rent GPUs and
Fleet tabs. The command adds only what a workflow needs.

| Module | What it has |
| --- | --- |
| `jobs_rent` | What the three commands share: run the sends, copy what is known of a rental into `job.json`, follow an ending |
| `jobs_vast` | `train` |
| `jobs_vast_test` | `lora-test` on the machine the training holds |
| `jobs_end` | `rental-end` |

**Who does the work.** The sends and the Fleet are moved on by one program of this PC at a time (`send.lock`). The command does
it while no other program does, and only watches while an open Trainer or Fleet window does. A window of an older version, which does
not know a workflow's rentals, is `busy` with `retry`. When the other program does nothing for an ending (5 minutes for a stop, 50 for
a delete, whose proof takes long), the command stops its own machine through vast.ai itself. It never deletes that way.

**One key, one rent.** `ask()` writes the key, and `SendManager.rent_and_send` calls back with the rental before the rent is sent, so
`job.json` has it as `asked` first. A key that was used is refused by the app as well. After a kill:

| `job.json` | What the next command does |
| --- | --- |
| Open, no rental | It was not sent. Called off, then a new key |
| Open, with a rental | Follows the send of that key. An unanswered rent is looked for for 10 minutes, then `rental-unclear` |
| Ended, held or its run finished | The saves again, `done` |
| Ended, stopped or failed before the run finished | A new key, from the newest training state that arrived on this PC, with a `note` |

### `train`

- **`check`** counts the upload (dataset, model files of this PC) and works out the rest from the settings, rounded up: what the machine downloads, what comes back,
  the disk it needs. It says in notes what leaves this PC. What cannot be sent, or does not fit `diskGb`, is a problem. A model link is only checked in `run`.
- **The offer**: searched every minute for `lookHours`, at least once. A definite no of vast.ai ends that key (`none`) and the search goes on with a new
  one. `mostCost`, the price and the traffic are checked against the offer right before the rent, with these sizes.
- **The approved hours** end the training 30 minutes before the machine's own timer: it saves and ends, and its saves are the result, with a `note`.
- **The end**: `delete` and `stop` as the approval says. `hold` leaves the machine running only when the run was good and every file arrived; otherwise it is stopped.
- `summary.config` has this PC's paths, as after a training here. The test on the machine uses the run's own `config.yaml` there.
- **Stop**: the run saves and ends (up to 8 minutes), its files are fetched (up to 7), then the machine is stopped. Exit 3 only when vast.ai says it is
  stopped, else `rental-left`.
- **This PC was off** until the machine stopped itself: `files-missing`. What it saved after the last look is only there: the command does not start a stopped
  machine again to fetch files. Resume goes on from the newest state on this PC, on a new machine.
- Reference photos are not used in a training, here or there.

### `lora-test`

- Only on a machine that a training holds (`use`); none is rented for a test. `later` in `check` says what leaves this PC: the prompts and the reference photos.
- Before it touches the machine: is it there, and does the test fit the hours left (3 minutes and 5 seconds a picture)? Else `job-lost` or `over-limit`.
  From the moment the rental is in this command's `job.json`, this command ends the machine, also when the test fails.
- Saves on the machine are compared by SHA-256 and not sent again. Photos go to `datasets/_workflow_<test>/` as `ref_001.<type>`, so no file name of this PC is sent.
- The test's id is written down and named to the app before the start, so a delete needs its files here. `test-start --keep-done` starts the same test again after a
  lost answer and keeps the pictures it finished. While photos are sent, the machine's idle watchdog is told that somebody works there.

### `rental-end`

The runner starts it when a workflow comes to rest with a rental that is not settled. `settings` is `{ "rentals": [{ "key", "steps": [folders] }], "then" }`,
the answer `summary.rentals: [{ "key", "state", "missing" }]`.

- Every rental is written into its own `job.json` before a machine is touched. What the app does not know any more is read from the steps' folders.
- `delete` with files that are only on the machine: `done`, state `stopped`, their names in `missing`. `delete-anyway` deletes the machine whose number is in the
  rental. `dismiss` looks once more and closes a rent nobody knows the answer of; a machine that is there after all is `rental-left`.
- A machine the app has no record of is found by its label, stopped, and never deleted.
- Several machines are ended side by side, within 2.5 hours: the runner gives the command three.
- **Stop**: a running machine is stopped, also when it was to be deleted, before exit 3.

## Changes to the contract

Nothing a runner of launcher 1.51.0 would refuse, so `contract` stays 1.

| What | Why |
| --- | --- |
| The last line of an id in `items.jsonl` counts | A caption is written again once |
| `options` may be printed several times; lists with the same name are joined | A line holds 64 KB, the saved configs can be more |
| `--out` may hold a private folder `.work` | Half-done work that Resume needs |
| `most` is the number of pictures kept | It was not said |
| `train`: `summary.config` | The test needs the base model and the settings of the LoRA |

## Tests

Every app runs `tests/fixtures/job-contract.json` through its copy of `rulz_job.py`, and the command itself as a real program with a pretend model on a
few small pictures: to the end, stopped in the middle and resumed, its input closed, ended by force (nothing it started is
left). The Preparer and the Captioner compare the files with those of the window. The Trainer's `train` is tested with a pretend trainer that
writes `status.json` as the real one does, also ended at each of the six steps above. At the end the four commands run one after
the other through the real runner. No test uses a GPU or the network.

The rented machine is tested with the real `Market`, `SendManager` and `Fleet` over a pretend vast.ai (`tests/trainer_jobs/vast_world.py`): it
lives in the test's own process, so it goes on when a command is ended by force before and after the rent, during the run, the download, the test
and the ending. After each: one rent for a key, no machine that nobody knows of, no result lost. In every test of the Trainer's commands,
connections to anything but this PC are refused, and so are `ssh`, `scp` and `vastai`.
