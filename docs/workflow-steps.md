# The apps' job commands

How stage 2 of `workflow-pilot-plan.md` is built: the commands with which the Image Crawler, the Image Preparer, the Training
Captioner and the AI Trainer do their step of a workflow without a window. The commands run on this PC; the
Captioner's `caption` and the Trainer's `train` and `lora-test` can work on a rented vast.ai machine ("On a rented machine" below). `job-contract.md` has the
rules; this has the design. For whoever changes one of these commands or adds one.

| App | Module | Kinds | Python (in the app's folder) |
| --- | --- | --- | --- |
| RulZ Image Crawler | `crawler_app.jobs` | `crawl` | `.venv` |
| RulZ Image Preparer | `rulz.jobs` | `prepare` | `.venv` |
| Rulz Training Captioner | `captioner.jobs` | `caption`, `rental-end` | `.venv` |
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

**What a step works with** (`Job`): `request`, `settings`, `out`, `gpu`, `source`, `finished` (id -> item, only those
whose source and files are still right), `progress()`, `note()`, `check_stop()`, `wait(seconds)`, `stopping` and
`let_go`, `place(name, bytes or path)` (writes `.part`, flushes, renames, answers the SHA-256), `done(id, file, item,
caption=..., problems=..., **more)` (`file` written with `place` first), `leave_out(id, reason, item)`, `work` (a
private folder `.work` inside `--out`, deleted after `result.json` was written), and for long jobs `long`: `open`,
`key`, `app`, `programs`, `ask(**app)` (new key, state `asked`; the rentals of earlier jobs stay listed),
`started(*programs)`, `ended()`, `running()` (the programs of `job.json` that still run, by id, start time and program
file), and `rentals` (every rental of the step).

`job.rental(key, **changes)` adds a rental to `job.json` or changes the one with that key, and only then prints its
line: the first call has every field, a later one only what changed. `held=True` leaves the machine for the next step,
`held=False` takes that back; only the machine rented under `job.long.key` can be held. When it raises, nothing was
printed: do not rent. `ask()` ends the command with `failed` when 20 rentals are listed already. On a rented machine
`gpu` is `None`, `needs_card` is not asked, and this PC's cards stay hidden.

**What it reads** (`Source`): the items of the step before that are finished and not unticked, each with its id, its file and
its caption with the user's correction already applied. `read(item)` gives the bytes after checking the SHA-256; a file
that changed is `failed`, with its name.

Rules it enforces, so that no app can forget them:

1. **Nothing it started can outlive it.** For `run` it puts *itself* into a Windows job object with "kill on close"
   before anything else.
   - Everything it starts, and what those start (a browser, a model server), is in it too and ends with the command,
     also when that is ended by force.
   - What must live on (the training) is started with a function of its own that breaks away and is listed in
     `job.json`. If the job object cannot be made, or Windows refuses the breaking away, the command ends with `failed`
     and starts nothing.
   - Tried on 2026-12-20 with an installed app's own Python, whose `python.exe` is only a starter for the real one:
     after a normal end and after either of the two was ended by force nothing was left, the program that broke away
     lived on, and the exit codes arrived.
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
  later change in the app changes no approved workflow. On this PC the model and its server are the ones set in the app when the step
  runs; on a rented machine the model is the one in the approval.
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

**The command starts the training itself, not through the Trainer's queue.** The plan had a hidden WebUI and the queue.

Read in the code on 2026-12-20, that way was worse: a WebUI that starts with runs waiting pauses the user's queue;
quitting its tray icon ends the training; its start routes work on the user's own draft; and the card can only be chosen
for the whole WebUI.

Started directly, the run is still the Trainer's: it lies in the Trainer's `output` folder, so **Runs** lists it, and it
is recorded in `.webui_job.json`, from which an open or a later WebUI picks it up, shows it and starts nothing beside
it.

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
  one run: datasets, names, folders, reference photos, states, and what the subject was (Isolation's class and kind, the preset prompts' description:
  a step approved with these is trained without them). The old trigger word in prompts becomes `{trigger}`. A config that needs a second
  card is listed with that in its name and refused by `check`.
- Saves keep their names. Ids: `step-000500`, `final`. `summary.best` is the Trainer's own best, or `null`. `summary.config` names a copy of the
  config with its SHA-256: the test needs it.

## Test: `lora-test`

Writes a spec for `rulztrainer.loratest` and runs it as a part of the command, so it ends with it. It is listed with the Trainer's own tests.

- `prompts.value` is `{ "prompts": [{ "text", "kind" }], "seeds": [1, 2] }`, with `{trigger}` in the texts. `options` takes them from earlier tests and from the sample
  prompts of earlier runs: those without their `--seed` flags, on the first 4 seeds they set, or 1 and 2 when they set none. Strength 0, "without", is always added.
- It waits, as `train` does, while a training or another test runs.
- **Resume**: `loratest` begins again from nothing today. It gets a way to keep the pictures that are in `results.json` and still exist.
- `best` is the test's own winner. Without reference photos, or when no LoRA is better than none, it is `null`, and a `note` says which.

## On a rented machine

`where.place` is `vast`. The command stays on this PC. The Captioner has its own way, "`caption`" below; what comes first here is the
Trainer's. The renting, the sending, the hour limit, the proof before a delete and
the delete itself are the Trainer's own (`scripts/vast`: `Market`, `SendManager`, `Fleet`), the same code as its Rent GPUs and
Fleet tabs. The command adds only what a workflow needs.

| Module | What it has |
| --- | --- |
| `jobs_rent` | What the three commands share: run the sends, copy what is known of a rental into `job.json`, follow an ending |
| `jobs_vast` | `train` |
| `jobs_vast_test` | `lora-test` on the machine the training holds |
| `jobs_end` | `rental-end` |

**Who does the work.** The sends and the Fleet are moved on by one program of this PC at a time (`send.lock`). The
command does it while no other program does, and only watches while an open Trainer or Fleet window does.

A window of an older version, which does not know a workflow's rentals, is `busy` with `retry`.

When the other program does nothing for an ending (5 minutes for a stop, 50 for a delete, whose proof takes long), the
command stops its own machine through vast.ai itself. It never deletes that way.

A program that hangs is not waited for without end: a machine that is at rest for half an hour while nobody moves its
send on, or a rent that cannot be called off, is `busy`; a rent nobody looks for any more is `rental-unclear` after 20
minutes.

When the app's own record of its sends cannot be read (10 minutes in a training, 2 at an end), the machine is stopped
through vast.ai's list, never deleted.

**One key, one rent.** `ask()` writes the key, and `SendManager.rent_and_send` calls back with the rental before the rent is sent, so
`job.json` has it as `asked` first. A key that was used is refused by the app as well. After an error of the rent the key is closed (`none`, or no rental at all)
only when nothing was sent for certain: the error came before the callback was through, or it is a definite no. After any other error the key is
followed. After a kill:

| `job.json` | What the next command does |
| --- | --- |
| Open, no rental | It was not sent. Called off, then a new key |
| Open, with a rental | Follows the send of that key. An unanswered rent is looked for for 10 minutes, then `rental-unclear` |
| Ended, its run finished (held or not) | vast.ai is asked how the machine is. The saves again, `done`. A save that is not here: `files-missing` again, with what is true of the machine now. A file that came here meanwhile is not missing |
| Ended, its machine was stopped and runs again | The user started it, to get the files. The job is open again (`started`) while they are fetched and the machine is ended as approved; then as the other lines say. A step that was done misses nothing: it stays `done`, and the machine is left alone, also when it had been held and was ended by `rental-end` or by its own hour limit |
| Ended, held, cut short by a Stop | Never a result. First `job.json` gets what the runner's `rental-end` made of the machine, without `held`; one that still runs is stopped. Only then as below: never two at a time |
| Ended, stopped or failed before the run finished | A new key, from the newest training state that arrived on this PC, with a `note`. While the stopped machine has a newer one: `files-missing` with its step, and nothing is rented. When that machine is gone, or could not say which states it has, a warning says so |

**`deleted` is final**, so it is written only when vast.ai's whole list has not had the machine twice, a minute apart,
and for one nobody had reached yet not before ten minutes after the rent.

A machine is known by its number once there is one, whatever its label says by then: vast.ai gives a number once, and it
came with the answer to this rent or from the row with this rent's label.

All the same nothing the app says is taken as final before the command ends: when vast.ai lists a machine again, the app
takes its ending up again, and `rental-end` looks at every machine once more after the last one is through.

**A machine the user took back.** Only the user starts a stopped machine again, in the Trainer (Rent GPUs); no command
does.

When a run or a LoRA test of their own goes on there, a run waits for it in the Fleet's queue or in its own, or another
send uses it, no command touches it on any path: `rental-left`, which says that it is in use, was left alone and still
costs its price per hour.

The app's record decides, and before anything is ended the machine itself is asked whether a run goes on there that is
not the workflow's.

When that record cannot be read, or the machine does not answer for a minute, nobody can say so, and the machine is
stopped. Without such a run it was started to save files, and is ended as asked.

**Copies.** The Fleet downloads by itself when it sees that a run is over. The command waits for such a download, and
counts only its own as one of its three tries.

The command's own copies to and from a machine (photos, test pictures, a download that is tried again) run beside its
progress lines and have a deadline: half an hour, and never more than 20 minutes past the approved hours; after a Stop
what is left of the time the test has for it.

Then, and at a Stop, the ssh program is ended. The command's other questions over ssh have a time limit of their own (10
minutes at most).

**The machine's own hour limit** is 30 minutes after the approved hours. Once it is used up, a new start by the user gives the machine 30 minutes to save its files, and nothing
else: it is not `held` then, no test begins on it (`over-limit` or `job-lost`), and a `rental-end` with `delete` fetches what is missing, proves it and deletes it.

### `train`

- **`check`** counts the upload (dataset, model files of this PC) and works out the rest from the settings, rounded up: what the machine downloads, what comes back,
  the disk it needs. It says in notes what leaves this PC. What cannot be sent, or does not fit `diskGb`, is a problem. A model link is only checked in `run`.
- **The offer**: searched every minute for `lookHours`, at least once. A definite no of vast.ai ends that key (`none`) and the search goes on with a new
  one. In `job.json` such a `none` gives its place to the next rent when all 20 are taken; a machine that was rented never does. `mostCost`, the price and the traffic are checked against the offer right before the rent, with these sizes.
- **The approved hours** end the training 30 minutes before the machine's own timer: it saves and ends, and its saves are the result, with a `note`.
- **The end**: `delete` and `stop` as the approval says. `hold` leaves the machine running only when the run was good,
  every file arrived and the approved hours are not over; otherwise it is stopped.
  - When the run is over, the machine is asked for its list of files, because a stopped one cannot be asked.
  - After a finished training, whatever `then` says, a save that did not come here is `files-missing` with its name, and
    any other file is named in a warning, with what the stopped machine's disk costs.
- **A machine that is far too slow** is replaced. The run itself downloads the model, in several files with other work
  between them, and its status says how much of a file is there.
  - Only time in which it downloads counts, between two looks at most 2 minutes apart. All of it may take 10 minutes and
    what it takes at 20 MB/s, but no more than half of the approved hours.
  - A file of 1 GB or more is measured over the last 5 minutes: the machine is too slow when at that rate the file ends
    after that time, and is not through in 5 minutes.
  - It is too slow as well when the time is over. Both only when two looks in a row say so. A smaller file, or one whose
    size is not said, counts by the time alone.
  - A run that has trained is never ended for this, nor one that has failed.
- **A start that takes too long** (25 minutes until the machine runs, 45 until the Trainer is ready there) counts as slow only when this command watched the whole step,
  without a gap of more than 2 minutes, and there was an answer when the time was over: vast.ai's list, or the machine itself. (This PC may have no network.) Else, and for every other failure of these steps, it is `failed` with `retry`. So it is after two such machines in a row.
- **Then** the machine itself is asked, right before every kill: only a run that still downloads, has not trained and
  has made no save and no training state is killed. Its number and its host go into `.work/slow.json` before that.
  - The delete is asked for only when the run is over there for certain: the machine took the kill, or it says itself
    that the run was ended and has made nothing.
  - No answer, or a kill that was lost: nothing is asked for, the machine is followed as before and judged again at the
    next look, with a kill a minute at most, until the approved hours end the run as ever.
  - One whose run trains by now, or has made something, leaves the list and is kept, also after a kill of the command
    and a Resume.
  - Should a run go on although its kill was taken, the machine is asked again, and a run that trains is stopped with
    its save.
- **The end of such a machine** is `delete` with the usual proof, whatever `then` says. Only when it is gone for
  certain, another one is rented under a new start key: at most two in one command, after that `failed` with `retry`.
  - When it could only be stopped, the step ends with `rental-left` and what its disk costs, and a Resume rents. No
    machine of that list and none of the same hosts is taken again in this step.
  - The user's own list of ignored machines stays as it is: a warning names the machine. `lookHours` begins anew.
- **The money for another machine**: each one the command gave up counts with its price for every minute until its end was confirmed and with all of its `mostTraffic`.
  It counts only what it rented itself: after a restart the launcher works out `mostCost` anew, over all rentals, before every start of the command.
  When what is left of `mostCost` does not pay for another one, it is `over-limit` at once. When the price of its contract was never read, nothing else is rented (`failed`).
- **An error of the command itself** while the training runs leaves it running: it goes on, and a Resume follows it. Once the training is over, the machine is
  stopped before the command ends with the error.
- `summary.config` has this PC's paths, as after a training here. The test on the machine uses the run's own `config.yaml` there.
- **Stop**: the run on this rental's machine is stopped over ssh, also while an older program holds the sends; it saves and ends (up to 8 minutes), and its files are
  fetched (up to 7). Then the machine is stopped. Exit 3 only when vast.ai says it is stopped, else `rental-left`.
- **Stop with `hold`**: a stopped machine cannot be compared with this PC, so it could never be deleted. When the run ended and everything was fetched, nothing ends the
  machine, the approved hours are not over and the runner still listens, the machine is left running as `held`, the job is `ended`, exit 3. The runner's
  `rental-end` follows at once with the workflow's last wish, and compares and deletes it. In every other case the machine is stopped.
- **Stop with `delete`** (`lora-test` too): when the run ended and its files came, the command asks for the delete
  itself, or lets the send's own delete go on. A file that is missing here ends in a stopped machine and a warning with
  its name.
  - When vast.ai has not confirmed the delete 19 minutes after the first Stop (`.work/stop.json`: a command that was
    killed goes on counting, a Resume begins anew, and a time that is still to come, after the clock was set back,
    counts as used up), the machine is stopped instead, which takes up to 9 minutes: all of it fits into the runner's
    30.
  - Exit 3 only when it is confirmed deleted or stopped.
- **This PC was off** until the machine stopped itself: `files-missing`. What it saved after the last look is only there: the command does not start a stopped
  machine again to fetch files. Once the user has started it, a Resume fetches them. Else Resume goes on from the newest state on this PC, on a new machine, and says when
  the stopped one could not be asked for a newer state.
- Reference photos are not used in a training, here or there.

### `lora-test`

- Only on a machine that a training holds (`use`); none is rented for a test. `later` in `check` says what leaves this PC: the prompts and the reference photos.
- Before it touches the machine: is it there, and does the test fit the hours left (3 minutes and 5 seconds a picture)? Else `job-lost` or `over-limit`.
  From the moment the rental is in this command's `job.json`, this command ends the machine, whatever happens: the test fails, a photo is gone on Resume, the machine's answers
  make no sense, this PC's drive is full. Only a command that is let go and `busy` leave it.
- The approved hours count for sending and starting too: no test is started after them. Only what it finished is still fetched, for up to 20 of the last 30 minutes.
- Saves on the machine are compared by SHA-256 and not sent again. Photos go to `datasets/_workflow_<test>/` as `ref_001.<type>`, so no file name of this PC is sent.
- The test's id is written down and named to the app before the start, so a delete needs its files here. `test-start --keep-done` starts the same test again after a
  lost answer and keeps the pictures it finished. While photos are sent, the machine's idle watchdog is told that somebody works there.
- **Stop**: the test finishes its picture and what it has is fetched, in 5 minutes together. Then the machine is stopped, or deleted as `train` does it. Exit 3 only when that is confirmed.

### `rental-end`

The runner starts it when a workflow comes to rest with a rental that is not settled. `settings` is `{ "rentals": [{ "key", "steps": [folders] }], "then" }`,
the answer `summary.rentals: [{ "key", "state", "missing" }]`.

- Every rental is written into its own `job.json` before a machine is touched. What the app does not know any more is read from the steps' folders.
- `delete` with files that are only on the machine: `done`, state `stopped`, their names in `missing`. `delete-anyway` deletes the machine whose number is in the
  rental. `dismiss` looks once more and closes a rent nobody knows the answer of; a machine that is there after all is `rental-left`.
- A machine the app has no record of, or whose record cannot be read, is found by its number (without one by its label), stopped, and never deleted. It counts as stopped when vast.ai says that
  it is at rest and is not meant to run: one that waits for its graphics card is told to stop.
- Several machines are ended side by side, within 2.5 hours: the runner gives the command three.
- **Stop**: a running machine is stopped, also when it was to be deleted, before exit 3.

### `caption`

The Captioner uses the scripts of its window's **Caption on vast.ai** (`vast.py`, `vast_watchdog.py`, `vast_runner.py`), but not the window's
engine, and its machines are not in `vast_runs.json`: the window neither shows nor ends them. Everything that makes a caption file is
the step's own code for this PC. Only who asks the model differs.

| Module | What it has |
| --- | --- |
| `jobs_rent` | What both commands share: vast.ai's account, the folder of a rental, the way to the machine, the proof, the end |
| `jobs_vast` | `caption` on a rented machine: the models, `check`, the offer, the rounds |
| `jobs_end` | `rental-end` |

- **The model** is one of the app's own list, by its whole value. `options` names it with the smallest usual card it fits on alone and the
  disk for 300 pictures.
- **`check`** says what leaves this PC: the pictures, made smaller, and the text of the prompt with the trigger word.
  The workflow's name goes with them only when the prompt has `{folder}`. On the machine a picture is `000001.jpg`.
  - More disk than `diskGb` (counted for 300 pictures while they are not known), and approved cards that all are too
    small for the model, are `over-limit`. A card the app does not know is not judged.
  - The vast.ai key is the one all apps share; another one saved in the app is only mentioned.
- **The offer**: one card, searched every minute for `lookHours`, by the same rules as in `train`. When machines fit but the cheapest does not fit
  `mostCost`, it is `over-limit` at once: waiting would not change it. A favorite may not get dearer than its 15% until it is rented.
- **The price in the contract** is read after the rent, before anything is sent. The machine is deleted with `over-limit` when it costs more per
  hour than approved, or in all more than the `mostCost` it was rented under. That number is in the rental's folder, because the `mostCost`
  of a Resume is what is free besides this machine.
- **A machine that is far too slow** is replaced: what vast.ai lists says little about what a machine really gets. While
  the setup downloads, the command reads the sizes of llama.cpp's archives and of the two model files, at most every 30
  seconds.
  - All of it may take 10 minutes and what it takes at 20 MB/s, but no more than half of the approved hours, counted
    from the start of the setup, after a Resume from there.
  - The end is estimated from the last 5 minutes of the file that comes now, or from its last 2 minutes when those were
    faster: a good machine stood nearly still for two and a half minutes once.
  - The machine is too slow when two looks in a row say that it comes too late, when the time is over, or when the setup
    itself gives up on a download. A download with five minutes or less to go is kept.
  - Nothing is judged across a time without an answer, which does not count either, between two files or while something
    is unpacked, and sizes that cannot be read never count as slow.
- **Then** its number and its host go into `.work/slow.json`, and it is ended like any other. Nothing was made on it, so
  it is deleted also when `stop` was approved.
  - Only when it is gone for certain, another one is rented under a new start key: at most two in one command, after
    that `failed` with `retry`.
  - No machine of that list and none of the same hosts is taken again in this step, also after a Resume. The user's own
    list of ignored machines stays as it is: a warning names the machine.
  - Not confirmed as deleted is `rental-left`, and nothing else is rented.
- **The money for another machine**: each one the command gave up counts with its price for every minute until its end was confirmed and with
  all of its `mostTraffic`. What the next one can cost at most must fit into the rest of `mostCost`, else `over-limit`.
- **The folder of a rental** lies in the app's data folder, `workflow_rentals/<start key>`, with a lock file. `caption`
  and `rental-end` work with a machine only while they hold it; else `busy` with `retry`.
  - It has the captions as they came (on the disk before they are used), what was sent in each round, and a mark written
    before the first upload.
  - It goes when the machine is gone and the step needs nothing of it any more: after a Stop or an error a Resume takes
    the captions from there and asks a machine only for the rest.
- **Before the first upload** the machine must answer and its own timer must run: the start script writes the deadline to a file, and every look reads it
  together with the machine's clock. No timer after 6 minutes, or no answer after 25: the machine is deleted, `failed`. It has nothing
  of the user's by then, so nobody has to decide anything.
- **Two rounds** on one machine: every picture, then once more those whose caption looks wrong, with the model that is still loaded. The second
  round has its own folder there (`r2`). For the second round alone no machine is rented: those captions stay, with a `note`.
- **The proof before a delete** is the journal alone.
  - The work there is ended, the last captions are fetched, and the machine lists its results files: the SHA-256 of as
    many bytes as are here must be the same, no whole line may come after them, and there may be no other results file.
  - A picture the model could not caption does not keep a machine. Not proven: stopped, and `files-missing`. Nothing can
    begin to work there after the proof: `setup.sh` and `go.sh` first look for the file `closed`, which is made before
    the machine is looked at.
- **A machine that never ran** may be shown at rest by vast.ai until it boots. It counts as stopped only after it was told to stop.
- **This PC's drive is full**: the machine is told to stop all the same, and deleted only when the proof could be made and written, or when
  nothing was ever sent to it. When `job.json` cannot take that, no `rental` line is printed, and the command ends with `rental-left` and
  `retry`: the next one looks at the machine again. When `rental-end` cannot even write the first line of its `items.jsonl`, it ends
  before it has asked vast.ai anything ("The drive is full.").
- **What the machine sends** is never trusted: its size is limited, only names of the round count, and no path comes from it.
- **An error** ends the machine too, as approved. When the model failed on most pictures, a Resume asks for them again.
- **Hours over**: the work ends at `hours`, the last captions are fetched, the machine is ended, `over-limit`. A Resume rents another one for the rest.
- **Stop**: the captions are fetched and the machine is ended as approved. When vast.ai has not confirmed the delete 19 minutes after the first Stop, it is
  stopped instead. Exit 3 only when that is confirmed, else `rental-left`.
- **The runner is gone**: the job is let go. The machine captions on, and a Resume follows it. When it is through and nobody has asked it
  anything for 30 minutes, or at its own hour limit, it stops itself, and costs its disk. A stopped machine cannot prove anything: the captions it made in that time come here only when the
  user starts it again (it then runs for 30 minutes) and resumes the workflow. Without that a Resume rents another machine for them.
- **`rental-end`** does here what it does in the Trainer, with these differences. It fetches the last captions into the
  rental's folder before it stops or deletes a running machine. A machine that was stopped after its proof may be
  deleted without a new start.
  - A key that neither the app's folder nor a step's `job.json` knows is `rental-unclear`, and nothing is touched.
  - `delete-anyway` is `rental-left` when this PC has a key of another vast.ai account than the machine was rented with
    and the machine is not in its list: such a list does not say that it is gone.
  - A new key of the same account counts as the old one. When the rental's folder is gone, a machine with results is
    stopped, never deleted. Several machines are ended one after the other: a `caption` step has at most one that runs.

## Changes to the contract

Nothing a runner of launcher 1.51.0 would refuse, so `contract` stays 1.

| What | Why |
| --- | --- |
| The last line of an id in `items.jsonl` counts | A caption is written again once |
| `options` may be printed several times; lists with the same name are joined | A line holds 64 KB, the saved configs can be more |
| `--out` may hold a private folder `.work` | Half-done work that Resume needs |
| `most` is the number of pictures kept | It was not said |
| `train`: `summary.config` | The test needs the base model and the settings of the LoRA |
| `caption`: `where.rental.model` | A rented machine cannot use the model file of this PC. No `caption` could be rented before |

## Tests

Every app runs `tests/fixtures/job-contract.json` through its copy of `rulz_job.py`, and the command itself as a real
program with a pretend model on a few small pictures: to the end, stopped in the middle and resumed, its input closed,
ended by force (nothing it started is left).

The Preparer and the Captioner compare the files with those of the window. The Trainer's `train` is tested with a
pretend trainer that writes `status.json` as the real one does, also ended at each of the six steps above.

At the end the four commands run one after the other through the real runner. No test uses a GPU or the network.

The Captioner's rented machine is tested over a pretend vast.ai as well (`tests/caption_vast`): the command is ended by force at each step of the
rent, both rounds, the proof and the delete, and resumed. The drive is full at each kind of file, in a step that fails, a Stop and `rental-end`. One test runs the real `vast_runner.py` in both rounds. The pretend machine knows the ssh commands by their whole
text and does not run them.

The Trainer's rented machine is tested with the real `Market`, `SendManager` and `Fleet` over a pretend vast.ai
(`tests/trainer_jobs/vast_world.py`): it lives in the test's own process, so it goes on when a command is ended by force
before and after the rent, during the run, the download, the test and the ending.

After each: no start key was sent twice (read from the app's own record at the moment of the rent), no machine that
nobody knows of, no result lost.

In every test of the Trainer's commands, connections to anything but this PC are refused, and so are `ssh`, `scp` and
`vastai`.
