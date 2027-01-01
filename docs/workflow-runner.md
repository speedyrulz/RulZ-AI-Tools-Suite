# The workflow runner

How stage 1 of `workflow-pilot-plan.md` works: a program without a window that runs the steps of one workflow, one after
the other. It speaks `job-contract.md` with the apps and files with the window. For whoever builds on it: the window
(stage 3), the apps' commands (stage 2) and the rentals (stage 5, "Rented machines" below).

```
launcher (src/main/flow.ts)  --writes requests/, starts-->  runner (src/runner/)  --starts-->  job commands of the apps
                             <--reads state.json ---------
```

| Part | Holds |
| --- | --- |
| `src/shared/flow/contract.ts` | The job contract as checks, used by the runner and by the contract's tests |
| `src/shared/flow/run.ts` | The files of a run folder: types, checks, and the pure rules (what comes next, what a request may do, what to show) |
| `src/shared/flow/rentals.ts`, `approval.ts` | The rules for rented machines: which file counts, what they cost, what was approved. Used by the runner and the launcher |
| `src/runner/` | The runner: `main.ts` (start, lock), `service.ts` (lock, load, end), `engine.ts` (the steps), `command.ts` (one job command), `processes.ts`, `result.ts`, `gpu.ts`, `files.ts`; for vast.ai `rentals.ts` (ends them), `ledger.ts` (reads their files), `vastList.ts` (vast.ai's list, read only) |
| `src/main/flow.ts` | The launcher's side: make a run folder, write a request, start the runner, ask whether one is alive |
| `src/main/flowMoney.ts`, `flowRentals.ts` | What the window shows of the money, and machines that were left behind |

The runner is built as its own file, `out/main/runner.js`, and imports nothing from Electron. The launcher starts it
detached with its own program and `ELECTRON_RUN_AS_NODE=1`:
`<launcher.exe> runner.js --data <userData> --folder <run folder>`, with `--rent` when the workflow may use vast.ai and
`--ends-only` when it shall only end rented machines. Tried on 2026-12-20: the installed program runs a file that
lies inside `app.asar`, and the runner lives on when the launcher quits and when it is ended by force.

## One runner at a time

The lock is a **named pipe**, `\\.\pipe\rulz-flow-<hash of userData>`, held for as long as the runner lives. Windows gives
it to one process only and frees it when that process ends in any way, so there is no stale lock to judge. Tried with the
installed launcher's program: ten started at once, one held it; after it was ended the next got it at once.

Whoever connects gets one line, `{ "pid", "version", "folder", "apps" }`, and nothing else is ever said over it. It answers one
question: is a runner alive, and for which workflow. Everything else goes through the run folder.

**No request is lost** when the runner is just ending:

- The launcher writes the request first, then asks the pipe, and starts a runner if none answers.
- The runner that has nothing left to do gives the pipe back, looks into `requests/` once more, and takes the pipe again if
  something is there.
- A runner that does not get the pipe tries for 10 seconds, then ends with exit code 4 ("another workflow is running").

## The run folder

Every file has one writer.

| File | Writer | What |
| --- | --- | --- |
| `workflow.json` | launcher, once | The steps as approved. Written last, so a folder without it is not a workflow |
| `approval.json` | launcher, once | When it was approved, the version of each app, and with a step on vast.ai the limit and what may be rented (`rent`) |
| `requests/<ms>-<8 hex>.json` | launcher | What the user asked. The runner deletes it when it is carried out |
| `state.json` | runner | Where the run is. The truth |
| `events.jsonl` | runner | What happened, one plain sentence per line, for the run page |
| `jobs/<step>.json` | runner | The request a step was started with. Written once for each `--out` folder |
| `logs/<step>.log` | runner | What the command printed, the newest 20 MB |
| `steps/<step>/` | the app's command | `--out`. The runner adds and removes only `STOP` |
| `ends/<n>.json`, `ends/<n>.log`, `ends/<n>/` | runner, runner, the app's command | The same three for the runner's own `rental-end`, a new number each time |
| `spend.jsonl` | runner | Every change of a rented machine, with what was spent and is committed. Never shortened |
| `runner.log` | runner | Its own errors |

`<step>` is the step's id, with `-2`, `-3` for a later attempt. JSON files are written to a temporary file, flushed to
the disk and renamed, with a few repeats when another program has the file open.

If `state.json` cannot be saved for a minute (disk full, drive gone) the runner ends: short work then ends by itself and
a long job is let go, as the contract says.

A damaged or newer `state.json` is never replaced (nor is one made anew when it is gone from a workflow that may rent
and was begun); the runner says so and ends.

The apps' folders and Python programs are **not** in the run folder, which may come from elsewhere. The launcher writes them
to `<userData>/flow/apps.json` before every start, from its own list of installed apps and each app's `rulz-jobs.json`.

### `workflow.json`

```json
{
  "version": 1,
  "name": "2026-12-20-mira_v1",
  "steps": [
    { "id": "1-collect", "type": "job", "app": "rulz-image-crawler", "kind": "crawl", "input": null, "where": {}, "settings": {} },
    { "id": "2-review", "type": "review", "of": "1-collect" },
    { "id": "3-prepare", "type": "job", "app": "image-preparer", "kind": "prepare", "input": "1-collect", "where": {}, "settings": {} }
  ]
}
```

`input` and `of` name an earlier job step. A review that is switched off is simply not in the list. `where` and `settings` are
those of the contract. The runner knows no workflow by heart: these eight steps are only what the window will write.

### `state.json`

| Field | What |
| --- | --- |
| `status` | `checking`, `working`, `waiting-for-you`, `paused`, `stopped`, `failed`, `done`, `closed` |
| `wanted` | `null`, `pause`, `stop` or `close`: asked for and not yet reached |
| `step` | The step it is at |
| `steps` | For each step: `state`, `attempt`, `out`, `settings` (only when changed by a rerun), `startedAt`, `endedAt`, `progress`, `waitingFor`, `problems`, `error`, `verdict`, and `unsure` (below) |
| `corrections` | For a job step whose result the user looked at: `leaveOut` and `captions` |
| `command` | The command that runs now: process id, start time, program. Saved right after its start, `null` only when it is certain that nothing of it runs any more. Until then `left` lists its known programs |
| `anyway` | A `close` that ends the workflow also when that is not certain |
| `handled` | The last 50 requests carried out, so that none is carried out twice |
| `rentals`, `unread`, `end`, `asked`, `after`, `rentalError`, `look` | Only with a step on vast.ai, see "Rented machines" |

Step states: `waiting`, `checking`, `waiting-for-gpu`, `waiting-for-app`, `running`, `waiting-for-you`, `done`, `failed`,
`stopped`. **`interrupted` is never written**: it is what the window shows when the status is `checking` or `working` and no
runner is alive for this folder.

A step id that would look like another step's later attempt (`a-2` beside `a`) is refused.

Every change of a step or of `wanted` is saved **before** it is acted on. Progress is saved at most once a second.

## Requests

| Request | Does | Allowed when |
| --- | --- | --- |
| `start` | Checks every step, then runs | Nothing has started yet |
| `resume` | Carries on at the same step with the same `--out` | Not `done` or `closed` |
| `pause` | Local `crawl`, `prepare`, `caption` and any waiting: stops now. Else after this step | `checking`, `working` |
| `stop` | Stops the step, its long job too | Always, also when a let-go job is all there is |
| `continue` `{ step, attempt, leaveOut, captions }` | Takes the corrections and goes on | That step waits for the user. For a `dataset-check` it also needs `"goOn": true` or `false`: go on with the dataset as it is, or make it again with the corrections |
| `rerun` `{ step, settings }` | Makes this step and all after it again, in new folders. Corrections of those steps are forgotten | Nothing runs, the workflow is not interrupted, and no `job.json` of these steps has an open job |
| `close` | Stops, then ends the workflow for good. Files stay. Not certain that all has ended: `failed`, as for a stop | Always |
| `close` `{ anyway: true }` | The same, but the workflow becomes `closed` also when it is not certain, and names what may still run. Nothing more is ended than by a plain close | Always. The window offers it only after a plain one that was not certain |
| `rental` `{ how, key, label, instance }` | For one rented machine. `end`: ends it as approved, once more. `delete-anyway`: deletes it with the files that are not on this PC. `dismiss`: the user looked, and a rent without an answer did not happen | The workflow rests, and the machine is named exactly as it was shown |

A request that does not fit is dropped with a line in `events.jsonl`. `step` and `attempt` are there so that a second click on
**Continue** never answers the next question. Corrections add up: a picture left out once stays out.

**Pause** with an open long job takes effect after the step. **Stop** while the workflow waits for the user keeps the question
open, on a failed step with nothing running it stays `failed`, and after the last step it stays `done`. A runner that is started without a request does nothing,
except to finish a stop or close that was saved.

## When the runner ends in the middle

| How | The command |
| --- | --- |
| It ends by itself (the state cannot be saved) | Its stdin closes, it has up to 60 seconds to end neatly |
| It is ended by force, or the PC goes off | Windows ends the command too, at once, since Node ties it to the runner. Half-written files are `.part` files, so the item in hand is made again and nothing else |

In both cases a long job that was started detached goes on and is found again. What a command started *without* naming it in
`job.json` may be left behind after a forced end, and the next runner cannot know it. So the job contract asks every command to
tie its helpers to itself.

## What happens at a step

0. **A command left over from a runner that is gone.** If `command` in the state still runs, it gets 60 seconds to end
   by itself, since its input has closed. Then its tree is ended, as under Stop.
   - Without this it would keep `job.lock` and every Resume would wait for it.
   - **The state alone is no reason to end a program**, since a run folder may come from elsewhere: id, start time and
     program must fit, and its command line must hold this step's request, its result folder and `--watch-stdin`.
   - What the command started is ended only when it hangs from that program, or this runner saw it run. Anything else is
     named as possibly still running, and the step waits until it is gone.
1. **Attempt.** The state is saved, then `jobs/<step>.json` is written from the result folder of `input`, its corrections, and the
   settings. On Resume the same file is used again, so `--out` always belongs to one input and one set of settings.
2. **An open job comes first.** If `job.json` names an open job, steps 3 and 4 are skipped: the job is what uses the
   card, and the command only has to find it again.
   - Without one, and when the last runner was cut off here, a `result.json` that is there already is looked at first:
     that runner may have ended while it checked the result. If it is whole, the step is done.
   - After a stop or a failure the command is always started, and the app decides what is missing.
3. **`check`** with the real folder. 90 seconds at most. Problems: `failed`, with the app's sentences.
4. **GPU.** `needs.vramMb` against the free memory of the card with that UUID, every 30 seconds, for as long as it takes. A
   card that is gone or too small for it is `failed`, already at the start. If `nvidia-smi` gives no answer, the step waits. Free disk space is checked too.
5. **`run`.** `STOP` is removed, the command starts, its lines move the progress. Its **stdin is a pipe that the runner holds
   open and never writes to**: its end is how the command learns that the runner is gone. (`runCommand` in `process.ts` gives no
   stdin and cannot be used.) `ELECTRON_RUN_AS_NODE` is taken out of its environment.
6. **The end** is read as the contract says. `done` counts only when `result.json` is valid, every file has its SHA-256 and lies
   inside `--out` (links followed) and every finished item of the input is accounted for. Every kind but `rental-end` also needs
   at least one item that is done. `done` and 3 count only when `job.json` names no open job: after `done` the step fails, after a 3
   the rest is stopped as for a Stop.
7. **After a GPU step** the memory should be back. If not, a warning says by how much.

| The command ended | Then |
| --- | --- |
| `busy`, with `retry` | `waiting-for-app`, tried again every 30 seconds |
| Any other error | `failed`. **Resume** tries again |
| Crashed | What it left running is ended, **but never the programs named in `job.json`** (see Ending a tree). Then it is started once more by itself, which finds finished items and an open job again. Crashed again within 30 minutes: `failed` |
| 3, not asked by the runner | `stopped` (someone stopped it in the app) |
| `dataset-check` says `look` | `waiting-for-you`, with the reasons |
| `dataset-check` says `stop` | `failed`, with the reasons. The user may still correct and go on from there |

At `start` every job step is checked first, with `"later"` for pictures that do not exist yet, and the disk space of all steps is
added up. Any problem: `failed` at that step, and nothing has run.

## Stop

1. `wanted` is saved, then `STOP` is written into `--out`.
2. Wait 60 seconds, 10 minutes with an open job, or 30 minutes when the step has a rented machine (its files are fetched and compared first).
3. Still there: its process tree is ended, without the programs named in `job.json`.
4. The command is started once more with `STOP` in place, as the contract says: it starts nothing, ends its long job if there is
   one, and ends with 3. It gets the same time again.
5. Not ended with 3: `failed`, "could not be stopped for certain", with what may still run. Never shown as stopped.

**What may still run** is also saved as data on the step, for the window (from launcher 1.53.0 on): `unsure: { after,
at, programs }`.

`after` is `close` when a close was asked, else `stop`; `at` is when it was found; `programs` lists each program that
may still run (at most 100): `pid`, `program` (its file name), `startedAt` when known, and `longJob`, true for a program
named in `job.json`.

The sentence in `error` stays as it was.

`unsure` is removed when a later stop, close, resume or rerun of the step ends for certain, or begins the step again:
only once the earlier try is known to have ended (its leftover command ended, and no long job of it is open) or its long
job was taken up again.

A resume that cannot even start the app leaves it as it is. `state.json` files without it are read as before; one with a
damaged `unsure` is refused like any other damaged state.

A stop that finds no running command but an open job starts at 4. When neither is left the step is stopped, and no app is started. `check` is ended at once: it changes nothing.

**Ending a tree** (Stop, crash and leftover alike). The programs named in `job.json` are spared, with everything they
started and every program **between** them and the command. They belong to the long job, and another run of the user may
use them too.

The ones between count because the `python.exe` of a Python environment is only a starter: ending it ends the real
Python behind it (tried on 2026-12-20; programs that Python had started lived on, so they must be ended one by one).

A `job.json` that is there but cannot be read: nothing is ended, "not for certain".

All processes are listed with parent, start time and program. A child counts only when it started after its
parent, since Windows hands process ids out again. Each is ended by id, start time and program together
(`actOnProcesses`), and the list is read again until none is left. If it cannot be read, nothing is ended and the stop is
"not for certain".

## Rented machines

Steps of the kinds `caption`, `train` and `lora-test` may have `"place": "vast"`; any other is refused. `caption` and
`train` rent a machine of their own each, one after the other; `lora-test` may use the training's. **The runner never
rents, stops or deletes a machine itself.**

The app's command rents for its step, and the runner starts the same app once more as `rental-end` to end it. The
runner's own client for vast.ai (`vastList.ts`) knows `GET` and two addresses: the list of the machines, and one
machine.

A test of the built program holds it to that.

### The limit

- The user types **one limit for the whole workflow**. `Flow.create` checks it together with the numbers of every rental
  and writes both to `approval.json` (`rent: { limit, rentals }`), and a copy to `<userData>/flow/approvals/<run
  id>.json`.
  - Before every start that may rent, the runner compares the two with each other and with `workflow.json`. One missing,
    or any difference: nothing is rented. The run folder may come from elsewhere; the copy cannot.
  - The request file of the step is compared too, right before the start: it must be what `workflow.json` and the state
    give now, in everything but `mostCost`.
- The limit must be at least the **sum** of the most that every machine of the workflow can cost (`worstOfAll`), so that captions
  are not paid for and the training then finds no money left. That is asked once, when the limit is typed. The comparison before a start
  asks for each machine alone, as before, so workflows that an older launcher approved stay approved.
- `where.rental` of `caption` also names the `model` its machine downloads, `{ name, value }` as the Captioner's `options` gave
  it. It is part of what is approved and compared. What the value means is the Captioner's business: the launcher only refuses one
  that names a file of this PC and did not come from the app.
- The most a machine can cost is **price x (hours + 30 minutes) + `mostTraffic`**. Before there is an offer the price is the
  highest that was approved; after that the numbers of the rental count, with the highest price that was ever told. vast.ai's
  price per hour has the disk in it. What a *stopped* machine costs for its disk is shown per day and is not part of the limit.
- `mostCost` is the limit, less what was spent and what is committed, over **every** rental of the workflow, deleted
  ones too.
  - Nothing is kept back for a later step that rents: a caption step that rents a second machine, after a Resume or in
    place of one that was too slow, may use money the training was meant to have, and the training is then refused with
    `over-limit`.
  - The limit itself is never passed. (Keeping it back would refuse a plain stop and resume whenever the limit is
    exactly the sum that was asked for.)
  - It is worked out before every start of the command, also after a crash, and written into its request: the one number
    there that changes. In `workflow.json` it is 0. What is not known never counts as 0: then nothing is rented.
- What was counted as spent for a machine never becomes less (`last` in its note). When the clock was set back by more than 5
  minutes, or the times of a machine contradict each other, it counts with the most it can cost.
- `spend.jsonl` that is **not there**, **empty** and **unreadable** are three things. One that is larger than 32 MiB or has a
  line that cannot be read is unreadable: the cost is not known, and nothing is rented. Only a last line that was cut off is no
  damage; the next runner writes `{"cut":true}` behind it. One that is not there counts the same when `state.json` is lost too
  and the folder shows that something was rented.
- The limit is in no draft made from an earlier workflow.

### Which machines there are

At every start, after every command and at every `rental` line the runner reads **every** `steps/*/job.json` and
`ends/*/job.json`, old attempts too, and joins them with `rentals` in the state and with `spend.jsonl`. So a machine is
forgotten only when all three are gone. Of the notes in the state and in `spend.jsonl` the newer one counts for each start
key, with the higher price of both; of two equally new ones the state's, which alone has the list of missing files. Then, for each start key:

1. `deleted` or `none` in any file is final.
2. Else the file written last counts. Of two written at the same moment, the one that leaves something to end.
3. A machine is **open** until it is `stopped`, `deleted` or `none`.

A `job.json` that cannot be read settles nothing (`unread`), and neither does `steps`, `ends` or `jobs` when that folder is there
and cannot be listed: nothing is rented, and the workflow becomes `failed` and says so.
A step's job counts as over when all its rentals are settled, also when its own `job.json` could not learn of that.

Only the app that rented a machine can end it. That is the app of the step that rented it. When that step is not known (its notes
are all that is left), the start of the label says it: `rulz-cap-` is the Captioner, `rulz-trainer-` the Trainer (`appOfLabel`).
Any other label goes to the app that rents, when the workflow has only one such app; else nobody is asked, the machine
stays open and the error says why. Machines of two apps are never in one `rental-end`.

### When a machine is ended

| When | What |
| --- | --- |
| Before the workflow comes to rest in any way: done, failed, stopped, paused, closed | Every open machine, as approved: `then` of the step that uses it last. One that is stopped and was approved to be deleted is asked for once more; the app does not delete a stopped machine, since it cannot compare its files, so it stays until the user says `delete-anyway` |
| Before a step begins | Every open machine that does not belong to this step, also one that this very step handed over after a Stop. So there is never a second one |
| At the start of the launcher, 10 seconds in, then every half hour | See below |

- The machine of the captions is never held: it is ended before a review of the captions waits for the user, and before the training
  rents its own. A stopped one, with captions that are only on it, does not keep Resume from going on: the Captioner writes those again.
- A machine that is **held** goes only to the very next step, the test, which gets its start key in `use`. A pause waits until
  that test is done. The first check of the test has `"later"` there. A Stop or Close between the training and the test ends the
  machine while it still runs, so it can be deleted as approved.
- It is held for the test only once the training is **done**. After a Stop a `train` with `hold` hands its machine over
  running (`held`, job `ended`, exit 3), so that its files can be compared and it can be deleted.
  - That one is held for nobody: the runner ends it with one `rental-end` before the workflow rests.
  - When the runner was cut off right after that 3, the next one ends it before a Resume or anything else begins, or the
    launcher has it ended when it starts.
  - The training itself keeps a held machine only when a runner was cut off before it could save that the training is
    done: then its `result.json` is there, or no `STOP` is.
- After a Stop a `train` or `lora-test` that was approved with `delete` proves its files and deletes the machine itself, before its 3.
  Then no `rental-end` is started. When it could only stop the machine, one is started, which names the missing files.
- One `rental-end` gets at most 20 machines; more of them are ended one group after the other.
- What a `rental-end` cannot do is tried once more as a plain `stop`. `busy` with `retry` is tried every 30 seconds, for 30
  minutes. One that prints nothing for 30 minutes, or takes 3 hours, is stopped and then ended like any other command.
- `after` is saved first, so a runner that is cut off here goes on here. The next one first makes sure that the old
  `rental-end` is over (`end`), then starts another. One that was started but whose process id was not saved yet is found by its
  command line (the request file, the result folder, `--watch-stdin`) and by its `job.json`.
- If a machine is still open after that, the workflow is `failed` whatever it did before, and `rentalError` names the machine
  and its price per day. **Close anyway** closes it all the same. Resume tries again first.
- `rerun` is refused while this step or a later one has an open machine. A test that used the training's machine cannot be made
  again alone, since that machine is gone: the training is made again.
- No other workflow with a step on vast.ai starts while one still has an open machine, closed ones too, or may have one: also
  when its `workflow.json` cannot be read and `spend.jsonl` or `ends/` speak of a machine. The refusal names the machine and the
  way out: end it on the Rentals page, then move that folder somewhere else or delete it.
- `delete-anyway` and `dismiss` are only ever started for a `rental` request.

### The last look

`look` is taken away as soon as a command that may rent is started, so "nothing left" never stands beside a new machine.

After the last end the runner asks vast.ai for its list and saves in `look` when it was, what is left of this workflow,
and whether that is `sure`.

It is sure only when the list was whole and each machine is in it or known to be gone, and when its status tells whether
it bills: `exited`, `stopped`, `offline` and `inactive` that is not meant to run cost only the disk, `running` or on its
way to it costs the full price, and anything else is unknown (`billing: null`).

"No rentals of this workflow are left" is said only then.

A machine that vanished without this workflow counts as deleted only when two whole lists at least 60 seconds apart are
without it, vast.ai answers 404 for it (or 200 with `instances` null or empty), and this very key saw it before
(`<userData>/flow/vast-seen.json`, which holds a salted hash of the key).

Without that it may be another account's key.

The key is read as the launcher reads it, only by a runner with `--rent`. It is in no log, event or file of the run, and an
error of vast.ai is never quoted.

### What the window shows

The Workflows window works nothing out itself: `money` of a run (`flowMoney.ts`) has every amount, and the most a new workflow can
cost is `worstOfAll`, the sum over what may be rented. An amount is shown rounded **up** to a cent, so typing what is shown is always enough.

- **Set up.** Captioning and the training each choose between this PC and vast.ai, with their own box of what may be
  rented. The test runs where the training does: the training is `hold`, the test `{ use: 'step:train', then: 'delete'
  }`.
  - The captions are `delete`, and their card also has the model.
  - Its list is `model` in the same answer of `options` that has the prompts, so the Captioner is asked once. vast.ai is
    greyed out, with the reason, where `Facts.noRent` is set (not the installed launcher), when the command of that
    step's app has no `rental-end`, and for captions when the Captioner lists no model.
- **Approve.** Each machine with its step, its numbers and what leaves this PC for it, then the most they can cost together. The field for the limit starts empty and lives only in that box: it is in no draft and never suggested. Approve and start
  works once `approveRent` takes the amount.
- **Which step a machine is for:** with two steps that rent, the page goes by the step of the machine it speaks of, else by the next step that
  rents (`rentedNow`), and says "for captioning" or "for the training". Between the two, "Another machine is rented when step 7
  starts" stands beside what is known to be left.
- **While it runs:** the search and for how long at most it lasts (when this search began is in no file), the machine, its price, what
  was spent at most, and when its own timer ends it. `timerEndsAt` is null until that timer is known to run; until then the page
  says to keep this PC on. While machines are being ended it names those of `state.end.keys`, and beside them any other that is left.
- **Afterwards:** "No rentals left" only with `look.sure` and nothing in `look.left`. When `known` is false the sum says "At least". A
  price that is null is "not known", never $0. `endedAt` of a machine is when it was first known to be stopped **or** gone. A time of
  the deletion is only shown from `deletedAt`, which is null unless both are known to be the same moment.
- **More than one machine left:** the line gives what they cost together, each panel its own cost, those nobody knows of first, then
  the newest.
- **Files and list differ:** a machine that is stopped by the files and costs its full price in vast.ai's last look is shown as not
  ended, with the price vast.ai gives. A look from before it was stopped does not count.
- **A settled machine:** a step keeps its error until it is begun anew. When its machine is deleted or was never there, the page says
  that instead; the old sentence stays in What happened.
- **Every step done, the machine not ended:** the workflow is `failed` with `after: 'done'`. Its result can be opened all the same,
  and `RunRow.allDone` lets the list say so.
- **Questions** are sent back with their own values, once: a question stays locked until `handled` of the run changes. Delete anyway and
  It is not there ask first in a box that names the machine. A stopped machine is only ever started by the user: one of the training in the Trainer, one of the
  captions on vast.ai's own Instances page, since the Captioner has no page for it (`trainerMachine`).
- **Lists.** `RunRow.machine` says what a run still has to do with a machine: `ending`, `left`, `unclear`, `unread`,
  `none-found` or `closed-left`. All but the first and the last put it under "Waiting for you".
  - `closed-left` is a quiet word on a run that was closed anyway while vast.ai still listed a machine.
  - A plain Close can end that way too, with a machine that was deleted and is still listed as stopped: nobody was told
    of that one, so it is `left` for a day, then `closed-left` (nothing looks at vast.ai for a closed run any more).
- A run whose state is lost (`RunView.lost`) shows as failed, and only Stop and Close are offered.
- `flow:open-rentals` shows the Rentals page in the launcher's own window. It takes no argument.

### When the PC was off

A machine ends itself by its own timer. When the launcher starts it looks through all run folders, tells the user of
each machine that is left, by name and price per day, and starts a runner with `--ends-only`. That one never rents.

It carries out a stop or a close; what the user asks while it works is done after it. Any other request that was there
before it began is dropped, with a line in the log of the run.

While it works, a Resume must still be allowed as if no runner were there (`endsOnly` in what the pipe says).

What could not be ended is tried again every half hour until it is ended, and the user is told that ending it failed. When
vast.ai could not be reached the next try comes after 2 minutes, then after twice as long each time. A workflow that was resumed
and cut off again is looked after again.

| The workflow | Then |
| --- | --- |
| At rest, or cut off while it ended its machines | They are ended |
| Interrupted, the machine works for its step | Only told: Resume, Stop or Close decide |
| Interrupted, the machine is held and the test has not begun, or a stopped training handed it over | Ended, since it costs money for nobody |
| `state.json` damaged, newer, or gone although the workflow was begun | Ended by what the other files say, also by Stop, Close or any other request. The state is not written |
| `state.json` gone, and nothing says what was rented | Only told: look at the Rentals page |
| `workflow.json` damaged | Only told, from `spend.jsonl` |

Only the installed launcher on its normal profile gives `--rent`, never a copy for development or tests.

## Keeping the PC awake

While a workflow's status is `checking` or `working`, the runner keeps Windows from going to sleep **by itself**. Closing the
lid, the sleep button or Sleep in the Start menu still put the PC to sleep, and the screen may still turn off. It is one
setting of the Workflows window, **Keep this PC awake**, on by default, saved as `keepAwake` in
`<userData>/flow/settings.json`. The runner reads the file again at every change of the status, so a change applies from the
next one.

- The runner starts a hidden `powershell.exe -NoProfile -NonInteractive` (no console window, working folder
  `<userData>/flow`) that calls `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` and then waits on its input.
  When the input ends it takes the request back and ends.
- The runner lets go at every other status and when it ends, by closing that input. Since the runner holds the input, the
  request also ends with the runner however that ends. A helper still there 5 seconds later is ended by id, start time and
  program together, as any other program; never by its id alone.
- A helper that cannot be started is one line in `runner.log`, never a failed run. One that ended by itself is started again
  at the next change of the status.

## The launcher

- Closing or quitting the launcher does not touch the runner.
- While a runner is alive the launcher does not update itself, and does not update, repair, change the version of or remove an
  app the workflow uses. The reason names the workflow. The other way round, no runner is started while one of its apps is
  being changed.
- **One workflow at a time.** The launcher keeps the list of run folders in `<userData>/flow/runs.json`. It starts no workflow
  while another one is alive or interrupted, and names it: resume, stop or close that one first. So a Stop always finds the
  runner free.
- A request counts as taken only when the runner that answers works on that very folder. Otherwise it is removed again, and the
  user is told why.
- A setup program run by hand stops the runner, since it is the same program. The run then shows as interrupted.
- **Clean up, the restore and undo of settings, and Stop** (from launcher 1.53.0 on) leave alone an app that a running
  workflow uses, and name the workflow.
  - Clean up asks right before each folder it moves (the pip cache is no app's); the restore and its undo ask for each
    app, whatever the owner said about closing it; Stop asks before it ends anything.
  - An app also counts as used while the Workflows window asks it for its saved choices (`options`), and while a program
    listed in `unsure` of one of the last 20 runs is still there (the same process id, start time and file name; never
    the id alone; when the programs cannot be listed, the app counts as used).
  - The other way round, no workflow starts or goes on while Clean up, a restore or a Stop of one of its apps is at
    work.
  - A stop or close still can, when it goes to the runner already at work on that workflow; one that would have to start
    a runner waits like anything else.
- **Notices.** While the launcher runs (normally in the tray), a Windows notification says when a workflow waits for the user,
  is done or failed: once for each such change. A click opens the Workflows window. Nothing that was so before the launcher
  started is announced.

## Not yet

- **An app without `rental-end`.** Until the `rulz-jobs.json` of the Trainer or the Captioner names that kind, a step of that app on vast.ai is refused
  with "Update RulZ AI Trainer first." or the same for the Captioner.

## Tests

`tests/flow/`: a pretend job command (a small Node script) that succeeds, fails, hangs, crashes, prints rubbish, ignores
`STOP`, leaves a child running, or starts a long job that outlives it.

It watches its stdin as the contract says, else these tests would not test the runner's end.

The engine is ended at every save and every start of a command, then started again, also while it checks a result: no
finished item is made twice, no second long job starts, and the run ends the same.

A command that crashes with an open job leaves that job running. The process and lock tests use real processes on
Windows.

For rented machines there is a pretend vast.ai (`tests/flow/vast.ts`) and a pretend app that rents there; no test can
reach a network.

The runner is ended at every save, start, request to vast.ai and pause, with its command ending or living on, and
carried on by the next runner or by one with `--ends-only` first, also when that one cannot end a machine or reach
vast.ai, or `state.json` is gone: no machine is forgotten, and there are never two at once.

The same is done for a workflow that rents for its captions and again for its training (`vastTwice.test.ts`).
