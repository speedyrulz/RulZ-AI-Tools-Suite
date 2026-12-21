# The workflow runner

How stage 1 of `workflow-pilot-plan.md` works: a program without a window that runs the steps of one workflow, one after
the other. It speaks `job-contract.md` with the apps and files with the window. For whoever builds on it: the window
(stage 3), the apps' commands (stage 2) and the rentals (stage 5).

```
launcher (src/main/flow.ts)  --writes requests/, starts-->  runner (src/runner/)  --starts-->  job commands of the apps
                             <--reads state.json ---------
```

| Part | Holds |
| --- | --- |
| `src/shared/flow/contract.ts` | The job contract as checks, used by the runner and by the contract's tests |
| `src/shared/flow/run.ts` | The files of a run folder: types, checks, and the pure rules (what comes next, what a request may do, what to show) |
| `src/runner/` | The runner: `main.ts` (start, lock), `service.ts` (lock, load, end), `engine.ts` (the steps), `command.ts` (one job command), `processes.ts`, `result.ts`, `gpu.ts`, `files.ts` |
| `src/main/flow.ts` | The launcher's side: make a run folder, write a request, start the runner, ask whether one is alive |

The runner is built as its own file, `out/main/runner.js`, and imports nothing from Electron. The launcher starts it
detached with its own program and `ELECTRON_RUN_AS_NODE=1`:
`<launcher.exe> runner.js --data <userData> --folder <run folder>`. Tried on 2026-12-20: the installed program runs a file that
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
| `approval.json` | launcher, once | When it was approved, and the version of each app |
| `requests/<ms>-<8 hex>.json` | launcher | What the user asked. The runner deletes it when it is carried out |
| `state.json` | runner | Where the run is. The truth |
| `events.jsonl` | runner | What happened, one plain sentence per line, for the run page |
| `jobs/<step>.json` | runner | The request a step was started with. Written once for each `--out` folder |
| `logs/<step>.log` | runner | What the command printed, the newest 20 MB |
| `steps/<step>/` | the app's command | `--out`. The runner adds and removes only `STOP` |
| `runner.log` | runner | Its own errors |

`<step>` is the step's id, with `-2`, `-3` for a later attempt. JSON files are written to a temporary file, flushed to the
disk and renamed, with a few repeats when another program has the file open. If `state.json` cannot be saved for a minute (disk
full, drive gone) the runner ends: short work then ends by itself and a long job is let go, as the contract says. A damaged
or newer `state.json` is never replaced; the runner says so and ends.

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

0. **A command left over from a runner that is gone.** If `command` in the state still runs, it gets 60 seconds to end by itself,
   since its input has closed. Then its tree is ended, as under Stop. Without this it would keep `job.lock` and every Resume
   would wait for it. **The state alone is no reason to end a program**, since a run folder may come from elsewhere: id, start
   time and program must fit, and its command line must hold this step's request, its result folder and `--watch-stdin`. What the command started is
   ended only when it hangs from that program, or this runner saw it run. Anything else is named as possibly still running, and
   the step waits until it is gone.
1. **Attempt.** The state is saved, then `jobs/<step>.json` is written from the result folder of `input`, its corrections, and the
   settings. On Resume the same file is used again, so `--out` always belongs to one input and one set of settings.
2. **An open job comes first.** If `job.json` names an open job, steps 3 and 4 are skipped: the job is what uses the card, and
   the command only has to find it again. Without one, and when the last runner was cut off here, a `result.json`
   that is there already is looked at first: that runner may have ended while it checked the result. If it is whole, the step is
   done. After a stop or a failure the command is always started, and the app decides what is missing.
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
2. Wait 60 seconds, or 10 minutes with an open job.
3. Still there: its process tree is ended, without the programs named in `job.json`.
4. The command is started once more with `STOP` in place, as the contract says: it starts nothing, ends its long job if there is
   one, and ends with 3. It gets the same time again.
5. Not ended with 3: `failed`, "could not be stopped for certain", with what may still run. Never shown as stopped.

**What may still run** is also saved as data on the step, for the window (from launcher 1.53.0 on):
`unsure: { after, at, programs }`. `after` is `close` when a close was asked, else `stop`; `at` is when it was found;
`programs` lists each program that may still run (at most 100): `pid`, `program` (its file name), `startedAt` when known, and
`longJob`, true for a program named in `job.json`. The sentence in `error` stays as it was. `unsure` is removed when a later
stop, close, resume or rerun of the step ends for certain, or begins the step again: only once the earlier try is known to have
ended (its leftover command ended, and no long job of it is open) or its long job was taken up again. A resume that cannot even
start the app leaves it as it is. `state.json` files without it are read as
before; one with a damaged `unsure` is refused like any other damaged state.

A stop that finds no running command but an open job starts at 4. When neither is left the step is stopped, and no app is started. `check` is ended at once: it changes nothing.

**Ending a tree** (Stop, crash and leftover alike). The programs named in `job.json` are spared, with everything they started and
every program **between** them and the command. They belong to the long job, and another run of the user may use them too. The
ones between count because the `python.exe` of a Python environment is only a starter: ending it ends the real Python behind
it (tried on 2026-12-20; programs that Python had started lived on, so they must be ended one by one). A `job.json` that is
there but cannot be read: nothing is ended, "not for certain".

All processes are listed with parent, start time and program. A child counts only when it started after its
parent, since Windows hands process ids out again. Each is ended by id, start time and program together
(`actOnProcesses`), and the list is read again until none is left. If it cannot be read, nothing is ended and the stop is
"not for certain".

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
  workflow uses, and name the workflow. Clean up asks right before each folder it moves (the pip cache is no app's); the
  restore and its undo ask for each app, whatever the owner said about closing it; Stop asks before it ends anything. An app
  also counts as used while the Workflows window asks it for its saved choices (`options`), and while a program listed in
  `unsure` of one of the last 20 runs is still there (the same process id, start time and file name; never the id alone; when
  the programs cannot be listed, the app counts as used). The other way round, no workflow starts or goes on while Clean up,
  a restore or a Stop of one of its apps is at work. A stop or close still can, when it goes to the runner already at work on
  that workflow; one that would have to start a runner waits like anything else.
- **Notices.** While the launcher runs (normally in the tray), a Windows notification says when a workflow waits for the user,
  is done or failed: once for each such change. A click opens the Workflows window. Nothing that was so before the launcher
  started is announced.

## Not in stage 1

- **vast.ai.** A step with `"place": "vast"` is refused at the start. `rental-end`, the spending limit and `spend.jsonl` are
  stage 5. A test makes sure that nothing in `src/runner/` can rent, stop or delete a machine.

## Tests

`tests/flow/`: a pretend job command (a small Node script) that succeeds, fails, hangs, crashes, prints rubbish, ignores `STOP`,
leaves a child running, or starts a long job that outlives it. It watches its stdin as the contract says, else these tests would
not test the runner's end. The engine is ended at every save and every start of a command,
then started again, also while it checks a result: no finished item is made twice, no second long job starts, and the run ends the same. A command that crashes with an open job leaves that job running. The process and
lock tests use real processes on Windows.
