# SaladCloud as a second cloud for RulZ AI Trainer (plan)

Status: **phases 0, 1 and 2 are done; phase 3 (groups and sends) is being built: parts 1 and 2, the money
layer and the sends, are there.** The image and the connection passed their test
on a real machine on 2026-12-30 ("Phase 2 on a real machine"). Nothing of it can be chosen in the app. The phase 0 trial
showed that **a container that exits is started again, so it cannot end its
own billing**, but that **SaladCloud's own schedule can end it with the PC off**. The owner said go on 2026-12-26
(Owner decisions, 5). (See "Phase 0 answers so far" and [`saladcloud-handoff.md`](saladcloud-handoff.md)). Facts about
SaladCloud come from its docs and API spec
(docs.salad.com) read on 2026-12-24, unless they are marked as answers of the trial.

## Goal

From the PC's WebUI: pick a SaladCloud GPU, see its price, send a run there, watch it in the Fleet, get the results
back, and have the billing end by itself. A run whose machine disappears continues on the next one.

Out of scope for the first release: Test LoRAs on SaladCloud, remote render, the instance's own WebUI in the browser,
Salad's job queues and Kelpie, more than one replica per group, RulZ Music Trainer.

## Why it is not "vast.ai with another URL"

| | vast.ai (today) | SaladCloud | What it means here |
| --- | --- | --- | --- |
| What you rent | One machine, from an offer | A container group: image + GPU class + priority; Salad picks the node | No offers, machine lists or bids. The Rent page needs its own form |
| Losing the machine | Rare on demand | Normal, without warning, at every priority; a replacement starts by itself | Recovery is part of version 1, not an extra |
| Disk | Stays through a stop | Up to 250 GB; survives a restart, empty on a replacement node | "Stop keeps the files" is false. Money rule 6 must change |
| RAM | Depends on the offer | At most 60 GB (API field text; each GPU class also gives its own `max_ram`) | Check the memory plan for block swap and offload |
| Start | Stock image + `provision.sh` | Image download is not billed, everything after it is | Use a prebuilt image (limit 35 GB compressed) |
| ssh | Normal | One-off commands always exit 1, and stderr is mixed into stdout | Breaks nearly all our remote code. See "Connection" |
| ssh key | Added through the API | One key per user, saved in the Portal; no endpoint in the API spec; Ed25519 or RSA only | The app can only show the key and explain |
| Stop from inside | `CONTAINER_API_KEY`, for that instance | Nothing equivalent found | The boot timer and watchdog need another way to end billing |
| Credit | In the API | Not in the API spec | Show own cost estimate and a Portal link |
| Ids | Whole numbers | Group name and UUIDs | See Design 1 |

## Design

### 1. Provider seam
**Each provider gets its own home folder with its own Fleet and SendManager** (phase 3), next to today's, which stays
vast.ai's. A provider's list error, stop records and queue are then its own: a SaladCloud list that cannot be read must
never make a vast.ai machine look gone, and an unpinned vast.ai run must never go to a SaladCloud node.

- **vast.ai ids stay whole numbers** in memory and on disk. SaladCloud's are text, `salad:<group name>`. (The first plan
  turned all ids into text. About 60 bare comparisons in the stop and destroy code would then fail without an error:
  `12345 == "12345"` is false, and a machine that is not found counts as stopped.)
- Fleet and SendManager ask their `ids` object (`rulz_ids.py`, phase 1) to parse, sort and name folders. vast.ai's does
  exactly what `int()` and `str()` did. A manager refuses the other provider's ids.
- Older app versions never meet a SaladCloud id: it is in no file that they read.
- `scripts/vast/rulz_salad_market.py` (standard library only, fake opener in tests) takes the place of the market object that
  Fleet and SendManager get in their constructors. They use about 17 of its methods, not the seven of the first plan.
- What differs is asked as a property (`disk_survives_stop`, `can_move`, `has_offers`, `has_portal`), never by provider
  name. This comes in phase 3, with the first provider that answers differently, together with rule 6.

Left for phase 3: names built with `str(id)` in `jobs_vast_test.py` (a colon cannot be in a Windows file name); plain
`sorted()` over ids in `rulz_send.py`; the `--instance` options of the tools other than `rulz_remote.py`, which take only
numbers.
To settle in phase 3: the page has to merge two Fleets and run two loops; the shared downloads folder and its move; ids in
`job.json` (a whole number today), the ledger and the render helper's files.

### 2. One group = one Fleet instance, with allocations
A group always has one replica. The Fleet's instance is the group; the node under it is an *allocation* (Salad's
instance id + machine id). When the allocation changes, the disk is gone: drop the saved ssh route, mark its runs lost
and start recovery. A restart on the same allocation is an ordinary reboot.

### 3. Connection
Preferred: run a real sshd over Salad's ssh, using it only as a pipe:

    ssh -o ProxyCommand="ssh -p PORT root@HOST -- /usr/sbin/sshd -i" root@<group>

Exit codes, separate stderr, tar streams and resumable uploads then work as on vast.ai, and only `ssh_command()` in
`rulz_remote.py` changes. The PC's public key goes into the container as an environment variable. The outer host key is
checked against `ssh_host_key_fingerprint` from the API. This only works if Salad's channel passes bytes unchanged,
which Phase 0 tests. Fallback, in order: a wrapper that frames stdout, stderr and the exit code (touches every direct
`Popen`: tar pull, tar push, file pieces); Tailscale (needs an account and a key on the node).

### 4. Image
`Dockerfile.salad`: CUDA 12.8 PyTorch base, `/venv/main`, `/workspace/RulzTrainer`, supervisor and sshd, so the agent
finds what it expects. The WebUI has to run, because its queue thread starts the runs; it listens on localhost only and
no Container Gateway is opened. No models, keys or datasets in the image. CI builds it on each trainer release and
tags it with the version; groups use that exact tag. At boot it checks driver, CUDA and free disk and reports what does not
fit. It does not ask for another node by itself (metadata service `reallocate`), as the first plan had it: every try bills,
a limit on tries cannot be kept on a disk that goes with the node, and SaladCloud warns against containers that reject node
after node. The PC decides (phase 3).

### 5. Creating a group and money
- Create with `autostart_policy: false` and a unique name `rulz-trainer-<8 hex>`, read it back, then start. Creating
  does not bill, and Salad refuses a name used before, so a lost answer is settled by reading that name. This is safer
  than a vast.ai rent. The intent is still written and fsynced first.
- Create, start, raising the priority and delete happen only from a click that shows the price. Recovery never creates
  a group; it uses the replacement Salad starts in the group the user already paid for, and the dialog says so.
- The price is read again from `gpu-classes` right before the start; any rise is refused. With several GPU classes the
  dialog shows the highest price.
- **New rule 6 for a disk that does not survive a stop:** never stop until the final files are on the PC and verified
  (size and checksum). If downloads keep failing: alert, keep retrying, and stop only at the limit the user set.
- Each send has a spending limit (hours or dollars). The app counts running time x price. The dialog also advises
  turning off Salad's auto-recharge, which makes the prepaid credit the hard limit.
- The Salad API key stays on the PC. It never goes into a container: it controls the whole organization.

### 6. Recovery
Most parts exist: the Fleet downloads resume states during a run (`pull_states`), and `continue_run(local_state=...)`
starts from one on an instance that does not have the job. Missing: `auto_continue` only handles the same disk coming
back, and nothing sends the datasets and models again. New flow after an allocation change:

    wait for the new node -> reach -> setup -> files -> datasets -> check -> upload newest state -> continue

- `states_mode` is "during" for Salad. The save interval is suggested from state size and measured upload speed.
- Count moves per run. After the limit (default 5), or with no progress between two moves, stop and tell the user.
- Races and full fine-tunes cannot be continued today: warn that they start over, and default them to High priority.
- Files from this PC would go up again on every move, so model files prefer the Hugging Face bucket route.
- Version 1 needs the PC on for recovery. Phase 5 removes that.

### 7. UI
Follow the RulZ AI Tools design guide. GPUs page: a vast.ai | SaladCloud switch. Salad's form has GPU classes (VRAM,
availability), priority with price, country, RAM, disk and spending limit. Settings: API key, organization, project, and
the ssh key with a copy button and Portal steps. The send dialog says plainly: the machine may change, the disk is not
kept, and data goes to a computer owned by someone else. Fleet rows show the provider, state (allocating, downloading
with percent, running) and number of moves.

## Phases

| Phase | Work | Done when |
| --- | --- | --- |
| **0. Trial** | Small script and a cheap GPU, on the owner's account, after an explicit yes | Every question below has an answer; go or no-go |
| **1. Seam** | An `ids` object per manager; vast.ai behaviour unchanged | All existing tests pass unedited; written files are the same byte for byte; no visible change |
| **2. Image and connection** | `Dockerfile.salad`, CI build, ssh route, agent on Salad | Snapshot, upload, start, log and pull work on a group started by hand |
| **3. Groups and sends** | `rulz_salad_market.py`, routes, UI, new money rules, spending limit, boot timer | A short run goes from click to files on the PC to stopped |
| **4. Recovery** | Allocation tracking, resend, continue | A forced `reallocate` mid-run ends in a finished run, from the last state |
| **5. Later** | States to a Hugging Face bucket from the instance, so recovery works with the PC off; Test LoRAs | - |

Phase 1 ships alone. Phases 2 to 4 ship as **one** user-facing release: without recovery, runs would simply be lost.

### Phase 0 questions
1. Does ssh pass 8-bit data both ways and end stdin properly? Does the nested sshd work, also from Windows' OpenSSH?
2. When the container exits with `restart_policy: never`, does billing end, or does Salad start it again? **This decides
   whether the boot timer can work.** If nothing inside can end billing, a PC that is off means billing continues until
   the credit runs out; then the owner decides if that is acceptable.
3. Does one CUDA 12.8 image run on RTX 30, 40 and 50 cards? Salad's FAQ says no (dated April 2025); ours does on
   vast.ai with driver 570 or newer.
4. Real download and upload speed on a few nodes, and time from start to running with our image.
5. Real `/dev/shm`, RAM and disk; whether pinned memory, torch.compile and block swap behave normally.
6. Does a stopped group's disk come back? (Assumed: no.)

`scripts/salad_trial.py` asks these (`check` only reads; `run` shows the cost and creates nothing without `--spend`).
Question 3 needs one run per card generation. It uses a stock PyTorch image, so the start time of our own image and
block swap stay open until phase 2. The billing after an exit has to be read from the Portal's usage page.

### Phase 0 answers so far
From the trials of 2026-12-26 (UTC): RTX 3090, community, high priority, $0.20 per hour, from a Windows PC. Two nodes were
measured, so speeds are examples. Still open: question 3 for RTX 40 and 50, and the Portal's usage.
- **An exit does not end the billing (question 2).** With `restart_policy: never` the group stayed `running`, and within
  41 seconds of the exit a new instance was being created on the same machine. The trial stopped the group then, so the
  new instance was not seen running (billed). The boot timer of vast.ai cannot work here by exiting.
- **SaladCloud's schedule does end it.** (RTX 3060, small image, one run.) A planned end (`scaling-actions`, 0 replicas)
  was moved 8 minutes later while the group ran. Nothing happened at the old time; the machine was gone 3 seconds after the
  new one, and none came back in 10 minutes. The two changes showed no sign of a restart (same instance and `update_time`).
- **For the app:** `PATCH` with the hyphenated names (`scheduled-scaling-enabled`, `scaling-actions`) and read it back. Cron
  in UTC with day and month. The group keeps the status `running` with 0 replicas: look at `replicas` and the instances.
- **Start with a small image:** 24 seconds to running. The long waits above are the image download.
- **Restart: the disk stays**, on the same instance and machine (question 6: only a stop loses it).
- **Slow starts are common:** in the last trial 3 of 5 starts were still downloading the image after 23 to 25
  minutes; the other two were ready in 5 and 8. Downloading is not billed, but a send must give up and try another node.
- **Connection: works.** The nested sshd kept exit codes, separate stderr, 8-bit data both ways and the end of stdin,
  with Windows' OpenSSH. The host key equals the API's fingerprint (the ssh-ed25519 key).
- **Salad's own ssh is not a shell.** It seems to split a command on spaces and start one program: `&&`, `;`, `>` and
  `if` do nothing. Plain `cat` also did not give the same bytes back. Use it only for `/usr/sbin/sshd -i` and `cat FILE`.
- **Speed:** 595 and 827 Mbit/s from Hugging Face; 35 and 63 Mbit/s to the PC, 7 and 24 Mbit/s from it (its own line may
  be the limit).
- **Machine:** Windows with WSL2, driver 621.01, 24 CPUs, 31.5 GB RAM shown (24 ordered), 888 GB free disk, 8 GB
  `/dev/shm`. bf16 training, 2 GB of pinned memory (14 and 24 GB/s) and torch.compile work. The second node (driver
  591.59, 8 CPUs, 23.6 GB RAM) **refused 2 GB of pinned memory** (CUDA out of memory) and did the rest: training must fall
  back to normal memory.
- **Start to ready:** 8 minutes with the 4.3 GB PyTorch image, 6 after a stop on another node.
- **Bad nodes happen:** on the next run a node could not download an Ubuntu package (HTTP 400), so nothing should be
  installed at boot: our image has to hold everything, sshd included.
- **Stop:** no instance was left within 1 second. The next start gave another instance on another machine, so the disk
  is gone (question 6).

### Phase 2 as built
- **Image:** `Dockerfile.salad`, `ghcr.io/speedyrulz/rulz-trainer-salad:<version>`, 5.2 GB to download (vast.ai's base image
  alone is 12.2 GB). `scripts/salad/boot.py` is its first process: it makes the host keys, lets in only the key in
  `RULZ_PUBKEY`, checks the machine beside that, writes `/run/rulz/boot.json` and becomes supervisor, which runs the WebUI.
  `.github/workflows/trainer-salad-image.yml` builds it and tries it without a GPU (`scripts/salad/smoke_test.py`), and
  publishes it with each release.
- **Connection:** `scripts/vast/rulz_salad.py` finds the machine of a group that was started by hand, compares its host key
  with SaladCloud's fingerprint (a difference ends it) and builds the nested ssh command. It only reads from the API.
  `rulz_remote.py --instance salad:<group name>` then works as for vast.ai: `status`, `push`, `start`, `log`, `pull` and
  the rest. It never ends the billing: a group that was started by hand runs until it is stopped in the Portal, and `connect` and
  `wait` say so. When the group got another machine, the command stops and says so: the new disk is empty.
- **After a move** to another machine, or onto a new disk, the next command (`wait` too) ends and says that the runs there are
  gone. A disk is known by its ssh host key, which the image makes at the first boot on it; a command never reaches another
  one. Each disk's downloads have a folder of their own, so a run of the same name does not replace the old one's files.
- **Apart from vast.ai's:** connections, host keys and downloads are in `~/.rulz_salad`, never in `~/.rulz_vast`.
- **Its test, paid:** `python scripts/salad_trial.py app --gpu "RTX 3090 (24 GB)" --spend`. It uses the published image,
  trains MOSS-Image for 20 steps, downloads the run beside its report, compares the files and stops the group. SaladCloud's own
  schedule is the second stop: set before the start, and again once a machine runs, which is the case that run 6 proved.
- **Known limits** (Codex review, 2026-12-30): between a start and the change on the running machine, only the schedule set
  before the start would end a run while the PC is off, and nobody has seen that one work yet (the script stopped the group
  first, so the paid test did not show it). A
  start that SaladCloud takes minutes late could pass its own stop: none is sent in the last two minutes. An image built by hand
  can hold private files from the app's folders: only the workflow publishes.
- **Prices:** a GPU group pays only the GPU's price; CPU and RAM are included (SaladCloud's billing page, 2026-12-30).

### Phase 2 on a real machine
Run 7, 2026-12-30: `salad_trial.py app` of 5.36.0 from the owner's Windows PC, RTX 3090, community, high priority, $0.20 per
hour. Every step worked; confirmed stopped. 338 s running, about $0.02 (worked out; the Portal's number was not seen).
- **Time:** creating the group 8 minutes and downloading the image 4 (neither is billed), then 19 seconds from running to the
  first answer. Start to ready 279 s. One start on one node: slower ones are to be expected (phase 0).
- **Work:** upload of a small dataset, model download (3.5 minutes), 20 steps at about 0.45 s, at most 17.1 GB of VRAM, a sample,
  the LoRA. All 7 files (74.7 MB, 50 Mbit/s) came back identical.
- **The GPU list in `status` was empty,** though the image's own check had just read the GPU's name and driver with nvidia-smi
  and training used it. The likely cause: one reading that the driver does not give (`[N/A]`) dropped the whole GPU. Since
  5.36.2 only that reading is left out, and an empty list says why (`no_gpu`). **Not seen on SaladCloud yet:** look at the next
  report.
- **The sample was almost white.** 20 steps on 4 made-up pictures prove nothing about quality: compare a real run with the
  same one on vast.ai before phases 2 to 4 ship.
- **Not tested:** a long run, a machine that drops out, SaladCloud's own stop on this image, other GPUs, block swap.

### Phase 3 in detail
Three parts, each its own pull request; nothing can be chosen in the app before phase 4. Rules read again on 2026-12-31.

**Part 1, the money layer** (`scripts/vast/rulz_salad_market.py`, no screen uses it yet). A vast.ai rent is one request
that is answered or lost. A SaladCloud group takes minutes to prepare its image, then has to be started, watched and
ended, and the PC may go off at any point. So a rental is a record with what is *wanted* (`run`, `stop`, `gone`; it only
ever moves in that order), saved and flushed before every request, and `tick()` compares it with what SaladCloud shows and
does the next step. A lost answer is never repeated blindly: the next look shows what became of it.

- **One send, one group.** `rent()` creates `rulz-trainer-<8 hex>` with `autostart_policy: false` and one replica (this bills
  nothing), reads it back and compares it. The start comes when the image is prepared (seen: 8 minutes), at most two hours
  after the click: an app that was closed in between does not start a machine days later.
- **Before every start:** the price is read again (any rise ends it), SaladCloud's own stop is set and read back, the price is
  read once more, and the record is asked whether the machine is still wanted. A PC that slept in between looks again first.
  A start that does not show is sent again after 10 minutes: its group has one machine at most, so this never makes two.
- **What it costs is counted** from look to look. After a time that nobody saw, the count ends at the planned end only when
  the group shows that the plan worked (0 machines) or SaladCloud had taken a stop; else all of the time is counted.
- **The limit is in dollars.** Running time x price is counted, a gap in the looks as running time. At the limit the app
  stops the group.
- **The second stop, for a PC that is off:** SaladCloud's schedule sets the group to 0 at `now + min(window, what the limit
  still pays for)`, once more 10 minutes later, and then at every full hour for three days, for a start that SaladCloud
  carries out late (Codex's finding; it takes 100 times at most, and only single times were seen to work). The second one can
  pass the limit by the price of 10 minutes, if the first one fails and the PC is off: accepted, because an earlier first
  one would cut every run short. A group that the user starts again by hand within those three days is stopped at the
  next full hour too (the app says so when it sees the group run, and it looks for 15 minutes after a stop). It is set
  before the start, again on the started group and again on the
  running machine: only the last has been seen to work, and until it is confirmed there an alert asks to keep the PC on. While
  the PC is on, the time moves forward every 20 minutes. The window is the user's choice (default 8 hours): when it
  ends before the PC is back, what was not downloaded is lost.
- **Slow nodes:** without a running machine after 25 minutes the group is stopped and started again on another one, three
  starts in all. None of that is billed.
- **A machine that is taken away** ends the rental in phase 3: the replacement has an empty disk. Phase 4 makes it go on.
- **Stopped** means: SaladCloud took the stop and two looks at least 10 seconds apart show no machine (six looks when it
  never answered the stop). It is looked at for 15 more minutes. After a minute without success the group is also set to 0
  machines. Not stopped after 10 minutes is a loud alert, and the stop is asked again until it works. A record that cannot
  be saved (a full disk) does not hold up a stop: the click is kept as an empty file (`rulz-stop-<group>-<want>`, also in the
  temp folder) that every window of the app sees, and the message says whether SaladCloud took the stop.
- **A record keeps its organization and project.** Other settings later must not make a running group look gone; "gone"
  needs a list of the groups that was read and does not have it. A rental in a project that cannot be read any more is
  shown as unknown until the user removes it from the list (`forget`).
- **Stopped groups count toward the account's quota of machines**, so a send removes its group at the end. Nothing is lost
  by that: the disk went with the stop.
- **Files**, in `~/.rulz_salad`: `rentals.json` (the records; only `SaladMarket` writes it, others read `rentals()`),
  `rentals.json.lock` for each change of it, `act.lock` held by the one window that acts.

**Part 2, sends** (`scripts/vast/rulz_salad_send.py`, no screen uses it yet). `SaladFleet` and `SaladSends` are vast.ai's Fleet and
SendManager with a home of their own (`~/.rulz_salad`), so the steps, the files and the pages' data keep one form. vast.ai's
classes got a few places to hook in, without a change in what they do. What is different:

- **One run, one machine.** The send is saved, then the machine is ordered. It ends with the run: no "leave running", no stop
  with a kept disk, no Retry (send the run again), no workflow yet. The machine takes no other run of the Fleet queue.
- **The rental's record rules.** Before every step the send looks at it: ended for whatever reason (limit, a click, a machine
  that was taken away) means that the send is over, with the reason and how many files of the run are here. A record that
  is lost ends the machine, because nothing would keep its limit; one that cannot be read right now ends nothing.
- **No machine without a send.** Every 10 seconds: a rental whose send is over is stopped and its group removed. One whose
  send is lost is stopped when nothing goes on there, else that is said once, and the limit ends it. The same holds when
  `sends.json` and its last good copy cannot be read for 2 hours (said after a minute). Only time in which the app runs
  counts, and `sends-unread.json` keeps it over a restart until `sends.json` can be read again.
- **Setup** has 15 minutes, because the image has everything. The machine's own check (`/run/rulz/boot.json`) ends the send when
  the GPU cannot train. This time and the 10 minutes for the first ssh answer are plain time: nothing was sent there by
  then. The free disk counts as what was ordered at most: the machine shows its owner's whole disk.
- **Files come here during the run**, every kind, whatever the Fleet's rules say. After it, everything in `output/` is compared
  by SHA-256 as for a workflow's machine; what is missing is fetched. The machine ends only when all of it is proven here
  and nothing changed since. Older training states are left behind, and what is no result (`NOTES` and `NOTE_FOLDERS` in `rulz_proof.py`:
  the programs' own notes, previews that the WebUI made). Also left behind is a run's folder `remote_render/`: pictures on their way
  to and from a render helper. The samples made from them are in `samples/`, which has to be here.
- **When files do not come**, the app tries again after 30 seconds, then after longer waits, up to 10 minutes. After 10 minutes an
  alert names the files and the time at which it gives up; after 2 hours the machine is stopped without them (owner decision 2).
  (A comparison that hangs counts as failed after 40 minutes, so the first one can put both off by that.)
  The end always follows a try that just failed and one more look at the machine. A new run or a LoRA test there, also one that began
  during that try, holds the end back; the spending limit still counts. When the machine goes silent during such a run, that is only
  said, as for the send's own run.
- **The clock counts only time in which the app could try**, which is time in which SaladCloud answered it: not the hours in which it
  was closed, or the PC asleep or offline, or `rentals.json` could not be read. Time in which bytes arrive does not count
  either, unless the comparison broke off five
  times that way. The clock starts anew whenever more whole files are here than at the last try.
- **The Fleet is not needed for the end.** When nothing has arrived for 10 minutes, or the machine has had no run for 10 minutes while the
  Fleet's record still says "running", the send goes on to the comparison, which fetches what is missing by itself.
- **Everything else has such a clock too**, because nothing on the machine would end it. Each is said after 10 minutes:
  - a step before the run that stands still ends after 10 quiet minutes and 2 hours. An upload that broke off and comes again from its
    beginning is going on, five times at most. An upload to the Hugging Face bucket only says how far it is after each batch, so it gets the
    time on top that the rest of the bucket's files needs at 5 Mbit/s;
  - a step that fails again and again: 10 and 30 minutes, or 2 hours when it had stood still before. Any error counts as one that can pass,
    but for a file of this PC that cannot be read and what the check of the settings refuses. vast.ai ends a step at the first error of
    Hugging Face and after five tries in a row, which is not enough here: everything that was sent there would be lost with the machine;
  - a run that does not start: 30 minutes for both queues together (a paused queue, a WebUI that does not run, a machine that does not answer
    before it got the run).
  A restart of the app begins such a step anew, and its clock with it. A step that gets done in the moment in which its time is over
  is done: the send is marked failed only when its step is still as it was.
- **Two things are only said, not ended:** a machine that is silent after it got the run (the run may be fine, also when one list of
  SaladCloud does not show the machine: the money layer says when it is gone), and a run that has made no step
  for an hour. The user can stop the machine, and the spending limit holds. "Got the run" is also what nobody here can rule out: the
  start was sent and the connection broke before the answer, this PC went off during it, or the Fleet's file cannot be read. When
  the machine answers again, the Fleet asks it first and sends the run only if it is not there. The clock of a run that does not
  start goes on after such a silence where it was, so a machine that is silent now and then gets no half hour more each time.
- **Only its own send puts a run on a machine.** Continue and other queue entries are refused. A run that somebody left in the
  machine's own queue is waited for 10 minutes after the last one ended.
- **An end that cannot be asked for** (no answer, a lost record, a full disk here) is kept on the send and asked again every 10
  seconds, also after a restart. A `rentals.json` that cannot be read for a minute is an alert, because nothing here keeps the limits then.
- **Files**, in `~/.rulz_salad` as well: `sends.json` (vast.ai's form, with `stuck`: the clock, `proof`: the comparison, `unended`, `disk_gb`),
  `sends-unread.json` (only while `sends.json` cannot be read) and `fleet/`. The folder of vast.ai is refused. Datasets and LoRAs in Google Drive are not used, because the list of them is
  vast.ai's: a dataset goes up from this PC, a LoRA has to be here.
- **Known limits:** a gated Hugging Face model has no token on the machine, which part 3 has to say before the send. `money()` can
  wait for SaladCloud's answers, so part 3 calls it in a thread of its own. Both Fleets write the same marker into a downloads
  folder, so part 3 refuses a folder that the other one uses. A run that somebody starts by hand on the machine *before* the send's own
  run has begun does not hold a silent machine: that one ends after 30 minutes, as if nothing went on there.

**Part 3, screens** as in Design 7, behind a switch that stays off until phase 4 is done. In three pull requests: the server, the
screens, the runs in the Runs list. Facts about the API read again on 2026-12-31.

- **The switch** is the environment variable `RULZ_SALADCLOUD=1` (for tests, the demo and the next paid test). Without it there is no
  route, no key row and no loop, so nothing in the app looks different. One exception: when `rentals.json` still has an open rental or
  `sends.json` an open send, SaladCloud is on all the same, because somebody has to look after that machine.
- **Its own routes**, below `/api/v1/salad` (`rulztrainer/app/saladroutes.py`), beside vast.ai's and never through them: ids are text here
  and whole numbers there. What both need to read a run (the plan of the files, the hash of what goes up, the start keys, the previews) is
  imported from `sendroutes.py`, not copied. This PC only: the account and its check, the order, the limit, "leave alone". The page knows
  from `salad: true` in `GET /state` that SaladCloud is on.
- **What the preview adds:** the GPUs with price and fit; RAM and disk to begin with (24 GB, more for blocks that wait in RAM; the
  models, 20 GB to work and what goes up); and the Hugging Face repos of the run that take a login, asked for without one.
- **A group that somebody made by hand** is shown only after a look at SaladCloud's list, and only with this app's image. It can be stopped
  from here, but it is not removed.
- **Two projects may have a group of the same name.** So each machine carries `project`, a short mark of its organization and project
  without their names, and a click on it sends that back. A click that means neither a record of the app nor the project in Settings is
  refused. (Codex, 2026-12-31: a stop could reach the group of the other project.) Two such stops at the same moment do not take each
  other's record. While `rentals.json` cannot be read, *Stop the machine* is sent all the same, to the project that was read last, and
  the answer says that nobody looks after it.
- **A run's name** must be one that Windows can store (no `< > : " | ? *`, no device name such as `nul`), also when this PC is no Windows
  PC: else its files could not come here, and the disk goes with the machine. vast.ai's sends are as they were: the disk stays there.
- **The key** is a fourth store on Settings (`~/.rulz_salad/api_key`, owner only); organization and project are in `account.json` beside
  it. The environment variables of phase 2 win, each for itself. **The key cannot be removed while a rental is open**: the app could not
  stop that machine any more. Another key may be saved (the old one may have been revoked).
- **The ssh key** is the one that ssh uses on this PC. Settings shows its public half with a copy button and the steps in the Portal (user
  name, SSH Keys; Ed25519 or RSA, one per user, a new one replaces the old one).
- **The GPU list** comes from `gpu-classes`, less what cannot train here: AMD cards (the list has no field for the maker, so by name; the
  image has CUDA only) and classes of several GPUs. `clean_spec` refuses these too, and keeps CPU, RAM and disk within the class's own
  limits. Each says whether the run fits, by the same table as a vast.ai offer. How many are free is asked for the chosen ones only
  (`sce-gpu-availability`): SaladCloud asks not to poll it, and 0 does not mean that none will come.
- **A send** starts with a preview of the draft (nothing is ordered), then the order form: GPUs, priority with price, countries, CPU, RAM,
  disk, spending limit, and for how long the machine may go on without this PC. The button is this PC's only, and one press orders one
  machine, also when it is repeated or the app restarts in between (vast.ai's start keys, in a file of its own here).
- **It says plainly** before that: the machine belongs to somebody else and may be taken away; its disk is not kept; what was not
  downloaded is lost then; what has to go up or down there is paid time; a model behind a licence on Hugging Face cannot be downloaded there
  without a token, and no token is ever sent.
- **Ending it:** *Stop the run* lets the run save, brings the files here and then ends the machine. *Stop the machine* ends it now, and
  says what is lost. Both work from any device, as for vast.ai: they only save money. The limit can be changed on this PC only.
- **Loops:** the Fleet's look, the sends' step, and `money()` in a thread of its own, because a silent SaladCloud can hold one call up for
  minutes. Alerts go to the same notification channels as vast.ai's.
- **The Runs list** shows its runs through a second relay over its own Fleet (`rulztrainer/app/saladruns.py`; "SaladCloud's runs" in
  `new-ui-contract-p6-relay.md`): progress, log, LoRA files, Stop, and what the machine was billed. A run that has ended becomes a saved
  run by itself, because its machine is gone. The history files have no new field, so an older version of the app reads them.
- **No page says more than is known.** The account answers `open`, `per_hour` and `others` (machines with this app's image that run there
  and that no record here looks after), and null when that cannot be read, or, for `others`, when no look worked in the last 10 minutes.
  The page says "no machine with RulZ AI Trainer is billed now" only when `open` and `others` are both 0. A planned end is named only once it is confirmed on the
  running machine, in alerts too. A stop answers `taken`: whether SaladCloud took this one. A machine that
  was taken off the list while nobody could see it (`left_alone`) stands under "Not looked after", not with the ended ones.
- **A send that is done says** "so this app ends the machine", not that it was stopped: SaladCloud may not have taken or confirmed it yet.
  The machine's card says how that goes on.
- **Downloads** go to `~/.rulz_salad/fleet/files`; there is no choice of another folder yet, so the two Fleets cannot meet in one.

**The next paid test**, before the switch goes on (owner's yes first): `python scripts/salad_move_trial.py run --gpu "RTX 3090 (24 GB)"
--spend`, with the app's own code for the machine and the run. It runs two groups at the same time and removes both. At most 4.5 hours of
one machine ($0.90 at $0.20 per hour), about 1 is expected.
- `run`: a small training run goes on after a forced `reallocate`. It shows what a lost machine looks like in the list of instances,
  whether the group stays `running` with `restart_policy: never`, and whether the call for a new node works.
- `alone`: SaladCloud's schedule ends a machine when it was only set *before* the start, with nothing sent since then, as with the
  PC off; a first and an hourly time of a full list both work; setting a group to 0 machines ends it; a group can be removed.

Until the first of these is seen, a PC that goes off between the start and the running machine is the one gap without a proven stop.
**The test cannot show** what a node does that vanishes without a word (a pulled plug), a second planned end 10 minutes after a first one
that failed, two machines at once, or a move with large models on a slow line.

### Phase 4 in detail
A run goes on when SaladCloud takes its machine away. Rules read again on 2026-12-31.

**What SaladCloud does.** A machine whose owner's PC goes offline, or whose container is ended, is replaced by itself: another
instance in the same group, on another node, with an empty disk, which downloads the image again. SaladCloud bills only while an
instance is `running`, so the search costs nothing. Its own test (100 machines for 7 days, 2025) saw 182 such moves; a machine
lasted 60 hours on average. Half of the new machines ran within 10 minutes, 90% within 40.

**Part 1, the money layer** (`rulz_salad_market.py`).
- The order says how often the run may move on (`moves`, 0 to 20; the form offers 5; a rental without the field: 0, and it ends
  as in phase 3). No group is made and nothing is started for a move: SaladCloud's replacement in the group that was paid for is used.
- State `moving`: from the second look that shows another instance, or none in a running group, until a new one runs. The spending
  limit, what was spent and SaladCloud's planned end go on; the end is set again on the group and on the new running
  machine, as after a start. `turn` counts the machines whose disk was empty: 1 for the first one.
- A new instance that does not run after 25 minutes on its node is given back (`POST …/instances/{id}/reallocate`), and again every
  25 minutes. One that has no node yet is waited for. After 6 hours without a running machine the rental ends.
- An instance that comes back with its old id, in two looks in a row, is the same machine (`turn` stays), and the move does not count: nothing
  was lost. One that has a new disk under its old id (SaladCloud's
  *Recreate*) is noticed over ssh, which tells this layer (`emptied`): that is a move too.
- **While the old instance is still listed as running, nothing says "not billed".** Two that run at once are both counted, also for
  the limit and for SaladCloud's planned end, and after 10 minutes that is an alert: this app cannot end only one of them. Time
  between two looks counts for both when either look showed two.
- When SaladCloud does not take an *earlier* planned end (the limit is lower, the price is higher, or two machines run), that is an
  alert too: with the PC off, the machine would run on past the limit until the old one.

**Part 2, sends** (`rulz_salad_send.py`).
- While the rental is `moving`, the send waits and says so. When `turn` is another one than the send's, everything that this app was
  doing on the old machine has to end first. Then the send begins again at "Machine starting", with the same
  machine id, name and entry: ssh, setup, models, datasets, check, queue.
- **Nothing reaches a disk that the send has not taken over.** A saved connection only ever fits its own disk, and a new one is
  refused when it is not to the rental's current instance.
- **It goes on from the newest training state on this PC**, and in the same run folder. The state and the small files of the run (its
  logs, settings and notes) are put back into `output/<name>/` before the check, so the trainer carries the run on as after a stop on one
  PC. The logs so far become `train_segment1.log` and so on, here and there. Samples and LoRA files stay on this PC only.
- **States come more often:** every 10 minutes (vast.ai: 30). The run saves a state with each LoRA, whatever its settings say, and the machine
  keeps two, so that one that is on its way here is not removed.
- **Without a state** (a race, a full fine-tune, or a machine that was lost before the first one came) the run starts over, in a folder of
  its own on this PC (`<machine>_<turn>/<name>`). What came before stays where it is, and stays a run of its own in the list.
- **A state that is damaged on this PC** (its checksums are compared before it goes back) is not used: the run starts over, and says so.
  A file that cannot be read for a moment, because another program holds it, is not damaged: that is tried again.
- **It does not go on, and its machine ends,** when the run had ended with an error or was stopped by the user, when no move is left, and
  when two moves in a row brought no newer state: then the time between two losses does not pay for the way there. A run that saves no
  states moves once at most, whatever the order says.
- **A run that had ended before it was done** (killed there, or nobody knows how) does not go on either when that was more than 10
  minutes before the loss. Up to then the machine's own end is taken for the reason: it ends its programs first.
- **A stop by the user is noted before it is sent.** When its answer was lost with the machine, the run does not go on. A stop that did not
  arrive counts no more once the machine was seen for 10 minutes after it.
- **What the app did not note any more** when it went off: a run on this machine under the send's name is the send's own, also without a
  note whose it is. The end of a run counts from when the Fleet saw it.
- **What comes late from the old machine** changes nothing: a look, a download or a connection that was asked for before the change is
  dropped, also in another window.
- **A run that was done:** when its final download had finished, the send is over, and says that the last comparison did not take
  place, and whether its newest state may be missing. When not, it goes on from the last state and saves its files again: the steps after
  that state are paid for twice, also when only one small file was missing. Without a state that can be used it is never trained again.
- **In the list of runs** the continuation has the new record. It takes over the old one's start, states and folder, and the
  old record leads to it (`moved_to`). Only one of them is shown, and only the last becomes a saved run.

**Part 3, screens.** The order form has "Continue on another machine when SaladCloud takes this one away" (on; up to 5 times), and says what
a move costs: the paid time in which the models and files go there again, and the steps since the last state. For a race and a full
fine-tune it is "Begin again on another machine …", from the start, once at most. The send and the machine say how often the machine was taken, at which
step, and from which one the run goes on. An alert goes to the notification channels at each move.
- **One run in the list.** Between two machines the run stays "Running", with "Moving to another machine" and its last numbers; it cannot be
  stopped or asked for anything then (the send is cancelled, or the machine stopped, on the GPUs page). An open page moves on to the
  run on the new machine. What a run cost is said once: with a run that began again, the first one shows the Fleet's own estimate.
- A run is saved to this PC's runs once it has ended on its last machine. One that had ended and was saved already, and goes on because its
  machine was lost before every file was here, is taken off the saved runs again.
- To see it without SaladCloud: `scripts/demo_runs.py serve DIR --port N --live --salad`. One run there has moved, and another one moves
  in the first two minutes.

**Known limits:**
- This PC has to be on. If it is off, the replacement waits, billed, until SaladCloud's planned end.
- LoRA files that were saved in the last minutes before a loss may be missing here; the run's log names them.
- A container that restarts on the same disk ends the run as in phase 3: its files come here, and it is not continued by itself.
- A replacement whose GPU cannot train (`scripts/salad/boot.py` looks at it first) ends the run, also when moves are left. The states are
  here, so the run can be sent again from the newest one.
- A transfer that hangs with the old machine holds the new one up, billed, for 2 hours at most. Then the machine is ended.
- When the PC sleeps during the search, the time asleep may count as billed: rather too much than too little.
- A run that had ended, was saved and renamed, and then goes on (its machine was lost before every file was here), is saved
  again after its real end, without that name.
- While the PC is off, nobody sees two machines that run at once. The planned end was set for one of them, so both together can then cost
  up to twice what the limit had left, and that time may be counted once.
- Once the allowed moves are used up, the rental ends at the next loss without waiting for the old instance to come back.
- The 6 hours are looked at while the app runs: a machine that came later, while the app was closed, is used all the same.
- An older version of the app does not know a machine that is looked for. Do not go back to 5.37 while a run changes its machine.

## Tests
Fakes only, as for vast.ai: lost create answer, name conflict, no credits, quota, 429, price change, allocation change in
every send step, state cut off mid-download, failed final download before a stop, move limit, spending limit, key never
in logs or state files, old whole-number ids. Phase 0 and the end of phases 2, 3 and 4 need a real run by the owner.

Review level: 3 (money, data loss, ids in saved state). Opus for sections 1, 5 and 6, two separate reviews, and a Codex
review on the PC.

## Main risks
- **Slow home connections.** Models download on billed time after every move: 40 GB at 300 Mbit/s is about 18 minutes.
  Large models may cost more here than on vast.ai despite the lower hourly price. Show the estimate before the start.
- **Large states.** If a state takes longer to download than the save interval, a move loses more work.
- **Private photos** go to consumer PCs. Salad describes encryption and isolation. The API marks each GPU class
  `community` or `secure`, but the docs read here do not say what `secure` guarantees: ask Salad, and show the type in the
  GPU list.

## Owner decisions
1. **Decided 2026-12-30: public**, on GHCR, so a group needs no registry login. The published package was public at once.
2. **Decided 2026-12-30: stop after 2 hours** when the final download keeps failing. What was not downloaded is then lost.
3. **Decided 2026-12-30: High** is the default priority: not displaced by other customers, though the node can still go
   offline.
4. **Decided 2026-12-30: yes**, version 1 may need the PC on for recovery.
5. **Decided 2026-12-26: go, with the schedule.** An exit does not end the billing. If the PC goes off during a run, something else has to stop it:
   - **Go, with Salad's scheduled scaling (recommended: the trial proved it once).** The group gets a schedule on Salad's
     side that sets it to 0 replicas, and the PC moves the time forward while it is on. The spending limit stays in the
     schedule as a second entry. **It ends the billing, not the risk to the run:** when the PC stays off past the planned
     time, the disk goes with the machine, and everything not downloaded is lost (until phase 5). So the time ahead is a
     choice between paying longer and losing the run.
   - Accept it: with the PC off, billing goes on until the prepaid credit is gone (auto-recharge off).
   - No-go: stay with vast.ai.

## Sources
docs.salad.com: container-groups/ssh-and-terminal, container-groups/disk-space, container-groups/deployment-lifecycle,
core-concepts/overview, core-concepts/faqs, billing-pricing/billing, billing-pricing/priority-pricing,
job-processing/long-running-tasks, how-to-guides/troubleshooting, infrastructure-platform/imds, and
api-specs/salad-cloud.yaml.
