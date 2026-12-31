# SaladCloud: handoff for a local session

Written 2026-12-26 (UTC) at the end of a cloud session, for a Claude session on the owner's Windows PC.
Read [`saladcloud-plan.md`](saladcloud-plan.md) next: it has the design, the phases, the risks and the sources.

**Update, 2026-12-26: the "Next step" below is done.** Run 5 (reworked script, released as 5.26.1) answered the deciding
question: SaladCloud starts the container again after an exit, so an exit does not end the billing. It showed 177 s
running (about $0.01) and was confirmed stopped. The answers are in the plan; the owner said go (decision 5).
Run 6 (`salad_trial.py schedule`, new in 5.26.2; RTX 3060, 925 s, about $0.02, stopped) showed that SaladCloud's own schedule
ends a run on time and can be moved while it runs.
The script was reviewed by Codex; the fixes after that review were tested (59 tests on Windows) but not reviewed again.
Still not seen: the Portal's numbers.

**Update, 2026-12-30:** the owner decided the four points under "After the trial" (as recommended), and phase 2 is built:
the image, its CI job and the way in. What it is and what is still to be tried is in the plan under "Phase 2 as built". The
sections "Where it stands" to "Runs so far" below are from 2026-12-26.

**Update, 2026-12-30, later:** the published image is public, and the paid test `salad_trial.py app` passed (run 7, 338 s
running, about $0.02, stopped): "Phase 2 on a real machine" in the plan. **Next: phase 3**, groups and sends in the app. The
next paid run also has to show whether `status` lists the GPU since 5.36.2.

## Where it stands
- The goal: send RulZ AI Trainer runs to SaladCloud as well as to vast.ai. Nothing of that is built in the app yet.
- We are in **phase 0**, the paid trial that decides go or no-go. The tool is `apps/RulzTrainer/scripts/salad_trial.py`
  (tests: `apps/RulzTrainer/tests/test_salad_trial.py`). It is not part of the app.
- All work is on `main`, released as RulzTrainer 5.24.4. No code is unmerged.
- So far it looks workable. **One deciding question has no answer: does billing end when the container exits by itself?**

## Next step
One more trial run with the 5.24.4 script. The owner had the commands for it and had not sent a report when this was
written: **ask first whether it ran.** Reports are in `.rulz_salad` in the user's home folder
(`rulz-trial-<8 hex>.json`), newest last; `trial.json` there names the last group and says whether it is stopped.

1. Get the script without changing the owner's branch (that checkout was on a branch whose remote is gone; it may hold
   work, so do not switch or delete it without asking):

   ```bash
   git fetch origin main
   git restore --source=origin/main -- scripts/salad_trial.py
   ```

   Run this and everything below in `apps/RulzTrainer`.
2. The owner sets `SALAD_API_KEY`, `SALAD_ORGANIZATION` and `SALAD_PROJECT` in their own PowerShell window. They last
   only for that window, so a Claude session does not have them. The last two are the URL names from
   `portal.salad.com/organizations/<org>/projects/<project>`. Paste one `Read-Host` line at a time: pasting several
   puts the second line into the first prompt.
3. Free: `python scripts/salad_trial.py check`
4. Paid, by the owner: `python scripts/salad_trial.py run --gpu "RTX 3090 (24 GB)" --spend`. At most about $0.22; it
   refuses above $1 and asks for `yes`. Allow 30 to 45 minutes, up to an hour if it changes machines. The window must
   stay open until it says the group is stopped. If something goes wrong: `python scripts/salad_trial.py stop`, or
   the Portal.
5. Ask for the report **and** what the Portal's usage page shows as billed for each run.

### Reading the report
| Result | Meaning |
| --- | --- |
| `container_exit`: "not started again" | Good sign: a boot timer inside the container can work. Confirm in the Portal that billing ended at the exit |
| `container_exit`: "starts it again" or "restarted it in place" | Nothing inside can end the billing. The owner has to decide whether a PC that is off may mean billing until the credit runs out |
| `container_exit`: "unclear" or FAILED | No answer; look at the timeline and the Portal |
| `restart`: `disk_kept` | Expected true: a restart on the same machine keeps the disk |
| `stop_and_start`: `disk_kept` | Expected false: the earlier run came back on another machine |

## Runs so far
All with an RTX 3090 (24 GB), community, high priority, $0.20 per hour. All were confirmed stopped. The cost is worked
out from the time in the state "running"; **the Portal's numbers have not been seen.**

| Run | Outcome | Running | About |
| --- | --- | --- | --- |
| 1 `0509d182` | Refused (HTTP 400): line breaks in the start command, which the API does not accept | 0 | $0 |
| 2 `1b5395b4` | Reached over ssh, then the script's own host key check was too strict | 20 s | $0.001 |
| 3 `7c18f7c5` | Most questions answered; the exit and disk tests got no answer | 3 min | $0.01 |
| 4 `9b8de0b4` | The node could not download an Ubuntu package (HTTP 400), so there was no sshd | 85 s | $0.005 |

Each cause is fixed in 5.24.4. The fixes for runs 3 and 4 have only been tested locally, not on SaladCloud.

## What the trial taught
The numbers are under "Phase 0 answers so far" in the plan. What matters for the design:
- **Connection:** a real sshd through Salad's ssh (`sshd -i` as ProxyCommand) passed every check from Windows.
- **Salad's own ssh starts no shell**, as far as the results show: `&&`, `;`, `>` and `if` do nothing.
- **The host key matched** the API's fingerprint (ssh-ed25519). In the app a difference should stop the connection; the
  trial only notes it, because it sends nothing secret.
- **A stop loses the disk**, and nodes differ in quality. The image must hold everything; install nothing at boot.
- **API limits:** each command part is one line of 1 to 1000 characters; names are lowercase letters, digits and hyphens.
- **A start is answered before it shows.** One "stopped" look right after it proves nothing. The script's `stop()` has
  the rule that the app needs too.

## After the trial
1. Put the answers and a go or no-go into the plan (docs only: no version bump).
2. The owner decides the four points under "Owner decisions" in the plan before phase 2: public image, what to do when
   the final download keeps failing, default priority, and whether version 1 may need the PC on.
3. Phase 1 (an `ids` object per manager, vast.ai unchanged) is built: released as 5.26.3.

Still open after the next run: RTX 40 and 50 cards (one run each), other nodes' speeds, block swap, and the start time
of our own image.

## Rules that apply
- Ask the owner before any SaladCloud or vast.ai spending and before using the PC's GPUs: name the GPU, the price and the
  time. A yes covers that one job.
- Never ask for the API key in chat, print it, or commit it. This repository is public: keep the organization's name,
  addresses and reports out of it.
- Ship as `.claude/ship.json` says: pull request, green CI, merge commit, version bump for app changes, `wiki/` page.
- Trial tests, from `apps/RulzTrainer`:
  `python -m pytest -q tests/test_salad_trial.py --noconftest -p no:cacheprovider` (45 passed on Linux)

## Not verified
- The 5.24.4 script on SaladCloud, and its tests on Windows.
- Reviews: Claude agents reviewed 5.24.2 twice. The later, smaller fixes had no independent review, and there was no
  review by another company's model. A Codex review of `salad_trial.py` on the PC would help.

## Pull requests
[1135](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1135) plan and script ·
[1185](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1185) start command, stop logic ·
[1187](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1187) host key ·
[1188](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/pull/1188) exit and disk tests, bad machines
