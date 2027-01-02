# Cloud and remote

Train on GPUs rented from vast.ai or on Google Colab, run several of them at once from your own computer, or use the WebUI from your phone. Each section starts with the short version; open the boxes for the rest.

Since 4.104.0 the new UI (what the app opens with since 5.0.0) does this too:

- The **GPUs** place rents, watches and destroys instances.
- **Send to vast.ai** on Train sends a run, with a preview of what changes on the instance.
- Runs on an instance show in the Runs list with live status and log.
- Rent, start and destroy work only from a browser on the PC. Stop instance and Stop run also work from a phone.

The tabs this page names (Monitor, Rent GPUs, Fleet, Previous Runs) are the classic UI's, at `/classic`.

<details><summary>Where the same things are in the new UI</summary>

| Classic UI | New UI |
|---|---|
| Rent GPUs: your instances, search, *Spend* | **GPUs**: *Your instances*, *Rent*, *Spend* |
| Fleet: instance cards | **GPUs**, *Your instances* |
| Fleet: queue, automatic downloads, watches | **GPUs**, *Automation* |
| Fleet: past runs; Previous Runs | **Runs** |
| Monitor, *Queue*: stop the instance when the runs are done | **Settings**, *This vast.ai instance* |
| Monitor: *Downloaded models* | **Settings**, *Downloaded models* |

</details>

## vast.ai

A ready-made vast.ai template installs RulZ AI Trainer on a rented GPU, so you can train there in the same WebUI. The repo is public, so the template only has to point at it. Everything is in `scripts/vast/`.

1. Install the CLI and log in: `pip install vastai`, then `vastai set api-key <your key>`.
2. Create the template once with `bash scripts/vast/create_template.sh`.
3. Rent a GPU from the template. The instance installs RulZ AI Trainer and starts the WebUI; open it from the instance's
   *RulzTrainer* link.
4. Upload your dataset on the **Dataset** tab (uploads go to the instance), train, and download the LoRA.

If the link does not load, see [Troubleshooting](RulzTrainer-Troubleshooting#the-webui-on-a-vastai-instance-does-not-load-or-takes-long-4692).

**Token:** models download from Hugging Face on the first run; none of Comfy-Org's single-file repos needs a token. Gated
repos need one: put `HF_TOKEN` in your vast.ai account's environment variables.

<details><summary>Template settings</summary>

Put these before the command to change the template:

| Variable | Changes |
|---|---|
| `NAME=...` | its name |
| `DISK=...` | its disk size in GB |
| `MODEL_BUCKET=...` | adds a model bucket |

You can also create it in the web editor with the settings in the README's *Running on vast.ai* section: image
`vastai/pytorch:cuda-12.8.1-auto`, ports 1111 / 7870 / 8080 / 22, the provisioning script URL, 120 GB of disk.

</details>

<details><summary>How long the first start takes</summary>

- On a host that already has the image this is usually done a minute or two after the instance starts running.
- A host that first has to download the image (12 GB) needs several minutes more, shown as *loading* on vast.ai.
- The Instance Portal's log viewer shows the install and how long each step took (4.69.2).

</details>

<details><summary>Which models need a Hugging Face token</summary>

A token is needed for gated repos. Accept the license on the model page first.

- FLUX 3 Klein's and FLUX.2 Klein 9B's diffusion models (Black Forest Labs' own repos).
- Ideogram 4.6's diffusion model and LTX-2.5 (their makers' own repos).
- SAM 3.
- The original diffusers repos of MOSS-Image, FIBO 2.0 and Krea 2 (`model_source: hf`).

</details>

### The page on an instance (3.0.0)

On a rented instance the WebUI shows the free disk space (a save that doesn't fit ends the run), the model download's progress and how far the run is, and keeps CPU use within the rental's quota.

<details><summary>More details</summary>

- **Disk.** A rental's disk has a fixed size, and a save that does not fit ends the run.
  - The free space shows in the new UI's left rail and in the classic UI's chip at the top right: a warning under
    15 GB (amber in the classic UI), critical under 5 GB (red).
  - The Monitor has a *Disk* tile on every view (since 3.16.0; before, on the *Overview* only), and a banner there warns
    when space is low.
  - Download what you want to keep and remove old runs on **Previous Runs**.
- **Model download.** While the first-boot download of your model bucket is still going, the Monitor says so and how
  much has arrived. A run that needs a file that is not there yet fails at loading.
- **Progress without looking.** The run strip under the tabs and the browser tab's title show how far the run is. Since
  3.16.0 a second line in the strip keeps a long setup step (loading a model, scoring the face references) from looking
  hung. It shows:
  - how long the current stage has run and how far it is;
  - the trainer's CPU use (since 3.19.1 in cores against the container's quota, "1.3 of 11.5 cores");
  - how fresh its status and log are, and the newest log line.
- **CPU quota.** A vast.ai container can show more CPUs than its quota allows (24 shown, 11.5 allowed), and too many
  threads make CPU work crawl.
  - The trainer caps PyTorch's CPU threads to the quota at start (3.16.0), and face scoring follows the same cap
    (3.18.0); the log says so.
  - A thread count you set yourself (`OMP_NUM_THREADS`) is kept.
- **Uploads from a phone.** Dataset uploads go one file at a time in 8 MB pieces (3.16.0), so a dropped mobile
  connection costs one piece, which is sent again, instead of the whole batch.

</details>

### Stop the instance when the runs are done (3.0.0)

An instance bills while it sits idle. One switch stops it a few minutes after its last run ends.

On an instance, open the Monitor's *Queue* section and switch on **Stop this vast.ai instance when the runs are done** (in the new UI: **Settings**, *This vast.ai instance*, **Stop the instance when the runs are done**).

The stop request has not been run on a real instance yet: the first time, check on vast.ai that the instance did stop.

<details><summary>More details</summary>

Three minutes after the last run ends (finished, stopped or failed) with nothing left in the queue, the instance stops
itself.

- Stopping ends the GPU's billing. The disk stays and its storage charge goes on; *Start* on vast.ai brings the
  instance back with every file. Nothing is destroyed.
- The run strip counts the three minutes down. Switching it off, or starting a run, cancels. **Kill** switches it off.
- Runs waiting in a paused queue keep the instance running. So does an instance where no run has run since you
  switched it on: it never stops one you have only just opened.
- A LoRA test or a *Score sample folders* run also keeps it running; the three minutes start when it ends (since 5.2.3).
- It works with the browser closed, and the switch is switched off before the stop is sent, so a restarted instance
  does not stop again.
- If the stop fails, it is tried again after 1, 2, 5 and 10 minutes, then every 10 minutes. The instance goes on
  billing until one works.
  - You are told once, if a notification channel has *A vast.ai instance could not stop itself after its runs* ticked.
  - If the WebUI restarts in that time, it goes on trying. Only when it cannot read when the instance started do the
    tries end. Stop the instance on vast.ai then.
- If vast.ai accepts the stop but the instance is still on after a minute, the switch shows on again and counts down to
  the next request: ten minutes after the last one, with nothing running or waiting.
  - You are told once, through the same notification.
  - Switching it off or **Kill** ends it. The next start of the instance never stops because of it.
- **Stop the instance now** beside the switch does the same at once, after a confirmation. A running job ends without
  a final save.
- Both use the key vast.ai gives every instance for itself (`CONTAINER_API_KEY`: start, stop and destroy of that one
  instance). The page only ever sends "stop".

</details>

### Free disk space when you switch models (4.90.0)

A rental's disk has a fixed size, and every model you try stays on it. On an instance, picking a different model opens **Free disk space?** when other models are already downloaded.

- **Delete ticked** removes them and says how much space was freed. **Keep all** leaves everything as it is.
- On your home PC none of this appears.
- **Fleet queue:** runs still waiting in your PC's Fleet queue are not known to the instance until they are sent, so their models are not kept for them.

<details><summary>What is listed, ticked and never offered</summary>

- **When it opens:** picking a model means the Train page's model list, a Wizard model card, or a typed path or repo id once you leave the box or press Enter. It works in the classic page and the new UI.
- **Listed, with its size:** the diffusers folders in `models/`, single files in Hugging Face's download cache, model-link downloads, files sent from your PC, and the large files of a bucket download.
- **Ticked:** models the trainer knows. Link downloads, sent files, bucket files and unknown folders are not, since some of them cannot be downloaded again.
- **Never offered:**
  - what the new model needs (its sampling model, text encoder and VAE too);
  - what a run waiting in the instance's queue needs;
  - face and body scorers, tokenizers and the compile cache;
  - anything still downloading or uploading.
- **While a run, a LoRA test or a probe is going**, nothing is deleted. When the trainer cannot tell what a model or a queued run needs, nothing can be ticked.

</details>

<details><summary>Turning the question off, and where the list is</summary>

- **Don't ask again** turns the question off.
- The same list, with **Ask when I change models** to turn it back on, is on the Monitor (**Downloaded models**) and in the new UI's Settings. There, the model set on the Train page is kept.
- The drive icon beside the disk chip opens it (since 4.130.0 the drive icon beside **Help**, at the foot of the left rail).

</details>

<details><summary>Files two models share</summary>

- Hugging Face keeps large files in one shared folder, so two models can use the same file (a text encoder, say). Such a file stays until the last model that uses it is deleted, and the model's line says how much is shared.
- Versions 4.90.0 to 4.116.0 could leave Hugging Face models out of the list: update the instance to 4.116.1 or later.

</details>

## Work on an instance from your own computer

A script, `scripts/vast/rulz_remote.py`, that reaches the trainer on an instance over ssh: read runs, logs and likeness probes, start and stop runs, and fetch files.

It is made for an AI assistant with a shell as much as for you: tell Claude Code that an instance is up and ask it to run a test, and it can start the run, watch it and read the probes itself.

- **You need** the `vastai` CLI with your API key, and an ssh key added to your vast.ai account (*Account*, *SSH Keys*). Nothing is installed on the instance, and one that is already running works as it is.
- **Billing:** the tool never rents, stops or destroys an instance, so one you leave running keeps billing.
- **Files:** an instance's disk goes with it when you destroy it: `pull` what you want to keep first.

<details><summary>Commands</summary>

```bash
python scripts/vast/rulz_remote.py connect                  # find the instance, test ssh, show its state
python scripts/vast/rulz_remote.py jobs                     # every run: step, loss, best probe
python scripts/vast/rulz_remote.py log my_lora -n 200       # train.log; --console for tracebacks, --grep REGEX
python scripts/vast/rulz_remote.py probes my_lora --last 5  # the likeness scores of the last probes
python scripts/vast/rulz_remote.py pull my_lora --what logs --what probes   # to ~/.rulz_vast/runs/<instance>; also samples, maps, loras, best, all
python scripts/vast/rulz_remote.py start --job test1 --from my_lora --set steps=300 --dry-run
python scripts/vast/rulz_remote.py wait test1               # blocks until the run ends
```

Reading changes nothing on the instance. The README's *Running on vast.ai* section lists every command.

</details>

<details><summary>Starting a run (start)</summary>

- `start` puts the run in the WebUI's queue, so it shows on the **Monitor** like one you queued yourself, waits its turn
  behind a running job, and *Stop* on the page stops it.
- `--dry-run` shows what would change and queues nothing. With or without it, the settings get the trainer's full check
  first, so what training would refuse is refused here.
- `--config FILE` starts from a local config of any size.
- Since v3.20.0 a job name whose folder already holds an earlier run's files is refused with the next free name
  (`<job>_001`, `<job>_002` since v4.140.0; *Send to vast.ai* and the Fleet queue take that name for the run instead of
  failing, see below).
- `--overwrite` starts afresh under the same name by first moving the earlier run's folder aside to
  `<job>_replaced_<date-time>` (nothing is deleted).

</details>

<details><summary>Copying code and datasets, and connecting (sync, push, connect)</summary>

- `sync` copies your own checkout's code to the instance, to test a change before a release. It refuses while a job
  runs unless `--force`, and `--restart-webui` restarts the WebUI on the new code.
- `push PATH datasets` copies a dataset up. Its hidden files and folders stay behind (v2.46.0), including its
  `.rulz_cache` of prepared latents, which can be gigabytes and which the instance makes for itself; `--with-cache`
  sends them too.
- `connect --wait 600` waits for an instance that is still installing.
- `connect --attach-key` adds your ssh key to an instance you rented before you added the key to your account.

</details>

## Rent a GPU and send a run there (4.5.0)

The WebUI on your own computer finds and rents a vast.ai instance, sends a run to it and brings the results back.

- **You need** your vast.ai API key (`vastai set api-key <your key>` once, from https://cloud.vast.ai/manage-keys/) and your ssh key on your vast.ai account (the rent dialog can add it).
- Nothing of this shows on an instance's own WebUI.
- *Not tried yet on a real rental: it was built and tested against stand-ins, with only the reading calls (search, credit, templates, instances) run against vast.ai.*

### The Rent GPUs tab

Shows your vast.ai credit, searches the GPU offers with all of vast.ai's filters, rents one, and starts, stops or destroys your instances.

<details><summary>More details</summary>

- **Credit**: what is left, what bills now per hour (running instances and the disks of stopped ones apart) and when the
  credit runs out at that rate. Traffic is not included.
  - A chip at the top right shows it on every tab while anything bills: amber under 6 hours, red under 1. The new UI
    shows it in the left rail.
- **Your instances**: Start, Stop and Destroy, each after a question that says what it costs or what is lost.
- **Search**: every filter of vast.ai's own search page (rental type, number and model of GPUs, region and countries,
  container size, reliability, duration, secure cloud, unverified / incompatible / unavailable offers, static IP, CUDA,
  driver and Ubuntu versions, every price, GPU and machine range) and its nine sort orders, kept for next time. Search
  and Enter only look.
- **Rent** shows the price per hour and day, the disk, the template and how long the credit lasts with it, then rents on
  its red button.
  - Right before that the offer is looked up again: one that is gone or costs more is refused.
  - Templates are your own that set up RulZ AI Trainer, the newest first; without one the setup of `create_template.sh`
    is used.
  - On-demand and interruptible offers can be rented (an interruptible run can be paused when someone bids more);
    reserved ones link to vast.ai.
- A rent whose answer was lost is never sent again: your account is searched for it, and no other rent is possible until
  that is settled.

</details>

### Favorite and ignored machines (4.34.0)

Mark a vast.ai machine as a favorite or ignore it. The lists are shared with every RulZ app that rents on vast.ai.

- **Favorite:** the star on an offer lists that machine first in later searches. **Ignore** hides it from every later search. Both take an optional note, such as "slow download".
- **Show hidden machines:** "N ignored · Show" brings the hidden ones back, with **Un-ignore** on each. A machine you ignored after searching is refused at **Rent**.
- **Machines you already rent:** **Your instances** has **Favorite** and **Ignore this machine**, and so has each Fleet card's **⋮** menu (4.66.0). They only change the list; the instance keeps running.
- **What is marked:** the machine (vast.ai's machine id), not the single offer. A machine is on one list only.
- **See and edit the lists:** the **vast.ai machines** card lists both, with the date, the $/hour seen for favorites and the note.
- **Shared file:** the lists live in `%APPDATA%\RulZ AI Tools Suite\vast-machines.json`. If the file cannot be read, nothing is hidden or listed first, and the app says so.

### Spend (4.20.0)

What your rentals cost today, this week and this month, per instance.

<details><summary>More details</summary>

The **Spend** card on the Rent GPUs tab shows what your rentals cost today, in the last 7 days and in the last 30 days:

- **Billed:** vast.ai's own charges (GPU, disk, upload and download) for each instance, up to 15 minutes old.
- **Estimated:** worked out from the hourly prices the page sees once a minute, split into training, idle (an instance
  running with no run on it) and stopped disks, also per instance and per run. Time while the page was closed is not
  estimated; the card says how much was missed.
- **Credit drop:** how much your credit fell over the week, an approximate total that includes traffic (a top-up between
  two readings can hide charges).

Set a **Daily budget** and a **low credit** number of hours, and the notifications (Monitor, Queue, *Notifications*)
tell you once when today's spend passes the budget or the credit will last less than that. A channel with **Send
pictures** or **Link to the run** ticked also gets them when a vast.ai run finishes or fails.

The picture is from the files downloaded so far, so it can be a few minutes old, or missing when probe and sample
downloads are off. The link opens the run on your PC over Tailscale. On Previous Runs a vast.ai run shows its cost.
Nothing on the card can rent, stop or pay for anything.

</details>

### Resume points off the instance (4.21.0)

The newest training state is copied to your computer (every 30 minutes on an interruptible rental, otherwise at the end), so the run can continue here or on another instance.

That is the *Automatic* rule of *Training state (newest)* under **Automatic downloads** on the Fleet tab. Pick *Never* there to keep states on the instance only (respected since 4.78.1; before that the card showed *Never* while Automatic was still in effect).

<details><summary>What is downloaded, and when</summary>

A run keeps training states while *Save training state* is on (the default, under *Resume and training states*). The
Fleet now downloads the newest complete state (the LoRA plus `train_state.pt`) to this PC as a download kind of its own,
**Training state (newest)**:

- **When:** every 30 minutes during the run on an interruptible rental, once at the end otherwise (change it under
  *Automatic downloads*).
- Races and full fine-tunes download no states.
- Each file is checked against the instance's checksum, and older downloaded states of the same run are removed.
- **Destroy after run** waits for the final state download. If it fails, or the instance's RulZ AI Trainer is older
  than 4.21.0, the instance is stopped instead and you are told. A run that saved no state (*Save training state*
  off) does not hold it up.

</details>

<details><summary>Continuing a run</summary>

A run with a downloaded state gets a **Continue** button on Fleet's *Past runs* and on Previous Runs:

- *Continue on this PC* fills the Train tab with the run's settings and the state folder; training starts when you
  press Start. Settings the instance wrote (no config kept from your own Send) that name a network path are not
  opened (4.69.1+): pick the files on the Train tab instead.
- *Continue on an instance* sends the state to the instance you pick and queues the run there.
- *Continue on the same instance* (a lost run) asks that instance to carry on from the state still on its disk.
- From the command line: `python scripts/vast/rulz_fleet.py continue <run key> [--instance ID]`.

**On its own:** when an interruptible rental is outbid and later runs again, its run is continued there from the
newest state, at most 3 times per run. Never after you stopped or destroyed the instance yourself, and it never
rents, starts, stops or destroys anything.

</details>

<details><summary>Safe loading, and when a resume is refused</summary>

**Safe loading.** Training states are read with PyTorch's safe loader, which cannot run code. A state downloaded
from an instance is never loaded any other way. An old state made on this PC that the safe loader refuses is
loaded only when you set the environment variable `RULZ_ALLOW_UNSAFE_STATE=1`; do that only for a state you trust.

**A resume is checked against the run.** It is refused when:

- the state was trained as a different model family, network type, rank, LoKr factor, OFT block size, BOFT stages, DoRA
  setting, PSOFT vectors or orthogonal setting, or target groups (the family is checked again after the model is read);
- a downloaded state has no saved settings.

A different model file or quantization only gives a warning on the Monitor. *Resume even when the model, rank or targets
differ* on the Train tab turns the refusals into warnings.

Some refusals stay whatever that switch says: other LoRAs merged into the model than the state was trained on, and
other expert files or another switch schedule for Wan 2.2 A14B.

</details>

### Send to vast.ai

Switch **Run on** to **vast.ai** and the red button sends the run to a running instance, a stopped one, or a new rental.

A stopped machine's disk still bills until you destroy it, and **Destroy** is offered only for an instance this app rented. Renting, starting and destroying work only in a browser on the computer that runs the WebUI.

<details><summary>What a send does, step by step</summary>

**Run on: This PC | vast.ai**, beside the buttons on Train, Dataset and Monitor and on the wizard's last page, turns the
red button into **Send to vast.ai**. The dialog asks where (a running instance, a stopped one it starts, or a new one),
then lists what goes up and what it costs.

One send goes through these steps, shown with their progress in the dialog and on the Fleet tab; it goes on when the
dialog is closed, and after a restart of the WebUI:

1. **Instance:** rent or start it, wait until vast.ai runs it, ssh answers and RulZ AI Trainer is set up there.
2. **Model files** that exist only on this computer (your own fine-tune, a LoRA or state to carry on from): for each one
   *Upload to the instance*, *Via a Hugging Face bucket* or, where there is one, *Use the standard file* the instance
   downloads itself.
3. **Datasets**: every folder the run reads (a race's, the regularisation folder and reference photos included).
4. **Settings**, with this computer's paths rewritten, are checked there and put into the Fleet's queue for that
   instance; the run starts once everything is in place.
5. **Results** are downloaded by the Fleet's rules, and then the instance is stopped, destroyed or left running.

</details>

<details><summary>How files and datasets get there</summary>

- **Uploads** are resumable and checked with sha256.
- **The bucket route** uploads to your bucket and the instance downloads from it over 16 connections. Your Hugging Face
  token stays on this computer (the instance only gets a short-lived address). A default bucket can be saved; it is shown
  to confirm each time, and asked for when there is none.
- **A dataset folder already there** and unchanged is not sent again; a changed one goes beside it.
- **A dataset from a [Hugging Face zip](RulzTrainer-Dataset-tools#datasets-from-a-hugging-face-zip-4350)** (4.35.0) is
  downloaded and unpacked by the instance itself, so nothing of it uploads from this computer.
- **An older instance:** when the instance runs an older RulZ AI Trainer than this computer, the dialog offers **Update
  RulZ AI Trainer on the instance first**.

</details>

<details><summary>After the run: stop, destroy or leave running</summary>

| Choice | What happens |
|---|---|
| **stopped** | the default |
| **destroyed** | only one this app rented, only when every run ended well and every file but the resume states is here; otherwise it is stopped and says why |
| **left running** | nothing is stopped |

A three-minute countdown with **Keep running** comes first, and nothing happens while anything runs, waits or downloads
there.

</details>

<details><summary>When a send fails, is refused, or this PC goes off (the watchdog)</summary>

- **A send that fails before its run starts** stops the instance it rented or started (it never destroys it), unless
  *Leave it running* was chosen.
- **A send that is refused** shows its reason (for example an instance that is not on your account) instead of a
  general message (4.25.1).
- **The watchdog:** with stop or destroy a small watchdog on the instance stops it after 60 idle minutes (the dialog's
  **Stop it after this many idle minutes**, 10 to 1440), so a closed computer does not keep the GPU billing. It needs the
  instance's own API key, and the send says when there is none.
- **RulZ Music Trainer:** the watchdog does not stop a machine while RulZ Music Trainer trains, races, prepares, encodes
  or renders a Try it there (4.157.0), even with this app closed: such a job counts as in use, like a run of its own.

</details>

<details><summary>A job name that is taken (4.140.0)</summary>

A job name that is taken does not fail a send (until 4.140.0 it did, at the instance's check, with the instance left
running).

- **The next free name:** when a run of that name is already queued or running, or the instance has a run of that name or
  a folder with an earlier run's files, the send takes the next free name (`my_lora_001`, `my_lora_002`, ...) before
  anything is queued, and its card and its check step say which.
- **A click made twice:** only a second send of a name whose first send is still on its way (renting, booting, uploading)
  is refused, so that it never rents a second instance.
- **The Fleet tab's *Add* and *Queue again*** do the same when the run can go to one instance only. With several instances
  that could take the run, a name taken on one of them is tried on the others as before.

</details>

<details><summary>A machine this computer never reaches stops itself (4.153.0)</summary>

A machine rented with stop or destroy carries a timer in its own start-up. When this computer does not connect within the
idle minutes chosen in the dialog (never less than 30), because it went off or lost its connection right after the rent,
the machine stops itself and the send says so.

- **When it runs:** once the trainer is installed there the watchdog takes over. The same timer runs again each time such
  a machine is started later, for as long as this computer does not connect; **Keep running** switches it off for good.
- **What counts as connected:** the Trainer being open and seeing the machine. One you start by hand and then leave idle
  keeps billing until you stop it.
- **What it never does:** it never stops a machine on which a RulZ trainer is training or testing, and it never destroys
  one: the disk of a stopped machine still bills until you destroy it.
- **What it cannot see:** other work of yours there (a terminal, Jupyter, ComfyUI). Leave the Trainer open while you do
  that.
- **No timer:** *Leave it running* and a rent from the Rent GPUs tab without a run have none, and the dialogs say so.
  They also say when the timer cannot be added to your own vast.ai template (its start command is too long, or is not a
  shell script), and when a stopped machine you start has none.

</details>

<details><summary>Command line and the full rules</summary>

`python scripts/vast/rulz_market.py search|account|templates|instances|rentals` prints the same as JSON (it only reads).
The rules all of this keeps to are in [docs/vast-send-contract.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulzTrainer/docs/vast-send-contract.md).

</details>

### Save a dataset's cache for the next instance (4.125.0)

A dataset from a Hugging Face zip has a switch, **Save cache for reuse**, on its page (and on its card in the classic
page). With it on, what an instance worked out for that dataset is saved next to the zip, and the next instance does not
have to work it out again.

*Built and tested against stand-ins; not yet tried on a real rental and a real Hugging Face upload.*

<details><summary>More details</summary>

**Saving.** After a run on vast.ai:

1. The instance packs what the run worked out for that dataset (face and body analysis, region maps, latents, text
   features) into a zip with the dataset zip's own password.
2. This computer copies it down and uploads it next to the dataset zip in the same Hugging Face repo
   (`<name>.rulzcache.zip`). The instance does not wait for the upload: it is stopped or destroyed as usual once the zip
   is copied.
3. The page then shows *Saved cache: size, date*.

**Using it.** On every later send of that dataset, the instance downloads the saved cache and puts it back before
training, so none of that work runs again. Latents are only reused with the same model, as on one machine.

**Nothing is saved when:**

- the cache did not change;
- the dataset had to go to another folder on the instance;
- a password-protected dataset's password is no longer on this computer (a cache is never uploaded unencrypted).

**Time limits.** Putting a cache back is given 20 minutes at most and saving one an hour; if either fails, the run goes
on and computes the cache as before, and the send shows a warning.

</details>

## Google Colab (5.1.0)

Train a run on a Google GPU, with free or paid compute units (Google AI Pro has some each month). Your PC packs the run into Google Drive, a notebook trains it, and your PC copies the results back.

No run on real Colab has been made yet: it was tested with stand-ins for Drive, the notebook and the trainer.

1. Install [Google Drive for desktop](https://www.google.com/drive/download/). Without it, upload the package at
   drive.google.com yourself, into `My Drive/RulzTrainer/runs`.
2. Set the run up on Train, press **Google Colab** (beside *Send to vast.ai*; in the classic UI beside *Run on*), then
   **Pack the run**.
3. When Drive has uploaded it, press **Open the notebook**. Pick a GPU under *Runtime > Change runtime type*, press
   *Runtime > Run all* and allow access to your Drive. It saves to Drive every two minutes.
4. If Colab ends the session, press *Run all* again: the run goes on from its newest state on Drive.
5. In the same window on your PC, **Copy to this PC** copies the run into the output folder.
   Without Google Drive for desktop, download `RulzTrainer/output/<job>` at drive.google.com first and
   unpack it into the `output` folder beside the package's `runs` folder.

<details><summary>Limits, and what to know</summary>

- **Colab ends sessions.** At most 12 hours at a time (up to 24 with Pro+ and compute units), sooner when idle or out of
  units. A run goes on from its newest state on Drive, so keep *Save training state* on with a save every few hundred
  steps. A configuration race and a full fine-tune keep no such state and start again.
- **Compute units.** With `RELEASE_GPU_WHEN_DONE` ticked in the notebook (the default) the session is ended as soon as
  everything is on Drive, also after a failed training, so no units go to an idle GPU.
- **Room on Drive.** The package and the results both need it (15 GB without a storage plan). When Drive is full,
  training goes on and the notebook says what could not be saved. Delete old packages in `RulzTrainer/runs` yourself.
- **Tokens.** No token or password is ever put into a package. For gated or private downloads add Colab secrets (the key
  icon in the notebook): `HF_TOKEN`, `CIVITAI_TOKEN`, and `RULZ_ZIP_PASSWORD` for a protected dataset zip. A dataset that
  came from a Hugging Face zip is downloaded by Colab itself and not copied to Drive, unless its files changed on this PC;
  with a password it is then refused. Any other dataset is in the package as plain pictures.
- **One run at a time**, on one GPU. A set of several seeds is not packed.

</details>

## Several instances at once: the fleet (3.1.0)

The **Fleet** tab treats all your running vast.ai instances as one: it queues runs on them, shows their progress and downloads the results.

**You need** what `rulz_remote.py` needs: the `vastai` CLI with your API key, and your ssh key on your vast.ai account. Start the WebUI on your computer (`python webui.py`; this tab needs no GPU), or use `scripts/vast/rulz_fleet.py` on the command line. The tab is not shown on an instance.

![The Fleet tab: the vast.ai fleet card and two instances](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/RulzTrainer/docs/screenshots/06-fleet.png)

**Something has to keep looking.** The queue, the downloads and the watches work while the WebUI on your computer runs.
With it closed, run `python scripts/vast/rulz_fleet.py daemon` instead; without either, nothing moves. Only one of them
looks at a time, the other shows what it sees.

| Part of the tab | What it does |
|---|---|
| Instance cards | One card per instance, with its run and its controls |
| Fleet queue | Gives each queued run to the first free instance |
| Dataset folder to send first | Copies a local dataset folder to the instance |
| Split a race over the instances | Deals a race's configurations over the instances |
| Automatic downloads | Fetches logs, pictures and LoRAs by your rules |
| Watches and events | Tells you when a number crosses a value |
| Past runs | Every run the fleet has seen, also after the instance is gone |

<details><summary>Instance cards</summary>

- **On a card:** its run, progress, loss, time left, cost so far, the last likeness probe, a small loss and likeness
  chart, disk and GPU, and the RulZ AI Trainer version it runs.
- **Find instances** asks vast.ai which instances are running: new RulZ AI Trainer ones join, stopped and destroyed ones
  are marked.
- **Stop run** is that instance's Stop.
- **Save now** and **Sample now** ask its run for one save, or one round of samples, after the current step; the run goes
  on. The instance's RulZ AI Trainer must be new enough to know them, else the page says so. Its answer says when it is
  done. If *No answer came back*, it may have arrived all the same: look for the new file before you press again.
- **Open WebUI** and the card's **⋮** menu: see below.
- **Takes queued runs** keeps the queue off an instance when switched off.
- **Download files** (3.39.0) fetches files of the card's run now (its running run, else its newest).
- **Region watch** folds out the run's region charts.

</details>

<details><summary>Fleet queue</summary>

- A run added here goes to the first instance with nothing running and nothing waiting in its own queue; when an instance
  finishes its run, it takes the next one. You can tie a run to one instance.
- **Settings** come from the Train tab, a config file or a past run, with changes like `steps=300` on top.
- **Files of this computer** the settings name (a sampling, turbo or merge LoRA, a model file, reference pictures, the
  regularisation folder) are listed with their sizes before anything is queued. They go to the instance's `models/sent/`
  when the run starts only after **Upload and queue** (4.69.1).
- **A past run's settings** were written by the instance, so they never upload files of this computer: a drive path in
  them is refused.

</details>

<details><summary>Dataset folder to send first, and splitting a race</summary>

**Dataset folder to send first**

- A local dataset folder is copied to the instance's `datasets` folder when it is not there yet, and the settings' paths
  into that folder are pointed at it. Model files left empty in the settings are downloaded on the instance.
- Since 3.18.0 the copy is unpacked beside the datasets and moved into place only once it is whole, with a note of what
  was sent.
- A folder changed here since (captions fixed, pictures added), or another folder of the same name, goes beside the old
  copy as `datasets/<name>_<8 hex>`, since a run there may still read the old one.

**Split a race over the instances**

- It deals a race's configurations over the instances, one part each (or the number of parts you give).
- A part with one configuration trains as a plain run with that row's settings, a part with several as a race among them.
- The parts are compared by best likeness in the run's details under Past runs.
- A relay (`race_follow`) cannot be split.

</details>

<details><summary>Automatic downloads</summary>

Each kind has its own rule: never, when the run ends, or while it runs (every 300 seconds by default).

| Kind | Default |
|---|---|
| Logs and settings, probe images | while a run goes |
| Sample images, training maps, the best LoRA | when it ends |
| Every LoRA / checkpoint | never (a LoRA is about 230 MB and a run keeps many) |

- Files land in `~/.rulz_vast/runs/<instance>/<job>`, or in the folder set with **Change save folder** (4.2.0, see
  [Previous runs](RulzTrainer-Previous-runs#save-folder)).
- Since 3.39.0 a run that had already ended when the fleet first saw it (say you opened RulZ AI Trainer after it
  finished) is downloaded by the same rules too.
- The newest training state has its own rule: see [Resume points off the instance](#resume-points-off-the-instance-4210).
- Each kind can go to this PC, to Google Drive, or to both: see [Downloads to Google Drive](#downloads-to-google-drive-5270).

</details>

### Downloads to Google Drive (5.27.0)

Files of a vast.ai run can go straight from the rented machine to a folder in your Google Drive, without passing through your PC. You choose per kind of file; this PC stays the default.

The folder is called **RulZ AI Trainer** in My Drive, with one folder per instance and run. The app sees only the files it made itself.

<details><summary>Set it up</summary>

You need your own Google project, once. It takes a few minutes in the [Google Cloud console](https://console.cloud.google.com/):

1. Make a project and enable the **Google Drive API** for it.
2. Open **Google Auth Platform**, press **Get started** and choose **External**.
3. Under **Audience**, press **Publish app**, or add yourself under **Test users**. With a test user the sign-in ends
   after 7 days and has to be made again.
4. Under **Clients**, press **Create client**, pick **Desktop app**, then **Download JSON**.
5. In RulZ AI Trainer (the new UI, in a browser on the PC it runs on), open **GPUs > Automation > Automatic downloads**,
   press **Set up Google Drive**, give it that file and press **Connect**.

Then pick **This PC**, **Google Drive** or **Both** under *Save to* beside each kind. The Download window of a run has the same choice.

</details>

<details><summary>What to know</summary>

- Sample images, training maps, the best LoRA, every LoRA and training states can go to Drive. Logs and probe images
  always stay on this PC, because the run pages read them here.
- A **training state** saved to Google Drive only cannot be used to continue a lost run on another machine. Pick *Both*
  on interruptible rentals.
- The rented machine never gets your Google sign-in. For each file it gets an address that can write that one new file.
- When Drive is full, the sign-in ended or Google cannot be reached, the Fleet waits and tries again, and says so once.
- **Destroy after run** first proves each file: the machine's checksum and Google's must match. A file that is not in
  Drive is copied to this PC, with an event. If that fails, or Google cannot be asked about its files for an hour, the
  instance is stopped, not destroyed.
- Tried on one real rental with made-up files up to 2.5 GB. The automatic destroy after an upload to Drive has only been
  tested against a pretend vast.ai and Google.
- Runs of a workflow always save to this PC, because the next steps read the files there.
- Disconnecting, or removing a run in the app, leaves its files in Drive.
- What the app does with your Google account: the [privacy policy](RulzTrainer-Google-Drive-Privacy).
- Command line: `rulz_fleet.py download --to loras=drive`, or `rulz_fleet.py pull <run> --what best --to both`.

</details>

### Datasets, LoRAs and caches from Google Drive (5.28.0)

A rented machine can download datasets, LoRAs and saved caches from your Google Drive, so your PC uploads them once and not for every rental. Connect Google Drive first, as described above. It works in the new UI.

| What | Where |
| --- | --- |
| Save a dataset as a zip, with a password if you want | The dataset's page: **Save to Google Drive**, later **Save again** |
| Use a zip you already have | Datasets: **Zip to Google Drive** |
| Keep the prepared cache for the next rental | The dataset's page: **Keep the prepared cache in Google Drive** |
| Continue training from a LoRA | Train > Adapter > Start and resume: **From Google Drive** |
| Test images with a LoRA | Test LoRAs, with an instance under *Run on* |
| Upload, download or remove files, and see what is there | GPUs > Automation: **In Google Drive** |

Then send the run with **Send to vast.ai** as usual.

<details><summary>How the machine gets a file, and who could see it</summary>

- The app makes a temporary copy of the file in the folder `Lent` of your Drive, shares it by link, and deletes it when
  the download ends. Your own file is never shared, and the machine never gets your Google sign-in.
- **Until the copy is deleted, anyone who has the link can download it.** The machine and its owner could see the link.
- Give a dataset a password if its pictures are private. The zip then cannot be opened without it, though its file names
  can still be read. The machine gets the password, because it has to open the zip. LoRAs have no password.
- If your PC goes off during the download, the copy stays shared until the app runs again and reaches Google.
- The copy takes room in your Drive while it is there.

</details>

<details><summary>What to know</summary>

- When a dataset's folder has changed since it was saved, a send uploads the folder from your PC. Press *Save again* to
  use Drive again.
- If Google keeps a file back and the same file is still on your PC, it is uploaded from there, with a warning.
- A saved cache is checked picture by picture: what belongs to changed pictures is computed again.
- The list has only files this app saved. Files you put into Drive yourself cannot be used.
- A run on your PC cannot read from Drive: download the LoRA first. A dataset zip cannot be unpacked on your PC by the app.
- LoRAs from Drive do not work in *Merge LoRAs before training*, the Fleet queue, workflows, Google Colab or SaladCloud.
- The download itself was measured on one real rental with made-up files up to 8 GB (7 to 39 MB per second). A whole
  training run with a dataset, LoRA and cache from Drive has only been tested against a pretend vast.ai and Google.

</details>

<details><summary>Watches, events and past runs</summary>

**Watches and events**

- A watch raises an event when a number goes above or below a value: the run's (loss, step, progress, cost, ...), its
  last probe's (face, body, combined, best, probes since the last improvement, ...) or the machine's (free disk, GPU
  temperature).
- It fires once per run, or with **Repeat** every time the number comes back to that side.
- Below it: what happened, newest first.

**Past runs**

- Every run the fleet has seen on any instance, with settings, probe scores, loss, time and cost. It stays after the
  instance is destroyed.
- Tick a run for its details, to download its files now, or to drop it from the list; tick two or more and click
  **Compare** to chart them together (3.39.0).
- The cloud icon on a row downloads that run's files without ticking it.

</details>

### Downloads, region watch and compare (3.39.0)

Download a fleet run's logs, pictures and LoRAs with progress shown, see its region readings, and compare runs side by side.

<details><summary>More details</summary>

- **Download by hand.** The cloud icon on a row of Past runs and **Download files** on an instance's card open one
  dialog (a run's details keep their own **Download** with the same choices): tick logs, probe images, sample
  images, training maps, the best LoRA or every LoRA, and click **Download**.
  - Only files not already on your computer at their size are fetched.
  - A run that is already being downloaded, by the WebUI or by the `daemon`, is not fetched a second time.
  - An instance that is gone says its files can no longer be downloaded.
- **Download progress.** A *Downloads* strip under the header shows each download as it goes: a bar, MB and files done,
  speed and time left, then the result for a few seconds. Downloads done by the `daemon` show too. A download that
  stops answering for a minute is shown as failed, and a dropped ssh connection now ends a download as failed
  instead of with an error.
- **Region watch.** The Monitor's region block (the region line and table, the block audit line, the sweep gap chart
  and one chart per region) is in a run's details and, folded, on an instance's card. It is read from the run's
  downloaded logs, so on a card it can be up to one download interval behind, and a run whose logs are not
  downloaded shows nothing yet.
- **Compare.** Tick two or more past runs and click **Compare**: face, body, combined likeness and loss, one line per
  run, with *Compare on one scale* as on Previous Runs, and the runs' downloaded probe images side by side at a step
  you pick; tick two images for the two-image compare. A run whose probe images are not downloaded says so.
- **Region sweeps in Compare.** Since 4.3.0 a **Region sweeps** chart follows: a region picker and Training / Held-out switches, held-out dashed,
  from each run's downloaded logs (the same chart as on Previous Runs). Runs with no downloaded sweeps are named.
- **Open downloads folder** (header) and **Open folder** (a run's details) open the folder in your file browser. It
  opens on the computer that runs the WebUI, not on the phone or other computer you browse from, so the path is
  shown too.
- **Remove (3.44.0).** Tick runs under Past runs and click **Remove**, or click **Remove and delete files** in one
  run's details. A confirmation lists each run with the MB downloaded for it and the total.
  - The runs leave the list and their downloaded folders on this computer go to the Recycle Bin; nothing on the instance
    is touched. A run that is still going or being downloaded is skipped.
  - On a network drive Windows deletes the files for good, and where there is no Recycle Bin (Linux) they are deleted
    outright.
  - **Forget this run** still drops a run and keeps its files.

</details>

### Run reports on the Fleet tab (3.41.0)

Makes the same run report (a summary picture and a PDF) for a fleet run as Previous Runs does for a local one.

<details><summary>More details</summary>

**Run report** makes the same [run report](RulzTrainer-Training-options#run-report) as Previous Runs (a summary
picture and a PDF) for a fleet run, and downloads both files to your browser.

- **Where:** on an instance's card (its running run, else its newest; hidden when the card has no run), in a run's
  details (that run), and under Past runs for every ticked run, one after another.
- **Files first:** it downloads what the run's folder on this computer lacks: the logs and settings always, the
  probe images when there are none yet, and the training maps when the run made them. The settings can arrive with
  that first download, so it looks again afterwards and fetches the maps then too.
- **When the download fails:** an instance that is gone, or a download that fails, still gives a report from the
  files already here; the notice is a warning that says why, and which parts are missing. A run with no downloaded
  folder at all gives no report.
- One report per run is made at a time, also when the WebUI is open in more than one browser tab. The files are
  written under `report/` in the run's folder in the downloads folder.

</details>

### An instance's own controls (3.17.0)

Each instance's card opens that instance's own WebUI and can update RulZ AI Trainer on it, among other controls.

<details><summary>More details</summary>

- **Open WebUI** opens that instance's own RulZ AI Trainer page in a new tab, already signed in through vast.ai's Instance
  Portal: the link carries the portal's token, as vast.ai's Open button does. The token is asked of the instance on
  each click and never kept on your computer. If the instance's portal uses https, the browser may warn about vast.ai's
  certificate, as it does from vast.ai's own button.
- **Update RulZ AI Trainer…** (in the card's **⋮** menu)
  - First it asks the instance what an update would change: the version it runs, the newest one (the `app/rulz-trainer`
    branch it was installed from), how many commits newer, files changed on the instance (by `rulz_remote.py sync`, say,
    which the update replaces), and whether the requirements changed.
  - Then it puts the newest code in place, installs the requirements when they changed (a few minutes), renews the
    WebUI's service files and restarts the WebUI.
  - It waits while a run is going, keeps the queue off the instance and holds the instance's own queue meanwhile.
  - A dropped connection does not stop it half way: `output/_update.log` on the instance says how it went. An update that
    failed or was cut off is done again, in full, the next time.
- **Reboot the instance…** (same menu) has vast.ai stop and start its container. The disk (the install, datasets,
  models, runs) is kept and the GPU stays yours. A run going there is killed without a final save; the dialog says so
  first. The fleet waits up to 15 minutes for it to come back before calling it out of reach or gone, and sends it no
  queued run meanwhile.
- **Favorite this machine…** and **Ignore this machine…** (same menu, 4.66.0) put the vast.ai machine the instance
  runs on in the shared list of favorite and ignored machines (see *Favorite and ignored machines* above), with an
  optional note. Once it is on the list, the same item takes it off again. The instance itself is not touched: it keeps
  running, billing and taking queued runs. The card's title shows **Favorite machine** or **Machine ignored**.

</details>

The fleet never rents, stops or destroys an instance; it reboots one, or updates its RulZ AI Trainer, only when you ask.
An instance's disk goes with the instance: what the download rules have not fetched by then is gone.

<details><summary>The command line</summary>

The command line does the same and is made for an AI assistant with a shell as well:

```bash
python scripts/vast/rulz_fleet.py instances --refresh      # find the running instances
python scripts/vast/rulz_fleet.py status                   # every instance, its run, the queue, the watches
python scripts/vast/rulz_fleet.py queue add --job t1 --from my_lora --set steps=300
python scripts/vast/rulz_fleet.py queue add --job race1 --config race.yaml --split
python scripts/vast/rulz_fleet.py download probes=during loras=end --every 300
python scripts/vast/rulz_fleet.py watch add avg_loss above 0.5 --note "diverging?"
python scripts/vast/rulz_fleet.py wait                     # blocks until a watch fires or a run ends
python scripts/vast/rulz_fleet.py runs --last 20           # past runs; run NAME for one, group NAME for a split race
python scripts/vast/rulz_fleet.py run NAME --delete        # drop a run, its downloaded files to the Recycle Bin
python scripts/vast/rulz_fleet.py update 1234 --check      # installed and newest RulzTrainer; update 1234 installs it
python scripts/vast/rulz_fleet.py reboot 1234              # --kill even while a run goes
python scripts/vast/rulz_fleet.py webui 1234 --open        # its own WebUI in the browser here, signed in
```

- `queue add` runs the trainer's own checks on an instance before it queues anything. When the settings name files of
  this computer, it lists them and queues nothing unless you add `--upload-local-files`, and with it prints the list
  before queuing (4.69.1); `--from` (a past run's settings) never uploads them.
- `wait` prints the events and ends, so an assistant sets watches, starts `wait` in the background and is woken when a
  number crosses its line or a run ends.
- A run the fleet starts goes through that instance's own queue, so it shows on that instance's Monitor.
- The README's *Several instances at once: the fleet* section lists every command.

</details>

<details><summary>What has not been tried on a real instance</summary>

- **As of 3.39.0:** the download dialog, live download progress and the cut-off ssh copy (tested against fake instances
  and a fake tar stream only).
- **As of 3.17.0:** Update, Reboot and Open WebUI (tested against fake instances and local git checkouts only).
- **As of 3.1.0:** sending a queued run, a split race, sending a dataset from the queue, and two or more instances at
  once. Reading an instance, the run history and the downloads were run on one real instance.

</details>

### Safe downloads, and RulZ Music Trainer instances (4.15.1, 4.12.2, 4.113.1)

Files an instance names are checked before anything is written, and instances of RulZ Music Trainer are left alone.

<details><summary>More details</summary>

- **Plain Windows file names only (4.15.1).** A file name an instance sends (download lists and archives, remote-render
  pictures, LoRA test images) must be a plain Windows file name: no `:` (which would write a hidden stream into a file
  such as `status.json`), no device names such as `CON`, `NUL` or `COM1` (with any extension), no trailing dot or space,
  no control characters.

  A download unpacks only the files the instance listed, with no symlinks. A list that breaks these rules is refused
  before anything is written, and a destroy after a send then stops the instance instead.
- **Instances of RulZ Music Trainer (4.12.2).** Finding running instances and picking one for a command skip instances
  that RulZ Music Trainer set up (a `rulz-music-` label or `RULZMUSIC_` settings), so the two apps can share one vast.ai
  account without taking each other's instances.
- **A broken download never damages a file you have (4.113.1).** Each downloaded file is written into a hidden
  `.rulz_partial-...` folder inside the downloads folder and moved over the old file only once it is complete, so a
  connection that drops in the middle of a file leaves the old file as it was (files that finished are kept).
  - If the old file is open in another program and cannot be replaced, the complete copy stays in that hidden folder and
    the error says where.
  - Leftover hidden folders from a crashed download are removed on the next one.
  - Files the instance no longer has are not counted as downloaded, and a LoRA test with a missing image is pulled again
    next time.
- **A damaged Fleet state file (4.113.1).** The Fleet keeps a backup of its state (`state.json.bak`) after every
  change. If `state.json` is cut short or damaged, the backup is used and the damaged file is kept as
  `state.json.corrupt-<time>`. If neither can be read, the Fleet refuses every change, look and daemon round and says
  which file to fix, rather than starting over with an empty queue.

</details>

## Samples and probes on your PC (3.37.0)

A run on vast.ai can hand its sample pictures and likeness probes to a GPU in your own computer, so training on the instance does not pause for rendering.

1. Open the Fleet tab of the WebUI **on your computer** and pick a GPU on the instance's card.
2. Turn on **Render on this PC**.
3. Keep the local WebUI open for the run: the helper stops when it closes.

Both must run the same RulZ AI Trainer version. Not yet run on a real instance or GPU as of 3.37.0 (tested with fake renderers and connections only).

<details><summary>How it works, and what always renders on the instance</summary>

- **The helper** connects to the instance over ssh, renders each round with the trainer's own renderer and sends the
  pictures back.
- **The card's status line** shows Connecting, Preparing, Ready, Rendering, Not ready, Stopped or Error, with the GPU,
  the rounds done and the last render time.
- **LoRA copy:** the helper copies each round's LoRA over 4 connections at once (3.39.1), and its log shows how long each
  step of a round took.
- **Scoring:** probes are scored when their pictures come back, at most one probe interval late, and a best checkpoint
  saves the weights that were scored.
- **Always on the instance:** step 0, the final samples and the final probe. So are MiniMax H3 sample clips that start
  from a first or last frame, or from reference pictures, because those pictures are files there.
- **First probe:** the first probe handed out renders on both machines, and probes stay on the instance if the two scores
  differ by more than `likeness_noise_band`.

</details>

<details><summary>When the instance renders a round itself</summary>

The instance never waits on your computer. It renders a round itself:

- when the helper is late. For samples that is 90 seconds or three times its own render time for that many pictures,
  whichever is longer; a probe has until about the next probe is due, 1.5 times the time between the last two probes,
  since 3.39.1;
- when the helper's heartbeat is older than 30 seconds;
- after two misses in a row (then for the rest of the run);
- when the two installs differ (**Not ready**).

</details>

<details><summary>Models and settings</summary>

- **Sampling model (samples only)** renders samples with another model, for example a distilled one. For probes on a
  distilled model, set `sample_model_path` in the run itself.
- **Model files:** the helper needs the run's model files on your computer. Files the instance downloaded from Hugging
  Face are downloaded the same way, other files are matched by name and size under the models folder. The text encoder is
  not needed.
- **Off:** `remote_render: off` in a run turns it off. It is not used in a configuration race, a fine-tune or with
  `multi_gpu`.

</details>

<details><summary>Several GPUs (3.52.0)</summary>

Pick more than one GPU in the card's list and each round's pictures are split between them. Not yet run on real GPUs as
of 3.52.0.

- The model loads once on each GPU, one GPU after another; the round's LoRA is fetched once.
- Probes go to the GPUs in a fixed even split, samples by each GPU's measured speed, and the pictures go back in their
  own order.
- A GPU that fails, runs out of memory or stops answering is left out for the rest of the run (the status line names
  it), and its pictures go to the other GPUs once if that still fits the round's deadline; otherwise the instance
  renders the round.
- A GPU that cannot load the model is skipped. If every GPU drops out, the helper loads the model on all of them again.

</details>

## From your phone or another computer (Tailscale)

Start the WebUI with Tailscale and it opens on your own phone and laptops. Only devices logged in to your tailnet can open it.

**You need** Tailscale installed and logged in, and HTTPS certificates turned on for the tailnet.

| Where | How to start it |
|---|---|
| Launcher (1.13.0 or newer) | turn on *Tailscale remote access* on RulZ AI Trainer's page and press **Launch** |
| Windows | double-click `run_webui_tailscale.bat` |
| Linux | `./run_webui.sh 7870 127.0.0.1 tailscale` |

The address is `https://<machine>.<tailnet>.ts.net:7870`. The tray icon's menu has **Open Tailscale address** (the address is also in the log, tray icon > **Open log**).

<details><summary>More details</summary>

- It runs `tailscale serve`, so the WebUI stays on `127.0.0.1` and Tailscale publishes it over HTTPS.
- Remote browsers get no native *Browse* buttons (those dialogs would open on the training machine's screen): type paths,
  or use the in-page file browser and the dataset upload.

</details>

## A job keeps running without the page

Closing the browser tab doesn't stop training; open the page again and it reconnects.

<details><summary>More details</summary>

Training is its own process. Closing the tab, opening the WebUI from another device or restarting the WebUI does not stop
it; the page reconnects to the running job (the classic UI opens on the Monitor).

The Monitor's *Log & files* view (*Saved files*) downloads straight to the computer you are browsing from:

- any LoRA the run has saved (pick it in the dropdown), or all of them as one zip;
- the logs and settings as a zip;
- every probe or sample image as a zip.

**Previous Runs** offers the same downloads for earlier runs.

</details>
