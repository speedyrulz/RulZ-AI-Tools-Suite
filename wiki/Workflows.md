# Workflows

A workflow runs several RulZ apps one after the other, without their windows: it collects pictures, lets you look at them,
prepares and captions them, checks the dataset, trains a LoRA and tests it. You set it up once, approve it, and it works in
the background, also while the launcher is closed. It stops and waits for you where you asked to look.

Everything can run on this PC. The captions, the training and the test can also run on
[rented vast.ai machines](#training-on-a-rented-machine), within a spending limit you type.

![Setting up a workflow](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/workflows-setup.png)

## Opening it

The **Workflows** button in the launcher's top bar opens the Workflows window. To hide the button, turn off **Workflows** in the
launcher's **Settings**; a workflow that runs goes on. Before launcher 1.65.0 this was a preview that you had to turn on there.

The apps a workflow uses must be installed: Image Crawler 1.17.0, Image Preparer 0.12.0, Training Captioner 2.7.0 and
RulZ AI Trainer 4.165.0 or newer (4.167.0 for the scores on the result page).

To crop around words, first add a picture in RulZ Image Preparer and open **Auto crop** once, so that it can
[set itself up](Image-Preparer-Auto-Crop#setting-it-up). In a workflow, cropping around words needs an NVIDIA
graphics card.

## The steps

| Step | App | What it does |
| --- | --- | --- |
| Collect | Image Crawler | Collects pictures from a website or a folder |
| Look at the pictures | (you) | Optional: untick the pictures you do not want |
| Prepare | Image Preparer | Crops and cleans the pictures |
| Caption | Training Captioner | Writes a caption for each picture, with your trigger word |
| Look at the captions | (you) | Optional: correct captions |
| Check | RulZ AI Trainer | Checks that the dataset is good enough; it may ask you to look. You can then correct captions or leave pictures out, and the dataset is made again |
| Train | RulZ AI Trainer | Trains the LoRA with a training config you saved in the Trainer |
| Test | RulZ AI Trainer | Makes test pictures of each save at several strengths, and scores them against reference photos |

## Training on a rented machine

In the **Train** step, set **Where** to **vast.ai** (launcher 1.62.0 and RulZ AI Trainer 5.26.0 or newer, with your vast.ai key
set up). The training and its test then run on one rented machine. The **Caption** step has the same choice (launcher 1.64.0 and
Training Captioner 2.15.0 or newer) and rents a machine of its own, before the training. The other steps stay on this PC.

- **You decide what may be rented:** the GPU, the highest price per hour, the hours, the disk, the most for sending and
  fetching data, and how long to look for a machine. Machines on your ignored list are never rented; a favorite comes first
  when it costs at most 15% more.
- **For captioning you also choose the model.** The rented machine downloads it. Its name says which graphics card and how much
  disk it needs: a larger model needs a larger **Disk** than the 60 GB that are filled in. Before anything is rented the step
  says when the disk or the card is too small.
- **You type a spending limit** for each workflow when you approve it. Nothing is rented that could go past it while it runs.
  With two machines it has to cover both at their most expensive. A second captioning machine, after a **Stop** and **Resume** or
  in place of one that was too slow, may use money that was meant for the training; the training is then refused, and the limit still holds.
- **A machine with a slow connection is replaced**, for captioning and (Trainer 5.35.0 or newer) for training. What vast.ai lists is
  not always what a machine really gets. The run page shows how much of the model is there. When the download would take far too
  long, the machine is deleted and another one is rented, twice at most and within your limit. The page names the slow machine, so
  you can ignore it. A training that has begun is never ended for this.
- **For captioning, smaller copies of the pictures leave this PC**, under numbers instead of their file names, with the prompt and
  the trigger word.
- **The machine ends by itself.** It has its own timer, so it stops when its hours are used up, even when this PC is off. In the
  first minutes only this PC can stop it: keep it on until the run page says that the machine's own timer runs.
- **It is deleted once every file is on this PC.** If a file is missing, it is stopped instead. A stopped machine's disk still
  costs money each day, on top of your limit, until you delete it. The run page says how much, and offers **Save the files** and
  **Delete anyway**. A captioning machine is started again on vast.ai's own **Instances** page, one of the Trainer on its
  **Rent GPUs** tab.
- **After its hours are used up**, a machine you start again runs for 30 minutes, to save its files, and then stops itself.
- **When vast.ai does not answer**, the run page says that it is not known whether a machine was rented. Look on vast.ai, then
  answer there. Nothing else is rented before that.

**Runs** shows which workflow still has a machine. The launcher's **Rentals** page shows all your machines.

### What has not been tried yet

Tried on real vast.ai machines: a training with its test to the end, a **Stop** and a **Resume** in the middle of a training, and the
Captioner's part by itself, including the replacement of a slow machine and a machine whose hours ran out. All those machines
were deleted by themselves.

Tested only against a pretend vast.ai so far:

- a whole workflow that rents a machine for the captions and another one for the training;
- captioning on a rented machine started from the Workflows window;
- a training machine whose hours run out;
- the replacement of a training machine that is too slow;
- a machine that is stopped instead of deleted because a file is missing.

Look at the launcher's **Rentals** page after your first runs with a rented machine, to see that none is left.

## While it runs

![A running workflow](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/workflows-run.png)

- **Runs** lists every run: running, waiting for you, and finished.
- A run's page shows each step, what happened, and the buttons that fit: **Pause**, **Resume**, **Stop**, **Close**.
  **Close** asks first: a closed run cannot be started or resumed again.
- When a step fails, **Why it stopped** on the run's page shows the error, the last 60 lines of that step's log and what the
  launcher noted about it. **Copy report** copies all of it, **Open folder** opens the step's files. Your user folder, logins and
  anything that looks like a key are hidden. Other folders, web addresses and captions are not, so look the text over
  before you share it.
- What you untick or type while a step waits for you is kept until you press the button, also when you close the window or the
  launcher. After 90 days without a change it is dropped.
- When a step waits for you, a Windows notification says so while the launcher runs (also from the tray).
- **Keep this PC awake while a workflow works** (in the Workflows window's settings, on by default) stops Windows from going
  to sleep by itself while a step runs. Closing the lid or pressing the sleep button still puts it to sleep.
- While a workflow uses an app, the launcher's **Clean up**, **restore of settings** and the app's **Stop** button leave that
  app alone and say which workflow uses it.

## Close anyway

If a stop or close could not end everything for certain, the run page says **Not stopped for certain** and lists what may
still run, with each program's process number. **Close again** tries once more. **Close anyway** marks the run closed so
another workflow can start, but ends nothing more: those programs keep running and using the GPU until they finish or you end
them in Task Manager.

## The result

![The result of a workflow](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/docs/screenshots/workflows-result.png)

The result page shows the best save and strength, the test pictures in a grid, and for each save its scores (Face, Body and
Combined) when you gave reference photos. **Open in RulZ AI Trainer** opens the training, and **Use these settings again**
fills in a new workflow with the same choices.

Each run keeps its files in its own folder, under the folder set in **Where new runs are saved**.
