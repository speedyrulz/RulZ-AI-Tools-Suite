# Workflows (preview)

A workflow runs several RulZ apps one after the other, without their windows: it collects pictures, lets you look at them,
prepares and captions them, checks the dataset, trains a LoRA and tests it. You set it up once, approve it, and it works in
the background, also while the launcher is closed. It stops and waits for you where you asked to look.

**This is a preview** (launcher 1.53.0). The window and everything behind it are new and have not yet been tried with real
models. Everything runs on this PC; renting a vast.ai machine comes in a later version.

## Turning it on

1. Open the launcher's **Settings** and turn on **Workflows (preview)**.
2. A **Workflows** button appears in the top bar. It opens the Workflows window.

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

## While it runs

- **Runs** lists every run: running, waiting for you, and finished.
- A run's page shows each step, what happened, and the buttons that fit: **Pause**, **Resume**, **Stop**, **Close**.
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

The result page shows the best save and strength, the test pictures in a grid, and for each save its scores (Face, Body and
Combined) when you gave reference photos. **Open in RulZ AI Trainer** opens the training, and **Use these settings again**
fills in a new workflow with the same choices.

Each run keeps its files in its own folder, under the folder set in **Where new runs are saved**.
