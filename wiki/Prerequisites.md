# Prerequisites

Some apps need other programs: **Python**, **FFmpeg**, **Git**, an **NVIDIA GPU** or **.NET Framework**. Each app's page
lists what it needs and whether each one is found. RulZ Image Crawler, for example, needs Python and an NVIDIA GPU with
about 12 GB.

For the apps' CUDA 13 builds the GPU needs driver 580 or newer and a GTX 16-series, RTX 20-series or newer card.

The launcher checks these five and no others:

- **Settings** lists all five under *Tools on this PC*, each marked found or missing.
- An app's page and its install dialog list the ones that app needs.
- An item marked *(optional)* is not needed to run the app. Git, for example, only lets the launcher update a source app
  with `git pull`. Installing an app never installs an optional item along the way, but you can still press its
  **Install** button.

| Prerequisite | What the launcher looks for | Installed by the launcher |
| --- | --- | --- |
| **Python** | `python` on PATH, version 3.10 or newer; some apps need a newer one (see below) | Yes, Python 3.12 |
| **FFmpeg** | Both `ffmpeg` and `ffprobe` on PATH | Yes |
| **Git** | `git` on PATH | Yes |
| **NVIDIA GPU** | `nvidia-smi` answers, with driver 580 or newer and a card of compute capability 7.5 or higher, that is a GTX 16-series, RTX 20-series or newer (CUDA 13). A card whose compute capability the driver does not report passes on the driver check alone | No: a driver has to be installed by hand |
| **.NET Framework** | .NET Framework 4.8, which Windows 10 and 11 include | No: run Windows Update, or install it by hand |

Some apps need a certain Python version, and the launcher says so on their page:

| App | Python it needs |
| --- | --- |
| RulZ AI Trainer, RulZ Music Trainer | 3.10, 3.11 or 3.12 |
| RulZ Image Crawler, RulZ Model Library, RulZ AI Trainer Optimizer, RulZ Huggingface Manager | 3.11 or newer |
| RulZ LLM Trainer | 3.12 or newer |
| RulZ Pose and Body Match | 3.12, 3.13 or 3.14 |

The Microsoft Store's `python` stand-in does not count. When no usable `python` is on PATH, a per-user python.org
install that is not on PATH is found too.

## Automatic installs

When you install an app, any missing prerequisites it needs are installed first with **winget**, Windows' package
manager (Python, FFmpeg and Git only). Windows may ask for permission.

- Python is installed for your user with *Add to PATH* so the apps can find it.
- The install dialog shows a tick box, *Install ... automatically first*, which you can clear to skip this.
- A prerequisite marked *(optional)* is left alone.
- You can also press **Install** next to a missing prerequisite in Settings, on an app's page or in the install dialog,
  without installing an app.

## When winget can't do it

Some things winget can't install, such as a GPU driver, or anything on a PC without winget. For those the launcher
opens a step-by-step guide with a **Check again** button, and the app's install waits until the prerequisite is
found.

- The book button next to a missing item opens the same guide at any time.
- If a prerequisite is still missing after the automatic install, the install stops and the guide opens.
- The checkbox **Install without ...** (it names what is missing) in the install dialog lets you go on without a
  required prerequisite.

Checking again re-reads PATH, so programs installed while the launcher is open are found without restarting it.
Results are reused for a minute; **Check again** and an install look again. If a Python that is too old for
the app is found, the guide says to uninstall the old one after installing the new one.

## Things the launcher does not check

Some apps need more than these five. The launcher does not check or install them; the app's page (*Good to know*)
says so:

- **ComfyUI, already installed.** [RulZ ComfyUI Launcher](ComfyUI-Launcher) works with one in a WSL 2 distro or on
  Windows itself. [RulZ Model Merger](Model-Merger) needs one on Windows with its venv (by default `C:\ai\ComfyUI`), and
  no WSL.
- **WanGP and its models, about 55 GB**, for [RulZ Video Upscaler](Video-Upscaler). The app installs them itself after
  your yes, or uses the WanGP you have.
- **A llama.cpp build with `llama-server.exe`**, for [RulZ LLM Suite](LLM-Suite) (set in the app under Settings, Engine).
  [Rulz Training Captioner](Training-Captioner) and [RulZ Image Crawler](Image-Crawler) offer a llama.cpp download as an
  optional part of their install.
  RulZ LLM Suite can also run models with Basalt on RTX 50-series cards; it [installs that itself](LLM-Suite-Basalt).
- **Tailscale**, for the phone apps and for RulZ AI Trainer's *Tailscale remote access* launch option.
