<p align="center">
  <img src="src/renderer/src/assets/logo.png" alt="RulZ" width="420">
</p>

# RulZ AI Tools Suite

One Windows launcher for all the RulZ apps. Browse every app with its screenshots and guide, install it with one
click, keep it up to date and start it, all from one window.

| Dark (default) | Light |
| --- | --- |
| ![The launcher's home page in dark mode](docs/screenshots/home-dark.png) | ![The launcher's home page in light mode](docs/screenshots/home-light.png) |

## Install

1. Download `RulZ-AI-Tools-Suite-Setup-<version>.exe` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases/latest) and run it.
2. Click an app and press **Install**. If it needs Python, Git, FFmpeg or another program, the launcher installs it
   first or shows you how.

The launcher keeps itself and your apps up to date. How to use it, and a guide for every app, are in the
**[wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki)**.

## The apps

Each name opens the app's guide in the wiki.

| App | Category | What it does |
| --- | --- | --- |
| [RulZ AI Trainer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/RulzTrainer) | AI Training | Trains LoRAs for image and video models (Krea 2, Qwen-Image, FLUX, Z-Image, Wan 2.2, LTX and more) with a guided WebUI, on your GPU or on rented vast.ai GPUs |
| [RulZ Music Trainer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Music-Trainer) | AI Training | Trains music LoRAs (ACE-Step 1.5 and Stable Audio 3) and plays every sample it makes |
| [RulZ AI Trainer Optimizer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Trainer-Optimizer) | AI Training | Suggests starting settings for a character LoRA, reads finished runs and suggests fixes. Needs no GPU |
| [Rulz Training Captioner](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Training-Captioner) | AI Training | Writes captions for training images with a vision model on your GPUs or a rented one |
| [RulZ Image Preparer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Preparer) | AI Training | Cleans up training images (noise, JPEG damage, dark shadows) and crops them to what you describe |
| [RulZ Huggingface Manager](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/HF-Manager) | AI Training | Manages your Hugging Face repos and buckets, and sends models to a vast.ai instance |
| [RulZ Model Library](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Library) | AI Training | Lists every model file on your PC, finds duplicates and damaged copies, and renames, moves or deletes them safely |
| [RulZ Image Organizer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Organizer) | Images | Groups the faces in your photo library by person and searches it, fully offline |
| [RulZ Image Tournament](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Tournament) | Images | Finds your favourite picture, two at a time |
| [RulZ Image Crawler](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Crawler) | Images | Saves the pictures from a website or folder that match your description |
| [RulZ Image Grid](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Grid) | Images | Lays pictures out in a labelled grid and saves it as one image |
| [RulZ Simple Video Clip Extractor](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Clip-Extractor) | Video | Cuts frame-accurate clips, losslessly or with NVENC, and repairs lens distortion |
| [RulZ LLM Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/LLM-Suite) | LLM | Runs local language models with llama.cpp: chat, tools, writing, reverse engineering and an API server |
| [RulZ Coding Agent](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent) | LLM | Describe an app in plain English and a local model builds it |
| [RulZ ComfyUI Launcher](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Launcher) | ComfyUI | Starts and stops ComfyUI servers that run inside WSL |
| [RulZ Model Merger](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Model-Merger) | ComfyUI | Merges, bakes and quantizes models through ComfyUI and compares the results in sample grids |

Two phone apps go with them. They are not installed by the launcher: press **Coding Agent for Android** or
**Writer for Android** on its home page and scan the QR code with your phone.

| Phone app | What it does |
| --- | --- |
| [RulZ Coding Agent for Android](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Coding-Agent-Android-App) | Follow and steer RulZ Coding Agent from your phone |
| [RulZ Writer for Android](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Writer-Android-App) | Write in RulZ LLM Suite's Writing mode from your phone |

Every app's source is in [`apps/`](apps), one folder each, and builds and runs on its own.

## For developers

To run the launcher from source, double-click `install.bat` (needs Node.js 22 or newer), then `run.bat`.

```
npm install
node node_modules/electron/install.js   # first time only: downloads Electron
npm run dev          # run with hot reload
npm test
npm run build:win    # installer in dist/
```

Building, the code layout, releasing an app and adding a new one are in
[Development and Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Development-and-Releases).

## License

Open source under the [MIT License](LICENSE). Each app in `apps/` carries its own MIT license file too.

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).
