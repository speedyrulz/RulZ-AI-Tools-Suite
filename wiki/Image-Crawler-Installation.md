# Installing RulZ Image Crawler

## With the launcher (recommended)

Click **RulZ Image Crawler** in the launcher and **Install**; it sets up Python, the app, its browser and the 9.7 GB vision model.

<details>
<summary>Show the steps</summary>

1. Open the **RulZ AI Tools Suite** launcher and click **RulZ Image Crawler**.
2. Click **Install**. Keep **llama.cpp (CUDA 13 build)** ticked unless you already use LM Studio (see below).
3. Wait for the setup to finish. It does these steps for you, and you can watch them in the progress area:
   - installs **Python** first if your PC doesn't have it. It needs Python 3.11 or newer: if your PC only has an
     older one, the launcher installs Python 3.12 as well (launcher 1.12.0 and newer). An old Python installed for
     all users stays first, though; then the install stops and shows how to remove it,
   - makes a private Python environment for the app (a `.venv` folder inside the app's folder), so it doesn't
     interfere with anything else on your PC,
   - installs the app and the **Chromium** browser it uses to open websites (about 150 MB),
   - downloads the **AI model** (about **9.7 GB**). This is the slow part: on a fast connection it takes 10 to 20
     minutes,
   - downloads **llama.cpp**, the program that runs the model on your graphics card (about 700 MB).
4. Click **Launch**.

If the model download is interrupted (the internet drops, the PC goes to sleep), use **⋯ ▸ Repair (run setup
again)**. It carries on from where it stopped instead of starting over.

**Updates** show up as an **Update** button on the app's card. An update only fetches the app's own files (just the
changes when Git is installed); the model and llama.cpp are kept.

</details>

### Already have LM Studio?

The app can use the llama.cpp that comes with LM Studio instead of its own copy. Untick
**llama.cpp (CUDA 13 build)** when installing. If the app later says no llama-server was found, reinstall with the
option ticked.

## What goes where

Everything lives in the app's folder (by default `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Crawler`):

| Folder or file | What's in it |
| --- | --- |
| `output\` | The pictures each search saved, one folder per search |
| `image_detection\LLM\` | The AI model (9.7 GB) |
| `image_detection\data\` | The model's remembered answers, which make pictures it checked before instant |
| `llama.cpp\` | The program that runs the model |
| `.venv\` | The app's own Python environment |
| `logs\` | Log files, useful when something goes wrong |
| `checklists.json` | Your saved checklists |
| `queue.json` | The search queue |
| `fingerprints.json` | Fingerprints of older saved pictures, so each is worked out only once. Safe to delete |
| `sessions\` | Your saved sign-ins, one file per site. Keep this folder private: the files can sign in as you |
| `export_settings.json` | The saved options and caption prompt of the training dataset export |

Some of these appear only once you use the feature they belong to.

Chromium goes in Playwright's shared folder, `%LOCALAPPDATA%\ms-playwright`.

**Uninstall** (in the ⋯ menu) moves the app's whole folder, **including `output\`, your saved checklists, the queue and
your saved sign-ins**, to the Recycle Bin. Before you uninstall, move these out of the folder:

- any pictures in `output\` you want to keep
- `checklists.json`, if you saved checklists

## By hand (without the launcher)

For people comfortable with a command prompt: the
[README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-image-crawler/README.md#install) has
the exact commands.
