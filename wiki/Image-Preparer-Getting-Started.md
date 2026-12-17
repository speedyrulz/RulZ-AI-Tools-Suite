# Getting Started

## Install with the launcher (recommended)

Click **RulZ Image Preparer** in the launcher (under **Datasets**) and **Install**.

<details>
<summary>Show the steps</summary>

1. Open the **RulZ AI Tools Suite** launcher and click **RulZ Image Preparer** (under **Datasets**).
2. Click **Install** and wait. The launcher:
   - installs **Python** first if your PC doesn't have it,
   - downloads the app,
   - makes a private Python environment for it (a `.venv` folder inside the app's folder), so it doesn't
     interfere with anything else on your PC,
   - installs the parts the app needs (PySide6, OpenCV and NumPy, about 250 MB).
3. Click **Launch**.

The AI parts are **not** installed at this point. You only need them for **Best quality (AI)** mode and
[Auto crop](Image-Preparer-Auto-Crop), and the app offers to set them up the first time you use them (see
[below](#setting-up-best-quality-ai-mode), and [Auto crop's setup](Image-Preparer-Auto-Crop#setting-it-up)).

> RulZ Image Preparer is in launcher version **1.7.0** and later. If you don't see it, update the launcher first
> (see [Settings and Launcher Updates](Settings-and-Launcher-Updates)).

**Updates** show up as an **Update** button on the app's card. The AI parts you set up are kept.

The app is installed in `%LOCALAPPDATA%\Programs\RulZ AI Tools\RulZ Image Preparer` unless you changed the
launcher's install folder.

</details>

## Run it from source (without the launcher)

For people comfortable with a command prompt. You need Python 3.10 or newer.

1. Get the app's files. The branch
   [`app/image-preparer`](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/app/image-preparer) holds just this
   app, so you can clone it on its own:
   ```bash
   git clone -b app/image-preparer --single-branch https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git "RulZ Image Preparer"
   ```
   (The same files are in
   [apps/RulZ-Image-Preparer](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Preparer)
   in the main repository.)
2. Double-click **`Launch RulZ Image Preparer.bat`**. The first time, it makes the `.venv` folder and installs the
   parts the app needs, then starts the app. After that it starts straight away.

Or do the same by hand, in the app's folder:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py
```

To install the AI parts by hand too, instead of from inside the app, also run
`.venv\Scripts\python -m pip install -r requirements-ai.txt`. For [Auto crop](Image-Preparer-Auto-Crop) also run
`.venv\Scripts\python -m pip install -r requirements-ai.txt torchvision` and then
`.venv\Scripts\python -m pip install -r requirements-crop.txt`, in that order. The model files still download from
inside the app.

## First run

1. Click **Add images** and pick some pictures, or **drag pictures or whole folders** onto the window. Folders are
   searched all the way down, including subfolders.
2. Move the three sliders at the top. The thumbnails update as you go (they only show color noise removal and
   painted shadow areas; see
   [why](Image-Preparer-Comparing-and-Saving#thumbnails-only-show-color-noise-and-shadows)).
3. Click a picture to see it full size, before and after.
4. Click **Save all…** and pick a folder.

On the very first start, all three sliders are at 0, so nothing is changed until you choose a setting. After that the app remembers
your slider values.

## Setting up Best quality (AI) mode

The first time you pick **Best quality (AI)**, the app offers to install PyTorch for your GPU and the FBCNN model.

<details>
<summary>More details</summary>

The first time you click **Best quality (AI)** next to the JPEG slider, a window called **Set up Best quality
mode** lists what it needs:

| What | Size | Where it goes |
| --- | --- | --- |
| **PyTorch with NVIDIA GPU support** (CUDA 13 build) | about 3 GB to download, more once unpacked | The app's own `.venv` folder |
| **The FBCNN JPEG model** (`fbcnn_color.pth`) from [github.com/jiaxi-jiang/FBCNN](https://github.com/jiaxi-jiang/FBCNN) | 288 MB | `%LOCALAPPDATA%\RulZ\Image Preparer\models` |

Click **Set up**. Installing PyTorch takes several minutes; you can watch its messages in the window. The model
download then shows a progress bar. When it's done, the app checks the model file's size and checksum, so a broken
download is never used.

If something fails, the button changes to **Try again**. **Cancel** (or Esc, or closing the window) stops the setup, including a download in progress, and keeps
**Balanced** mode. If PyTorch was only half installed when you stopped, the app notices and offers the setup again.
Setup only does the parts that are still missing, so trying again doesn't download PyTorch twice. If it keeps
failing, see [Troubleshooting](Image-Preparer-Troubleshooting#the-ai-setup-fails).

After setup, the app loads the model in the background so your first AI preview doesn't wait for it.

</details>
