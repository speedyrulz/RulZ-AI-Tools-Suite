# Troubleshooting

## The AI setup fails

The setup window shows what went wrong, and **Try again** carries on with what's still missing.

<details>
<summary>Show the messages</summary>

The **Set up Best quality mode** window shows what went wrong, and **Try again** carries on with whatever is still
missing.

| Message | What to do |
| --- | --- |
| *Installing PyTorch failed - see the messages above* | Read the last lines of the messages in the window. The usual causes are listed below this table. |
| *Download failed: …* | The model download was interrupted or blocked. Check your internet connection and click **Try again**; it carries on where it stopped (288 MB in all). |
| *Download failed: fbcnn_color.pth didn't match the expected file (size/checksum)* | The download was damaged on the way. Click **Try again**. |
| *The folder for the AI model could not be made* | The message names the folder. It can't be made there: often it (or a folder above it) is a link to a drive that isn't connected, or you have no permission. Fix that, then click **Try again**. |
| *PyTorch installed but can't be loaded* | Close the app, start it again and pick **Best quality (AI)** again. |
| *These packages can't be added to the packaged app* | Only for a packaged `.exe` copy of the app: the AI mode needs the app installed from source (the launcher does this). |

Common reasons PyTorch won't install:

- **Not enough disk space.** PyTorch is about 3 GB to download and takes more once unpacked. Free up space on the
  drive the app is installed on.
- **The internet connection dropped,** or a firewall or antivirus blocked `download.pytorch.org`. Click **Try
  again**.
- **Antivirus locking files** while they're unpacked. Try again, or pause the antivirus for the install.
- **A Python version PyTorch doesn't support yet.** If the messages say *No matching distribution found for
  torch*, install a current Python 3 version from [python.org](https://www.python.org/), then use **⋯ ▸ Repair**
  in the launcher.

If it still won't install from inside the app, you can install it yourself. Open a command prompt in the app's
folder and run:

```bash
.venv\Scripts\python -m pip install -r requirements-ai.txt
```

Then restart the app and pick **Best quality (AI)** again; it only downloads the model.

</details>

## Best quality (AI) is very slow

About 1 second for a 2-megapixel picture and 6–8 seconds for 24 megapixels is normal on a recent NVIDIA card. If
it's much slower, the model is probably running on the **processor (CPU)** instead of the graphics card (about a
minute per megapixel). Since version 0.8.0 the editor and Save all say so: *It runs on the CPU and is very slow
(minutes per picture)*. That happens when:

- **There's no NVIDIA graphics card**, or it's older than the GeForce 20-series. Use **Balanced** instead.
- **The NVIDIA driver is too old** for the CUDA 13 version of PyTorch the app installs. Update the driver from
  [nvidia.com/drivers](https://www.nvidia.com/drivers) or the NVIDIA app, then restart the app.
- **PyTorch was installed without GPU support** (for example by hand without `requirements-ai.txt`). Install it
  again with the command above.

If you have more than one NVIDIA card, the app uses the newest one (and, among equals, the one with the most
memory).

## *Couldn't process: …* when using Best quality

- **Out of memory** (the message mentions *CUDA out of memory*): the graphics card is full. Close games, other AI
  apps and models loaded elsewhere, then open the picture again.
- *The AI JPEG model isn't set up yet*: pick **Best quality (AI)** again to run the setup, or switch to
  **Balanced**.

The app doesn't keep retrying the same settings after an error; move a slider or reopen the picture to try again.

## Remove brush problems

A picture that can't be filled is never saved with the mark still in it.

<details>
<summary>Show the problems and fixes</summary>

| Problem | What to do |
| --- | --- |
| *Installing onnxruntime failed* or *Download failed: …* in **Set up the Remove brush** | Check your internet connection and free space, then click **Try again**. An interrupted download carries on where it stopped (209 MB in all). |
| *The Remove brush isn't set up on this PC yet…* | Choose **Remove** in the editor, or click **Set up…** there, and finish the setup. |
| *The Remove brush's model file is damaged…* | Set the brush up again; it downloads a new file. |
| *The Remove brush's model file can't be read right now…* | A virus scanner or another program may be holding it. Try again in a moment. |
| *onnxruntime, which the Remove brush needs, can't be started…* | Install the [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist), then start the app again. |
| *There isn't enough free memory to fill the painted areas…* | It takes about 1.3 GB. Close other programs and try again. |
| *More than 60% of the picture is painted with the Remove brush…* | **Undo** or **Erase**: the rest of the picture is needed to work out what goes there. |
| *There is nothing visible left around the area…* | The picture around the paint is see-through or painted too. Paint less. |
| *The file has changed since you opened it here…* | Go back to the main screen and open the picture again. |
| The mark still shows faintly, or its outline | Paint wider than the mark. |
| The filled area is smeared or looks wrong | What was hidden is made up, and patterns or large areas are hard. **Undo**, and try smaller strokes. |

</details>

## A card says "Can't read this file", or *Couldn't open: …*

The file is damaged or empty (the message then says *the file is empty*, often from a download or copy that
didn't finish), or isn't really the picture type its name says (for example a video renamed to `.jpg`).

A few unusual kinds of TIFF can't be read either (see the file formats below): save them again as an ordinary
16-bit TIFF or a PNG. The same goes for a JPG with a side over 65,500 pixels: convert it to PNG.

Files in formats the app doesn't read (for example GIF, JPEG XL or RAW camera files) aren't added to the list
at all. Convert them to JPG, PNG or TIFF first. See
[File formats](Image-Preparer-Comparing-and-Saving#file-formats).

## A card says HEIC or AVIF pictures need a package

The message is *HEIC pictures need the package pillow-heif, which is missing or too old: close the app, then start
it with "Launch RulZ Image Preparer.bat" or press Repair in the RulZ launcher. Both install it.* For AVIF it names the
package **Pillow**. Other pictures work as before.

- **Installed with the launcher:** close the app, then click **Update** if the card shows it, or use **⋯ ▸ Repair**.
- **Run from source:** close the app and start it with `Launch RulZ Image Preparer.bat`. You need an internet
  connection. If the install fails, the app starts without the package.

## A card says **Not found** or **Changed**

- **Not found:** the file isn't at its path now. Put it back or connect its drive, then switch to another window and
  back. Its settings are kept. To drop it from the list, select it and press **Delete**.
- **Changed:** the file is not the one you last had here. Open it and check its painted areas; that removes the mark.
  If it has a crop box, check that in **Auto crop** too.

## The list didn't come back

The app says why in the status bar.

<details>
<summary>Show the causes</summary>

| Cause | What happens |
| --- | --- |
| Another RulZ Image Preparer window is open | This one starts empty and is not remembered. The other window keeps the list. |
| The list file (`session.json`) is **damaged** | It is renamed to `session.damaged-<date>-<time>.json` in the same folder and the app starts empty. If only some entries are damaged, the rest come back, a copy of the file is kept under such a name, and the message says how many were left out. If the file can't be renamed, nothing is saved in this run. |
| The file is from a **newer version** of the app | It is left as it is, the app starts empty and saves no list in this run. Update the app to get the list back. |
| The file can't be read right now (no permission, locked by another program) or is far too big | It is left as it is, the app starts empty and saves no list in this run. |
| The folder can't be made or written to | The app works as usual but does not remember the list. |

The folder is `%LOCALAPPDATA%\RulZ\Image Preparer`.

</details>

## Pictures are missing from the grid

A **Show** filter is on (the row under the sliders, with a count such as *12 of 40 shown*). Choose **All**. The hidden
pictures are still in the list.

## "No new images in what you dropped"

Everything you dropped is already in the list, or it held no supported pictures.

## A saved picture has another type or name

- **A `.tif` came out as `.png`, or a `.jfif` as `.jpg`.** **File types** is set to **Training-ready** (the
  default). RulZ Trainer doesn't read TIFF, and RulZ Training Captioner and some other programs don't take `.jpe` and
  `.jfif`. Choose **Keep each picture's type** beside **Save all…** to keep them. Only the first page of a
  multi-page TIFF is kept when it's saved as PNG.
- **A `.heic` or `.avif` came out as `.jpg` or `.png`.** That's how they are saved, with either **File types**
  choice. See [HEIC and AVIF](Image-Preparer-Comparing-and-Saving#heic-and-avif).
- **A name ends in `_prepared`.** Another picture in the list, or a picture or video already in the output folder,
  has that name, maybe with another type. See [Saving](Image-Preparer-Comparing-and-Saving#saving).

## A caption is missing or has old text

Crops made with [Each match separately](Image-Preparer-Auto-Crop#one-crop-per-match) get no caption.
The caption must be a `.txt` with the picture's name, in the picture's own folder (`photo.txt` for `photo.jpg`).
If you chose **Keep the captions there**, the text already in the output folder was left alone. See
[Captions](Image-Preparer-Comparing-and-Saving#captions).

## Some pictures failed to save

The message after **Save all** (or **Crop…**) lists the first 10 with the reason, and says how many more there were.
Fix the cause and save again; the app asks before replacing the ones that did save.

| Reason | What to do |
| --- | --- |
| *The drive is full.* | Free up space, or save to another drive. |
| *The output folder can't be written to.* | Pick a folder you can write to. |
| *The output folder is not there any more.* | It was moved, deleted or unplugged. Pick it again. |
| *The file can't be written: …* | Close the program that has the file open, or save to another folder. |
| *Can't encode …: this file type holds at most … pixels a side* | The file is really another type than its name says (for example a very long PNG renamed to `.jpg`). Give it its right name, or convert it to PNG. |
| *This picture is too big for the memory of this PC.* | Close other programs and save again. |
| *This file changed, or could not be read, when its new name was chosen, so it was not saved. Save it again.* | Save it again. |

*The picture was saved, but its caption could not be copied* means only the `.txt` file failed. Check the reason
in the message, then copy that file by hand or save again.

## The thumbnails don't change when I move the JPEG or Detail slider

That's on purpose: thumbnails only show color noise removal (and painted areas). Open a picture to see the
other two. See
[Thumbnails only show color noise and painted areas](Image-Preparer-Comparing-and-Saving#thumbnails-only-show-color-noise-and-painted-areas).

## Running from source: "Python 3.10 or newer is required"

`Launch RulZ Image Preparer.bat` couldn't find Python. Install it from [python.org](https://www.python.org/) (tick
**Add python.exe to PATH**), or install the app through the launcher, which installs Python for you.

## Auto crop problems

Problems setting up or using Auto crop, and what to do.

<details>
<summary>Show the problems and fixes</summary>

| Problem | What to do |
| --- | --- |
| *Installing the AI packages failed* in **Set up Auto crop** | Read the last lines of the messages in the window. The causes are the same as for [the Best quality setup](#the-ai-setup-fails); click **Try again**. |
| *Download failed: …* or *…didn't match the expected file* | The SAM 3.1 download (1.7 GB from huggingface.co) was interrupted or damaged. Check your internet connection and click **Try again**; an interrupted download carries on where it stopped, a damaged file is fetched again. |
| **"Nothing found for …"** | Try simpler or different words (`face` instead of `the woman's face`), or lower **Confidence**. Or [draw the box yourself](Image-Preparer-Auto-Crop#set-the-box-yourself). Pictures where nothing is found and no box is set are skipped when cropping. |
| **It finds the wrong thing too** | Raise **Confidence**, use more specific words, or pick **Best match only**. With **Each match separately**, leave the wrong ones out. |
| **The crop is too tight or too loose** | Change **Padding** or **Measured against**; lower **Mask threshold** to make the found area bigger. Or drag the box. |
| **The settings don't change a picture's box** | You set it by hand (full line). Click **Back to found box** (or **Remove box**). Only **Divisible by** changes such a box. |
| **A crop box is gone**, or *…now has another size than when its crop box was set* | The file's size changed. Set the box again. |
| **Without the AI, only pictures with a box set by hand can be cropped** | You cancelled the setup with words typed. Clear the words to crop the pictures with boxes. |
| **The first Preview takes a long time** | Normal: the AI takes up to half a minute to load on each visit to Auto crop (it's unloaded when you close it, to free graphics memory). If every Preview is slow, it's running on the processor instead of the graphics card; see [Best quality (AI) is very slow](#best-quality-ai-is-very-slow), which has the same causes. |
| *Couldn't check this picture: …* mentioning *CUDA out of memory* | The graphics card is full. Close games, other AI apps and loaded models, then click **Preview** again. Auto crop needs about 2 GB. |

To install the Auto crop parts yourself, open a command prompt in the app's folder and run these two commands, in
this order:

```bash
.venv\Scripts\python -m pip install -r requirements-ai.txt torchvision
```

```bash
.venv\Scripts\python -m pip install -r requirements-crop.txt
```

</details>

## Still stuck?

Open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) with what you did, the exact message,
and your graphics card.
