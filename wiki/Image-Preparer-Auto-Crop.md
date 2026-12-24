# Auto Crop

Auto crop crops your pictures to something you describe, such as `face`, `dog` or `red car`. An AI model,
**SAM 3.1** (Meta's Segment Anything 3.1), finds it in each picture. The crop is then worked out exactly like the
[RulZ Mask Intelligent Crop](https://github.com/speedyrulz/ComfyUI-RulZnodes#rulz-mask-intelligent-crop) ComfyUI
node, with all of its settings. Added in version **0.2.0**. Since **0.17.0** you can also
[set the box yourself](#set-the-box-yourself), with or without the AI.

![The Auto crop screen, before Preview](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/04-auto-crop.png)

## Using it

Select pictures, click **Auto crop…**, type what to crop to (a face, a dog) and click **Preview** to see what was
found before you crop. If a box is not right, drag it.

<details>
<summary>Show the steps</summary>

1. **Pick the pictures.** Ctrl+click or Shift+click pictures on the main screen to select them. With none
   selected, every picture is used, or every shown one while a
   [filter](Image-Preparer-Comparing-and-Saving#sizes-filters-and-look-alikes) is on. Pictures that are
   [Not found](Image-Preparer-Comparing-and-Saving#the-list-is-kept) are left out, and the closing message says how
   many.
2. Click **Auto crop…** in the top bar, or right-click a picture and choose **Auto crop (N)…**.
3. **Type what to crop** in the box at the top.
4. Click **Preview** (or press Enter). The first time, the app offers a one-time setup (see
   [below](#setting-it-up)). Each selected picture without a box of its own is checked, starting with the one on
   screen:
   - the part that was found is tinted **red**
   - the crop is a **dashed box**, with everything outside it darkened
   - the line under the picture shows how many matches there were, how sure the AI was, and the crop size

   Click the small pictures in the strip below to check each one. The first Preview after opening Auto crop can
   take up to half a minute while the AI loads (the note above the **Preview** button says *Starting SAM 3.1…*
   until then); after that it's well under a second per picture. The note then counts how many pictures were
   checked and in how many nothing was found.
5. **Adjust the crop settings, or the box itself.** A dashed box moves straight away with the settings. If you change the words or the
   **Finding it** settings, click **Preview** again (a Preview still running stops after the picture it's on,
   so you can start the new one straight away).
6. Click **Crop…**, pick a folder, and every picture is cropped and saved there with the same file name (with no
   words typed, only those with a box set by hand). Your
   originals are never changed: names follow the same rules as
   [Save all](Image-Preparer-Comparing-and-Saving#saving), so `_prepared` is added rather than write over any
   picture in the list (selected or not), and the app asks *Replace files?* before writing over other files. The type follows
   [File types](Image-Preparer-Comparing-and-Saving#file-formats), and each picture's
   [caption](Image-Preparer-Comparing-and-Saving#captions) is copied with it. Pictures where nothing was found
   are skipped, and the first 10 of them listed, when it's done; their captions are not copied.

**Close** (or Esc) closes the screen straight away, even while a Preview is running or the AI is still
loading, and frees the graphics memory the AI used as soon as that finishes.

</details>

## Set the box yourself

Drag a side, a corner or the inside of the crop box. Drag outside it to draw a new one. Added in version **0.17.0**.

<details>
<summary>More details</summary>

- **Draw new box** also lets you draw over the box. Where nothing was found, or before any Preview, just drag on the
  picture.
- A **dashed** line is a found box, a **full** line is one set by hand. The line under the picture then reads
  *Set by hand · crop W × H at X, Y*. The picture has a red mark on its small picture in the strip, and
  **Crop box** on its card on the main screen.
- **Back to found box** gives your box up. It reads **Remove box** when there is no found box to go back to.
- A click without a drag changes nothing.

**Keys**, with the picture focused (click it or press Tab):

| Key | What it does |
| --- | --- |
| Arrows | Move the box 1 pixel |
| **Ctrl** + arrows | Move it 10 pixels |
| **Shift** + arrows | Move the right or bottom side by one **Divisible by** step |
| **Ctrl+Z** | Undo, per picture, until the screen closes |
| **Delete** or **Backspace** | Give the box up |
| **Esc** | Call off a drag or **Draw new box**; otherwise it closes the screen |

After **Draw new box**, an arrow key puts a box in the middle of the picture.

**What counts for your own box**

- The picture is **never searched**. The words, the **Finding it** settings, **Padding** and **Shape limit** do not
  change your box. Outside **Shape limit**, you get a note and it is cropped as it is.
- Only **Divisible by** applies: width and height snap to the nearest multiples. Changing it back gives the first
  box again.
- It is **remembered** when you close the app. It is never copied to another picture. It goes when the picture
  leaves the list or its size changes; you are told when the size changed.
- A file that changed but kept its size keeps its box, with a note to check it.
- **Save all** and **Save selected** do not crop to it.

**Without the AI**

You need no setup to crop by hand. Draw the boxes, leave **What to crop** empty and click **Crop…**. Pictures
without a box are skipped: the app asks first and counts them at the end.

The setup is only offered when you press **Preview**, or **Crop…** with words typed and a picture still to be
searched. If you then cancel it, nothing is cropped. Clear the words to crop just the pictures with boxes.

</details>

## Clean up and crop in one press

Tick **Also remove noise and JPEG damage first** to apply your clean-up settings (color noise removal, JPEG
artifact removal, detail recovery and any [painted shadow areas](Image-Preparer-Shadow-Areas)) before cropping.
Each picture uses its own settings, the same as **Save all…**, including **Best quality (AI)** if that's
selected. The note under the tick box shows the global values and how many pictures have their own. See
[Clean-up Options](Image-Preparer-Clean-up-Options) for what each one does.

## Settings

### Finding it (SAM 3.1)

| Setting | What it does |
| --- | --- |
| **Matches** | **All matches**: the crop covers every match (for example every face in a group photo). **Best match only**: just the one the AI is most sure about. |
| **Confidence** | How sure the AI must be that something matches (0.05 to 1, default 0.50). Lower finds more, including wrong things; higher finds less. |
| **Mask threshold** | How sure the AI must be about each pixel for it to count as part of the match (0.05 to 0.95, default 0.50). Lower makes the found area bigger, higher makes it tighter. |

### Crop (Mask Intelligent Crop)

| Setting | What it does |
| --- | --- |
| **Padding** | **Same on every side**: one value for all sides. **Each side separately**: separate values for top, bottom, left and right. |
| **All sides** / **Top**, **Bottom**, **Left**, **Right** | How much room to leave around what was found, as a percentage (0 to 100%, default 10%). |
| **Measured against** | What the percentage is of. **The final crop** (default): what was found sits inside a border that's that share of the output. **The found area**: a share of the found area's size. **The whole picture**: a share of the picture's size. |
| **Shape limit** | Not forced on a box set by hand. Never crop narrower or wider than this shape (default 2:3 / 3:2). A crop that would be too tall is made wider; one that would be too wide is made taller. It only ever grows, and stays inside the picture. The choices are **Off**, 1:1, 4:5 / 5:4, 3:4 / 4:3, 2:3 / 3:2 and 9:16 / 16:9. |
| **Divisible by** | Grows the crop so its width and height are multiples of this number, for example 8, 16 or 64 for training (1 to 1024, default 1). 1 turns it off. If the picture is too small to grow that far, the largest multiple that still covers what was found is used; if none does, that side keeps the picture's full size and **is not a multiple**. A box set by hand snaps to the nearest multiples instead. The line under the picture shows the crop size. |

### Saving

| Setting | What it does |
| --- | --- |
| **File types** | **Training-ready** (the default) saves TIFF as PNG and `.jpe` and `.jfif` as `.jpg`. **Keep each picture's type** changes none. With either, HEIC and AVIF pictures are saved as JPG, or as PNG when they have transparency. It is the same setting as beside **Save all…** on the main screen. |

Everything on this screen is remembered for next time.

## Setting it up

The first time the AI is needed, the app offers to install what Auto crop's search needs: PyTorch for your GPU (about 3 GB,
shared with Best quality) and the SAM 3.1 model (1.7 GB).

Auto crop works best on an NVIDIA graphics card (GeForce 20-series or newer) and uses about 2 GB of its memory.
Without one it still works, but much more slowly.

<details>
<summary>More details</summary>

The first time you press **Preview** (or **Crop…** with words typed and a picture still to be searched), a window called **Set up Auto crop** lists what's missing:

| What | Size | Where it goes |
| --- | --- | --- |
| **PyTorch with NVIDIA GPU support** (shared with Best quality mode, so skipped if that's already set up) | about 3 GB to download | The app's own `.venv` folder |
| **Transformers and TorchVision**, which run SAM 3.1 | about 100 MB | The app's own `.venv` folder |
| **The SAM 3.1 model** from [huggingface.co/unsloth/sam3.1](https://huggingface.co/unsloth/sam3.1) | 1.7 GB | `%LOCALAPPDATA%\RulZ\Image Preparer\models\sam3.1` |

Click **Set up**. No Hugging Face account or sign-in is needed. When the download is done, the app checks
the size and checksum of every model file, so a broken download is never used.

If something fails, click **Try again**; it only does the parts that are still missing. **Cancel**, Esc or closing
the window stops the setup straight away, including a download in progress. See [Troubleshooting](Image-Preparer-Troubleshooting#auto-crop-problems).

SAM 3.1 is by Meta under the SAM License, which comes with the model download.

</details>
