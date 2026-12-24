# Auto Crop

Auto crop crops your pictures to something you describe, such as `face`, `dog` or `red car`. An AI model,
**SAM 3.1** (Meta's Segment Anything 3.1), finds it in each picture. The crop is then worked out exactly like the
[RulZ Mask Intelligent Crop](https://github.com/speedyrulz/ComfyUI-RulZnodes#rulz-mask-intelligent-crop) ComfyUI
node, with all of its settings. Added in version **0.2.0**. Since **0.17.0** you can also
[set the box yourself](#set-the-box-yourself), with or without the AI. Since **0.18.0** you can get
[one crop per match](#one-crop-per-match).

![The Auto crop screen, before Preview](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/04-auto-crop.png)

## Using it

Select pictures, click **Auto crop…**, type what to crop to (a face, a dog) and click **Preview** to see what was
found before you crop. If a box is not right, drag it.
The steps below give one crop per picture; for one per match, see [One crop per match](#one-crop-per-match).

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

## One crop per match

Set **Matches** to **Each match separately** and every match gets its own box and its own file: two faces in a
picture give `photo_1.jpg` and `photo_2.jpg`. Added in version **0.18.0**. **Captions are not copied to these
crops.**

<details>
<summary>More details</summary>

**Choosing the matches**

- Press **Preview**. Each box carries the number of its file. The line under the picture reads for example
  *3 matches · 3 will be saved*, plus the size of the selected crop and how many matches were *not counted*.
- **Click a box to select it** (**Page Up** and **Page Down** step through them). Where boxes overlap, a click takes
  the smallest.
- **Leave one out:** click inside the selected box again, press **Space**, or click **Leave out**. It turns dark and
  dotted, is marked **Left out**, and the other numbers close up. **Take back** (or the same again) brings it back.
- **At most** (default 20) is the most crops from one picture; the surest are kept. Leaving one out does not bring
  in another.
- **Smallest match** (default 64 px, 0 = **Off**) drops matches whose shorter side, as found and without padding, is
  shorter than this in your picture.
- Matches that nearly cover each other count as one thing found twice, and the surest is kept. **Keep
  near-duplicates** shows under such a picture: tick it if they are different things.

**Adjusting a box**

- Drag a box, its sides or its corners, or use the arrow keys. **Back to found box** (or **Delete**) and **Ctrl+Z**
  work per match; **Ctrl+Z** also undoes leaving out.
- A box you changed ignores **Padding** and **Shape limit**; only **Divisible by** applies.
- You can't draw a new box on a picture that shows matches. Where none shows, you can: a picture with a box of its
  own is never searched and gives one crop, `photo_1`. **Back to found box** brings its matches back.

**Saving**

1. Click **Crop…** and pick a folder.
2. Every picture still to be searched is searched first (*Looking in … (3 of 40)…*). **Cancel** here saves nothing.
3. The app asks before replacing files, and about files from an earlier run.
4. The closing message counts the crops and the pictures, and lists the pictures that gave none: nothing found,
   every match left out, or every match too small.

**Cancel** while cropping keeps the files already written.

**Names**

- `photo_1.jpg`, `photo_2.jpg` and so on; a single match is `photo_1.jpg` too. The type follows **File types**.
- No file is written over a picture in the list. If one of a picture's names belongs to such a picture, to another
  picture or video of the same name but another type, or to a caption without a picture, all its files are named
  `photo_prepared_1`, `photo_prepared_2` and so on instead.
- Saving into the same folder again gives the same names and asks to replace those files.
- A caption already beside a replaced file stays as it is and may not fit the new crop. The question and the closing
  message say so.
- **Files of an earlier run** with a higher number than is made now (`photo_3.jpg` when there are two matches),
  captions with such names, and files of a run whose names could not be used again are listed as *may be from an earlier run*. They are never deleted or changed: delete
  them yourself if you don't want them. The app goes by the name alone, so your own files can be listed too.

**What is remembered**

**Matches**, **At most** and **Smallest match** are remembered. Matches you left out, boxes you changed on matches
and **Keep near-duplicates** are **not**: they last until you close Auto crop or search again with other words,
**Confidence** or **Mask threshold**. Changing **At most**, **Smallest match** or the crop settings needs no new
search. After a **Preview** here, **All matches** needs none either; going from **All matches** to here needs one
**Preview**.

</details>

## Set the box yourself

Drag a side, a corner or the inside of the crop box. Drag outside it to draw a new one. Added in version **0.17.0**.

<details>
<summary>More details</summary>

- **Draw new box** also lets you draw over the box. Where nothing was found, or before any Preview, just drag on the
  picture. It is off on a picture that shows numbered [matches](#one-crop-per-match).
- A **dashed** line is a found box, a **full** line is one set by hand. The line under the picture then reads
  *Set by hand · crop W × H at X, Y*. The picture has a red mark on its small picture in the strip, and
  **Crop box** on its card on the main screen.
- **Back to found box** gives your box up. It reads **Remove box** when there is no found box to go back to.
- A click without a drag changes nothing (with [numbered matches](#one-crop-per-match) it selects one or leaves it
  out).

**Keys**, with the picture focused (click it or press Tab):

| Key | What it does |
| --- | --- |
| Arrows | Move the box 1 pixel |
| **Ctrl** + arrows | Move it 10 pixels |
| **Shift** + arrows | Move the right or bottom side by one **Divisible by** step |
| **Ctrl+Z** | Undo, per picture, until the screen closes |
| **Delete** or **Backspace** | Give the box up |
| **Page Up** / **Page Down** | **Each match separately**: select the previous or next match |
| **Space** | **Each match separately**: leave the selected match out, or take it back |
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

You need no AI setup to crop by hand (pictures painted with the [Remove brush](Image-Preparer-Remove-Brush) need
that brush's setup). Draw the boxes, leave **What to crop** empty and click **Crop…**. Pictures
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

What you painted with the [Remove brush](Image-Preparer-Remove-Brush) is filled **whether the box is ticked or not**,
before the AI searches the picture, so a watermark is not what gets found. If that brush isn't set up, the app offers
its setup; if you decline, nothing is cropped.

## Settings

### Finding it (SAM 3.1)

| Setting | What it does |
| --- | --- |
| **Matches** | **All matches**: the crop covers every match (for example every face in a group photo). **Best match only**: just the one the AI is most sure about. **Each match separately**: a [crop of its own](#one-crop-per-match) for every match. |
| **At most** | Only with **Each match separately**: the most crops from one picture (1 to 200, default 20). |
| **Smallest match** | Only with **Each match separately**: the shortest side a match needs, in pixels of your picture (0 = **Off**, default 64). |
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

The settings on this screen are remembered for next time. What you did to single
[matches](#one-crop-per-match) is not.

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
