# RulZ Image Preparer

A Windows app for preparing image datasets before training models.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite): the easiest way to install
it is the suite's launcher (under **Datasets**). Guide: [the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Image-Preparer).

## Adjustments

Each adjustment has a **global** slider (main screen) that applies to every image, and the same
slider per image (click a photo) to override it for just that one. Overridden images get a red
**Custom** badge.

| Button | What it does |
|---|---|
| **↺** next to a slider | Sends the open image back to the global value |
| **Use global for all** | The same, for all three sliders |
| **Set all to 0** | Moves the global sliders to 0 (main screen), or gives the open image its own 0 on all three (single-image view) |
| **Reset all to global** (main screen) | Clears every image's own values. While a filter is on it reads **Reset shown to global** and leaves hidden pictures alone |
| Right-click a card: **Copy settings** (`Ctrl+C`), **Paste settings** (`Ctrl+V`) | Copies one picture's three values (its own or the global ones) and gives them to the selected pictures as their own. Painted areas (both brushes) and crop boxes are not copied |

| Adjustment | What it does |
|---|---|
| **Color noise removal** | Removes colored speckles (red/green/blue blotches) from low-light and high-ISO photos. Only color is smoothed; brightness and detail are untouched. |
| **JPEG artifact removal** | Removes compression damage: 8×8 blocks, halos/ringing around edges, blocky color. |
| **Detail recovery** | Sharpens fine detail back up after artifact removal. Tiny differences (leftover noise) aren't boosted. |

JPEG artifact removal has two modes (switch next to its slider):

- **Balanced** — a fast classic filter (edge-preserving smoothing + color cleanup). Instant previews.
- **Best quality (AI)** — [FBCNN](https://github.com/jiaxi-jiang/FBCNN) (Jiang et al., ICCV 2021,
  Apache-2.0), a neural network made for JPEG artifact removal, run on your NVIDIA GPU. Much
  cleaner results; about 1 s per 2 MP and 6–8 s per 24 MP photo.
  - **One-time setup**, offered the first time you pick it: PyTorch with CUDA (~3 GB) and the model file
    (288 MB, checksum verified), stored in `%LOCALAPPDATA%\RulZ\Image Preparer\models`.
  - **Without a usable NVIDIA GPU** it still runs, on the CPU, but takes minutes per picture: the editor and
    Save all then say so.

On a large photo the editor first shows a quick screen-sized **Draft** of Color noise removal and
shadow changes, then the full-size result. JPEG artifact removal and Detail recovery can't be shown
on a shrunken picture, so once a full-size result with either of them is on screen, the editor keeps it
until the next full-size result instead of showing a draft without them.

## Shadow areas

Open a photo, leave the brush on **Shadow** and paint over a shadow to brighten it to the light level around it:

- **Paint** (`B`) and **Erase** (`E`) — left-drag on the picture; right-drag still moves it.
  **Brush** sets the size (`[` / `]`), **Undo** (`Ctrl+Z`) takes back the last stroke, **Clear**
  removes them all. **Show areas** tints what you painted red on the original.
- **Keep lit spots** — leaves lit spots inside the painted shadow lit, such as sun through leaves
  (more below). Set per photo, off at first.
- **Shadow lift** — how far the shadow is brightened (100 matches its surroundings).
- **Edge blend** — how softly the painted area fades into the rest of the picture.

**Painted areas are per photo and are kept after you close the app** (see [The list is kept](#the-list-is-kept)).
**Save all** and Auto crop's clean-up option apply them.

It doesn't just raise brightness: it undoes the shadow the way extra light would, so texture and contrast are kept.

<details>
<summary>How it works, and when to use Keep lit spots</summary>

The app separates the lighting from the surface detail, measures how deep the shadow is, and undoes it:

- Dark and bright things in the shadow keep their difference.
- Lit parts you brush over are left alone, also a lit strip between two shadows, or cutting into one.
- The shadow's soft edge is brightened only as much as it was darkened, so brushing past it leaves no bright ring.
- A blue shadow tint is matched to the surroundings.

**Lit spots.** A lit spot with shadow all around it, like sun through leaves, looks just like a bright object in
the shadow (not even its color tells them apart), so it's brightened too unless you tick **Keep lit spots**. With
it on:

- Lit spots in the painted shadow are left lit, in any light, and so is a thing in the shadow about as bright as
  sunlit ground (a much brighter one is still brightened).
- Some spots still come out too bright: with something bright in them (a pale stone, or on strongly patterned
  ground the pattern's own lighter bits), or narrower than about a fiftieth of the picture. Erase those.
- On ground whose own pattern is strong (grass, gravel), some of the pattern's lighter patches are taken for lit
  spots and left a little dark: in a faint shadow, beside something dark, or where the shadow also covers smoother
  ground.

Erase any lit strip that still comes out too bright (one in a faint shadow on busy ground, or with something bright
in it).

</details>

## Remove brush

Takes away a watermark, a date or text. Open a photo, choose **Remove** (instead of **Shadow**) below the sliders, or
press `R`, click **Paint** and drag over the mark. When you let go, the area is filled with what could have been there.

- **Paint a bit wider than the mark.** A soft edge left outside the paint stays in the picture.
- **What was hidden is made up,** from the surroundings. Don't use it on eyes, faces or text you need. It does best on
  small marks over even ground, and can leave a visible smear on patterns or large areas.
- **Only change pictures you have the right to change.**
- Each brush has its own strokes, **Undo** (`Ctrl+Z`, the chosen brush), **Clear** and size. **Erase** (`E`) rubs out part
  of what you painted.
- While it fills, the area is tinted and it says **Filling…**. **Cancel** keeps your strokes (**Not filled yet**, with a
  **Fill** button); saving or cropping fills them anyway.
- When filled, the mark is gone on the **Processed** side. The area is outlined there while the mouse is over the picture
  with the brush, or with **Show areas** on. The **Original** side keeps the mark.
- The fill comes before everything else: clean-up, shadows, thumbnails, **Save all**, **Save selected** and Auto crop
  (also with its clean-up box off). Only painted pixels are changed by it. A painted picture is written anew, never
  copied, so a JPG is saved again at quality 97.
- **The mark is never saved unfilled.** Without the setup nothing is saved or cropped. A picture that can't be filled
  (for example more than 60% painted) is not written and is listed with the reason.
- Strokes are remembered with the list and are never copied to another picture. The workflow command does not use them.
- **One-time setup,** offered when you choose the brush, or before saving painted pictures: `onnxruntime` (MIT) and the
  [big-LaMa](https://github.com/advimman/lama) model as an ONNX file (209 MB,
  [huggingface.co/smile-forge/big-lama-onnx](https://huggingface.co/smile-forge/big-lama-onnx), labelled Apache-2.0 by
  its publisher, checksum verified). It runs on the processor: no graphics card is needed. It takes about 1.3 GB of
  memory while it works, and a few seconds for each mark.
- Filled areas are kept in `%LOCALAPPDATA%\RulZ\Image Preparer\removed` (up to 500 MB, oldest used go first), so
  they aren't worked out again. You can delete the folder at any time.

## Auto crop

Crops pictures to something you describe, such as `face` or `dog`, found by AI, or to a box you set yourself
([Set the box yourself](#set-the-box-yourself)). Select pictures
(Ctrl+click or Shift+click; with none selected, all are used, or all shown ones while a
[filter](#sizes-filters-and-look-alikes) is on) and click **Auto crop…**:

1. Type what to crop.
2. **Preview** finds it with [SAM 3.1](https://ai.meta.com/sam3/) (Meta's Segment Anything 3.1) and shows the found area
   in red and the crop as a dashed box. Use the strip below to check each picture. You can drag the box if it is not
   right. With **Each match separately** there is a numbered box for every match ([One crop per
   match](#one-crop-per-match)).

   Crop settings update the box straight away; changes to the words or the "Finding it" settings need another Preview (a
   Preview still running stops after the picture it's on, so you can start the new one).
3. **Crop…** asks for a folder, then crops every selected picture (with no words typed, only those with a box set by
   hand) and saves it there with the same name and type as **Save all** would use (see [Using it](#using-it): **File
   types**, names and captions; `_prepared` is added rather than writing over any picture in the list, selected or not),
   asking first before replacing files.

   Pictures where nothing was found are skipped and listed, and their captions are not copied. **Each match separately**
   names its files differently and copies no captions.

| Setting | What it does |
|---|---|
| **Matches** | **All matches** crops to cover every match (every face); **Best match only** to the most confident one; **Each match separately** makes a crop of its own for every match. |
| **At most** | Only with **Each match separately**: the most crops from one picture, the surest first (default 20). |
| **Smallest match** | Only with **Each match separately**: matches whose shorter side, as found (without padding), has fewer pixels of the picture than this are not counted (default 64 px, 0 = **Off**). |
| **Confidence** | How sure SAM must be that something matches (default 0.5). Lower finds more, including wrong things. |
| **Mask threshold** | How sure SAM must be about a pixel for it to count as part of the match (default 0.5). Lower = bigger area. |
| **Padding** | Room left around what was found: **Same on every side** (one %) or **Each side separately** (top, bottom, left, right). Default 10%. |
| **Measured against** | What the % is of: **The final crop** (default; what was found sits inside a border of that share), **The found area**, or **The whole picture**. |
| **Shape limit** | Never crop narrower or wider than this shape (default 2:3 / 3:2). A too-tall crop is widened, too wide made taller; it only grows. |
| **Divisible by** | Grow the crop so width and height are multiples of this (e.g. 64 for training). 1 = off. A side where no multiple fits both the picture and what was found keeps the picture's full size. A box set by hand snaps to the nearest multiples instead. |
| **Also remove noise and JPEG damage first** | Applies each picture's clean-up settings before cropping, so one press cleans and crops. Areas painted with the [Remove brush](#remove-brush) are filled whether it is ticked or not. |

The crop follows the [RulZ Mask Intelligent Crop](https://github.com/speedyrulz/ComfyUI-RulZnodes#rulz-mask-intelligent-crop)
ComfyUI node exactly. A box set by hand does not.

### One crop per match

With **Matches** set to **Each match separately**, two faces in a picture give two files.

Click a box to select it, and click **Leave out** for a match you do not want. The files are named `photo_1.jpg`,
`photo_2.jpg` and so on. **Captions are not copied** to these crops.

<details>
<summary>Choosing matches, file names and captions</summary>

- **On the picture:** the boxes are numbered like the files. Click a box to select it (`Page Up` / `Page Down` step
  through them). Click inside the selected box again, press `Space` or click **Leave out** to leave it out;
  **Take back** undoes that. A left-out match is dark, dotted and marked **Left out**, and the numbers close up.
- **Adjusting:** drag a box or its edges, or use the arrow keys. **Back to found box** and `Ctrl+Z` work per match.
  A box you changed ignores **Padding** and **Shape limit**; only **Divisible by** applies.
- **Found twice:** matches that nearly cover each other count as one, and the surest is kept. Where that happened,
  **Keep near-duplicates** shows under the picture; tick it if they are different things.
- **Crop…** first searches every picture still to be searched (**Cancel** there saves nothing), then asks before
  replacing files.
- **Names:** `photo_1.jpg`, `photo_2.jpg`, also `photo_1.jpg` for a single match. If a name belongs to a picture in
  the list, to another picture or video of the same name but another type, or to a caption without a picture, all
  of that picture's files are named `photo_prepared_1`, `photo_prepared_2` and so on instead. Saving into the same
  folder again asks to replace them.
- **Earlier runs:** files with a higher number than is made now (`photo_3.jpg` when there are two matches), and
  those of a run whose names could not be used again, are pointed out before saving. They are never deleted or changed.
- **Captions are not copied** to these crops. A caption already beside a replaced file stays and may not fit the new
  crop; you are told.
- A picture with a box of its own gives one crop, `photo_1`.
- Matches you left out, boxes you changed on matches and **Keep near-duplicates** are kept only until you close Auto
  crop or search again with other words, **Confidence** or **Mask threshold**.
- After a **Preview** here, **All matches** needs no new one. From **All matches** to here, press **Preview** once.

</details>

### Set the box yourself

- **With the mouse:** drag a side, a corner or the inside of the box. Drag outside it to draw a new one.
  **Draw new box** also lets you draw over the box. Where nothing was found, or before any Preview, just drag on the
  picture. A picture that shows numbered matches has no drawing: change their boxes instead.

<details>
<summary>Keys, working without the AI, and what is remembered</summary>

- A dashed line is a found box, a full line is one set by hand. A picture with its own box has a red mark on its
  small picture in the strip and **Crop box** on its card.
- **Back to found box** (**Remove box** when there is no found box) gives your box up.
- **Keys**, with the picture focused:

| Key | What it does |
|---|---|
| Arrows | Move the box 1 pixel |
| `Ctrl` + arrows | Move it 10 pixels |
| `Shift` + arrows | Move the right or bottom side by one **Divisible by** step |
| `Ctrl+Z` | Undo, per picture, until the screen closes |
| `Delete` or `Backspace` | Give the box up |
| `Esc` | Call off a drag or **Draw new box**; otherwise it closes the screen |

- A picture with a box of its own is never searched. Its box ignores the words, the **Finding it** settings,
  **Padding** and **Shape limit** (you get a note when it is outside the limit). Only **Divisible by** applies: the
  box snaps to the nearest multiples.
- **No AI needed:** draw the boxes, leave the words empty and click **Crop…**. Pictures without a box are skipped,
  after a question, and counted. The AI setup is only offered when you press **Preview**, or **Crop…** with words
  typed and a picture still to be searched. Pictures painted with the [Remove brush](#remove-brush) need that brush's
  setup.
- Boxes are remembered between starts (see [The list is kept](#the-list-is-kept)) and are never copied to another
  picture. A box goes when its picture leaves the list or changes its size (you are told). **Save all** does not
  crop to them.

</details>

### Setup and speed

- **One-time setup**, offered the first time the AI is needed: PyTorch with CUDA (~3 GB, shared with Best quality), Transformers and
  TorchVision, and the SAM 3.1 model (1.7 GB, from
  [huggingface.co/unsloth/sam3.1](https://huggingface.co/unsloth/sam3.1), no sign-in needed, checksums verified),
  stored in `%LOCALAPPDATA%\RulZ\Image Preparer\models\sam3.1`.
- **Speed:** SAM loads again for each visit to Auto crop (closing it frees the video memory), so the first Preview takes
  up to half a minute; after that it's well under a second per picture on an NVIDIA GPU (about 2 GB of video memory).
  Without one it still works, much more slowly.

## Using it

- Add photos with **Add images** or drag photos or whole folders onto the window.
- Click a photo to compare original vs. processed:
  - **Side by side** or **Slider** (drag the divider, or press `Shift` + `←` / `→`). Press `V` to switch.
  - Scroll to zoom, drag to pan, double-click for 100% / fit. Both sides stay in sync.
  - `←` / `→` move between photos (right after you drag a slider, they nudge that slider instead; click the
    picture to go back to moving between photos), `Esc` goes back.
- Thumbnails only show color noise removal, painted shadow areas and filled Remove areas — JPEG blocks and fine detail are
  too small to see at that size. Open a photo to judge those. A card says **Filling…** or **Not filled** while its
  thumbnail still shows what you painted over with the Remove brush.
- **Save all…** writes every image to a folder you pick, and **Save selected…** (right-click a card) only the selected
  ones. A file is never written over a picture in the list.
- By default TIFF is saved as PNG and `.jfif` as `.jpg`, so the training apps can read them. Captions are copied along, and the
  GPS location is left out of changed JPEG, PNG and WebP pictures. Pictures copied unchanged keep it.

<details>
<summary>File types, names, captions and camera details</summary>

- **Save all…** writes every image with its own settings to a folder you pick. Pictures keep their names, and their
  types as **File types** says. A file is never written over any picture in the list (`_prepared` is added instead).
  Pictures with nothing to change are copied as they are, so they lose nothing to re-compression (except a TIFF that is
  saved as PNG, and HEIC and AVIF pictures, which are written anew).

  JPEGs are saved at quality 97 with full color resolution (4:4:4), so the color edges the clean-up restores aren't
  blurred again. A photo's color profile (Display P3, Adobe RGB…) is kept in JPEG, PNG, WebP and TIFF files, so it looks
  the same in other apps. A CMYK picture is converted to sRGB with its own color profile; without one its colors are
  only approximate.
- **Save selected…** (right-click a card) does the same for the selected pictures only. The files of the others in the
  list are not written over either. **Save all** saves every picture, also those a filter hides, and says so first.
- **File types** (beside **Save all…**, and on the Auto crop screen under **Saving**; one setting, remembered):
  - **Training-ready** (the default): `.tif` and `.tiff` are saved as `.png`, and `.jpe` and `.jfif` become
    `.jpg`: RulZ AI Trainer doesn't read TIFF, and RulZ Training Captioner doesn't take the others. Other types stay. 16-bit stays 16-bit, and transparency and
    the color profile are kept. Only the first page of a multi-page TIFF is kept when it is saved as PNG.
  - **Keep each picture's type**: every picture keeps its own type.
  - With either choice, HEIC and AVIF pictures are saved as JPG, or as PNG when they have transparency (see
    [HEIC and AVIF](#heic-and-avif)). A PNG, WebP or TIFF with transparency that is named `.jpg` is saved as `.png`.
- Names: no two saved pictures share a name, even with different types (`a.jpg` and `a.png` become `a.jpg` and
  `a_prepared.png`), so each can have its own caption. `_prepared` is also added when the output folder already
  holds another picture or video of that name.
- Captions: a `.txt` with a picture's name, in the same folder (`photo.txt` for `photo.jpg`), is copied with the
  saved picture and renamed with it. **Save all** and Auto crop both do this (except with
  [Each match separately](#one-crop-per-match)). If captions already in the output
  folder have other text, the app asks: **Replace both**, **Replace pictures, keep captions** or **Cancel** (the
  default). When no picture would be replaced, the choices are **Replace both**, **Keep the captions there** (the
  default) or **Cancel**.
- Camera details: cleaned-up, shadow-lifted, filled and cropped JPEG, PNG and WebP pictures keep the camera's make and
  model, the software, artist and copyright, the dates and times taken, and the exposure (shutter speed, aperture, ISO,
  exposure bias, metering, flash, focal length, lens). Everything else is left out, on purpose: the GPS location,
  thumbnails, the camera maker's notes, XMP, comments, serial numbers and IDs.

  The picture is saved upright, so it isn't turned again in other apps. BMP pictures and pictures saved as TIFF get
  none. A TIFF saved as PNG keeps these details, without the GPS location (a BigTIFF's camera details and color profile
  are not read). Pictures **Save all** copies unchanged keep everything, GPS location included.

</details>

Supported: JPG, PNG, WebP, BMP, TIFF (8- and 16-bit, transparency kept for PNG/WebP/TIFF), HEIC, HEIF and AVIF.
Limits:

- A gray TIFF with transparency loses it when it's cleaned up, cropped or saved as PNG, and a 16-bit one
  is then saved as 8-bit.
- Of a file with several pictures (TIFF pages, an animated WebP or PNG), only the first is cleaned and saved, or turned into a PNG.
- A floating-point TIFF is read only when its values are about 0 to 1.

### HEIC and AVIF

Phone photos (`.heic`, `.heif`) and `.avif` pictures open like any other picture. Your originals are never changed.

- They are always saved as a new file: a JPG at quality 97, or a PNG when the picture really has see-through parts.
- The app goes by what is in the file, not by its name: a HEIC named `.jpg` is saved as a real JPG, or as PNG.
  One without transparency that is named like another type, such as `.webp`, is saved as that type.
- Of a burst, a live photo or another file with several pictures, only the main one is used.
- HDR photos become normal (sRGB) colors. An HDR gain map is ignored, and so is a crop stored in an AVIF file.
- 10- and 12-bit pictures are saved as 8-bit. A color profile such as Display P3 is kept.
- The saved picture keeps the camera details, without the GPS location.

## Sizes, filters and look-alikes

Each card shows its picture's full size. The row under the sliders has:

- **Training size** (512, 768, 1024, 1280, 1536 or 2048; 1024 at first, remembered): a picture is marked **Small**
  when training at that size would have to enlarge it by more than a quarter in area, as RulZ Trainer counts it.
- **Show**: **All**, **Too small**, **Look-alikes**, **Own settings** (own values, painted areas or a crop box set by hand) or **Could not
  open** (also files that are not found). The other pictures are only hidden: they stay in the list, in the same
  order, and are not selected. The arrows, `Ctrl+A`, Remove, Reset and Auto crop keep to the shown ones. A picture
  that stops matching stays until you choose the filter again or leave the editor. The filter is not remembered.

**Look-alikes** shows pictures that look like another one, marked with their group and place ("Alike 3 · 2 of 4"; number
1 is the largest). Resized or re-compressed versions of a picture are found; turned ones are not, and cropped ones
mostly not. Different pictures with the same layout (frames of a series, portraits in one pose, screenshots) can look
alike too, so look before you remove any.

**Select all but the largest** selects them; **Remove from list** then takes them off the list. No file is deleted.
Removing a picture that has painted areas, a crop box or its own values asks first.

## The list is kept

Close the app and start it again: the list comes back, with each picture's own values, painted areas (both brushes) and
crop box.

- It is saved as you work in `%LOCALAPPDATA%\RulZ\Image Preparer\session.json`, which holds file paths and settings,
  never pictures. Your picture files are not touched. To start empty, use **Clear** (the list is cleared, after a
  question). An older version of the app leaves a list saved by a newer one alone, for example one saved by 0.19.0.
- **Not found** on a card: the file isn't there now. Its settings are kept, and it is looked for again when you come
  back to the window. **Save all** and Auto crop leave these out and say how many.
- **Changed** on a card: the file changed since you last had it here. Check its painted areas and its crop box (a box
  stays only if the size is the same); opening it removes the mark.
- A second window opened while one is running starts empty and is not remembered.
- When pictures arrive from another RulZ app and you haven't touched the restored list yet, the app asks: **Add to
  the list** (the default) or **Start fresh with these**.

## Send to other RulZ apps

With the RulZ AI Tools Suite launcher installed, pictures can come here from other RulZ apps, and the saved folder can
go on to the Training Captioner. Nothing is moved or copied by either.

- **Receiving:** the Image Crawler, Image Organizer and Image Tournament can send pictures, and the Image Organizer a
  folder (its pictures and its subfolders'). They arrive in the list with a note in the status bar such as "Added 12
  pictures from RulZ Image Crawler"; the window comes forward.

  The note also counts what was already in the list, what was not found, and pictures of a type this app cannot open
  (GIF, JPEG XL). While a save runs or a dialog is open, they wait and are added when it is over.
- **Sending:** after **Save all**, the box that says where the pictures were saved has a **Send to Training Captioner**
  button beside **Open folder**. It sends the whole output folder, also files that were already in it, and it shows only
  when at least one picture was saved. When some failed or you cancelled, the box says the folder is incomplete. A folder
  on a network share or a whole drive is refused with a message.
- It only works while the launcher's `%APPDATA%\RulZ AI Tools Suite\send` folder exists (`RULZ_SEND_DIR` names another
  one, or blank for none); without it the button is not shown and nothing is looked for. The launcher asks you before it
  opens anything.

## Running

Double-click `Launch RulZ Image Preparer.bat`. The first run creates a `.venv` and installs the
requirements (Python 3.10+ needed).

HEIC and AVIF pictures need the packages `pillow` and `pillow-heif`. An existing install gets them like this:

- **Installed with the launcher:** **Update** installs them. If they are still missing, use **⋯ ▸ Repair**.
- **Run from source:** the start file installs what is missing. If that fails, the app starts without them, and the
  start file tries again a day later, or at the next start after you added such a picture.

Or manually:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r requirements-ai.txt
.venv\Scripts\python -m pip install -r requirements-remove.txt
.venv\Scripts\python run.py
```

(`requirements-ai.txt` is optional — only for Best quality mode and Auto crop's search. Auto crop also needs
`torchvision` from the same CUDA index, then `requirements-crop.txt` from PyPI, in two separate installs:
with both indexes in one install, pip takes PyPI's CPU-only PyTorch. `requirements-remove.txt` is optional too, only
for the Remove brush; the model file downloads from inside the app.)

Tests: `.venv\Scripts\python -m unittest discover tests`

## License

MIT for the code — see `LICENSE`. The RulZ name and logo are not covered; see `LOGO-NOTICE.md`. FBCNN's network design
and weights are by their authors under Apache-2.0. SAM 3.1 is by Meta under the SAM License, which comes with the model
download. The Remove brush runs [big-LaMa](https://github.com/advimman/lama) (Suvorov et al., code under Apache-2.0)
with [onnxruntime](https://github.com/microsoft/onnxruntime) (MIT).

The ONNX model file is downloaded from [smile-forge/big-lama-onnx](https://huggingface.co/smile-forge/big-lama-onnx),
whose publisher labels it Apache-2.0. HEIC is read by [pillow-heif](https://github.com/bigcat88/pillow_heif), installed
from PyPI. Its ready-made packages include x265 (GPL), which matters only if the app is ever shipped as an `.exe` with
them inside.
