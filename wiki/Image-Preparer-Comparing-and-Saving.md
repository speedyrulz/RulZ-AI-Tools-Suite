# Comparing and Saving

## Adding pictures

- **Add images** opens a file picker (it remembers the last folder you used).
- **Drag** pictures or whole folders onto the window. Folders are searched all the way down, including subfolders.
- A picture that's already in the list isn't added twice.
- To remove pictures from the list, select them (hold **Ctrl** or **Shift** to select several) and press
  **Delete**, or right-click and choose **Remove from list**. **Clear** empties the whole list (it asks first).
  Neither touches the files on your disk. Removing a picture that has painted areas, a crop box or its own values
  asks first.
- Right-clicking a picture on the main screen offers **Open**, **Copy settings**, **Paste settings (N)**,
  **Use global settings** (only when a selected picture has its own values), **Auto crop (N)…**,
  **Save selected (N)…** and **Remove from list (N)**.

## Sizes, filters and look-alikes

Each card shows its picture's size. The row under the sliders picks which pictures you see, and marks the ones too
small for training.

<details>
<summary>More details</summary>

- **Training size** (512 to 2048, 1024 until you choose): the size you train at. A picture is marked **Small** when
  training would have to enlarge it by more than a quarter in area, the same rule as in RulZ Trainer.
- **Show** has **All**, **Too small**, **Look-alikes**, **Own settings** (own values, painted areas or a crop box set
  by hand) and
  **Could not open** (also pictures that are **Not found**). The count beside it says how many are shown.
- Pictures that don't show are only **hidden**. They stay in the list, in the same order, and **Save all** saves them
  too. They are not selected, and the arrows, **Ctrl+A**, Remove, **Reset shown to global** and Auto crop leave them
  alone.
- A picture that stops matching after a change stays in view until you choose the filter again or come back from the
  editor. When you add pictures while a filter is on, only those that match it show.
- The filter is not remembered: the app starts with **All**.

**Look-alikes** shows the pictures that look like another one. Each has a mark such as **Alike 3 · 2 of 4**: group 3,
number 2 of 4, where number 1 is the largest.

- Resized and re-compressed versions of a picture are found. Turned ones are not, and cropped ones mostly not.
- Different pictures with the same layout (frames of a series, portraits in one pose, screenshots) can look alike too,
  as can edited or watermarked ones. **Look before you remove any.**
- **Select all but the largest** selects the others of every group. Then press **Delete** or choose
  **Remove from list**. This only takes them off the list: the files stay on the disk.

</details>

## The list is kept

Close the app and start it again: your pictures are still in the list, with their own values, painted areas and crop boxes
([set in Auto crop](Image-Preparer-Auto-Crop#set-the-box-yourself)).

<details>
<summary>More details</summary>

- The list is saved as you work, in a file that holds paths and settings, never pictures
  ([where it is](Image-Preparer-Settings-and-Data#the-list-file)). To start empty, click **Clear**. When painted
  areas, crop boxes or own values would be lost, the question says how many pictures have them.
- **Not found** on a card means the file isn't there now, for example because it was moved or its drive isn't
  connected. Its settings are kept, and it is looked for again when you come back to the window. You can't open it
  meanwhile, and the arrows skip it. The count at the top says how many are not found.
- **Changed** on a card means the file changed since you last had it here. Check its painted areas and its crop box.
  Opening the picture removes the mark.
- **Crop box** on a card means you set its crop box by hand. **Auto crop** crops the picture to it; **Save all** does
  not crop. If the file's size changes, the box is removed and the app tells you.
- A **second window** opened while one is running starts empty and is not remembered. The first window keeps the
  list, and pictures sent by other RulZ apps go to it while it is open.
- When **pictures arrive from another RulZ app** while the restored list is showing and you haven't done anything
  with it yet, the app asks: **Add to the list** (the default, also with Esc) or **Start fresh with these**. It says
  when painted areas, crop boxes or own values would be lost by starting fresh.

</details>

## Thumbnails only show color noise and painted areas

The cards on the main screen show **Color noise removal**, any [painted shadow areas](Image-Preparer-Shadow-Areas) and
what the [Remove brush](Image-Preparer-Remove-Brush) filled, nothing else. JPEG squares and fine detail are far too
small to see at thumbnail size, so the app doesn't spend time on them there.

Open a picture to judge those two. Each card lists the values it will be saved with, for example *Noise 50  JPEG 30*,
*Shadows* if you painted shadow areas, *Remove* if you used the Remove brush, or *No changes*. **Filling…** or **Not
filled** on a card means its thumbnail still shows what you painted over.

## The before-and-after view

Click a picture to see the original and the cleaned version side by side, or with a slider between them.

<details>
<summary>More details</summary>

Click a picture to open it full size. The original and the cleaned version appear together:

![Side-by-side view](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/02-side-by-side.png)

| Do this | To |
| --- | --- |
| **Side by side** / **Slider** buttons, or press **V** | Switch between two panes and one picture with a divider you drag, or move with **Shift** + **←** / **→** (double-click the divider to put it back in the middle) |
| Scroll the mouse wheel | Zoom in and out |
| Drag the picture | Move around when zoomed in |
| Double-click the picture, or **Fit** / **100%** | Switch between the whole picture and actual pixels |
| **←** / **→**, or the arrow buttons | Go to the previous or next picture (right after you drag a slider, ← / → nudge that slider instead; click the picture to switch back) |
| **Esc**, or **All images** | Go back to the main screen (while painting, Esc stops painting first) |
| **R** | Switch between the [Shadow](Image-Preparer-Shadow-Areas) and the [Remove](Image-Preparer-Remove-Brush) brush |
| **B** / **E**, **[** / **]**, **Ctrl+Z** | Paint or erase with the chosen brush, change its size, undo its last stroke |

Both sides zoom and move together. Judge noise and JPEG damage at **100%**: that's the only zoom where you see the
real pixels. The app remembers whether you last used **Side by side** or **Slider**. While the cleaned version is
being worked out, its label says **Processing…** instead of **Processed**.

![Slider view](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/03-slider.png)

</details>

## Saving

**Save all…** writes every picture to a folder you pick, each with its own settings. **Save selected…** (right-click)
does the same for the selected ones. Your originals are never changed.

<details>
<summary>More details</summary>

Click **Save all…** and pick a folder. Every picture in the list is written there with its own settings, and a
progress window lets you **Cancel** part-way. Pictures that are **Not found** are left out. At the end, the app tells you how many it saved, how many caption
files it copied or kept and how many pictures were left out, lists the first 10 that failed (and says how many more did) and offers **Open folder**.

- **Save selected (N)…** saves only the selected pictures, in the same way. The files of the other pictures in the
  list are not written over either.
- **Pictures painted with the [Remove brush](Image-Preparer-Remove-Brush)** are filled first. Without its setup
  nothing is saved, and a picture that can't be filled is not written.
- **A filter doesn't limit Save all.** It saves the hidden pictures too, and asks or says so first, for example
  *All 40 pictures are saved, also the 12 the filter hides.*
- **Names are kept.** `beach.jpg` is saved as `beach.jpg` in the folder you picked. The type can change: see
  [File formats](#file-formats).
- Before saving, the app may show **Looking at the pictures…** for a moment: it checks which HEIC and AVIF
  pictures need to become PNG. **Cancel** there saves nothing.
- **No picture in the list is ever written over.** If you pick the folder the pictures came from, the copy gets
  `_prepared` added (`beach_prepared.jpg`). Two pictures with the same name from different folders become
  `beach.jpg` and `beach_prepared.jpg` (then `_prepared_2` and so on), and if one of them lives in the folder you
  picked, neither takes its place.
- **No two pictures share a name**, even with different types, because their caption files would have the same
  name: `a.jpg` and `a.png` become `a.jpg` and `a_prepared.png`. `_prepared` is also added when the output folder
  already holds another picture or video of that name (for example `beach.png` or `beach.mp4` when you save
  `beach.jpg`). A `.txt` file alone does not count.
- **Files already in the output folder:** the app asks before writing over them. Saving the same list into the
  same folder again gives the same names.
- **Every picture that is found is saved**, including ones with no changes (*No changes* on the card), so the output folder holds
  the whole set. Those are copied exactly as they are, so they don't lose any quality to being saved again. (A
  photo marked as turned sideways is saved again the right way up, as is a CMYK JPG. A TIFF that's saved as PNG
  is written anew too, and so are [HEIC and AVIF](#heic-and-avif) pictures.)
- On a PC with 16 GB of memory or more, two pictures are saved at the same time, which finishes a batch sooner.
  With **Best quality (AI)**, they're done one at a time when any picture uses JPEG artifact removal.
- If **Best quality (AI)** is on and any picture uses JPEG artifact removal, the app makes sure the AI is set up
  before it starts.

</details>

## Captions

A caption file that lies beside a picture is copied with the saved picture.

<details>
<summary>More details</summary>

- A caption is a `.txt` file with the picture's name, in the picture's own folder: `photo.txt` for `photo.jpg`.
- **Save all** and **Auto crop** copy it, unchanged, beside the saved picture. It gets the same name as the
  picture, so `a_prepared.png` comes with `a_prepared.txt`. A picture that failed, was cancelled or had nothing
  found gets no caption. **Auto crop** with [Each match separately](Image-Preparer-Auto-Crop#one-crop-per-match)
  copies no captions.
- **When the output folder already has captions with other text**, the app says how many picture and caption
  files are there and asks:
  - **Replace both**: the pictures and the captions there are replaced. Text you edited in that folder is lost.
  - **Replace pictures, keep captions**: the pictures are saved and those captions are left alone. Missing
    captions are still copied. When no picture would be replaced, this button is **Keep the captions there**, and it
    is the default.
  - **Cancel** (or Esc): nothing is saved. It is the default when pictures would be replaced.
- If a caption can't be copied, the picture still counts as saved, and **Problems** lists it.
- If a picture has no caption of its own but the output folder already has a `.txt` with its name, that file is
  left as it is, and the closing message says so.

</details>

## File formats

It reads JPG, PNG, WebP, BMP, TIFF, HEIC and AVIF. **File types** decides which type each picture is saved as;
[HEIC and AVIF](#heic-and-avif) pictures become JPG or PNG.

**Before you publish a dataset:** cleaned, filled and cropped JPG, PNG and WebP pictures keep the camera details, artist and
copyright, but not the GPS location. Pictures with *No changes* are copied as they are and **keep everything, GPS
location included** (HEIC and AVIF pictures are never copied: they are written anew, without it).

<details>
<summary>More details</summary>

**It reads:** JPG (`.jpg`, `.jpeg`, `.jpe`, `.jfif`), PNG, WebP, BMP and TIFF, in 8-bit or 16-bit, color or
black-and-white, and HEIC, HEIF and AVIF. Photos the camera marked as turned sideways are shown and saved the right way up.

**File types** (beside **Save all…**, and on the Auto crop screen; one setting, remembered) has two choices:

- **Training-ready** (the default): TIFF (`.tif`, `.tiff`) is saved as PNG, because RulZ Trainer doesn't read TIFF.
  `.jpe` and `.jfif` become `.jpg`, because RulZ Training Captioner and some other programs don't take them. Every other
  type stays as it is. A converted picture stays upright, keeps 16-bit, transparency and the color profile, and keeps
  the camera details without the GPS location.

  Only the **first page** of a multi-page TIFF is kept. A mask saved as an extra channel, as Photoshop can do, is left
  out, and so is the hidden color under fully transparent areas.
- **Keep each picture's type:** every picture keeps its own type.

With either choice, HEIC and AVIF pictures are saved as JPG, or as PNG when they have transparency. A PNG, WebP or TIFF with
transparency that is named `.jpg` is saved as `.png`, and a CMYK picture is converted to sRGB with its own color profile.

**How each type is saved:**

| Format | How it's saved |
| --- | --- |
| JPG | Quality 97 (very high), 8-bit, full color resolution (4:4:4) |
| PNG | Lossless; 16-bit stays 16-bit; transparency kept |
| WebP | Lossless, 8-bit; transparency kept |
| TIFF | Saved as PNG with **Training-ready**, else as TIFF. 16-bit stays 16-bit; transparency and the color profile are kept (see the limits below) |
| BMP | 8-bit |
| HEIC, HEIF, AVIF | Saved as JPG (quality 97), or as PNG when the picture has transparency |

Transparent areas are left exactly as they were; only the visible picture is cleaned.

**Limits:**

- A black-and-white TIFF loses its transparency when it's cleaned, cropped or saved as PNG, and a 16-bit
  one with transparency is then saved as 8-bit.
- These TIFFs can't be read: 32-bit whole-number or signed pixels, 16-bit color saved "per channel" (planar), and
  floating-point ones whose values aren't about 0 to 1 (for example 0 to 255).
- Of a file with several pictures in it (a TIFF with pages, an animated WebP or PNG), only the first is cleaned and
  saved, or turned into a PNG. Of a HEIC or AVIF file (a burst, a live photo), only the main picture is used.
- A JPG with a side over 65,500 pixels can't be read. A WebP can't hold more than 16,383 pixels a side.

**Color profiles are kept.** A photo's color profile (for example Display P3 from a phone or Adobe RGB from a
camera) is copied into the cleaned or cropped JPG, PNG, WebP or TIFF, so other apps show the same colors as in the
original. Before 0.5.0 (TIFF: before 0.9.0) it was dropped, and such photos looked duller in other apps.

**Camera details (EXIF)** in cleaned, shadow-lifted, filled and cropped JPG, PNG and WebP pictures, since 0.9.0:

| Kept | Left out |
| --- | --- |
| Camera make and model, lens, software, artist, copyright | GPS location |
| Dates and times taken | Thumbnails, XMP, comments |
| Exposure: shutter speed, aperture, ISO, flash, focal length and so on | The camera maker's notes, serial numbers and IDs |

A TIFF saved as PNG keeps the same details (a BigTIFF's camera details and color profile are not read). BMP pictures
and pictures saved as TIFF get none.

</details>

## HEIC and AVIF

Phone photos (`.heic`, `.heif`) and `.avif` pictures open like any other picture. They are saved as JPG at quality
97, or as PNG when they have transparency. Your originals are never changed. Added in version **0.16.0**.

<details>
<summary>More details</summary>

- **Always written anew.** Also a picture with *No changes* is saved as a new JPG or PNG, never copied. It keeps the
  camera details, without the GPS location.
- **Transparency** decides between JPG and PNG. A picture that can hold transparency but has no see-through parts
  becomes a JPG.
- **The content counts, not the name.** A HEIC file named `.jpg`, as some phones and chat apps make them, is saved
  as a real JPG, or as `.png` when it has transparency. One without
  transparency that is named like another type, such as `.webp`, is saved as that type.
- **The new name** is the old one with the new ending. In the picture's own folder, `photo.heic` is saved as
  `photo_prepared.jpg`, so the original keeps its name and caption.
- **One picture per file:** of a burst or a live photo, only the main picture is used.
- **Colors:** HDR photos become normal (sRGB) colors. An HDR gain map is ignored, and so is a crop stored in an
  AVIF file. 10- and 12-bit pictures are saved as 8-bit. A color profile such as Display P3 is kept.
- **Packages:** these pictures need `pillow` and `pillow-heif`. If a card says one is missing, see
  [Troubleshooting](Image-Preparer-Troubleshooting#a-card-says-heic-or-avif-pictures-need-a-package).

</details>
