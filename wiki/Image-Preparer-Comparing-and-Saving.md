# Comparing and Saving

## Adding pictures

- **Add images** opens a file picker (it remembers the last folder you used).
- **Drag** pictures or whole folders onto the window. Folders are searched all the way down, including subfolders.
- A picture that's already in the list isn't added twice.
- To remove pictures from the list, select them (hold **Ctrl** or **Shift** to select several) and press
  **Delete**, or right-click and choose **Remove from list**. **Clear** empties the whole list (it asks first).
  Neither touches the files on your disk.
- Right-clicking a picture on the main screen offers **Open**, **Auto crop (N)…** for the selected pictures,
  **Use global settings** (only when a selected picture has its own values) and **Remove from list (N)**.

## Thumbnails only show color noise and shadows

The cards on the main screen show **Color noise removal** and any [painted shadow areas](Image-Preparer-Shadow-Areas) only. JPEG squares and fine detail are far too small to
see at thumbnail size, so the app doesn't spend time on them there. Open a picture to judge those two. Each card
lists the values it will be saved with, for example *Noise 50  JPEG 30*, *Shadows* if you painted shadow areas, or
*No changes*.

## The before-and-after view

Click a picture to see the original and the cleaned version side by side, or with a slider between them.

<details>
<summary>More details</summary>

Click a picture to open it full size. The original and the cleaned version appear together:

![Side-by-side view](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/02-side-by-side.png)

| Do this | To |
| --- | --- |
| **Side by side** / **Slider** buttons, or press **V** | Switch between two panes and one picture with a divider you drag (double-click the divider to put it back in the middle) |
| Scroll the mouse wheel | Zoom in and out |
| Drag the picture | Move around when zoomed in |
| Double-click the picture, or **Fit** / **100%** | Switch between the whole picture and actual pixels |
| **←** / **→**, or the arrow buttons | Go to the previous or next picture (right after you drag a slider, ← / → nudge that slider instead; click the picture to switch back) |
| **Esc**, or **All images** | Go back to the main screen (while painting shadows, Esc stops painting first) |
| **B** / **E**, **[** / **]**, **Ctrl+Z** | Paint or erase [shadow areas](Image-Preparer-Shadow-Areas), change the brush size, undo a stroke |

Both sides zoom and move together. Judge noise and JPEG damage at **100%**: that's the only zoom where you see the
real pixels. The app remembers whether you last used **Side by side** or **Slider**. While the cleaned version is
being worked out, its label says **Processing…** instead of **Processed**.

![Slider view](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-preparer/screenshots/03-slider.png)

</details>

## Saving

**Save all…** writes every picture to a folder you pick, each with its own settings. Your originals are never changed.

<details>
<summary>More details</summary>

Click **Save all…** and pick a folder. Every picture in the list is written there with its own settings, and a
progress window lets you **Cancel** part-way. At the end, the app tells you how many it saved, lists the first
10 that failed (and says how many more did) and offers **Open folder**.

- **Names are kept.** `beach.jpg` is saved as `beach.jpg` in the folder you picked.
- **No picture in the list is ever written over.** If you pick the folder the pictures came from, the copy gets
  `_prepared` added (`beach_prepared.jpg`). Two pictures with the same name from different folders become
  `beach.jpg` and `beach_prepared.jpg` (then `_prepared_2` and so on), and if one of them lives in the folder you
  picked, neither takes its place.
- **Files already in the output folder:** the app asks *Replace files?* before writing over them.
- **Every picture is saved**, including ones with no changes (*No changes* on the card), so the output folder holds
  the whole set. Those are copied exactly as they are, so they don't lose any quality to being saved again. (A
  photo marked as turned sideways is saved again the right way up, as is a CMYK JPG.)
- On a PC with 16 GB of memory or more, two pictures are saved at the same time, which finishes a batch sooner.
  With **Best quality (AI)**, they're done one at a time when any picture uses JPEG artifact removal.
- If **Best quality (AI)** is on and any picture uses JPEG artifact removal, the app makes sure the AI is set up
  before it starts.

</details>

## File formats

It reads JPG, PNG, WebP, BMP and TIFF, and saves each picture in the format it came in.

**Before you publish a dataset:** cleaned and cropped JPG, PNG and WebP pictures keep the camera details, artist and
copyright, but not the GPS location. Pictures with *No changes* are copied as they are and **keep everything, GPS
location included**.

<details>
<summary>More details</summary>

**It reads:** JPG (`.jpg`, `.jpeg`, `.jpe`, `.jfif`), PNG, WebP, BMP and TIFF, in 8-bit or 16-bit, color or
black-and-white. Photos the camera marked as turned sideways are shown and saved the right way up.

**It saves in the same format as the original:**

| Format | How it's saved |
| --- | --- |
| JPG | Quality 97 (very high), 8-bit, full color resolution (4:4:4) |
| PNG | Lossless; 16-bit stays 16-bit; transparency kept |
| WebP | Lossless, 8-bit; transparency kept |
| TIFF | 16-bit stays 16-bit; transparency and the color profile are kept (see the limits below) |
| BMP | 8-bit |

Transparent areas are left exactly as they were; only the visible picture is cleaned.

**Limits:**

- A black-and-white TIFF loses its transparency when it's cleaned or cropped, and a 16-bit one with transparency
  is then saved as 8-bit.
- These TIFFs can't be read: 32-bit whole-number or signed pixels, 16-bit color saved "per channel" (planar), and
  floating-point ones whose values aren't about 0 to 1 (for example 0 to 255).
- Of a file with several pictures in it (a TIFF with pages, an animated WebP or PNG), only the first is cleaned and
  saved.
- A JPG with a side over 65,500 pixels can't be read. A WebP can't hold more than 16,383 pixels a side.

**Color profiles are kept.** A photo's color profile (for example Display P3 from a phone or Adobe RGB from a
camera) is copied into the cleaned or cropped JPG, PNG, WebP or TIFF, so other apps show the same colors as in the
original. Before 0.5.0 (TIFF: before 0.9.0) it was dropped, and such photos looked duller in other apps.

**Camera details (EXIF)** in cleaned, shadow-lifted and cropped JPG, PNG and WebP pictures, since 0.9.0:

| Kept | Left out |
| --- | --- |
| Camera make and model, lens, software, artist, copyright | GPS location |
| Dates and times taken | Thumbnails, XMP, comments |
| Exposure: shutter speed, aperture, ISO, flash, focal length and so on | The camera maker's notes, serial numbers and IDs |

Cleaned BMP and TIFF pictures get none.

</details>
