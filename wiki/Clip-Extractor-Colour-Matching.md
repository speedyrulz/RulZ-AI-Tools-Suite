# Colour Matching

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/colour-match.png" alt="Colour match dialog" width="800">

Fix a video with the wrong colour balance or lighting by matching a person's **skin tone** to a **reference photo** of the same person.

## How to use it

1. Stop on a frame that clearly shows the person.
2. Press **B**, or click **Match colour...** on the crop row.
3. Click **Choose reference photo...** and pick a photo of the same person. JPEG, PNG, HEIC and most other formats work, and phone rotation is honoured.
4. Drag a **box over the skin** in the video frame, and another over the skin in the photo. A cheek or forehead works well. With no box, the whole image is used.
5. Check the **Result** panel, which updates live.
6. Click **Apply**.

## The options

| Option | What it does |
| --- | --- |
| Use only skin-coloured pixels | Inside each box, only skin-coloured pixels count, shown with a green tint. Hair, eyes, teeth and background are ignored. Untick it to use every pixel in the box. |
| Match contrast | Also matches how spread out the skin's brightness is. Untick to correct colour balance and exposure only. |
| Strength | Blends between the original (0%) and the full correction (100%). At 0% there is nothing to apply, so Apply leaves the video uncorrected (and Lossless stays available). |

With the keyboard, **Tab** to an image: the arrow keys make and move the sample box, **Shift+arrows** resize it and **Delete** removes it.

A reference photo with its own colour profile (Display P3 from an iPhone, Adobe RGB) is converted to sRGB first, so its skin is compared as it looks rather than as duller numbers.

The line under the images shows the average skin colour in the video, in the photo, and in the video after correction. If a box has too few skin-coloured pixels the app says so and falls back to every pixel in it.

## What Apply does

The correction becomes part of the view:

- the **preview** shows it
- **frame PNGs** include it
- every **export** includes it

It is applied through a lookup table that ffmpeg also uses, so an exported clip matches what you saw. **Lossless export is unavailable** while a correction is active, because the pixels change.

**Clear** (next to the "colour matched" label) removes it. Opening another video starts clean. The last reference photo is remembered.

## What it can and can't do

It matches the **average skin colour and brightness spread**. It fixes colour casts, under- or over-exposure and flat lighting across the whole picture.

It does not relight a face: a shadow across the cheek stays a shadow. It also assumes one lighting setup across the frame, so it works best on a shot where the person is lit consistently.

## Try it

The repository includes `samples/skin_cast.mp4`, a deliberately blue, under-exposed video, and `samples/skin_reference.png`, the same scene with correct colour. Open the video, match it to the photo, and the original skin tone comes back.

See [Exporting](Clip-Extractor-Exporting) and [Playback and Marks](Clip-Extractor-Playback-and-Marks).
