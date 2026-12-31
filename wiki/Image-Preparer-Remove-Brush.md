# Remove Brush

Paint over a watermark, a date or text and RulZ Image Preparer fills the area with what could have been there. An AI
model (big-LaMa) does it on your processor: no graphics card is needed. Added in version **0.19.0**.

**What was hidden is made up,** from the surroundings. Don't use it on eyes, faces or text you need. Only change
pictures you have the right to change. Your original files are never changed.

## How to use it

1. Click a picture to open it on its own.
2. Below the sliders, choose **Remove** beside **Shadow** (or press `R`). The first time, the app offers the
   [setup](#setting-it-up).
3. Click **Paint** (or press `B`) and drag over the mark. **Paint a bit wider than the mark**: a soft edge left
   outside the paint stays in the picture.
4. Let go. The area is tinted and the app says **Filling…** (for several areas, **Filling… 2 of 5**).
5. Look at the **Processed** side. If something is left over, paint more.
6. Click **Paint** again (or press `Esc`) to stop painting.

It does best on small marks over even ground. On patterns, fine structure or large areas it can leave a visible
smear.

## Controls

The Shadow and the Remove brush each have their own strokes, undo, clear and size.

| Control | What it does |
| --- | --- |
| **Paint** (`B`) / **Erase** (`E`) | Left-drag to mark an area, or to rub out part of what you painted. Right-drag moves the picture. |
| **Brush** (`[` / `]`) | The brush size (1 to 100, first 25), remembered. |
| **Show areas** | Keeps the areas of the chosen brush visible when you're not painting. |
| **Undo** (`Ctrl+Z`) | Takes back the last stroke of the chosen brush. |
| **Clear** | Removes all you painted with the chosen brush on this picture. |
| **Cancel** | Stops the filling and keeps your strokes: **Not filled yet**, with a **Fill** button. If the last area was already being filled, its result still appears a moment later. Saving or cropping fills them anyway. |

The **Original** side shows the mark, tinted red while you paint. On the **Processed** side a filled area is outlined
while the mouse is over the picture with the brush, or with **Show areas** on.

## Saving and cropping

- The fill comes first, before the clean-up sliders and shadows, in the editor, the thumbnails, **Save all**,
  **Save selected** and [Auto crop](Image-Preparer-Auto-Crop) (also with its clean-up box off).
- The fill changes only the painted pixels. A painted picture is written anew, never copied: a JPG is saved again at
  quality 97, while PNG and TIFF lose nothing outside the paint when nothing else is changed.
- **The mark is never saved unfilled.** If the brush isn't set up, the app offers the setup first, and if you decline,
  nothing is saved or cropped. A picture that can't be filled is not written (a file already there stays as it was)
  and is listed with the reason; the others are saved.
- A card shows **Remove** in its red badge, or on the picture beside **Custom** when the slider values need that room.
  **Filling…** or **Not filled** on it means its thumbnail still shows the
  mark; hover over the card to see why.
- Strokes are remembered when you close the app. **Copy settings** never copies them.
- The background workflow step does not use the Remove brush.

## Setting it up

The setup is offered when you choose **Remove**, or before you save or crop painted pictures.

| What | Size | Where it goes |
| --- | --- | --- |
| **onnxruntime** (MIT licence), which runs the model | about 20 MB | The app's own `.venv` folder |
| **The big-LaMa model** from [huggingface.co/smile-forge/big-lama-onnx](https://huggingface.co/smile-forge/big-lama-onnx), labelled Apache-2.0 by its publisher | 209 MB | `%LOCALAPPDATA%\RulZ\Image Preparer\models` (`big-lama.onnx`) |

Click **Set up**. The app checks the file's size and checksum. It takes about 1.3 GB of memory while it fills, and a
few seconds for each mark.

Filled areas are kept in `%LOCALAPPDATA%\RulZ\Image Preparer\removed` (at most 500 MB, the oldest used go first), so
a picture you filled before opens at once. You can delete the folder at any time.

If something goes wrong, see [Troubleshooting](Image-Preparer-Troubleshooting#remove-brush-problems).
