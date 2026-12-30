# Crop, Rotate and Flip

## Crop

Press **C** (or the **Crop** button) to show a crop box over the video.

- **Drag inside** the box to move it.
- **Drag an edge or corner** to resize it.
- **Drag outside** the box to draw a new one.
- With the keyboard, with the focus on the video: **Alt+arrows** move the box and **Alt+Shift+arrows** resize it (right and down make it larger). Hold a key down to go faster.

The size and position, in source pixels, are shown above the box and in the crop row.

### Aspect ratio

The **Aspect** menu locks the shape of the box:

- **Free**
- **Wide:** 16:9, 4:3, 3:2, 21:9, 2.39:1
- **Tall:** 9:16, 3:4, 2:3
- **Square:** 1:1
- **Custom:** type `W:H`, such as `5:4`, or a decimal

What happens to the box when you pick one:

- **Another aspect** grows the box to the largest one of that shape that fits the frame, as close as the frame allows to where the box was. A 9:16 box at the left edge becomes the 1:1 box at the left edge.
- **Free** keeps the box as it is.

### Output size

- **Crop size** exports the box at its native pixel size.
- **Scale to** lets you type an output width and height. The box locks to that shape. With an aspect preset chosen, editing one dimension fills in the other. The boxes take 2 to 16384 pixels in steps of 2, and the exported size is rounded to even numbers.

Use **Reset box** to return to the full frame.

### Things to know

- Crop and scale change the pixels, so the Export dialog offers **NVENC only** while a crop is active.
- Frame PNGs are cropped and scaled too.
- Rotating the video rotates the box with it, and the aspect flips (16:9 becomes 9:16).
- Crop works together with fixed-length clips.
- The order applied on export is: rotate, flip, crop, colour match, scale, then frame rate. (A lower frame rate is applied right after the crop instead, which is faster and gives the same pictures.) With [distortion repair](Clip-Extractor-Distortion-Repair) on, each frame is corrected before the crop, colour match and scale.
- With distortion repair on, the crop box works on the corrected picture. If the repair crops away empty corners, the frame gets a little smaller and the box is fitted inside it.
- **Known limit:** in a recording that changes picture size half-way, the crop in an exported clip can sit elsewhere after the change. The frame PNG saved with **S** follows the preview.

## Keep the crop for the next video

New in 1.16.0. Turn on **Settings > Keep crop and length for the next video** to carry your setup to the next video you open, also after **Close video**. It is off by default, and the app remembers the choice.

It carries:

- the crop box, with its **Aspect** choice
- the "Scale to" size
- [Fixed length](Clip-Extractor-Fixed-Length-Clips) on or off

It does **not** carry rotation, flip, colour match or distortion repair.

- A video with the same frame size gets the same box.
- Another frame size gets a box of the same shape, about as large for that frame and at the same place in it. A Free box over the whole frame covers the whole new frame, unless "Scale to" is on: then the box keeps the shape of that size, so the picture is not stretched.
- The crop is not carried if the picture was rotated, flipped or repaired, because the box was drawn on that picture. The status bar says so.
- Nothing is kept when you quit the app: only the menu choice is.

## Rotate

**R** (or the Rotate button) turns the picture **90° clockwise**. Four presses return it to upright.

Phone videos that carry their own rotation flag are shown upright automatically. The label beside the buttons shows your added rotation, whether the picture is mirrored, and the file's own flag.

## Flip

**F** (or the Flip button) mirrors the picture left to right.

Rotate and flip always act on **what you see on screen**, in any order: Rotate always turns the current view clockwise, and Flip always mirrors the current view. With distortion repair on, they turn the corrected picture as a whole; the adjustments stay on the picture they were drawn on.

## How exports treat them

| Export | Rotation | Flip |
| --- | --- | --- |
| Frame PNG | Pixels rotated | Pixels mirrored |
| NVENC re-encode | Baked into the pixels | Baked into the pixels |
| Lossless | Stored as a rotation flag in the file (saved as MKV for `.ts`, AVI and FLV sources, which have no such flag; an AVI with B-frames needs NVENC) | Not possible; use NVENC |

Rotation and flip reset when you open another video.

See [Exporting](Clip-Extractor-Exporting) for the full picture.
