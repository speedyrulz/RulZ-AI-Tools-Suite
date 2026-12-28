# Distortion Repair

Straighten a bent lens, a leaning building or a tilted horizon once, and every clip and frame you export from that video gets the same fix. The window holds the adjustments of RulZ Image Distortion Repair and shows them on the frame you are looking at.

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/distortion-repair.png" alt="The Distortion repair window: Auto perspective has straightened a building's leaning sides and the automatic crop has removed the empty corners" width="800">

## Open, adjust, save

1. Go to a frame that shows the problem well (straight lines that should be straight).
2. Press **D**, or click **Distortion repair…** on the crop row.
3. Turn on the panels you need and adjust them. The picture updates as you go.
4. Click **Save**.

From then on the preview (also while playing), frame PNGs, the Export dialog and Quick export all use the adjustments, and a red **distortion repaired** label appears. Hover over it to see what is on. Press **D** again to change the adjustments, or **Clear** to remove them.

**Cancel** (or **Esc**) closes the window without saving, and asks first if you changed anything. Opening another video starts clean.

## The panels

| Panel | What it does |
| --- | --- |
| Distortion | Manual barrel, pincushion or fisheye correction, intensity 0 to 100 |
| Volume deformation | Corrects the stretched look of wide-angle shots: horizontal/vertical (cylindrical) or diagonal (spherical) |
| Perspective | **Auto** (verticals and horizontals, verticals only, or horizontals only), or draw 2 verticals, 2 horizontals, a rectangle or 8 points. Then fine-tune intensity, up/down, left/right and the H/V ratio. |
| Reshape | Mesh warp on a 4×4 to 32×32 grid: free transform, perspective and anamorphosis modes |
| Horizon | **Auto**, or draw a line that should be level (or upright); angle −90° to 90° |
| Crop | Automatic crop to the largest area without empty corners (on by default), or a manual crop with an aspect ratio. A custom ratio is one number (`2.39`), `W/H` or `W:H`, between 0.01 and 100. |
| Miniature effect | Tilt-shift blur with a draggable sharp band, blur intensity and bokeh shape |

The switch in a panel's header turns it on or off, and ↺ resets it. **Reset all** clears everything. Double-click a slider to restore its default.

Automatic lens-profile correction is not available, because video files carry no lens data. Use the manual **Distortion** panel instead.

## Drawing on the picture

The perspective lines, horizon line, reshape grid, crop and miniature band are drawn on the picture. Their options appear along the bottom of the window.

| Action | Key or button |
| --- | --- |
| Keep the change | **Enter**, or Apply |
| Drop the change | **Esc** |
| Start the drawing over | Reset |
| See the result while drawing perspective or horizon lines | Preview (click **Edit** to go back to the lines); for perspective, tick **Automatic preview** to see it each time you finish a line |
| Undo / redo | Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z), or Undo / Redo |
| Save the adjustments and close | Ctrl+S (1.19.3+), or Save |
| Fit the picture / view at 100% | Ctrl+0 / Ctrl+1, or Fit / 1:1 |
| Compare with the original | **Show original** (click again to go back) |
| Grid overlay | Grid |

## Reuse adjustments

- **Save to file…** writes the adjustments to a `.json` file, and **Load from file…** reads one back.
- **Use last saved** loads whatever you saved most recently, from any video. Handy for a lens correction that suits every clip from one camera.

## Things to know

How the repair works with the crop box, rotate and flip, and the other tools.

<details>
<summary>More details</summary>

- **Crop box:** the main window's crop box works on the corrected picture. When the repair crops away empty corners, the frame gets a little smaller and the crop box is fitted inside it.
- **Rotate and flip afterwards:** the adjustments stay on the picture they were drawn on. Rotating or flipping later turns the corrected picture as a whole. Reopening the window shows the frame the way it was turned when you made the adjustments.
- **Exports are re-encodes:** Lossless is greyed out while the repair is on, because every pixel changes. Each frame is corrected on the CPU between two ffmpeg steps and then encoded with NVENC. Cuts, audio, crop, scale, colour match and frame rate work as in any NVENC export.
- **Speed:** repaired exports are slower than plain ones. On a fast PC (12 cores):
  - 4K runs at about 28 frames a second. (Before 1.9.0 it was about 8.)
  - With the Miniature effect on, or a rotation or flip made after the adjustments, it is about 16.
  - Smaller video is quicker.
  - The frames go through as YUV 4:2:0, the form most video already has, with no conversion to RGB and back. Reading, correcting and writing run at the same time.
- **Variable frame rate:** phone video with a variable frame rate comes out at a constant rate (the average rate when the frame rate is "Same as source").
- **File names** gain `_repair`: `<video>_clip_1_00-3_00_repair.mp4`, `<video>_<time>_f123_repair.png`.

</details>

## See also

- [Exporting](Clip-Extractor-Exporting)
- [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip)
- [Troubleshooting](Clip-Extractor-Troubleshooting#the-distortion-repair-button-is-greyed-out)
