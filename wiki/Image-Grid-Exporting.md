# Exporting

Click **Export Image…** (Ctrl+E) to save the grid as one picture.

![The Export window with its size, format and preview](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-grid/screenshots/03-export.png)

## Size

- **Full resolution (100%)** is the size where no picture is shrunk (each tile is as wide as the widest picture and
  as tall as the tallest), so the largest pictures keep their original resolution.
- **Scale (% of original)** goes from 1% to 200%. The slider covers 1% to 100%; to go higher, type the number
  (up to 200; anything higher counts as 200, and the box changes to say so) in the box next to it. The **100%**, **75%**, **50%**, **25%** and **10%** buttons jump straight to
  those sizes. The **Output resolution** box shows the exact width and height in pixels of the file you'll get.
- Above 100% the pictures are enlarged, so they'll look softer.
- Under the size, the box shows roughly how much memory saving will need. Your pictures are drawn in one at a time, so
  they're never all in memory at once. If none of them is enlarged and the scale gives each one a whole number of pixels (pictures of the same size at 100%
  or 50%, for example), the finished image is also made a few rows at a time, which needs far less memory. Otherwise
  (smaller pictures enlarged to fill their tiles, a scale above 100%, or one that gives a fraction of a pixel) the
  whole finished image has to fit in memory.

## Format

| Format | When to use it |
| --- | --- |
| **PNG (lossless)** | The default. Best quality, and the only one that keeps a transparent background. Bigger files. |
| **JPG (smaller file)** | Much smaller files. Set **JPG quality** with its slider, from 10 to 100 (92 at the start). A transparent background turns white. JPG can't be more than 65,500 pixels wide or tall. |

## Preview and saving

The preview shows the result and its real size; **Save…** (or Enter) writes it as one PNG or JPG.

<details>
<summary>More details</summary>

The preview on the right shows the result. For a large grid it's shrunk to fit, and the note under it says the real
size of the saved file.

Click **Save…** (or press **Enter**) and choose where to save it; the suggested name is `RulZ Image Grid.png` (or
`.jpg`). The name you type decides the format: typing `grid.png` while **JPG** is picked saves a real PNG, and the
**Format** choice switches to match (if that format can't be used at this size, nothing is saved and a message says
why). Other endings, such as `.bmp` or `.webp`, aren't accepted: end the name with `.png`, or `.jpg` (`.jpeg`, `.jpe` and `.jfif` work too). **Cancel** (or
**Esc**) closes the window without saving. While it saves, the window shows its progress, and the size, format
and quality controls are locked. **Cancel** turns into **Stop** while it saves: **Stop** (or **Esc**, or the window's
close button) stops the save, nothing is written, and a file that was already there is left as it was. When it's
done, the bar at the bottom of the main window says where the file went.

A folder you can't save into is reported straight away, before the picture is drawn. You can't save the grid over
one of its own pictures: pick another name.

Saving over an existing file only replaces it once the new one is complete, so if a save fails, the old file is
still there. The new file is first written under a random temporary name, so no other file in the folder is ever
overwritten or deleted.

If a picture can't be found any more (moved, renamed or deleted after you added it, or on a drive that isn't
connected), **Save…** lists it before anything is saved: put it back (or reconnect the drive) or remove it from the
grid, and try again. The preview still shows it, from the small copy the app keeps.

</details>

## Warnings

The Export window warns you before you save when:

- the image would be **too large to make** at all (over 500 million pixels): lower the scale;
- it's **very large** (over 150 million pixels), so saving may take a while, or saving needs a lot of memory (over
  1 GB);
- a **JPG** would be too wide or tall, or would lose the **transparent** background;
- the scale is **above 100%**, so the pictures will look softer.

For an image that's too large, or a JPG that's too wide or tall, **Save…** is greyed out until you lower the scale
(or switch to PNG).

If saving fails because the PC ran out of memory, try a lower scale.
