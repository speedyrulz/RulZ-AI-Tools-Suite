# Exporting

Click **Export Image…** (Ctrl+E) to save the grid as one picture. Empty slots are left blank: their dashed outlines
show only on screen.

Export makes a picture. To keep the grid itself and change it later, use
[Save grid](Image-Grid-Building-a-Grid#saving-and-opening-a-grid).

![The Export window with its size, format and preview](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-grid/screenshots/03-export.png)

## Size

- **Full resolution (100%)** is the size where no picture is shrunk (each tile is as wide as the widest picture and
  as tall as the tallest), so the largest pictures keep their original resolution. With
  [Crop to shape](Image-Grid-Building-a-Grid#pictures-of-different-shapes), it's the cropped pictures that count.
- A [detail](Image-Grid-Building-a-Grid#details) under each picture makes the image taller; **Instead of the image** shows
  only the details. The red outline is in the file. With **Crop to shape**, a detail larger than the cropped
  pictures is shrunk to fit the tile.
- **Scale (% of original)** goes from 1% to 200%. The slider covers 1% to 100%; to go higher, type the number
  (up to 200; anything higher counts as 200, and the box changes to say so) in the box next to it.
- The **100%**, **75%**, **50%**, **25%** and **10%** buttons jump straight to those sizes.
- The **Output resolution** box shows the exact width and height in pixels of the file you'll get.
- Above 100% the pictures are enlarged, so they'll look softer.
- Under the size, the box shows roughly how much memory saving will need.

<details>
<summary>What decides the memory</summary>

- Your pictures are drawn in one at a time, so they're never all in memory at once.
- If none of them is cropped or enlarged and the scale gives each one a whole number of pixels (pictures of the same size at 100% or
  50%, for example), the finished image is also made a few rows at a time, which needs far less memory.
- Otherwise (pictures cut by **Crop to shape**, smaller pictures enlarged to fill their tiles, a scale above 100%, or one that gives a fraction of a pixel)
  the whole finished image has to fit in memory.
- With a [detail](Image-Grid-Building-a-Grid#details), the whole finished image always has to fit in memory, so a very large
  one needs much more.

</details>

## Format

| Format | When to use it |
| --- | --- |
| **PNG (lossless)** | The default. Best quality, and the only one that keeps a transparent background. Bigger files. |
| **JPG (smaller file)** | Much smaller files. Set **JPG quality** with its slider, from 10 to 100 (92 at the start). A transparent background turns white. JPG can't be more than 65,500 pixels wide or tall. |

## Preview and saving

The preview shows the result and its real size; **Save…** (or Enter) writes it as one PNG or JPG.

- **The name you type decides the format:** `grid.png` is always a real PNG, whichever format is picked. End the name with
  `.png` or `.jpg`; other endings, such as `.bmp` or `.webp`, aren't accepted.
- **You can't save over one of the grid's own pictures.** Pick another name.
- **Every picture must still be there.** Any that were moved, renamed or deleted are listed before anything is saved. Put
  them back (or reconnect the drive), use **Grid** > **Find missing images…**, or remove them from the grid, and try again.
- **A picture cropped, turned on its side or replaced by one of another shape** in another program after you added it stops the save with a message naming it.
  Remove it from the grid and add it again.

<details>
<summary>More details</summary>

**The preview**

- For a large grid it's shrunk to fit, and the note under it says the real size of the saved file.
- A picture whose file has gone still shows, from the small copy the app keeps.

**Choosing a name**

- The suggested name is `RulZ Image Grid.png` (or `.jpg`). `.jpeg`, `.jpe` and `.jfif` work for a JPG too.
- Typing `grid.png` while **JPG** is picked switches the **Format** choice to match. If that format can't be used at this
  size, nothing is saved and a message says why.
- A folder you can't save into is reported straight away, before the picture is drawn.

**While it saves**

- The window shows its progress, and the size, format and quality controls are locked.
- **Cancel** turns into **Stop**. **Stop** (or **Esc**, or the window's close button) ends the save: nothing is written, and
  a file that was already there is left as it was.
- When it's done, the bar at the bottom of the main window says where the file went.
- Before you save, **Cancel** (or **Esc**) closes the window without saving.

**Saving over an existing file**

- The old file is only replaced once the new one is complete, so if a save fails, it is still there.
- The new file is first written under a random temporary name, so no other file in the folder is ever overwritten or
  deleted.

**A picture you edited after adding it**

- As long as it keeps its shape, it is saved as it is now. A resized copy of the same shape is fine.

</details>

## Copying instead of saving

**Copy** puts the grid on the clipboard as one picture at the scale you set, so you can paste it into another app. The
window stays open. The format and JPG quality are for files only.

- **Copy** works up to **40 megapixels**. Above that it's greyed out: lower the scale.
- A transparent background stays transparent in apps that can read it; others get it on white.
- While it copies, **Stop** (or **Esc**, or the window's close button) ends it.

To copy the whole grid without opening this window, press **Ctrl+C** in the main window (see
[Copy and paste](Image-Grid-Building-a-Grid#copy-and-paste)).

## Warnings

The Export window warns you before you save when:

- the image would be **too large to make** at all (over 500 million pixels): lower the scale;
- it's **very large** (over 150 million pixels), so saving may take a while, or saving needs a lot of memory (over
  1 GB);
- a **JPG** would be too wide or tall, or would lose the **transparent** background;
- the scale is **above 100%**, so the pictures will look softer;
- the image is over **40 megapixels**, so **Copy** is greyed out.

For an image that's too large, or a JPG that's too wide or tall, **Save…** is greyed out until you lower the scale
(or switch to PNG).

If saving fails because the PC ran out of memory, try a lower scale.
