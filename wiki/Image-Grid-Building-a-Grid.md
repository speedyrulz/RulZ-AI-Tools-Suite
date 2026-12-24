# Building a Grid

![The main window: toolbar, grid and side panel](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-grid/screenshots/02-light.png)

## Adding pictures

- **Add Images…** (Ctrl+O) picks files.
- **Drag and drop** files or folders onto the window. Over the grid, a red outline shows the spot they'll go in;
  dropped anywhere else, they go at the end.
- A folder's pictures are added in file-name order, the way people count: `img2` comes before `img10`. Only the
  pictures directly inside the folder are added; its subfolders are skipped.
- Big batches load several pictures at once, and the bar at the bottom counts them in ("Loading images… 37 of 500").
  Folders are read in the background ("Looking for images…"), so the window keeps working even for a big folder or
  a network drive.
- Supported: JPG, PNG, BMP, GIF, TIFF, WebP, ICO and JFIF. HEIC/HEIF need the free *HEIF Image
  Extensions* from the Microsoft Store; iPhone photos (.heic) also need the *HEVC Video Extensions* (a small charge),
  unless your PC already has them. Photos taken sideways are turned the right way up automatically.

If some files or folders can't be opened (damaged, not a supported picture, gone, or no permission to open them),
the app lists them and adds the rest. Files of other types, such as text files, are skipped without a pop-up. If nothing
else was dropped, the status line says *No supported image files found.*

## Arranging them

- **Drag a picture** to a new place in the grid. Press **Esc** while dragging to cancel.
- **Sort A–Z** puts them in file-name order, the way people count: `img2` comes before `img10`.
- Click a picture to select it. The bar at the bottom shows its name, size and where it is on your PC. Click an
  empty spot to deselect.
- **Remove** (or **Delete**) takes the selected picture out of the grid. **Delete** does nothing while you're
  holding a picture to drag it. **Right-click** a picture for *Remove from grid* and *Show in File Explorer*
  (which tells you if the file has gone).
- Adding pictures in front of the selected one keeps the same picture selected.
- **Clear All** empties the grid (it asks first). Pictures that were still loading are dropped too.

Removing a picture only takes it out of the grid. Your files are never changed or deleted.

## Zoom

The **Zoom** slider in the toolbar changes how big the grid looks on screen, from 1% to 400%; it doesn't change the
exported image. **Fit** shows the whole grid (never bigger than 100%), **100%** shows it at full size, and
**Ctrl + mouse wheel** zooms too. The grid fits itself to the window until you zoom by hand.

To stay quick with hundreds of pictures, the app keeps a small copy of each one. When you zoom in, the pictures on
screen load a sharper copy in the background, so they may look soft for a moment before the full detail appears.

## The side panel

### Grid

| Setting | What it does | Default |
| --- | --- | --- |
| Columns | How many pictures across (1 to 100). The rows follow from how many pictures there are. | 3 |
| Padding (px) | The space between pictures and around the edge (0 to 5000). | 20, then set by **Auto-size** (below) when you add the first pictures, unless you already changed the padding or a text size |
| Background | White, Light gray, Dark gray, Black, or Transparent (PNG). Transparent shows as a checkerboard in the editor. | White |
| Text color | **Auto** picks black or white to stand out on the background, or choose Black, White or Gray. | Auto |
| Enlarge smaller images to fill tiles | Tiles are as wide as the widest picture and as tall as the tallest. On: smaller pictures are enlarged to fit the tile, keeping their shape. Off: they stay at their own size. Either way a picture sits centered at the bottom of its tile, on its label. | On |

Type a number in a box, click its small arrows, or press the Up and Down arrow keys.

### File names

**Show file name under each image** (on at the start) shows the name without its extension (`portrait_01.png`
shows as `portrait_01`). **File name size (px)** sets the text size (4 to 2000; 24 until **Auto-size** changes it).

### Row & column labels

- **Show column labels** and **Show row labels** turn each set on or off (both are on at the start).
- Type them in the boxes, **one per line**: column labels go left to right, row labels top to bottom.
- Or **double-click a header** on the grid to type its label there.
- **Label size (px)** sets the text size (4 to 2000; 30 until **Auto-size** changes it).
- A set you leave completely empty takes **no space in the saved image**. Until you type some, the grid shows faint
  *Column 1* / *Row 1* placeholders that are only there to click on; they aren't saved.

### Auto-size text & padding

Picks text sizes and padding that suit the size of your pictures. Handy when the pictures are very large or very
small and the sizes look wrong. It also runs by itself when you add the first pictures to an empty grid, unless
you've already changed the padding or a text size yourself.

### Output

Shows how many pictures there are and the grid's columns × rows, then the tile size and the size of the saved image
at 100%, in pixels.

> Sizes (padding and text) are in pixels of the **exported** image at 100%. On screen you usually see the grid
> scaled down, so the text may look smaller than it will be in the file.

Next: [Exporting](Image-Grid-Exporting).
