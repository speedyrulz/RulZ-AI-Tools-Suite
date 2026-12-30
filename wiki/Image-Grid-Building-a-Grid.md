# Building a Grid

![The main window: toolbar, grid and side panel](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-grid/screenshots/02-light.png)

## Adding pictures

- **Add Images…** (Ctrl+O) picks files.
- **Drag and drop** files or folders onto the window. Over the grid, a red outline shows the spot they'll go in;
  dropped anywhere else, they go at the end.
- A folder's pictures are added in file-name order, the way people count: `img2` comes before `img10`. Only the
  pictures directly inside the folder are added; its subfolders are skipped, unless the folder opens
  [From folders](#grids-from-folders).
- Big batches load several pictures at once, and the bar at the bottom counts them in ("Loading images… 37 of 500").
  Folders are read in the background ("Looking for images…"), so the window keeps working even for a big folder or
  a network drive.
- Supported: JPG, PNG, BMP, GIF, TIFF, WebP, ICO and JFIF. HEIC/HEIF need the free *HEIF Image
  Extensions* from the Microsoft Store; iPhone photos (.heic) also need the *HEVC Video Extensions* (a small charge),
  unless your PC already has them. Photos taken sideways are turned the right way up automatically.

If some files or folders can't be opened (damaged, not a supported picture, gone, or no permission to open them),
the app lists them and adds the rest. Files of other types, such as text files, are skipped without a pop-up. If nothing
else was dropped, the status line says *No supported image files found.*

## Copy and paste

**Ctrl+V** (or **Grid** > **Paste**) adds what you copied at the end of the grid:

- **Files and folders** copied in File Explorer are added as if you dropped them. A single grid file opens.
- **A picture** copied in another app (a screenshot, or *Copy image* in a browser) is added too. It can have at most
  100 megapixels (and 65,535 pixels on a side). A copied link or address is never followed.

If there are both files and a picture, the files are used, unless the app can't open any of them.

A pasted picture is saved as a PNG named `Pasted <date> <time>.png` in `%APPDATA%\RulZ Image Grid\Pasted`, because a grid
is made of files. When you [save the grid](#saving-and-opening-a-grid), it gets its own copy beside the grid file. To
delete old ones, see [Clear pasted pictures](Image-Grid-Settings-and-Troubleshooting#pasted-pictures).

**Ctrl+C** (or **Grid** > **Copy grid**) copies the finished grid as one picture, to paste in a chat, a document or an
image editor. It looks as an export would. A copy has at most **40 megapixels**: a bigger grid is scaled down, and the
bar at the bottom says so. A transparent background stays transparent in apps that can read it; others get it on white.
To copy at a size you choose, use [Copy in the Export window](Image-Grid-Exporting#copying-instead-of-saving).

While you're typing in a box, **Ctrl+C** and **Ctrl+V** copy and paste text in that box instead.

## Grids from folders

To compare sets of pictures, keep each set in its own folder. Then:

- drop two or more folders onto the window, or
- click **Arrange** > **From folders…** and pick the folders, or the folder they are in.

One folder that holds no pictures itself, only subfolders with pictures, works the same way. (With **From folders…**, a
folder's own pictures are left out and its subfolders are used.) The **From folders** window asks what to do and draws
the result:

- **Each folder is a row**, **Each folder is a column**, or **Just add the images**.
- **By file name:** pictures with the same name go together, whatever their extension. **By position:** the first
  picture of every folder goes together, then the second, and so on.

A picture that a folder doesn't have leaves an empty slot. The folder names become labels. With **By file name**, the
file names label the other side if all of them are 24 characters or shorter.

The new grid replaces the pictures and labels you had (**Undo** brings them back) and has
[Keep rows and columns](#empty-slots-and-keep-rows-and-columns) on. If the old grid has
[something to lose](#saving-and-opening-a-grid), the app asks whether to save it first. Folders without pictures are left out. If you drop
loose pictures along with the folders, everything is just added. A grid has at most 100 columns; if one direction needs
more, choose the other.

## Arranging them

- **Drag a picture** to a new place in the grid. Press **Esc** while dragging to cancel.
- **Arrange** (**Arrange ▾** in the toolbar, or **Arrange** in the new look's header) has:
  - **From folders…** (see above).
  - **Swap rows and columns:** turns the grid on its side, labels included. It's greyed out for a grid with more than
    100 rows.
  - **By numbers in the names…:** lines the pictures up by what changes in their file names
    (see [below](#by-numbers-in-the-names)).
  - **Text from generation settings…:** writes how the pictures were made under them
    (see [below](#text-from-generation-settings)).
  - **Sort A–Z:** puts the pictures in file-name order, the way people count (`img2` comes before `img10`), and closes
    any gaps. It goes by file name, even where you changed the text under a picture.
- Click a picture to select it. The bar at the bottom shows its name, size and where it is on your PC. Click an
  empty spot to deselect. Without a mouse, press **Tab** until the grid is outlined, then use the **arrow keys**,
  **Home** and **End**; the **Menu key** or **Shift+F10** opens the right-click menu (1.14.2+). **Alt+arrow keys** (1.14.4+) move
  the selected picture one place, as dragging it does; the right-click menu has *Move left*, *right*, *up* and *down*
  too.
- **Remove** (or **Delete**) takes the selected picture out of the grid. **Delete** does nothing while you're
  holding a picture to drag it. **Right-click** a picture for *Edit text*, *Remove from grid*, *Remove and leave a gap*,
  *Show in File Explorer* (which tells you if the file has gone), [Mark a detail…](#details) and, while there is one,
  *Clear detail*.
- Adding pictures in front of the selected one keeps the same picture selected.
- **Clear All** empties the grid (it asks first, and offers to save if
  [something would be lost](#saving-and-opening-a-grid)). Pictures that were still loading are dropped too. **Undo** brings the grid back.

Removing a picture only takes it out of the grid. Your files are never changed or deleted.

## By numbers in the names

**Arrange** > **By numbers in the names…** lines up the pictures on the grid by what changes in their file names. It
needs at least two pictures.

For example, with the samples of a training run it puts the **steps across** and the **person, kind and sample number
down**, with labels such as *Step 500*. A sample that is missing leaves an empty slot.

### What it reads in the names

It knows the names that RulzTrainer writes:

- `step000500_1`
- `step000500_face_1` (also `body`, or `check-<name>`)
- `step000500_<person>_face_1`
- `edit_<name>_step000500_1`

Each of these can have a racer's name in front. These rules are used when at least half the names are like this.

In other names, every number that changes can go across or down. It is named after the word before it (`cfg7` is
*Cfg*), or else *Number*. Words that differ between the names can be a part too (**Text**).

With any names, the folder is a part (**Folder**) when pictures that are otherwise the same are in different folders.

It reads file and folder names, not the text you wrote under a picture.

### Choosing Across and Down

The window shows a preview of the grid. Pick one part for **Across** (or **Nothing (one column)**) and tick the parts
that make the rows under **Down**. At first the steps go across, if they change
and there are at most 100, and everything else is ticked.

- If different pictures would land in the same slot, the window says **Tick … as well** and **OK** is greyed out until
  you do.
- A grid has at most **100 columns** and **10,000 slots**. If your choice needs more, put another part across.
- A picture with the same parts as another one, or with a name that doesn't fit, goes in rows at the end. **None is
  left out.**

### What it changes

It sets **Columns**, replaces your row and column labels with its own, and switches
[Keep rows and columns](#empty-slots-and-keep-rows-and-columns) on. The text you wrote under a picture stays with the
picture. **Undo** brings the old grid back.

## Text from generation settings

**Arrange** > **Text from generation settings…** writes how each picture was made under it, for example
`seed 1234 · 20 steps · CFG 4 · euler · simple`, followed by the model and the LoRAs with their strengths.

### Where the settings come from

- **RulZ Studio:** the `.json` file it saves beside each picture.
- **ComfyUI** and **Automatic1111 / Forge:** the data they store inside a **PNG**.

The data inside a picture is read from PNG files only. A picture that was saved again by another program, or sent through
a chat or uploaded to a website, has usually lost it.

**A value that isn't certain is left out**, never guessed: for example when two samplers used different settings, or a
value is worked out by a part of the workflow the app can't follow.

### Choosing what to show

Tick any of **Seed**, **Steps**, **CFG**, **Sampler**, **Scheduler**, **Model** and **LoRA**. At first the ones that
differ between your pictures are ticked; if none differ, all that were found. A setting that no picture has is greyed
out. The window shows an example of the text.

**Also use for labels** turns a setting into a column or row label when it is the same in the whole column or row, and
differs between them. It is then left out of the texts. It needs the setting for every picture, and it replaces the
labels you had there. It also switches
**Keep rows and columns** on, so the pictures stay under their labels.

### What it changes

- The new text replaces the text under each picture it has settings for. **Pictures without settings keep their text.**
- A long text may need more **Lines of text** (in the side panel), or it ends in "…".
- It is one step for **Undo**.
- Your image files are never changed. Prompts are never shown or kept; they are only searched for LoRA tags.

## Empty slots and Keep rows and columns

**Right-click** a picture and pick **Remove and leave a gap** to take it out without moving the others. The empty slot
shows a dashed outline on screen and is blank in the saved picture.

- **Right-click** the empty slot and pick **Remove gap**, or select it and press **Delete**, to close it.
- Drag a picture onto an empty slot to move it there. Drop a single file on an empty slot to fill it.

**Keep rows and columns** (in the side panel) keeps every picture in its row and column, so it stays under its own
labels. While it's on:

- removing a picture always leaves a gap (the right-click menu shows only **Remove and leave a gap**), and gaps can't be
  closed;
- dragging a picture onto another swaps the two;
- added pictures fill the empty slots, starting where you drop them, and the rest start a new row;
- changing **Columns** or using **Sort A–Z** asks first, then switches it off.

**Clear All**, or removing the last picture, switches it off too.

## Undo and redo

**Ctrl+Z** undoes the last change to the grid. **Ctrl+Y** or **Ctrl+Shift+Z** redoes it. Both are also in the **Grid**
menu (**Grid ▾** in the toolbar, or **Grid** in the new look's header), which names what will be undone.
The same menu [copies and pastes](#copy-and-paste), and [saves and opens grids](#saving-and-opening-a-grid).

- It covers adding, moving, removing, sorting, swapping rows and columns, arranging by numbers, text from generation
  settings, grids from folders, clearing, opening a grid, finding missing pictures, the text under pictures, labels,
  layout options and marking or clearing a [detail](#details).
- It keeps up to 50 steps, until you close the app. Typing a label, or holding a number button, counts as one step.
- While you're typing in a box, **Ctrl+Z** undoes your typing in that box instead.
- A picture that undo brings back is read from its file again. If the file is gone, its tile says *File not found*.

## Saving and opening a grid

You can keep a grid in a file and go on with it later. The **Grid** menu has:

- **Save grid** (Ctrl+S): saves to the grid's file. The first time, it asks for a name.
- **Save grid as…**: saves to another file.
- **Open grid…**: opens a saved grid in place of the one on screen. **Undo** brings the old one back.
- **Find missing images…**: see below.

You can also drop a grid file on the window or on `RulZ Image Grid.exe`. Drop it by itself: with pictures or folders, the
pictures are added and the grid file is left out. Double-clicking it in File Explorer doesn't open the app.

A grid file ends in `.rulzgrid`. It holds the layout options, row and column labels, the text under pictures, empty slots,
**Keep rows and columns**, the [detail](#details), and **where your pictures are**. It does **not** hold the pictures themselves, so keep them.
You can move the grid file **together with its pictures** (the whole folder, for example) and it still finds them.

A grid saved with 1.13.0 or newer needs 1.13.0 or newer to open. Older grid files still open, and look as before.
A grid saved with 1.14.0 or newer needs 1.14.0 or newer.

[Pasted pictures](#copy-and-paste) are copied when you save, to a folder beside the grid file named after it:
`my grid pictures` for `my grid.rulzgrid`. **Move the folder together with the grid file.**
**Save grid as…** later on keeps using that first folder, so don't delete it with the first grid file.

The title bar shows the file's name, with a `*` while there are changes that aren't saved.

**The app asks whether to save** when closing, **Clear All**, opening another grid or a grid from folders would lose
something:

- a grid with a file: any change since you saved it;
- a grid without a file: text you wrote under pictures, labels, gaps or a detail you made. Pictures you only dropped in are not
  asked about.

### Missing pictures

A picture that was moved, renamed or deleted says *File not found* on its tile. Pick **Grid** > **Find missing images…**
and choose the folder they are in now. The app searches it and its subfolders by file name (not hidden or system folders,
or links to other folders). If several files match and it can't tell which one is right, the picture stays missing: pick a
folder closer to it. A file of another shape isn't used. **Save grid** afterwards to keep what was found.

### Pictures on the network

If some of a grid file's pictures are on a network share (a mapped network drive counts), and it isn't the share the grid file is on, the app asks before
it looks there. Looking at a network share can send your Windows sign-in details to that computer, and a grid file from
someone else can point anywhere. Say yes only if you know the computer. If you say no, those tiles say *Network image, not
opened*; **Find missing images…** can look for them in another folder.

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
| Keep rows and columns | Every picture stays in its row and column (see [above](#empty-slots-and-keep-rows-and-columns)). On for a grid from folders or arranged by numbers. | Off |
| Padding (px) | The space between pictures and around the edge (0 to 5000). | 20, then set by **Auto-size** (below) when you add the first pictures, unless you set the padding or a text size yourself |
| Background | White, Light gray, Dark gray, Black, or Transparent (PNG). Transparent shows as a checkerboard in the editor. | White |
| Text color | **Auto** picks black or white to stand out on the background, or choose Black, White or Gray. | Auto |
| Enlarge smaller images to fill tiles | Tiles are as wide as the widest picture and as tall as the tallest (rows can be lower with **Fit each row**). On: smaller pictures are enlarged to fit the tile, keeping their shape. Off: they stay at their own size. Either way a picture sits centered at the bottom of its tile, on its label. | On |
| Row height | **Same for every row**, or **Fit each row** (see [below](#pictures-of-different-shapes)). | Same for every row |
| Crop to shape | **Off**, 1:1, 4:5, 3:4, 2:3, 3:2, 4:3, 16:9 or 9:16 (see [below](#pictures-of-different-shapes)). | Off |
| Detail | **Under each image** or **Instead of the image** (see [below](#details)). Greyed out until you mark a detail. | Under each image |
| Red outline on the whole image | Shows where the detail is. Greyed out without a detail, or with **Instead of the image**. | On |
| Clear detail | A button that removes the detail. | |

Type a number in a box, click its small arrows, or press the Up and Down arrow keys.

### Pictures of different shapes

With wide and tall pictures in one grid, every tile is big enough for both, which leaves empty space. Two options help.
Grids look as before until you change them.

- **Row height** > **Fit each row** makes each row only as high as its own pictures (and the text under them). This
  removes the empty space above wide pictures. All columns keep the same width, and a row of empty slots is as high as
  the highest row, and a row with a label is at least as high as the label.
- **Crop to shape** shows the **middle** of each picture in the shape you pick (width:height), so all tiles look alike.
  It works the same in the editor and in the saved picture, and **your files are never changed**. Pick **Off** to see the
  whole pictures again.

Both can be undone, come back at the next start and are saved in grid files.

### Details

To compare the same spot, such as a face or some text, in every picture:

1. **Right-click** a picture and pick **Mark a detail…**.
2. **Drag a box** over the part you want. Drag the box to move it, or its edges and corners to resize it. With the
   keyboard, the **arrow keys** move it, with **Shift** they resize it, and with **Ctrl** they take bigger steps.
3. Pick **Under each image** or **Instead of the image**, then click **Show detail**.

The same area of every picture is now shown, made to fit the tile (also where **Enlarge smaller images to fill tiles** is
off). With **Red outline on the whole image** on, a line on each whole picture shows where the detail is; it is in the
saved and copied picture too.

- The same picture at another size shows the same spot. **Pictures of different shapes may not**, and the window says so.
- With **Crop to shape**, the area still counts from the whole picture, so it can show a part that the crop leaves out.
- **Clear detail** (right-click a picture, or in the side panel) goes back to the grid as it was. **Clear All**, a new grid
  from folders and removing the last picture drop the detail too; **Undo** brings it back.
- The detail is saved in grid files. Where it goes and the red outline come back at the next start, but the area doesn't.
- **Your files are never changed.**

### File names

**Show file name under each image** (on at the start) shows the name without its extension (`portrait_01.png`
shows as `portrait_01`). **File name size (px)** sets the text size (4 to 2000; 24 until **Auto-size** changes it).

**Lines of text** (1 to 6; 1 at the start) is how many lines the text under a picture can take. Longer text wraps, then
ends in "…".

**To change the text under a picture**, double-click it, or right-click the picture and pick **Edit text**. Leave it
empty to show no text. The file keeps its name; **Use the file name again** (right-click) puts the name back. This
needs **Show file name under each image** to be on.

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
you've set the padding or a text size yourself, now or in an earlier start. Clicking the button forgets the sizes you
set, so later grids get sizes of their own again.

### Output

Shows how many pictures (and empty slots) there are and the grid's columns × rows, then the tile size and the size of
the saved image at 100%, in pixels. When rows differ in height, the tile size gives their lowest and highest height.
With a [detail](#details), the tile height is that of the picture and its detail together, or of the detail alone.

> Sizes (padding and text) are in pixels of the **exported** image at 100%. On screen you usually see the grid
> scaled down, so the text may look smaller than it will be in the file.

Next: [Exporting](Image-Grid-Exporting).
