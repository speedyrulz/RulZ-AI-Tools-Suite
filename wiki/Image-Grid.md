# RulZ Image Grid

Lays out a set of pictures in a neat grid and saves the whole grid as one picture. Good for comparing training
samples, showing off a batch of generations, or making a contact sheet. Each picture can have its file name under
it, and you can label the rows and columns ("Step 500", "Step 1000", "CFG 4"…).

![The main window with a labelled grid](https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/catalog/image-grid/screenshots/01-dark.png)

## What it does

- **Drag and drop:** drop pictures or whole folders onto the window. Drop them onto the grid to put them at the
  spot marked in red.
- **Copy and paste:** Ctrl+V adds copied files or a copied picture, such as a screenshot. Ctrl+C copies the finished
  grid as one picture, to paste in another app.
- **Grids from folders:** drop two or more folders to line them up in rows or columns, with the folder names as
  labels.
- **Rearrange:** drag a picture to a new place in the grid. The **Arrange** menu swaps rows and columns, or sorts by
  file name.
- **Grids by file name:** **Arrange** > **By numbers in the names…** lines pictures up by what changes in their names,
  such as training samples with the steps across.
- **Text from generation settings:** **Arrange** > **Text from generation settings…** writes the seed, steps, model and
  more under the pictures, as RulZ Studio, ComfyUI or Automatic1111/Forge stored them.
- **Empty slots:** leave a gap where a picture is missing, and keep every picture in its row and column.
- **Undo and redo:** Ctrl+Z and Ctrl+Y take back and repeat changes to the grid, up to 50 steps.
- **Save and open grids:** keep a grid in a file (Ctrl+S) and go on with it later.
- **File names and labels:** show each picture's file name under it, and add your own row and column labels.
  Double-click the text under a picture to write something else there.
- **Layout:** choose the number of columns, the spacing, the text sizes, the background (including transparent)
  and the text color. These options come back at the next start.
- **Pictures of different shapes:** **Row height** can make each row only as high as its own pictures, and **Crop to
  shape** shows every picture in the same shape.
- **Details:** right-click a picture > **Mark a detail…** and draw a box, to show the same area of every picture
  enlarged, under each picture or instead of it.
- **Export:** save the grid as a PNG or JPG at any size from 1% to 200% of full resolution, with the exact size in
  pixels shown before you save, and a preview.
- **Dark or light:** black and red, or white and red, like the other RulZ apps.
- **The new RulZ look, as a preview:** **Try the new UI** at the right end of the status bar switches to it, and
  back. See [Settings and Troubleshooting](Image-Grid-Settings-and-Troubleshooting#the-new-look-preview).

## Start here

| If you want to… | Read |
| --- | --- |
| Install it and make your first grid | [Getting Started](Image-Grid-Getting-Started) |
| Add, arrange and label pictures, and change the layout | [Building a Grid](Image-Grid-Building-a-Grid) |
| Save the grid and open it again | [Saving a grid](Image-Grid-Building-a-Grid#saving-and-opening-a-grid) |
| Save the grid as an image | [Exporting](Image-Grid-Exporting) |
| Find your settings, or fix a problem | [Settings and Troubleshooting](Image-Grid-Settings-and-Troubleshooting) |

## Requirements

- Windows 10 or 11. Nothing else: it uses .NET Framework 4.8, which is built into Windows 10 (version 1903 and later) and Windows 11.
- No graphics card needed.

## Links

- Source code: <https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Grid>
- Full technical README: [README](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Grid/README.md#readme)
- Report a bug or request a feature: [Issues](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues)
- License: MIT. The RulZ name and logo are excluded from it (see [LOGO-NOTICE](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Grid/LOGO-NOTICE.md)).

## What's new

| Version | Highlights |
| --- | --- |
| **1.14.5** | The old look: headings are in normal letters instead of capitals. |
| **1.14.4** | Fixes from an audit of the screens. Pictures can be moved with the keyboard: **Alt+arrow keys**, or *Move* in the right-click menu. The new look fits its smallest window: the title, the zoom and **Add images** are no longer cut off. Hold the mouse over the status line to read all of it. Screen readers say the look choices, the text box of the edit dialogs and the title of each question. |
| **1.14.3** | Internal clean-up from an audit: unused code removed. Nothing looks or works differently. |
| **1.14.2** | Fixes from an audit of the screens. Pictures can be selected with the arrow keys, Home and End, and the Menu key or Shift+F10 opens their menu. In the old look every toolbar button stays in view in a narrow window, **Remove** is off until a picture is selected, and drop-downs show when they have the keyboard. Fields have names for screen readers. |

<details>
<summary>Versions 1.6.4 to 1.14.1</summary>

| Version | Highlights |
| --- | --- |
| **1.14.1** | Fixes from an audit: with two windows open, each keeps the options you changed in the other one. **From folders** no longer makes a grid that is too big to save, and says what to choose instead. Large grids with several lines of text react faster. |
| **1.14.0** | **Mark a detail…** shows the same area of every picture enlarged. |
| **1.13.0** | Rows that are only as high as their own pictures, and **Crop to shape**. |
| **1.12.0** | **Arrange** > **Text from generation settings…** writes the seed, steps, model and more under each picture. |
| **1.11.0** | **Arrange** > **By numbers in the names…** lines pictures up by what changes in their file names, such as the training step. |
| **1.10.0** | Paste copied files and pictures (Ctrl+V), and copy the finished grid to paste in another app (Ctrl+C). |
| **1.9.0** | Save grids to a file, open them again, and find pictures that have moved. |
| **1.8.0** | Build a grid from folders, leave empty slots, swap rows and columns, and a new **Arrange** menu. |
| **1.7.0** | Change the text under a picture, undo and redo, and layout options that come back at the next start. |
| **1.6.6** | Fixes from a review of the app: pictures you edit after adding them are no longer saved stretched or turned twice, and your own pictures are better protected when you save. |
| **1.6.5** | Uses less memory, above all while saving a grid of same-size pictures. |
| **1.6.4** | Faster saving, and big grids respond faster. |

</details>

<details>
<summary>Every version in detail</summary>

**1.14.0**

- **Mark a detail…** (right-click a picture): draw a box, and the same area of every picture is shown enlarged, under each
  picture or instead of it. A red outline on the whole picture can show where it is, and is in the saved picture too.
- **Clear detail** goes back. Marking and clearing can be undone, and the detail is saved in grid files.
- **A grid saved with 1.14.0 or newer** needs 1.14.0 or newer to open. Older grid files still open.

**1.13.0**

- **Row height:** **Fit each row** makes each row only as high as its own pictures, which removes the empty space above
  wide ones. **Same for every row** is the default.
- **Crop to shape** (1:1, 4:5, 3:4, 2:3, 3:2, 4:3, 16:9 or 9:16) shows the middle of each picture, in the editor and the
  export. Your files aren't changed.
- **Grids look as before** until you change these. Both can be undone, come back at the next start and are saved in
  grid files.
- **A grid saved with 1.13.0 or newer** needs 1.13.0 or newer to open. Older grid files still open.

**1.12.0**

- **Arrange** > **Text from generation settings…** writes the seed, steps, CFG, sampler, scheduler, model and LoRAs
  under the pictures. You choose which; those that differ are ticked at first.
- **Where they come from:** RulZ Studio's `.json` beside a picture, or the ComfyUI or Automatic1111/Forge data inside a
  PNG. A value that isn't certain is left out.
- **Also use for labels** turns a setting that is the same in a whole row or column into its label. Pictures without
  settings keep their text, and the image files aren't changed.

**1.11.0**

- **Arrange** > **By numbers in the names…** lines up pictures by what changes in their file names: for training
  samples, the steps across and the person, kind and sample number down, with labels such as *Step 500*.
- **It knows RulzTrainer's sample names.** In other names it uses the numbers that change, and words that differ. The
  folder can tell pictures apart too.
- **You choose what goes across and down**, with a preview. A missing sample leaves an empty slot, and pictures that
  don't fit go in rows at the end.

**1.10.0**

- **Paste** with Ctrl+V (or **Grid** > **Paste**): copied pictures and folders, or a picture copied in another app, such
  as a screenshot. A pasted picture can have up to 100 megapixels.
- **Copy the grid** with Ctrl+C (or **Grid** > **Copy grid**), up to 40 megapixels (a bigger grid is scaled down), or
  with **Copy** in the Export window at the scale you set.
- **Saving a grid with pasted pictures** puts copies of them in a **"<name> pictures"** folder beside the grid file.
- **Clear pasted pictures…** deletes the ones kept by the app that the grid doesn't use.

**1.9.0**

- **Save and open grids.** **Grid** > **Save grid** (Ctrl+S), **Save grid as…** and **Open grid…**, or drop a grid file
  on the window or the `.exe`. The `.rulzgrid` file holds where your pictures are, not the pictures, and still finds them
  if you move it together with them.
- **Find missing images…** looks for moved pictures in a folder you pick and its subfolders.
- **Asks before you lose work.** The app asks whether to save when closing or replacing the grid would lose something.
- **Network pictures.** It asks before looking for a grid file's pictures on a network share, as that can send your
  Windows sign-in details to that computer.

**1.8.0**

- **Grids from folders.** Drop two or more folders, or pick them with **Arrange** > **From folders…**. Each becomes a
  row or a column, lined up by file name or position, with the folder names as labels.
- **Empty slots.** **Remove and leave a gap** and **Remove gap** (right-click). **Keep rows and columns** keeps every
  picture under its own labels.
- **Arrange menu** in both looks: **From folders…**, **Swap rows and columns** and **Sort A–Z**, which moved there from
  its own button.

**1.7.0**

- **Text under a picture.** Double-click it, or right-click > **Edit text**, to write something else. The file keeps its
  name, and **Use the file name again** puts it back. **Lines of text** (1 to 6) lets long text wrap.
- **Undo and redo** with Ctrl+Z, and Ctrl+Y or Ctrl+Shift+Z, or from the new **Grid** menu in both looks. Up to 50 steps.
- **Layout options** are remembered between starts. Padding and text sizes only if you set them by hand; **Auto-size
  text & padding** forgets them. Labels aren't remembered.

**1.6.6**

- **Pictures edited after you added them.** A phone photo that another program saved the right way up is no longer turned
  twice in the saved grid. One that got another shape (cropped, or turned on its side) is reported by name instead of
  being saved stretched.
- **Your own pictures.** The grid can't be saved over one of them by another path either (a mapped drive and its network
  address, or a folder link).
- **Show in File Explorer** tells you when the file has gone instead of opening some other folder. It always starts
  Windows' own Explorer, never a program with that name in the pictures' folder.
- **Settings** another program is holding for a moment as the app starts are no longer lost.

| Version | Highlights |
| --- | --- |
| **1.6.5** | Uses less memory; the app looks and works as before, and saved pictures are the same. Saving a grid of same-size pictures at 100% or 50%, for example, now makes the image a few rows at a time: 24 photos of 12 megapixels in 4 columns at 100% used about 2.2 GB and now about 0.6 GB, in the same time. Other grids (pictures of different sizes that are enlarged to fill their tiles, scales above 100% or that give a fraction of a pixel) use somewhat less too. Photos your camera marked as turned (most upright phone photos) take half the memory while they're in the grid. After **Clear All** the memory is given back within seconds instead of sometimes staying in use. The memory shown in the Export window matches what a save really needs; it was too low before. |
| **1.6.4** | Faster; the app looks and works as before, and saved pictures are the same. Saving uses more of the processor's cores to read your pictures: a grid of 24 photos saved as a JPG at 25% took a little over half the time in our measurements (large PNGs save about a tenth faster, as most of their time goes into the PNG file itself). Grids with hundreds of rows respond about six times faster when you type a row label or change a setting. When you zoom in on a big grid, the pictures you are looking at turn sharp before the ones just outside the view. |
| **1.6.3** | Nothing changes in the app: an automatic test now checks the look and colours it starts in. |
| **1.6.2** | Less repeated work; the app looks and works as before. On grids with hundreds of pictures, typing labels and changing settings responds faster. **Clear All** while pictures are loading now stops the reading too, instead of reading the rest in the background and dropping them. Cancelling a tile drag no longer redraws the grid, switching between dark and light or between the two looks does less work, and the app starts a little faster in the new look. |
| **1.6.1** | Fixes from a review of the app. Typing a letter with **AltGr+E** or **AltGr+O** (€, ę, ó…) in a label box no longer opens Export or Add images. A number over a box's limit now means the limit: typing 250 as the export scale used to save at 25%. **Fit** shows the whole grid even when it is so big that this takes less than 1% zoom. The app's windows open no bigger than the screen has room for, so their bottom buttons are never under the taskbar. The status bar stops naming a picture once you deselect it. Pictures given on a command line by a relative path are still found after you use a file window. In the new look: long messages scroll instead of being cut off, **Clear all** can stop the first load, **Remove** turns off once the grid is empty, and a page size chosen just before closing Settings is kept. |
| **1.6.0** | Testing without interrupting you: when a coding agent such as Claude starts the app to test it, it sets `RULZ_BACKGROUND=1`, and the window then opens minimized on the taskbar without taking the keyboard focus. Started the usual way, nothing changes. |
| **1.5.0** | A preview of the new RulZ look: **Try the new UI** at the right end of the status bar switches to it at once, and **Back to the old UI** in its Settings switches back; your pictures, labels, layout and zoom stay. The new look has a side bar, a header that names the grid and the size of the saved image, a **Layout** panel with a line under most options saying what they do, number boxes with − and + buttons, Settings and Help panels, a page size from 75% to 110% (90% until you choose another) and the app's own dialogs. The old look is unchanged and still opens by default. Fix: the status bar no longer stays on "Loading images… 8 of 9" after all the pictures have loaded. |
| **1.4.0** | Fixes from a review of the app. **Clear All** while pictures are still loading no longer lets them come back when they finish. Zooming in on very large pictures and scrolling around no longer piles up several full-size copies of the same picture in memory (one 108-megapixel picture used up to about 3.5 GB; now about 1 GB). A save can be stopped: **Cancel** turns into **Stop** while saving, and nothing is written. A folder you can't save into is reported before the picture is drawn, and the grid can't be saved over one of its own pictures. The light/dark choice is saved safely even if the app is closed mid-write. |
| **1.3.0** | **New look and icon.** The same dark and light colours, fonts, buttons and keyboard focus outline as the launcher. The app has its own icon, a grid. |
| **1.2.0** | Fixes from a review of the app. Pressing **Delete**, or pictures finishing loading, while you hold a picture to drag it no longer shows an error or moves the wrong picture. Dropping pictures in front of the selected one keeps that picture selected, and new pictures go in front of the one you dropped them on even if the grid changed while they loaded. Pictures zoomed past their full size no longer reload from disk again and again. The file name you type when saving decides PNG or JPG, so `grid.png` is always a real PNG (other endings such as `.bmp` are refused instead of getting PNG data). JPG's real limit is 65,500 pixels (65,501 to 65,535 failed at the end of the save). A save never overwrites or deletes another file in the folder. Pictures moved or deleted after you added them are listed before the export starts, and folders you can't open are listed instead of stopping the whole drop; big folders no longer freeze the window while they're read. Saving needs less memory because the pictures are drawn in one at a time, and rearranging a large grid is about twice as fast. File paths longer than 260 characters work, and the app follows each monitor's own scaling setting. |
| **1.1.1** | The memory note under **Output resolution** in the Export window wraps onto a second line instead of running off the edge of its box. |
| **1.1.0** | Faster and lighter: big batches load about 4× faster with progress in the status bar, the export preview updates almost instantly, each picture takes less than half the memory, and **100%** zoom now shows the real, sharp detail. Fixes: row and column labels you leave empty no longer leave blank space in the saved image; pictures dropped onto the grid go where the red marker shows instead of at the end; folders are added in name order (`img2` before `img10`); closing the Export window while saving no longer shows a false error; a failed save no longer leaves a `.tmp` file or loses the old file; and the app no longer slowly leaks memory while you change the export size. |
| **1.0.0** | First version in the RulZ AI Tools Suite: drag-and-drop grid, file names, row and column labels, layout options, PNG/JPG export from 1% to 200% with a live preview, and dark or light look. |

</details>
