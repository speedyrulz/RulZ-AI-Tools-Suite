# RulZ Image Grid

A Windows app for arranging images into a labelled grid and exporting it as one image. Part of the RulZ AI Tools family.

![Dark mode](docs/screenshots/01-dark.jpg)

## Run

**Needs** Windows 10 or 11 with .NET Framework 4.8 (built into Windows 10 version 1903 and later, and Windows 11).

1. Install it from the RulZ AI Tools Suite launcher, or download `RulZ-Image-Grid-v<version>-win64.zip` from the
   [Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) and unzip it anywhere.
2. Double-click `RulZ Image Grid.exe`. You can also drag images, a folder or a saved grid file onto the .exe.

## Features

- **Add images**: click *Add Images…* (Ctrl+O), or drag files or folders onto the window.
- **Copy and paste**: Ctrl+V adds copied files or a copied picture; Ctrl+C copies the finished grid as one image.
- **Grids from folders**: drop two or more folders to line them up in rows or columns, by file name or position.
- **Rearrange**: drag a tile to a new slot, or use the **Arrange** menu (*Swap rows and columns*, *By numbers in the
  names…*, *Text from generation settings…*, *Sort A–Z*). Delete removes the selected tile.
- **Without a mouse**: Tab to the grid, then select a tile with the arrow keys, Home or End. Alt+arrow keys move the
  selected image, as dragging it does, and the Menu key or Shift+F10 opens its right-click menu.
- **Grids by file name**: line images up by what changes in their names, such as the steps across and the sample number
  down.
- **Text from generation settings**: write the seed, steps, model and more under the images, as RulZ Studio, ComfyUI or
  Automatic1111/Forge stored them.
- **Empty slots**: leave a gap where an image is missing, and keep every image in its row and column.
- **Undo and redo**: Ctrl+Z and Ctrl+Y, up to 50 steps.
- **Save and open grids** (Ctrl+S): keep a grid in a `.rulzgrid` file and go on with it later.
- **File names and labels**: a name (or a text of your own) under each image, and your own row and column labels.
- **Layout**: columns, padding, text sizes, background (white, gray, black or transparent) and text color.
- **Images of different shapes**: rows that are only as high as their own images, and *Crop to shape* to show every
  image in one shape.
- **Details**: right-click an image > *Mark a detail…* and draw a box, to show the same area of every image enlarged,
  under each image or instead of it.
- **Zoom**: Ctrl+mouse wheel, the zoom slider, *Fit* or *100%*.
- **Export** (Ctrl+E): one PNG or JPG (with a quality setting) at 1–200% of full resolution, with a live preview and the
  exact size in pixels.
- **Dark or light look**: chosen on first launch; switch any time.

<details>
<summary>Adding and arranging images</summary>

- A folder's images are added in name order (img2 before img10). Its subfolders are skipped, except as described
  under *Grids from folders and empty slots* below.
- Dropping onto the grid inserts the images at the slot marked in red.
- Big batches load several images at once, with progress in the status bar.
- Right-click a tile to edit its text, remove it, *Remove and leave a gap*, show it in File Explorer, *Mark a detail…* or
  (while there is one) *Clear detail*.
- **Arrange**, in both looks, has *From folders…*, *Swap rows and columns*, *By numbers in the names…*,
  *Text from generation settings…* and *Sort A–Z* (img2 before img10 too).
- Undo (Ctrl+Z) and redo (Ctrl+Y or Ctrl+Shift+Z) are also in the **Grid** menu, in both looks. They cover the images, their
  text, the labels, the layout options and the detail. While you type in a box, Ctrl+Z stays with that box.
- Tiles shown bigger than their small preview load a sharper copy in the background, so 100% shows the real detail.

</details>

<details>
<summary>Copy and paste</summary>

- **Ctrl+V** (or **Grid** > *Paste*) adds what you copied at the end of the grid: image files and folders as if you
  dropped them (a single grid file opens), or a picture copied in another app (a screenshot, say). If there are both,
  the files are used, unless the app can't open any of them. A link or other address is never followed.
- A pasted picture is saved as a PNG named `Pasted <date> <time>.png` in `%APPDATA%\RulZ Image Grid\Pasted`. It can
  have at most 100 megapixels (and 65,535 pixels on a side).
- **Ctrl+C** (or **Grid** > *Copy grid*) copies the finished grid as one image, drawn as an export is. A copy has at
  most 40 megapixels; a bigger grid is scaled down, and the status bar says so.
- **Copy** in the Export window copies at the scale you set; above 40 megapixels it is greyed out. The format and JPG
  quality are for files only.
- A transparent background stays transparent in apps that can read it; others get it on white.
- While you type in a box, Ctrl+C and Ctrl+V stay with that box.
- Saving a grid copies its pasted pictures to a `<name> pictures` folder beside the grid file, so move both together.
  *Save grid as…* later on keeps using that first folder; it makes no second copy.
- *Clear pasted pictures…* (in the new look's *Settings*; in the old look at the end of the side panel) deletes pasted
  pictures from the app's folder, after asking. Those the grid or an undo uses are kept. A grid that isn't saved, also
  one in another window of the app, may need the others.

</details>

<details>
<summary>Grids from folders and empty slots</summary>

- Drop two or more folders, or pick them with **Arrange** > *From folders…*. One folder that holds no images itself, only
  subfolders with images, works too. *From folders* asks whether each folder is a row or a column (or *Just add the
  images*), and whether to line them up *By file name* or *By position*.
- Folder names become labels. File names label the other side when you line up by name and all are 24 characters or
  shorter.
- The new grid replaces the one you had (Undo brings it back) and has *Keep rows and columns* on.
- *Remove and leave a gap* (right-click) empties a slot; *Remove gap* closes it. Empty slots show a dashed outline on
  screen and are blank in the saved image.
- With *Keep rows and columns* on, removing leaves a gap, dragging swaps two images, and added files fill the empty
  slots or start a new row. Changing *Columns* or sorting asks first, then switches it off.

</details>

<details>
<summary>Arranging by numbers in the names</summary>

- **Arrange** > *By numbers in the names…* (two images or more) lines the images up by what changes in their file names.
  With training samples: the steps across, the person, kind and sample number down, labels such as *Step 500*, and an
  empty slot where a sample is missing.
- It knows the names RulzTrainer writes: `step000500_1`, `step000500_face_1` (or `body`, or
  `check-<name>`), `step000500_<person>_face_1` and `edit_<name>_step000500_1`, each also with a racer's name in front.
  This is used when at least half the names are like these.
- In other names every number that changes is a part, named after the word before it (`cfg7` is *Cfg*). Text that
  differs between the names can be a part too (*Text*).
- With any names, the folder is a part (*Folder*) when images that are otherwise the same are in different folders.
- You choose what goes *Across* and what goes *Down*, with a preview. The steps start across. If two different images
  would land in one slot, *OK* stays greyed out until you tick the part it names.
- Images with the same parts as another, and names that don't fit, go in rows at the end. None is dropped.
- It reads file and folder names, not the text you wrote under an image.
- It sets *Columns*, replaces the row and column labels and switches *Keep rows and columns* on. Undo brings the old
  grid back.
- A grid has at most 100 columns and 10,000 slots.

</details>

<details>
<summary>Text from generation settings</summary>

- **Arrange** > *Text from generation settings…* writes how each image was made under it, such as
  `seed 1234 · 20 steps · CFG 4 · euler · simple`, then the model and the LoRAs with their strengths.
- You tick which of seed, steps, CFG, sampler, scheduler, model and LoRA to show. Those that differ between the images
  are ticked at first; if none differ, all that were found.
- The settings are read from the `.json` file RulZ Studio saves beside a picture, or from the data ComfyUI or
  Automatic1111/Forge store inside a PNG. That data is read from PNG files only, and pictures re-saved by another program,
  or passed through a chat or a website, have usually lost it.
- A value that isn't certain is left out, not guessed: for example when two samplers used different settings.
- *Also use for labels* turns a setting that is the same in a whole column or row, and differs between them, into that
  column or row label and leaves it out of the texts. It needs the setting for every image. It switches
  *Keep rows and columns* on, so the images stay under their labels.
- Images with no settings that can be read keep their text. It is all one undo step.
- A long text may need more *Lines of text*.
- The image files are never changed. Prompts are never shown or kept; they are only searched for LoRA tags.

</details>

<details>
<summary>Saving and opening grids</summary>

- The **Grid** menu has *Save grid* (Ctrl+S), *Save grid as…*, *Open grid…* and *Find missing images…*. A grid file
  dropped by itself on the window or the .exe opens too.
- A `.rulzgrid` file holds the layout options, labels, texts, empty slots, the detail and *where* the images are, not the images.
  They are looked for from the grid file's folder first, then by their full path, so you can move the file together with
  its images.
- A grid saved with 1.13.0 or newer needs 1.13.0 or newer to open. Older grid files still open, and look as before.
  A grid saved with 1.14.0 or newer needs 1.14.0 or newer.
- The one exception is pasted pictures: saving copies them to a `<name> pictures` folder beside the grid file. Move that
  folder together with the file.
- Images that aren't found say *File not found*. *Find missing images…* looks for them by file name in a folder you
  pick and its subfolders. It never guesses between matches it can't tell apart.
- Opening a grid replaces the one on screen (Undo brings it back). A `*` after the file name in the title bar marks
  changes that aren't saved.
- The app asks whether to save before closing, clearing, opening or a grid from folders would lose something: changes
  to a grid that has a file, or texts, labels, gaps or a detail you made in one that doesn't.
- Images on a network share (other than the one the grid file is on) are only looked for after you say yes, because
  looking there can send your Windows sign-in details to that computer. With more than 15 shares in one file, none is
  looked at.

</details>

<details>
<summary>Labels, tile sizes and layout</summary>

- File names are shown without the extension. Turn them off with *Show file name under each image*.
- To write something else under an image, double-click the text, or right-click the tile > *Edit text*. The file keeps its
  name, and *Use the file name again* puts it back. *Lines of text* (1–6) lets longer text wrap before it ends in "…".
- Type row and column labels in the side panel (one per line), or double-click a header on the grid. Each set can be
  turned off.
- A set of labels you leave completely empty takes no space in the saved image. One empty label in a set that has others
  still keeps its space. The faint *Column 1* / *Row 1* placeholders only show in the editor.
- Sizes (padding, text) are in output pixels at 100%, so what you see on screen is a scaled-down version of the export.
- Tiles are as wide as the widest image and as tall as the tallest, so a 100% export never shrinks a picture: the largest
  keep their original resolution. Smaller ones are enlarged to fit their tile while **Enlarge smaller images to fill
  tiles** is on.
- **Row height** is *Same for every row* (at first) or *Fit each row*: each row is only as high as its own images (and
  texts), which removes the empty space above wide images. A row of empty slots is as high as the highest row,
  and a row with a label is at least as high as the label.
- **Crop to shape** is *Off* (at first), *1:1*, *4:5*, *3:4*, *2:3*, *3:2*, *4:3*, *16:9* or *9:16*. It shows the middle
  of each image in that shape, in the editor and the export alike; the files are never changed. Tile sizes then go by
  the cropped images.
- Both can be undone, are remembered for the next start and are saved in grid files. Grids look as before until you
  change them.

</details>

<details>
<summary>Details: the same area of every image, enlarged</summary>

- Right-click an image > *Mark a detail…* and drag a box over it. The box can be moved and resized; the arrow keys move
  it, with Shift they resize it, and with Ctrl they take bigger steps.
- The same area of every image is shown, fitted to the tile size (also where *Enlarge smaller images to fill tiles* is
  off), **Under each image** (at first) or **Instead of the image**.
- **Red outline on the whole image** (on at first, only with the detail under the image) shows where the area is. It is
  in the exported and copied picture too.
- The area is kept in proportion to the image, so the same picture at other sizes lines up. Images of different shapes
  may not show the same spot, and the window says so.
- With *Crop to shape*, the area still counts from the whole image, so it can show a part that the crop leaves out.
- *Clear detail* (right-click an image, or the Layout panel; the side panel in the old look) goes back to the grid as it
  was. *Clear All*, a new grid from folders and removing the last image drop the detail too.
- Marking and clearing are one undo step each. A detail is saved in grid files. Where it goes and the red outline are
  remembered for the next start; the area isn't. Your files are never changed.

</details>

<details>
<summary>Dark or light look, and what is remembered</summary>

- Black and red (the default) or white and red, matching the other RulZ apps.
- Switch with the *Light mode* checkbox at the right end of the toolbar.
- The choice is saved in `%APPDATA%\RulZ Image Grid\settings.ini`, with the layout options. Padding and text sizes are saved
  only if you set them by hand; *Auto-size text & padding* forgets them. Labels, the text under images and *Keep rows
  and columns* aren't kept there (a grid file keeps them), nor is the column count of a grid that keeps its rows and
  columns. The area of a detail isn't kept there either. The options of a grid you open aren't remembered unless you change them.

</details>

### Good to know when exporting

- **The file name decides the format**, so `grid.png` is always a real PNG. Only PNG and JPG names are accepted.
- **Your images are safe**: the grid won't save over one of its own source images.
- **Images moved or deleted** after you added them are listed before anything is saved.
- **An image cropped, turned on its side or replaced by one of another shape** in another program after you added it stops the save with a message naming it.
  Remove it from the grid and add it again.
- **A folder you can't write to** is reported before the image is drawn.
- **Copy** puts the image on the clipboard at the scale you set, up to 40 megapixels.
- ***Stop* (or Esc) ends a long save**: nothing is written, and any existing file is left as it was.

<details>
<summary>How much memory saving needs</summary>

- Images are drawn in one at a time, so they are never all in memory at once.
- When they all go in whole and at the exact size they are loaded in (images of one size at 100% or 50%, for example),
  the picture is drawn a few rows at a time while it is saved, so it is never in memory as a whole either.
  An image that *Crop to shape* cuts doesn't go in whole.
- With a detail, the finished picture is always held in memory as a whole, so a very large one needs much more.
- Otherwise saving needs memory for the finished picture plus a few source images.
- The memory shown in the Export window takes this into account.

</details>

## The new look (preview)

The app is moving to the new RulZ look, one app at a time. Until it becomes the default, the old look opens and
**Try the new UI** at the right end of its status bar switches to the new one, at once: the images, their order, the
labels, every layout option, the selection and the zoom stay as they are. **Back to the old UI** in the new look's
**Settings** switches back. The choice is remembered.

![The new look](docs/screenshots/05-new-look-preview.jpg)

<details>
<summary>What is different in the new look</summary>

- A narrow bar on the left holds the RulZ mark, a turning ring while images load, and **Help**, the theme and
  **Settings** at its foot.
- The header names the grid ("12 images in a 4 × 3 grid") and says how big the tiles and the saved image are.
  **Add images**, **Remove**, **Clear all**, **Arrange**, **Grid** and **Export image** sit at its right; in a narrow
  window they show only their icons, with tooltips.
- The **Layout** panel at the right holds the grid, file-name and label options, most with a line saying what
  they do. The number boxes have − and + buttons.
- The zoom slider, **Fit** and **100%** are in a bar under the grid, with the status line. 100% still shows one image
  pixel per screen pixel, whatever the page size.
- **Settings** opens a panel with *Light mode*, a **page size** slider (75% to 110% in 5% steps, 90% until you choose
  another) and **Back to the old UI**. **Help** lists the mouse actions and the keys. Esc closes either panel.
- Questions and messages (clearing the grid, images that could not be opened, export problems) open in the app's own
  dialogs instead of Windows message boxes. The Export window takes the new look's controls and text sizes.
- Keyboard focus shows as a red outline when you move with the keyboard, not after a click.

</details>

## Build

```powershell
.\build.ps1
```

- **Needs** Visual Studio 2022 or Build Tools for Visual Studio (for the Roslyn `csc.exe` compiler). No NuGet packages or
  .NET SDK needed.
- The .exe lands in `bin\`.
- `.\build.ps1 -Test` also builds and runs the tests in `tests\` first (export layout, saving, loading, previews,
  background threads, undo, grid files, copy and paste, arranging by file names, reading generation settings, row heights and crop, details, and the main window shown off screen). The release workflow does this.

## Source

The app is C# with WPF: `src/` holds the app, `tests/` its tests and `tools/` the helper scripts.

<details>
<summary>What each file does</summary>

| File | Purpose |
|---|---|
| `src/MainWindow.cs` | Main window: the grid, zoom, drag/drop, editing, loading; makes the setting controls |
| `src/UiLayout.cs` | What each look provides around the grid, and each look's dialogs |
| `src/OldUi/OldLayout.cs` | The old look: toolbar, settings panel and status bar, with **Try the new UI** |
| `src/NewUi/` | The new look (preview): colours (`NewPalettes.cs`), control styles (`NewTheme.xaml`), Lucide icons (`Icons.cs`), dialog (`NewDialog.cs`), and the side bar, header, Layout panel and side panels (`NewLayout.cs`) |
| `src/ExportWindow.cs` | Export dialog: scale, resolution preview, format |
| `src/FolderWindow.cs` | The *From folders* window and its preview, and the labels of a grid from folders |
| `src/FolderPicker.cs` | Windows' folder dialog, for picking one folder or several at once |
| `src/Matrix.cs` | Lines up groups of items in rows or columns, with empty slots |
| `src/NameParts.cs` | Reads the parts that differ in file names, and lines the images up by them |
| `src/NumbersWindow.cs` | The *By numbers in the names* window |
| `src/MainWindow.SettingsText.cs` | *Text from generation settings*: reads the images' settings and puts the texts and labels on the grid |
| `src/GenerationSettings.cs` | Reads an image's settings from RulZ Studio's `.json` or the Automatic1111/Forge text |
| `src/ComfyGraph.cs` | Reads them from the ComfyUI graph |
| `src/PngText.cs` | Reads the texts stored in a PNG |
| `src/SettingsPlan.cs` | Which settings differ, which can be labels, and what goes under each image |
| `src/SettingsTextWindow.cs` | The *Text from generation settings* window |
| `src/DetailWindow.cs` | The *Mark a detail* window |
| `src/DetailBox.cs` | The box drawn there: drawing, moving and resizing it, in image pixels |
| `src/MainWindow.Detail.cs` | Marking and clearing a detail, and the state of its options |
| `src/Models.cs` | Settings, image loading (with EXIF rotation), the shared layout maths |
| `src/PictureParts.cs` | The shapes of *Crop to shape*, the area of a detail and its outline, and which parts of an image a tile shows |
| `src/Cells.cs` | The grid's cells, a whole grid as one undo step, which file it is in, and the layout options kept between starts |
| `src/MainWindow.GridFile.cs` | Saving and opening a grid, asking before changes are lost, and *Find missing images* |
| `src/GridFile.cs` | The `.rulzgrid` format (JSON): writes it, checks all of it when reading, and finds its images |
| `src/GridPaths.cs` | Paths in grid files, worked out as text only, and which of them are on a network share |
| `src/MissingImages.cs` | Looks for missing images by file name in a folder and its subfolders |
| `src/MainWindow.Clipboard.cs` | Paste, copying the grid and *Clear pasted pictures* |
| `src/ClipboardImages.cs` | Takes copied files and pictures from the clipboard, and puts the grid on it |
| `src/Dib.cs` | Reads and writes the clipboard's Windows bitmap format (DIB) |
| `src/PastedPictures.cs` | The folder of pasted pictures, the copies saved with a grid, and clearing |
| `src/History.cs` | Undo and redo |
| `src/Renderer.cs` | Draws the full-resolution output and encodes PNG/JPG |
| `src/Theme.cs` | Dark/light palettes, the old or new look and its page size, saved settings, logo loading, dark title bar |
| `src/Theme.xaml` | The old look's control styles (buttons, inputs, sliders, scroll bars, menus), dark and light |
| `src/ChooseLook.cs` | First-run "Choose your look" dialog |
| `src/Ui.cs` | Small UI helpers (number box, input dialog, section headings, and the frame of the windows that ask for choices) |
| `tests/ImageGridTests.cs`, `tests/WindowTests.cs` | Tests run by `build.ps1 -Test` (the window tests also switch between the looks) |
| `tests/WindowTests.Undo.cs` | Window tests for undo and redo, the text under an image and the remembered options |
| `tests/SlotTests.cs`, `tests/WindowTests.Slots.cs` | Tests for empty slots, *Keep rows and columns*, grids from folders and the Arrange menu |
| `tests/GridFileTests.cs`, `tests/WindowTests.Files.cs` | Tests for grid files, missing images, network shares and the question before changes are lost |
| `tests/ClipboardTests.cs`, `tests/WindowTests.Clipboard.cs` | Tests for copy and paste and the pasted pictures |
| `tests/NamePartsTests.cs`, `tests/WindowTests.Numbers.cs` | Tests for arranging by numbers in the names |
| `tests/GenerationTests.cs`, `tests/GenerationGraphs.cs`, `tests/WindowTests.SettingsText.cs` | Tests for text from generation settings |
| `tests/FitTests.cs`, `tests/FitTests.Pixels.cs`, `tests/WindowTests.Fit.cs` | Tests for *Row height* and *Crop to shape* |
| `tests/DetailTests.cs`, `tests/DetailTests.Pixels.cs`, `tests/WindowTests.Detail.cs` | Tests for details |
| `tests/WindowTests.audit-2026-12-27-uiux.cs` | Window tests for selecting tiles with the keyboard, names for screen readers and the old toolbar in a narrow window |
| `tests/WindowTests.audit-2026-12-30-uiux2.cs` | Window tests for moving tiles with the keyboard, more names for screen readers, the status line and the new look in the smallest window |
| `tests/WindowTests.audit-2026-12-28-optim.cs` | Window tests for the frame of the windows that ask for choices |
| `tests/PinTests.cs` | Tests that pin the layout and pixels of a grid, so they don't change by accident |
| `tools/make_logo.py` | Makes the wordmarks from the original artwork |
| `docs/new-ui-plan.md` | The plan for the new look and its releases |

</details>

`build.ps1` embeds the logos, the R mark, the icon and both style sheets in the .exe, so it runs as a single file.

## License

Open source under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).

The new look's icons are from [Lucide](https://lucide.dev) 0.544.0 (ISC, and MIT for the parts from Feather), drawn from
their path data.

<details>
<summary>Lucide's license notices</summary>

> ISC License
>
> Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2023 as part of Feather (MIT). All other copyright (c)
> for Lucide are held by Lucide Contributors 2025.
>
> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted,
> provided that the above copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL
> IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
> INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
> ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
> THIS SOFTWARE.
>
> The MIT License (MIT) (for portions derived from Feather)
>
> Copyright (c) 2013-2023 Cole Bemis
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</details>

`assets/logo-source.webp` is the original artwork; `tools/make_logo.py` (needs Pillow) regenerates the transparent
wordmarks from it. The app icon comes from the suite's `tools/make_app_icons.py`.
