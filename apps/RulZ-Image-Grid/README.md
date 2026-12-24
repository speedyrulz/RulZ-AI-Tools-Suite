# RulZ Image Grid

A Windows app for arranging images into a labelled grid and exporting it as one image. Part of the RulZ AI Tools family.

![Dark mode](docs/screenshots/01-dark.jpg)

## Run

Install it from the RulZ AI Tools Suite launcher, or download `RulZ-Image-Grid-v<version>-win64.zip` from the suite's Releases page, unzip it anywhere and double-click `RulZ Image Grid.exe`. It runs on any Windows 10/11 PC (it uses .NET Framework 4.8, built into Windows 10 version 1903 and later, and Windows 11). You can also drag images or a folder onto the .exe.

## Features

- **Add images**: click *Add Images…* (Ctrl+O), or drag files/folders onto the window. A folder's images are added in name order (img2 before img10). Dropping onto the grid inserts them at the slot marked in red. Big batches load several images at once, with progress in the status bar.
- **Rearrange**: drag a tile to a new slot. Right-click a tile to edit its text, remove it or show it in Explorer; Delete removes the selected tile. *Sort A–Z* sorts by file name (img2 comes before img10).
- **Undo and redo**: Ctrl+Z, and Ctrl+Y or Ctrl+Shift+Z (also in the **Grid** menu, in both looks), for adding, moving, removing, sorting, clearing, text, labels and layout options. Up to 50 steps. While you type in a box, Ctrl+Z stays with that box.
- **Zoom**: Ctrl+mouse wheel, the zoom slider, *Fit* or *100%*. Tiles shown bigger than their small preview load a sharper copy in the background, so 100% shows the real detail.
- **File names**: shown under each image without the extension. Turn them off with *Show file name under each image*. To write something else under an image, double-click the text (or right-click the tile > *Edit text*); the file keeps its name, and *Use the file name again* puts it back. *Lines of text* (1–6) lets longer text wrap before it ends in "…".
- **Row/column labels**: type them in the side panel (one per line), or double-click a header on the grid. Each set can be turned off. A set of labels you leave completely empty takes no space in the saved image (one empty label in a set that has others still keeps its space); the faint *Column 1* / *Row 1* placeholders only show in the editor.
- **Layout**: columns, padding, text sizes, background (white/gray/black/transparent), text color, and whether smaller images are enlarged to fill their tile.
- **Remembered options**: the layout options come back at the next start. Padding and text sizes come back only if you set them by hand; *Auto-size text & padding* forgets them again. Row and column labels and the text you typed under images aren't remembered.
- **Dark or light look**: black and red (the default) or white and red, matching the other RulZ apps. You choose on first launch; switch any time with the *Light mode* checkbox at the right end of the toolbar. The choice is saved in `%APPDATA%\RulZ Image Grid\settings.ini`.
- **Export** (Ctrl+E): set a scale from 1–200% of full resolution and see the exact output size in pixels before saving. Save as PNG or JPG (with a quality setting); the file name you type decides which, so `grid.png` is always a real PNG. There's a live preview. Images are drawn in one at a time, so they are never all in memory at once. When they all go in at the exact size they are loaded in (images of one size at 100% or 50%, for example), the picture is drawn a few rows at a time while it is saved, so it is never in memory as a whole either; otherwise saving needs memory for the finished picture plus a few source images. The memory shown takes this into account. If an image was moved or deleted after you added it, the export lists it instead of failing partway. A long save can be stopped with *Stop* (or Esc); nothing is written and any existing file is left as it was. A folder you can't write to is reported before the image is drawn, and the grid won't save over one of its own source images.

## The new look (preview)

The app is moving to the new RulZ look, one app at a time. Until it becomes the default, the old look opens and
**Try the new UI** at the right end of its status bar switches to the new one, at once: the images, their order, the
labels, every layout option, the selection and the zoom stay as they are. **Back to the old UI** in the new look's
**Settings** switches back. The choice is remembered.

![The new look](docs/screenshots/05-new-look-preview.jpg)

In the new look:

- A narrow bar on the left holds the RulZ mark, a turning ring while images load, and **Help**, the theme and
  **Settings** at its foot.
- The header names the grid ("12 images in a 4 × 3 grid") and says how big the tiles and the saved image are.
  **Add images**, **Sort A–Z**, **Remove**, **Clear all** and **Export image** sit at its right; in a narrow window
  they show only their icons, with tooltips.
- The **Layout** panel at the right holds the grid, file-name and label options, each with a line saying what it
  does. The number boxes have − and + buttons.
- The zoom slider, **Fit** and **100%** are in a bar under the grid, with the status line. 100% still shows one image
  pixel per screen pixel, whatever the page size.
- **Settings** opens a panel with *Light mode*, a **page size** slider (75% to 110% in 5% steps, 90% until you choose
  another) and **Back to the old UI**. **Help** lists the mouse actions and the keys. Esc closes either panel.
- Questions and messages (clearing the grid, images that could not be opened, export problems) open in the app's own
  dialogs instead of Windows message boxes. The Export window takes the new look's controls and text sizes.
- Keyboard focus shows as a red outline when you move with the keyboard, not after a click.

Sizes (padding, text) are in output pixels at 100%, so what you see on screen is a scaled-down version of the export. Tiles are as wide as the widest image and as tall as the tallest, so a 100% export never shrinks a picture: the largest keep their original resolution, and smaller ones are enlarged to fit their tile while **Enlarge smaller images to fill tiles** is on.

## Build

```powershell
.\build.ps1
```

Needs Visual Studio 2022 or Build Tools for Visual Studio (for the Roslyn `csc.exe` compiler). No NuGet packages or .NET SDK needed. The .exe lands in `bin\`. `.\build.ps1 -Test` also builds and runs the tests in `tests\` first (export layout, saving, loading, previews, background threads, undo, and the main window shown off screen); the release workflow does this.

## Source

| File | Purpose |
|---|---|
| `src/MainWindow.cs` | Main window: the grid, zoom, drag/drop, editing, loading; makes the setting controls |
| `src/UiLayout.cs` | What each look provides around the grid, and each look's dialogs |
| `src/OldUi/OldLayout.cs` | The old look: toolbar, settings panel and status bar, with **Try the new UI** |
| `src/NewUi/` | The new look (preview): colours (`NewPalettes.cs`), control styles (`NewTheme.xaml`), Lucide icons (`Icons.cs`), dialog (`NewDialog.cs`), and the side bar, header, Layout panel and side panels (`NewLayout.cs`) |
| `src/ExportWindow.cs` | Export dialog: scale, resolution preview, format |
| `src/Models.cs` | Settings, image loading (with EXIF rotation), the shared layout maths |
| `src/Cells.cs` | The grid's cells, a whole grid as one undo step, and the layout options kept between starts |
| `src/History.cs` | Undo and redo |
| `src/Renderer.cs` | Draws the full-resolution output and encodes PNG/JPG |
| `src/Theme.cs` | Dark/light palettes, the old or new look and its page size, saved settings, logo loading, dark title bar |
| `src/Theme.xaml` | The old look's control styles (buttons, inputs, sliders, scroll bars, menus), dark and light |
| `src/ChooseLook.cs` | First-run "Choose your look" dialog |
| `src/Ui.cs` | Small UI helpers (number box, input dialog, section headings) |
| `tests/ImageGridTests.cs`, `tests/WindowTests.cs` | Tests run by `build.ps1 -Test` (the window tests also switch between the looks) |
| `tests/WindowTests.Undo.cs` | Window tests for undo and redo, the text under an image and the remembered options |
| `tests/PinTests.cs` | Tests that pin the layout and pixels of a grid, so they don't change by accident |
| `docs/new-ui-plan.md` | The plan for the new look and its releases |

`build.ps1` embeds the logos, the R mark, the icon and both style sheets in the .exe, so it runs as a single file.

## License

Open source under the [MIT License](LICENSE).

The RulZ name and logo are excluded from the MIT License; all rights reserved. If you fork or redistribute this
project, remove or replace the RulZ branding. See [LOGO-NOTICE.md](LOGO-NOTICE.md).

The new look's icons are from [Lucide](https://lucide.dev) 0.544.0, drawn from their path data:

> ISC License. Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All
> other copyright (c) for Lucide are held by Lucide Contributors 2022.
>
> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby
> granted, provided that the above copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING
> ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL,
> DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
> WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE
> USE OR PERFORMANCE OF THIS SOFTWARE.

`assets/logo-source.webp` is the original artwork; `tools/make_logo.py` (needs Pillow) regenerates the transparent wordmarks and the icon from it.
