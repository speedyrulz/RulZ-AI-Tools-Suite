# Settings and Troubleshooting

## What's saved

**A grid is only saved when you save it** (**Grid** > **Save grid**, or Ctrl+S): see
[Saving and opening a grid](Image-Grid-Building-a-Grid#saving-and-opening-a-grid). Each time you start the app by itself,
you get a new grid, with your saved options.

The app also saves these by itself, in `%APPDATA%\RulZ Image Grid\settings.ini`:

- your **Dark or Light** choice, which look you use (old or new) and the new look's page size;
- columns (not those of a grid with **Keep rows and columns** on), background, text color, **Lines of text** and
  **Enlarge smaller images to fill tiles**, **Row height** and **Crop to shape**;
- where a [detail](Image-Grid-Building-a-Grid#details) goes and **Red outline on the whole image**, but not the marked area;
- **Show file name under each image**, **Show column labels** and **Show row labels**;
- padding, file name size and label size, but only if you set one of them by hand. **Auto-size text & padding** forgets
  them.

The options of a grid you open aren't remembered for the next start unless you change them.

To keep the settings file and pasted pictures somewhere else (for example on a USB stick), set the `RULZ_IMAGEGRID_DATA` environment
variable to a folder before starting the app; it then uses `RULZ_IMAGEGRID_DATA\RulZ Image Grid`.

## Pasted pictures

A picture you paste is kept as a file in `%APPDATA%\RulZ Image Grid\Pasted`. The app doesn't delete these by itself.
Saving a grid puts copies of its pasted pictures in a `<name> pictures` folder beside the grid file, so move both together.

**Clear pasted pictures…** deletes them, after telling you how many there are and how much room they take. It is in
**Settings** in the new look, and at the end of the side panel in the old look. Pictures that the grid or an undo uses are
kept. **A grid that isn't saved to a file may still need the others**, also one in another window of the app. A saved
grid uses copies, so it doesn't need them. Deleting can't be undone.

## The new look (preview)

Since 1.5.0, **Try the new UI** at the right end of the status bar switches to the new RulZ look, at once. Your
pictures, their order, the labels, every layout option, the selection and the zoom stay as they are, and the app
remembers which look you used last. In the new look:

- The buttons are in the header: **Add images**, **Remove**, **Clear all**, **Arrange**, **Grid** (undo and redo, copy and paste, save and open) and
  **Export image**. In a narrow window they show only their icons; hold the mouse over one to see its name.
- The layout options are in the **Layout** panel on the right, most with a line saying what they do.
- Zoom, **Fit** and **100%** are in the bar under the grid.
- The buttons at the foot of the side bar open **Help** (the mouse actions and keys), switch between dark and light,
  and open **Settings**: *Light mode*, **Page size** (75% to 110%, 90% until you choose another) and
  **Back to the old UI**. Esc closes either panel.

The keys below work the same in both looks.

## Keyboard shortcuts

| Keys | What it does |
| --- | --- |
| Ctrl+O | Add images |
| Ctrl+C | Copy the finished grid as one picture (in a box you're typing in, it copies the text) |
| Ctrl+V | Paste copied files or a picture (in a box you're typing in, it pastes text) |
| Ctrl+S | Save the grid |
| Ctrl+E | Export |
| Delete | Remove the selected picture or gap from the grid (not while you're typing in a box) |
| Ctrl+Z | Undo (in a box you're typing in, it undoes the typing) |
| Ctrl+Y or Ctrl+Shift+Z | Redo (not while you're typing in a box) |
| Arrow keys, Home, End | Select a picture, once Tab has brought you to the grid (1.14.2+) |
| Alt+arrow keys | Move the selected picture, as dragging it does (1.14.4+) |
| Menu key or Shift+F10 | Open the right-click menu of the selected picture (1.14.2+) |
| Esc | Cancel a drag |
| Ctrl + mouse wheel | Zoom |
| Double-click a header | Edit that row or column label |
| Double-click the text under a picture | Change that text |
| Arrow keys in the *Mark a detail* window | Move the box (Shift resizes it, Ctrl takes bigger steps) |
| Enter / Esc in the *Mark a detail* window | Show detail / Cancel |
| Enter / Esc in the Export window | Save… / Cancel (Stop while saving) |
| ← / → in the *Choose your look* window | Pick Dark / Light |

## Problems

What to do when pictures or grid files won't open, a picture can't be found, or the text looks too small.

<details>
<summary>Show the problems and fixes</summary>

**"These could not be opened".** The picture is damaged or isn't really the type its name says, or the file or folder is gone or
you don't have permission to open it (the message says which). HEIC/HEIF pictures need the free *HEIF Image
Extensions* from the Microsoft Store; iPhone photos (.heic) also need the *HEVC Video Extensions* (a small charge),
unless your PC already has them.

**Export says images can't be found.** The grid remembers where each picture was when you added it. Put the listed
files back (or reconnect the drive they're on), use **Grid** > **Find missing images…**, or remove them from the grid,
and save again.

**A tile says *File not found*.** The picture was moved, renamed or deleted, or its drive isn't connected. Put it back,
or use **Grid** > **Find missing images…** to pick the folder it is in now.

**"This grid was saved by a newer version of RulZ Image Grid".** Update the app, then open the file again.

**"Look for images on the network?"** Some of the grid's pictures are on a network share, and looking there can send your
Windows sign-in details to that computer. Say yes only if you know it. If you say no, open the grid again to be asked
again.

**"Nothing was pasted".** The bar at the bottom says why: for example the picture is over 100 megapixels, or another
app is using the clipboard (try again in a moment). *There is no image or file on the clipboard to paste* means what you
copied is something else, such as text or a link.

**"The grid was not copied".** The bar at the bottom says why. A picture that can't be found is listed, as for an export.

**Export says a picture's shape changed.** It was cropped, turned on its side or replaced by a picture of another shape
after you added it. Remove it from the grid and add it again.

**Export won't save a .bmp or .webp file.** It saves PNG and JPG only. End the file name with `.png` or `.jpg`.

**There's empty space above wide pictures.** Set **Row height** to **Fit each row**, or use **Crop to shape** (see
[Pictures of different shapes](Image-Grid-Building-a-Grid#pictures-of-different-shapes)).

**Mark a detail… is greyed out.** That picture can't be found or opened, or it is on the network and you chose not to
look for it there. Hold the mouse over the item to see which.

**The detail shows different spots.** The area is taken in proportion to each picture, so pictures of different shapes, or
differently framed ones, don't line up. See [Details](Image-Grid-Building-a-Grid#details).

**The text looks tiny on screen.** Sizes are in pixels of the full-size export, and the grid is shown scaled down
to fit. Click **100%** next to the Zoom slider to see the real size, or try **Auto-size text & padding**.

**Pictures look soft when zoomed in.** Wait a moment: the pictures on screen load a sharper copy in the
background. If a picture's file was moved or deleted after you added it, it stays at the small copy.

**There's empty space where the labels go.** In the editor that's where the faint *Column 1* / *Row 1*
placeholders sit; it isn't saved unless you type at least one label in that set. To hide the space in the editor
too, untick **Show column labels** or **Show row labels**.

**The background turned white.** JPG can't be transparent. Export as PNG to keep a transparent background.

**Export says the image is too large, or saving fails.** Lower the **Scale** in the Export window, use fewer
pictures, or take out the largest ones: tiles are sized for the widest and tallest picture.

**The app doesn't start.** It needs .NET Framework 4.8, which Windows 10 (version 1903 and later) and Windows 11
already have. On an older Windows 10, install it from Microsoft or let the launcher's prerequisite check guide you.

Still stuck? Open an [issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues).

</details>
