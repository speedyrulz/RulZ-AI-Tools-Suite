# RulZ Image Grid: plan for nine new features

Written 2026-12-24 against version **1.6.5**. Nothing here is built yet.

## The order

Eight releases, one pull request each. Almost every feature changes `MainWindow.cs` and `Models.cs`, so they are built
one after another, not side by side. The order follows what each one needs from the ones before it.

| Release | Features | Size | Risk | Needs |
| --- | --- | --- | --- | --- |
| **1.7.0** | Edit the text under an image · Undo and redo · Layout settings remembered | Large | Medium | - |
| **1.8.0** | Build a grid from folders, with empty slots and swap rows/columns | Large | High | 1.7.0 |
| **1.9.0** | Save and reopen grids | Medium | Medium | 1.8.0 |
| **1.10.0** | Copy and paste | Medium | Medium | 1.9.0 |
| **1.11.0** | Arrange training samples | Medium | Low | 1.8.0 |
| **1.12.0** | Captions from generation settings | Large | Medium | 1.7.0 |
| **1.13.0** | Better fit for mixed shapes | Large | High | 1.8.0 |
| **1.14.0** | Zoomed detail crops | Large | High | 1.13.0 |

You can stop after any release: each one is complete on its own.

## Rules for every release

- **Your current grids look the same.** Every new option starts at what the app does today. Before
  anything else changes, 1.7.0 adds tests that pin the positions and sizes for a set of example grids, and the pixels of
  one without text. They stay unchanged through all eight releases.
- **The screen and the saved image match.** Both use the same `GridLayout` and drawing code; no feature gets a second
  copy of the maths.
- **Low-memory export stays correct.** Where a new option can't give exactly the same pixels drawn in bands,
  `Renderer.CanDrawInBands` says no and the picture is drawn whole, as it is for enlarged images today. The memory
  estimate counts it.
- **Source images are never changed, moved or deleted.**
- **Both looks get every feature**, unless you choose otherwise (question 1). The old toolbar is full at the default
  width, so new actions go in one **Arrange** menu and one **Grid** menu, in both looks.
- No new packages. The build keeps using only what is in .NET Framework 4.8.

## 1.7.0: edit text, undo, remembered settings

**What you get**

- Double-click the text under an image, or right-click and pick **Edit text**, to change what it says. The file keeps
  its name. **Use the file name again** puts it back.
- **Lines of text** (1 to 6, 1 at the start): longer text wraps onto more lines, then ends in "…".
- **Ctrl+Z** and **Ctrl+Y** (also Ctrl+Shift+Z) for: adding, moving, removing, sorting, clearing, text, labels and
  layout options. Up to 50 steps. While you type in a box, Ctrl+Z stays with that box.
- Columns, padding, background, text and label options come back at the next start. The labels themselves don't: they
  belong to one grid.

**How**

- New `Cell` class: an image (or none, for 1.8.0), its own text, and later its crop. The grid becomes a list of cells
  instead of a list of `ImageItem`. Sort and status messages keep using the file name.
- Each cell keeps the same identity through moves, edits and undo, and a fixed record of its image: path, size and
  rotation. Previews and sharp copies live in a separate store that only the grid on screen holds. Loading, selection and
  sharpening find their cell by identity.
- New `GridState`: the cells and a copy of `GridSettings`. Undo keeps a list of these, and 1.9.0 saves one to a file.
- Undo must not keep memory that Clear All frees (`MemoryAfterClearAll` tests this). A step keeps only those
  records; previews of images no longer on the grid are dropped and loaded again when undo brings them back. A
  tile shows a plain placeholder until then, or "File not found" if the file is gone.
- Putting a step back updates the option controls without firing their change events, or each undo would record a new step.
- Typing in a label box, or holding a number button, counts as one step. An undo while images are loading leaves that
  load alone; its images are then added as a new step.
- Remembered sizes: automatic sizing still runs for the first images unless you set the sizes by hand, so remembered
  sizes only win if you set them yourself (`userSized` is remembered too). **Auto-size text & padding** forgets them again, so
  sizes picked for small images don't stick to every later grid.
- Text height is the same for every row and is as many lines as the longest text needs, up to the limit.

**Done when**: every action above undoes and redoes, Clear All still frees its memory, and wrapped text is the same in
the editor and in exports drawn whole and in bands.

## 1.8.0: build a grid from folders

**What you get**

- Drop two or more folders (or use **Arrange > From folders…**) and a window asks: **each folder is a row**, **each
  folder is a column**, or **just add the images** (what happens today). It shows a small preview of the result.
- Folder names become the labels. Images are lined up by file name. If few names match, by their position in name order.
  You can switch between the two in the window.
- A missing image leaves an **empty slot**, so nothing shifts. Right-click an image for **Remove and leave a gap**, or
  an empty slot for **Remove gap**.
- **Keep rows and columns** is switched on for a grid built this way, so images can't slip under the wrong label: Remove
  and Delete leave a gap, dragging swaps two images, and dropped files go into empty slots or a new last row. Changing
  Columns asks first, then switches it off. For all other grids it is off, and everything works as today.
- **Arrange > Swap rows and columns** turns the grid on its side, labels included. A short last row is filled with empty
  slots. With more than 100 rows it is greyed out, as a grid has at most 100 columns.

**How**

- `ImageLoader.FindImages` flattens folders today. A second method returns the images per folder; the first stays for
  normal drops. Subfolders stay skipped, but dropping *one* folder that has only subfolders with images offers the same
  window for those.
- Matching ignores the extension and upper/lower case. "Few" means under half of all names are found in at least two
  folders. Two files with the same name but another extension count as two.
- Building replaces what is on the grid, in one undo step. A file that can't be opened becomes an empty slot, not a shift.
- Every place that assumes a cell has an image gets a check: `Compute`, `ImageRect`, `AutoSize`, `Painter`,
  `RowLines`, `CanDrawInBands` (it would divide by zero), the memory estimate, sharpening, sorting, the image count,
  the status text, the right-click menu, `IsSourceImage` and the missing-file check. `ForExport` must get the number of
  slots, not images, or the last rows can lose their labels. An empty slot exports as plain background, without text.
- Dragging an image onto an empty slot always puts it there and leaves its old place empty. Dropping one file on an empty slot
  fills it. Sort A–Z removes the gaps and
  switches **Keep rows and columns** off; when that is on, it asks first.
- Columns stop at 100. When a choice would need more, the window says so and offers the other direction.

**Done when**: three folders with one missing file and one unreadable file give the right image in every slot, and the
same grid exports correctly whole and in bands.

## 1.9.0: save and reopen grids

**What you get**

- **Grid > Save grid** (Ctrl+S), **Save grid as…** and **Open grid…**. Ctrl+O still adds images. A grid file can also
  be dropped on the window or the .exe.
- It keeps the images' places, gaps, texts, labels, layout and column count. It stores where the images are, not the
  images, so the file is small.
- If you move the grid file together with its images, it still finds them. If images are missing, their slots stay with
  "File not found", and **Find missing images…** lets you pick the folder they are in now.
- Closing the app or opening another grid asks to save when there is something to lose: a saved grid that changed, or an
  unsaved one with texts, labels, gaps or pasted pictures you made. A grid of just dropped images closes as today.
- Opening a grid can be undone. Export stays blocked while images are missing, and lists them, as today.

**How**

- One JSON file ending in `.rulzgrid`, with a format number. The number goes up whenever a release adds something an older
  app would lose (1.13.0 and 1.14.0 do); older files always open. A file with a newer
  format number is refused with "Update RulZ Image Grid to open this", never half-read.
- Each image has its path relative to the grid file and its full path; the relative one is tried first. Its size and
  rotation are stored too, so a missing image keeps its slot at the right size. They are read again when it is found.
- It is written through a temporary file and swapped in, like exports.
- **A grid file from someone else** could point at a network address, and Windows may send your sign-in details there
  just by looking. Network paths are listed and need your OK first, unless the grid file is on that same share. The check
  runs on the final path, before anything touches the file, and a "relative" path that isn't relative is refused.
- JSON is read with `JavaScriptSerializer` (part of .NET Framework), with limits on size and depth. This adds
  `System.Web.Extensions.dll` to `build.ps1`. Damaged files give a clear message and leave the current grid alone.

**Done when**: save, close and reopen gives the same exported pixels, also after moving the whole folder.

## 1.10.0: copy and paste

**What you get**

- **Ctrl+V** adds copied image files, or a copied picture (a screenshot, or *Copy image* in a browser).
- **Ctrl+C** copies the finished grid, ready to paste in a chat or post. **Copy** in the Export window copies it at the
  scale set there. Both keys do nothing special while you're typing in a box.

**How**

- Exports read images from disk, so a pasted picture is saved as a PNG in `%APPDATA%\RulZ Image Grid\Pasted`. Saving a
  grid file copies its pasted pictures into a folder next to it, and the grid then uses those copies.
- Pasted pictures are never deleted by themselves, as one may be the only copy. **Settings > Clear pasted pictures…**
  shows how many there are and how much space they take, warns that grids not saved to a file may need them, and deletes
  them only if you say so.
- Ctrl+C makes at most 40 megapixels and says so when it had to shrink the grid. The Export window refuses above that.
- The copy holds a PNG (keeps transparency) and a plain bitmap with a white background for apps that can't read the PNG.
- The clipboard can be locked by another app: try a few times, then say so.

**Done when**: automatic tests cover paste and copy, and you have pasted a grid into the apps you use.

## 1.11.0: arrange training samples

**What you get**

- **Arrange > By numbers in the names…** finds the parts that change in the file names, such as step and sample number.
  You choose what goes across and what goes down, with a preview. It starts with steps across and samples down.
- Labels are filled in, such as *Step 500*. Missing samples become empty slots.

**How**

- RulzTrainer names are recognised: `[racer_]step000500_[person_][face|body|check-name_]2.png`, and
  `[racer_]edit_<name>_step000500_2.png`. Racer, person, kind, edit name, step and number are separate parts to choose
  from, so face, body and sample images don't get mixed.
- Other names: every run of digits is a possible part, and the ones that never change are ignored. If two images land in
  the same slot, the window says which part tells them apart instead of dropping one.
- It uses the images on the grid and the same slot-filling code as 1.8.0. One undo step.

**Done when**: a test set of trainer names, with gaps, with prefixes, with people and with face, body and check
probes lands in the right slots.

## 1.12.0: captions from generation settings

**What you get**

- **Arrange > Text from generation settings…**: tick what to show (seed, steps, CFG, sampler, scheduler, model, LoRA and
  strength), see an example, and apply it as each image's text. You can edit it afterwards, and undo it.
- **Also use for labels**: when every image in a column (or row) has the same value and the columns differ, that value
  becomes the label.
- A value that can't be read for certain is left out, never guessed. The window says how many images had none.

**How**

- Read in this order: the `.json` file RulZ Studio saves next to its image, then the ComfyUI `prompt` data in the PNG,
  then the Automatic1111 / Forge `parameters` text. PNG only at first; not JPG or WebP.
- A small PNG text reader in C# (`tEXt`, `zTXt`, `iTXt`, with size limits), after the Python one in RulZ Model Library.
- ComfyUI: start at the save node and follow its links back to the sampler. Values reached through a link are followed
  when they end at a plain number or text. If two samplers disagree, that value is left out.
- **Needed from you**: a few images from the workflows you really use, added as small test files with prompts removed.

**Done when**: your sample images give the right values, and made-up graphs with two samplers or unknown nodes give blanks.

## 1.13.0: better fit for mixed shapes

**What you get**

- **Row height**: *Same for every row* (today) or *Fit each row*, which removes the white gaps above landscape images.
- **Crop to shape**: *Off* (today), 1:1, 4:5, 3:4, 2:3, 3:2, 4:3, 16:9 or 9:16. It crops around the middle. The file is
  never changed.

**How**

- `GridLayout` gets a top and height per row in place of the one `RowStride`. `CellRect`, `CaptionRect`, `HitTest`,
  `DropIndex`, the row labels, the drag outline and the memory estimate use those. Text height becomes per row too when
  *Fit each row* is on.
- A row's height is that of its tallest image *after* fitting it to the tile width. A row of only empty slots gets the
  height of the tallest row.
- Each tile becomes a list of **picture parts**: where it goes, and which area of the image it shows. This release always
  has one part; 1.14.0 adds a second. Editor and export draw parts with the same helper.
- One **effective size** (the size of the area shown, not of the whole image) is used by `Compute`, `AutoSize`,
  `ImageRect`, `LoadWidth`, `CanDrawInBands` and sharpening. Otherwise tiles keep the uncropped shape and crops come out
  soft.
- The memory estimate counts the image as it is loaded, which is bigger than the tile when it is cropped.
- Cropped images are exported whole rather than in bands, unless a test proves the pixels are equal.

**Done when**: with both options off, exports match 1.12.0 pixel for pixel; dragging and dropping hit the right slot with
rows of different heights.

## 1.14.0: zoomed detail crops

**What you get**

- Right-click an image, **Mark a detail…**, and draw a box. The same area of every image is shown enlarged: **under
  each image** or **instead of it**. A thin red outline can mark the area on the whole image.
- The area is kept as a share of the image, so it lines up when the images are the same picture at other sizes. With
  mixed shapes the app warns that it may not show the same spot.
- **Clear detail** goes back. It is undone, saved and reopened like everything else.

**How**

- The box is one grid setting. *Under each image* adds a second picture part per tile, as prepared in
  1.13.0. With *Crop to shape* on, the box still counts from the whole image.
- Each file is loaded once, at the largest size any of its parts needs, for the editor's sharp copies and the export.

**Done when**: the exported detail shows exactly the marked pixels for normal, rotated (EXIF) and differently sized images.

## How each release is made

1. Sonnet builds; Opus builds the cell list, layout and renderer parts (1.7.0, 1.8.0, 1.13.0, 1.14.0).
2. New tests go in `tests/`. The pull request's CI builds and runs them on Windows.
3. Fresh reviewers who wrote none of it check the change: two for 1.7.0, 1.8.0, 1.9.0, 1.13.0 and 1.14.0, one for the
   rest. They are all Claude; a Codex review on your PC is worth doing for the first two and the last two.
4. The pull request bumps the version and updates the README, the Help panel and the `Image-Grid*` wiki pages, and
   runs `tools/sync_catalog.py` so the launcher's copy of the README is current. After green CI it is merged, and the release is published automatically, as `.claude/ship.json` says.
5. You get a short list of things to try on your PC: how it looks in both themes and looks, dragging, and the clipboard.

The wiki tip "use fewer columns' worth of very large pictures" is unclear, as changing Columns barely changes the image
size. It is reworded in 1.7.0.

## Not in this plan

Selecting several tiles at once, exports split into pages, a file-size limit, moving a crop per tile, dragging whole
rows, and settings read from JPG or WebP files.

## Questions for you

1. **Which look gets the features?** Recommended: **both**, as the old look is still what opens by default. The other way:
   make the new look the default first (2.0.0 in `new-ui-plan.md`) and add features only there, which is less work.
2. **Fine to release each one as it's done?** Recommended: **yes**, so you can try one thing at a time. The other way: stop
   for your OK after each.
3. **Can you share three to five images** made with your usual ComfyUI workflows? Only 1.12.0 needs them.
