# Exports and Sidecars

Since 1.11.0, RulZ Image Organizer can pass what it knows about your photos on to other programs: as a training set, as a folder for a family tree, or as `.xmp` files next to your photos. Your photos themselves are never changed.

## Export a training set

Saves one picture for each of a person's faces, ready for LoRA training. Right-click a person on the People page, or use **Export** on their page, and choose **Export training set...**

- **Crop:** *Face and shoulders* is a square around the face. *Whole photo* saves each photo once.
- **Size:** the longest side, 1024 by default (768, 1536 or the original). A picture is never enlarged.
- **Only photos where they are the only person** and **Only faces you confirmed or tagged** narrow the set.
- **Write a .txt with each image** adds a text file with the same name: your trigger word, if you typed one, then the photo's AI tags. It is empty if there is neither.
- Faces under 128 pixels and faces you marked "not a face" are left out.
- Files are named `Anna_0001.jpg` and so on. Numbering carries on after files already in the folder, and nothing is overwritten.

## Export for a family tree

Copies a named person's photos and videos into a folder you can add to any family-tree program. Right-click the person, or use **Export** on their page, and choose **Export for family tree...** The originals stay where they are. The folder gets:

- the photos and videos, named with the date they were taken, such as `Anna_2019-06-02_IMG_1.jpg`. A [[date you gave|Image-Organizer-Photo-Viewer#change-the-date]] comes first, with only what you know (`Anna_1987_IMG_1.jpg`, `Anna_1987-06_IMG_1.jpg`). Else it is the date inside the file, or `undated`
- `portrait.jpg`, their profile photo cropped to face and shoulders (it needs a photo of them; there is none for someone who is only in videos)
- `photos.csv`, which opens in Excel: file, date taken, original path, other named people in the photo, and albums

## Where exports can go

The folder can't be inside a library folder, because the copies would be scanned in as new photos. If the folder becomes part of your library while an export runs, the export stops.

## XMP sidecars

A sidecar is a small `.xmp` file next to a photo (`photo.jpg` gets `photo.xmp`). It holds the names of the people in the photo, where their faces are, and a 5-star rating for favourites, for photo programs that read sidecars, such as Lightroom and digiKam.

RulZ writes sidecars only when you ask:

- for the whole library: **Library**, **Other photo programs**, **Write XMP sidecars...**
- for selected photos: **Write XMP sidecars** in the bar above the grid or in the right-click menu
- for one person: the **Export** menu on their page

Sidecars hold no dates. Names you change later are not updated by themselves. Write the sidecars again to update them.

### What RulZ does with existing sidecars

- RulZ replaces a sidecar only if RulZ wrote it and nothing has changed it since. It checks this again right before replacing the file.
- A sidecar from another program, or one another program has edited, is left alone and counted in the summary.
- RulZ never deletes a sidecar. If a photo no longer has names or a heart, its own sidecar is rewritten without them.
- [[Copy to folder|Image-Organizer-Library-and-Scanning#copy-or-move-photos-to-a-folder]] takes only the photo. A moved photo's sidecar stays in the old folder.

### Photos that get no sidecar

A photo that shares its name with another picture or a video in the same folder gets none, because the sidecar would belong to both. Examples are `a.jpg` with `a.cr2`, or a Live Photo's `a.heic` with `a.mov`. A photo that is a link is skipped too.

## Skipped photos

Exports and sidecars leave out a photo whose file is missing, changed since the last scan, or couldn't be read at the last scan, because the faces RulZ knows may not belong to the file on disk. The summary lists them. Press **Scan now** (F5) and try again.

Everything on this page runs in the background. **Cancel** in the sidebar stops it; files already written stay. These jobs are not undone by [[Undo|Image-Organizer-Undo]].
