# Exports and Sidecars

Since 1.11.0, RulZ Image Organizer can pass what it knows about your photos on to other programs: as a training set, as a folder for a family tree, or as `.xmp` files next to your photos. Your photos themselves are never changed. Since 2.11.0 it can also [take over face names](#import-names) that other programs stored.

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

The exports and sidecar writing run in the background. **Cancel** in the sidebar stops them; files already written stay. They are not undone by [[Undo|Image-Organizer-Undo]].

## Import names

Since 2.11.0. If you named faces in another photo program, RulZ can take those names over. Choose **Library**, **Other photo programs**, **Import names...**

RulZ reads the names, matches them to the faces **it found itself**, and shows you a list. Nothing changes until you press **Import**. The whole import is one [[Undo|Image-Organizer-Undo]] step.

**RulZ only reads.** Your photos, `.xmp` files and `.picasa.ini` files are never changed.

### Where RulZ looks

| Place | Written by, for example |
| --- | --- |
| `.xmp` files beside your photos (`photo.xmp` or `photo.jpg.xmp`) | Lightroom, digiKam |
| Inside JPEG files | Lightroom, digiKam, Windows Live Photo Gallery, Picasa |
| `.picasa.ini` or `Picasa.ini` in a photo's folder | Picasa |

Some programs only write names to the files when you tell them to. Do that first. The files must be in your library folders, beside the photos.

### The list

- Each name has a tick, a few face pictures, **Existing person** or **New person**, and how many faces it gets. **Tick all** and **Tick none** help with long lists.
- A name goes to the person who already has it (capital letters don't matter). Else a new person is made.
- **Also move faces that RulZ put with someone else** is off at first. It is for faces that RulZ sorted by itself to another name than the one in the file.
- If two of your people have the same name, that name can't be imported. Rename or merge them first.
- A line says what was left out. **Show details** lists files and folders, each with the reason.

The reading runs in the background, and **Cancel** stops it. It waits while RulZ does something else, such as a scan. If some photos haven't been scanned yet, RulZ asks to scan them first. If you are in the viewer or another window when the reading ends, the list opens after you close it.

### What is never changed

- A face you named, a face you marked "not a face", and your "not this person" and "not the same person" answers.
- Importing the same files again changes nothing that is already done.

### What is left out

- A name whose face RulZ didn't find. No face box is made from a file.
- Keywords and tags that have no box around a face.
- A name that could mean more than one face, and a face with different names in different files. For some turned photos, where the boxes fit more than one way, this is every name in the photo.
- Videos, and names stored inside HEIC, PNG, TIFF and other picture types that are not JPEG (their `.xmp` and `.picasa.ini` files are read).
- Photos that are missing, changed since the last scan or couldn't be read; folders that can't be reached; links; damaged or far too large files.
- A `photo.xmp` that could belong to two files, such as `photo.jpg` and `photo.png`.
- Placeholder names such as "Unknown".
- Sidecars that RulZ wrote itself and nobody changed since. They say nothing new.
