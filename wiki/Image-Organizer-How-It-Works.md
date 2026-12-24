# How It Works

RulZ is written in Python with a Qt (PySide6) interface. All the "AI" runs locally using small pre-trained models through OpenCV, so no internet connection or graphics card is needed. The one optional exception is [[AI tagging and search|Image-Organizer-AI-Tagging-and-Search]], which talks to a vision-model server you choose.

## The pipeline

For every photo, in the background:

1. **Decode** the image (honoring camera rotation) and save a thumbnail.
2. **Find faces** with YuNet, which also gives five landmarks (both eyes, nose tip, mouth corners).
3. **Fingerprint each face** with SFace: a list of 128 numbers that is similar for the same person and different for different people.
4. **Expression:** the aligned face is classified by the FER+ model.
5. **Head direction** is calculated from the five landmarks (no extra model): how far the nose sits to one side of the eyes gives left/right, its height between the eyes and mouth gives up/down, and the tilt of the eye line gives head tilt.
6. **Body pose:** around each face, MediaPipe BlazePose finds the person and 33 body points. Lying down is decided mainly from how far the torso leans. Sitting and standing are decided from the angles at the hips and knees plus where the knees sit relative to the hips, and only when an ankle is clearly visible. Arms raised means a wrist is well above its shoulder. In a photo with many faces, only the 12 largest get a pose.
7. Everything is stored in a local SQLite database.

For a video, RulZ does steps 2 to 6 on one picture every 2 seconds and joins the faces of one person into stretches of time.

## Grouping faces into people
- A new face is compared with every known person (their average face, and their single closest face). If it is close enough, and clearly closer to one person than to any other, it joins them.
- Remaining new faces that are close to each other form new groups.
- Faces you assigned by hand are never moved, and a face you rejected from someone is never offered to them again.
- When you say two people are different, RulZ remembers it with some faces of each, so it still holds after a regroup.

## Cleaning up people
These use the same face fingerprints. No new model is needed.

- **Same person?** compares the average face of each person. It leaves out people who were seen together.
- **Least alike first** compares each face with the faces you confirmed, or else with the person's clear faces.
- **Split...** looks for groups of alike faces inside one person.
- **Unsorted faces** puts faces in a batch only when each is alike one face of that batch. This stops many strangers being chained into one.

## Dates and ages
- RulZ keeps your date in its own library. It never writes it into the photo.
- Photos are sorted by your date, else the date inside the file, else the date of the file on disk.
- A year sorts as January 1 and a month as its first day, but RulZ remembers that you don't know more.
- After the update to 2.10.0, RulZ reads the date in every photo and video once more, after a scan (**Reading dates...**). It reads only the start of each file.
- An older RulZ does not know your dates or birthdays. If you go back to one and then update again, your dates sort the photos as before.
- Ages are worked out from the birthday and the photo's date, using the first and last day each can be.

## Names from other programs
- **Import names...** only reads: `.xmp` files, the data at the start of JPEG files, and Picasa's `.picasa.ini`.
- A name is used only with a box around a face. The box must match a face RulZ found, close in place and size.
- Programs don't agree on how to store boxes for turned photos, so RulZ tries the ways that fit. If it can't tell which is right, it takes no name from that photo.
- When in doubt, nothing is imported. A wrong name is worse than a missing one.

## Why some things are "estimated"
These are small, fast models running on your own PC rather than large cloud models, so they trade some accuracy for privacy and speed. See [[Search and Filters|Image-Organizer-Search-and-Filters]] for the main limits.

## Where things live

| Part | Source file |
| --- | --- |
| Face detection, fingerprints, expression | `rulz/faces.py` |
| Head direction, search words | `rulz/attributes.py`, `rulz/search.py` |
| Dates and ages | `rulz/dates.py`, `rulz/ui/date_dialog.py`, `rulz/ui/birthday.py` |
| Body pose | `rulz/body.py` |
| Grouping, merge suggestions, split and unsorted batches | `rulz/clustering.py` |
| "Same person?" card, Split view, Unsorted faces page | `rulz/ui/merge_card.py`, `rulz/ui/split_view.py`, `rulz/ui/unsorted_page.py` |
| Scanning, thumbnails, the guard for many missing files | `rulz/scanner.py`, `rulz/imaging.py` |
| Find folder... (a folder that moved) | `rulz/relocate.py` |
| Backup and restore | `rulz/backup.py` |
| Thumbnails and face pictures after a restore | `rulz/rebuild.py` |
| Reading videos | `rulz/video.py` |
| Places | `rulz/places.py` |
| Undo | `rulz/undo.py` |
| Copy to folder, and moves | `rulz/transfer.py` |
| Exports and XMP sidecars | `rulz/export.py`, `rulz/xmp.py` |
| Import names | `rulz/import_names.py`, `rulz/ui/import_names.py` |
| Duplicates and the Recycle Bin | `rulz/duplicates.py`, `rulz/recycle.py`, `rulz/remove.py` |
| Send to Image Preparer | `rulz/rulz_sendto.py` |
| Optional AI tagging and Look for | `rulz/ai/` |
| Database | `rulz/db.py` |
| Interface | `rulz/ui/` |
| Video player | `rulz/ui/player.py` |
| Slideshow | `rulz/ui/slideshow.py` |

## Models

| Model | Purpose | License |
| --- | --- | --- |
| YuNet | Face detection | MIT |
| SFace | Face fingerprints | Apache 2.0 |
| FER+ | Expressions | MIT |
| MediaPipe BlazePose (detector and landmarks) | Body pose | Apache 2.0 |

Details and sources are in [models/README.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Organizer/models/README.md).

## Building from source
You need Windows and Python 3.10 or newer.

```powershell
git clone https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git
cd RulZ-AI-Tools-Suite\apps\RulZ-Image-Organizer
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

To make the packaged app:

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

This downloads any missing models and builds `dist\RulZ Image Organizer\RulZ Image Organizer.exe` with PyInstaller. Add `-Test` to run the test suite first (GitHub Actions always does, and a failing test stops the release). Double-clicking `Launch RulZ Image Organizer.bat` starts the built app, or the source version if it hasn't been built.

## License
Source code: [MIT License](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Organizer/LICENSE). The RulZ name and logo are not covered by it; see [LOGO-NOTICE.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Organizer/LOGO-NOTICE.md). The models keep their own licenses.
