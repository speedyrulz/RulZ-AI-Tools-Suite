# Project files (`.rulzupscale`)

A copy of what was set up for one video or picture, to keep or to pass on. The app still saves every change by itself in its own
`projects.json`; later changes do not go into a file that was saved. Code: `src/main/projectFile.ts` (format and checks),
`src/main/photoNotes.ts` (notes of photos), `Sources.openProject` and `Sources.saveFile` in `src/main/sources.ts`,
`src/main/argument.ts` (double click).

## Format

One JSON file in UTF-8, with or without a byte order mark:

```json
{"app": "rulz-video-upscaler", "format": 1, "saved": "0.4.0",
 "source": {"name": "a.mp4", "kind": "video", "bytes": 4812345, "width": 1920, "height": 800, "stamp": "a.mp4|4812345|1798675200"},
 "project": {"clock": {"frames": 240, "fps": 24, "start": 0, "counted": true}, "mode": "upscale", "cuts": [0, 120], "boxes": [{"name": "Ana", "photo": "1"}]},
 "photos": {"1": {"name": "ana.jpg", "type": "jpg", "data": "<base64>"}}}
```

| Field | Meaning |
| --- | --- |
| `format` | A whole number. It goes up when an older app would lose something. A higher one than the app knows is refused |
| `saved` | The version of the app that wrote it. Only for people who look into the file |
| `source` | What tells whether a video is the right one. `name` is a file name, never a path. `kind` is `video` or `image` |
| `project` | `Project` of `src/shared/types.ts` without `stamp`, and without the ids of boxes and photos. Places are pixels and frames of the source |
| `photos` | Every photo once, under a number. A box or a TaoMate photo names it with that number in `photo` |

There is no path in it, not even the video's folder: that would show the name of the Windows user. The app remembers where it saw a
video last (`path` in `projects.json`) and tells that to nobody. Remembered people are not in it either, only what the boxes say.

**In the file are:** all names and words, the photos, and the name, size and date of the video. The app says so after saving.

## Photos

They are inside the file, or it would not work on another PC. Their notes are taken out first: place, time, camera, words, previews,
further pictures behind the first one. Only the picture, its colour profile and which way is up stay, and the picture is not encoded
again. When a photo cannot be taken apart, it goes in as it is and the app says which one. The app's own copies are not changed,
because finished parts belong to the exact bytes of a photo. So a photo that comes back out of a project file can lead to new parts.

## Limits

| What | Limit |
| --- | --- |
| The file | 100 MB, looked at before it is read |
| Photos | 40 MB each, 60 MB together |
| Everything outside of texts | 16 MB, and brackets 20 deep. Looked at before the JSON is read, or a file of brackets would fill the memory |
| Places of boxes | 200,000 together |
| Cuts | 100,000 |

A project over these limits is not written, so what the app saved can always be opened.

## Opening

The open button, a file dropped on the window and a double click in Explorer all go the same way:

1. Read and check the file. One that is damaged is refused as a whole: "This is not a project of RulZ Video Upscaler, or it is damaged."
2. Find the video: beside the project, then where this app saw it last. Of two, the one with the right number of bytes. Otherwise ask.
3. The engine describes it. The same bytes and sides: fine. Another file of the same shape (1%) and length (2%; pictures have none): ask,
   then move the boxes to its size and its clock. Anything else, or a picture for a video: say what does not fit and ask for another one.
4. When this video already has boxes, TaoMate photos or shots left out, ask once. "Keep mine" shows the video with the own setup.
5. For the same file, the clock in the project counts like one the app kept itself, so no place moves when the first look at the video
   tells another speed.
6. Keep the photos, clean the project with `cleanProject`, show it, save it. What the video had before is one Undo away until another file
   is opened. Undo does not bring back the mode, size and speed.

Pieces that cannot be used are left out and counted in a message. `OpenSource.opened` tells the window about it with the revision it
happened at, so it counts once, also when the cuts are found right after.

## A file from a stranger

- **No path is taken from it.** `source.name` is checked as text before the disk is asked: a plain Windows file name with the ending of a
  video or picture, no folder, server, device (`con`), stream (`a.mp4:x`) or `..`. Looking for a file on a server would already send the
  Windows sign-in there. A link beside the project is not followed.
- **No id is taken from it.** Photos are kept under a checksum made here, after their first bytes were checked. Boxes are numbered anew.
- **It starts nothing:** no render, no download, no install. It changes no setting and agrees to no license.
- A name that is refused and a file that is missing get the same message, so nothing can be found out about the PC.
- The options of the project (mode, size, speed, how) become those for the next new file, like the last used ones always do.

## Double click

`fileAssociations` in `electron-builder.yml` ties the ending to the app. `projectArgument` takes exactly one argument that is a full path
and ends in `.rulzupscale`. It waits for the first look at the PC, because the engine is not known before. When the app runs already, the
file goes to the open window; when it is just closing, it is opened at the new start, and only then: `app.relaunch` always gets its
arguments, or it would open the project of the first start again.
