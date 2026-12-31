# RulZ Image Tournament

A Windows app that finds your favorite image by single-elimination tournament. It shows two images at a time. You keep one, and the other is moved to a Losers folder (or recycled, deleted, or left alone). This repeats until one champion is left.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.png">
    <img src="assets/logo-light.png" alt="RulZ" width="420">
  </picture>
</p>

| Dark (default) | Light |
|---|---|
| ![A match side by side in the dark look](docs/screenshots/01-dark.png) | ![The same match in the light look](docs/screenshots/02-light.png) |

| Split view with a movable divider | Zoom and pan stay in sync |
|---|---|
| ![Split view](docs/screenshots/03-split-view.png) | ![Both images zoomed to the same spot](docs/screenshots/04-synced-zoom.png) |

## Get it

The easiest way is the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite) launcher: find
RulZ Image Tournament under **Images** and click **Install**. Without the launcher, download
`RulZ-Image-Tournament-v<version>-win64.zip` from the newest `image-tournament-v…` release on the suite's
[Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases), unzip it anywhere and run
`RulZ Image Tournament.exe`. To run it from this source folder instead, read on.

## Run

Double-click **`launch.bat`**. It builds the app first if needed. You can also drop images or folders onto `launch.bat` to start a tournament with them.

The app needs nothing beyond Windows 10/11 (.NET Framework 4.8 is built into Windows 10 version 1903 and later, and Windows 11). You can also run `bin\RulZ Image Tournament.exe` directly, or pass images and folders to it on the command line.

Only one copy runs at a time. Starting it again (with **Send to**, a double-click, or files dropped on the `.exe`) brings the open window to the front and adds those images to its tournament.

<details>
<summary>More about a second start</summary>

- It works from the first start too, while the app asks which look you want. Images handed over then are kept on disk until they're in the saved tournament, so they aren't lost if the app is ended before its window appears.
- It also works when the open copy runs as administrator.
- If the open window doesn't respond for a minute (for example while it moves a very large file to another drive), the new launch says so instead of opening a second window: two windows would overwrite each other's saved tournament. Try again a moment later.

</details>

## Install (optional)

Double-click **`install.bat`** to install the app for your user account. It doesn't need admin rights. It:

- builds the app and copies it to `%LOCALAPPDATA%\Programs\RulZ Image Tournament`
- adds Start Menu and Desktop shortcuts
- adds a **Send to** shortcut, so you can right-click images or a folder and choose *Send to → RulZ Image Tournament*

Run `install.bat` again to update the installed copy after changing the code. `uninstall.bat` removes the app and shortcuts, and asks before deleting your settings. It never touches your images or Losers folders.

## Send the champion to Image Preparer

When the tournament is decided, a **Send to Image Preparer** button appears beside **Show in Explorer**. It hands the
champion picture to RulZ Image Preparer through the RulZ AI Tools Suite launcher: the launcher asks you first, then opens
Image Preparer with the picture. The picture itself is not changed, moved or copied.

The button shows only when all of this is true:

- The launcher (1.44.0 or newer) has been run on this PC.
- Nothing else is going on in the window.
- The launcher can take the picture. A champion on a network path (`\\server\share`) can't be sent, nor can a `.jpe`,
  `.jfif`, `.dib`, `.ico`, `.jxr` or `.wdp` file.

<details>
<summary>How it works, and using another folder</summary>

The app looks for the launcher's shortcut in `%APPDATA%\RulZ AI Tools Suite\send`. It leaves a small request file in that
folder's `requests` folder and asks Windows to open the shortcut; it never starts the launcher or another app itself.

To use another folder (tests, a portable copy), set `RULZ_SEND_DIR`; set and blank, it turns Send to off. The rules are in
the suite's [Send to contract](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/docs/send-to-contract.md), and
`build.ps1 -Test` runs the suite's shared test cases for them.

</details>

## Build

```powershell
.\build.ps1          # builds bin\RulZ Image Tournament.exe
.\build.ps1 -Test    # also runs the tests
```

The tests cover the bracket, saving, Send to, the real window and the `.bat` files. Windows flash by while they run; your own settings and saved tournament are not touched.

The build uses the C# compiler that ships with Windows, so no SDK or Visual Studio is needed. Both logos (white lettering for dark, black for light) are embedded in the `.exe`, so it remains a single file.

<details>
<summary>Changing the logo or the icon</summary>

- `tools\make_logo.py` (needs Python and Pillow) builds the app's logos from `assets\logo-source.webp`: a transparent wordmark with white lettering for the dark UI (`logo.png`) and a light-background version (`logo-light.png`). Rerun it, then `build.ps1`, if the logo changes.
- The icon (`app.ico`, `app.png`) is drawn by the suite's `tools\make_app_icons.py --install --only image-tournament`, run from the suite's root folder.

</details>

## How the bracket works

Images are paired in order: 1 v 2, 3 v 4, 5 v 6… When every match in a round is done, the winners meet in the same order in the next round.

If a round has an odd number of images, the last one advances automatically (a bye). In the next round, the image that got the bye goes **first**, so it faces the winner of 1 v 2. The image left over at the end of that round gets the next bye, which keeps the same image from getting a free pass every round.

Example with 7 images: round 1 is 1v2, 3v4, 5v6, and 7 gets the bye. Round 2 is 7 v W(1,2) and W(3,4) v W(5,6). Round 3 is the final.

Images you add during a tournament join the end of the current round. Images you add after a champion is decided challenge the champion.

## Controls

| Action | Mouse / button | Keyboard |
|---|---|---|
| Keep left image | **Keep Left** | `←`, `A`, `1` |
| Keep right image | **Keep Right** | `→`, `D`, `2` |
| Keep both for the next round | **More > Keep both** (**Keep both** in the new look) | `↑`, `B` |
| Decide this pair later in the round | **More > Decide later** (**Decide later** in the new look) | `↓`, `L` |
| Take out the obvious rejects before the first pick | **More > Quick cull** (**Quick cull** in the new look) | |
| Undo last pick | **Undo** | `Ctrl+Z`, `Backspace` |
| Zoom (both images) | Mouse wheel (zooms toward the cursor) | `+` / `-` |
| Pan (both images) | Click and drag | |
| Reset zoom | Double-click, **Fit** | `F`, `0`, `Home` |
| Side by side / split | **Side by Side**, **Split** | `V` or `S` toggles |
| Move the split line | Drag the red divider | |
| Flip view: one image at a time in the same spot | **More > Flip view** | `X`, then hold `X` to see the other image |
| Show the settings each image was made with | **More > Show generation settings** (a checkbox in the new look's Settings) | `I` |
| Show in Explorer, copy path, copy image, copy settings | Right-click an image | `Menu` key, `Shift`+`F10` |
| Add images / folder | **Add Images…**, **Add Folder…**, or drag and drop | `Ctrl+O`, `Ctrl+Shift+O` |

Zoom and pan stay in sync. Both images show the same spot measured as a fraction of each image's size from its center, so images of different resolutions still line up. From 300% zoom up, true pixels are shown without smoothing.

A pick needs a fresh key press or click. Holding a key down doesn't decide one match after another, and a click that comes within a quarter of a second of a new pair appearing (the second half of a double-click) is ignored. The same goes for the buttons on the champion screen.

## Options

- **Loser:** sets what happens to the image you didn't pick:
  - *Move to Losers folder* (default). Leave the folder box empty to use a `Losers` folder next to each image. A file with the same name already there is never overwritten: the loser is saved as `name (2).jpg`.
    - An absolute path sends every loser to one folder.
    - A relative name, such as `Rejects`, is created next to each image.
    - `\Rejects` means that folder at the root of each image's own drive.
  - *Send to Recycle Bin*. Images that Windows can't recycle are left alone, and the app tells you. Windows would otherwise delete them for good without asking. These are images on a network drive or most USB sticks, too big for the Recycle Bin, with a path longer than 260 characters, or on a drive whose Recycle Bin is turned off.
  - *Delete permanently*. It asks you to confirm when you choose it, and again at the first pick after the app starts if it is still selected from last time.
  - *Leave in place*, if you only want to find a favorite.
- **If the loser can't be handled** (it is open in another program, or its drive isn't connected), the app tells you and the pick isn't recorded.
- **Undo** works for *Move* and *Leave in place*, and moves the file back (its folder is made again if you deleted it). Images you added after the pick stay in the tournament. A pick that recycled or deleted its loser can't be undone, and neither can any pick before it. If you deleted the image from the Losers folder yourself, the app asks whether to undo the pick without it. The undo history ends when you close the app.
- **Decide later**, **Keep both** and **Quick cull** touch no files.
- **Standings** shows how far every image got. More options hide names, keep the zoom, show generation settings
  or switch the look.

<details>
<summary>Decide later, Quick cull, Standings and the other options</summary>

- **Decide later** puts the pair at the end of the round, and **Keep both** sends both images to the next round. They touch no files, don't count as decided matches, and can be undone. Decide later is off for the round's last match, Keep both in the final. Both take effect only once the changed tournament is saved, so a crash can't lose track of later picks; if it can't be saved, the app says so and nothing changes.
- **Quick cull** (under **More**; between the pick buttons in the new look) shows all images at once before the first pick. Click the ones that are clearly out, or press Space on them; Shift+click marks a range. At least two must stay. They only leave the tournament: their files stay where they are, whatever the **Loser** setting says, and one **Undo** brings them all back.

  It needs three or more images, and goes once you pick, put off or keep a pair. Images handed to the app meanwhile are added when the window closes. Add an image again to bring back only that one.
- **Standings** (on the champion's screen; under **More** in the old look) shows how far every image got: the champion, the runner-up, then the *Last 4*, *Last 8* and so on. Images that went out in the same round are tied, since a knockout doesn't rank them.

  Copy the best ones to a folder, under names such as `01 champion - sunset.png`, or save the list as CSV. Recycled and deleted images are listed but can't be copied. Images taken out with Quick cull have no place; the window tells how many there were. The standings go when you close the app or start a new tournament.
- **Wins by group** (the second tab of the standings) shows how often images of each folder, LoRA, model or sampler won, such as *Won 7 of 12, 58%*. See [Wins by group](#wins-by-group).
- If the same file meets itself under two names (a mapped drive and its network path, or a hard link), the loser is only taken out of the tournament. The file isn't touched. On network drives that can't tell files apart this way, two images with the same name, size and date count as the same file, so such a loser is left in place too.
- **Subfolders** scans folders recursively. It skips the Losers folder and hidden folders (such as `$RECYCLE.BIN` on a drive's root), and it scans each folder only once even when a link or junction leads back to it.
- **Shuffle** randomizes the order of newly added images.
- **Keep zoom** keeps the zoom and position from one match to the next. This is handy for comparing the same detail across a burst of similar shots.
- **Hide names until there is a champion** (under **More**) hides the file names and sizes during a match, so they can't sway you. Images you add are then shuffled. Turned on before the first pick, it also shuffles the images already there. The right-click menu is off while names are hidden.
- **Show generation settings** (under **More**, or in the new look's Settings; key `I`) shows a box at the bottom of each image with what it was made with: model, LoRAs, seed, steps, CFG, sampler, scheduler and prompt. See [Generation settings](#generation-settings).
- **Light mode** (at the right end of the toolbar) switches between the dark look and a light one with a white background. It switches immediately and is remembered.

</details>

The first time the app starts, it asks you to choose a look, Dark or Light. Closing that window without choosing keeps Dark. You can change it any time with **Light mode**.

![The first-run "Choose your look" window](docs/screenshots/05-choose-your-look.png)

### Saving and resuming

- **Progress** is saved a moment after every pick, and when the app closes. If you close it mid-tournament, it offers to resume the next time it starts.
- **Answering No there (Start over in the new look) deletes the saved tournament.** In the new look, closing the question with Esc or its X keeps it for later.
- **Options** are saved as soon as you change them (the Losers folder box when you leave it).
- Settings (including the look) and progress are stored in `%APPDATA%\RulZ Image Tournament`.

<details>
<summary>Missing images, crashes, failed saves and damaged files</summary>

- **Missing images:** if some of the images can't be found when you resume (for example, a drive isn't connected yet), the app says how many and asks before going on without them. Answer No (**Not now** in the new look) to keep the saved tournament until you start a new one. You can then connect the drive and start the app again; adding images asks before replacing it.
- **After a crash or a Windows shutdown:** a pick whose losing image was already moved, recycled or deleted before the save is recorded when you resume, rather than reported as a missing image. An undo is saved before its image moves back, so that image can't be missing from the tournament either.
- **If saving fails** (another program holds the file, or the folder is read-only or full), the app keeps trying and tells you once: after three failed tries in a row, or when you close it with the last save failed.
- **A saved tournament is never deleted without you choosing it.** If another program has the file open at startup, it is left alone for the next start. If it is damaged (or was saved by a newer version of the app), it is kept next to it as `tournament.txt.unreadable-<date>` and the app tells you.

</details>

To keep settings and progress somewhere else, set the `RULZ_TOURNAMENT_DATA` environment variable to a folder before starting the app. It then uses `<that folder>\RulZ Image Tournament` and leaves the normal settings and saved tournament alone. This is handy for testing or a portable copy, for example:

```bat
set RULZ_TOURNAMENT_DATA=D:\Portable\TournamentData
"RulZ Image Tournament.exe"
```

## Generation settings

Press `I` to see how the images were made. The settings are read from PNG files made with ComfyUI or A1111/Forge. Lines that differ between the two images are marked with `≠`, in bold and in the accent colour. A long prompt is cut to the part where the two differ. Right-click an image and choose **Copy settings** to copy its values in full.

Custom ComfyUI nodes may leave a line empty. JPEG and WebP files are not read. While names are hidden, the settings are hidden too until there is a champion.

## Wins by group

Once there is a champion, open **Standings** and choose **Wins by group**. It shows the wins, matches and win rate for each **folder**, **LoRA**, **model** or **sampler**.

- It is a hint, not a test: in a knockout, strong images play more matches than weak ones. Groups with fewer than 10 matches are marked *Too few to tell* and come last.
- A match between two images of the same group isn't counted. An image counts for each LoRA that the other image doesn't have. **No LoRA** stands for images whose settings name none, when they meet an image that has some.
- A folder is where the image was before the tournament moved it.
- Models, LoRAs and samplers come from the [generation settings](#generation-settings). Matches with an image that has none aren't counted, and neither are matches played before version 1.14.0. The window tells how many there were. Folders count for all of these. Matches from before 1.11.0 weren't recorded at all, so they are missing here.
- *Decide later* and *Keep both* don't count. **Save as CSV** saves the list that is shown.

## The new look (preview)

The app is moving to the new RulZ look, one app at a time. Until it becomes the default, the old look opens and
**Try the new UI** at the right end of its toolbar switches to the new one, at once: the tournament, the zoom and
your options stay as they are. **Back to the old UI** in the new look's settings switches back. The choice is
remembered.

![The new look during a match](docs/screenshots/06-new-look-preview.png)

In the new look:

- A narrow bar on the left holds the RulZ mark, a ring with the share of matches decided, and **Help**, the theme
  and **Settings** at its foot.
- The header names the round and the match, says how many images and matches are left, and says plainly what
  happens to the image you don't keep. **Add images**, **Add folder**, the view switch, **Fit** and **Undo** sit at
  its right; in a narrow window they show only their icons, with tooltips.
- **Keep left** and **Keep right** are under the images. They light up when you press their key.
- **Settings** opens a panel with the loser choice (each explained), the Losers folder, *Include subfolders*,
  *Shuffle*, *Keep zoom between matches*, the theme, a **page size** slider (75% to 110%, 90% until you choose another), **New tournament** and
  **Back to the old UI**. **Help** lists the keys and how the bracket works. Esc closes either panel.
- Questions (resume, missing images, deleting permanently) open in the app's own dialogs instead of Windows
  message boxes, with clearer buttons such as **Resume** and **Start over**.

The tournament, the keys and what happens to your files are the same in both looks.

## Supported formats

JPEG, PNG, BMP, GIF (first frame), TIFF, WebP, ICO, and JPEG XR. HEIC/HEIF and AVIF also work when the matching Windows codec extensions are installed; without them the app says an extension is needed. Camera rotation (EXIF orientation) is applied automatically.

Paths longer than 260 characters (deep folders, or images named after a long prompt) work when Windows long paths are turned on. That is the `LongPathsEnabled` setting. It is off by default, but some installers turn it on, such as Python's "Disable path length limit".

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
