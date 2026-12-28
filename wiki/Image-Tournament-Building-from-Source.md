# Building from Source

## Build

Run these from PowerShell in the `apps\RulZ-Image-Tournament` folder of the [suite repository](https://github.com/speedyrulz/RulZ-AI-Tools-Suite):

```powershell
.\build.ps1          # builds bin\RulZ Image Tournament.exe
.\build.ps1 -Test    # also runs the tests, before and after the build
```

The build uses the C# compiler that ships with Windows (.NET Framework 4.8), so no SDK or Visual Studio is needed. Both logos (white lettering for dark, black for light) are embedded in the `.exe`, so the app is still a single file.

`launch.bat` and `install.bat` run the build for you.

## Project layout

What each source file does.

<details>
<summary>More details</summary>

| Path | What's in it |
|---|---|
| `src\Tournament.cs` | The bracket: pairing, byes, rounds, saving and loading. No UI code. |
| `src\Results.cs` | The record of the matches, its file, and the standings made from it. No UI code. |
| `src\Tally.cs` | The settings kept with each match, and the wins per folder, LoRA, model or sampler. No UI code. |
| `src\TallyList.cs` | The list of wins with its bars, in the standings window. |
| `src\StandingsWindow.cs`, `src\CullWindow.cs`, `src\ThumbGrid.cs`, `src\LookKit.cs` | The standings and quick cull windows, their thumbnails, and what makes one window fit both looks. |
| `src\LoadedImage.cs` | Decodes an image fully into memory (ordinary JPG, PNG and BMP files straight through Windows Imaging Component, which takes the least memory and gives the same pixels; everything else through GDI+, then Windows Imaging Component for WebP/HEIC), applies camera rotation, and builds smaller copies for fast drawing. |
| `src\CompareView.cs` | The custom-drawn view: side-by-side, split and flip modes, synced zoom and pan, the divider. |
| `src\MainForm.cs` | The main window: picking, Losers handling, undo, drag and drop, resume, the keys and the options. It builds no controls of its own: the current look does. |
| `src\UiLayout.cs` | What every look provides (build, show the options and the status, ask a question), so the two looks can be swapped while the app runs. |
| `src\OldUi\OldLayout.cs` | The old look: the toolbar and the bottom buttons, with **Try the new UI**. |
| `src\NewUi\` | The new look (preview): its colours (`NewPalettes.cs`), the Lucide icons drawn from their path data (`Icons.cs`), the drawn controls (`NewControls.cs`), the dialog (`NewDialog.cs`) and the layout with its side bar, header, pick bar and panels (`NewLayout.cs`). |
| `src\KeyRouting.cs` | Decides when a key press belongs to a text box or dropdown instead of the app's shortcuts. |
| `src\ChooseLook.cs` | The first-run "Choose your look" window. |
| `src\ThemedMenu.cs` | The drop-down menus in the RulZ look: an image's menu and **More**. |
| `src\ThemedControls.cs` | The rounded buttons, toggles and check boxes in the RulZ look, with a 2 px ring for keyboard focus. |
| `src\SendTo.cs` | Hands the champion to RulZ Image Preparer through the launcher. |
| `src\GenerationInfo.cs` | Reads the generation settings from a PNG's text (ComfyUI and A1111/Forge) and compares two images'. No UI code. |
| `src\Scene.cs` | Works out where both images go and draws them, on the screen or ahead of time. |
| `src\Support.cs` | Color palettes (dark and light), settings storage, and small Windows helpers such as the folder picker and the same-file check. |
| `src\RecycleBin.cs` | Sends a loser to the Recycle Bin, and only there: a file Windows can't recycle is left alone instead of deleted for good. |
| `src\SingleInstance.cs` | Keeps one copy running; a later launch hands its paths to it over a pipe that only your Windows account can open. |
| `src\Program.cs` | Entry point, long-path support and version number. |
| `tests\TournamentTests.cs` | Tests for the bracket and everything that needs no window: saving, the picks journal, one running copy, memory limits. |
| `tests\ResultsTests.cs`, `tests\TallyTests.cs` | Tests for the record of the matches, the standings and the wins per group. |
| `tests\SendToTests.cs` | The suite's shared Send to cases (`tests\fixtures\send-to.json` in the repository's root). |
| `tests\GenerationInfoTests.cs` | Tests for reading and comparing generation settings, on made-up PNG files. |
| `tests\AppTests.cs` | Tests that run the window itself (new look), on a temporary data folder, and the `.bat` files. |
| `tests\WindowTests.cs` | Tests for the standings and quick cull windows and their grid, in both looks. |
| `tests\audit-2026-12-27-uiux.cs` | Tests for keyboard use and screen reader names, part of the window tests. |
| `tools\make_logo.py` | Builds the logo files from `assets\logo-source.webp` (needs Pillow). |
| `tools\shortcuts.ps1` | Adds and removes the shortcuts, for `install.bat` and `uninstall.bat`. |
| `build.ps1` | Builds the `.exe`; with `-Test` it also runs the tests. |
| `launch.bat`, `install.bat`, `uninstall.bat` | Run, install and remove the app. |

</details>

## Tests

`.\build.ps1 -Test` tests the bracket, saving, Send to, the real window and the `.bat` files. Windows flash by while it runs. It uses temporary folders, never your own settings or saved tournament.

<details>
<summary>What the tests check</summary>

**Bracket and files** (`TournamentTests.cs`, `ResultsTests.cs`, `TallyTests.cs`, `SendToTests.cs`, `GenerationInfoTests.cs`), before the build:

- pairing order, byes, and every image count from 0 to 70 (each image loses exactly once, and there are *n − 1* matches)
- saving and loading mid-tournament, and refusing a damaged save file
- undo, checked against full copies through random picks, adds, removes and nested undos, including that undo keeps images added after the pick
- adding or removing images mid-round, removing many at once, and preloading across rounds
- that file paths match regardless of capital letters
- that adding 20,000 images and taking 2,000 undo snapshots stay fast
- which controls keep the arrow keys for themselves, and that a held-down key is recognised
- the suite's shared Send to cases
- reading and comparing generation settings

**The built `.exe`:** that it says it targets .NET Framework 4.8. The compiler doesn't add that by itself, and without it .NET falls back to older behaviour (long paths blocked, accessibility improvements off).

**The real window** (`AppTests.cs`), on a temporary data folder:

- scanning, undo, settings, dialogs and mouse handling in the new look
- resuming, a drive that is unplugged, and moves to another drive
- that pictures decode to the same pixels as with GDI+, and that a 24-megapixel PNG stays within its memory limit
- `install.bat`, `uninstall.bat` and `launch.bat`, from folders with special characters in their names

</details>

Most of the classic look, and how things look on screen, are still checked by running the app.

## Changing the logo

Replace `assets\logo-source.webp` (a logo on a white background), run `python tools\make_logo.py`, then `.\build.ps1`. It makes the transparent logos for both looks. The app icon is drawn by the suite's own `tools\make_app_icons.py --install --only image-tournament`, run from the repository root.

## Contributing

Issues and pull requests are welcome at the [repository](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Tournament). The source is under the MIT License. The RulZ name and logo are excluded from it. If you fork or redistribute the project, replace the branding; see [LOGO-NOTICE.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Tournament/LOGO-NOTICE.md).
