# Building from Source

## Build

Run these from PowerShell in the `apps\RulZ-Image-Tournament` folder of the [suite repository](https://github.com/speedyrulz/RulZ-AI-Tools-Suite):

```powershell
.\build.ps1          # builds bin\RulZ Image Tournament.exe
.\build.ps1 -Test    # also builds and runs the tests first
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
| `src\LoadedImage.cs` | Decodes an image fully into memory (ordinary JPG, PNG and BMP files straight through Windows Imaging Component, which takes the least memory and gives the same pixels; everything else through GDI+, then Windows Imaging Component for WebP/HEIC), applies camera rotation, and builds smaller copies for fast drawing. |
| `src\CompareView.cs` | The custom-drawn view: side-by-side and split modes, synced zoom and pan, the divider. |
| `src\MainForm.cs` | The main window: picking, Losers handling, undo, drag and drop, resume, the keys and the options. It builds no controls of its own: the current look does. |
| `src\UiLayout.cs` | What every look provides (build, show the options and the status, ask a question), so the two looks can be swapped while the app runs. |
| `src\OldUi\OldLayout.cs` | The old look: the toolbar and the bottom buttons, with **Try the new UI**. |
| `src\NewUi\` | The new look (preview): its colours (`NewPalettes.cs`), the Lucide icons drawn from their path data (`Icons.cs`), the drawn controls (`NewControls.cs`), the dialog (`NewDialog.cs`) and the layout with its side bar, header, pick bar and panels (`NewLayout.cs`). |
| `src\KeyRouting.cs` | Decides when a key press belongs to a text box or dropdown instead of the app's shortcuts. |
| `src\ChooseLook.cs` | The first-run "Choose your look" window. |
| `src\ThemedControls.cs` | The rounded buttons, toggles and check boxes in the RulZ look, with a 2 px ring for keyboard focus. |
| `src\Support.cs` | Color palettes (dark and light), settings storage, and small Windows helpers such as the folder picker and the same-file check. |
| `src\RecycleBin.cs` | Sends a loser to the Recycle Bin, and only there: a file Windows can't recycle is left alone instead of deleted for good. |
| `src\SingleInstance.cs` | Keeps one copy running; a later launch hands its paths to it over a pipe that only your Windows account can open. |
| `src\Program.cs` | Entry point, long-path support and version number. |
| `tests\TournamentTests.cs` | Tests for the bracket logic. |
| `tests\AppTests.cs` | Tests that run the window itself (new look), on a temporary data folder, and the `.bat` files. |
| `tools\make_logo.py` | Builds the logo files from `assets\logo-source.webp` (needs Pillow). |
| `launch.bat`, `install.bat`, `uninstall.bat` | Run, install and remove the app. |

</details>

## Tests

`.\build.ps1 -Test` covers the bracket: pairing order, byes, every image count from 0 to 70 (each image loses exactly once, and there are *n − 1* matches), saving and loading mid-tournament, undo, adding or removing images mid-round, and that file paths match regardless of capital letters. Undo snapshots are checked against full copies through random picks, adds, removes and nested undos, including that undo keeps images added after the pick. It also checks preloading across rounds, removing many images at once, refusing a damaged save file, that adding 20,000 images and taking 2,000 undo snapshots stay fast, which controls keep the arrow keys for themselves, and that a held-down key is recognised. After building, it checks that the .exe says it targets .NET Framework 4.8: the compiler doesn't add that by itself, and without it .NET falls back to older behaviour (long paths blocked, accessibility improvements off).

It also opens the real window on a temporary data folder, never your own, and checks scanning, undo, settings, dialogs and mouse handling in the new look, that pictures decode to the same pixels as with GDI+, and that a 24-megapixel PNG stays within its memory limit, then runs `install.bat`, `uninstall.bat` and `launch.bat` from folders with special characters in their names. Windows flash by while this runs. The classic look and how things look on screen are still checked by running the app.

## Changing the logo

Replace `assets\logo-source.webp` (a logo on a white background), run `python tools\make_logo.py`, then `.\build.ps1`. It makes the transparent logos for both looks. The app icon is drawn by the suite's own `tools\make_app_icons.py --install --only image-tournament`, run from the repository root.

## Contributing

Issues and pull requests are welcome at the [repository](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/tree/main/apps/RulZ-Image-Tournament). The source is under the MIT License. The RulZ name and logo are excluded from it. If you fork or redistribute the project, replace the branding; see [LOGO-NOTICE.md](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/RulZ-Image-Tournament/LOGO-NOTICE.md).
