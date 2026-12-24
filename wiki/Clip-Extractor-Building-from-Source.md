# Building from Source

## Run from source

You need Windows, **Python 3.10 or newer**, and ffmpeg on your PATH (see [Installation](Clip-Extractor-Installation)).

```
git clone https://github.com/speedyrulz/RulZ-AI-Tools-Suite.git
cd RulZ-AI-Tools-Suite\apps\rulz-simple-video-clip-extractor
run.bat
```

`run.bat` creates a `.venv` on first run, installs the dependencies, and starts the app. When `requirements.txt` changes (an update added a package), the next start installs it. You can pass a video: `run.bat "C:\path\to\video.mp4"`. A path relative to the folder you are in works too.

Manually:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

Dependencies:

| Package | Used for |
| --- | --- |
| **PySide6** 6.7.1 or newer | Qt user interface and audio |
| **PyAV** 15.1 or newer | Frame-accurate decoding, and the background reads for scene cuts and the sound waveform |
| **numpy** | Colour matching, scene cuts and the waveform |
| **OpenCV** | Distortion repair. Without it the app still runs, with only the Distortion repair button disabled |

Exports run through the **ffmpeg** command-line tool.

## Build the Windows zip

```
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\python packaging\build.py
```

This produces `dist\RulZ-Simple-Video-Clip-Extractor-v<version>-win64.zip` containing the app, its assets, the MIT license, the logo notice, the third-party notices and a short `README.txt`. The script leaves out OpenCV's video plugin (about 30 MB), which the app never uses. The version number comes from `simplecut/__init__.py`.

## Project layout

| File | Purpose |
| --- | --- |
| `main.py` | Starts the app from the source folder |
| `simplecut/app.py` | Main window, Export dialog, playback and quick export |
| `simplecut/probe.py` | ffprobe wrapper and keyframe list |
| `simplecut/decoder.py` | PyAV frame-accurate decode, seek and step |
| `simplecut/timeline.py` | Timeline widget: marks, fixed-length box, clip strip and scene-cut lines |
| `simplecut/cliplist.py` | Clip list: the panel, the per-video stored list and the batch export |
| `simplecut/scenes.py` | Scene-cut search and the choice of cuts by sensitivity |
| `simplecut/waveform.py` | Sound waveform strip and the background read of the sound |
| `simplecut/npzcache.py` | Per-video results kept on disk (scene-cut scores, sound envelope) |
| `simplecut/cropview.py` | Video preview with the interactive crop box |
| `simplecut/export.py` | ffmpeg command builder and background job |
| `simplecut/frames.py` | Every frame of a clip as PNG: names, size estimate and the background run |
| `simplecut/mp4edit.py` | Hides the extra last frame of a lossless MP4/MOV cut with the edit list |
| `simplecut/joins.py` | Joined recordings: finds the parts and makes the copy with one continuous clock |
| `simplecut/colormatch.py` | Skin-tone matching maths and dialog |
| `simplecut/repair/` | Distortion repair: `core/` and `ui/` are copies of RulZ Image Distortion Repair's engine and editor; `window.py` is the adjustments window, `pipeline.py` applies saved adjustments, `export.py` runs the decode, correct, encode export |
| `simplecut/defaults.py` | Stored preferences and the Preferences window |
| `simplecut/theme.py` | Dark and light themes, name and logo assets |
| `simplecut/assets/` | Logo, icon and theme images |
| `packaging/` | Release build script and notices shipped in the zip |
| `samples/` | Test video and colour-match samples |
| `tests/` | Automated tests |

## Testing with a fresh profile

The app stores preferences in the registry. To run with a throwaway profile, point `SIMPLECUT_SETTINGS_INI` at an `.ini` file in a folder of its own before starting it:

```
mkdir %TEMP%\rulz-test
set SIMPLECUT_SETTINGS_INI=%TEMP%\rulz-test\settings.ini
.venv\Scripts\python main.py
```

Clip lists, scene cuts and waveforms are then kept beside that file too.

`RULZ_BACKGROUND=1` opens the window minimized, without taking the focus and without the first-launch question (for automated tests).

## Licensing when you redistribute

The source code is MIT licensed. The **RulZ name and logo are not**: remove or replace them in your own build. The release zip also bundles third-party libraries, including GPL-licensed x264 and x265 via PyAV; see `THIRD-PARTY-NOTICES.txt` in the zip.
