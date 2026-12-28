# Troubleshooting

## "ffmpeg not found" on start

The app needs `ffmpeg` and `ffprobe` on your PATH. Install them with:

```
winget install Gyan.FFmpeg
```

Then open a **new** terminal (or sign out and back in) and check `ffmpeg -version` works. Then start the app again. See [Installation](Clip-Extractor-Installation).

## Windows warns about an unknown publisher

The exe is not code-signed, so SmartScreen may show a warning on first run. Click **More info**, then **Run anyway**.

## An NVENC export fails

The error window shows the exact ffmpeg command and its log. Common causes:

- **No NVIDIA GPU, or outdated drivers.** Update your NVIDIA driver. If you have no NVIDIA GPU, use a **Lossless** export (marks on keyframes) or frame PNGs; NVENC re-encoding needs one.
- **AV1 selected on an older GPU.** AV1 encoding needs a recent NVIDIA card. Choose H.264 or HEVC.
- **Output file is open elsewhere**, or the output folder is not writable. Pick another folder under Preferences > Output.

## Export says a folder or name can't be used

The Export dialog refuses a folder that does not exist and a name with one of these characters: `<` `>` `:` `"` `|` `?` `*`. Create the folder first, or pick another folder or name.

## Export asks because the video file has changed

The file on disk is no longer the one you opened, for example because another program saved it again. Your marks may point at other frames now. To be safe, answer **No**, open the video again and set the marks anew. **Quick export** and **Frames as PNG** ask the same; **Export list** marks a clip from such a file as failed.

## An export fails because it has no picture

An export that wrote no picture is reported as failed. If you were replacing a file, the old one is kept. Check that In and Out are on the part you want, then try again.

## Lossless is greyed out

The dialog says why. Lossless needs both marks on keyframes, and no crop, scale, flip, colour match or distortion repair. Move the marks with **Shift+Left / Shift+Right** to land on keyframes, or choose NVENC. See [Exporting](Clip-Extractor-Exporting).

## Lossless is greyed out right after opening a video

The keyframes are still being found. The status bar says **finding keyframes…** until they are, which takes about a second per 400 MB the first time you open a video. If it says **keyframes unknown**, the scan failed; re-encode with NVENC instead.

## A lossless clip ends with one extra frame

Some video (HEVC from the x265 encoder by default, MPEG-2, some H.264) has frames just before a keyframe that can't be shown without it, so a lossless cut that ends there keeps the keyframe.

- **MP4 and MOV** hide it. Save the clip as `.mp4` or `.mov`, or choose NVENC.
- **Other types**, such as MKV and TS, can't hide it.
- **A clip from an AVI** keeps the extra frame also as `.mp4` or `.mov`. Choose NVENC for it.

Before version 1.12.1 those last frames were lost instead; export the clip again to get them back.

## A re-encoded clip is missing frames at the start, or has no picture

Before version 1.12.2 this could happen with `.ts` and `.m2ts` files (HEVC and some H.264) and with clips near the start of FLV and AVI files. Update the app and export the clip again.

If it still happens with a `.ts` or `.mpg` file when the sound is off, or with frame PNGs or distortion repair, update ffmpeg. Version 6.1.1 counts time wrongly when it reads only the picture from these files; version 9.0.2 doesn't.

## A re-encoded clip from an .mpg or .vob file ends too early

Before version 1.12.3, clips with sound could lose their last frames or start a few frames early. Update the app and export the clip again.

It can still happen when the time jumps inside the file, as in several recordings joined into one. Make a fixed copy of such a file and cut your clips from that, see below.

## The app says a file is several recordings joined together

When recordings are joined into one `.mpg`, `.vob`, `.ts` or `.m2ts` file, the time inside the file jumps at each join. Some pictures can't be reached then, and clips can lose frames.

When the keyframe scan finds such jumps, the app offers a fixed copy:

- **Make fixed copy** saves a copy with continuous time next to the original, for example `holiday (fixed).mkv`, checks it and opens it. Nothing is re-encoded, so no quality is lost. It needs about as much disk space as the original. If the folder can't be written to, the app asks for another place.
- **Keep original** goes on with the file as it is. Clips from it can still lose frames, and before the scan is done a clip from a later part can come out empty.

The app does not ask this for a video you reach with [Next video or Previous video](Clip-Extractor-Playback-and-Marks#next-and-previous-video). The status bar says that it looks like joined recordings and where the menu command is.

The original is never changed. To be asked again, choose **File > Make a fixed copy…**. When you open the original later, the app offers the copy you already have.

Good to know:

- The copy keeps the first picture track and the sound tracks, nothing else.
- One recording with a long pause looks the same as two recordings. The copy leaves the pause out.
- If a recording was cut off in the middle, a little sound at the join (up to about 0.3 seconds) can be missing or end up in the recording next to it.
- Some files can't be fixed safely, for example when the sample rate of the sound changes between the recordings. The app makes no offer then, and the menu tells you so.
- Some `.mpg` files with H.264 video can't be copied. The app shows a message and leaves no file behind.

## The keyboard shortcuts stopped working

A box you clicked into (such as the clip length) is keeping the keyboard. Press **Enter** or **Esc**, or click the video, and the keys work again.

## Page Up and Page Down do nothing

The scene cuts have to be found first. Press **X** (or click **Scene cuts**); until then the status bar says "Find the scene cuts first (X, or Scene cuts)." See [Scene Cuts](Clip-Extractor-Scene-Cuts).

## Export and Quick export say the clip list is being exported

One export runs at a time. The status bar says "The clip list is being exported; wait for it to finish or cancel it first." Wait for the list to finish, or press **Cancel** in the status bar. See [Clip List](Clip-Extractor-Clip-List).

## A player shows a clip as much longer than it really is

Clips exported by early versions could carry hidden extra audio. Players like MPC-HC and Windows Explorer then report a longer duration even though the clip plays for its real length. This was fixed. To repair an old clip without touching its video:

```
ffmpeg -i clip.mp4 -map 0 -c:v copy -c:a aac -b:a 192k -movflags +faststart clip_fixed.mp4
```

## Stepping backwards is slow

Going back one frame re-decodes from the previous keyframe. Footage with very long gaps between keyframes (some screen recordings and security-camera files) is slower to step through. Clips exported by this app have a keyframe every second.

## Dragging on a 4K video shows a slightly different frame

While you drag, 4K video shows the nearest earlier keyframe so the picture keeps up with the mouse. The exact frame appears as soon as you let go.

## No sound during playback

- Check the speaker button is not muted (**M**) and the volume slider is up.
- Files with no audio track are silent.
- If the status bar says "Audio unavailable", the audio device or the file's audio format could not be opened. Playback continues silently.

## A raw .h264 or .hevc file won't open

A raw video stream has no index, so it can't be stepped through frame by frame. Put it in a container first, without re-encoding:

```
ffmpeg -i in.h264 -c copy out.mkv
```

Then open `out.mkv`. A file that fails to open leaves the video you had open as it was.

## A small file that points to a video won't open

A DASH manifest (`.mpd`) is a list that says where the video is, not a video. The app refuses one also when it has been renamed to `.mp4` or another video name. Open the video file itself.

## The crop sits elsewhere in part of a clip

Some recordings change picture size half-way. In a clip exported from one, the crop can sit in another place after the change. The frame PNG saved with **S** follows the preview.

## The picture is sideways

Rotate it with **R**. Phone videos with their own rotation flag normally show upright automatically.

## The picture looks squeezed (HDV, DVD)

Video with non-square pixels, such as HDV at 1440 × 1080 or DVD, is shown, cropped and saved as frame PNGs in its stored pixels, so it looks narrower than in a player. Lossless and NVENC exports keep the source's pixel-shape flag, so players show them correctly. Exports with distortion repair come out with square pixels, squeezed the same way as the preview.

## Colour match gives a strange result

- Make sure the box is on the **same person's skin** in both images.
- Keep "Use only skin-coloured pixels" ticked, so hair and background do not skew it.
- Lower **Strength**, or untick **Match contrast**.

See [Colour Matching](Clip-Extractor-Colour-Matching).

## The Distortion repair button is greyed out

No video is open, or (when running from source) OpenCV is missing. Hover over the button to see which. To install OpenCV, run this in the app folder:

```
.venv\Scripts\python -m pip install -r requirements.txt
```

`run.bat` does this by itself when `requirements.txt` has changed. The zip download already includes OpenCV.

## Exports with distortion repair are slow

Every frame is corrected on the CPU before it is encoded, so these exports take longer than plain ones: about 28 frames a second for 4K on a fast PC (about 16 with the Miniature effect or a rotation or flip made after the adjustments), and quicker for smaller video. Exporting a shorter range or scaling down doesn't speed up the correction itself, because it runs on the full frame first. See [Distortion Repair](Clip-Extractor-Distortion-Repair).

## Reset everything

1. Close the app first. A running app writes its settings and clip list back.
2. Delete the registry key `HKEY_CURRENT_USER\Software\SimpleCut` to reset the settings. The first-launch question then comes back too.
3. To also remove the stored clip lists, keyframes, scene cuts and waveforms, delete the folder `%LOCALAPPDATA%\SimpleCut`.

Your videos and exported clips are not touched. See [Preferences and Themes](Clip-Extractor-Preferences-and-Themes#where-settings-are-stored).

## Still stuck?

[Open an issue](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues) and include your Windows version, the video's format (codec and container), and what the error window said.
