# Exporting

There are three ways to export:

| Way | Key | What it does |
| --- | --- | --- |
| **Export dialog** | Ctrl+E | You choose the options for this clip |
| **Quick export** | Ctrl+Shift+E | Uses your saved defaults, with no dialog |
| **Export list** | Ctrl+Shift+A | Exports several clips in one go, with the Quick export settings. Add them to the [Clip List](Clip-Extractor-Clip-List) first (A) |

The Export button names what the dialog will offer: **Export (lossless)…** when the clip can be cut losslessly, **Export (NVENC)…** when it has to be re-encoded.

## Lossless or re-encode

| | Lossless | Re-encode (NVENC) |
| --- | --- | --- |
| How | Stream copy, no re-encoding | Re-encoded on the NVIDIA GPU |
| Quality | Identical to the source | Set by the CQ value |
| Speed | Near instant | Fast |
| Cut points | **Both ends must be on keyframes** | Any frame |
| Output | Same container as the source | MP4 |
| Tracks | Every track is copied (all audio tracks, subtitles); see below | The first video and first audio track |

### When is Lossless available?

Only when both the In and Out points are on keyframes and nothing changes the picture; otherwise the button says why it is greyed out.

These kinds of video need care:

- **HEVC, MPEG-2 and some H.264:** a lossless clip can end with one extra frame, the one at Out. MP4 and MOV hide it, unless the source is an AVI.
- **AVI with B-frames (H.264 or HEVC):** can't be cut exactly. The preview and the clip can be a few frames off.
- **WMV with B-frames:** can be cut losslessly only from the first frame. Use NVENC for the others.
- **H.264 or HEVC in an AVI with an old ffmpeg:** the clip can lose its last few frames. Update ffmpeg or use NVENC.

<details>
<summary>More details</summary>

Only when **both** the In and Out points are on keyframes (or at the very start or end of the file), **and** nothing needs to change the pixels. Lossless is greyed out, with the reason shown, when any of these is active:

- the cut is not on keyframes
- a **crop** or **scale** is set
- the picture is **flipped**
- a **colour match** is applied
- **distortion repair** is on
- a [video model](#clips-for-a-video-model) is chosen and the video does not have its frame rate (or the rate varies, the video ends before the clip does, or the cut would have an extra last frame)

Lossless cuts land exactly on In and Out in MP4, MOV, MKV, WebM, MPEG-TS, FLV and AVI, with one exception. In video with *open GOPs* (HEVC from the x265 encoder by default, MPEG-2, some H.264) the last few frames before a keyframe can't be shown without that keyframe, so when Out is on one, it has to stay in the file:

- **MP4, MOV, M4V and 3GP** hide it. The clip plays exactly from In to Out.
- **MKV, TS and other types** can't hide a frame, so the clip ends with one extra frame, the one at Out. The dialog and the *Saved* message say so. Save as `.mp4` or `.mov` if that frame matters.
- **A clip from an AVI** keeps that extra frame also when you save it as MP4 or MOV, and the dialog keeps its note for those names too. Use NVENC if that frame matters.
- **H.264 or HEVC inside an AVI** needs a recent ffmpeg for this, because AVI doesn't store when each frame is shown and ffmpeg has to work it out. With an older one (for HEVC, version 6.1.1 is too old) the clip can lose those last frames. It can also lose them when Out is on the very last frame of the video. Update ffmpeg, or use NVENC if every frame matters.

Two kinds of file have limits of their own:

- **H.264 or HEVC with B-frames inside an AVI** is the one case the app can't cut exactly. Such a file doesn't say in which order the frames are shown, so the preview and the clip can be a few frames off. If you need exact cuts, remake the file in a format that stores frame times (MP4 or MKV) from its original source.
- **WMV files with B-frames** can be cut losslessly only from the first frame; use NVENC for the others.

**Rotation** alone does not block Lossless:

- **Most files:** it is stored as a rotation flag in the file, which every mainstream player honours.
- **MPEG-TS (`.ts`, `.m2ts`, `.mts`), AVI and FLV**, and other types such as `.mpg`, have no such flag, so a rotated lossless cut of them is saved as **MKV**. The dialog says so, and won't take a `.ts`/`.avi`/`.flv` name for it.
- **An AVI with B-frames** (many DivX/Xvid and H.264 AVIs) has no timestamps MKV can take, so rotating one needs NVENC.
- **If you need the pixels themselves rotated**, choose NVENC.

If you save a lossless cut in a format that can't hold one of the source's tracks (an MKV with ASS subtitles saved as `.mp4`, an iPhone metadata track), the cut is done again with just the video and audio, and the *Saved* message tells you.

</details>

## Re-encode options

| Option | Notes |
| --- | --- |
| Codec | H.264, HEVC (H.265) or AV1 via NVENC. AV1 needs a recent NVIDIA GPU. |
| Quality (CQ) | Lower is better quality and a bigger file. 0 to 51; 18 is the default and 18 to 24 is typical. |
| Preset | p1 (fastest), p3, p4, p5 (balanced), p6 or p7 (best). There is no p2. Default p5. |
| Audio | Copy if MP4-compatible (otherwise AAC), always AAC, or none. |
| Frame rate | Defaults to **24**. "Same as source" keeps the original. Fixed to the model's rate with a [video model](#clips-for-a-video-model). See below. |

### Frame rate

Pick a preset or type a rate such as `48`, `23.976` or `24000/1001`. The clip is resampled by duplicating or dropping frames. NTSC presets use exact fractions, so "23.976" really is 24000/1001. Audio is not affected.

### Clips for a video model

With [Fixed length](Clip-Extractor-Fixed-Length-Clips#frames-for-a-video-model) on and a model picked under **Frames for**, the Export dialog, Quick export and the clip list write exactly that many frames at the model's rate.

- The Export dialog shows the frame count, and its Frame rate box is fixed to that rate.
- **Lossless** is offered only when the video already has that rate (a short clip of a 23.976 fps video counts as 24), its frame rate does not vary, and the cut would not end with an extra frame, on top of the usual conditions.
- After the export the app counts the frames in the file. If the count is off, the clip is still saved and you are told to check it (in the clip list its status is "saved, check").
- The sound may run a few hundredths of a second past the picture.

### Keyframes in your exports

NVENC exports write a keyframe every second, so the clips are easy to step through and to cut again later.

### GPU decoding

NVENC exports also decode the source on the GPU, which is 2 to 4 times faster on 4K. If that fails (for example a format the GPU decoder can't read), the app runs the same export again with CPU decoding by itself. If that fails too, the error log says the GPU attempt failed and shows the log of the CPU retry.

### With distortion repair

All the options above work the same way when [Distortion Repair](Clip-Extractor-Distortion-Repair) is on.

- **How:** ffmpeg decodes the clip, each frame is corrected on the CPU, and a second ffmpeg encodes it with NVENC.
- **Speed:** slower than a plain NVENC export. About 28 frames a second for 4K on a fast PC, or about 16 with the Miniature effect or a rotation or flip made after the adjustments.
- **Variable frame rate:** such video comes out at a constant rate.

## Quick export

**Ctrl+Shift+E**, or the red **Quick export** button.

- Exports the current selection, or the **whole video** when nothing is selected.
- Saves straight to the output folder, no dialog.
- Uses the codec, CQ, preset, audio and frame rate from *Preferences*. Out of the box that is H.264, CQ 18, preset p5, 24 fps, audio copied when possible. With a [video model](#clips-for-a-video-model), its rate and frame count are used instead of the frame rate setting.
- Applies the current rotation, flip, crop, scale, colour match and distortion repair.
- Shows progress and a **Cancel** button in the status bar. Cancelling removes the partial file.

Quick export can have its own settings, separate from the Export dialog, and can be told to cut losslessly when the clip qualifies. See [Preferences and Themes](Clip-Extractor-Preferences-and-Themes).

One export runs at a time: while the [Clip List](Clip-Extractor-Clip-List) is exporting, Quick export and the Export dialog wait until it is done.

## Where files go and how they are named

Files go next to the source video, or into the folder you chose under *Preferences > Output*.

| Export | File name |
| --- | --- |
| A marked or fixed-length clip | `<video>_clip_<in>-<out>.<ext>`, with In and Out in seconds to two decimals and the point written as `_` (a clip from 1.50 s to 4.00 s: `<video>_clip_1_50-4_00.mp4`) |
| The whole video (Quick export) | `<video>_clip_full.mp4` (with the source's own extension when cut losslessly) |
| In and Out in the name | Counted from the video's first frame, as the app shows them (camcorder `.ts` clocks often start at 1.4 s) |
| With a crop | the name gains `_crop` (frame PNGs too) |
| With distortion repair | the name gains `_repair` (frame PNGs too) |
| Name already taken | `_1`, `_2`, ... is added, so earlier clips are kept |

In the Export dialog:

- **Suggested name:** one that isn't taken yet.
- **Lossless or Re-encode:** switching keeps the folder and name you typed. The extension follows the choice.
- **Not accepted:** a folder that does not exist, and names with `<` `>` `:` `"` `|` `?` or `*`.
- **Replacing a file:** if you pick an existing file yourself, it asks before replacing it.
- **The source video:** never written over, even when the name differs only in capital letters.

While a clip is written:

- **Cancel** (or Esc) stops the export and deletes the half-written file.
- **An existing file stays safe:** the clip is written as `<name>.partial<ext>` first and only replaces an existing file once it is complete. Cancel or a failed export leaves the old file as it was (since 1.11.0).
- **No picture:** an export that wrote no picture is reported as failed, and the old file is kept.

If the video file changed on disk since you opened it, Export, Quick export and Frames as PNG ask first, because your marks may point at other frames. Export list marks a clip from such a file as failed.

Use **Open last export** (Ctrl+Shift+O) to jump straight to the file you just made.

## Every frame as PNG

Since 1.12.0. Select a clip (In/Out marks, a lone mark, or the fixed-length box) and press **Ctrl+P**, click **Frames as PNG**, or use *File > Save every frame as PNG*. In the [Clip List](Clip-Extractor-Clip-List), right-click clips and choose *Export frames as PNG* to do the same for each of them.

- **What is written**: one PNG per source frame from In (included) to Out (not included), nothing dropped and nothing repeated. There is no frame-rate change, so neither Quick export's 24 fps default nor a video model applies.
- **Where**: a new folder per clip in the output folder, named `<video>_<In timecode>_f<In frame>_frames` (with `_repair` and `_crop` added when those are on; an existing folder gets `_1`, `_2`, ... instead of being reused). The files are `<video>_f000030.png` and so on, numbered by each frame's place in the video, so a clip from frame 30 starts at `f000030`.
- **Variable-frame-rate video**: the files are numbered one after another from that first number, so later names can differ from the S key's (which counts by time), and the frame count shown before starting is an estimate.
- **Picture settings**: the same as a clip export: rotation, flip, crop, *Scale to*, colour match and distortion repair. From the button or Ctrl+P they are the current ones; from the clip list, each clip's own. The colours match the S key's PNG.
- **Before it starts** the app shows the number of frames, a rough disk size and the folder name, with a warning when the drive does not have the room. PNGs are large: a 4K frame is roughly 20 to 30 MB.
- **While it runs** the status bar shows progress and **Cancel**. One export runs at a time, so Quick export, Export and Export list wait. Cancelling, a failure or closing the app removes only the PNGs that clip wrote (and its folder if it is then empty); clips already finished are kept. When several clips run and one fails, the rest still run.
- **Speed**: the video is decoded on the CPU, not the graphics card. With distortion repair it is slower, because every frame goes through the repair first.

## Training dataset

Since 1.18.0. Writes [listed clips](Clip-Extractor-Clip-List) as numbered MP4 files with caption files, for training a video model. Use *File > Export list as dataset...* for all clips, or right-click clips and choose *Export as dataset...* for those.

- **The dialog** asks for a folder (made on export if it is missing), a **Name prefix** and a **Trigger text**. It shows the number of clips, the first and last file name, the first clip's caption, and how many clips get no caption file. All three fields are remembered.
- **Files:** `<prefix>_0001.mp4` and `<prefix>_0001.txt`. Numbering goes on after the highest number any file or folder with that prefix already has in the folder. Nothing is overwritten.
- **Prefix rules:** not empty, none of `< > : " / \ | ? *`, no space at the start or end, no dot at the end, and not a Windows device name such as `con`.
- **Caption:** the trigger text, then the clip's [note](Clip-Extractor-Clip-List#notes), joined with ", " (only a space if the trigger ends in `. , ; : ! ?`). With only one of them, that one. With neither, no `.txt` is written. Line breaks in a note become spaces.
- **Video:** always MP4 with the first video track and the first audio track, without subtitles, chapters or other tracks. Each clip keeps its own picture settings, and Quick export's encode settings apply, including a [video model](#clips-for-a-video-model)'s frame count.
- **Copy or re-encode:** a clip is copied only when Quick export allows lossless and the clip qualifies: H.264, HEVC or AV1, sound that MP4 can take (or none), no rotation or flip, no hidden or extra frame, and not from an AVI. Otherwise it is re-encoded, also when a copy does not come out right (such as one with sound from before In).
- **While it runs** the status bar shows progress and **Cancel**. One export runs at a time. You can open another video meanwhile.
- **Failures:** a clip that fails leaves no files, the rest still run, and the end message shows the first failure. Cancel keeps the clips already written. The list's statuses and **Open last export** do not change.

## Save the sound as WAV

Since 1.18.0. *File > Save sound as WAV* saves the sound of the selection (In/Out marks, a lone mark, or the fixed-length box). In the [Clip List](Clip-Extractor-Clip-List), right-click clips and choose *Save sound as WAV*.

- **Where and name:** no dialog. The file goes to the output folder, named like the clip with `.wav` (without `_crop` or `_repair`). Nothing is overwritten.
- **Format:** the first audio track as 16-bit PCM, with the source's sample rate and channels.
- **Length:** exactly the clip's length, starting at In, in step with the picture. Where the video has no sound, the file has silence.
- **While it runs** the status bar shows progress and **Cancel**.
- **Long clips:** MiniMax H3 training uses only the first 15.083 s of a sound file. A longer file is still saved, and the end message says so.
- A video without sound can't use it; the menu item's tooltip says why.

## A note on lossless audio

Audio packets do not line up exactly with video keyframes, so a lossless clip may start with a few milliseconds of audio before the first picture. Sync is preserved.

## See also

- [Clip List](Clip-Extractor-Clip-List): export several clips in one go
- [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip)
- [Colour Matching](Clip-Extractor-Colour-Matching)
- [Distortion Repair](Clip-Extractor-Distortion-Repair)
- [Troubleshooting](Clip-Extractor-Troubleshooting) if an export fails or a player shows the wrong length
