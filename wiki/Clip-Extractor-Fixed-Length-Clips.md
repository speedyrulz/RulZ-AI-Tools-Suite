# Fixed-Length Clips

Use this when every clip should be the same length, for example a series of 5-second segments. Instead of marking In and Out, you set a length and slide a box along the timeline.

Press **L** (or the **Fixed length** button) to turn it on. The clip starts at the frame you are on.

## Two views

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/main-dark.png" alt="Fixed length on: the frame at the playhead on the left, the last frame of the 2.5 second clip on the right, both with the same crop box" width="800">

While fixed length is on, the video area shows two views side by side:

- **Left: the normal view.** The frame at the playhead, with playback, stepping and the crop box as usual.
- **Right: the last frame of the clip** as it is selected now, with its time and frame number in the corner. You see where the clip ends without moving the playhead.

About the right view:

- It follows the clip box when you move it, and the length when you change it.
- It shows the same rotation, flip, colour match, distortion repair and crop box as the left view.
- The crop box can only be changed in the left view.
- On video with slow seeks (typically 4K), it shows the keyframe before that frame while you drag the clip box, and the exact frame when you let go.

Turning fixed length off brings back the single view.

## Setting the length

Type the length in either box:

- **Seconds**, down to hundredths (for example `4.46`).
- **Frames** (for example `107`).

The other box updates to match. **Whichever you typed last is the one that is exported exactly** (a video model changes this, see below). A length longer than the video is clamped to the video, for that video only: the next video you open gets your length back.

## Keep it for the next video

Turn on **Settings > Keep crop and length for the next video** and Fixed length is on again when the next video opens, with your length and model. The crop is carried too. It is off by default. See [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip#keep-the-crop-for-the-next-video).

## Frames for a video model

Video models are trained at one frame rate and take only certain clip lengths. Pick the model in the **Frames for** menu and every clip comes out with a frame count it accepts.

| Frames for | Frame rate | Valid counts | Shortest |
| --- | --- | --- | --- |
| Source video | The clip length is set as above (the default) | | |
| Wan 2.2 14B | 16 | 4k+1 (5, 9, ... 81, ...) | 5 |
| Wan 2.2 5B / PAN 2 | 24 | 4k+1 | 5 |
| LTX | 24 | 8k+1 (9, 17, ... 121, ...) | 9 |
| MiniMax H3 | 24 | 17n+5 (5, 22, ... 124, ...) | 5 |
| Custom | You choose | Any | 1 |

- The frames box now counts **exported** frames, at the model's rate, and the seconds box shows how long they last. Typing in either box snaps to the nearest valid count, and the frame arrows step from one valid count to the next.
- The clip is re-encoded at the model's rate with exactly that many frames. See [Exporting](Clip-Extractor-Exporting#clips-for-a-video-model) for lossless cuts and the frame count check.
- If the video is too short for the count, this video gets the next lower valid one; if even the shortest does not fit, the model is off for this video. The next video gets your choice back.
- **Frames as PNG** still writes the source video's frames, one per source frame of the selection.
- The choice is remembered between runs. It is not part of the launcher's settings backup, and Preferences does not change it.

To fill scenes or a whole video with such clips in one go, use [Fill with clips](Clip-Extractor-Clip-List#fill-with-clips) (Ctrl+Shift+F).

## The selection box

A red box on the timeline shows the selected clip.

- **Drag the box** to move the clip.
- **Click outside the box** to jump the clip start to that spot.
- **Click inside the box** to move the playhead within the clip.
- **Shift+drag** scrubs without moving the box.

## Playback stays inside the clip

While fixed length is on, Play, frame stepping, keyframe jumps, Home and End all stay inside the selection and stop at its last frame. Pressing Play at the end starts again from the clip start.

## The Move clip row

A row of buttons appears that mirrors the playback buttons, but moves the **selection box** instead of the playhead:

| Button | Key | Effect |
| --- | --- | --- |
| ⏮ | Ctrl+Home | Move clip to the start of the video |
| ◀K | Ctrl+Shift+Left | Clip start to the previous keyframe |
| ◀ | Ctrl+Left | Move back one frame |
| ▶ | Ctrl+Right | Move forward one frame |
| K▶ | Ctrl+Shift+Right | Clip start to the next keyframe |
| ⏭ | Ctrl+End | Move clip to the end of the video |
| Start at playhead | I | Clip starts at the frame you are looking at |
| Next clip | N | Clip starts on the first frame the current clip does *not* include |
| Playhead to clip start | Home | Jump the playhead back to the clip start |

Mark In moves the clip to start at the current frame; Mark Out moves it to end just before the current frame.

## Cutting a whole video into equal clips

1. Set the length and press **L**.
2. Move the box to the start and press **Ctrl+Shift+E** (Quick export).
3. Press **N** to move to the next clip, then export again.

**Next clip** uses the true frame count of the clip, so consecutive exports line up with **no overlap and no gap**. When there is no room for another full clip, it moves to the end of the video and says so in the status bar.

To mark all the clips first and export them together, press **A** (Add to list) instead of exporting in step 2 and 3: **A**, **N**, **A**, **N**, and so on. Then press **Ctrl+Shift+A** to export the whole list in the background. See [Clip List](Clip-Extractor-Clip-List).

## Exporting and lossless

Export and Quick export use the selection. Lossless is still offered when both ends happen to land on keyframes and no crop, flip, colour match or distortion repair is active; otherwise the clip is re-encoded. A video model adds a condition: the video must already have that frame rate. Crop works at the same time. See [Exporting](Clip-Extractor-Exporting).

Turning fixed length off restores your In/Out marks.

## Defaults

The starting length and unit are set in *Settings > Preferences > Crop & clip*. See [Preferences and Themes](Clip-Extractor-Preferences-and-Themes).
