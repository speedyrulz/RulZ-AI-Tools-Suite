# Clip List

Mark several clips first and export them all in one go, instead of waiting for each export before marking the next. New in 1.7.0.

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/clip-list.png" alt="The clip list beside the video: two clips already saved and one cropped clip waiting, with a strip above the timeline showing where each clip is" width="800">

## In short

1. Select a clip as usual: set In and Out, or turn on [Fixed length](Clip-Extractor-Fixed-Length-Clips).
2. Press **A** (or the **Add to list** button). The clip appears in a list to the right of the video.
3. Repeat for every clip you want.
4. Press **Ctrl+Shift+A** (or **Export list**). The clips are written one after another while you keep working.

## Adding clips

**Add to list** (A) keeps the current selection. Each clip is stored with the picture settings as they are at that moment:

- rotation and flip
- the crop box and the "Scale to" size
- the colour match
- the distortion repair

So you can change any of these for the next clip without touching the clips already listed. For example, add one clip with a crop, move the crop box, and add the next.

Adding a selection that is already in the list does not list it twice. If that clip was already saved, it is put back in line to be exported again.

With Fixed length on, pressing **A** and then **N** (Next clip) adds back-to-back clips of the same length. A clip added while a [video model](Clip-Extractor-Fixed-Length-Clips#frames-for-a-video-model) is chosen also keeps its frame rate and count.

To list every scene of a video at once, find its [scene cuts](Clip-Extractor-Scene-Cuts) (X) and press **Ctrl+Shift+X**.

## Fill with clips

**Scenes > Fill with clips** (Ctrl+Shift+F) adds back-to-back clips of the fixed length to the list in one go. It turns [Fixed length](Clip-Extractor-Fixed-Length-Clips) on if it is off; set the length (and a video model) first.

- Choose what to fill: **every scene** (needs [scene cuts](Clip-Extractor-Scene-Cuts), X), the **marked range** (your In/Out marks) or the **whole video**.
- **Gap between clips** is counted in source frames (0 by default), and **At most per scene/range** limits the number ("no limit" by default).
- Every clip lies wholly inside its scene or range, so none runs across a cut. The dialog shows how many clips it will add and how many scenes are too short.
- The clips get the picture settings as they are now, as with Add to list. Clips already listed are not added twice.

### Skip black and silent parts

New in 1.19.0. Two boxes in the dialog leave such stretches out, so no clip has them: **Skip black and faded parts** and **Skip silent parts**. Both work with all three choices and are off each time the dialog opens.

- The dialog shows how much is left out, for example "Adds 34 clips (2 scenes are too short), leaving out 12.4 s of black and 8.0 s of silence". The message after **OK** says it too.
- Clips start again at the first usable frame after a skipped part.
- **At most per scene/range** still counts per scene or range. The gap is also kept across a skipped part that is shorter than the gap.

What counts:

- **Black:** the picture is black all over, or nearly, for at least 2 frames. One frame is enough at the start or end of the video, or with a fade next to it. A night scene, or a dark picture with a few lights in it, does not count.
- **Faded:** the frames next to black in which the picture gets steadily brighter from it (or darker down to it), up to 3 seconds on each side. Fades to white and dissolves between two pictures are not covered.
- **Silent:** nothing louder than about -50 dB for at least 1 second. Shorter pauses stay with the sound around them, and a little is kept around each sound. Where there is no sound because the sound track starts late or ends early counts as silent.

What is read first:

- **Skip black** needs the video read as for [scene cuts](Clip-Extractor-Scene-Cuts), and **Skip silent** needs the sound read as for the [waveform](Clip-Extractor-Sound-Waveform).
- If that is missing, the box is greyed out and **Read the video** or **Read the sound** beside it does the read. The box is ticked when it is done. A read you started goes on if you close the dialog.
- A video searched for scene cuts before 1.19.0 needs one more read for **Skip black**. Its cuts stay as they are.
- A video without sound can't use **Skip silent**.

## The list

| Column | Shows |
| --- | --- |
| # | The clip's place in the list |
| In, Out | Where the clip starts and ends, counted from the video's first frame |
| Length | The clip's length in seconds |
| Applied | What is applied to the clip: "81f" (a video model's frame count), "turned" (rotated or flipped), "crop", "colour", "repair", and "note" if it has a [note](#notes). Empty for a plain cut without a note. Hover over a row for the details. |
| Status | Empty while the clip waits, "queued", a percentage while it is being written, "saved", "saved, check" (the file does not have the frame count asked for; hover for the details) or "failed" |

A strip above the timeline bar shows where the clips are: solid red while a clip waits, outlined once it is saved.

- **Double-click** a clip to go to it: the In/Out marks (or the fixed-length box) and the playhead move there. This does not bring back the crop, rotation or other settings the clip was added with; see [Change a listed clip](#change-a-listed-clip). With Fixed length on, the status bar tells you when the box gives another length than the clip has.
- **Remove** takes the selected clips out of the list and **Clear** empties it. **Clear** always asks first, and **Remove** asks when more than one clip or a note would be lost. Exported files are never deleted.
- **Right-click** a clip for *Go to clip*, *Load this clip's settings* and *Replace with current selection* (see [Change a listed clip](#change-a-listed-clip)), *Export again* (puts a saved or failed clip back in line), *Export frames as PNG* (writes every frame of each selected clip as a PNG, with that clip's own settings; see [Every frame as PNG](Clip-Extractor-Exporting#every-frame-as-png)) and *Remove*. Exporting frames does not change a clip's status.
- The right-click menu also has *Note...* (see [Notes](#notes)), *Export as dataset...* and *Save sound as WAV* (see [Dataset and sound](#dataset-and-sound)).

The list is only shown while it has clips in it. Its title counts them: "Clip list 5 clips, 2 to export", or "all saved" when every clip is written.

## Notes

New in 1.18.0. A note is a text for a clip, such as what is seen or heard. It becomes part of the caption in a [training dataset](Clip-Extractor-Exporting#training-dataset).

- Right-click one or more clips and choose **Note...**. **Ctrl+Enter** or **OK** accepts, **Esc** cancels (and asks first if you changed the note).
- With several clips selected, the note goes to all of them. The dialog says how many, and shows the old note only if they all have the same one.
- A clip with a note shows "note" under Applied; hover over the row to read it.
- Notes are saved with the list at once, also while it exports. Replacing a clip's selection keeps its note.

## Dataset and sound

New in 1.18.0.

- **[Training dataset](Clip-Extractor-Exporting#training-dataset):** *File > Export list as dataset...* writes all listed clips as numbered MP4 files with caption files. Right-click > *Export as dataset...* does the selected clips.
- **[Sound as WAV](Clip-Extractor-Exporting#save-the-sound-as-wav):** right-click > *Save sound as WAV* writes the sound of each selected clip.

Neither changes a clip's status.

## Change a listed clip

New in 1.16.0. You don't have to remove a clip and add it again.

1. Right-click the clip and choose **Load this clip's settings**.
2. Change what you need: In and Out (or the fixed-length box), the crop, rotation and so on.
3. Right-click the same clip and choose **Replace with current selection**.

Both work only when exactly one clip is selected.

**Load this clip's settings** replaces what the window has now: rotation, flip, crop and "Scale to" size, colour match, distortion repair and the length.

- A clip with a video model's frame count turns [Fixed length](Clip-Extractor-Fixed-Length-Clips) on with that model (or Custom) and count. This becomes your **Frames for** choice.
- A plain clip sets the In/Out marks and turns Fixed length off. If Fixed length is on without a model and its box fits the clip exactly, the box just moves there.
- The **Aspect** menu keeps your choice if it fits the clip's crop, otherwise it shows **Free**.
- If the clip's distortion repair can't be used, nothing changes and you are told why.

**Replace with current selection** puts the selection, with the settings as they are now, in the clip's place in the list. The clip then waits to be exported.

- A file saved earlier for this clip is kept. The next export writes the clip again.
- A clip that is queued or being written can't be replaced (you can still load its settings).
- If another listed clip is already the same as the new one, nothing changes and you are told which.

## Exporting the list

**Export list** (Ctrl+Shift+A) exports every clip not saved yet, one after another in the background, with Quick export's settings.

<details>
<summary>More details</summary>

**Export list** (Ctrl+Shift+A) exports every clip that is not saved yet, one after another, in the background.

- The encode settings are **Quick export's** (*Preferences > Quick export*): codec, CQ, preset, audio and frame rate. They are read when you press the button and used for every clip queued by that press. A clip with a video model's frame count keeps its own rate and count, so the frame rate setting does not apply to it.
- A clip is cut **losslessly** when Quick export is allowed to do that and the clip qualifies (both ends on keyframes, nothing that changes the pixels). Otherwise it is re-encoded with NVENC. See [Exporting](Clip-Extractor-Exporting).
- Files go to the output folder with the usual names.
- The status bar shows which clip is being written ("Exporting clip 2 of 5"), a progress bar and **Cancel**.

You can keep working while the list exports:

- Mark and add more clips, then press **Export list** again to queue them.
- Open another video. The export goes on with the first video's clips.
- **Quick export** and **Export** wait until the list is done, because one export runs at a time. Export list also waits while a Quick export is running.

Right after opening a large video, Export list may ask you to try again in a moment. The keyframes are still being read then (the status bar says "finding keyframes…"), and the app needs them to tell which clips can be cut losslessly.

</details>

### When a clip fails

A saved clip marked "saved, check" is not a failure; the message at the end of the run tells you to check it.

A clip that fails is marked "failed" and the rest still export. A message at the end shows the first failure; hover over a failed row to see its own error. The next **Export list** tries the failed clips again.

### Cancel

**Cancel** in the status bar stops the clip being written, deletes its partial file and leaves the clips that were not written yet in the list. Clips already saved stay saved. Closing the app does the same, and asks first.

## The list is kept per video

The list belongs to the video and is saved as you go. Open the video again, also after restarting the app, and its clips are back with their status.

- Lists are stored per user in `%LOCALAPPDATA%\SimpleCut\clip-lists`, not next to your videos.
- A list is **not loaded when the video file has changed** since (another size or date), because its times would point at other frames. The status bar says so. The old list is kept in that folder as a `.old` file the first time you add a clip for the new file.
- The same happens when some stored clips can't be read: the readable ones load, the status bar says how many were left out, and the original file is kept as `.old`.
- The same video can be open in two windows: each keeps the clips added in the other. A clip removed in one window stays in the other window's list.
- Lists of videos that have been gone for 90 days are removed, and `.old` files 90 days after they were set aside.

## Limits

- Every clip of one Export list press uses the same encode settings (except a video model's frame rate and count). To export some clips with other settings, export those with the [Export dialog](Clip-Extractor-Exporting) instead.
- Running two copies of the app on the same video at the same time is not supported: each copy saves its own version of the list.

## See also

- [Exporting](Clip-Extractor-Exporting): lossless vs NVENC, Quick export settings, file names
- [Fixed-Length Clips](Clip-Extractor-Fixed-Length-Clips): cut a whole video into equal clips
- [Scene Cuts](Clip-Extractor-Scene-Cuts): one clip per scene
- [Keyboard Shortcuts](Clip-Extractor-Keyboard-Shortcuts)
