# Sound Waveform

A strip under the timeline draws the sound of the few seconds around the playhead. You can see where speech starts and stops, where a clap or a bang is, and where it goes quiet, and put In and Out there. New in 1.9.0.

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/main-dark.png" alt="The main window: under the timeline, the sound waveform strip shows bursts of speech around the playhead, with the fixed-length clip box drawn on it and a ruler of seconds" width="800">

## In short

- The strip shows 8 seconds, with the playhead in the middle.
- Turn the mouse wheel over it to zoom (1 second to 2 minutes).
- Click or drag on it to seek, as on the timeline.
- **W** (View > Show sound waveform) hides or shows it.

## What it shows

- **The sound:** the outline is the loudest channel's peak and the brighter core its average level. The height is on a decibel scale down to -48 dB, so quiet speech still shows next to a loud clap.
- **On top:** the In/Out range (or the fixed-length clip box), the [scene cuts](Clip-Extractor-Scene-Cuts) as amber lines, the playhead, and a ruler of seconds along the bottom.
- **At the ends of the video** the window stops and the playhead moves instead of the sound.
- The zoom is remembered between runs.

## Reading the sound

- The sound is read in the background when a video opens. You can keep working meanwhile; the strip says "Reading the sound… 42 %". On a fast PC a two-hour file takes about 10 to 15 seconds.
- The result is kept per user in `%LOCALAPPDATA%\SimpleCut\waveforms`, beside the clip lists (a few MB for two hours of sound). The waveform shows at once the next time you open the video, unless the file has changed since. Results for videos that have been gone for 90 days are removed.
- With the strip hidden, nothing is read, unless you press **Read the sound** in [Fill with clips](Clip-Extractor-Clip-List#skip-black-and-silent-parts). Hiding it while it reads stops the read, but not one that the Fill dialog asked for.
- **Skip silent parts** in Fill with clips uses the same result.

## Limits

- The first audio track is drawn. A video with several tracks may play a different one if that one is marked as the default.
- A video without sound says "No sound in this video" on the strip. If the sound can't be read, the strip says "The sound could not be read" and the reason; the rest of the app is not affected.
- At the closest zoom each step of the drawing is 5 ms, so it looks stepped.

## See also

- [Playback and Marks](Clip-Extractor-Playback-and-Marks)
- [Scene Cuts](Clip-Extractor-Scene-Cuts)
- [Keyboard Shortcuts](Clip-Extractor-Keyboard-Shortcuts)
