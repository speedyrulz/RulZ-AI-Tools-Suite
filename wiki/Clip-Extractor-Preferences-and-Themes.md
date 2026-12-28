# Preferences and Themes

Open **Settings > Preferences...** (**Ctrl+,**). Click **OK** to save and apply everything straight away.

## The tabs

### Export
What the Export dialog (Ctrl+E) opens with: codec, CQ, preset, audio handling and frame rate. Also whether it **pre-selects Lossless** when your marks allow it.

### Quick export
By default Quick export uses the same settings as Export. Untick **Use the same settings as Export** to give it its own codec, CQ, preset, audio and frame rate.

**Cut losslessly instead of re-encoding when the clip allows it** makes Quick export stream-copy when the selection is on keyframes and no crop, flip, colour match or distortion repair is active. Otherwise it still re-encodes.

### Crop & clip
- The **aspect ratio** the crop box starts locked to.
- The default **fixed clip length**, in seconds or frames, and which unit is the one exported exactly. See [Fixed-Length Clips](Clip-Extractor-Fixed-Length-Clips).

### Output
Save files **next to the source video**, or into a **folder you choose**. This applies to exports and to frame PNGs.

The **Settings** menu has shortcuts for the same choice: **Output folder: …** picks a folder, **Save next to source video** goes back to the default, and **Open output folder** opens the current one in Explorer.

### Appearance
Dark or Light.

## Keep crop and length for the next video

**Settings > Keep crop and length for the next video** is a switch in the menu, not in the Preferences window. It is off by default. When it is on, the next video you open gets your crop box, "Scale to" size and Fixed length, but not rotation, flip, colour match or distortion repair. See [Crop, Rotate and Flip](Clip-Extractor-Crop-Rotate-and-Flip#keep-the-crop-for-the-next-video).

## Built-in defaults

**Restore built-in defaults** resets the Export, Quick export and Crop & clip tabs to:

| Setting | Value |
| --- | --- |
| Codec | H.264 (NVENC) |
| Quality (CQ) | 18 |
| Preset | p5 |
| Audio | Copy when possible |
| Frame rate | 24 |
| Pre-select Lossless (Export dialog) | On |
| Quick export | Same as Export |
| Quick export cuts losslessly | Off |
| Crop aspect | Free |
| Fixed length | 2.00 s |

It leaves your output folder and theme alone.

## Other things the app remembers

These are not in the Preferences window. They are kept between runs in the same place as the preferences (see [Where settings are stored](#where-settings-are-stored)):

- The mute button and the volume.
- Whether [Loop](Clip-Extractor-Playback-and-Marks#loop) is on.
- Whether **Settings > Keep crop and length for the next video** is on.
- Whether the [sound waveform](Clip-Extractor-Sound-Waveform) is shown, and its zoom.
- The [scene-cut](Clip-Extractor-Scene-Cuts) sensitivity (**Scenes > Sensitivity**).
- The last reference photo used for [colour matching](Clip-Extractor-Colour-Matching).
- The last file you exported, for **Open last export**.
- The folder, name prefix and trigger text of [Export as dataset](Clip-Extractor-Exporting#training-dataset).
- In the [Distortion Repair](Clip-Extractor-Distortion-Repair) window: the adjustments you saved last (**Use last saved**), the folder you last saved or loaded a file from, the colours of the drawing tools, whether **Automatic preview** is ticked, and the crop tool's **Show grid** and **Mask opacity**.

## Themes

<img src="https://raw.githubusercontent.com/speedyrulz/RulZ-AI-Tools-Suite/main/apps/rulz-simple-video-clip-extractor/docs/screenshots/main-light.png" alt="Light theme" width="520">

The app has a **Dark** look (black and red, the default) and a **Light** look (white and red).

- **Settings > Light mode** switches instantly and is remembered.
- The same switch is in Preferences > Appearance.
- On the very first launch the app asks once ("Choose your look"). Closing that window without choosing keeps Dark.

## Where settings are stored

Preferences are stored per user in the Windows registry under:

```
HKEY_CURRENT_USER\Software\SimpleCut
```

(The app was originally called SimpleCut, so the key keeps that name.) Clip lists, keyframes, scene cuts and waveforms are kept in the folder `%LOCALAPPDATA%\SimpleCut`.

To reset, close the app first, then:

- Delete the registry key to reset the settings and get the first-launch prompt again.
- To also remove the stored clip lists, scene cuts and waveforms, delete that folder.

Your videos and exported clips are not touched.

To try the app with a fresh profile **without touching your real settings**, set the environment variable `SIMPLECUT_SETTINGS_INI` to the path of an `.ini` file. That file is used instead of the registry, and clip lists, scene cuts and waveforms are then kept beside it too.
