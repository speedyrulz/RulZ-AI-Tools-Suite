# RulZ ComfyUI Android Remote

A native Android app for running your own ComfyUI from your phone over Tailscale. It lists the workflows saved on your
server and turns each one into a phone-friendly run screen, with no setup per workflow. While a job runs it shows the
live sampling preview and progress, then the results.

## Recent versions

- **0.1.7**: **Cancel** in the progress notification asks before it stops a running job: it opens the app and shows the
  question. A waiting job is still cancelled at once. Screen readers say *Video*, *Sound*, *Failed* or *No picture* for
  results without a picture, and videos and failed jobs have an icon.
- **0.1.6**: fixes from a second audit of the screens. **Reuse settings** and **Reset all values to the server's** can be
  taken back with **Undo**. **Cancel** on a running job asks first, and a cancel that fails says so. **Reset layout** and
  clearing a list of several images ask first. Errors on the run screen are scrolled into view, and an empty list says why
  it is empty. More buttons, sliders, switches and fields have names for screen readers.
- **0.1.5**: fixes from an audit. After a short loss of Wi-Fi the app notices the silence and reconnects. A run is sent
  once, also when the connection breaks as you tap **Run**, and **Run** x32 keeps every run. A seed from a separate
  Primitive node shows and changes after each run. What you type while a run is being sent stays. Turning the phone keeps
  the full-screen picture or prompt open.

<details>
<summary>Versions 0.1.0 to 0.1.4</summary>

- **0.1.4**: fixes from an audit of the screens. A number that cannot be used shows why, and which value runs use until
  then. The queue says when there is no connection instead of "Nothing running or waiting". The Server screen says when
  Android blocks the app's notifications. A tap on a value's name opens its options, and more buttons and fields have
  names for screen readers.
- **0.1.3**: speed fixes from an audit. Opening another workflow with the same kinds of nodes, and **Reuse settings**,
  wait about 0.1 s instead of 0.7 s; new models and files show a moment later by themselves. A result picture is
  downloaded once instead of up to three times. (Measured with a simulated server.) Not yet tried on a phone.
- **0.1.0**: first release in the suite (`RulZ-ComfyUI-Remote-0.1.0.apk`). The QR code is on RulZ ComfyUI Launcher's
  page and behind the **ComfyUI Remote for Android** button on the launcher's home page (launcher 1.38.0).

</details>

## Get the app

1. Make sure Tailscale runs on the PC with ComfyUI and on the phone.
2. In the launcher, press **ComfyUI Remote for Android** on the home page (or open RulZ ComfyUI Launcher's page) and
   scan the QR code with the phone. It downloads the APK from the newest `comfyui-android-remote-v<version>` release.
3. Open the APK on the phone to install it (allow installing from your browser when Android asks). A newer APK
   installs over the copy you have.

## What it does

- **Run**: pick a workflow from the server's library, change its values and run it once or several times. Each
  workflow opens with its inputs, prompts, sampler settings and switches; models and other values are folded away.
  Seeds, sizes, models and input images get their own controls, pictures and videos can be uploaded from the phone,
  nodes can be switched on and off, and a long press pins, hides, renames or moves any value. The phone remembers
  its values per workflow.
- **Queue**: shows and cancels jobs from every client. **Cancel** on a running job asks first. **Reuse settings** and
  **Reset all values to the server's** can be taken back with **Undo**, until you change a value.
- **Gallery**: finished jobs from every client, a full-screen viewer (zoom, video and audio player, before/after
  slider), save to the phone, share, and **Reuse settings**, which loads a past job's values into its run screen.
- **In the background**: a run started on the phone is followed with the screen off; a notification shows its
  progress and another announces the result. **Cancel** in the progress notification removes a waiting job at once;
  for a running one it opens the app and asks first. After a disconnect the app asks the server what happened meanwhile.
- Several servers can be saved, pictures shared from other apps become a workflow's input, and the server's memory
  can be freed from the phone.

The run screen, gallery and background parts are built but still waiting for a check on a real phone.

[README (full reference)](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/blob/main/apps/rulz-comfyui-android-remote/README.md#readme)
