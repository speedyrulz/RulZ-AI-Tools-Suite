# RulZ Render for Android

Called RulZ Studio for Android up to version 0.1.3.

**RulZ Render for Android** lets you use [RulZ Render](RulZ-Render) from your phone: start picture and video renders, watch and cancel the queue, browse the gallery, and get a notification when a batch finishes. The models, the ComfyUI servers and your files stay on the computer; the phone is the screen.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening anything to the internet.

## What you need

- An Android phone with Android 7.0 or later.
- RulZ Render **0.7.0** or later on the computer, running (with phone access on, its window can be in the tray).
- Tailscale on the computer and on the phone, signed in to the same account.

## Install the app

1. Open the RulZ AI Tools Suite launcher on the computer (1.38.0 or later). On the home page press **Render for Android**, or open the RulZ Render page: its **Phone app** card shows the QR code.
2. Scan the code with the phone's camera and open the link. It downloads the APK.
3. Open the APK to install it. Android asks you to allow installing apps from that source the first time.

The APKs are also on the suite's [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page as `RulZ-Render-<version>.apk`, in releases tagged `studio-android-v<version>`. The app doesn't update itself; install the newest APK the same way.

## Pair with the computer

1. In RulZ Render open **Settings → Phone access** and turn on **Let my phone connect**. The first time, Windows may ask whether RulZ Render may use your networks: allow it.
2. Settings shows a QR code with the computer's Tailscale address, the port (7422 by default) and a pairing code.
3. Scan the QR code with the phone's camera and tap the link. The app opens, saves the computer and connects.

No camera? In the app tap **Add computer** and type the address, port and pairing code, or paste the pairing link.

The computer listens only on its Tailscale address, and every phone must show the pairing code. After 10 wrong codes from one address the computer stops listening to it for 10 minutes. **New pairing code** in Settings cuts off every paired phone at once; **Disconnect** cuts off one. The app keeps the computer's address and code in its private storage, left out of Android backups.

While phone access is on, closing RulZ Render's window hides it in the tray, so the phone can still reach it; **Quit** in the tray menu ends it. With phone access off, closing the window quits as before.

## What you can do

- **Create**: pick a recipe, models and LoRAs, write the prompt, and start a batch (count, seeds, size, the server to use or Auto). Your last settings are kept per computer.
- **Video**: start a video clip, with a start picture from the gallery or from the phone.
- **Queue**: running and waiting jobs with their progress; cancel a job or a whole batch (it asks first for a whole batch and for a job that has started).
- **Gallery**: thumbnails, a full-screen preview, rating, the picture's settings, **Use these settings** (**Undo** brings your own form back), **Use as video start**, and share or save the file (pictures and video clips). A clip that was extended on the computer plays here, but its settings cannot be used on the phone.
- **Notifications**: "Batch finished" when a batch you started from any device ends, also for batches that finished while the phone was asleep or the app was closed (announced when it connects again).
- **Several computers**: add more than one computer running RulZ Render and switch between them.

## Good to know

- Files are sent in pieces of 2 MiB; a large video takes a while on a slow connection.
- A photo from the phone used as a video start is scaled down on the phone and sent as PNG.
- The phone never sees file paths on the computer, or the addresses of ComfyUI servers you added by hand.
- Settings, servers and recipes are changed on the computer.

## Status

| Version | Highlights |
| --- | --- |
| **0.1.13** (2027-01-01) | A clip that was upscaled on the computer shows its new size. |
| **0.1.12** (2026-12-30) | Headings and labels are in normal letters instead of capitals. |
| **0.1.11** (2026-12-30) | When you cancel a job or a batch with a keyboard, the focus goes on to the next job or to the heading of the batch instead of being lost. Not tried on a real phone. |
| **0.1.10** (2026-12-30) | Fixes from an audit of the screens. The notice that the app is reconnecting no longer covers the Start button. **Use these settings** offers **Undo**, so a prompt you typed is not lost. Cancelling a job that has started asks first. Details show model names instead of internal ids, and a waiting job says why only once. Easier to read in the light theme, and clearer for screen readers and keyboards. Not tried on a real phone. |
| **0.1.9** (2026-12-28) | Fixes from an audit. Sending or fetching a file on weak mobile data is no longer cut off. After a fast scroll the pictures you look at load first, and the gallery stays where it was after a reconnect. Without a connection the phone no longer retries many times a second, and new models appear without a restart. |

<details>
<summary>Versions 0.1.0 to 0.1.8</summary>

| Version | Highlights |
| --- | --- |
| **0.1.8** (2026-12-27) | Fixes from an audit of the screens: **Forget this computer** in Settings asks first and says that the Create and Video settings saved on the phone are deleted too, a line says that a tap turns a trigger word off or on, and warnings are easier to read in the light theme. |
| **0.1.4** (2026-12-20) | New name, nothing else changes. It installs over the old app and stays paired. |
| **0.1.3** (2026-12-16) | Kept in step with RulZ Render 0.13.0. A rented card is neither shown nor usable on the phone. |
| **0.1.2** (2026-12-16) | Kept in step with RulZ Render 0.12.0. Pictures made with a ComfyUI workflow show without their prompt or settings. |
| **0.1.1** (2026-12-16) | Kept in step with RulZ Render 0.11.0. Nothing changes in how the app works. |
| **0.1.0** (2026-12-13) | First release: Create, Video, Queue and Gallery, several computers, batch-finished notifications. Not yet tried on a real phone. |

</details>
