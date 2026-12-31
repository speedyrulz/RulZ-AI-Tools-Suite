# RulZ Render for Android

Called RulZ Studio for Android up to version 0.1.3.

Start pictures and clips in [RulZ Render](../rulz-studio) from your Android phone, watch the queue, look through the
Gallery, and get a notification when a batch is done. The models, the cards and your files stay on the computer; the
phone is the remote control.

The phone reaches the computer over [Tailscale](https://tailscale.com), so it works from anywhere without opening
anything to the internet. It needs Android 7.0 or later.

The message contract is `apps/rulz-studio/src/shared/phone.ts`.

## Getting started

1. Install Tailscale on the computer and on the phone, and sign in to the same account on both.
2. On the computer, update RulZ Render to **0.7.0** or later, open **Settings**, and under **Phone access** turn on
   **Let my phone connect**. The first time, Windows may ask whether RulZ Render may use your networks: allow it.
3. Install this app on the phone: scan the **Phone app** QR code on RulZ Render's page in the RulZ AI Tools Suite
   launcher, or download the APK (`RulZ-Render-<version>.apk`; `RulZ-Studio-<version>.apk` up to 0.1.3) from the suite's
   [Releases](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases) page and open it (allow installing from that
   source). Or build it yourself, see *Building* below.
4. Scan the QR code from RulZ Render's Settings with the phone's camera and tap the link, or tap **Add computer**, then
   **No camera? Type it in instead**, and paste the pairing link or type the address, port (7422) and pairing code shown
   next to the QR code.

**RulZ Render has to be running on the computer.** With phone access on, closing its window leaves it in the tray, still
answering the phone; quit it from the tray to stop it. The ComfyUI servers you start from RulZ ComfyUI Launcher have to
be up for pictures to be made.

The app remembers the computer and reconnects by itself, also after the phone sleeps or switches networks (more slowly
while the app is in the background, to save battery). After a wrong pairing code it doesn't try again by itself, since
every try counts towards the computer's limit; **Try again** on the banner does. The app's data (the computer's address
and pairing code, and the last forms) is kept in the app's private storage and left out of Android backups.

## What you can do

- **Create**: pick a recipe, variant and the model for each slot, add LoRAs (strength, trigger words on or off), write
  the prompt (and the negative prompt where the recipe has one), pick the size, and set steps, guidance, sampler,
  scheduler and shift under **More settings**.

  Seed: **Random**, **Fixed** or **Counting up**; typing a seed while on Random switches to Fixed. Batch of 1 to 64, on
  one card or **Both**. The app checks the recipe against the servers and lists the models that are missing before you
  start. **Start** is the one red button.
- **Video**: the same for the MiniMax H3 video recipes. A clip can start from text, or from a start frame: a picture
  from the Gallery, or a photo from the phone (it is scaled on the phone to the recipe's largest size, never above 2048
  pixels, saved as PNG and sent to the computer in pieces).
- **Queue**: the live job list with progress, why a job waits, and errors. Cancel one job or a whole batch; it asks first
  for a whole batch and for a job that has started. Jobs started on the computer show here too, and you can cancel them
  from the phone.
- **Gallery**: a grid with endless scrolling. Filter by words in the prompt, pictures or videos, a minimum rating; sort
  newest, oldest or best rated. Open a picture for its settings and rating stars, **Share** (the original is
  downloaded to the phone's cache, then the Android share sheet opens), **Use these settings** (fills Create or
  Video; **Undo** brings your own form back), and **Use as video start**. A clip is downloaded with a progress bar, then played in the app.
- **Notifications**: "Batch finished: 6 pictures" or "2 of 6 failed", once per batch, whether it was started on the
  phone or the computer. A batch that finishes while the app is open on screen and connected is not announced (you
  see it finish); batches that finished while the phone was asleep, offline or the app was closed are announced when
  the app connects again, also when it is on screen. **Stay connected in the background** in Settings keeps the
  connection alive with a small ongoing notification.

The phone keeps its own last Create and Video forms, one pair per computer. It never changes the computer's settings.

## What it cannot do

- No **Edit** page (image to image, inpainting, upscaling) and no **Test** page (LoRA tests): those stay on the
  computer. LoRA test jobs started on the computer do show in the Queue, but give no notification.
- It cannot delete pictures, change the library or the computer's settings, or install models.
- It cannot start a server. If none is running, **Start** says so.
- Use these settings on a clip made from a start frame keeps the frame only by its reference, so its preview isn't shown.

## Security

- The computer listens only on its Tailscale address (100.x.y.z), never on your home network or the internet. Tailscale
  encrypts the connection (WireGuard), and only devices in your tailnet can reach it.
- Every connection must start with the pairing code. After several wrong codes from one device, the computer stops
  listening to it for a while. **Make a new code** on the computer disconnects every phone using the old one.
- The computer answers only the requests listed in the contract; the rest of RulZ Render is not reachable from the phone.
- The pairing code is kept in the app's private storage on the phone.

## How it works

With phone access on, the computer serves a list of typed requests and events over a WebSocket at
`ws://<tailscale-ip>:7422/rulz-studio`. This app sends them (`src/lib/remote.ts`). The messages:

```
phone → computer   { t: 'hello', token, device, protocol }       first, within a few seconds
                   { t: 'invoke', id, channel, args }
computer → phone   { t: 'welcome', protocol, version, name }  |  { t: 'denied', reason }
                   { t: 'result', id, ok, value | error }
                   { t: 'event', channel, payload }
```

`src/shared/` holds byte-for-byte copies of `phone.ts`, `types.ts` and `video.ts` from `apps/rulz-studio/src/shared`
(`npm run sync-shared` copies them; a test fails when they differ). The logic that matters is in `src/lib/` as plain
functions with tests: building the batch request from a form (`forms.ts`, checked against RulZ Render's own
`parseBatchRequest`), downloads and uploads in pieces (`transfer.ts`), and the batch-finished notifications
(`batchAlerts.ts`).

The app is React, Tailwind and zustand in a [Capacitor](https://capacitorjs.com) shell, like RulZ Writer for Android.

## Building

Needs Node.js 22+, Java 21 and the Android SDK (platform 36 and build-tools; Android Studio installs them).

```
npm install
npm run android:apk        # builds the web part, syncs it into android/, and runs Gradle
```

The APK is `android/app/build/outputs/apk/debug/app-debug.apk`. Copy it to the phone and open it (allow installing from
that source), or with the phone plugged in and USB debugging on: `adb install -r <path to the apk>`.

Set `ANDROID_HOME` to the SDK folder, or create `android/local.properties` with
`sdk.dir=C:\\Users\\you\\AppData\\Local\\Android\\Sdk`. To work on it in Android Studio: `npx cap open android`.

## Releasing

Bump `version` in `package.json` and `package-lock.json` (both places) and `versionName` (and `versionCode`, by one)
in `android/app/build.gradle`; they must agree. Pushing the tag `studio-android-v<version>` makes the suite's Apps
workflow build the APK and publish it as `RulZ-Render-<version>.apk` on a release (`RulZ-Studio-<version>.apk` up to 0.1.3).

## Development

```
npm run dev          # the app in a desktop browser at http://127.0.0.1:5199
npm test             # unit tests (pairing links, the connection, requests, transfers, notifications)
npm run typecheck
```

In a browser, saved computers go to `localStorage`, and a pairing link can be given as `?pair=<link>`.

Not tested on a real phone or against a running RulZ Render yet.
