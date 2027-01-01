# RulZ ComfyUI Android Remote

Native Android client for a remote ComfyUI over Tailscale: it lists the workflows saved on your server, turns each
one into a phone-friendly run screen with no per-workflow setup, and shows the live sampling preview, progress and
results. See [PLAN.md](PLAN.md) for the design.

Part of the [RulZ AI Tools Suite](https://github.com/speedyrulz/RulZ-AI-Tools-Suite). Guide:
[the wiki](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/ComfyUI-Android-Remote).

## Get the app

Open *RulZ ComfyUI Launcher* in the suite's launcher (or press **ComfyUI Remote for Android** on its home page) and scan
the QR code with your phone. It downloads `RulZ-ComfyUI-Remote-<version>.apk` from the newest
`comfyui-android-remote-v<version>` release on the suite's
[Releases page](https://github.com/speedyrulz/RulZ-AI-Tools-Suite/releases); open it on the phone to install (allow
installing from your browser when Android asks). A newer APK installs over the copy you have.

## Current state

- **Phase 0, done** — connection spike. The app connects to a server, shows system stats and the
  number of saved workflows, keeps the WebSocket open, logs every event, renders sampling preview
  frames for jobs it queued, and can queue a tiny model-free test job.
- **Phase 1, done** — the workflow converter in `comfy-core`. It turns a saved workflow into the
  prompt the server runs, and is checked against the real frontend's output.
- **Phase 2, done** — the run loop. Pick a workflow from the server's library, change its values,
  run it (or several runs), and watch the live sampling preview, progress and results. Seeds move
  on after each run as on the desktop, and the phone remembers its values per workflow. A queue
  screen shows and cancels jobs from every client. Cancel in the app asks first when the job is running.
- **Phase 3, built, device check pending** — the generated run screen. Each workflow opens with
  its inputs, prompts, sampler settings and switches; models and everything else are folded away.
  Seeds, sizes, models and input images get their own controls, images and videos can be uploaded
  from the phone, nodes can be switched on and off, and long-press pins, hides, renames or moves
  any value.
- **Phase 4, built, device check pending** — queue and gallery. A gallery of finished jobs from
  every client, a screen per job with everything it produced, a full-screen viewer (image zoom,
  video and audio player, before/after slider, text), save to the phone, share, and "Reuse
  settings", which loads a past job's values into its workflow's run screen. Video workflows that
  contain KJNodes' "Model Preview Override" node show a looping animated preview while sampling.
- **Phase 5, built, device check pending** — background and polish. A run started on the phone is followed with the
  screen off: a notification shows its progress and live preview, and another one announces the result.
  - After any disconnect the app asks the server what happened meanwhile. A value the server refuses is marked on the
    run screen with the server's message.
  - Several servers can be saved and switched between, images shared from other apps become a workflow's input, and the
    server's memory can be freed from the phone.

## Layout

| Module | What | Android? |
| --- | --- | --- |
| `comfy-core` | Pure logic: server address parsing, workflow parsing, graph → prompt conversion, run form, value editing, after-run changes, run screen layout rules, reusing a past run's values, placing server errors on values | No, plain JVM |
| `comfy-client` | OkHttp REST client, WebSocket as a Flow, binary preview frame decoder, job progress from socket events, job list and job details, KJ animated preview events | No, plain JVM |
| `app` | Compose UI: server, library, run, queue, gallery and job screens, result viewer; phone values and layout preferences per workflow; uploads; save and share; foreground service and notifications; saved servers; share target | Yes |

## Build

Requirements: JDK 17+ (`JAVA_HOME`), Android SDK with platform 36 (`local.properties` → `sdk.dir`).

```bash
./gradlew test
```

On Windows, if the app's unit tests fail to start with "Could not find or load main class", the
`PATH` contains a stray `"`; the Android test runner copies `PATH` into the test JVM's command line.
Remove the quote from `PATH`, or run once with it stripped:

```bash
PATH="$(printf '%s' "$PATH" | tr -d '"')" ./gradlew test
```

```bash
./gradlew :app:assembleDebug
```

The APK lands in `app/build/outputs/apk/debug/app-debug.apk` (~30 MB, unshrunk).

For a small sideloadable build (~2.6 MB, R8-shrunk, signed with the local debug key):

```bash
./gradlew :app:assembleRelease
```

After changing layout rules, review the snapshot diffs in `fixtures/*/layouts/` and accept them:

```bash
./gradlew :comfy-core:test -Playout.update=true
```

Live read-only smoke test against a running server (lists workflows, opens, converts and lays out
every one the way the phone does, pages the finished jobs and opens one, opens the socket, never
queues or uploads):

```bash
COMFY_URL=http://127.0.0.1:8188 ./gradlew :comfy-client:test
```

## Workflow converter

```kotlin
val workflow = Workflow.parse(savedWorkflowJson)                  // GET /userdata/workflows%2F<name>.json
val definitions = NodeDefinitions.parse(objectInfoJson)           // GET /object_info/<class>, for workflow.nodeTypes()
when (val result = PromptBuilder(definitions).build(workflow)) {
    is ConversionResult.Success -> JsonText.write(result.prompt)  // the "prompt" of POST /prompt
    is ConversionResult.Refused -> result.problems                // which node, and why
}
```

`PromptBuilder` follows frontend 1.58.5: it flattens subgraphs, passes links through bypassed nodes
and reroutes, drops links from muted nodes, and applies the text changes the desktop makes when it
queues (dynamic prompts, `%date:...%` in file name prefixes). When a workflow contains something it
has no verified rule for, it refuses and names the node instead of guessing.

The tests compare it with recordings of the real frontend. [fixtures/README.md](fixtures/README.md)
explains the two sets (a committed synthetic one, and a private one made from your own server) and
how to regenerate them after a frontend update.

## Install a build of your own on a phone

1. Enable Developer options and USB debugging (or Wireless debugging) on the phone.
2. `adb install -r app/build/outputs/apk/debug/app-debug.apk`
3. Make sure the Tailscale app is connected on the phone.
4. Enter the server's tailnet address, for example `your-pc.your-tailnet.ts.net` (https is assumed).
   An IP address such as `100.x.y.z:8188`, or an address starting with `http://`, connects over plain http.

## Server side

Nothing to install. ComfyUI can stay bound to `127.0.0.1`; expose it to the tailnet only with:

```bash
tailscale serve --bg 8188
```
