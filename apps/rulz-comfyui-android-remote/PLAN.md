# RulZ ComfyUI Android Remote — Plan

Status (2026-11-12):

- Phase 0 complete and verified on the phone over Tailscale: stats, workflow list, live socket,
  queued test job with full event sequence and `preview=webp` thumbnail.
- Phase 1 complete: the converter in `:comfy-core` produces the same prompt as frontend 1.58.5 for
  all 12 workflows now saved on the server, for 10 distinct jobs taken from the server's history,
  and for 8 hand-written workflows that cover rules the library does not exercise. Section 7.1
  describes it as built.
- Phase 2 complete and verified on the phone: library, run screen, queue, live preview, progress
  and results (section 7.3). Real runs work end to end with a preview frame per sampler step.
- Phase 3 built, not yet checked on the phone: the generated run screen with specialised controls,
  bypass switches, uploads from the phone, and pin, hide, rename and move (section 7.2 "As built").
  All 12 saved workflows open with a primary screen of 5 to 25 rows (read-only live test).
- Phase 4 built, not yet checked on the phone: gallery, job screen, result viewer, save and share,
  reuse settings, animated KJ preview (section 7.4). The jobs API paging and "reuse settings" on a
  real finished job are covered by the read-only live test; playback, saving, sharing and the
  animated preview have only been compiled, not run.
- Phase 5 built, not yet checked on the phone: foreground service and notifications, reconcile on
  reconnect, server errors on the value they are about, saved servers, share-to-app, free memory
  (section 10 "As built"). None of it can be exercised from the JVM tests beyond the pure parts
  (error placement, lost-job handling, the saved server list, the `/free` request).

Toolchain as built: AGP 9.5.1, Gradle 9.9.1, Kotlin 2.4.21, Compose BOM 2026.09.00, OkHttp 5.5.1.
compileSdk 37.2 (required by current AndroidX and OkHttp), targetSdk 36, minSdk 29.

## 1. Goal

A native Android app that connects to a remote ComfyUI over Tailscale, lists the workflows already
saved on that server, and turns each one into a phone-friendly run screen **with no per-workflow
setup**: change settings, run, watch live previews and progress, browse results.

Hard requirement: while a job samples, the phone shows the same live preview frames (image, and
video where the server produces them) that the desktop ComfyUI shows, step by step. Section 8
specifies this.

Non-goals:

- Not a node-graph editor. Wiring, adding and deleting nodes stay on the desktop.
- No dependency on ComfyUI App Mode or Nodes 2.0. (App Mode data is read as an optional hint when a
  workflow happens to have it; nothing requires it.)
- No required server-side install. The app talks to the stock ComfyUI HTTP and WebSocket API.

## 2. Facts verified against the real server

Everything in this section was read from the running instance (ComfyUI 0.45.0, frontend 1.58.5,
running in WSL2) and its source, not assumed. The counts are from when the plan was written; the
library has since changed to 12 workflows, 11 with subgraphs and 40 bypassed nodes.

| Area | Finding | Consequence |
| --- | --- | --- |
| Reachability | ComfyUI listens on `127.0.0.1:8188` only (no `--listen`). `tailscale serve` on the Windows host already proxies a tailnet-only `https://<machine>.<tailnet>.ts.net` to it. | No server change needed. The app uses HTTPS and WSS with a valid certificate for this server. Plain http is also allowed (`usesCleartextTraffic`) for a server given as an IP address or as `http://`; the server card says when the connection is not encrypted by the app. |
| Workflow storage | `GET /userdata?dir=workflows&recurse=true&split=false&full_info=true` lists files (path, size, modified). `GET /userdata/workflows%2F<name>.json` returns the file. | The library screen is two cheap calls. |
| Workflow format | Graph format, schema 0.4. Every node has both positional `widgets_values` and name-keyed `widgets_values_named` (written by the core frontend). | Widget values map to API input names by name. The positional guessing that makes most third-party converters fragile is only a fallback for old files. |
| Subgraphs | 12 of 16 saved workflows use subgraphs (`definitions.subgraphs`, instance node `type` = subgraph UUID, promoted widgets appear as instance inputs with `widget: {name}`). Server-side ids are flattened as `7:1`, `7:2`. | Subgraph flattening is core, not optional. Promoted widgets are a ready-made "simple vs advanced" split. |
| Bypass | 49 bypassed nodes (`mode: 4`) across the library, 0 muted. | Bypass pass-through must be exact, and bypass is a first-class toggle in the UI. |
| Frontend-only nodes | Only `MarkdownNote` (2) and `Reroute` (1) across all 16 workflows. | The set of "virtual" nodes to special-case is tiny for this library. |
| Node definitions | `/object_info` is 6.0 MB for 2,379 node classes. `/object_info/<class>` returns one class. Input options carry `control_after_generate`, `multiline`, `image_upload`, `advanced`, `min/max/step`. | Fetch per class and cache; never download the full 6 MB on mobile data. The option flags drive control selection. |
| Queue and history size | `/queue` returned 1.8 MB (it embeds full prompts). `/api/jobs` returns compact rows including `workflow_id`. | Use the jobs API for queue and history lists. `workflow_id` links results back to a workflow (auto thumbnails, "last run"). |
| Live previews | One JPEG per sampler step (max 512 px, `--preview-size`) as a binary WebSocket frame. The client announces `supports_preview_metadata` to receive frames tagged with node and prompt ids. `extra_data.preview_method` in `POST /prompt` sets the method per job (`none`, `auto`, `latent2rgb`, `taesd`). The desktop frontend is set to `latent2rgb`. No TAESD decoders are installed in `models/vae_approx`. | Previews work even though the server is started without `--preview-method`. The phone can request exactly what the desktop requests. |
| Video previews | Stock ComfyUI previews only the first frame of a video latent, as a still that updates each step. Animated previews exist only through KJNodes' "Model Preview Override" node (installed; used by 0 of 16 workflows), which sends a `kj_preview_override` event with a base64 MP4, animated WebP or JPEG. | Still-frame video preview comes for free. Animated video preview needs explicit support for that event (section 8). |
| Event addressing | Execution events and previews are sent only to the `client_id` that queued the running job. `status` is broadcast. | The app keeps one persistent client id per install and reconnects with it. Jobs queued from the desktop show in the queue list but have no live preview on the phone. |
| Results | `executed` events and history carry `{images:[{filename, subfolder, type}]}`, `{text:[...]}` (PreviewAny), `{a_images, b_images}` (rgthree Image Comparer). | The result viewer needs image, video, text and before/after modes. |
| Test oracle | Every `/history` entry holds both the API prompt that ran and the graph-format workflow it came from. | Free golden test pairs for the converter. |
| App Mode data | Stored in the workflow as `extra.linearData = {inputs: [[nodeId, widgetName, {height?}]], outputs: [nodeId]}` and `extra.linearMode`. None of the 16 workflows has it. | Read it as a pin list when present. Never depend on it. |
| Input files | One image-input combo lists 1,064 files. | Media pickers need search, recents and lazy thumbnails, not a plain dropdown. |
| Dev machine | Android SDK exists under `%LOCALAPPDATA%\Android\Sdk`. `java` and `adb` are not on PATH. Node.js 24 is installed. | Phase 0 starts with toolchain setup. |

## 3. Prior art (worth 30 minutes before building)

- **comfyui-mobile-frontend** (MIT, custom node serving a React web UI at `/mobile`). Its README says it
  runs any workflow unmodified as a list-based editor. Closest in spirit; it is a web page, not an
  app, and presents the whole graph as a list rather than a curated run screen. Useful reference for
  conversion edge cases.
- **ComfyChair** (GPL-3.0, native Android, F-Droid). Can pick server workflows and expose node values
  as options; organised around fixed Image and Video tabs.
- **Comfy Portal** (React Native), **NodeUI** (closed source, Play Store).

None of these were tested here; the descriptions come from their own pages. The differentiator for
this project is the automatic, curated run screen (section 7) plus native background behaviour.

## 4. Key decisions

| # | Decision | Why |
| --- | --- | --- |
| D1 | Native Kotlin with Jetpack Compose (Material 3). | Foreground service, progress notifications, share target, photo picker, MediaStore saving and video playback are all first-class. A web wrapper gives up most of that. |
| D2 | Stock ComfyUI API only. An optional companion custom node is a later, separate decision. | Works against any ComfyUI, including this one, today. |
| D3 | Convert graph format to API format natively in Kotlin, verified by golden tests against the real frontend's output. | Instant, offline-testable on the JVM, no hidden browser. The verified facts above (named widget values, few virtual nodes) make it tractable. |
| D4 | If a workflow contains something the converter does not understand, refuse to run it and say exactly what (node type, id). Never guess. | A silently wrong prompt wastes GPU time and trust. |
| D5 | Tailscale through the official Tailscale Android app. The app only needs a hostname. | Embedding Tailscale (tsnet) adds a Go toolchain and an auth flow for no user-visible gain. |
| D6 | Workflow files on the server are read-only to the app. Phone edits are stored on the phone as overrides on top of the server file. | The desktop file can never be damaged from the phone. Overrides survive desktop edits where the node id and input still exist. |
| D7 | The run screen is generated by rules, then adjustable in place (pin, hide, rename, reorder) by long-press. | Zero setup by default; one gesture to fix what the rules get wrong. This is the opposite order from App Mode's builder-first flow. |

Deferred fallback for D3: a hidden WebView that loads the real ComfyUI frontend and calls its own
`graphToPrompt()` gives exact fidelity for exotic custom-node JavaScript. It is heavy and coupled to
frontend internals, so it is only built if a real workflow needs it (Phase 6).

## 5. Architecture

```
┌──────────────────────────── :app (Android, Compose) ────────────────────────────┐
│  Screens: Servers · Library · Run · Live · Queue · Gallery · Settings           │
│  ViewModels (StateFlow)   RunService (foreground, keeps the socket alive)       │
│  Room: servers, overrides, layout prefs, job cache   DataStore: settings        │
└──────────────┬─────────────────────────────────────────────┬────────────────────┘
               │                                             │
┌──────────────▼───────────────┐              ┌──────────────▼───────────────────┐
│ :comfy-core (pure Kotlin/JVM)│              │ :comfy-client (Kotlin/JVM)       │
│  WorkflowParser              │              │  ComfyApi (OkHttp REST)          │
│  SubgraphFlattener           │              │  ComfySocket (OkHttp WebSocket)  │
│  PromptBuilder (graph → API) │              │   text events → sealed classes   │
│  LayoutEngine (graph → form) │              │   binary frames → preview bitmaps│
│  OverrideApplier             │              │  ObjectInfoCache (per class)     │
└──────────────────────────────┘              └──────────────────────────────────┘
```

- `:comfy-core` has no Android dependency, so the converter and layout rules run as plain JVM unit
  tests in seconds.
- Stack: Kotlin 2.x, Compose Material 3, Navigation Compose, coroutines and Flow, OkHttp (REST and
  WebSocket), kotlinx.serialization (`JsonElement`-based, since node inputs are dynamic), Coil 3,
  Media3 ExoPlayer, Room, DataStore. Manual dependency injection; the app is small.
- minSdk 29, target the current stable SDK.

### Run data flow

1. Library: list `userdata/workflows`, show cached cards immediately, refresh in background.
2. Open workflow: fetch the JSON if `modified` changed; fetch `/object_info/<class>` for each distinct
   class in it (parallel, cached, stale-while-revalidate so combo lists stay fresh).
3. `SubgraphFlattener` + `LayoutEngine` produce the form model. Stored overrides are applied.
4. Run: `OverrideApplier` patches a copy of the workflow, `PromptBuilder` emits the API prompt, then
   `POST /prompt` with:
   ```json
   {
     "client_id": "<persistent uuid>",
     "prompt_id": "<uuid generated on the phone>",
     "prompt": { "<id>": { "class_type": "...", "inputs": { }, "_meta": { "title": "..." } } },
     "extra_data": {
       "extra_pnginfo": { "workflow": { "...patched graph, so saved images reload correctly on desktop..." } },
       "preview_method": "auto"
     }
   }
   ```
5. A 400 response carries `node_errors` keyed by flattened node id and input name; these are shown
   inline on the matching control.
6. Live: socket events drive the progress view; results come from `executed` events and are
   confirmed against `/api/jobs/<id>`.

## 6. Protocol reference (as implemented by this server)

REST, all also available under `/api`:

| Purpose | Call |
| --- | --- |
| Health, VRAM, versions | `GET /system_stats`, `GET /features` |
| Workflows | `GET /userdata?dir=workflows&recurse=true&split=false&full_info=true`, `GET /userdata/{file}` |
| Node definitions | `GET /object_info/{class}` |
| Model lists | `GET /models`, `GET /models/{folder}` |
| Queue a job | `POST /prompt` (`prompt`, `client_id`, optional `prompt_id`, `front`, `extra_data`) |
| Queue and history | `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /history/{prompt_id}` |
| Cancel | `POST /api/jobs/{id}/cancel`, `POST /interrupt`, `POST /queue` (`delete`, `clear`) |
| Results and thumbnails | `GET /view?filename=&subfolder=&type=` (a `preview=webp;<quality>` parameter for thumbnails is to be confirmed in Phase 0) |
| Upload inputs | `POST /upload/image` (multipart; server limit 100 MB), `POST /upload/mask` |
| Free VRAM | `POST /free` |

WebSocket `wss://<host>/ws?clientId=<uuid>`:

- First client message: `{"type":"feature_flags","data":{"supports_preview_metadata":true}}`.
- Text events: `status`, `execution_start`, `execution_cached`, `executing`, `progress`,
  `progress_state` (per-node `value`, `max`, `state`, with `display_node_id` and `parent_node_id` for
  subgraph interiors), `executed`, `execution_success`, `execution_error`, `execution_interrupted`.
- Binary frames start with a big-endian `u32` event type:
  - `1` preview: `u32` format (1 JPEG, 2 PNG), then image bytes.
  - `4` preview with metadata: `u32` JSON length, JSON (`node_id`, `display_node_id`,
    `parent_node_id`, `real_node_id`, `prompt_id`, `image_type`), then image bytes.
  - `3` text: `u32` node-id length, node id, UTF-8 text.
- Events are not replayed after a disconnect. On every connect the app reconciles from the jobs API.
  Reconnecting with the same `clientId` makes the server resend the currently executing node.

## 7. The two hard parts

### 7.1 Graph format → API prompt (`PromptBuilder`) — as built in Phase 1

Code: `comfy-core/src/main/kotlin/dev/rulz/comfy/core/workflow/`. Entry points: `Workflow.parse`,
`NodeDefinitions.parse`, `PromptBuilder.build`, `JsonText.write`.

The rules below were read from the frontend 1.58.5 source (through its source maps) and then
confirmed against its real output.

1. **Parsing.** Root `nodes` and `links` (`[id, from, fromSlot, to, toSlot, type]`), and
   `definitions.subgraphs` (object-form links, input node id `-10`, output node id `-20`). Ids are
   handled as text, since some files use strings.
2. **Subgraphs.** Instances are flattened recursively; inner ids become `<instanceId>:<innerId>`.
   A link from the subgraph input node continues on the instance: to the outer link if there is one,
   otherwise to the value typed on the instance (`widgets_values_named` of the instance node).
   Instance inputs are matched by name, not position. Two frontend behaviours are kept on purpose:
   - A value typed on an instance is sent raw; dynamic-prompt processing is not applied to it.
   - A muted or bypassed instance at the top level is not opened, but an instance bypassed *inside*
     another subgraph still has its inner nodes sent.
3. **Frontend-only nodes.** `Note` and `MarkdownNote` are dropped, `Reroute` is followed to its
   source, and a legacy `PrimitiveNode` copies its value into the widgets it is wired to. Any other
   active node whose class is missing from `/object_info` stops the conversion with a named problem.
4. **Modes.** A muted node gives nothing, so inputs wired to it are left out. A bypassed node passes
   on one of its inputs: the one at the same position as the output if its type fits both the output
   and the consumer; else the first input of exactly the consumer's type; else the first compatible
   one. The chosen input may be unconnected, and then nothing is passed on. When nothing arrives at
   an input that has a widget, the widget's own value is sent.
5. **Widget values.** The saved `widgets_values_named` map decides which widgets exist. A value is
   sent when the server declares that input, including the children of a V3 dynamic combo
   (`mode.temperature`). `control_after_generate` and upload buttons are never sent. A widget the
   server does not declare is sent as saved with a non-blocking warning, because that is the
   frontend's default for extension widgets and nodes that accept arbitrary inputs depend on it.
   `KnownNodes.kt` lists the few widgets that are known to be display-only (three RulZ nodes) or to
   need clean-up (rgthree Image Comparer). Connected inputs are sent as `["<id>", slot]` and always
   win over the widget value. Links are taken from each node's own `inputs`, so V3 growing inputs
   (`images.image_1`) need no special handling.
6. **Text changed at queue time.** For STRING inputs with `dynamicPrompts`, `{a|b}` is resolved at
   random and `/* */` and `//` comments are removed (which also cuts URLs after `//`, as on the
   desktop). For save nodes, `%date:...%` and `%Node.widget%` in `filename_prefix` are filled in.
   Random choice and the clock are injectable for tests.
7. **Numbers.** Values are carried as JSON literals and written back untouched by `JsonText`, so a
   seed of 2^64 − 1 or a value the desktop wrote as `1e+21` reaches the server with the same digits.
8. **Old and embedded files.** A file without `widgets_values_named` is converted from positional
   values only when they match the class definition exactly; otherwise it is refused with advice to
   save it once on the desktop. The copy of a workflow embedded in images and history leaves out
   unconnected widget inputs; the converter rebuilds the full input list from the class definition,
   which matters for bypassed nodes.
9. **Refusals (D4).** Unknown node class, a link or slot that does not exist, a loop of links or
   subgraphs, nodes that capture from the desktop UI at queue time (3D viewport, webcam, audio
   recorder), and the old `proxyWidgets` form of exposed widgets. Each problem carries the node id,
   its class and a sentence for the user.

Not part of the converter; done in Phase 2 (section 7.3): `control_after_generate`, the RulZ
`LoadImageBatchHEIC` queue advancing after each run, and `extra_data.extra_pnginfo.workflow`.

Verification, as built:

- `tools/fixtures/generate.mjs` drives the real frontend in a headless Chrome or Edge over the
  DevTools protocol (no npm dependencies). For each workflow it records the saved file and the
  frontend's `graphToPrompt()` output, and it harvests distinct `{graph, prompt}` pairs from
  `/history`. It only reads from the server.
- `fixtures/local/` holds those recordings for the real library. It is private and not in git.
- `fixtures/synthetic/` holds the same for hand-written workflows (`tools/fixtures/synthetic.mjs`)
  built from stock node classes, with combo choice lists removed. It is in git, so the rules stay
  verified against real frontend output on any checkout.
- `GoldenPromptTest` requires identical prompts: same nodes in the same order, class types, links,
  values and `_meta`, with no warnings. Regenerating the fixtures after a frontend update turns
  format drift into a failing test instead of a surprise on the phone.

### 7.2 Graph → run screen (`LayoutEngine`)

Candidates are every unlinked widget on every active node, plus a bypass toggle per node. Each gets
a control type from its definition:

| Definition | Control |
| --- | --- |
| `STRING` with `multiline` | Expanding text box with a full-screen editor |
| `INT` or `FLOAT` with usable range | Slider plus exact numeric entry; stepper when the range is huge |
| `INT` with `control_after_generate` | Seed control: random toggle, dice, last used, lock |
| `BOOLEAN` | Switch |
| Combo | Searchable bottom sheet |
| Combo with `image_upload` (or video/audio) | Media card: camera, phone gallery, server inputs, recent outputs; uploads through `/upload/image` |
| Combo fed by a model folder | Model picker with folders and search |
| `width` + `height` on one node, or a resolution selector | Size control with aspect lock and swap |
| Unknown custom widget type | Read-only row, value kept as saved |

Then each candidate is placed in a section by scored rules, in this order on screen:

1. **Pinned** — user pins, or `extra.linearData.inputs` when present.
2. **Inputs** — media pickers.
3. **Prompt** — multiline strings. Primitive string nodes (the most used node type in this library)
   count as deliberate "knobs". Labels come from the node title; when titles are default, the graph is
   traced to a `positive` or `negative` conditioning input to label the box.
4. **Core** — seed, size, batch, steps, CFG, denoise, sampler, scheduler.
5. **Switches** — bypass toggles for nodes currently bypassed, LoRA loaders, and boolean switch nodes.
6. **Models** — collapsed to one row by default.
7. **Advanced** — everything else, grouped by node title; inputs flagged `advanced`; subgraph
   interiors nested under their subgraph name. Promoted subgraph widgets are treated as primary,
   interior ones as advanced.

Ordering inside a section follows canvas position (left to right, top to bottom), which matches how
the workflow was laid out. Canvas groups, where a workflow has them, become sub-headers.

Long-press on any control: pin, hide, rename, move. Those preferences and all value overrides are
stored on the phone keyed by server, workflow path and flattened node id + input name.

The rules live in one file with snapshot tests: for each saved workflow the generated layout is
dumped as text and reviewed, so rule changes show up as diffs.

**As built in Phase 3** (`comfy-core/.../workflow/LayoutEngine.kt`):

- Sections: Pinned, Inputs, Prompt, Settings, Switches open; Models, Advanced and Hidden folded.
  Models shows a one-line summary of the chosen files while folded; Advanced opens per node.
- Inputs: combos with an `*_upload` flag (media cards) and the RulZ image batch node, also when the
  server has no input files yet.
- Prompt: multiline strings on primitive string nodes, with `dynamicPrompts`, named like a prompt,
  or promoted; not `advanced` ones and not settings such as `delimiter`, `find` or `key`. The label
  is the node's own title when the author set one, else it is traced through encoders and string
  nodes: wired straight into a `system_prompt` input gives "System prompt", reaching a sampler's
  `positive` or `negative` gives "Positive prompt" or "Negative prompt". Paths through
  `ConditioningZeroOut` are ignored, since that is how "no negative" is wired. Same labels get the
  stage or a number.
- Settings: seed, size, steps, CFG, guidance, denoise, sampler, scheduler, batch and length, on
  nodes that feed a sampler (followed downstream through links). A seed counts only on samplers,
  noise, seed and primitive nodes, so a grain filter's seed stays in Advanced. Resolution selectors
  count whole. With two or more samplers the settings are grouped as Stage 1, Stage 2 in canvas
  order. Values promoted on a subgraph instance that fit nowhere else form a group named after it.
- Switches: every node the desktop had bypassed or muted, every node the phone switched, every LoRA
  node, and booleans on switch nodes. A simple LoRA loader (up to four values) shows its file and
  strength under its switch. Off writes bypass, or mute for a node the desktop had muted.
  Switching a node changes which values exist, so the form and layout are rebuilt then.
- Models: model-file combos (mostly `.safetensors`, `.gguf`, ... choices) and every value on loader
  nodes, grouped by stage in multi-stage workflows.
- Canvas order: columns left to right (a new column starts 200 px to the right of the last one's
  start), top to bottom within a column; subgraph interiors by their instance, then inside.
- Controls: seed (dice, after-run mode with a lock on fixed, "use last run's value"), slider plus exact
  entry for short ranges (up to 100 for floats, 200 for integers), steppers otherwise, size with
  swap and aspect lock, prompt box with a full-screen editor, model picker by folder with search,
  media card (photo picker or document picker upload, or a thumbnail grid of server inputs), image
  batch list (add several from the phone or the server, clear), node switch. Dynamic combos stay
  read-only.
- Uploads go to `POST /upload/image`, streamed, several in natural name order, as `heic_batch.js`
  does. The RulZ batch node follows `addImages`: added images go to the end of the list (or replace
  it once its last image has run) and the selected image is the head of the list.
- Layout preferences (pin, unpin, hide, rename, move) are stored per server and workflow path and
  keyed by node and value, so they survive desktop edits that keep the node. App Mode pins
  (`extra.linearData.inputs`) are pinned first when a workflow has them.
- Snapshots: `fixtures/<set>/layouts/<name>.txt`, checked by `LayoutSnapshotTest`; accept changes
  with `./gradlew :comfy-core:test -Playout.update=true`. The test also checks that every value of
  the form appears somewhere on the screen.

### 7.3 Run loop — as built in Phase 2

`:comfy-core`

- `WorkflowForm` lists every widget that reaches the prompt and is not fed by a link, one section
  per node in file order, using the same rules as `PromptBuilder`: no muted or bypassed nodes, no
  muted or bypassed top-level subgraph instances, nested instances always opened. Values typed on a
  subgraph instance are fields of their own, with the definition of the inner widget they feed. A
  node inside a subgraph is listed once, because its values are stored once in the definition.
  Dynamic combos and combos with no choices are shown read-only.
- `WorkflowEditor` writes values into a copy of the file: `widgets_values_named`, and
  `widgets_values` when the two line up (they do for every node the desktop wrote, checked on all
  saved workflows), or `properties` for node state.
- `AfterQueue` is what the desktop changes once a run is queued. `control_after_generate` follows
  frontend `valueControl.ts`: number limits default to 0 and 2048, randomize and increment use the
  input's `step`, values stay within ±2^50, combos step through their choices and honour the filter
  box. RulZ `LoadImageBatchHEIC` follows `heic_batch.js`: drop the first image of
  `properties.rulz_queue` and select the next, or mark the list spent when one is left.
- Test: for every editable field of every recorded workflow, a changed value must change the prompt,
  and only that node's input (a save node's `filename_prefix` may follow, through `%Node.widget%`).

`:comfy-client`

- `JobProgress` follows one prompt through socket events: queued, running (node, step), outputs,
  then succeeded, failed (message, node, traceback) or cancelled. After a reconnect it is completed
  from `/history/<id>`, and so are the outputs of a run served entirely from the cache.
- REST added: node definitions one class at a time (`/object_info/<class>`, six in parallel),
  `/settings`, `/history/<id>`, `/api/jobs` typed, `/api/jobs/<id>`, `/api/jobs/<id>/cancel`, and
  `POST /prompt` with a phone-made `prompt_id`. A 400 answer becomes `PromptRejectedException`
  with each node's input problems.
- `NodeDefinitionCache` keeps the definitions of a connection by class. Opening a workflow and
  "reuse settings" wait only for classes it does not have; the others are used at once and asked for
  again in the background, and the screen changes when a list of models or files did. The reload
  button waits for all of them. A server restarted with other nodes closes the socket, so the cache
  is emptied when the socket closes and when it opens.

`:app`

- Screens: Server (address, load, event log, test job), Library (search, newest first), Run (live
  card, flat form, run count and Run), Queue (running and waiting from every client, cancel, recent
  results).
- Each run is registered under its phone-made prompt id before `POST /prompt`, so even a run that
  finishes from the cache before the response arrives is followed. A network error during the
  request is checked against `/api/jobs/<id>` before the run is given up.
- `extra_data`: `preview_method` is the desktop's `Comfy.Execution.PreviewMethod`
  (`latent2rgb` here). When that setting is `default` the app sends `auto` instead, because
  `default` means the server's launch flag, and this server has none, so there would be no frames.
  `extra_pnginfo.workflow` is the converted graph with the phone's values.
- Preview frames are matched to runs by the prompt id in their metadata, decoded off the main thread
  (newest frame wins if decoding falls behind), and counted per run. The last one is dropped when its
  run ends, as the result takes its place.
- Phone values (the start of Phase 3's overrides): stored per server and workflow path in app
  storage, each with the server value it replaced. When the desktop has since changed that value,
  the desktop's wins. Numbers compare by value. The batch image node's list, flag and image are
  kept or dropped together. Seeds the phone moved on are phone values too, so they survive restarts.
- `Comfy.WidgetControlMode = before` is honoured (change before every run but the first); this
  server uses the default, `after`.

Upload and bypass switches came in Phase 3, the in-app video player in Phase 4, the foreground
service and the fuller reconcile in Phase 5 (section 10).

### 7.4 Queue and gallery — as built in Phase 4

`:comfy-client`

- `jobs(limit, statuses, offset, workflowId)` pages `GET /api/jobs`; the answer's `pagination`
  (`offset`, `limit`, `total`, `has_more`) is kept. A row's `preview_output` is a file, or for a job
  that only made text `{content, mediaType: "text"}` with no file name (`JobPreview`).
- `jobDetail(id)` reads `GET /api/jobs/<id>`: the row, the outputs, the `execution_error` of a
  failed job, and the graph the job was queued from (`workflow.extra_data.extra_pnginfo.workflow`).
  A running or waiting job is only its row.
- `ResultItem.from(outputs)` is what is shown for a job: saved files first, then previews
  (`type: temp`), then before/after pairs (a node's `a_images` and `b_images`, index by index; a
  list without its partner stays plain images), then text. A file's kind comes from its extension,
  then the output key (`audio`), then the MIME type some nodes add as `format`.
- `KjPreview.parse` reads a `kj_preview_override` event (see section 8).

`:comfy-core`

- `PastRun.values(server, past, definitions)` is "reuse settings". Nothing is copied wholesale: for
  every value today's run screen can set, the past graph's value is looked up by node id and value
  name and kept as a phone value where it differs from the server's file. Node on/off modes go
  first, repeated until no new nodes appear, because switching a subgraph on brings its inner nodes
  into the form. `control_after_generate` follows its value. The RulZ image batch node's list and
  "spent" flag follow its image. A node whose id now has another class, or that the past run did
  not have, keeps the file's values and is counted. Dynamic combos are reported, not copied. A
  value stored only in the positional `widgets_values` list (old files) cannot be read by name and
  is left alone, as it cannot be set from the phone either.

`:app`

- Gallery: finished jobs (`completed`, `failed`, `cancelled`) from every client, newest first, 60
  per page, more as the grid scrolls. The next page starts at the count of rows received, not rows
  shown, since jobs that finish meanwhile push rows down and repeats are dropped. From a run screen
  it opens filtered to that workflow (`workflow_id`).
- Job screen: status, times, the error with its traceback, every result, Save / Share for all
  files, Cancel for a job that is still waiting or running, and Reuse settings. It follows a job
  that is still active as the queue moves.
- Viewer: one result at a time with previous / next. Images zoom and pan; animated GIF and WebP
  play (platform `ImageDecoder`); video and audio play with Media3 ExoPlayer straight from `/view`
  (it serves byte ranges, so seeking works); a before/after pair has a dividing line to drag; text
  can be selected and shared.
- Save: streamed from `/view` at full size into MediaStore (`Pictures`, `Movies`, `Music` or
  `Download`, subfolder `ComfyUI`), marked pending until complete and removed if the copy fails. No
  storage permission is needed from Android 10. Share: the file is copied to `cache/shared/<hash>/`
  and offered through a `FileProvider`; copies older than a day are removed at the next share.
- Reuse settings needs the job's workflow among the saved ones. A job only names the `id` inside
  the workflow file, and the file list does not have ids, so `WorkflowIndex` reads each file once
  (four at a time, after the library loads) and again only when its modified time changes. The run
  screen's Run button stays off until the past values are in place, and the phone's previous values
  for that workflow are replaced.
- Thumbnails still come from `/view?preview=webp`, which re-encodes at full resolution; only what
  is on screen is loaded, and a request is cancelled when its picture scrolls away. Decoded
  pictures are kept in memory up to a quarter of the app's heap limit (32 to 128 MB), counted by
  size, so the full-size results opened in the viewer cannot pile up. `PictureStore` holds the
  rules: views that want one picture in different sizes at the same time share its download (it is
  cancelled when none of them waits any more), and a smaller size is made from a larger one in
  memory. The viewer tells an animated WebP or GIF by the file's structure, so a still one is
  fetched and decoded once.

Not built: deleting jobs from the server's history, a camera button, a notification when a save
finishes.

## 8. Live preview during sampling (hard requirement)

The phone shows the frames the server produces during sampling, as they are produced.

What the server emits (read from this install's `latent_preview.py`):

- One JPEG per sampler step, scaled to at most 512 px on the long side. That size is the server
  launch flag `--preview-size`; it cannot be changed per job.
- The method is chosen per job by `extra_data.preview_method`. `auto` resolves to `latent2rgb`
  (fast, blurry). `taesd` is sharper but needs a decoder file in `models/vae_approx` for the model
  family; none is installed now, so it would fall back to `latent2rgb`.
- For video models the stock preview is the first frame only, as a still image that sharpens each
  step. This is all the desktop shows too, unless a custom node adds more.
- KJNodes' "Model Preview Override" node sends real animated previews as a `kj_preview_override`
  text event: base64 `image` with `mime` of `image/jpeg`, `image/webp` or `video/mp4`, plus `fps`,
  `step`, `total`, `w`, `h`, `node_id`.

What the app does:

1. Announces `supports_preview_metadata`, so every frame carries its prompt id and node id. Frames
   for other prompts are ignored. The node id labels which sampler is running in multi-stage
   workflows (edit, then upscale).
2. Sends the same `preview_method` the desktop uses, read from the frontend setting
   `Comfy.Execution.PreviewMethod` via `GET /settings`, with an override in app settings. Previews
   are therefore always on for phone-started jobs.
3. Decodes frames off the main thread and swaps them into the Live view and the Run screen's sticky
   header immediately. Only the newest frame is kept if decoding falls behind. Pinch zoom and full
   screen. The final output replaces the last preview with a crossfade.
4. Shows the latest frame in the progress notification while the app is in the background (Phase 5).
5. Shows two kinds of preview through one `PreviewFrame`: standard binary frames (Phase 2), and
   `kj_preview_override` (Phase 4), which loops the MP4 or animated WebP payload using Media3 or the
   platform animated-image decoder. Adding that node to a video workflow on the desktop then gives
   the same animated preview on the phone.

As built in Phase 4: the KJ event has no prompt id, so it is given to the run of this phone that is
running (the server sends it only to the client that queued the running job). Each event holds a
whole clip as base64 (fragmented H.264 MP4 when the server has PyAV, else animated WebP; a single
JPEG when the node's `preview_frames` is 1, and for the first message of a run). The newest event
wins; it is decoded off the main thread, an MP4 is written to one of three rotating files in the
cache and played muted in a loop on a `TextureView`, which keeps the last picture until the next
step's clip starts. Once a run has had a KJ preview, the standard frames of the same run are left
out. Not verified on a device or against a live run: no saved workflow contains the node yet.

Limit of the stock server: preview frames and execution events go only to the client that queued the
job. Jobs started on the phone get full live previews on the phone. A job started in the desktop
browser appears on the phone with queue position and running state but no live frames, and the
desktop likewise gets no frames for phone-started jobs. Watching desktop-started jobs live on the
phone needs a small server extension that copies preview frames to every connected client (Phase 6,
optional; it would fit in the existing RulZnodes pack).

## 9. Screens

- **Servers** — add by URL, connection test, VRAM and queue summary. If no VPN transport is active,
  show "Tailscale looks off" with a button that opens the Tailscale app.
- **Library** — folders, search, favourites, sort by modified or last run, type badge (text to image,
  edit, video, utility) inferred from output nodes and media inputs, thumbnail from the last result.
- **Run** — sticky collapsible result/preview header, generated sections, bottom bar with batch count
  and Run (long-press: add to front of queue).
- **Live** — large preview, overall progress, per-node step list from `progress_state`, elapsed time,
  cancel. Text outputs and execution errors (node, message, traceback) appear here.
- **Queue** — running and pending from `/api/jobs`, cancel one or all.
- **Gallery** — results by job; pinch zoom; video playback; before/after slider for comparer outputs;
  save to phone, share; "Reuse settings" loads a past job's values into the run screen.
- **Settings** — preview method (default: same as desktop), notification behaviour, cache, free
  VRAM, theme.

## 10. Background behaviour

The job runs on the server regardless of the phone. The phone only needs the socket for live
updates, so:

- While a job queued by this app is running and "notify when done" is on, a foreground service keeps
  the socket open and shows a progress notification; on completion it posts the result image.
- Otherwise, returning to the app reconciles from `/api/jobs` and fills in anything missed.
- Reconnect uses exponential backoff and the same client id.

### As built in Phase 5

Who owns what

- `ComfyApp` (the `Application`) holds the one `AppViewModel` for the life of the process, so the
  connection and the runs being followed outlive the activity. The activity only reports when it
  is on screen (`onStart` / `onStop`).
- `RunService` is a foreground service of type `dataSync` with no state of its own. It exists to
  keep the process alive and to show the ongoing notification. It is started when the first run
  of this phone is queued (always from the foreground, as Android requires) and stops when no run
  is open, when "Follow runs in the background" is switched off, when the server has been
  unreachable for 15 minutes, or at Android's time limit for this service type (6 hours a day
  from Android 15).
- The socket is open only while it is wanted: the app is on screen, or the service is running.
  Otherwise it is closed after 60 seconds and opened again when the app returns. No wake lock is
  held: packets from the server wake the phone.
- A first connect that failed (usually because Tailscale was still off) is tried again when the
  app comes back on screen. Connecting again to the server already in use keeps its socket until
  the new connection is ready, so a failed attempt does not stop runs from being followed.

Notifications

- Ongoing (channel "Runs in progress", silent): workflow name, the node that is running, step
  progress, the latest still preview frame as the large icon (section 8, point 4), a Cancel
  action. Updated at most once a second. Tapping it opens that workflow's run screen.
- Finished (channel "Finished runs"): posted only when the run ends while the app is off screen;
  the first image result as a big picture, or the error text. Tapping it opens the job screen.
  A run the user cancelled is not announced.
- `POST_NOTIFICATIONS` is asked for once, at the first Run, on Android 13 and later. Without it
  the service still follows the run; nothing is shown.

Reconcile on reconnect

- Every time the socket opens, each run screen asks the server about its runs that are not over:
  `/history/<id>` first; when that has no entry, `/api/jobs/<id>`. A job the server no longer
  knows (removed from the queue while waiting, which sends no event, or lost in a restart) is
  shown as cancelled with that reason; one the job list calls `in_progress` is shown as running.
  A run counts for this only once `POST /prompt` has answered, so a run being queued at that
  moment is never taken for lost; if the socket reconnected during that request, the check is
  repeated once it has answered. "Gone" is believed only after asking twice, 1.5 seconds apart.
  The same check runs after any cancel (a job this phone cancelled is then plainly cancelled) and
  every three minutes while the service is up.
- The screen on top is read again too: queue, job, the gallery's first page, server stats.

Server errors on the value (`node_errors`)

- `WorkflowForm.fieldFor(serverNodeId, input)` finds the field that sets an input: the node's own
  field, or for an input fed by a value typed on a subgraph instance, the instance's field (each
  promoted field records every inner input it feeds, through nested instances, as a path of node
  ids below the instance). A problem that has a field is shown under that control in red, and a
  folded section that contains one is opened. Problems without a field (a missing link, the node
  as a whole) stay in the list at the top. Changing a value clears its mark. Known gap: a promoted
  value that reaches its input through a Reroute or a bypassed node inside the subgraph is not
  traced, so its problem is listed at the top instead.

Saved servers, share target, memory

- Saved servers: every address that connected is kept (12 at most, last used first) and can be
  switched to or removed on the server screen. Phone values, layouts and the workflow index were
  already stored per server. Switching stops following the old server's runs.
- Share target: the activity (`singleTask`) accepts `SEND` and `SEND_MULTIPLE` of images, video
  and audio. The files wait in the view model until a run screen offers its inputs of the same
  kind; choosing one uploads them (`POST /upload/image`) and sets the value, or adds them to a
  RulZ image batch list. The permission to read a shared file ends with the activity, so the
  files are forgotten when the activity is closed; they are kept until an upload has worked.
- Free memory: `POST /free` with `unload_models`, and `free_memory` for the cache as well; the
  server acts on it when the running job has finished.

Not built: runs do not survive the process being killed (they are then only in the gallery), no
settings screen of its own (the two switches live on the server screen), no cancel-all, no
theme choice.

## 11. Phases

| Phase | Scope | Done when |
| --- | --- | --- |
| 0. Setup and spike | JDK and SDK on PATH, Gradle project with the three modules, app on a device, connect over the tailnet URL, show `/system_stats`, open the socket and log events, confirm the thumbnail parameter | The phone shows server stats and logs live events for a job started on the desktop |
| 1. Core library (done) | Models, parser, flattener, `PromptBuilder`, fixture generator, golden tests | Every saved workflow converts identically to the real frontend; unknown constructs produce named errors |
| 2. Run loop MVP (done) | Library list, plain run screen (every widget in a flat list), queue, live sampling preview (standard frames, image and still-frame video), progress, result image | Every saved workflow can be run end to end from the phone, and every sampler step of a phone-started image or video job produces a visible preview frame |
| 3. Smart layout (built; device check pending) | `LayoutEngine`, specialised controls (seed, size, media, model, bypass), overrides, pin/hide/rename | Each workflow opens with a short primary screen and needs no manual setup |
| 4. Queue and gallery (built; device check pending) | Jobs API, result viewer (image, video, text, compare), save and share, reuse settings, animated video preview via `kj_preview_override` | Past results are browsable and re-runnable; a video workflow containing the KJ preview node shows a looping animated preview while sampling |
| 5. Background and polish (built; device check pending) | Foreground service, notifications, reconcile on reconnect, inline `node_errors`, multi-server, share-to-app, free VRAM | A job started on the phone can be followed with the screen off |
| 6. Optional | Server extension that mirrors preview frames to all clients (live view of desktop-started jobs), WebView compatibility engine, companion custom node (thumbnails, push), partner-node API key support, mask drawing, tablet layout | As needed |

Phases 1 and 2 are the risk; after them the rest is UI work. Phase 1 needs no Android device at all.

## 12. Risks

| Risk | Mitigation |
| --- | --- |
| Frontend format changes between versions | Golden fixtures regenerated per frontend version; converter fails loudly on unknown structure |
| Custom nodes whose JavaScript changes values at queue time | Detect by node type, refuse with a named error, add a handler or use the Phase 6 WebView engine |
| Paid partner/API nodes (one saved workflow uses one) need a Comfy account token in `extra_data` | Out of scope until Phase 6; the app says so when it sees such a node |
| ComfyUI has no login; anyone on the tailnet can queue jobs | Unchanged from today. Controlled by Tailscale ACLs. The app stores no credentials |
| Missed socket events on flaky mobile networks | REST is the source of truth; socket is only the live layer |
| Licensing if the app is ever published | The ComfyUI frontend is GPL-3.0. The converter is an independent Kotlin implementation, but its rules were learned by reading the frontend source, and a few functions (dynamic prompts, the bypass slot rule) follow the original algorithms closely. This is fine for a private app. Before any public release, either publish under GPL-3.0 or have this reviewed |

## 13. Open decisions (defaults assumed until told otherwise)

1. Server workflow files stay read-only from the phone (D6). Alternative: allow "save as copy to server".
2. No companion custom node required (D2).
3. Personal sideloaded APK in a private repo, not a store release.
4. minSdk 29. Needs the actual phone model and Android version to confirm.
5. Package id and name, for example `dev.rulz.comfyremote`.
6. Live previews cover phone-started jobs only (stock server behaviour). Alternative: add the small
   mirroring extension early so desktop-started jobs are also watchable on the phone.
7. Preview quality stays at the server's 512 px `latent2rgb`. Alternative: install TAESD decoders
   and raise `--preview-size` on the server for sharper previews everywhere.
