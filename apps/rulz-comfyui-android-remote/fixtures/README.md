# Fixtures

Recordings of what the real ComfyUI frontend sends, used by `GoldenPromptTest` to check the Kotlin
workflow converter in `comfy-core`.

| Folder | In git | Contents |
| --- | --- | --- |
| `synthetic/` | Yes | Hand-written workflows, one per conversion rule, built only from node classes that ship with ComfyUI. Model and image names are placeholders. |
| `local/` | No (`.gitignore`) | Every workflow saved on your own server, the prompt the frontend builds for each, and jobs your desktop really queued. These hold your prompts, file names and model lists, so they stay on this machine. |

Both folders have the same shape:

```
workflows/<name>.json   a workflow in graph format, as the desktop saves it
prompts/<name>.json     the frontend's graphToPrompt() output for that workflow
object_info.json        node definitions for the classes used
manifest.json           ComfyUI and frontend versions the recording was made with
history/<id>.json       local only: {graph, prompt} pairs taken from the server's history
```

In `synthetic/object_info.json` the choice lists of every combo are emptied, because on a real
server they list installed models and input files.

## Regenerating

Needs Node 22+ and an installed Chrome or Edge. No npm install.

```bash
node tools/fixtures/generate.mjs
```

Options: `--server http://127.0.0.1:8188` (or `COMFY_URL`), `--history 400`, `--browser <path>`.

The script only reads from the server: plain GET requests, plus loading the web UI in a headless
browser with a throwaway profile and calling its `graphToPrompt()`. It queues nothing and saves
nothing on the server.

Regenerate after every ComfyUI frontend update, then run the tests:

```bash
./gradlew :comfy-core:test
```

A difference means the frontend changed how it builds prompts. The test output names the workflow,
node and input. Review the change in `synthetic/` with `git diff` before committing it.

## Adding a case

Add a workflow to `tools/fixtures/synthetic.mjs` and regenerate. The frontend turns the short
hand-written form into a complete saved workflow, so only the nodes, the links and the old-style
widget value lists need writing.

## Layout snapshots

`layouts/<name>.txt` in each set is the run screen the layout rules generate for that workflow
(sections, labels, controls, source node and value; no values). `LayoutSnapshotTest` fails when a
rule change alters one, so the change can be reviewed as a diff. Accept new layouts with
`./gradlew :comfy-core:test -Playout.update=true`. The `local` ones stay private with the rest of
`fixtures/local/`.
