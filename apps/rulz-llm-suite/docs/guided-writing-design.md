# Guided writing: design (stage S1)

Guided writing is an easy mode on top of Writing mode: wizards build the story bible, then the story is written
scene by scene with a short Q&A before each scene, the author's approval after it, and continuity saved
automatically. This document fixes what stage S1 builds. Later stages (S2 chapter guide, S3 scene loop and
continuity, S4 finishing touches) extend it; their files are not fixed here.

Read with `writing-mode-design.md` (project files, safe writes) and `adventure-mode-design.md` (jobs in main).

## 1. What S1 delivers

1. **One model lock for the whole app** (section 3).
2. **Guided story** in New project, and a **Guided / Editor** switch on any open project.
3. **Story setup**: a checklist and wizards for Story overview, Writing style, Characters, Places, World and rules,
   Groups and Important items. Each wizard is a form over a normal Markdown file.
4. **AI help** in every wizard: Fill empty fields, Options (per field), Interview me, Suggest (cast, places, groups,
   items); for Writing style also Show me a sample and Describe my style.
5. **The same screens on Writer for Android.**

AI results in S1 are **suggestions only**: a job never writes a file. The author presses Use and then Save, and the
save goes through the PC (`guided:saveDoc`), which keeps everything outside the form's sections.

Out of S1: chapter guide (S2), Q&A, drafting, approve, continuity (S3).

## 2. Results of the S0 real-model check (2026-12-10)

A probe script ran the app's prompt builders against two real models on a rented 32 GB GPU (llama.cpp b13145,
32k context, 10 repeats per prompt): a writing fine-tune and a general model.

| Measure | Writing fine-tune (26B-A4B MoE) | General model (35B-A3B MoE) |
| --- | --- | --- |
| Speed | ~175 tokens/s | ~155 tokens/s |
| New guided prompts valid JSON (Q&A, plan, fill fields, new entities, whole-scene change) | 10/10 each | 10/10 each |
| Wizard fill: overwrote a field the author typed | 0/10 | 0/10 |
| One draft request against a 2,500-word target | 2,061-3,125 words | 2,721-2,939 words |
| Beat by beat (draft + 4 continues) | 2,602 words, no repeats | not compared |
| Existing JSON actions with thinking on (before 0.50.1) | Summarize chapter and Plan chapters empty | Plan chapters, Plan scenes empty; Update state 0/10 |
| Same with thinking off (0.50.1) | all valid; Update state 9/10 (one cut at 1,024 tokens) | all valid; Update state 10/10 |
| Update state, checked by hand | ~3-5 real errors per scene | core facts right; ~1-3 guesses per scene |
| Whole scene (2,586 words = 3,215 tokens) in one request | fits at 16k (up to ~10,900 words) | same |
| Time per scene (Q&A + plan + draft + continuity) | ~35-38 s | ~45-57 s |

Decisions taken from it:

- Every Writing and guided request runs with **thinking off**; structured replies use a JSON schema (shipped for the
  existing actions in 0.50.1).
- Drafting default: beat by beat; one request as an option (S3).
- Update state gets at least 2,048 reply tokens in guided mode (S3).
- **Continuity can run on its own model**: the story setup has a **Continuity model** (default: the project's
  model), because a writing fine-tune can write well and still track facts badly. When the two models do not fit in
  VRAM together, S3 swaps models after each approve; S1 only stores the setting.

## 3. One model lock for the whole app (ships first, on its own, as LLM Suite 0.51.0)

Today `src/main/modelGate.ts` is taken only by Adventure jobs, the phone's Writing jobs and mode reloads. The
desktop chat, the Writing store's AI actions, the writing benchmark, the hardware benchmark, RE sessions and
practice/batch runs do not take it, so they can start in the gap between two requests of a multi-request job (a
guided scene is about ten requests), and a model can be loaded or unloaded from the window in that gap.

Rule: **every job that sends requests to a local model holds the gate for its whole job; a window request to a
local model without a valid token is refused (fail closed); loading, unloading or switching a model is refused
while the gate is held by someone else.**

- **Gate over IPC for the window.** New channels `gate:take(holder) → { token } | { refused: string }`,
  `gate:release(token)`, `gate:status() → { heldBy: string | null, reason: string | null }`, and event
  `gate:changed { heldBy, reason }`. A token belongs to the window's `webContents`; when the window reloads, crashes
  or closes, its tokens are released.
- **The check lives in the `chat:start` IPC handler** (not inside `ChatService.start`, which main-side callers also
  use with the `'window'` tag). A window request carries `ChatRequest.gateToken`. Main decides from the model
  instance whether the request is local (llama-server on this PC or a rental) or cloud (OpenRouter). A local
  request is refused unless its token is the current holder's token. Cloud requests are not gated.
- **Main-side callers take the gate themselves**: Adventure, phone Writing and guided jobs (as today), the practice
  and batch pool (`index.ts` pool `chat.start`, including batches started through the API, which also run
  `re/session.ts`), for its whole job.
- **Model loads.** The window's `instances:load`, `instances:ensure`, `instances:unload` and `instances:unloadAll`
  are refused while the gate is held, unless the caller passes the holder's token (a job that loads its own model).
  Main-side jobs load through `models.ensure` while they hold the gate.
- **Who takes it, for how long:**
  | Feature | Where | Holder prefix | Held from → to |
  | --- | --- | --- | --- |
  | Desktop chat turn (send, tool rounds, hand-off summary) | renderer | `chat:` | send → turn done, error or stop |
  | Writing store actions (prose with alternatives, proposals, summarize all, Check chapter, Update state, interview) | renderer | `editor:` | outermost action start → result shown or failed |
  | Writing benchmark run | renderer | `wbench:` | run start → run end or pause |
  | Hardware benchmark | main | `bench:` | start → end |
  | Practice and batch runs with a host on this PC or a rental | main | `batch:` | batch start → batch end |
  | A model load or unload outside a job (picker, Eject, API server) | main | `load:` (one shared, counted hold) | until every load and unload under it has settled |
  | Interactive RE session turn (with its tool rounds): a window chat turn | renderer | `chat:` | as a chat turn |
  | Adventure, phone Writing, guided jobs | main | `adventure:`, `writing:`, `guided:` | whole job |
  | Mode reload | main | `reload:` | as today |
- **One renderer helper** holds the gate for a job: `withModelLock(kind, fn)` takes the gate, runs `fn(token)`,
  releases in `finally` (throw, stop and error paths included). A nested call inside a job that already holds the
  gate reuses the token instead of taking it again (the gate refuses a second take). No other renderer code calls
  `gate:take`.
- **Waiting states.** A chat turn parked on a tool approval keeps the gate (it is mid-job). A paused writing
  benchmark releases it and takes it again on resume.
- The local API server (other apps calling LLM Suite): its requests to a model that is already loaded stay outside
  the gate. Its loads, reloads and unloads follow the load rule below and answer 503 with the holder's sentence
  while a job holds the gate.
- **Loads.** A load or unload with the job's token (from the window that took it) runs inside that job's hold. One
  without a token is refused while a job holds the gate; when the gate is free or held only by `load:`, it joins the
  shared `load:` hold. So Cancel loading and Eject work during a load. A window job whose take is refused only by
  `load:` waits for the load to end (Stop cancels the wait) and then takes the gate.
- **Window lifetime.** Tokens belong to the webContents that took them; they are dropped when it starts or commits a
  main-frame navigation, crashes or closes.
- **Sentences** (`describe` in `modelGate.ts`): chat "a chat reply", editor "a Writing action", wbench "the writing
  benchmark", bench "the hardware benchmark", batch "a practice or batch run", re "a Reverse Engineering session",
  guided "a guided writing step", plus the existing ones. Refusal: "LLM Suite is already writing <that> on the
  computer."
- **Renderer busy check.** `lib/aiBusy.ts` adds the gate status (from `gate:changed`) so buttons show the reason
  before a click; the gate itself is the real check.

## 4. Guided story file

`<project>/.rulz/guided/guided.json`. A project is a guided story when this file exists.

```json
{
  "format": 1,
  "rev": 3,
  "createdAt": "2026-12-11T10:00:00.000Z",
  "setup": {
    "planning": "chapters",
    "length": "novel",
    "continuityModelId": null
  }
}
```

- `planning`: `chapters` (plan chapters up front, scenes one chapter at a time) or `full` (everything up front).
  Can be changed until the first scene is written.
- `length`: `short` | `novella` | `novel`; S2 derives chapter count and words per scene from it.
- `continuityModelId`: model id, or null for the project's model.
- `rev` rises by one on every write. Every changing call carries the `rev` it was based on; a stale `rev` is
  refused with "This guided story was changed on another screen. It has been reloaded."
- Unknown keys are kept on write (later stages add keys).
- Written atomically (`writeBytesAtomic` into `.rulz/tmp`), path checked with `assertAppPath`, writes serialized
  per project. A file that does not parse is never reset: guided mode shows "The guided story file is damaged" with
  **Show in folder**, and the Editor view keeps working.

## 5. Wizards: forms over Markdown

Each wizard has a **template**: a list of fields, each with an id, a label, a `##` heading (plus aliases) and a
size (line or paragraph). Templates live in `src/shared/guidedTemplates.ts` (shared with the phone).

| Template | File | Kind | Fields (headings) |
| --- | --- | --- | --- |
| `overview` | `bible/story-overview.md` (always on, priority 100) | lore | Premise, Genre, Audience and content level, Tone, Themes, Ending |
| `style` | `style.md` | (no front matter) | Point of view and tense, Tone, Prose, Dialogue, Pacing, Content level, Avoid |
| `character` | `bible/<id>.md` | character | Role, Look, Personality, Background, Wants and fears, Arc, Relationships, Voice |
| `place` | `bible/<id>.md` | place | Type, Look and senses, Mood, History, Who is found here, Rules of the place |
| `world` | `bible/<id>.md` | lore | Rules, History, Notes |
| `group` | `bible/<id>.md` | other | Aim, Members, Enemies, Notes |
| `item` | `bible/<id>.md` | other | Look, Powers, Owner, History |

- The overview's **Title**, **How it ends** choice (known / let the AI suggest / decide later) and **Story length**
  and **Planning style** are form fields too: Title goes to `project.json` `title`; the ending choice is the first
  line of the Ending section; length and planning go to `guided.json`. **Point of view and tense** in the overview
  and the style wizard both write `project.json` `povTense`.
- The entry's **name** is the front-matter `name`; a front-matter key `template: <id>` names the wizard.
  `parseEntry` ignores unknown keys and `formatEntry(entry, originalFileText)` keeps them, so the key survives
  edits in the Editor view.
- Every template also has a visible **Summary** field (first, a paragraph): the text before the first `##`
  heading. An existing free-text `style.md` or character file therefore shows its text there instead of looking
  empty.
- `bodyToForm(body, template)`: splits the body at `##` headings, puts the text before the first heading into
  Summary, matches the first section with each field's heading (case-insensitive, aliases); a second section with
  the same heading, and every section matching no field, is returned as an `extra` block, in order. The form shows
  extra blocks read-only under **Other sections in this file** (edited in the Editor view).
- `formToBody(body, template, before, values)`: rewrites **only the fields whose value changed** from `before`, in
  place; a changed field whose section is missing is added in template order after the last template section; a
  field changed to empty has its section removed. Untouched fields, Summary when unchanged, and extra blocks are
  copied byte for byte; the body's line endings are kept.
- A field value may not contain a line starting with `## ` (it would split the section on the next read): the
  form refuses to save it and says so. `###` and deeper are fine.
- Round trip: an unchanged form gives a byte-identical body, including a file with an empty `## Voice` section.
- Every assist prompt sees Summary and the extra blocks too, so Fill empty fields never contradicts text the author
  wrote outside the form.

### Which entry belongs to which wizard

By the front-matter `template:` key only. An entry without the key: kind `character` is listed under Characters
and kind `place` under Places (opening it in the wizard adds the key on its first save); kinds `lore` and `other`
without the key are listed under **Other entries** and can be opened in a chosen wizard (World and rules, Groups,
Important items), which adds the key on the first save. `story-overview` is found by its id, not by kind.

### `guided:saveDoc`

`guided:saveDoc({ folder, target, before, values, baseHash, rev? }) → { ok: true, hash, entryId, rev? } |
{ ok: false, reason: 'conflict' | 'stale' | 'error', ... }`

- `target`: `{ kind: 'entry', id }`, `{ kind: 'new', template, requestId }` or `{ kind: 'style' }`.
- **All checks first, then writes.** Main reads every file the save touches and checks the file's `baseHash`, the
  guided `rev` (overview) and the field rules before writing anything. Then it writes in this order: the Markdown
  file (conflict-checked `saveFile` with `baseHash`), then `project.json` (`projectPatch`: title, povTense), then
  `guided.json` (length, planning, with `rev`). A failure after the first write returns `ok: false` with the
  new file hash and what was not saved, so the form keeps the author's values and **Save** retries only the rest.
- **New entries are retry-safe.** `requestId` (made by the form when it opens) is written as front matter
  `guided_request: <id>`; before creating, main looks for an entry with that key and reuses it, so a retry after a
  lost reply never makes `name-2`. The entry is created with its whole text in one write (not `createEntry` then
  `saveFile`).
- Main calls the store's public methods one after another, never one store method from inside another's
  `exclusive` section.
- Both screens use it; the phone never formats front matter itself.

## 6. AI help jobs

`guided:assist(req) → GuidedJob`, run in main like Adventure jobs: gate holder `guided:<jobId>` for the whole job,
NovelStore owner `job:<jobId>` so closing the project waits, model from the project (`project.modelId`, loaded with
`ensure` if needed), the project's adapters and sampling, thinking off, JSON schema, reply budget 1,024 tokens
(2,048 for Interview answers and Describe my style).

| `kind` | Input | Result |
| --- | --- | --- |
| `fill` | template, current values | `{ values: { fieldId: text } }` for empty fields only; any value for a filled field is dropped by the parser |
| `options` | template, field id, current values | `{ options: [text, text, text] }` |
| `interview` | template, current values | `{ questions: [{ question, suggestion }] }` up to 5 |
| `interviewFill` | template, values, questions and answers | `{ values }` (as `fill`, but may replace fields the author left empty only) |
| `suggest` | template (character, place, group, item) | `{ cards: [{ name, line }] }` up to 6, names not already in the bible |
| `sample` | style values | `{ text }` about 150 words of this story in that style (prose, no schema) |
| `describeStyle` | pasted text (up to ~3,000 words) | `{ values }` for the style template |

Every prompt includes a compact story context: the overview, the style, and each bible entry's name, kind and first
lines, packed to fit the model's context (largest entries shortened first). A reply that does not parse ends the
job with status `error` and the raw text, so the screen shows it with **Retry**; nothing changes.

`GuidedJob`: `{ id, folder, kind, template, status: 'queued' | 'waiting' | 'writing' | 'done' | 'stopped' | 'error',
text, result, error, warnings, startedAt, endedAt }`. One guided job at a time per app (the gate). `guided:abort`,
`guided:dismiss`, `guided:jobs(folder)`.

## 7. Channels and events

Invoke (window and phone): `guided:get(folder) → { story: GuidedStory | null, damaged: string | null, docs: {
entryId, template }[] }`, `guided:start(folder, setup)`, `guided:setSetup(folder, rev, patch)`,
`guided:saveDoc`, `guided:assist`, `guided:jobs`, `guided:abort`, `guided:dismiss`.

Events: `guided:job` (GuidedJob), `guided:changed` ({ folder, story }), both to the window and the phone.

Folder checks: every guided channel takes the folder as its first argument (or in the request) and is added to the
phone registry's folder sets, so a phone can only reach projects it opened. `PHONE_PROTOCOL` stays 1; an older PC
refuses the channel and the phone shows "Update RulZ LLM Suite on the computer to use guided writing from the
phone."

Main-side gate channels (`gate:*`) are window-only.

## 8. Screens

Desktop (`components/writing/guided/*`, store `stores/guided.ts`, logic in `lib/guided*.ts`):

- **New project** asks **Guided story** (recommended) or **Blank project**. A guided story opens the Story overview
  wizard.
- A **Guided / Editor** switch above the centre column of Writing mode. Editor is today's view. Guided shows the
  checklist on the left (Story overview, Writing style, Characters, Places, World and rules (optional), Groups
  (optional), Important items (optional), then Chapter guide and Write, shown as "next stage" until S2/S3) and the
  open wizard on the right. A project that is not a guided story shows **Make this a guided story** (creates
  `guided.json`; existing entries are sorted into the wizards as section 5 says).
- Wizard: fields one under another; AI help buttons on top (Fill empty fields, Interview me, Suggest ...) and
  Options per field; suggestions shown in grey under the field with **Use** (and **Use all**); one primary
  **Save**; unsaved changes are kept when switching wizards and asked about when leaving guided view.
- RulZ design guide: tokens from `styles.css`, components from `components/ui.tsx`, Lucide icons, sentence case, one
  primary button per view, no emoji.

Phone (Writer for Android): a **Guided** entry in the project's tabs with the same checklist, wizard forms one
field per row, suggestions as chips with Use, AI help in a sheet; all calls go to the PC. New shared files the
phone needs (`guided.ts`, `guidedTemplates.ts`) are added to `scripts/sync-shared.mjs`; they import only files
the phone already syncs (`novel.ts`, `phone.ts`, ...), never `types.ts`. The phone also syncs `cloud.ts` since
S1, because the desktop's `types.ts` imports it; before that the phone's copy of `types.ts` was out of date.

Guided phone handlers are registered like Adventure's: wrapped in `asPhone` (cloud-model rule) and `runAs(owner)`
(change origin), with every folder argument in the registry's folder sets. Guided jobs call `busyReason()` before
`gate.take`, as Adventure does.

## 9. Tests

- Unit: templates and `bodyToForm`/`formToBody` (round trip byte-identical, CRLF, intro and extra kept, empty and
  damaged front matter, missing sections added in order), prompt builders, parsers (bad JSON, filled-field values
  dropped, duplicate names dropped), checklist status.
- Engine with fakes: assist jobs hold the gate for the whole job and release it on done, error and stop; the
  project stays open while a job runs; `saveDoc` keeps unknown front matter and text outside the form; a stale
  `rev` is refused; a damaged `guided.json` is reported and not overwritten.
- Model lock: a window chat request without the token is refused while a guided job holds the gate; a guided job is
  refused while a chat turn holds it, including in the gap between tool rounds; tokens are released when the window
  reloads.
- Off-screen app run with a fake model; real-model run at the end of S1 on the desktop and a real phone.
