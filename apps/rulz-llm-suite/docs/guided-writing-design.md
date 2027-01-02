# Guided writing: design (stages S1 to S4 and later additions)

Guided writing is an easy mode on top of Writing mode: wizards build the story bible, then the story is written
scene by scene with a short Q&A before each scene, the author's approval after it, and continuity saved
automatically.

Status: **built.** Read with `writing-mode-design.md` (project files, safe writes) and `adventure-mode-design.md` (jobs in
main).

**How to read this.** Each section was written just before its stage was built, so "today", "new", "will" and "not in
this stage" mean at that time. A later section wins over an earlier one where they differ. Code comments and tests cite
the section numbers.

| Sections | What | LLM Suite |
| --- | --- | --- |
| [1](#1-what-s1-delivers), [2](#2-results-of-the-s0-real-model-check-2026-12-10) | S1: what it delivers; the S0 model check | 0.52.0 |
| [3](#3-one-model-lock-for-the-whole-app-ships-first-on-its-own-as-llm-suite-0510) | One model lock for the whole app | 0.51.0 |
| [4](#4-guided-story-file) to [9](#9-tests) | S1: story file, wizards, AI help, channels, screens, tests | 0.52.0 |
| [10](#10-stage-s2-chapter-guide-and-ready-to-write) | S2: chapter guide, Ready to write | 0.53.0 |
| [11](#11-stage-s3-the-scene-loop) | S3: questions, draft, review, approve, continuity | 0.54.0 |
| [12](#12-stage-s4-finishing-touches) | S4: Reopen, Update continuity, Check, export the book, story settings | 0.55.0 |
| [12.13](#1213-0560-additions-recording-switched-on) | Recording for training data | 0.56.0 |
| [13](#13-0580-scene-ranges-per-chapter) | Scene ranges per chapter | 0.58.0 |
| [14](#14-0590-act-guide-and-canon-rules) | Act guide and canon rules | 0.59.0 |
| [11.4](#114-ai-jobs), "Models" | Separate Planning and Writing models | 0.61.0 |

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

(Shipped in 0.51.0. Holders added since: `compare:`, `dataset:`, `judge:` and `engine:`.)

Before 0.51.0 `src/main/modelGate.ts` was taken only by Adventure jobs, the phone's Writing jobs and mode reloads. The
desktop chat, the Writing store's AI actions, the writing benchmark, the hardware benchmark, RE sessions and
practice/batch runs did not take it, so they could start in the gap between two requests of a multi-request job (a
guided scene is about ten requests), and a model could be loaded or unloaded from the window in that gap.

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
- `continuityModelId`: model id, or null for the Planning model (see `planModelId`; the project's model without one).
- `planModelId` (0.61.0, optional): the story's Planning model, a model id. Missing or null = no Planning model: the
  Planning model is the Writing model (the project's `modelId`) and the story runs exactly as before 0.61.0. The key is
  never written for such a story; a patch of null removes it. See 11.4 "Models".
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

## 10. Stage S2: chapter guide and ready to write

S2 adds the **Chapter guide** (Plan chapters, edit / move / remove / redo one chapter, Plan scenes per chapter, Plan
all remaining), **Ready to write** (a checklist without AI, Story check with AI) and the same on the phone. Nothing
in sections 1-9 changes except where this section says so. The scene loop (Q&A, drafting, approve, continuity) is S3.

### 10.1 Where the data lives

**The chapter guide is `outline.json`**, the same chapters and scenes the Editor view shows. There is no second
outline. Each guided field has an existing home:

| Guide field | Lives in | Note |
| --- | --- | --- |
| Chapter title, act | `outline.json` chapter `title`, `act` | |
| Chapter synopsis (the 2-3 planned sentences) | `outline.json` chapter `summary`, with `summaryOf: ''` | The Editor's Plan chapters already stores it there |
| Scene title, beats, point of view, who is present, target length | `outline.json` scene `title`, `beats`, `pov`, `present`, `targetWords` | `status` is set to `beats` |
| Proposals waiting for approval, the last Story check | **new** `.rulz/guided/plan.json` | Only guided code reads it |
| "Approved" | **not stored**: derived from the outline (10.4) | A list typed in the Editor counts the same |

- **Approval is derived, not stored.** A chapter's scene list counts as planned when its scenes have beats. Storing a
  flag would drift as soon as someone edits the outline in the Editor, Obsidian or on the phone.
- **Why a separate `plan.json` and not keys in `guided.json`:** every write bumps `guided.json`'s `rev`, and the
  overview form's Save is refused on a stale `rev` (section 5). A Plan all remaining run writes a proposal every
  few seconds, so it would keep refusing the overview's Save. `plan.json` has its own `rev`, and no client sends it
  (every action names a proposal by id, 10.2).
- **`guided.json` gains three optional `setup` keys in S2** (10.3, "Story size"). It stays format 1, and nothing
  is written when a project opens. An S1 project needs no migration: a missing key reads as `null`, which means "the
  story length's default". S1 code keeps unknown `setup` keys on write, so an S1 phone or PC does not lose them. A
  missing `plan.json` reads as an empty plan, and the file is created on the first proposal.
- **The two meanings of `chapter.summary`.** While a chapter is unwritten, `summary` holds its synopsis and
  `summaryOf` is `''`. In S3, the chapter-summary continuity item replaces it with the recap of what was written and
  sets `summaryOf`. The rule for S3: before it overwrites the synopsis, S3 copies it (the item's `before`) into
  `plan.json` as `synopses[chapterId]`, so "what this chapter was meant to do" is kept. S2 writes no `synopses` key;
  it only reserves the name.
- **Blank placeholders.** `novel:createProject` makes "Chapter 1 / Scene 1", and `addChapter` always adds an empty
  scene, because a chapter must have at least one scene. The meaning of "blank" is defined once, in
  `src/shared/novelOutline.ts`, and is used by Ready to write, by the apply step and by the store:
  - **Blank scene**: `beats`, `summary` and `summaryOf` empty, `pov` null, `present` and `sticky` empty, and no
    words in its manuscript file (`words` = 0, the same count pure code sees). The title does not count. The store
    adds one check that pure code cannot make: a scene whose file has an unsaved-edit journal (`.rulz/unsaved/...`,
    `readJournal`) is not blank, because text typed in the Editor and not yet saved lives there.
  - **Blank chapter**: `summary` and `act` empty, every scene blank, and the title is a default one
    (`/^(chapter \d+|untitled chapter)$/i`).
- **Blanks are removed, not reused.** When a plan is applied, new chapters and scenes are added under ids chosen in
  advance (10.2), and blank placeholders are removed by two new outline ops. A placeholder reused with
  `setScene`/`setChapter` would need no store change, but a retried Accept could not tell "already applied" from
  "changed meanwhile", because the placeholder's id exists both before and after. With fresh ids, the adds of one
  Accept land in one atomic `outline.json` write, so **any** of its keys in the outline means that write happened.

#### `plan.json`

```ts
export const GUIDED_PLAN_FORMAT = 1

export interface GuidedPlanFile {
  format: number
  /** Rises on every write; used for events and reloads only, never sent by a client. */
  rev: number
  /** The latest Plan chapters result, until it is accepted or rejected. */
  chapters: GuidedChaptersProposal | null
  /** At most one per chapter. */
  redo: GuidedRedoProposal[]
  /** At most one per chapter. */
  scenes: GuidedScenesProposal[]
  check: GuidedStoryCheck | null
  /** Reserved for S3: synopses kept when continuity replaces them with a recap. */
  synopses?: Record<string, string>
  [unknownKey: string]: unknown
}

interface GuidedProposalBase {
  id: string // random, checked by pattern
  jobId: string
  at: string // ISO time
  modelId: string
  note: string // the author's note it was made with
  warnings: string[] // e.g. "3 story entries were shortened to fit the context."
}

export interface GuidedPlannedChapter {
  key: string // the chapter id it will get (newId('c'), chosen by main when the proposal is stored)
  sceneKey: string // the id of its first (blank) scene, newId('s')
  title: string
  act: string
  summary: string
}

export interface GuidedChaptersProposal extends GuidedProposalBase {
  kind: 'chapters'
  chapters: GuidedPlannedChapter[]
  /** The chapter ids that existed when it was planned (the new ones come after them). */
  basisChapterIds: string[]
}

export interface GuidedChapterText {
  title: string
  act: string
  summary: string
}

export interface GuidedRedoProposal extends GuidedProposalBase {
  kind: 'redo'
  chapterId: string
  /** The chapter as it was when the job started (compare-and-set on Accept). */
  basis: GuidedChapterText
  chapter: GuidedChapterText
}

export interface GuidedPlannedScene {
  key: string // the scene id it will get, newId('s')
  title: string
  beats: string
  pov: string | null // bible entry id (resolved on the PC)
  present: string[] // bible entry ids
  /** Names the model used that match no bible entry (resolved again on Accept). */
  missingPov: string | null
  missingPresent: string[]
  targetWords: number | null // from the story length (10.3), not from the model
}

export interface GuidedScenesProposal extends GuidedProposalBase {
  kind: 'scenes'
  chapterId: string
  basis: {
    /** The chapter's scene ids, in order, when the job started. */
    sceneIds: string[]
    /** chapterKey() of the chapter's title, act and synopsis then. */
    chapterKey: string
  }
  /** Unwritten, non-blank scenes this list replaces (they go to the project trash on Accept). */
  replace: string[]
  scenes: GuidedPlannedScene[]
  /**
   * Ids of pending scene proposals of earlier chapters this one was planned on (Plan all remaining). Kept by main:
   * when one of them is accepted, its id is removed from this list; when one is rejected or replaced by a new plan,
   * its id is removed and `staleBasis` is set.
   */
  usedPending: string[]
  /** Set by main, e.g. 'Chapter 2's scene list it was planned on was not kept.'; null = fine. */
  staleBasis: string | null
}

export type GuidedOpenTarget =
  | { kind: 'wizard'; template: GuidedTemplateId; entryId: string | null; fieldId: string | null }
  | { kind: 'list'; template: GuidedTemplateId } // e.g. Characters, with Add
  | { kind: 'chapter'; chapterId: string | null; action: 'planChapters' | 'planScenes' | null }
  | { kind: 'scene'; chapterId: string; sceneId: string }

export interface GuidedCheckFinding {
  kind: 'gap' | 'contradiction'
  text: string
  /** Where the model said it is, as written ("Mara", "chapter 3"). */
  where: string
  /** Resolved on the PC; null = no Open button. */
  open: GuidedOpenTarget | null
}

export interface GuidedStoryCheck {
  id: string
  jobId: string
  at: string
  modelId: string
  findings: GuidedCheckFinding[] // at most 10
  warnings: string[]
}
```

- Written like `guided.json`: atomic (`writeBytesAtomic` into `.rulz/tmp`), path checked, unknown keys kept, writes
  serialized on the same per-project chain as `guided.json` (`GuidedStore`), LF with a trailing newline.
- Size limits (main refuses or cuts with a warning): 100 planned chapters (40 before 0.57.0), 12 planned scenes, title 200 characters,
  synopsis 4,000, beats 8,000, note 2,000.
- **A damaged `plan.json`** (it does not parse, or its format is newer) is never reset or written. The Chapter guide
  shows "The plan file is damaged" with **Show in folder**, and planning jobs, Accept and Reject are refused. The
  outline itself, editing it in the guide, Ready to write and the Editor keep working.
- **Pruning on read.** `prunePlan(plan, outline)` (pure) leaves out proposals that are already applied and proposals
  for chapters that no longer exist. `guided:get` returns the pruned plan; the pruned form is written with the next
  write. This covers a crash between the outline write and the proposal removal. **Applied** means:
  - chapters and scene lists: **any** of the proposal's keys is in the outline (an Accept with removed cards sends
    only some keys, but they land in one write);
  - redo (it has no keys): the chapter's title, act and synopsis equal the proposal's `chapter`. A redo whose text
    was edited before Accept is not pruned; its card shows the current text, and Accept or Reject clears it.

### 10.2 Channels, events and conflict rules

New and changed types live in `src/shared/guided.ts` (proposals, plan jobs, requests, results), the pure logic in a
new `src/shared/guidedPlan.ts` (synced to the phone), and the outline additions in `src/shared/novel.ts` and
`src/shared/novelOutline.ts`.

#### Outline compare-and-set (the S1 `projectPatch(…, expect)` precedent, applied to the outline)

```ts
// src/shared/novel.ts
export type OutlineExpect =
  | { scene: string; field: SceneField; value: unknown } // deep-equal (present, sticky are compared as lists)
  | { chapter: string; field: ChapterField; value: unknown }
  | { chapterScenes: string; sceneIds: string[] } // exact ids, in order

export type OutlineOp =
  | /* ...the existing ops... */
  /** Removes a blank scene (10.1); refused if not blank or if it is the chapter's last scene. */
  | { op: 'removeBlankScene'; sceneId: string }
  /** Removes a blank chapter with its blank scenes. */
  | { op: 'removeBlankChapter'; chapterId: string }

// NovelIpcInvoke
'novel:outlinePatch': (folder: string, ops: OutlineOp[], expect?: OutlineExpect[]) => NovelProjectState

// src/shared/novelOutline.ts
export const OUTLINE_CONFLICT_MESSAGE = 'This part of the outline was changed on another screen. It has been reloaded.'
export class OutlineConflictError extends Error {} // message starts with OUTLINE_CONFLICT_MESSAGE, then the detail
export function isOutlineConflict(message: string): boolean // for callers over IPC, which lose the class
export function checkOutlineExpect(outline: NovelOutline, expect: OutlineExpect[]): void // throws OutlineConflictError
export function isBlankScene(scene: NovelScene, words: number): boolean
export function isBlankChapter(chapter: NovelChapter, words: Record<string, number>): boolean
// applyOutlineOps(outline, ops, existingFiles, opts?: { nonEmptyFiles?: ReadonlySet<string> })
//   returns { outline, createdFiles, removedFiles }
```

- `NovelStore.outlinePatch(folder, ops, expect?)` runs `checkOutlineExpect` **inside `mutate`, on fresh data**,
  before `applyOutlineOps`, so the check and the write cannot be split by another change. When `mutate` retries
  after a disk change, it checks again. A failed check throws `OutlineConflictError` and writes nothing.
- For `removeBlank*`, the store reads the files those ops name before applying, and passes as `nonEmptyFiles` the
  ones that have words (the same word count as `words`) or an unsaved-edit journal. Such a target is not blank, and
  the whole patch is refused with `OutlineConflictError`. A file with no words but some bytes (only whitespace) is
  blank, so its scene is removed. After `outline.json` is written, the store deletes each `removedFiles` entry that
  is still 0 bytes. A whitespace-only file, a file that changed meanwhile, or one that cannot be deleted is left as
  an orphan and logged. Text, saved or journalled, is never deleted.
- **Guided over Editor.** Every guided Accept sends the expectations it was planned on: the scene ids for a scene
  list, the three chapter fields for a redo. An Editor change made after the plan is a conflict, and nothing is
  overwritten.
- **Editor over guided (the other way round).** Today the Editor's outline fields commit their whole value on blur
  (`DraftInput`, `DraftArea` in `ScenePanel.tsx`, rename in `OutlineTree.tsx`, the phone's `OutlineSheet.tsx`), with
  no check. In S2 every commit of a text or choice field (scene title, beats, pov, present, target length; chapter
  title, act, synopsis) sends `expect` = the value shown when editing began. So a stale Editor field can no longer
  write over a plan that was applied meanwhile.
  - On a conflict, the field keeps the author's text and shows "This changed on another screen" with **Use mine**
    (sends again, based on the new value) and **Discard mine**.
  - Adds, moves and deletes need no expectation: they address chapters and scenes by id.
- Older callers that send no `expect` behave as today.

#### Guided channels

```ts
export type GuidedPlanJobKind = 'planChapters' | 'redoChapter' | 'planScenes' | 'planAll' | 'storyCheck'

export type GuidedPlanJobRequest =
  | { kind: 'planChapters'; folder: string; count: number; note: string } // count 1-40
  | { kind: 'redoChapter'; folder: string; chapterId: string; note: string } // note required
  | { kind: 'planScenes'; folder: string; chapterId: string; count: number; note: string } // count 1-12
  | { kind: 'planAll'; folder: string; note: string }
  | { kind: 'storyCheck'; folder: string }

/** A separate type and event from S1's GuidedJob, so an S1 phone never receives a job it cannot read. */
export interface GuidedPlanJob {
  id: string
  folder: string
  kind: GuidedPlanJobKind
  chapterId: string | null
  status: GuidedJobStatus // as S1: queued | waiting | writing | done | stopped | error
  /** The current request's reply as it streams; after a reply that did not parse, the raw reply. */
  text: string
  /** planAll: chapters done of the chapters it set out to plan, and the chapter in progress. */
  progress: { done: number; of: number; chapterId: string | null } | null
  /** Proposals (or the Story check) this job has written so far. */
  proposalIds: string[]
  /** planAll: chapters whose reply could not be used. */
  failed: { chapterId: string; error: string; raw: string }[]
  error: string | null
  warnings: string[]
  startedAt: number
  endedAt: number | null
}

export type GuidedApplyRequest =
  | { folder: string; proposalId: string; kind: 'chapters'; chapters: GuidedPlannedChapter[] } // edited, in order; removed ones left out
  | { folder: string; proposalId: string; kind: 'redo'; chapter: GuidedChapterText }
  | { folder: string; proposalId: string; kind: 'scenes'; scenes: GuidedPlannedScene[]; force?: boolean }

export type GuidedApplyResult =
  | { ok: true; warnings: string[] }
  /** Already accepted or rejected (on another screen); the screen reloads the plan. */
  | { ok: false; reason: 'gone' }
  /** The outline changed since the plan; canForce: "Replace anyway" is possible (scene lists only). */
  | { ok: false; reason: 'conflict'; message: string; canForce: boolean }
  | { ok: false; reason: 'error'; error: string }

// GuidedGetResult gains:
//   plan: GuidedPlanFile | null      (pruned; null when the project is not a guided story)
//   planDamaged: string | null

export interface GuidedPlanChange {
  folder: string
  plan: GuidedPlanFile | null
  damaged: string | null
}

// GuidedIpcInvoke gains:
'guided:planJob': (req: GuidedPlanJobRequest) => GuidedPlanJob // refused while another model job runs
'guided:planJobs': (folder: string) => GuidedPlanJob[]
'guided:applyProposal': (req: GuidedApplyRequest) => GuidedApplyResult
'guided:dropProposal': (folder: string, proposalId: string) => void // Reject; idempotent
'guided:clearCheck': (folder: string) => void
// guided:abort and guided:dismiss take plan job ids too (ids are unique across both kinds).

// GuidedIpcEvents gains:
'guided:planJob': GuidedPlanJob
'guided:planChanged': GuidedPlanChange
```

- **Phone.** All the new channels go into `PHONE_GUIDED_CHANNELS`. `guided:planJobs`, `guided:dropProposal` and
  `guided:clearCheck` go into the registry's folder-first set, and `guided:planJob` and `guided:applyProposal` into
  `FOLDER_IN_REQUEST`. Both events go to the phone (`PhoneEventChannel`). Handlers are wrapped in `asPhone` and
  `runAs(owner)`, as in S1.
  - The phone edits the guide with the existing `novel:outlinePatch` (now with `expect`), `novel:deleteChapter`
    and `novel:deleteScene`, which it may already call.
  - An S1 phone ignores the two new events and the new `guided:get` fields.
  - An S2 phone on an S1 PC gets the refusal that `isGuidedRefusal` detects, and shows
    `GUIDED_PHONE_UPDATE_MESSAGE` in the Chapter guide.
- **Queue.** `guided:applyProposal`, `guided:dropProposal` and `guided:clearCheck` run on the per-project `serial`
  queue in `guided/ipc.ts`, which `saveDoc`, `start` and `setSetup` already use. Every `plan.json` read-modify-write,
  including a job storing its result, runs on `GuidedStore`'s per-project chain. So two writers never lose each
  other's proposal.
- **Accept, step by step** (main, `runAs(origin(owner))` so the other screens hear the outline change):
  1. Read `plan.json`. If the proposal is not there, return `gone`.
  2. Check the edited content: limits, only the proposal's own keys, each key at most once, and `pov`/`present` ids
     present in the bible (unknown ids are dropped with a warning). Resolve `missingPov`/`missingPresent` again
     against the current bible, so a character added meanwhile is linked.
  3. If an earlier try already wrote the outline, skip step 4. That is the case when any key of the request is in
     the outline (chapters, scene lists), or for a redo when the chapter's three fields equal the request's
     `chapter`.
  4. Build the ops with `planApplyOps(...)` (pure, in `guidedPlan.ts`) and call `novel.outlinePatch(folder, ops,
     expect)`. On `OutlineConflictError`, return `conflict`.
  5. Scene lists only, also after a skipped step 4: move each scene in `replace` to the project trash with
     `novel.deleteScene`. A scene is skipped, with a warning, if it is gone already or has words now
     (`projectState().words`, read just before).
  6. Remove the proposal from `plan.json`, plus every redo proposal for a chapter that no longer exists, and update
     the later proposals' `usedPending` (the accepted id leaves the list). Reject (`guided:dropProposal`), and a new
     plan for a chapter that replaces its pending one, also remove the id but set `staleBasis` on the later
     proposals that used it.
- **What each Accept sends:**
  | Proposal | Ops | Expect |
  | --- | --- | --- |
  | chapters | per kept item: `addChapter(key, sceneKey, title, index: null)`, `setChapter act`, `setChapter summary`; then `removeBlankChapter` for every chapter blank right now | none: adds go at the end, and the removal checks blankness itself; if a chapter stopped being blank meanwhile, the whole patch is refused and main retries once on fresh data without it |
  | redo | `setChapter` title, act, summary for that chapter only | the three fields equal `basis` |
  | scenes | per scene: `addScene(key, title, index: null, beats)`, then `setScene` pov, present, targetWords, `status: 'beats'`; then `removeBlankScene` for the chapter's blank scenes | `chapterScenes` = `basis.sceneIds`, and each `replace` scene's `beats` and `title` unchanged |
- **One chapter's redo touches only that chapter.** It produces `setChapter` ops for one chapter id, and the Accept
  check refuses it if those three fields changed since the job started. Other chapters, the order, and the scenes
  (including that chapter's own) are never in the ops.
- **Replace anyway** (`force: true`, scene lists only, offered when `canForce`): main bases the list on the chapter
  as it is now. Every unwritten non-blank scene goes to `replace`, blank scenes are removed, and the new scenes are
  added. It is refused when the chapter has a written scene (10.4).

### 10.3 AI jobs

All five run in main on the S1 engine (`GuidedRuns`, generalized so assist and plan jobs share its bookkeeping):

- gate holder `guided:<jobId>` for the whole job (refusal sentence "a guided writing step"), checked with
  `busyReason()` first;
- NovelStore owner `job:<jobId>`;
- the project's model (`project.modelId`, `ensure` if needed; not the continuity model);
- the project's adapters and sampling, with schema sampling as in S1 (`stop: []`, `avoidWords: []`, DRY and XTC
  off);
- thinking off (every `startGeneration` call already sends it);
- a JSON schema;
- the room check and the packer from S1 (`packStoryContext`), with a warning when entries were shortened or
  dropped.

A planning job writes only to `plan.json`, never to the outline or the bible. Prompts, schemas and parsers live in
a new desktop-only file, `src/shared/guidedPlanPrompts.ts`.

**Prompts reuse what S0 ran.** The system text is `systemText('outlineChapters' | 'outlineScenes', style, povTense)`.
The task sentences are the existing `taskText` wording, with guided lines added. The schemas are
`OUTLINE_CHAPTERS_SCHEMA` and `OUTLINE_SCENES_SCHEMA`, and the parsers are `parseOutlineChapters` and
`parseOutlineScenes`.

The guided jobs do **not** call `buildRequest`. Its chapter list shows the blank "Scene 1", and its entry scan keeps
only entries named in titles and notes, so a first plan would see almost no cast. Instead they build their context
as S1 does:
- the overview (protected);
- every bible entry, shortened first and then dropped;
- the chapter guide as text.

The style and the point of view go in only once, through `systemText`. The packer's style and `povTense` parts are
left empty, as S1 does for the style wizard.

For the story so far (Chapters up front), `collectSummaries` needs each scene file's hash. The engine adds
`readFile` (NovelStore's public method; `NovelTextFile.hash`) to the store slice `GuidedRuns` gets, and reads the
scene files of the earlier chapters only.

**Story size: the length gives defaults, and the author can set their own** (owner's decision, 2026-12-10).

| Length | Chapters | Scenes per chapter | Words per scene |
| --- | --- | --- | --- |
| Short story | 3 | 2 | 1,800 |
| Novella | 8 | 3 | 2,250 |
| Novel | 20 | 2 | 3,750 |

The numbers are stored in `guided.json`, in `setup`:

```ts
export interface GuidedSetup {
  planning: GuidedPlanning
  length: GuidedLength
  continuityModelId: string | null
  /** 0.61.0: the Planning model. null or missing = the Writing model (the project's modelId). */
  planModelId?: string | null
  /** S2. null or missing = the length's default. */
  chapters: number | null // whole number, 1-100 (1-40 before 0.57.0)
  scenesPerChapter: number | null // whole number, 1-12 (0.58.0: the min of sceneRange when one is stored)
  wordsPerScene: number | null // whole number, 300-10,000
  sceneRange?: { min: number; max: number } | null // 0.58.0, section 13: stored only when min < max
}

export const GUIDED_SIZE_LIMITS = {
  chapters: [1, 100],
  scenesPerChapter: [1, 12],
  wordsPerScene: [300, 10_000]
} as const

/** guidedPlan.ts: the three numbers per length (the table above). */
export function lengthDefaults(length: GuidedLength): { chapters: number; scenesPerChapter: number; wordsPerScene: number }

/** guidedPlan.ts: each number from setup, or the length's default when it is null or missing. */
export function storySize(setup: GuidedSetup): { chapters: number; scenesPerChapter: number; wordsPerScene: number }
```

- **Reading.**
  - `cleanSetup` / `parseGuidedStory` read a missing key, `null`, or a value that is not a whole number in range as
    `null`. Reading never fails over these keys, so an S1 file reads as "length defaults".
  - `DEFAULT_GUIDED_SETUP` gets the three keys as `null`.
- **Writing.**
  - `checkSetupPatch` accepts the three keys. Each must be `null` or a whole number within `GUIDED_SIZE_LIMITS`; any
    other value is refused with a sentence such as "Chapters must be a whole number from 1 to 100." It is never
    quietly clamped.
  - They are saved like length and planning: through the overview's `guided:saveDoc` `setupPatch` (now allowed to
    carry the three keys, still with `rev`), or through `guided:setSetup`. The `rev` rules of section 4 apply.
- **The form.** The **Story overview** wizard, on the desktop and the phone, shows three number fields under
  **Story length**, labelled Chapters, Scenes per chapter and Words per scene. Each shows the value from
  `storySize(setup)`.
  - **Picking a length** fills all three fields with that length's defaults and saves them as `null` (follow the
    length).
  - **Editing a number** saves it as that number. A number the author set is kept: it stays when other fields are
    saved, and it is overwritten only when the author picks a length again or edits the number.
  - A field the author set shows **Use default** (back to `null`).
  - The form refuses a value outside the limits before Save and names the limits.
  - On the desktop, the logic lives in `lib/guidedForm.ts`; on the phone, in `src/lib/guidedForm.ts`. The engine's
    `checkSaveDocRequest` allows the three keys in `setupPatch` for the overview only.
- **0.58.0.** Scenes per chapter became a range (From and To), for the story and for each chapter; see section 13.
  `storySize()` also returns `sceneRange` (its `scenesPerChapter` is the range's min), and the length presets are
  exact ranges (2-2, 3-3, 2-2), so a story that never set a range plans exactly as described here.
- **Use.**
  - Plan chapters sends `count = storySize().chapters`; Plan scenes and Plan all remaining send
    `count = storySize().scenesPerChapter`. The Plan dialogs show these numbers prefilled and may change them for
    that one run (`count` stays a request field, 1-40 and 1-12); the dialog's change is not saved to the setup.
    (0.58.0: Plan scenes may send `range` instead, and with neither the PC uses the chapter's range or the story's.)
  - `targetWords` on Accept is `storySize().wordsPerScene`, read on the PC at Accept time. A scene's target can still
    be changed per scene afterwards.
  - Ready to write and the checklist do not depend on the numbers.
- **Context.** S0 found that a whole scene of up to about 10,900 words fits the summary and state requests at 16k.
  At 10,000 words a scene fits at 16k with little room left, and S3's "scene too long for this model" outcome
  covers smaller contexts. The overview form shows a quiet note when `wordsPerScene` is above 6,000: "Long scenes
  need a model with a large context for continuity."

| Job | What goes in | Reply budget | Schema and parser | Result |
| --- | --- | --- | --- | --- |
| **planChapters** | Story context; the existing chapters, if any (title, act, synopsis; "keep them; the new chapters come after them"); the ending choice and text from the overview; the note; "Plan the whole story from beginning to end" when there are no chapters | `clamp(256 + 110 × count, 1024, 11264)` (cap 4096 before 0.57.0) | `OUTLINE_CHAPTERS_SCHEMA`, `parseOutlineChapters`; more than `count + 2` items are cut with a warning | One `GuidedChaptersProposal` (replaces an earlier pending one) |
| **redoChapter** | Story context; the whole chapter guide with "Chapter k (write this one again)" marked; the scene list of chapter k, if any; the note | 1,024 | `OUTLINE_CHAPTERS_SCHEMA` with `maxItems: 1`, `parseOutlineChapters`, first item | One `GuidedRedoProposal` for that chapter (replaces an earlier one) |
| **planScenes** | Story context; the chapter guide (every chapter's title and synopsis, this one marked); scene lists of earlier chapters, accepted or pending (the previous chapter in full, older ones as titles only, shortened first); with Chapters up front, the story so far (`collectSummaries` up to this chapter, from the scene files' hashes); the entry id list (`entryIdList`); the note; "Plan only this chapter; later chapters are listed so you do not use their events" | `clamp(256 + 220 × count, 1024, 3072)` | `OUTLINE_SCENES_SCHEMA`, `parseOutlineScenes`, then `resolveSceneRefs` on the PC (ids plus `missingPov` and `missingPresent`) | One `GuidedScenesProposal` (replaces an earlier pending one for that chapter) |
| **planAll** | planScenes for each chapter that still needs a list, in order | as planScenes, per chapter | as planScenes | One proposal per chapter, each **written as soon as it parses** |
| **storyCheck** | Story context; the chapter guide with scene beats (pending proposals left out) | 2,048 | New `STORY_CHECK_SCHEMA`: `{ findings: [{ kind: 'gap' \| 'contradiction', text, where }] }`, `maxItems: 10`; `parseStoryCheck` drops empty and duplicate findings and keeps at most 10 | `plan.json` `check` (replaces the last one) |

- **Plan all remaining.** It plans the chapters that are not blank, have no written scene, no planned scenes and no
  pending scenes proposal, in outline order.
  - Each request sees the earlier chapters' pending lists (that is what `usedPending` records).
  - After each chapter, it checks Stop.
  - If one chapter fails, it is listed in `failed` and the run goes on. Two failures in a row end the job with
    `error`.
  - **Stop or a failure at chapter k keeps the proposals for the chapters before k.** Pressing Plan all remaining
    again resumes, because planned and pending chapters are skipped.
  - Each chapter's list waits for the author's Accept. Nothing is applied by itself, because the owner wants every
    scene list approved, and Writing's rule is that an AI result waits for an accept.
- **Stop.** The current request is aborted. A single-request job stores nothing and ends `stopped`. Plan all
  remaining keeps what it stored.
- **Refusal or unreadable reply.** The job ends `error` with the raw text, nothing is stored, and the screen offers
  **Retry** (the same request). A reply with no JSON that reads like a refusal ("I can't", "I cannot", "I'm sorry"
  near the start) gets the message "The model declined to plan this. Try again, change the note, or use another
  model." A reply cut at its limit gets S1's "cut off" error.
- **Names not in the bible.**
  - Scene lists: a pov or present name that matches no entry is kept in `missingPov` / `missingPresent`. The card
    shows "Not in the story bible: Oskar" with **Add character**, which opens a new character form with the name
    filled in. On Accept the PC resolves the names again; names still unknown are left out and listed in the
    result's warnings.
  - Chapter synopses are free text and are not checked; Story check covers them.
- **Story check Open targets** (resolved on the PC, `resolveCheckTarget` in `guidedPlanPrompts.ts`):
  - "overview" or "story overview" → overview wizard;
  - "style" or "writing style" → style wizard;
  - an entry name, alias or id (`resolveEntryRef`) → that entry's wizard;
  - "chapter N" or a chapter title → that chapter in the guide;
  - "chapter N, scene M" → that scene.

  Anything else gets `open: null` (no Open button). Story check changes nothing. Its result survives a reopen until
  the next check or **Clear**, and the screen shows when it was made.
- **Planning style.** Plan all remaining is offered only with Everything up front. Plan scenes is offered for any
  chapter in both styles.
- **Chapters up front, the contract for S3.** When writing reaches a chapter for which
  `chapterPlanState(...) === 'unplanned'`, S3 starts `guided:planJob({ kind: 'planScenes', ... })`. Its prompt then
  includes the story so far from what was actually written. The resulting card is the same one; the chapter's first
  Q&A waits until it is accepted.

### 10.4 Approval flow

**Chapter state** (pure, `chapterPlanState(chapter, words)` in `guidedPlan.ts`). The first matching row wins:

| State | Meaning |
| --- | --- |
| `written` | At least one scene has words |
| `blank` | A placeholder chapter (10.1) |
| `planned` | Every scene has beats and none is blank |
| `unplanned` | Anything else |

A waiting proposal is a separate flag, `hasPendingScenes(plan, chapterId)`, shown as a "List waiting" chip. It never
changes the state, so a planned chapter with a pending "Plan scenes again" stays planned, and the Chapter guide
checklist item stays done.

**Proposal cards (desktop and phone):**

- A **Plan chapters** result is a list of cards: title, act and synopsis, all editable in place, with **Move up**,
  **Move down** and **Remove (X)** per card.
  - **Add these chapters** (primary) sends the edited list.
  - **Reject** drops it; **Try again** repeats the job with the same count and note.
  - A redo of a single card is not offered before Accept. Accepting is cheap, and every chapter can be redone in the
    guide afterwards.
- A **scene list** card per chapter shows each scene's title, beats, point of view (a picker over characters), who
  is present (chips), target length, Move, Remove, and **Add character** for a missing name.
  - **Accept** (primary), **Reject**, **Try again**.
  - When the chapter already has planned scenes, the card says "Replaces 3 planned scenes (they go to the project
    trash)."
  - When `chapterKey` differs from `basis.chapterKey`, it says "The chapter changed after this list was made."
  - When a proposal in `usedPending` was rejected or replaced, it says "Planned on a version of Chapter 2 you did not
    keep", with **Plan again**.
- A **redo** card sits under its chapter, showing the current and new title, act and synopsis, with **Use this**,
  **Reject** and **Try again**.
- Edits on a card stay on that screen until Accept, as in the Editor's ProposalCard. The S1 leave guard asks before
  leaving with edited cards. `plan.json` keeps the proposal as the model wrote it, so a reopen shows it unedited.

**The applied guide (outline)**, row by row:

- **Edit** in place (expect ops, 10.2).
- **Move** up or down (`moveChapter` / `moveScene`).
- **Remove**: `novel:deleteChapter` or `novel:deleteScene`, into the project trash, restorable. It asks first and
  names the written words, if any. The last scene of a chapter cannot be removed, as today.
- **Redo with a note**: chapter title, act and synopsis only. It is offered only while the chapter has no written
  scene; a written chapter's text is edited in the Editor.
- **Plan scenes** / **Plan scenes again**: offered only while the chapter has no written scene ("Chapter 3 already
  has written scenes; plan the rest in the Editor").
- **Add scene**.

**Kept on reopen:** the outline (it is the guide), pending proposals and the last Story check (`plan.json`). Lost on
reopen: unsaved card edits, and a running job (as in S1, jobs live in main; the outline and the proposals stored so
far stay).

### 10.5 Ready to write

Pure, in `guidedPlan.ts`:

```ts
export type GuidedReadyItemId = 'premise' | 'style' | 'character' | 'povTense' | 'chapter' | 'firstScenes'

export interface GuidedReadyItem {
  id: GuidedReadyItemId
  label: string
  done: boolean
  /** Why it is not done, in plain words; null when done. */
  why: string | null
  fix: GuidedOpenTarget
}

export interface GuidedReadiness {
  items: GuidedReadyItem[] // firstScenes only with planning 'full'
  ready: boolean // every item done
  /** Where Start writing goes: the first scene of the first chapter. */
  start: { chapterId: string; sceneId: string } | null
  /** Shown, never blocking: "2 scene lists wait for your approval". */
  pendingProposals: number
}

export function readiness(input: {
  state: Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'>
  docs: GuidedDocRef[]
  story: GuidedStory
  plan: GuidedPlanFile | null
}): GuidedReadiness
```

| Item | Done when | Fix it opens |
| --- | --- | --- |
| Premise written | The entry `story-overview` exists and its `premise` field (`bodyToForm(body, 'overview')`, `cleanValue`) is not empty | Overview wizard, field `premise` |
| Style done | `style.md` has text (as the S1 checklist) | Style wizard |
| At least one character | The checklist's Characters list has an entry | Characters list (with Add) |
| Point of view and tense set | `project.povTense.trim()` is not empty | Style wizard, field `pov` |
| At least one chapter | Some chapter is not blank, and the first chapter is not blank ("Chapter 1 is empty: plan it or remove it") | Chapter guide; with no chapters, the Plan chapters dialog |
| First chapter's scenes (Everything up front only) | The first chapter has at least one scene, none blank, every one with beats | Chapter guide at chapter 1, Plan scenes |

**Checklist changes** (`guidedChecklist` in `src/shared/guided.ts`):
- The first argument becomes `Pick<NovelProjectState, 'bible' | 'style' | 'outline' | 'words' | 'project'>`; a
  fourth argument `plan` is optional.
- **Chapter guide** is `done` when the "At least one chapter" rule holds and, with Everything up front, every
  non-blank chapter is `planned` or `written`. Otherwise it is `missing`, and `count` is the number of non-blank
  chapters.
- **Write** is `missing` until `readiness().ready`, then the new status `ready` (label "Ready"). `GuidedItemStatus`
  gains `'ready'`.

**Story check** is the optional AI item under the list: **Check my story**, then up to 10 findings, each with its
text and **Open** when it has a target.

**Start writing** is the view's primary button once `ready`; before that it is shown disabled with "Finish the
items above first". In S2 it opens the Write pane, which says "Scene-by-scene writing comes in the next update. Until
then, write in the Editor." with **Open in the Editor**. That button switches to the Editor view on
`readiness().start`. S3 replaces the pane.

### 10.6 Phone

The same screens, sized for a phone, in the Guided tab:

- **Chapter guide**: one card per chapter (title, act, synopsis, state chip), tap to expand into the scene list;
  edit in a bottom sheet; Move up and Move down in the card's menu.
- **Plan chapters**, **Plan scenes** and **Plan all remaining** in a sheet with the count and the note. The running
  job shows as a strip with **Stop**, and Plan all remaining shows "Chapter 3 of 8".
- **Proposal cards** as on the desktop, one field per row, scenes as stacked cards, **Add character** as a chip.
- **Ready to write** as a list with **Fix it** per item, **Check my story**, findings with **Open**, and **Start
  writing**, which opens the Write tab at `readiness().start`.
- Every action goes to the PC. The phone never builds plan ops itself: Accept sends the edited proposal, and direct
  guide edits send outline ops with `expect`. The phone's `lib/outlineOps.ts` beats and title edits gain `expect`
  too, which covers "the other way round" on the phone.

### 10.7 Who builds what

**Step 0, the contract (lands first, one builder, checked by the orchestrator before the others start).** The
engine builder owns:

- `src/shared/guided.ts`: the types and channels above, `PHONE_GUIDED_CHANNELS`, the `guidedChecklist` change.
- New `src/shared/guidedPlan.ts`: `lengthDefaults`, `chapterKey`, `chapterPlanState`, `hasPendingScenes`, `readiness`, `planApplyOps`,
  `prunePlan`, `parsePlanFile` and `serializePlanFile`. It imports only `novel.ts`, `novelOutline.ts`, `guided.ts`
  and `guidedTemplates.ts`.
- Story size: `GuidedSetup`'s three keys, `GUIDED_SIZE_LIMITS`, `DEFAULT_GUIDED_SETUP` and `cleanSetup` in
  `src/shared/guided.ts`; `lengthDefaults` and `storySize` in `src/shared/guidedPlan.ts`.
- `src/shared/novel.ts`: `OutlineExpect`, the two ops, and the `novel:outlinePatch` signature.
- `src/shared/novelOutline.ts`: blank rules, `checkOutlineExpect`, the conflict error and message, the new ops,
  `removedFiles`.
- `src/shared/phone.ts`: the event channels.
- `apps/rulz-writer-android/scripts/sync-shared.mjs`: add `guidedPlan.ts`, then run it, which rewrites the phone's
  `src/shared/*` copies.
- Tests: `tests/guided-plan.test.ts` and additions to `tests/novel-outline.test.ts`.

Then three builders in parallel. No file is shared.

| Builder | Owns | Tests |
| --- | --- | --- |
| **Engine** (main; high-risk: `src/main/novel/`) | `src/main/novel/store.ts` (`outlinePatch` with expect, `removeBlank*` file deletion), `src/main/novel/ipc.ts`, `src/main/guided/store.ts` (`plan.json` on the same chain; `checkSetupPatch` takes the three story-size keys), `src/main/guided/runs.ts` (shared bookkeeping, plan jobs, `guided:planJob` event), new `src/main/guided/planRuns.ts`, new `src/shared/guidedPlanPrompts.ts`, `src/main/guided/ipc.ts` (also `checkSaveDocRequest`: story-size keys in the overview's `setupPatch`), `src/main/phone/registry.ts`, `src/main/index.ts` (wiring and events) | `tests/guided-plan-store.test.ts`, `tests/guided-plan-runs.test.ts`, `tests/guided-plan-ipc.test.ts`, `tests/guided-plan-prompts.test.ts`, additions to `tests/novel-store.test.ts` |
| **Desktop** (renderer) | `stores/guided.ts` (panes, checklist inputs, plan state from `guided:get` and `guided:planChanged`), new `stores/guidedPlan.ts`, new `lib/guidedPlanView.ts` (card edit helpers, apply requests, Fix it routing), `components/writing/guided/` (`Checklist.tsx`, `GuidedView.tsx`, new `ChapterGuide.tsx`, `ChapterRow.tsx`, `ChaptersProposal.tsx`, `ScenesProposal.tsx`, `RedoCard.tsx`, `PlanDialog.tsx`, `ReadyToWrite.tsx`, `StoryCheck.tsx`, and `WizardForm.tsx` for the story-size fields), `lib/guidedForm.ts` (story-size fields: fill from the length, keep the author's numbers, Use default, limits), and for "the other way round" `stores/novel.ts` (`patch`/`setScene` with expect, conflict state), `components/writing/ScenePanel.tsx`, `OutlineTree.tsx`, `common.tsx` (`DraftInput`/`DraftArea` report the value editing began with) | `tests/renderer-guided-plan.test.ts` (logic in `lib/`), additions to `tests/renderer-novel.test.ts` |
| **Phone** (`apps/rulz-writer-android`) | `src/stores/guided.ts`, new `src/stores/guidedPlan.ts`, new `src/lib/guidedPlan.ts`, `src/components/GuidedTab.tsx` (also the overview's story-size fields), `src/lib/guidedForm.ts` (story-size logic, as on the desktop), new `src/components/guided/*` (chapter guide, cards, sheets, Ready to write, Story check), `src/lib/outlineOps.ts`, `src/components/OutlineSheet.tsx` and `src/stores/project.ts` (`patchOutline` passes `expect`; these are every caller of `setBeatsOps`, `renameSceneOps` and `renameChapterOps`) | The phone's test folder: plan view helpers, apply requests, expect ops, Fix it routing, old-PC refusal message |

Test list, by builder:

- **Contract**:
  - blank rules: the createProject placeholder, a renamed chapter, a 0-byte versus a non-empty file;
  - `checkOutlineExpect`: each kind, lists compared in order;
  - `removeBlank*`: refused when not blank, refused for a chapter's last scene, `removedFiles`;
  - `readiness`: each item and each `why`, Everything up front versus Chapters up front, blank first chapter;
  - `chapterPlanState`, `planApplyOps` for all three kinds (key ids, order, blank removal, expect);
  - `prunePlan` (applied and orphaned proposals);
  - `parsePlanFile`: damaged, newer format, unknown keys kept;
  - the checklist's new statuses;
  - story size: `lengthDefaults` for each length; `storySize` with `null`, missing and set values; `cleanSetup`
    reads an S1 file without the keys, and wrong values (0, 41, 2.5, text) as `null`; unknown setup keys still kept.
- **Engine**:
  - an expect conflict writes nothing, and the check runs again after a `mutate` retry;
  - a blank-file delete happens only at 0 bytes;
  - Accept is idempotent after a crash between the outline write and the proposal removal;
  - a redo changes one chapter only;
  - Replace anyway never touches a written scene;
  - Plan all: proposals stored one by one, Stop keeps the earlier ones, two failures end the run, a rerun skips
    planned and pending chapters, a later chapter's prompt includes earlier pending lists;
  - every plan job holds the gate and the project owner for its whole run and releases them on done, error and
    stop;
  - a parse failure, a refusal and a cut reply store nothing;
  - missing names are resolved again on Accept;
  - Story check targets resolve, unknown ones get no Open, at most 10;
  - a damaged `plan.json` is refused and never written;
  - phone folder checks on every new channel;
  - an S1 `GuidedJob` listener never receives a plan job;
  - story size: `checkSetupPatch` and `saveDoc` accept the three keys in range and `null`, and refuse 0, 41, 2.5 or
    text with a sentence (nothing written); a stale `rev` is refused; another wizard's `setupPatch` with them is
    refused; Accept uses the setup's `wordsPerScene` as read at Accept time; Plan jobs default `count` from
    `storySize`.
- **Desktop**:
  - card edits (move, remove, edit) build the right apply request;
  - a conflict keeps the card and offers Replace anyway only when `canForce`;
  - the Editor field conflict keeps the typed text (Use mine / Discard mine);
  - Fix it routing for each item;
  - Start writing is enabled only when ready;
  - story-size fields: picking a length fills the three numbers and saves `null`; an edited number is saved and kept
    when other fields are saved; Use default goes back to `null`; out-of-range values are refused before Save; an S1
    story shows the length's defaults; the Plan dialogs are prefilled from `storySize`.
- **Phone**: the same view logic and story-size field rules, `expect` on beats and title edits, and the "update the
  computer" message on an older PC.
- **Off-screen and real runs**: off-screen app run with a fake model, both planning styles; real-model run (owner's
  S2 plan): plan a 6-chapter story both ways, on the desktop and the phone.

### 10.8 Risks and open questions

Risks:

- **The new prompt texts were not in the S0 run.** Only the existing outline task texts and schemas were (valid
  10/10 with thinking off), so S2 keeps their wording and schemas and adds lines around them. Redo, story context
  and Story check are new and are judged in the S2 real-model run.
- **Long Plan all runs hold the model lock** for minutes (20 chapters at about 10-15 s each). Chat and Editor
  actions are refused meanwhile with the holder's sentence, and Stop is always shown.
- **The Editor field change (expect on blur)** touches working Writing code. On any failure other than a conflict,
  the field keeps its old behaviour (save without expect is not retried silently; the error is shown).

Owner's answers (2026-12-10):

1. **Story size:** the longer defaults in 10.3, and the author can set chapters, scenes per chapter and words per
   scene ("Story size", stored in `guided.json` `setup`).
2. **No Accept all:** each chapter's scene list is accepted on its own.
3. **Chapters with written scenes stay locked** from redo and from planning their scenes again in guided mode; they
   are changed in the Editor.

## 11. Stage S3: the scene loop

S3 adds the scene loop of plan 5.5 to 5.8 on the desktop and the phone (LLM Suite 0.54.0, Writer for Android 0.7.0):

- Q&A before each scene, and the scene plan card.
- Drafting that streams on both screens.
- Review with versions and tracked changes (the whole scene, a selected part, Write it again).
- **Approve**, then continuity saved automatically, with **Undo** and **Edit** per item.
- Next scene and next chapter, **Redo with the change**, and the **Changed since approval** mark.

Nothing in sections 1-10 changes except where this section says so. **Check before approve**, Reopen, Update
continuity, Story finished, Export and recording stay in S4; S3 only leaves the hooks named in 11.7.

**Owner's answers and orchestrator decisions (2026-12-10), applied below:**

- The continuity model takes turns with the writing model per scene (11.4); the cost is measured later.
- "Review the text it has" is the default for scenes written in the Editor (11.7).
- Continuity adds **every** new character, place, group and item it finds, each with Undo and Edit (11.5).
- Check is S4. S3 keeps only a hook (11.7).
- S3 has no real-model run. The off-screen app run with a fake model is a required deliverable; the real-model run
  is owed and listed in 11.10.
- One Opus engine builder in two checked phases (11.9).

**Lock order**, everywhere in this section:

1. the ipc per-project `serial` queue (10.2);
2. `GuidedStore`'s per-project chain;
3. NovelStore's project chain;
4. a scene's manuscript file lock (for the guarded continuity writes, 11.5);
5. the other file locks (outline, state, entries).

Nothing takes two of them in the other order. No job holds the `serial` queue or the GuidedStore chain while it
generates. A multi-step call (Write this scene, Approve, Undo) runs its steps **one after another, each with its own
locks, never one inside another** (for example, Approve's `withScene` step ends before its `saveFile` step
starts). That is why every multi-step call has a written replay rule.

### 11.1 Files

#### Layout

```
<project>/.rulz/guided/scenes/<sceneId>/
  index.json                  the scene's state; its own rev; rewritten on discrete steps only
  rounds/<roundId>.json       one Q&A round
  plans/<planId>.json         one scene plan
  versions/<versionId>.md     a finished version of the scene text (written once, never rewritten)
  versions/<versionId>.part   a version being drafted (appended while it streams)
  changes/<changeId>.json     tracked changes waiting for accept or reject
  continuity.json             the continuity record of the approval; its own rev
  continuity.damaged-<time>.json  a damaged record set aside by Stop continuity (at most 5)
  replies/r-<id>.txt          a continuity step's full raw reply, write-once (at most 10, 2 MB each)
```

- **Ids.** `<sceneId>` is the outline's scene id. A scene whose id does not match `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`
  gets no guided folder; its loop says "This scene's id cannot be used for guided writing. Write it in the Editor."
  Round, plan, version, change and item ids are `r-`, `p-`, `v-`, `x-`, `k-` plus 10 random characters
  (`[a-z0-9]`), checked by pattern before any path is built. Every path goes through `assertAppPath` and
  `realInside`.
- **Writes.**
  - `index.json`, `rounds/*`, `plans/*`, `changes/*`, `continuity.json` and finished `versions/*.md` are written
    with `writeBytesAtomic` into `.rulz/tmp`. Format: LF with a trailing newline; unknown keys kept.
  - A round, plan, version or change file is written once and never rewritten. The one exception is the round file
    (see the round format below).
  - `.part` files are appended (`fs.appendFile`) from a buffer flushed every 500 ms or 4 KB, whichever comes first.
    A crash loses at most half a second of text.
- **Scene writes run on GuidedStore's per-project chain**, inside a new NovelStore step
  `withScene(folder, sceneId, fn)`. That step runs `fn` on NovelStore's project chain after checking, on fresh data,
  that the scene is in the outline. `fn` touches only files under `.rulz/guided/scenes/<sceneId>/` and never calls
  another NovelStore method. So a scene delete (also on that chain) and a guided write can never interleave, and a
  write for a deleted scene is refused with "This scene is no longer in the outline." `.part` appends are the one
  exception: they run outside the chain, and the scene is protected by the busy rule in "Delete and restore" below.
  `withScene` is called under locks 1 and 2 only, never while a NovelStore lock (3 to 5) is held, and its `fn` never
  calls a store method that takes a lock.
- **Size limits.** Main refuses the input or cuts a model reply, with a warning:

  | Item | Limit |
  | --- | --- |
  | Version text | 200,000 characters |
  | Versions per scene | 100 (then: "This scene has 100 versions. Approve one, or remove the scene's guided folder.") |
  | Rounds per scene | 30 (since 0.115.0 checked when the job is asked for, before answers are stored and the model runs) |
  | Plans per scene | 60 (checked at the same moment) |
  | Pending changes per scene | 1 (a new change replaces the waiting one) |
  | Answer, extra note, change note | 4,000 characters each |
  | Plan text fields | beats 7 × 1,000, `where` / `mood` / `ending` 1,000, `mustInclude` / `avoid` 10 × 300 |
  | `index.json` | 256 KB |
  | `continuity.json` | 4 MB; the raw reply kept for a failed step is cut to 20,000 characters |
  | Continuity items per scene | new entries 60 (name 100 characters, description 2,000), tracked-state items 100; one summary and one chapter summary. Each item is at most about 6 KB with its `before`, `after` and `pending`, so a full record stays under about 1.2 MB, well inside the file limit (11.5, "Size") |

#### `index.json`

```ts
// src/shared/guidedScene.ts (synced to the phone)
export const GUIDED_SCENE_FORMAT = 1 // S3; S4 makes it 2 (12.1), and S3-shaped files are still written as format 1

export type GuidedSceneStep = 'questions' | 'plan' | 'drafting' | 'review' | 'approved'

export type GuidedVersionFrom =
  | 'draft' // drafted from the plan
  | 'again' // Write it again (plan + note)
  | 'change' // whole-scene tracked changes, accepted
  | 'part' // the selected part, accepted
  | 'edit' // typed by the author
  | 'file' // taken from the scene file (text written in the Editor)

export interface GuidedVersionMeta {
  id: string
  from: GuidedVersionFrom
  /** The version it was made from (change, part, edit); null for draft, again, file. S4 adds 'fix' (Check). */
  parent: string | null
  /** The plan it was drafted from (draft, again); null otherwise. */
  planId: string | null
  note: string
  modelId: string | null
  at: string
  /** 'stopped' = Stop, a cut reply or a crash; 'done' otherwise. */
  finish: 'done' | 'stopped'
  words: number
  /** hashText (cyrb53) of the text, made by main; screens only send it back. Not the scene file's byte hash. */
  textHash: string
  /** Drafting: beats written of beats planned; null for one-request drafts and non-drafts. */
  beats: { done: number; of: number } | null
}

export interface GuidedApproval {
  /** A new 'a-' id per approval; continuity.json belongs to it. */
  id: string
  versionId: string
  textHash: string
  /** The byte hash saveFile returned (NovelTextFile.hash), the same hash summaryOf uses. */
  fileHash: string
  at: string
}

export interface GuidedSceneIndex {
  format: number
  /** Rises on every write of this file. */
  rev: number
  sceneId: string
  createdAt: string
  step: GuidedSceneStep
  /** Q&A rounds, oldest first; the last one is the active round. */
  rounds: { id: string; at: string; submitted: boolean }[]
  /** Scene plans, oldest first. */
  plans: { id: string; at: string; from: 'ai' | 'change' | 'edit' | 'outline' }[]
  activePlan: string | null
  /** The plan written to the outline by Write this scene, with the outline values it wrote (for compare-and-set). */
  planSaved: { planId: string; beats: string; pov: string | null; present: string[]; targetWords: number | null } | null
  versions: GuidedVersionMeta[]
  activeVersion: string | null
  /**
   * Approve's base hash: the scene file's byte hash when the first version was made ('' = no file; an existing empty file has sha256 of no bytes).
   * guided:importFile sets it to the imported file's byte hash, so a version edited from the import approves
   * without a conflict. A forced Approve needs no update (the scene is approved after it).
   */
  fileBase: string | null
  /** Set before the manuscript write of an Approve, cleared after it (11.5). Carries the new approval's id. */
  approving: { approvalId: string; versionId: string; textHash: string; baseHash: string; at: string } | null
  approved: GuidedApproval | null
  /** Kept as written by a newer app (S4 adds `check` here); S3 neither reads nor drops unknown keys. */
  [unknownKey: string]: unknown
}
```

- The **pending change** (if any) is found by listing `changes/`. The **streaming version** is a `versions/*.part`
  file plus `step: 'drafting'`.
- `index.json` is written on these steps only: a round stored or submitted, a plan stored, Write this scene, a
  draft's start and end, a version added or selected, a change stored or decided, Approve's two writes, and a step
  change. Never per streamed token.

#### Rounds, plans, changes

```ts
export interface GuidedRound {
  id: string
  at: string
  jobId: string
  modelId: string
  /** "Here is what I plan for this scene". */
  recap: string
  questions: { question: string; suggestions: string[] }[] // up to 5, 2-3 suggestions each
  /** null until submitted. One per question, same order. */
  answers: GuidedAnswer[] | null
  /** "Anything else for this scene?" */
  extra: string
  submittedAt: string | null
  /** What the request was built from (11.6). */
  basis: GuidedBasisItem[]
  warnings: string[]
}

export type GuidedAnswer =
  | { kind: 'text'; text: string } // typed, or a tapped suggestion (its text)
  | { kind: 'youDecide' }
  | { kind: 'blank' }

export interface GuidedScenePlan {
  beats: string[] // 3-7
  pov: string | null // bible entry id
  present: string[] // bible entry ids
  missingPov: string | null // a name that matched no entry
  missingPresent: string[]
  where: string
  mood: string
  mustInclude: string[]
  avoid: string[]
  targetWords: number // 300-10,000
  ending: string
}

export interface GuidedScenePlanFile {
  id: string
  at: string
  from: 'ai' | 'change' | 'edit' | 'outline'
  jobId: string | null
  modelId: string | null
  /** The rounds whose answers it used (ai, change). */
  roundIds: string[]
  /** Change something: the author's note. */
  note: string
  plan: GuidedScenePlan
  basis: GuidedBasisItem[]
  warnings: string[]
}

/** Not `GuidedChange`: that name is S1's guided:changed event. */
export interface GuidedTrackedChange {
  id: string
  at: string
  jobId: string
  modelId: string
  kind: 'whole' | 'part' // S4 adds 'fix'
  baseVersionId: string
  baseTextHash: string
  note: string
  /** Paragraph replacements; `paragraph` is the 0-based index from paragraphSpans(base). part: one item. */
  edits: { paragraph: number; from: number; to: number; newText: string }[]
  warnings: string[]
}
```

- **The round file is the one file written twice**: first when the Q&A job stores it (answers `null`), then once
  when it is submitted. Once submitted it is never written again. A second submit of the same round (the other
  screen) is refused as `stale`; only an explicit **Use my answers** (`asNewRound`, 11.3) makes a new round file
  that copies the questions and holds the second screen's answers.
- **Missing parts.** A plan, round, change or version file that is missing or does not parse is listed as damaged
  ("This version could not be read") and cannot be selected, approved or used. The rest of the scene works.

#### Damaged index

An `index.json` that does not parse, has a newer `format`, or is over 256 KB blocks **that scene only**. Its loop
shows "The guided file of this scene is damaged" with **Show in folder** and **Open in the Editor**. Every changing
call for the scene is refused, and the file is never reset or written. `guided:scenes` lists the scene as
`damaged`, and the next-scene pointer stops there. Other scenes, the chapter guide and the Editor keep working.

#### Delete and restore

A scene or chapter delete carries the scene folders, and Restore brings them back.

- **What goes to the trash.** `NovelStore` gets a new option `guidedFiles(folder, sceneIds) → Promise<string[]>`,
  injected by `index.ts`. It lists the relative paths of every file under each scene's folder. `deleteScene` and
  `deleteChapter` add them to the same `trashThenWrite` call as the manuscript files, so one manifest holds both and
  the move stays all or nothing.
- **Trash rules (`trash.ts`).** `restoreFiles` also accepts a `from`, and a matching `inner` path, of exactly this
  form:
  `^\.rulz/guided/scenes/[A-Za-z0-9][A-Za-z0-9_-]{0,63}/(index\.json|continuity\.json|continuity\.damaged-[0-9]{8}T[0-9]{9}\.json|replies/r-[a-z0-9]{10}\.txt|(rounds|plans|changes)/[a-z]-[a-z0-9]{10}\.json|versions/v-[a-z0-9]{10}\.(md|part))$`
  Every other `.rulz` path stays refused. (Added after review: the damaged-record backup from Stop continuity
  (11.5) and the kept continuity replies (11.5, Size) must survive a delete and restore; test both.) `restoreTrash` takes the guided paths into its file locks like the others.
- **Restore when the folder exists.** Restore refuses when a target file exists, as today. A guided folder can only
  exist again for a restored scene id if something wrote it after the delete, which `withScene` prevents. So the
  existing refusal ("Cannot restore: ... already exists") stays, and nothing is merged.
- **Busy scenes.** A new option `sceneBusy(folder, sceneId) → string | null` (from `GuidedRuns`) is checked inside
  `deleteScene` and `deleteChapter`, under the project chain. While a guided job runs for the scene, the delete is
  refused with "A guided step is running for this scene. Stop it first." A job marks its scene busy **before** it
  checks that the scene exists, so either the delete sees it busy or the job sees the scene gone.
- **Guided work protects a scene** (it closes a hole in S2's guards). There are two sets, each with one definition,
  computed together by `guidedWork(folder, sceneIds) → Promise<{ started: Set<string>; drafted: Set<string> }>`:

  | Set | A scene is in it when its folder holds | Used for |
  | --- | --- | --- |
  | `drafted` | a version (`.md` or `.part`) or an approval | The chapter lock: `chapterPlanState(chapter, words, drafted?)` returns `written` for it, so redo and Plan scenes again are refused with S2's own sentence ("already has written scenes; plan the rest in the Editor"), which stays true because a version is written text |
  | `started` | anything in `drafted`, or a submitted round | Blank and delete guards: `removeBlankScene`, `removeBlankChapter` (`nonEmptySceneFiles`) and `deleteScene(..., { ifUnwritten })` treat it as not blank. `planApplyOps(input, started?)` never removes it: its `blank` filter (today the pure `isBlankScene`, `guidedPlan.ts` about line 410) skips started scenes, and a scene list whose replace set (or `force` set) holds a started scene is refused with "Scene 2 has answered guided questions, so it is not replaced. Delete it in the chapter guide first, or reject the list." A blank-looking placeholder with answers is therefore kept, and the Accept adds the new scenes after it, so no store refusal with other wording can come up |

  - The owner's rule (10.8 answer 3) is unchanged: only scenes with text lock a chapter. A scene with answers only
    does not lock its chapter, but it is never thrown away by an Accept.
  - Main passes both sets everywhere S2 calls these functions. So an S2 phone's Accept cannot trash guided work
    either.
  - `GuidedSceneSummary.started` (11.3) is the `started` test.
- **The three options never take a queue.** `guidedFiles`, `sceneBusy` and `guidedWork` run inside NovelStore's
  project chain, so they must not wait for the GuidedStore chain or the ipc `serial` queue (that would be the
  reverse of the lock order and could deadlock against a guided write waiting in `withScene`). `guidedFiles` and
  `guidedWork` read the scene folders straight from disk; `sceneBusy` reads `GuidedRuns`' in-memory jobs. This is
  safe because every scene-folder write except a `.part` append runs inside `withScene`, on the same NovelStore
  chain, and a scene with a `.part` being appended is busy.
- **Project delete** (Recycle Bin) takes `.rulz` with it, as today.

#### Migration

None.

- An S2 project has no `scenes/` folder: every scene reads as "not started", and a folder is created on the first
  guided action for that scene.
- `guided.json` stays format 1. It gains two optional `setup` keys: `autoQuestions: boolean | null` (null = on) and
  `draftMethod: 'beats' | 'whole' | null` (null = beats).
  - `cleanSetup` reads a missing or wrong value as `null`. `checkSetupPatch` accepts the two keys.
  - They are saved through `guided:setSetup` with `rev`.
  - An S2 computer refuses them as "not a guided story setting". A 0.7.0 phone then shows the update message
    (11.8).
- `plan.json` gains `synopses` entries (reserved in 10.1) when a chapter summary replaces a synopsis.
- **Nothing is written when a project opens.**

### 11.2 The scene loop as a state machine

**The rules live in one pure function in `guidedScene.ts`.** `sceneActions(view, job)` returns the actions allowed
now; both screens use it for their buttons. `checkSceneAction(index, action, liveJob)` is the same table for main,
which checks it again inside the scene chain before any write. The step is stored in `index.json`. A running job and
an Approve in progress are main's live state, not stored.

| From | Action | Who may start it | Checked on fresh data | Stored | To |
| --- | --- | --- | --- | --- | --- |
| not started (no folder) | **Start questions** (button, or automatic, 11.7) | either screen; main after the previous scene's continuity | scene in outline, id usable, not busy, gate free | `index.json` at job start; the round when the job ends | questions |
| not started | **Skip questions** | either screen | as above | the plan file when the job ends | plan |
| not started, file has words | **Review the text it has** | either screen | the file hash the screen saw | version `file`, `fileBase` | review |
| questions | **Ask me more** | either screen | `roundId` is the last round and not submitted | the answers (round written once more), then the new round when the job ends | questions |
| questions | **Show the scene plan** | either screen | as above | the answers, then the plan | plan |
| questions | **Use my answers** (after a `stale` submit) | the screen whose submit was refused | the round it answered is still the last round, and is submitted | a new round copying its questions, with this screen's answers, submitted; then the job the screen asked for | questions or plan |
| plan, or a newer round exists (the first screen's job already moved on) | Use my answers | | | Refused as `stale`; the typed answers stay in their boxes with **Copy** (they can be pasted into Change something or the next round) | unchanged |
| questions, last round submitted, no newer round or plan ("answers sent, nothing back": the job after a submit failed, was stopped, or the app closed) | **Retry** (`mode: 'retry'`) | either screen | `roundId` is that last submitted round | the round or plan when the job ends | questions or plan |
| questions | **Skip questions** | either screen | no job | the plan | plan |
| plan | **Edit** (Save on the card) | either screen | `basePlanId` is `activePlan` | plan file `edit` | plan |
| plan | **Change something** | either screen | `basePlanId` is `activePlan` | plan file `change` | plan |
| plan | **Ask more questions** | either screen | no job | a new round | questions |
| plan | **Write this scene** | either screen | `planId` is `activePlan`; the outline fields equal what the screen showed (11.3) | outline fields, `planSaved`, step `drafting`, a `.part` | drafting |
| drafting | **Stop** | either screen | the job id | the version, finish `stopped` | review; when no text came: plan for a first draft, review (previous active version) for Write it again |
| drafting | the job ends | main | | `.part` renamed to `.md`, the version's meta | review |
| review | **Approve** | either screen | `versionId` and its `textHash`; step `review`; no job; no approval | 11.5 | approved |
| review | **Edit**, Save as a new version | either screen | `baseVersionId` exists; step is not `approved` | version `edit`, made active | review |
| review | **Ask for changes**: the whole scene, or the selected part (one contiguous range) | either screen | `versionId` and `textHash` | a change file | review |
| review | Accept the tracked changes | either screen | `changeId` waits; its base version is unchanged | version `change` or `part`, made active; the change file is removed | review |
| review | **Write it again** | either screen | `planSaved` is set | a new version `again` | drafting, then review |
| review | Show another version | either screen | `versionId` exists | `activeVersion` | review |
| review | **Change the plan** | either screen | no job | step `plan` (versions kept) | plan |
| approved | continuity runs; **Retry continuity** / **Save continuity now** (one request, 11.5) | main, or either screen | the `approvalId` | `continuity.json` | approved |
| approved, continuity `blocked` or `damaged` | **Stop continuity for this scene** (11.5) | either screen | the `approvalId` | `continuity.json` (one write) | approved |
| approved, continuity `blocked` | Update continuity from the changed text | S4 | | | |
| approved | Undo or Edit an item | either screen | the item's `rev` | the pending op, the target, then the item (11.5) | approved |
| approved | Reopen | S4 | | | |
| review | Check | S4 | | | |

**Who.** "Either screen" means the window or a phone that holds the project open (folder rules in 11.3). A screen
never writes a guided file itself: every action goes to main.

**Busy.** While a job runs for the scene, every action on it except **Stop** is refused with "A guided step is
running for this scene." The gate allows one job on the whole computer anyway (section 3).

**Two screens at once.** Every changing call names the ids and hashes it was built on (the table's "Checked"
column). Main checks them inside the scene chain, in the same step as the write.

- A call whose ids no longer fit returns `{ ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE, view }`.
  The message is "This scene was changed on another screen. It has been reloaded."
- The screen shows the fresh view and keeps whatever the author typed (11.7).
- Adding a version never needs a rev, because it overwrites nothing. It is refused only once the scene is approved.

**What survives a crash or a restart.**

| Interrupted during | On the next read of the scene |
| --- | --- |
| A Q&A, plan or change job | Its result was not stored; the step is unchanged. Answers submitted with it stay submitted, so the screen shows "answers sent, nothing back" with **Retry** |
| Drafting | A `.part` with no live job is shown as a finished version marked "(stopped)", step `review`. It is renamed to `.md` (meta added, step written) by the next changing call on the scene, and only while no job owns the scene. A `.part` with no text is removed then, and the step goes back as Stop says (11.3) |
| Approve | 11.5, "Replay after a crash during Approve" (both writes) |
| Continuity | 11.5, "Replay": recorded items are finished without the model; the rest wait for **Retry continuity** |
| Undo or Edit | 11.5, "Undo and Edit": the pending op is settled from what the target holds |

**Reads never write**, so a read can never finalize a stream that is still running. There are three exceptions,
all started by the first `guided:scene` read of the scene after a restart, each as its own step on the `serial`
queue, in this order, and only while no live job owns the scene:

1. settling a leftover `approving` (11.5). An `approved` whose record is missing or does not match is not settled:
   it reads as continuity `damaged` and nothing is written until the author chooses Stop continuity;
2. settling pending Undo or Edit ops (11.5);
3. the continuity replay (11.5, "Replay"), because plan section 9 asks for it on the next load.

The read itself returns at once with the state on disk. The replay's result arrives as `guided:sceneChanged`.
Opening a project, and `guided:scenes`, write nothing.

### 11.3 Channels, events and conflict rules

The types live in `src/shared/guided.ts` (channels, events, results) and `src/shared/guidedScene.ts` (file formats
and pure logic). Both are synced to the phone.

```ts
// ---- what the screens read
/** 11.5: waiting (not run yet, or the model could not load), running, saved, partial, failed, blocked (scene changed
 * after approval), ended (the author stopped it for this scene; what was saved stays). damaged is worked out on
 * read for an approved scene whose record is missing, unreadable or for another approval; it is never stored. */
export type GuidedContinuityStatus = 'waiting' | 'running' | 'saved' | 'partial' | 'failed' | 'blocked' | 'ended' | 'damaged'

export interface GuidedSceneSummary {
  sceneId: string
  step: GuidedSceneStep | 'none'
  damaged: string | null
  /** Started (11.1): a version, a submitted round or an approval; counts as written for S2's guards. */
  started: boolean
  /** Words of the approved version, else of the active one; 0 when none. */
  words: number
  approved: { at: string; fileHash: string } | null
  /** The scene file's byte hash differs from approved.fileHash now (11.6). */
  changedSinceApproval: boolean
  continuity: GuidedContinuityStatus | null
  /** index.json rev and continuity.json rev: a screen ignores an event older than what it has. */
  rev: number
  continuityRev: number
}

export interface GuidedSceneList {
  /** Only scenes with a folder; a scene that is not listed is 'none'. */
  scenes: Record<string, GuidedSceneSummary>
  /** nextScene() (11.7); null when every scene of every non-blank chapter is approved, or a damaged scene blocks it. */
  next: { chapterId: string; sceneId: string } | null
  finished: boolean
}

export interface GuidedSceneView {
  folder: string
  sceneId: string
  chapterId: string
  /** null = not started (no folder). Settled in memory as 11.2 says (a leftover .part shows as a stopped version). */
  index: GuidedSceneIndex | null
  damaged: string | null
  rounds: GuidedRound[]
  /** The active plan, or null. */
  plan: GuidedScenePlanFile | null
  change: GuidedTrackedChange | null
  continuity: GuidedContinuityRecord | null
  /** Ids of round, plan, version or change files that could not be read. */
  damagedParts: string[]
  /** Saved items this scene's active round or plan was built on that have changed since (11.6). */
  staleBasis: GuidedStaleBasis[]
  /** The scene file now: byte hash, words, and whether the desktop has unsaved edits for it (journal). */
  file: { hash: string; words: number; journal: boolean }
  job: GuidedSceneJob | null
}

// ---- jobs
export type GuidedSceneJobKind = 'questions' | 'plan' | 'draft' | 'change' | 'continuity' // S4 adds 'check'

/** Answers of the active round, sent with the request that leaves the Q&A step. */
export interface GuidedSubmit {
  roundId: string
  answers: GuidedAnswer[]
  extra: string
  /**
   * Use my answers: `roundId` was already submitted by another screen. Main then stores a new round that copies
   * that round's questions with these answers (refused as stale if `roundId` is no longer the last round).
   */
  asNewRound?: boolean
}

interface SceneRef {
  folder: string
  sceneId: string
}

export type GuidedSceneJobRequest =
  /** first: the first round. more: Ask me more (submit = the active round). retry: after "answers sent, nothing back"
   * (roundId = the last, submitted round). redo: Redo with the change (replaces the active, unsubmitted round). */
  | (SceneRef & { kind: 'questions'; mode: 'first' })
  | (SceneRef & { kind: 'questions'; mode: 'more'; submit: GuidedSubmit })
  | (SceneRef & { kind: 'questions'; mode: 'retry' | 'redo'; roundId: string })
  /** answers: Show the scene plan. retry / redo: from the submitted rounds, roundId = the last round.
   * skip: Skip questions. change: Change something. */
  | (SceneRef & { kind: 'plan'; mode: 'answers'; submit: GuidedSubmit })
  | (SceneRef & { kind: 'plan'; mode: 'retry' | 'redo'; roundId: string | null; basePlanId: string | null })
  | (SceneRef & { kind: 'plan'; mode: 'skip' })
  | (SceneRef & { kind: 'plan'; mode: 'change'; basePlanId: string; note: string })
  /** Write it again (Write this scene is guided:writeScene). */
  | (SceneRef & { kind: 'draft'; planId: string; again: { note: string } })
  | (SceneRef & {
      kind: 'change'
      versionId: string
      textHash: string
      scope: 'whole' | 'part'
      note: string
      /** part: one contiguous range, offsets in the version text. */
      range?: { from: number; to: number }
    })
  /** Retry continuity and Save continuity now (Approve starts the first run itself). */
  | (SceneRef & { kind: 'continuity'; approvalId: string })

/** Separate from GuidedJob and GuidedPlanJob, so an S1 or S2 phone never receives one. */
export interface GuidedSceneJob {
  id: string
  folder: string
  sceneId: string
  kind: GuidedSceneJobKind
  status: GuidedJobStatus
  /** Drafting: the version being written. */
  versionId: string | null
  /** Drafting beat by beat: "Beat 2 of 5". */
  progress: { beat: number; of: number } | null
  /** Characters received so far for the current request (structured replies are not streamed as text). */
  chars: number
  /** Drafting only: the text added since the previous event, at offset `from` of the version text. */
  stream: { versionId: string; from: number; text: string } | null
  /** After a reply that did not parse or a refusal: the raw reply, cut to 20,000 characters. */
  raw: string | null
  error: string | null
  warnings: string[]
  /** What it stored. */
  result: { roundId?: string; planId?: string; versionId?: string; changeId?: string; approvalId?: string } | null
  /** The job main starts after this one under the same hold (continuity, then the next scene's questions). */
  then: { kind: GuidedSceneJobKind; sceneId: string } | null
  startedAt: number
  endedAt: number | null
}

// ---- results of every changing scene call
export type GuidedSceneConflictCause =
  | 'outline' // the scene's plan fields were changed in the Editor or on another screen
  | 'file' // the scene file changed since the draft began (Approve) or since the screen read it (import)
  | 'journal' // the desktop has unsaved edits of the scene file
  | 'changed' // a continuity item's target changed since it was saved (Undo, Edit)
  | 'blocked' // continuity is blocked: the approved scene changed (11.5); the screen offers Stop continuity

export type GuidedSceneResult =
  | { ok: true; view: GuidedSceneView; job: GuidedSceneJob | null; warnings: string[] }
  | { ok: false; reason: 'stale'; message: string; view: GuidedSceneView }
  /** The gate, another job on this scene, or the project is busy; nothing was stored. */
  | { ok: false; reason: 'busy'; message: string }
  | { ok: false; reason: 'gone'; message: string }
  | { ok: false; reason: 'damaged'; message: string }
  | {
      ok: false
      reason: 'conflict'
      cause: GuidedSceneConflictCause
      message: string
      view: GuidedSceneView
      /** cause 'file': the scene file now. */
      disk?: { hash: string; words: number; text: string }
      /** Approve: "Use this version" (force) is possible (cause 'file' only). */
      canForce: boolean
    }
  | { ok: false; reason: 'error'; error: string }

// ---- GuidedIpcInvoke gains
'guided:scenes': (folder: string) => GuidedSceneList
'guided:scene': (folder: string, sceneId: string) => GuidedSceneView
/** A version's text; `from` = only the text after that offset (catch-up while streaming). */
'guided:versionText': (folder: string, sceneId: string, versionId: string, from?: number) =>
  { text: string; from: number; length: number; live: boolean; textHash: string | null }
'guided:sceneJob': (req: GuidedSceneJobRequest) => GuidedSceneResult
'guided:sceneJobs': (folder: string) => GuidedSceneJob[]
/** Saves the plan to the outline, then starts the draft. `shown`: the outline fields the screen showed. */
'guided:writeScene': (req: { folder: string; sceneId: string; planId: string; shown: GuidedOutlineShown }) => GuidedSceneResult
'guided:savePlan': (req: { folder: string; sceneId: string; basePlanId: string; plan: GuidedScenePlan }) => GuidedSceneResult
'guided:saveVersion': (req: { folder: string; sceneId: string; baseVersionId: string; text: string }) => GuidedSceneResult
'guided:selectVersion': (req: { folder: string; sceneId: string; versionId: string }) => GuidedSceneResult
/** Accept some of a change's edits (indexes into edits); [] = reject it all. */
'guided:decideChange': (req: { folder: string; sceneId: string; changeId: string; accepted: number[] }) => GuidedSceneResult
'guided:importFile': (req: { folder: string; sceneId: string; fileHash: string }) => GuidedSceneResult
/** Change the plan (review → plan). */
'guided:backToPlan': (req: { folder: string; sceneId: string; versionId: string | null }) => GuidedSceneResult
'guided:approve': (req: { folder: string; sceneId: string; versionId: string; textHash: string; force?: boolean }) => GuidedSceneResult
/** Continuity is blocked or damaged (11.5): stop the rest; saved items stay. */
'guided:stopContinuity': (req: { folder: string; sceneId: string; approvalId: string }) => GuidedSceneResult
'guided:undoItem': (req: { folder: string; sceneId: string; approvalId: string; itemId: string; itemRev: number }) => GuidedSceneResult
'guided:editItem': (req: { folder: string; sceneId: string; approvalId: string; itemId: string; itemRev: number; value: GuidedItemEdit }) => GuidedSceneResult
// guided:abort and guided:dismiss take scene job ids too (ids are unique across all guided jobs).

// ---- GuidedIpcEvents gains
'guided:sceneJob': GuidedSceneJob
'guided:sceneChanged': { folder: string; sceneId: string; summary: GuidedSceneSummary | null } // null = folder gone
```

`GuidedOutlineShown` is `{ beats: string; pov: string | null; present: string[]; targetWords: number | null }`.
`GuidedItemEdit`, `GuidedContinuityRecord` and `GuidedStaleBasis` are in 11.5 and 11.6.

#### Ownership, queue and checks

- **Phone.** Every new channel goes into `PHONE_GUIDED_CHANNELS`.
  - `guided:scenes`, `guided:scene`, `guided:versionText` and `guided:sceneJobs` go into the registry's
    folder-first set. Every other new channel goes into `FOLDER_IN_REQUEST`.
  - Both events go to the phone (`PhoneEventChannel`, `PHONE_EVENTS`).
  - Handlers are wrapped in `asPhone` and `runAs(owner)`. Every write main makes for a phone carries the phone's
    origin, as in S2, so the window hears it.
  - A phone may stop or forget only the jobs of projects it holds (`holds`, as now).
- **Guided events go only to phones that hold the project.** Today `PhoneServer.send` (`src/main/phone/server.ts`)
  sends every allowed event to every connection. Guided events carry story text and raw replies, so S3 adds a
  filter:
  - `PhoneServer.send(channel, payload, folder?)` takes the event's folder. When it is given, the event goes only to
    connections whose `owner` passes the registry's `ownsProject(owner, folder)`, checked **per event**.
  - Every guided event is sent with its folder: the new `guided:sceneJob` and `guided:sceneChanged`, and the
    existing S1 and S2 events `guided:job`, `guided:changed`, `guided:planJob` and `guided:planChanged` (each
    payload already has `folder`). This is in engine phase 1.
  - The other events (`novel:changed`, `writing:job`, the Adventure events) keep today's behaviour.
  - A phone that closes the project, or loses its hold mid-stream, gets no further chunks. If it opens the project
    again, it catches up: `guided:versionText` (below) for a stream, and `guided:jobs` / `guided:planJobs` /
    `guided:get` as S1 and S2 phones already do when they open a project. So a 0.6.0 phone loses nothing it needs.
- **Queue.** Every changing call runs on the ipc per-project `serial` queue. Its writes are steps of their own
  (11.1 "Lock order"): `withScene` steps on the GuidedStore chain, and store calls such as `outlinePatch`,
  `saveFile` or a guarded continuity write, one after another and never nested. A job stores its results on the
  GuidedStore chain inside `withScene`, and checks Stop inside that step, as S2's `updatePlan` does: a stopped job
  stores nothing.
- **Write this scene, step by step.** It runs in two steps:
  1. `outlinePatch` writes the plan's fields, with expect = `shown`.
  2. `withScene` sets `planSaved`, step `drafting` and the `.part`, then the draft job starts.

  A crash between the two leaves the outline holding the plan and the step `plan`. Pressing Write this scene again
  passes, because the screen now shows the new outline values.
- **Compare-and-set, by what each call names:**

  | Call | Refused as `stale` unless | Other conflict |
  | --- | --- | --- |
  | `sceneJob questions more`, `plan answers` | `submit.roundId` is the last round and not submitted; with `asNewRound`: it is the last round and **is** submitted | |
  | `sceneJob questions` / `plan` `retry` | `roundId` is the last round, it is submitted, and nothing newer (round or plan) exists | |
  | `sceneJob questions redo` | `roundId` is the last round and not submitted | |
  | `sceneJob plan change` / `redo`, `savePlan` | `basePlanId` is `activePlan` | |
  | `writeScene` | `planId` is `activePlan` | `outline`: the scene's beats, pov, present and target are not `shown` (compare-and-set inside `outlinePatch`) |
  | `sceneJob draft` (again) | `planId` is `planSaved.planId` | `outline`: the outline no longer holds `planSaved`'s values |
  | `sceneJob change`, `approve` | the version exists, is readable, and its `textHash` matches | Approve: `file`, `journal` (11.5) |
  | `sceneJob continuity` | `approvalId` is the current approval | `blocked` (11.5) |
  | `stopContinuity` | `approvalId` is the current approval and its continuity is `blocked`, `damaged`, `failed` or `partial` (not `running`) | |
  | `decideChange` | the change exists and its base version is the active version | |
  | `importFile` | not approved | `file`: the file's byte hash is not `fileHash` |
  | `saveVersion`, `selectVersion` | the base version exists; not approved | |
  | `backToPlan` | step is `review` and `activeVersion` is `versionId` | |
  | `undoItem`, `editItem` | `approvalId` is the current approval and `itemRev` is the item's rev | `changed` (11.5) |

  `index.json`'s `rev` is never sent by a client: as in `plan.json`, it orders events and reloads only. A screen
  drops an event whose `rev` is lower than the one it shows.
- **Late answers.** A screen drops any result or event whose folder is not the open project, or whose scene or job
  is not the one it shows (11.7).

#### Streaming

- **Main's side.** While drafting, main appends the text to the job's buffer and to the `.part` file (11.1). It
  sends `guided:sceneJob` at most every 250 ms (the S1 throttle). Each event carries only the text added since
  the previous event, at offset `from`. Status changes go out at once.
- **The screen's side.** It keeps the version's text so far.
  - When `stream.from` equals the length it has, it appends the text.
  - When `from` is larger (it missed an event, the window reloaded, the phone reconnected), it calls
    `guided:versionText(folder, sceneId, versionId, haveLength)` and appends what comes back.
  - When `from` is smaller, it keeps only the part beyond what it has.
  - On opening a drafting scene, it reads the whole text first, then follows the events.
- **Where catch-up reads come from.** `guided:versionText` answers from the live job's buffer while the job runs,
  then from the `.part` or `.md` file. `live` says which. `textHash` is set for a finished version only.
- **Phone reconnect.** It calls `guided:sceneJobs` and `guided:scene` again, as it does for `writing:jobs` today, and
  then catches up as above.
- **Stop.** `guided:abort(jobId)` aborts the current request; the grace timer of `startGeneration` applies. The text
  so far becomes a finished version with `finish: 'stopped'`, made active, and the step goes to `review`. If no text
  came at all, the `.part` is removed. The step then goes back to `plan` when the scene has no other version, and
  to `review` with the previous active version for Write it again.

### 11.4 AI jobs

#### What every scene job does

Scene jobs run in main on the S1/S2 engine. `GuidedRuns` keeps the bookkeeping; the scene jobs live in a new
`src/main/guided/sceneRuns.ts`, and continuity in `src/main/guided/continuity.ts`. Each job:

- marks its scene busy (11.1), then checks that the scene exists;
- holds the gate `guided:<jobId>` for its whole run, after asking `busyReason()` first;
- holds the NovelStore owner `job:<jobId>`;
- sends thinking off (every `startGeneration` call already does), with the project's adapters and sampling, and with
  the schema sampling of S1 for structured replies.

**Models.** (0.61.0: two models.) A story has a **Planning model** (`setup.planModelId`) and a **Writing model** (the
project's `modelId`, which plain Writing mode uses too). Each guided job loads the model its slot names by itself; the
owner never visits the load page.
- **Writing model: scene prose only.** Drafting and writing a scene again, and the tracked-change jobs that rewrite
  scene text. The writing sample of the style wizard is prose in the story's voice, so it also uses the Writing model.
- **Planning model: everything else.** The bible wizards, act, chapter and scene planning, the scene questions and
  the scene plan, Story check and Check before approve, and continuity.
- **Continuity** runs on `setup.continuityModelId`, else the Planning model, else the project's model.
- **No Planning model** (`planModelId` null or missing, or equal to the Writing model): one model for everything,
  exactly as before 0.61.0, with no keep or unload logic.
- **No Writing model chosen.** With a Planning model set and a project that has no model, a Writing-model job is refused
  with "Choose a Writing model for this story. With a separate Planning model, the active model could be the Planning
  model." (the newest loaded model is never used for prose then). A Planning job always names its model.
- **Adapters and sampling.** The project's sampling goes to every request. The project's adapters (strengths for the
  Writing model) go to the Writing model's requests only; the Planning model's requests carry none. (A request that
  names an adapter the model did not load would be ignored by the server, not fail; this keeps the Planning model's own
  adapters at their own strengths.)
- **Loading.** Models are loaded with `models.ensure(id, 'writing')`, with that model's saved Writing load settings.
  One helper (`src/main/guided/twoModels.ts`) is used by all three load sites (the assist jobs, the plan jobs and the
  scene jobs). When the other model of the pair (the partner) is ready on this PC and the one to load is not:
  - the helper asks for a memory estimate of the new model with the partner counted as staying loaded;
  - only the verdict "fits" keeps the partner (`ensure` gets `keep: [partner]`, so "Unload the previous model" leaves
    it loaded). "Tight", "partial" and "unknown" unload the partner first, whatever the setting says;
  - a partner that is in use right now is never unloaded: it is kept and the job gets a warning naming it;
  - a partner on a vast.ai rental or at OpenRouter is never unloaded and never counted, and a job never starts a model
    on a rental;
  - every other loaded model is treated as before: the "Unload the previous model" setting decides.
- **Last pair.** The app remembers the pair of models that was last **used** (the setting `guidedModels`,
  `src/main/guided/lastModels.ts`), and a new guided story starts from it.
  - **When it is noted.** Every guided job, right after it has read the story's setup and the project it runs with,
    notes that story's Planning model and the project's Writing model, in the order the jobs run (they take turns at the
    model gate). The note is made at once with the values in hand and never delays or fails the job.
  - **What does not write it.** Changing a setup or a project's model, or starting a story.
  - **Missing models.** A story with one model (no Planning model, or the same one) is remembered as having no Planning
    model; a project with no Writing model is remembered as having none.
  - **A new story, Writing model.** When the project has no model, main sets the remembered Writing model, and only if
    the project still has none at the moment of the write (a model chosen meanwhile is never replaced).
  - **A new story, Planning model.** Main then reads the project again and fills the remembered Planning model only when
    the start request gave none, the project now has a Writing model, and the remembered Planning model is a different
    model still in the library.
  - If setting the Writing model fails, the story starts without a Planning model and the failure is logged.
- **Phone.** A computer that knows two models says `twoModels: true` in `guided:get`; a phone shows the Planning model
  choice only then, because an older computer refuses the unknown setup key.
- **A load that fails, or Stop during a load.** `startLoad` unloads the previous model **before** the new one is
  ready, and the plan-job code checks Stop only after `ensure` returns. S3 defines the outcome:

  | Case | Job ends | Scene and continuity | Gate, holds, `then` |
  | --- | --- | --- | --- |
  | The writing model fails to load (questions, plan, draft, change) | `error`: "The project's model could not be loaded: <reason>. Load it in LLM Suite, then Retry." (with two models: "The story's planning model ..." or "The story's writing model ...") | Nothing stored; the step is unchanged; the screen shows **Retry** (submitted answers stay submitted) | The gate and the NovelStore hold are released, and the busy mark cleared, in `finally`. No `then` |
  | The continuity model fails to load | `error` with the same sentence for the continuity model | Continuity stays `waiting` with the reason and **Save continuity now**. The scene stays approved, and nothing was generated or written | Released. `then` (the next scene's questions) is **not** started; the screen offers **Start questions** |
  | Stop arrives while a model loads | `stopped` as soon as `ensure` returns or fails; the request is never sent | As the load-failure rows: nothing stored; continuity stays `waiting` | Released. No `then`. The newly loaded model stays loaded |

  The previous model is not reloaded after a failed load: the screen says which model is loaded now, if any.
- "Too long for this model" is always measured against the model that runs the request. The job loads that model
  first, then builds its `RunContext` with that instance's `contextLength`, token counter and template overhead,
  as `WritingRuns` does for the project's model.

**Context: the request is built the way S0 built it.**
- The job builds a `RunContext` from the store, as `WritingRuns.executeInner` does: project state, every scene
  file's hash, the facts, and the previous scene's text. Then it calls `fitRequest`. So the Q&A sees what the draft
  will see (plan section 4), and the existing assembler decides what is shortened or dropped first. Every
  `result.dropped` line becomes a job warning ("3 story entries were shortened to fit the context.").
- **One change to `novelRun.ts`**, owned by the contract: `RunContext` gains `guided?: { task: string; system:
  NovelAction }`. With it, `buildRequest` uses that task text instead of `taskText(action)`, and
  `systemText(guided.system, ...)` instead of `systemText(action, ...)`. Everything else is unchanged.
  - S0 swapped the `## Your task` section **after** fitting. S3 swaps it **before** fitting, so the task text is
    counted and the context check is exact.
  - The desktop and the phone never set it.
- **The reply budget.** The job passes `project` with `budget.replyTokens` set to the job's own reply budget (the
  table below), so `buildRequest` reserves exactly that much room for the reply.
- The prompts, schemas and parsers live in a new desktop-only file, `src/shared/guidedScenePrompts.ts`. It copies
  the S0 wordings from `_research/guided-s0/guided-prompts.ts`: `qaTask`, `QA_SCHEMA`, `parseQa`, `planTask`,
  `PLAN_SCHEMA`, `parsePlan`, `newEntitiesTask`, `NEW_ENTITIES_SCHEMA`, `parseNewEntities`, `changeTask`,
  `CHANGE_SCHEMA`, `parseChange` and `extractJson`. The S0 wording is kept, and lines are only added around it.

| Job | Vehicle: `action` and context | Task (system text) | Reply budget | Schema and parser | Stores |
| --- | --- | --- | --- | --- | --- |
| **Questions** | `draftScene`, the scene, `text: ''`, `previousText` = the previous scene's file text | `qaTask(5)`; `more` and `retry` add "Questions already asked, with the author's answers:" and every submitted round (`summarizeScene`) | 1,536 | `QA_SCHEMA(5)`, `parseQa` | a round |
| **Scene plan** | as Questions | `answers`, `retry`, `redo`: `planTask(answers)` over every submitted round of the scene (You decide → "(left to you)"), plus "Anything else: ..." for the extra boxes. `skip`: `planTask([])` with "No questions were asked: plan from the beats and the story so far." `change`: the current plan as text and "Change only what this note asks: <note>" (`summarizeScene`) | 1,536 | `PLAN_SCHEMA`, `parsePlan`; then `resolveSceneRefs` for pov and present (unknown names go to `missingPov` / `missingPresent`) | a plan file |
| **Draft, beat by beat** (default) | beat 1: `draftScene` on an outline copy whose scene has `beats = beatText(plan, 0)` and `targetWords = perBeat`, `previousText` as above. Beat k > 1: `continue`, `text` = the draft so far, cursor at the end, `beats = beatText(plan, k - 1)` | the existing `draftScene` / `continue` task texts | `clamp(ceil(perBeat / 0.6), 512, 4096)`, so `continue`'s "about N words" (`targetWordsFor`) asks for `perBeat` words | prose, `finishText` | `.part`, then a version |
| **Draft, one request** (`draftMethod: 'whole'`) | `draftScene` with the outline as written by Write this scene | `draftScene` | `min(ceil(target × 1.6), 16384)` | prose | as above |
| **Write it again** | as the draft method, with `note` | as the draft (`taskText` adds "The author's note: ...") | as the draft | prose | version `again` |
| **The whole scene** (tracked changes) | `draftScene`, `text: ''` (the card, story so far and entries; no prose part) | `changeTask(paragraphs, note)`; the scene text is inside the task (`summarizeScene`) | `clamp(ceil(sceneTokens × 0.6) + 256, 2048, 8192)` | `CHANGE_SCHEMA`, `parseChange`; edits whose `newText` equals the paragraph are dropped | a change file |
| **The selected part** | `rewrite`, variant `custom`, `text` = the version, `selection` = the one contiguous range (widened to whole paragraphs) | existing `rewrite` | `clamp(ceil(selectionTokens × 2), 512, 4096)` | prose, `finishText` | a change file with one edit spanning the range's paragraphs |
| **Continuity: scene summary** | `summarizeScene`, `text` = the approved text | existing | 1,024 | `SUMMARY_SCHEMA`, `parseSummary` | 11.5 |
| **Continuity: new entries** | `updateState`, `text` = the approved text | `newEntitiesTask(known)`, where known = every entry's name and aliases (`summarizeScene`) | 2,048 (every new entity is kept, so the list can be long; a cut reply is a failed step, not a partial list) | `NEW_ENTITIES_SCHEMA`, `parseNewEntities` | 11.5 |
| **Continuity: tracked state** | `updateState` | existing | `max(2048, project replyTokens)` (S0) | `UPDATE_STATE_SCHEMA`, `parseUpdateStateReplyResult`, `resolveStateChanges` | 11.5 |
| **Continuity: chapter summary** | `summarizeChapter`, after the scene summary is in the outline | existing | 1,024 | `SUMMARY_SCHEMA` | 11.5 |
| **Next chapter's scene list** (Chapters up front) | S2's `planScenes` job, unchanged (10.3 "the contract for S3") | | | | a `plan.json` proposal |

#### Beats and target length

- `planToBeats(plan)` (pure, `guidedScene.ts`) writes the numbered beats, then the labelled lines "Where:", "Mood:",
  "Must include:", "Avoid:" and "Ending:" (lists joined with "; "). Write this scene stores that text in the outline's
  `beats` (plan 5.5).
- `beatsToPlan(beats)` reads such text back. Free-text beats from S2 become one beat per non-empty line.
- `beatText(plan, k)` gives "Beat k+1 of n: <beat>" plus the Where, Mood, Must include and Avoid lines; the last
  beat also gets the Ending line. S0 sent the bare beat. The added lines are a small change, not yet checked with a
  real model (owed, 11.10).
- `target` is the scene's outline `targetWords`, else `storySize().wordsPerScene`. The plan's own `targetWords`
  starts from that value and the author may change it on the card. A model's number is ignored, as in S2.
  `perBeat = round(target / n)`.
- S3 widens the S0 schema's `targetWords` range to 300-10,000 (the story size limits).

#### Failure rules (all jobs)

- **Too long.**
  - Drafting cuts the prose tail as the assembler always does, so only a request that still does not fit fails, with
    the Editor's "does not fit" sentence.
  - The whole-scene change is refused before sending when its fitted request is `tooBig`: "This scene is too long
    for a whole-scene change with this model. Select a part, or Write it again." `wholeSceneProblem` does not cover
    it, because the scene is inside the task.
  - Every continuity item uses `wholeSceneProblem`. S3 applies it to the scene summary too; `WritingRuns` does not.
- **Stop.**
  - Questions, plan and change store nothing and end `stopped`. Answers submitted with the request stay submitted
    ("answers sent, nothing back", **Retry**).
  - A draft keeps its text (11.3).
  - Continuity stops between items: items already saved stay, and the rest are listed as not saved. The record
    becomes `partial` (or `waiting` when nothing was generated yet), with **Retry continuity**. `then` is not
    started.
- **Refusal** (`looksLikeRefusal`, from S2). A structured job ends `error` with its own sentence, for example "The
  model declined to write the questions. Try again, change the plan, or use another model." A prose reply is kept
  as a version, with the warning "This looks like the model declined to write it."
- **A reply that does not parse** ends the job `error` with `raw`. Nothing is stored, and the screen shows **Show the
  reply** and **Retry**.
  - The answers sent with a `more` or `answers` request are stored (the round is submitted) in the request's first
    step, before the job starts. So after any failure the screen is in "answers sent, nothing back".
  - **Retry** is an explicit request with `mode: 'retry'` and the last round's id (11.3). It never sends answers
    again.
- **A reply cut at its limit.** A structured job gets S1's "cut off" error. A prose job keeps the text as a version
  marked `stopped`, with "The reply reached its length limit."
- **Names not in the bible.**
  - Plan: the card shows "Not in the story bible: Oskar" with **Add character** (S2's pattern). Write this scene
    leaves unknown names out of `pov` and `present`; they stay readable in the beats.
  - Tracked state: names that do not resolve are shown as not saved ("Oskar is not in the story bible"). The
    new-entries step runs first (11.5), so a character the scene introduces does resolve.
  - Questions are free text and are not checked.

### 11.5 Approve and continuity

#### New store-level guards (NovelStore, owned by the engine builder)

Each guard is checked inside the same store step as the write it protects.

| Guard | Where it is checked | Used by |
| --- | --- | --- |
| `withScene(folder, sceneId, fn)` | Project chain; the scene must be in the fresh outline | Every scene-folder write (11.1) |
| `NovelSaveRequest.refuseIfJournal` | `saveFile`'s file step: a journal whose text differs from the disk text gives the new result `{ ok: false, reason: 'journal' }` | Approve |
| `OutlineExpect` gains `{ file: string; hash: string }` (a scene file's byte hash) | `outlinePatch` with a file expect holds that file's lock (below) and reads its bytes inside `mutate`, beside `checkOutlineExpect` | Summary and chapter-summary items |
| `statePatch(folder, ops, guard?: { file: string; hash: string })` | Holds the file's lock (below); checks the hash inside the exclusive step, before the ops | State items |
| `StateOp` `remove` and `edit` gain `expect?: Partial<Omit<StateFact, 'id'>>` (the fact's fields must equal it) | `applyStateOps`; a mismatch rejects that op with "That fact was changed since." | Undo and Edit of state items |
| `deleteEntry(folder, id, guard?: { hash: string; trashId: string })` | Under the entry's file lock, inside the exclusive step: the entry's byte hash must be `hash`, and a journal for the entry whose text differs from the disk text refuses it ("Oskar's entry has unsaved edits in the Editor."). The trash manifest records the caller's `trashId` in a new optional manifest field `opId` (`moveToTrash` in `trash.ts` gains the option). The folder name stays the time stamp that `listTrash`, `readManifest` and the trash's ordering use. A new `findTrashOp(folder, opId)` returns the manifest with that `opId` (with its `status`) and whether its trash copy exists and with which hash. With a guard, an absent entry does not throw: `deleteEntry` returns `{ absent: true, op: findTrashOp(...) }`, and the caller settles by the entry proof in "Undo and Edit" | Undo of a new entry |
| `createGuidedEntry(folder, req, guard: { file, hash })` | Holds the scene file's lock (below), then one exclusive step: the file guard, then an entry with front matter `guided_item: <itemId>` (returned if found), then a name or alias match (`resolveEntryRef` on the fresh bible, so nothing is created), then the create (whole text, one write, `-2` ... names as `saveDoc`) | New-entry items |
| Options `guidedFiles`, `sceneBusy`, `guidedWork` (no queue taken; 11.1) | Inside the delete or blank check's own step | Delete, restore, blank checks |

**The file guard holds the scene file's lock, so an Editor save cannot slip in.** `saveFile` takes only the scene
file's lock. Every guarded call therefore takes, in this order:

1. NovelStore's project chain (`exclusive` / `mutate`, as today);
2. the guarded scene files' locks (`withFileLocks`, sorted; one file, or every scene of the chapter for a chapter
   summary);
3. its own target's lock (outline, state, or entry file).

Inside, it re-reads the scene file's bytes and compares the byte hash, then writes. A save waiting on the scene
file's lock runs after the write, and then shows as Changed since approval.

This is the order `deleteScene` and `deleteChapter` already use (chain, then manuscript locks, then the outline
write). What was checked in `src/main/novel/store.ts` (2026-12-10), so the lock cannot deadlock:

- **No path takes a manuscript lock and then the chain.** The `serialized(<file>)` users are `saveFile`,
  `readFile`, `journal`, `discardJournal`, `onExternalChange`, `deleteEmptySceneFiles`, `writeJson` and `record`.
  None of them awaits `exclusive` or `mutate` inside the file step. `saveFile` calls `publish` only after its file
  step ends, and `publish` → `state()` takes no lock.
- **Nothing inside the guarded step takes the same scene file's lock again** (`serialized` is a plain promise
  chain, so that would hang). `mutate`'s reload (`loadJson`), `outlinePatch`'s `nonEmptySceneFiles` and `wordsOf`,
  and `statePatch`'s state lock all read with `readBytes` directly. The one exception is
  `deleteEmptySceneFiles`, which takes manuscript locks, and it runs only for `removeBlank*` ops.
- **So the guarded calls follow four rules:**
  - A guarded `outlinePatch` is refused if it holds any `removeBlank*` op.
  - The guard reads the scene file with `readBytes`, never `readFile` or `loadText`.
  - The scene lock is released before `publish`.
  - The engine builder keeps these rules as code comments next to `withFileLocks`, and checks any new `serialized`
    user against them.

The interleaving tests in 11.9 cover each item kind and a `deleteScene` running at the same time. With the lock
held, no gap is left open.

#### Approve, step by step

Main does this on the `serial` queue, as the caller's origin.

1. **Record the intent.** Inside the GuidedStore chain and `withScene`, main reads the index.
   - Refused when the scene is busy, or when the version is missing, not finished, unreadable, or its text hash is
     not the request's `textHash`.
   - An `approved` with the same version and hash returns `ok` and writes nothing. Any other `approved` is `stale`.
   - A leftover `approving` is settled first (the replay below).
   - Main writes `approving: { approvalId: 'a-...', versionId, textHash, baseHash: index.fileBase, at }`. The
     approval id is chosen here, so every later step and replay uses the same one.
2. **Write the manuscript.** `saveFile({ path: manuscript/<file>, text, baseHash, snapshot: true, refuseIfJournal:
   true, force })` (file lock only).
   - `ok`: the result's `hash` is the new byte hash.
   - `conflict` whose `diskText` equals the version text (a replay, or the same text written elsewhere): taken as
     written, with `diskHash`.
   - Any other `conflict`: main clears `approving` and returns `conflict`, cause `file`, with `disk` and `canForce:
     true`. The message is "The scene file was changed in the Editor after this draft began." The screen offers:
     - **Use this version**: Approve again with `force`; `saveFile` snapshots the disk text into history first.
     - **Use the file's text**: `guided:importFile`, a new version `file`, staying in Review.
     - **Cancel**.
   - `journal`: main clears `approving` and returns `conflict`, cause `journal`: "This scene has unsaved edits in the
     Editor on the computer. Save or discard them there first." Approve never writes over a journal, and saves made
     from main keep it (`keepJournal`), so it would otherwise be left stale.
   - `readOnly`, `blocked` or `error`: main clears `approving` and returns `error`.
3. **Mark it approved.** One `withScene` step, two writes in this order:
   1. `continuity.json` for the new approval id: status `waiting`, every step `todo`, no items, `fileHash`. Any
      record of an earlier approval is replaced only in this write; S3 has one approval per scene.
   2. `index.json`: `approved: { id: approving.approvalId, versionId, textHash, fileHash, at }`, step `approved`,
      `approving` cleared.

   The record exists before the scene is approved, and both writes are idempotent for the same approval id.
4. **Scene status.** `outlinePatch([setScene status 'draft'], expect status = its value)`, only when the status is
   `idea` or `beats`. A failure is only a warning.
5. **Start continuity.** Main starts the continuity job. With `autoQuestions` on and a next scene in the same
   project, it sets `then` to that scene's questions. When the gate is held by something else, continuity stays
   `waiting`, and the panel says "Continuity waits: LLM Suite is already writing a chat reply on the computer." with
   **Save continuity now**.
   - **Continuity comes before the next scene, but only while it can run.** A questions, plan or draft request for
     a later scene, while an earlier approved scene's continuity is `waiting`, runs that continuity first in the same
     job chain. A continuity that is `failed`, `partial`, `blocked` or `ended` does not hold later scenes back: their
     Q&A shows a line, "Continuity of Chapter 2, Scene 3 is not finished", that opens that scene.

**Replay after a crash during Approve.** It is settled on the first `guided:scene` read after a restart (11.2), or
by the next changing call, while no live job owns the scene. The rows are checked **in this order, first match
wins** (the "record exists" row comes first because it overlaps the others). Each names the crash point it covers:

| On disk | Crash point | Settle |
| --- | --- | --- |
| `continuity.json` for `approving.approvalId` exists, `approving` still set | between step 3's two writes | Do step 3.2 with the record's `fileHash` (the record is not rewritten) |
| `approving` set; the file's decoded text equals the version text | after the manuscript write | Do step 3 with the file's byte hash and `approving.approvalId` |
| `approving` set; the file's hash is still `baseHash` | before the manuscript write | Clear `approving` (back to Review) |
| `approving` set; anything else | the file was changed elsewhere meanwhile | Clear `approving`; the next Approve reports the conflict |
| `approved` set; `continuity.json` missing, unreadable, or for another approval id | none of Approve's: step 3 writes the record **before** `approved`, so an `approved` index proves the record was created. It was lost or changed afterwards (a sync client, a hand edit, a damaged disk) | **Nothing is reconstructed.** The scene's continuity reads as `damaged` (worked out on read, never stored): "The continuity record of this scene is missing or damaged. What it saved is still in the story; nothing will be saved again for this scene." Continuity of this scene is blocked; the scene stays approved, and other scenes go on. The only action is **Stop continuity for this scene**, which writes a new record with status `ended`, no items and that sentence as its note (a damaged file is first moved to `continuity.damaged-<time>.json` (`<time>` = UTC `YYYYMMDDTHHMMSSmmm`, e.g. `continuity.damaged-20261210T153002123.json`; at most 5 kept, the oldest removed), never deleted). Bible entries, facts and summaries already written are left exactly as they are, and nothing is applied again |

#### The continuity record (`continuity.json`)

```ts
export type GuidedItemKind = 'summary' | 'entry' | 'stateAdd' | 'stateEnd' | 'chapterSummary'
/** abandoned: recorded, never applied, and dropped by Stop continuity for this scene. */
export type GuidedItemStatus = 'planned' | 'saved' | 'edited' | 'undone' | 'skipped' | 'notSaved' | 'abandoned'
export type GuidedStepName = 'summary' | 'entries' | 'state' | 'chapter'
export type GuidedStepState = 'todo' | 'recorded' | 'done' | 'notSaved' | 'failed' | 'notNeeded'

export interface GuidedContinuityItem {
  id: string // 'k-...', also the new entry's guided_item key
  kind: GuidedItemKind
  /** Plain words: "Mara: now at the lighthouse", "New character: Oskar, the ferryman", "Summary of Scene 2 saved". */
  label: string
  status: GuidedItemStatus
  /** Rises on every Edit and Undo; screens send it back (11.3). */
  rev: number
  /** Why skipped or notSaved, in plain words. */
  reason: string | null
  target:
    | { kind: 'scene'; sceneId: string }
    | { kind: 'chapter'; chapterId: string }
    | { kind: 'fact'; factId: string } // the id is chosen before the write (stateOpsFor's makeId)
    | { kind: 'entry'; entryId: string | null } // set once created or matched
  /** The exact value before: summary/chapterSummary { summary, summaryOf }; stateEnd { until: null }; stateAdd and entry: null (absent). */
  before: unknown
  /** The value written: summary { summary, summaryOf }; stateAdd the StateFact; stateEnd { until: sceneId }; entry { name, kind, text, hash }. */
  after: unknown
  savedAt: string | null
  /** An Undo or Edit written down before its store write (11.5 "Undo and Edit"); null when none is open. */
  pending: GuidedPendingOp | null
}

export interface GuidedPendingOp {
  op: 'undo' | 'edit'
  /** The item's rev the request named. */
  rev: number
  /** The target's identity: scene or chapter id, fact id, or entry id. */
  target: GuidedContinuityItem['target']
  /** What the target must hold for the op to run (the item's `after`). */
  expectBefore: unknown
  /** What the target holds once the op ran: `before` for Undo (absent for stateAdd and entry), the new value for Edit. */
  expectAfter: unknown
  /** Edit: the author's value as sent. */
  requested: GuidedItemEdit | null
  /** Undo of an entry: the id deleteEntry writes into its trash manifest as `opId`. */
  trashId: string | null
  at: string
}

export interface GuidedContinuityRecord {
  format: number
  rev: number
  approvalId: string
  versionId: string
  /** approved.fileHash: the guard of every write. */
  fileHash: string
  status: GuidedContinuityStatus
  steps: Record<GuidedStepName, GuidedStepState>
  items: GuidedContinuityItem[]
  /** "Already in the story bible: Oskar", "Stopped by you", ... */
  notes: string[]
  failures: { step: GuidedStepName; error: string; raw: string }[]
  /** The job applying it; a record whose runId is not a live job was interrupted. */
  runId: string | null
}
```

#### The continuity job

Order: **summary, new entries, tracked state, chapter summary.** This is the one deviation from plan 5.6 (which
has state before entries), kept on purpose: with entries first, a state change about a character the scene
introduced resolves to its new entry.

1. **Start.** Main writes `runId` and status `running`, then reads the scene file. If its byte hash is not
   `fileHash`, the record becomes `blocked` (below).
2. **Each step that is `todo` or `failed`:**
   1. **Generate** (11.4). Nothing is written yet.
      - A reply that is unusable or a refusal: the step becomes `failed` and the raw reply goes to `failures`.
      - A scene too long for the model: `notSaved`, with "Not saved: scene too long for this model" and the reason.
      - The job goes on to the next step either way.
   2. **Record.** One write of `continuity.json` holds the step's items as `planned`, with every id chosen and every
      `before` and `after` value: fact ids from `newFactId`, entry texts, `before` read fresh from the store. The
      step becomes `recorded`. A crash before this point loses only the reply; Retry continuity asks again.
   3. **Apply** each `planned` item with its guarded call (table below). After each one, the item is marked
      `saved` (or `skipped` with its reason) in `continuity.json`. Then the step becomes `done`.
   4. A guarded call refused because the scene file's hash is not `fileHash` stops the job there: the item stays
      `planned`, and the record becomes `blocked`.
3. **End.** The status becomes `saved` when every step is `done` or `notNeeded`, `partial` when some are and others
   are not, and `failed` when none saved anything. The job then runs `then`, if set, and only after `saved` or
   `partial`.

**One request for Retry continuity and Save continuity now:** `guided:sceneJob { kind: 'continuity', approvalId }`.

| Record status | What the request does |
| --- | --- |
| `waiting` | Runs every step |
| `failed`, `partial` | Runs the steps that are `todo`, `recorded` or `failed`; replays `planned` items first; never repeats a `done` step |
| `running` | `busy` |
| `saved`, `ended` | `ok`, nothing runs |
| `blocked` | Refused with conflict cause `blocked`; the screen shows the explanation and **Stop continuity for this scene** |
| `damaged` | Refused with `damaged`; the screen shows **Stop continuity for this scene** (below) |

**Blocked: the approved scene changed before continuity finished.** The author changed the scene file (in the
Editor, from a phone, or with a Force elsewhere) after Approve. S3 never overwrites that change, never writes
continuity for text that is no longer the scene, and has no way to continue with the changed text (that is S4's
Update continuity).

- **What the panel says.** It counts from the record:
  - nothing saved: "The scene changed after approval. Nothing was saved for continuity."
  - some saved: "The scene changed after approval. 3 of 7 items were saved before that; 4 were not." The saved
    items keep their Undo and Edit.

  The message continues: "Stop continuity for this scene to go on; a later version can update it."
- **Stop continuity for this scene** (`guided:stopContinuity { folder, sceneId, approvalId }`). It is **one write**
  of `continuity.json` in a `withScene` step, so it needs no crash rule:
  - every `planned` item becomes `abandoned`;
  - every step that is not `done` becomes `notSaved`, with "Stopped by you";
  - the status becomes `ended`. Saved items stay, with Undo and Edit.

  The scene stays approved and shows Changed since approval. Nothing is applied or undone by it.
- **Later scenes.** A blocked, damaged or ended record does not hold later scenes back (step 5 above), and
  `nextScene` moves on, because the scene is approved. The chapter summary step of a later scene in the chapter is
  `notNeeded`, with the note "Chapter summary not saved: Scene 2 changed after approval."
- **S4 hook.** The record keeps its `approvalId` and `fileHash`, so S4's Update continuity can start a new record
  from the changed text. S3 writes nothing for it.

**Replay.** On the first read of the scene after a restart (11.2), a record whose `runId` is not a live job (and
that is not `blocked` or `ended`) is finished without the model. Every `planned` item is applied with the same guarded call, which recognizes an apply
that already happened (last column). Steps still `todo` or `failed` wait for **Retry continuity**. Retry never
repeats a `done` step and never touches an `undone` item.

Since 0.115.0, when a run with a model starts, steps that are `notSaved` because the scene was too long for the last
model go back to `todo` and their note is removed. So Retry with a longer context saves them. An `ended` record is not
changed.

| Kind | Apply (one guarded store call) | Already applied when |
| --- | --- | --- |
| `summary` | `outlinePatch([setScene summary, setScene summaryOf], expect: summary and summaryOf = before, file = fileHash)` | The outline holds `after`. If it holds neither `before` nor `after`, the item is `skipped`: "The scene's summary was changed meanwhile." |
| `entry` | `createGuidedEntry(folder, { text, itemId, name, aliases, kind }, { file, hash: fileHash })` | The entry with `guided_item: <itemId>` exists. A name or alias match creates nothing: the item is dropped, with the note "Already in the story bible: Oskar" |
| `stateAdd` | `statePatch([{ op: 'add', fact: after }], { file, hash })` | Rejected as "id already used" while the stored fact equals `after`. If it differs, the item is `skipped` |
| `stateEnd` | `statePatch([{ op: 'end', factId, until: sceneId }], { file, hash })` | Rejected as "already ended" while `until` is this scene. If it is another scene, the item is `skipped` |
| `chapterSummary` | First `GuidedStore.updatePlan`: `synopses[chapterId] = before.summary` when `before.summaryOf` is `''`, the synopsis is not empty, and the key is absent. Then `outlinePatch([setChapter summary, setChapter summaryOf], expect: before, plus a file expect per scene of the chapter at the hashes its summaryOf was made from)` | The outline holds `after` |

**When there is a chapter summary.** Only when this scene is the chapter's last scene in outline order, and every
scene of the chapter is approved and unchanged since approval. Otherwise the step is `notNeeded`, with a note when
an earlier scene blocks it: "Chapter summary not saved: Scene 1 changed after approval." Its `summaryOf` is
`sceneHashKey` of the scene files' byte hashes, as `WritingRuns` computes it.

**New entries: every one continuity finds** (the owner's answer). There is no cap and no name filter.

- Each new character, place, group or item in the reply becomes one `entry` item, in reply order, with its own Undo
  and Edit.
- The only items dropped are:
  - a name or alias that is already in the bible (the note "Already in the story bible: Oskar");
  - a name repeated within the same reply;
  - an empty name or description.
- S0 saw about 2.5 extra entities per scene, so expect more entries than the scene strictly needs. The panel lists
  them all, and Undo moves any of them to the project trash.
- An entity is created as `character` or `place`, or as kind `other` with `template: group` or `template: item`.
  The front matter also has `guided_item: <itemId>`.
- Its body (the wizard's Summary field) is the description, then "First seen in Chapter 3, Scene 2, "Night
  crossing"." (`continuityEntryText`, pure, in `guidedScene.ts`).
- This step is still the first to move to S3.1 if S3 has to shrink (plan risk 9, 11.9).

**Size: no entry is dropped silently.**

- **The full reply is kept first.** Before the Record write, the step's raw reply is written once to
  `replies/r-<id>.txt` in the scene folder (write-once; at most 2 MB, a longer reply is cut there with a closing line
  saying so; at most 10 reply files per scene, the oldest removed). The record's step names that file, and the
  panel's **Show the full reply** opens it read-only with **Copy**. So whatever is not applied stays readable.
- **Before the Record write**, main checks the reply against the ceilings in 11.1 (60 new entries, 100 state items).
- **Past a ceiling**, up to 200 further entries and 200 further state items get a row each with status `notSaved`,
  their name and description kept, and the reason "Not saved: too many new entries in one scene" (or "too many
  changes in one scene"). An entry row has **Add**, which opens the entry wizard with the name and description
  filled in; nothing is created by itself. Anything beyond those rows is one summary row ("N more not listed; see the
  full reply") with **Show the full reply**.
- **Long fields** (a name over 100 characters, a description over 2,000) are cut, with a warning on the item.
- **Bound.** These limits bound a step's rows to 260 entries + 300 state items + 1 summary row, well under 4 MB at
  the field limits. The 4 MB check stays as a last guard: if it is ever hit, the step becomes `failed` with "Not
  saved: the list of changes was too large to record; see the full reply", nothing of that step is applied (the
  Record write comes before any apply), and the reply file stays. Tests: 70 entities and 120 state changes; 500
  entities (summary row); a forced oversize record (failed, reply file kept and readable).
- The reply limit (2,048 tokens for new entries) bounds a normal reply well below the ceiling. A cut reply is a
  failed step with Retry, never a partial list.

#### Undo and Edit

Both run on the `serial` queue, in three steps, each its own `withScene` or store call:

1. **Write the op down.** In `withScene`, main checks the item's `rev` and that no other op is pending, then writes
   `pending` (the op, the target's identity, `expectBefore`, `expectAfter`, the requested value, and for an entry a
   new `trashId`).
2. **The store write**, with compare-and-set on `expectBefore` (the table below).
3. **Close it.** In `withScene`, main writes the item's new status, `after` (Edit) and `rev + 1`, and clears
   `pending`.

A refused compare-and-set in step 2 clears `pending` and returns conflict cause `changed`.

**No-op requests are refused up front**, before step 1, so `expectBefore` and `expectAfter` always differ:

- an Edit whose value equals the item's `after`: "Nothing to change.";
- an Undo of an item whose `before` equals its `after` (for example, a summary the model wrote identical to the old
  one): "This item did not change anything, so there is nothing to undo."

**Settling a pending op** (on the first read after a restart, 11.2, or before the next op on the item). Main reads
the target under its lock (an entry: under the entry's file lock, inside the exclusive step). Seeing a value never
proves who wrote it, so the settle never takes a destructive step on that basis. It only closes the record:

| The target holds | Means | Settle |
| --- | --- | --- |
| `expectBefore` | The op did not run (or was reverted) | Clear `pending`; the item is unchanged, and Undo and Edit are offered again |
| `expectAfter`, summary, chapter summary or fact (not an entry) | Probably ran, but someone else could have written the same value | Close the op **for display only**: the item shows as undone or edited, with the note "The value matches; it may have been set outside guided writing", `rev + 1`, `pending` cleared. Nothing destructive depends on it: a later Undo or Edit still compare-and-sets against the item's **recorded** value (now `expectAfter`), never against whatever the target holds when the button is pressed, so a value the author changed since gives `changed` and is never overwritten |
| An entry: absent | Decided only by the entry proof below | As the proof says |
| Anything else (a third value) | Changed by someone else | Clear `pending`; the item gets the reason "Changed outside guided writing since; nothing was undone", and shows **Edit** |

**Entry Undo proof.** `moveToTrash` (`trash.ts` line 90) writes a manifest with `status: 'moving'` **before** it
moves the files, and the final manifest after. So a manifest alone proves nothing. `findTrashOp(folder, opId)`
returns the manifest with that `opId` plus what is actually on disk, and the settle runs under the entry's file lock:

| On disk | Crash point | Settle |
| --- | --- | --- |
| No manifest with `opId`; the entry is at `bible/<id>.md` with hash `after.hash` | before the manifest | The op did not run: clear `pending` |
| Manifest `moving`; the entry is still at its place with hash `after.hash`; nothing in the trash folder | after the manifest, before the move | The op did not run. The trash folder holds no files, so its manifest is removed (as `moveToTrash`'s own rollback does), then `pending` is cleared |
| Manifest `moving`; the entry is absent; the trash copy exists with hash `after.hash` | after the move, before the final manifest | The op ran. The manifest is finalized (the same final write `moveToTrash` makes), then step 3 |
| Final manifest; the entry is absent; the trash copy exists with hash `after.hash` | after the final manifest | The op ran: step 3 |
| Final manifest; the trash copy is gone and the entry is back at its place (restored from the trash outside guided writing) | any, then an outside restore | The entry holds `expectBefore`: clear `pending`. The item is unchanged and can be undone again |
| Anything else: a manifest without the trash copy and no entry, an entry or trash copy with another hash, an entry absent with no manifest | changed outside guided writing | Clear `pending`, with the reason "Oskar's entry was changed or deleted outside guided writing; nothing was undone"; the item shows **Open entry** |

The entry proof needs the final state **and** the trash copy with the expected hash, so it never infers completion
from the manifest alone.

```ts
export type GuidedItemEdit =
  | { kind: 'text'; text: string } // summary, chapterSummary
  | { kind: 'fact'; value?: string; factKind?: StateKind; entity?: string; about?: string | null } // stateAdd
```

| Kind | Undo (compare-and-set on `after`) | Edit (`GuidedItemEdit`) |
| --- | --- | --- |
| `summary` | `setScene` summary and summaryOf back to `before`, expect `after` | `{ kind: 'text' }`: `setScene summary`, expect `after.summary`; summaryOf unchanged |
| `chapterSummary` | `setChapter` back to `before` (the synopsis returns; `synopses` keeps its copy), expect `after` | `{ kind: 'text' }`, as summary |
| `stateAdd` | `statePatch remove` with `expect: after` | `{ kind: 'fact', ... }`: `statePatch edit` with `expect: after` |
| `stateEnd` | `statePatch edit until → null` with `expect: { until: sceneId }` | none (Undo only) |
| `entry` | `deleteEntry(id, { hash: after.hash, trashId })`: to the project trash, restorable; refused while the Editor has unsaved edits of the entry | **Edit** opens the entry's wizard (normal `saveDoc`); the item is unchanged, so a later Undo is refused because the hash differs |

- A refused compare-and-set returns `conflict`, cause `changed`, and the item shows **Edit** instead. The messages
  are "This summary was changed since it was saved. Edit it instead." and "Oskar's entry was changed since. Open it
  to edit or delete it."
- Undo is not undone again. The text of an undone item stays in the record, so it can be read; adding it back is a
  normal edit in the Editor or a wizard.

### 11.6 Redo with the change, and Changed since approval

#### What a request was built on (`basis`)

Every round and every plan file records the saved items its request used. Main collects them while it builds the
`RunContext`, so nothing the request did not use is listed.

```ts
export type GuidedBasisItem =
  | { kind: 'sceneSummary'; sceneId: string; hash: string } // hashText(summary + '\n' + summaryOf)
  | { kind: 'chapterSummary'; chapterId: string; hash: string }
  | { kind: 'entry'; entryId: string; hash: string } // the entry file's byte hash
  | { kind: 'facts'; hash: string } // hashText of the sorted ids, values and until of the facts the request listed
  | { kind: 'previousScene'; sceneId: string; hash: string } // the previous scene file's byte hash

export interface GuidedStaleBasis {
  item: GuidedBasisItem
  /** "Scene 2's summary was changed", "Mara's entry was changed", "The tracked facts were changed". */
  label: string
  /** The approved scene whose Undo or Edit changed it, when the record shows one (for "after an Undo"). */
  bySceneId: string | null
}
```

- **Staleness is worked out on every read** of `guided:scene`, by `staleBasis(basis, now)` (pure, `guidedScene.ts`),
  never stored. So it also catches changes made in the Editor, not only Undo and Edit.
- Only a scene that is not approved yet shows it: for its active round (step `questions`) or its active plan (step
  `plan`).
- **The screen.** A line above the questions or the card: "Saved details changed since these questions were
  written: Scene 2's summary." with **Redo with the change**.
  - In step `questions`, Redo starts a questions job with `mode: 'redo'` and the active round's id. The new round
    replaces the shown one; old rounds stay in the file. Answers typed into the old round stay in their box with
    Copy (11.7).
  - In step `plan`, it starts a plan job with `mode: 'redo'` and the active plan's id.
- **Other screens.** After an Undo or Edit, main sends `guided:sceneChanged` for the scene it changed, and
  `guided:changed` with kind `scenes` for the project. A screen showing another scene of the project then reads
  `guided:scene` again, which brings the mark.
- The mark is only a hint. Nothing is blocked by it.

#### Changed since approval

- `changedSinceApproval` is `approved.fileHash !== current byte hash of the scene file`, worked out in `guided:scenes`
  and `guided:scene` from the project state's file hashes. Nothing is stored.
- Both screens show "Changed since approval" on the scene's row in the chapter guide and in the scene loop, with
  **Open in the Editor**. S4 adds **Update continuity** there.
- **Refreshing it.** Main sends `guided:sceneChanged` when a `novel:changed` event names an approved scene's file
  (`index.ts` hooks the existing broadcast). The phone already reloads on `novel:changed`.
- A missing scene file counts as changed.

### 11.7 Screens

#### Where the loop sits, and the next scene

- **Next scene** is worked out, never stored: `nextScene(outline, words, list)` (pure, `guidedScene.ts`) is the
  first scene in outline order that is not approved, skipping blank chapters. A damaged scene stops it there.
  - The Ready to write card (S2) shows "Next: Chapter 3, Scene 2" with **Start this scene**.
  - The chapter guide's scene rows get a step mark: Not started, Questions, Plan, Drafting, Review, Approved,
    Changed since approval, Damaged.
  - Any scene row can be opened, so scenes can be written out of order. A `waiting` continuity of an earlier scene
    still runs first, as 11.5 says. A `blocked`, `failed`, `partial` or `ended` one does not hold anything back; it
    shows as a line with a link to that scene.
- **Automatic questions** (`autoQuestions`, default on). After an Approve, the next scene's questions start in the
  continuity job's `then`. This happens only when the next scene is in the same chapter, or in the next chapter
  whose scene list is already accepted.
- **Chapters up front.**
  - When the next chapter has no accepted scene list, the end of continuity starts S2's `planScenes` job for it,
    and the screen shows the proposal (S2's Proposals).
  - Questions start only after **Accept**.
- **One chapter at a time.** After the last scene's continuity, the screen shows S2's "Plan the next chapter" step;
  nothing starts by itself.
- **A scene with words but no guided folder** (written in the Editor): the loop shows "This scene already has text"
  with **Review the text it has** as the first and default button (the owner's answer; `guided:importFile`: a
  version `file`, step `review`), **Open in the Editor**, and
  **Start questions anyway** (the text stays in the file until a version is approved over it). An imported version
  can be approved like any other, which runs continuity for it.

#### Desktop

`GuidedView` gets a new pane `{ kind: 'scene'; sceneId: string }`. Its component is `SceneLoop` (replacing S2's
`WritePane` in `ReadyToWrite.tsx`). The pane is chosen from the step: one component per step, all in
`components/writing/guided/`:

| Component | Shows |
| --- | --- |
| `SceneHeader` | Chapter and scene title, step marks (Questions → Plan → Draft → Review → Approved), the job strip (S1's `JobStrip` with "Beat 2 of 5", Stop) |
| `QaStep` | Recap; each question with its suggestion chips, "You decide", the text box; "Anything else for this scene?"; **Ask me more**, **Show the scene plan**, **Skip questions**; earlier rounds folded (read-only). After a submit whose job did not bring a result back: the sent answers read-only, "Your answers were sent; nothing came back", **Retry**. After a `stale` submit: the other screen's answers above, this screen's typed answers kept, **Use my answers** |
| `PlanCard` | The plan's fields as plain rows, "Not in the story bible" chips with **Add character**, **Change something** (note box), **Edit** (fields become inputs; Save), **Ask more questions**, **Write this scene** |
| `DraftView` | The streaming text (read-only) with "Beat 2 of 5"; Stop |
| `ReviewStep` | The active version (read-only CodeMirror), the version picker, **Approve**, **Edit** (the version text in an editor; **Save as a new version**), **Ask for changes** (whole scene, or the selected part: one contiguous selection, widened to whole paragraphs; note box), **Write it again** (note box), **Change the plan** |
| `ChangeReview` | A waiting change as tracked changes: the Editor's `unifiedMergeView` over the base version, per paragraph accept / reject, **Accept all**, **Reject all**, **Done** (`guided:decideChange` with the accepted indexes) |
| `VersionsPanel` | Every version: from, note, model, time, words, stopped mark, and for drafts "from the plan of <time>" as plain text; **Show**, **Compare with…** (a two-version `unifiedMergeView`, read-only). Earlier **plans** are not shown or opened in S3 (no channel reads them); only the active plan is on the card |
| `ContinuityPanel` | "Saved for continuity": the steps with their state, each item's label, **Undo** / **Edit** / the reason it was not saved; notes; **Show the reply** for a failed step; **Retry continuity** (failed, partial) or **Save continuity now** (waiting): both the same request (11.5); when blocked or damaged, the explanation (counted for blocked) and **Stop continuity for this scene**; rows past a size ceiling with **Add** |

- `stores/guided.ts` keeps the pane. A new `stores/guidedScene.ts` keeps the open scene's view, the version text,
  the stream, and the typed texts.
- A pure `lib/guidedSceneView.ts` holds the view logic (button states from `sceneActions`, stream append rules from
  11.3, labels) so it can be tested without React.

#### Phone

The Guided tab gets the same flow as sheets (S2's pattern): `components/guided/SceneSheet.tsx` with one section per
step:

- `QaSection`, `PlanSection`, `DraftSection` (streaming, Stop), `ReviewSection`, `ContinuitySection`.
- A **Versions** sheet with a word diff (`lib/wordDiff.ts`) for Compare.
- `ChangeSheet`: the tracked changes as a list of paragraphs, each with old and new text and **Keep** / **Use new**.
- The phone has no CodeMirror. Selecting a part is done by paragraph: tap the first and the last paragraph of one
  contiguous range (everything between is included), then **Ask for changes**.
- `stores/guidedScene.ts` and `lib/guidedScene.ts` mirror the desktop's split. The pure logic comes from the synced
  `guidedScene.ts`.

#### Typed text, on both screens

Typed text is answers, extra notes, change notes, the plan card's edit fields, and a version being edited. The S2
rules from `lib/draftCore.ts` apply:

- **Every typed box has a `DraftCore`** keyed by folder, scene, and round, plan or version id. It is kept in the
  scene store, so closing and reopening the sheet keeps it.
- **A call that returns `stale` or `conflict`** puts the fresh view under the typed text, and the text stays. The box
  shows "Changed on another screen" with **Keep mine** (send again on the fresh ids) and **Use theirs**
  (`discardMine`).
- **Typed text is only dropped when the author says so**, or when the round, plan or version it belongs to is gone
  (it is then shown once as "Not sent: ..." with Copy).
- **Two screens answering the same round.** The first submit wins. The second screen gets `stale`; its typed
  answers stay in their boxes, under the first screen's answers. **Use my answers** sends them as a new round
  (`asNewRound`). **Use theirs** drops them.
- **Late answers.** Every call's result and every event is checked against the open project folder, scene id and,
  for jobs, the job id the screen started or follows. Anything else is dropped (S2's rule). A result for a scene the
  author has left updates only that scene's row.

#### S4 hooks

S3 only leaves room for these; nothing is built:

- `GuidedSceneStep` will gain `reopened`.
- `continuity.json` names its approval id, so S4's Update continuity can keep records per approval.
- The Changed since approval line has room for **Update continuity**.
- **Check** (S4): `GuidedVersionFrom` and `GuidedTrackedChange.kind` gain `'fix'`, `GuidedSceneJobKind` gains
  `'check'`, and `index.json` gains `check`. S3 keeps unknown keys in `index.json`, so an S4 file opened by S3 loses
  nothing. `ReviewStep` leaves room for a Check button.

**Plan stages.** As plan section 7 says, Check before approve and the settings switches (start the next Q&A by
itself, the draft method) are S4. S3 stores the two `setup` keys with their defaults and uses them; S4 adds the
switches.

### 11.8 Old and new versions together

| Phone | Computer | What happens |
| --- | --- | --- |
| 0.7.0 | 0.54.0 | Everything in this section |
| 0.7.0 | 0.53.0 (S2) | The first `guided:scenes` call is refused ("That is not available from the phone."). `isGuidedRefusal` catches it, and the scene loop shows `GUIDED_PHONE_UPDATE_MESSAGE`. The wizard, documents and chapter guide (S1, S2) keep working. Scene rows show no step marks |
| 0.6.0 (S2) | 0.54.0 | The phone never calls the new channels. It has no listener for `guided:sceneJob` or `guided:sceneChanged`, so those messages are ignored (the phone's `remote.ts` only calls listeners it registered). It receives no guided events (S1, S2 or S3) for projects it does not hold (11.3). For a project it holds, nothing changes: it opens the project with `guided:get`, `guided:jobs` and `guided:planJobs` as before. Its writes are made safe in main: redo and Plan scenes again treat a scene with a version or an approval as written (`drafted`), and Accept and Replace never trash a scene with any guided work (`started`, 11.1); a scene delete is refused while a guided job runs on it and carries the guided folder; `removeBlankScene` keeps a scene with guided work. Its Writing tab may edit or draft into a scene file: an approved scene then shows Changed since approval, and a scene in Review gets the `file` conflict at Approve |
| 0.5.0 or older | 0.54.0 | As today: guided writing shows the update message |

**Desktop with desktop.** A 0.53.0 LLM Suite opening a project that 0.54.0 wrote ignores `.rulz/guided/scenes/`.

- Its Accept and Replace know neither set. They could trash a scene that has guided drafts or answers but no words
  in its file. The guided folder then stays behind with no scene, and 0.54.0 ignores it.
- This is only possible by running an older app on the same project, and is accepted (11.10).

**Format checks.** `GUIDED_SCENE_FORMAT` is 1 in S3 (S4 makes it 2 and writes format 2 only where an S4 field needs
it, 12.1 and 12.10). A newer `format` in `index.json` or `continuity.json` blocks that
scene for writing, with "This scene was saved by a newer RulZ LLM Suite." (the damaged path, 11.1).

### 11.9 Builders, files and tests

Three builders, and no two of them edit the same file:

- **Engine:** one **Opus** builder for all of main, in two phases. The orchestrator checks phase 1 (diff, tests,
  Codex review) before phase 2 starts.
- **Desktop:** Sonnet.
- **Phone:** Sonnet.

The engine builder owns `ipc.ts`, `store.ts` and the rest of main for the whole stage, so no two engine builders
ever share them. Paths are relative to `apps/rulz-llm-suite/` unless they start with `apps/rulz-writer-android/`.

#### Phase 0: the contract (engine builder, before anyone else starts)

The orchestrator checks the contract, then starts the desktop and phone builders on it, in parallel with engine
phase 1. After phase 0 the contract files change only through the orchestrator.

| File | What |
| --- | --- |
| `src/shared/guidedScene.ts` (new, synced) | Every type of 11.1, 11.3, 11.5 and 11.6 (including `GuidedPendingOp`); `GUIDED_SCENE_FORMAT`; id patterns and `validGuidedId`; size limits; `sceneActions` / `checkSceneAction` (the 11.2 table); `planToBeats`, `beatsToPlan`, `beatText`; `paragraphSpans`, `applyParagraphEdits` (byte-exact on CRLF and LF), `widenToParagraphs`; `nextScene`; `staleBasis`; `continuityEntryText`; `continuityCounts` (the "3 of 7" message); `settlePendingOp` and `settleEntryUndo` (the 11.5 settle table and entry proof table, pure, from what main read); `isNoOpItemChange`; `continuityCeilings` (11.5 "Size"); `parseSceneIndex`, `parseContinuity`, `parseRound`, `parseScenePlanFile` (S2's `guidedPlan.ts` already has `parsePlanFile`), `parseTrackedChange` (never throw; damaged → reason); the plain-words labels and messages (`GUIDED_SCENE_STALE_MESSAGE` and the rest) |
| `src/shared/guided.ts` | The new channels and events in `GuidedIpcInvoke` / `GuidedIpcEvents`; `GuidedSceneResult`; `autoQuestions` and `draftMethod` in `GuidedSetup`, `cleanSetup` and `checkSetupPatch` |
| `src/shared/guidedPlan.ts` | `chapterPlanState(chapter, words, drafted?)`; `planApplyOps(input, started?)` and its refusal sentence (11.1) |
| `src/shared/novel.ts` | `OutlineExpect` `{ file, hash }`; `StateOp` `expect`; `NovelSaveRequest.refuseIfJournal` and the `journal` result; the `deleteEntry` guard type |
| `src/shared/novelOutline.ts` | `isBlankChapter` takes the optional `started` set |
| `src/shared/novelRun.ts` | `RunContext.guided` (11.4), with a test that an unset `guided` builds byte-identical requests |
| `src/shared/phone.ts` | The channels in `PHONE_GUIDED_CHANNELS`, the two events in `PhoneEventChannel` and `PHONE_EVENTS` |
| `apps/rulz-writer-android/scripts/sync-shared.mjs` | `guidedScene.ts` added to the synced list |
| `tests/guided-scene.test.ts` (new), `tests/guided-contract.test.ts`, `tests/guided-plan.test.ts` (extend) | The pure functions above |

#### Engine phase 1: store guards, scene files, delete and restore, Approve (Opus)

| Files | What |
| --- | --- |
| `src/main/novel/store.ts`, `state.ts`, `trash.ts` | `withScene`; `refuseIfJournal`; the guarded calls holding the scene file's lock (11.5, with its four rules) for the file `OutlineExpect`, the `statePatch` guard, `createGuidedEntry`; `StateOp` `expect`; the `deleteEntry` guard (hash, journal, `trashId` → manifest `opId`, `findTrashOp`); the options `guidedFiles`, `sceneBusy`, `guidedWork`; the trash pattern (11.1) |
| `src/main/guided/store.ts` | Scene folder reads and writes (index, rounds, plans, versions, `.part`, changes, continuity), each a `withScene` step |
| `src/main/guided/scenes.ts` (new) | The scene list and view; import; versions; decide change; Write this scene's outline step; **Approve** and its replays; continuity record creation. In phase 1, Approve ends with the record `waiting` and starts no job, so phase 1 can be checked on its own |
| `src/main/guided/ipc.ts`, `planRuns.ts` | The phase 1 channels; `drafted` / `started` passed to S2's calls |
| `src/main/phone/registry.ts`, `src/main/phone/server.ts`, `src/main/index.ts` | Phone routing for the phase 1 channels; the per-connection event filter (11.3) for **every** guided event, the existing S1/S2 ones (`guided:job`, `guided:changed`, `guided:planJob`, `guided:planChanged`) included: wherever main hands an event to the phone server, a `guided:*` channel passes its payload's `folder`; store options |

#### Engine phase 2: jobs, streaming, continuity, Undo and Edit, next scene (Opus)

| Files | What |
| --- | --- |
| `src/main/guided/sceneRuns.ts`, `continuity.ts` (new) | The jobs of 11.4 (load failures and Stop during a load included) and the continuity job of 11.5 (blocked, size ceilings, replay) |
| `src/shared/guidedScenePrompts.ts` (new, desktop-only) | Prompts, schemas and parsers (copied from S0) |
| `src/main/guided/scenes.ts` | Undo and Edit with the pending op, the no-op refusals and the settle (entry proof included); `stopContinuity`; the `damaged` continuity read; next scene and `then` |
| `src/main/guided/runs.ts`, `ipc.ts` | Job bookkeeping, the phase 2 channels, streaming events and `guided:versionText` |
| `src/main/phone/registry.ts`, `src/main/index.ts` | Phase 2 routing; the `novel:changed` hook (11.6) |

#### Desktop builder (Sonnet)

| Files | What |
| --- | --- |
| `src/renderer/src/stores/guided.ts` | The `scene` pane |
| `src/renderer/src/stores/guidedScene.ts` (new) | The open scene's view, version text, stream and typed texts |
| `src/renderer/src/lib/guidedSceneView.ts` (new) | Pure view logic |
| `src/renderer/src/components/writing/guided/` | `GuidedView.tsx` (the new pane), `ReadyToWrite.tsx`, `ChapterGuide.tsx` and its row (step marks, next scene); new `SceneLoop`, `SceneHeader`, `QaStep`, `PlanCard`, `DraftView`, `ReviewStep`, `ChangeReview`, `VersionsPanel`, `ContinuityPanel` |
| The off-screen app run with a fake model | **Required** for S3 (below) |

#### Phone builder (Sonnet)

| Files | What |
| --- | --- |
| `apps/rulz-writer-android/src/stores/guided.ts` | Step marks and next scene |
| `apps/rulz-writer-android/src/stores/guidedScene.ts` (new) | As the desktop's |
| `apps/rulz-writer-android/src/lib/guidedScene.ts` (new) | Pure view logic |
| `apps/rulz-writer-android/src/components/GuidedTab.tsx` | Opening the scene sheet |
| `apps/rulz-writer-android/src/components/guided/` | `ReadyToWrite.tsx`, `ChapterGuide.tsx`; new `SceneSheet`, `QaSection`, `PlanSection`, `DraftSection`, `ReviewSection`, `ContinuitySection`, `VersionsSheet`, `ChangeSheet` |
| The synced `src/shared` copies | Only by running `sync-shared.mjs` |

**Versions and the wiki** (`package.json` of both apps, `ship.json`) stay with the orchestrator. Every build is
reviewed by Codex; a second reviewer from another provider takes the engine's phase 1 and phase 2 diffs.

#### Tests

Every plan section 9 S3 test has a named home; the **(plan)** mark shows those tests. Crash tests stop the work
at the named point with a fake store or a thrown error, then build a fresh store on the same folder and read the
scene.

| Who | Test file | Cases |
| --- | --- | --- |
| Contract | `tests/guided-scene.test.ts` | The scene step rules: every row of 11.2 allowed, everything else refused **(plan)**; `planToBeats` / `beatsToPlan` round trip, free-text beats; `paragraphSpans` / `applyParagraphEdits` / `widenToParagraphs` on LF, CRLF, blank lines, last paragraph without newline; `nextScene` with skipped, damaged and blank chapters and with blocked continuity (moves on); `staleBasis`; `settlePendingOp` for every row; `continuityCounts`; the parsers on damaged, newer-format and oversized files; `checkSetupPatch` with the new keys |
| Contract | `tests/guided-contract.test.ts` (extend) | Channels in `PHONE_GUIDED_CHANNELS`, folder sets, events; `RunContext.guided` unset = identical requests |
| Contract | `tests/guided-plan.test.ts` (extend) | `chapterPlanState` with `drafted` (a version locks the chapter; answers only do not); `planApplyOps` with `started`: a replace or force set holding a scene with submitted answers is refused with the sentence of 11.1, and a blank-looking placeholder with answers gets no `removeBlankScene` op (it is kept) |
| Engine 1 | `tests/guided-scene-store.test.ts` (new) | Atomic writes; a damaged `index.json` blocks only that scene **(plan)**; leftover `.part` with and without a live job; size limits; ids refused by pattern; writes for a scene no longer in the outline refused |
| Engine 1 | `tests/novel-store-guards.test.ts` (new) | `withScene` against `deleteScene`; `refuseIfJournal`; file `OutlineExpect`; `statePatch` guard and `expect`; `deleteEntry` guard (hash, journal refusal, `opId` in the manifest while the folder keeps its time-stamp name, absent entry with and without that manifest); a guarded `outlinePatch` with a `removeBlank*` op is refused; `createGuidedEntry` (marker found, name match, one write); `removeBlankScene` / `ifUnwritten` with `started`. **Interleaving, per item kind** (summary, chapter summary, entry, state add, state end): an Editor `saveFile` of the scene started while the guarded call holds the scene file's lock lands after it, and a save that wins the lock first makes the guarded call refuse; no deadlock with `deleteScene` running at the same time |
| Engine 1 | `tests/guided-trash.test.ts` (new) | Deleting and restoring a scene and a chapter: the guided folders go and come back with them **(plan)**; the trash pattern refuses other `.rulz` paths; delete refused while a guided job runs; **delete and restore against Write this scene and Approve** started at the same moment (each either runs first or is refused; nothing half done) |
| Engine 1 | `tests/guided-approve.test.ts` (new) | Approve against a scene file changed elsewhere (conflict, not overwrite) **(plan)**; journal refusal; force with snapshot; import sets `fileBase`, and a version edited from it approves; **a crash on both sides of every write**: before and after `approving`, before and after the manuscript write, before and after the record, before and after `approved`; each settles as the 11.5 table says; an `approved` whose record was then deleted, damaged or replaced by another approval's reads as continuity `damaged`, nothing is reconstructed or re-applied, and Stop continuity writes an `ended` record (the damaged file kept under another name); two screens acting on the same scene (the second is refused, nothing lost) **(plan)** |
| Engine 1 | `tests/guided-scene-ipc.test.ts` (new) | Phone routing and holds; compare-and-set per call (the 11.3 table); `stale` and `conflict` shapes; S2 guards with `drafted` and `started` (Accept, Replace and redo from an S2 phone); **two phones on different projects**: each gets only its own project's guided events, for every filtered channel (`guided:job`, `guided:changed`, `guided:planJob`, `guided:planChanged`, and a fake `guided:sceneChanged`), while `novel:changed` and `writing:job` still go to both |
| Engine 2 | `tests/guided-scene-prompts.test.ts` (new) | Prompt builders; parsers: bad JSON gives the raw text and Retry **(plan)**; refusal detection; new entities: every one kept, only bible names, repeats and empty ones dropped |
| Engine 2 | `tests/guided-scene-runs.test.ts` (new, fakes as `writingRuns.test.ts`) | Jobs and events; streaming offsets and `guided:versionText` catch-up; beat by beat ("Beat n of m", per-beat budget); the model lock, including a chat or Editor action trying to start in the gap between two requests of a scene **(plan)**; a crash mid-draft (text kept) **(plan)**; Stop, and Stop on Write it again with no text; closing the project during a job **(plan)**; refusal; cut reply; names not in the bible; Q&A: concurrent submit (second is `stale`, Use my answers makes a new round), a job failing after submit leaves "answers sent, nothing back", and `retry` works without resending answers; **the writing model fails to load, the continuity model fails to load, Stop during each load**: the end states, gate and hold released, `then` not run, retry possible; **a hold revoked mid-stream**: no further chunks reach that phone, and after it opens the project again `guided:versionText` catches it up; **delete and restore against Undo** started at the same moment |
| Engine 2 | `tests/guided-continuity.test.ts` (new) | Continuity apply and Undo: each item reversed exactly, Undo refused when the item changed since **(plan)**; the scene file changed between approve and the continuity save (nothing saved) **(plan)**, both with **no item applied** and **half applied** (counted message true, saved items keep Undo, Stop continuity abandons planned items and ends it in one write, later scenes proceed, no other resolution offered); a crash in the middle of continuity replayed on the next load (no second copy of a new entry) **(plan)**, at each point (after record, after each apply, before each mark); the model returns nothing usable (nothing saved, the scene still approved, Retry continuity) **(plan)**; too long → "Not saved: scene too long for this model"; chapter summary (synopsis kept in `plan.json`, only for the last scene); Edit of every kind; a state change naming a new character resolves; all new entities created, each with Undo; **a large reply** (70 new entities and 120 state changes): 60 and 100 planned, the rest recorded as `notSaved` with "too many" and Add, the record under 4 MB, nothing dropped, and a forced oversize record failing the step before any apply; **Undo and Edit crash on both sides of each of their three writes**; **no-op Edit and Undo refused** before anything is written; **ambiguous settle**: the target set to `expectAfter` by someone else while an op is pending closes the item for display only, and a following Undo still makes its own compare-and-set; **entry Undo proof** at each `moveToTrash` point (before the manifest, manifest `moving` before the move, after the move before finalizing, after finalizing), each settled by the table, plus an outside delete, an outside restore from the trash, and an outside edit of the trash copy in between; Save continuity now / Retry and Stop continuity for every record status |
| Desktop | `tests/renderer-guided-scene.test.ts` (new) | `guidedSceneView` button states; stream append, gap and overlap rules; late answers dropped; typed text kept on `stale` and `conflict` (Keep mine / Use theirs, Use my answers); blocked and damaged panels offer only Stop continuity |
| Desktop | **Off-screen app run with a fake model** (required, **(plan)**) | Clicked through: Q&A (both screens' submit), plan, Write this scene, Stop, review, change (whole and part), versions and compare, Approve, continuity, Undo, Edit, a blocked record and Stop continuity, Redo with the change, next scene, next chapter |
| Phone | `apps/rulz-writer-android/tests/guided-scene.test.ts` (new) | As the desktop's view tests; update message against a 0.53.0 refusal; reconnect catch-up; paragraph range selection |

**Not in S3, owed:** the real-model run of plan section 7 (write and approve the first two chapters of a short story
end to end, half of it from a real phone over Tailscale). The owner chose not to run it in S3; it is listed in 11.10.

#### If S3 has to shrink (S3.1)

Order of removal (plan risk 9):

1. The new-entries step (`entries` becomes `notNeeded`).
2. Compare in Versions.

Undo, Edit, Approve's guards and every replay never move.

### 11.10 Risks, what is owed, and decisions

**Risks**

- **Model swaps.** With "Unload the previous model" on and a separate continuity model, every Approve loads the
  continuity model, and the next Q&A loads the project's model again: two loads per scene. The owner accepted this
  and wants it measured later.
- **New entries.** Every entity continuity finds is added. A model may name the same person differently than the
  bible does ("Captain Mara" vs "Mara"), so near-duplicates and minor walk-ons will appear. Each has Undo.
- **Lock holding.** A guarded continuity write holds the scene file's lock for one outline, state or entry write,
  so an Editor save of that scene can wait a few milliseconds.
- **Size.** S3 is the largest stage. 11.9 says what moves to S3.1.
- **An older desktop** on the same project can trash a scene that has guided drafts or answers but no words (11.8).
- **A blocked scene stays behind** until S4: S3 can only stop its continuity, so its summary and the rest of its
  continuity stay as they were when the scene changed. The scene shows Changed since approval.

**Owed (not in S3)**

- **The real-model run** (plan section 7), and with it the check of `beatText`'s added lines and the swap cost.
- **A real phone** over Tailscale for S3's screens.

**Decisions taken (2026-12-10)**

1. The continuity model takes turns per scene; measure later.
2. "Review the text it has" is the default for Editor-written scenes.
3. Every new character, place, group and item is added, each with Undo and Edit.
4. Check is S4.
5. Entries before state in continuity (the one deviation from plan 5.6).
6. `autoQuestions` and `draftMethod` are stored in S3; their switches come in S4.
7. One Opus engine builder in two phases.
8. A scene with answers only does not lock its chapter, and is never replaced by an Accept.
9. "Use the changed text" is not in S3: a blocked record offers only Stop continuity for this scene, and S4's Update
   continuity replaces it.
10. Every guided event, S1 and S2 included, goes only to phones that hold its project (engine phase 1).

No questions for the owner are open.

## 12. Stage S4: finishing touches

S4 ships as **LLM Suite 0.55.0** and **Writer Android 0.8.0**, desktop and phone together. It adds:

1. **Reopen** an approved scene: back to Review on its approved version, new versions allowed, approve again.
2. **Update continuity** for a scene marked Changed since approval: the current file text becomes a new approval.
3. On every new approval of a scene, **continuity runs again, with Undo** (the owner's choice for 1 and 2).
4. **Check before approve**: the Writing consistency check on the version under review, with Open, Fix and Dismiss.
5. **Story finished** and **Export the book** in Markdown, Word (.docx), EPUB and plain text.
6. **Recording** of guided drafts and approvals for training data when the project's Recording switch is on.
7. **Settings per story**: start the next scene by itself, questions per round, skip the questions for every scene,
   the draft method.

The real-model run is skipped again (the owner's choice); the off-screen app run with a fake model stays required
(12.11). Everything in section 11 still holds unless this section says otherwise: the lock order (11.1), the
`serial` queue and step-by-step writes (11.3), compare-and-set on what the screen showed, typed text never lost
(11.7), a damaged file blocking only its scene, and guided events going only to phones that hold the project.

**What S4 replaces in earlier text.**

- 11.7's hooks named a new step `reopened` and a new value `'fix'`. S4 uses neither: a reopened scene is in step
  `review` with a `reopened` field (12.2 says why), and Fix is a part change (12.6).
- Plan 5.7 said Reopen undoes the scene's continuity items. The owner chose instead that continuity runs again on
  the new approval, with Undo per item (12.5). Reopen itself undoes nothing.
- Plan 5.7 and plan 14 had one Markdown file for the export and Word / EPUB "later". The owner wants all four
  formats in S4 (12.7).
- The plan's channel list kept `guided:export` off the phone (a save dialog). S4 gives the phone two safe forms of
  export instead (12.7, "Phone").
- Plan stage S4 lists "scene length per story" among the settings. That is S2's `wordsPerScene`, already stored and
  shown; S4 adds the draft method switch in its place, as the brief asks.

### 12.1 Files and data

#### Layout (additions to 11.1)

```
<project>/.rulz/guided/scenes/<sceneId>/
  index.json                        gains reopened, earlier, check; approving gains kind and previous (12.2)
  continuity.json                   the record of the current (or, while reopened, the last) approval
  continuity-old/<oldId>--<newId>.json  a superseded record, named by the approval it belonged to and the approval
                                    that replaced it (12.4); provisional until that new approval is marked, then
                                    never rewritten, read-only (at most 10)
  training.json                     which records lines belong to which version and approval, and each approval's
                                    recording decision (12.8); its own rev
<project>/Exports/                  books saved by "Save on the computer" (12.7); not under .rulz
```

- `continuity-old/` files and `training.json` are written with `writeBytesAtomic` like the rest (11.1, "Writes"),
  inside `withScene`, and their names are checked by pattern (two `a-` ids, fixed name) before any path is built.
- **A snapshot counts as history only when the index names it**: an `earlier` entry whose `id` and `supersededBy`
  give its file name. The file of the intent still set (`<approving.previous>--<approving.approvalId>.json`) is that
  intent's provisional snapshot, used only by its own replay. Any other file in `continuity-old/` is left by an
  intent that did not complete. It is removed in the same step that clears that intent (12.4), or, after a crash in
  between, by the next changing call on the scene once the intent is settled. Nothing ever reads it as history.
  `guided:supersededRecord` finds a file only through `earlier`.
- **At most 10** published superseded records per scene. A new one past 10 removes the oldest after the approval is
  marked (12.4, "Pruning"), which loses only read-only history: nothing in it can be undone any more (12.5).
- Deleting and restoring a scene moves these files with its guided folder (11.1, "Delete and restore"): they are
  inside it.

#### `index.json` (additions)

```ts
// src/shared/guidedScene.ts (synced to the phone)
export interface GuidedSceneIndex {
  // ... every S3 field (11.1)
  /** Set by Reopen, cleared by Approve or Cancel reopen (12.2). The step is 'review' while it is set. */
  reopened?: { approval: GuidedApproval; at: string } | null
  /** Earlier approvals of this scene, oldest first; pushed in the write that marks the approval replacing it.
   *  supersededBy names that approval, so continuity-old/<id>--<supersededBy>.json is its snapshot (when it had one). */
  earlier?: (GuidedApproval & { supersededBy: string; snapshot: boolean })[]
  /** The intent of an Approve; S4 adds two optional fields (12.4). */
  approving: {
    approvalId: string; versionId: string; textHash: string; baseHash: string; at: string
    /** 'update' = Update continuity (no manuscript write). Missing = 'approve'. */
    kind?: 'approve' | 'update'
    /** The approval this one replaces (Approve after Reopen, Update continuity). Missing = a first approval. */
    previous?: string | null
    /** S4: set only when Recording was ON at the intent write (12.8), in that same write. Missing = nothing is
     *  recorded for this approval: Recording was off or unavailable, or 0.54.0 wrote the intent. A missing record
     *  and Recording off behave the same everywhere (no entry, no lines), so "off" is never stored. */
    record?: { choiceId: string; at: string } | null
  } | null
  /** The last check of a version under review (12.6). Kept by S3 as an unknown key. */
  check?: GuidedCheck | null
}
```

**Format 2, only where it is needed, and in the same write that brings in any S4 field.** `GUIDED_SCENE_FORMAT`
becomes 2. `indexFormatFor(index)` (pure) gives 2 when the index holds **any** S4-only field:
- `reopened` set;
- a non-empty `earlier`;
- an `approving` with `kind`, `previous` or `record`.

So a **first approval with Recording on** is format 2 while its intent is set, and format 1 again once 3.2 clears
it (12.4). A **first approval with Recording off** writes no `record`: its intent is format 1, byte for byte S3's,
and takes S3's exact crash-tested path. Approve after Reopen and Update continuity are format 2 either way.

Main writes the index with that format in **every** write, so the format changes in the same atomic write that adds
the field. It stays 2 until a later write has removed every such field: a cleared intent on a scene with no
`earlier` and no `reopened` goes back to 1.

A `continuity.json` is format 2 when it is a rerun record (`mode: 'rerun'`, 12.5). Every other file is still
written as format 1, byte for byte as S3 writes it. So:

- A project whose scenes were only approved once reads exactly as before in 0.54.0.
- A 0.54.0 desktop opening a scene that S4 reopened, approved again, or left with an unfinished S4 intent (a crash
  in the middle of Update continuity, Approve after Reopen, or a first approval with Recording on) sees a newer format and blocks that scene for
  writing ("This scene was saved by a newer RulZ LLM Suite.", 11.8). That is on purpose.
  - For a first approval, S3's replay would mark it approved (`settleApproving`, `scenes.ts`, when the manuscript
    already holds the version) without the recording entry, so its outcomes and choice would be lost.
  - S3 accepts any format up to 1 (`checkFormat` refuses only higher ones), and its Approve replay would otherwise
    act on an S4 intent it does not understand. Update continuity imports the file as the version, so S3's row "the
    file's text equals the version text → do step 3" would match and replace `continuity.json` with no snapshot
    and no carried items.
  - S3's Approve also replaces `continuity.json` without keeping the old record (11.5 step 3.1). An S3 write would
    throw away the Undo of every item of the earlier run, and S3's continuity would add the facts of the new text
    beside the old ones.
- The pure parsers read both formats. A parser of format 2 refuses `format > 2`.
- Cancel reopen of a scene that has no `earlier` writes format 1 again.

The version `from` list is unchanged (`'fix'` is not added, 12.6), so an S3 copy of the rules never meets an unknown
version kind.

#### Continuity record (additions)

```ts
export type GuidedItemKind = 'summary' | 'entry' | 'stateAdd' | 'stateEnd' | 'chapterSummary'
  | 'stateEdit' // S4: a fact the earlier approval added, changed in place to fit the new text (12.5)
export type GuidedItemStatus = 'planned' | 'saved' | 'edited' | 'undone' | 'skipped' | 'notSaved' | 'abandoned'
  | 'replaced' // S4: carried from the earlier approval and replaced by an item of this run; no Undo or Edit

export interface GuidedContinuityItem {
  // ... every S3 field (11.5)
  /** S4: carried from this earlier approval's record (the item keeps its id, so an entry's guided_item still matches). */
  carriedFrom?: string | null
  /** S4: the item of this record that this one replaces (a carried summary, chapter summary, stateAdd or stateEdit). */
  replaces?: string | null
  /** S4, set with status 'replaced': the status it goes back to when the replacing item is undone. */
  replacedFrom?: 'saved' | 'edited' | null
}

export interface GuidedContinuityRecord {
  // ... every S3 field (11.5)
  /** S4: 'rerun' for every approval after the first. Missing = 'first'. */
  mode?: 'first' | 'rerun'
  /** S4, rerun only: the superseded record, continuity-old/<approvalId>--<this approval's id>.json. */
  previous?: { approvalId: string } | null
}

/** S4: a superseded record as written into continuity-old/ (provisional until its new approval is marked, 12.4). */
export interface GuidedSupersededRecord extends GuidedContinuityRecord {
  supersededBy: string // the new approval's id
  supersededAt: string
  /** The rev of continuity.json it was copied from. For diagnosis and tests only: no replay needs it, because 3.0
   *  copies the record again on every replay while the record still belongs to the old approval (12.4). */
  sourceRev: number
}
```

`stateEdit`: `target` is `{ kind: 'fact', factId }`; `before` is the whole fact as it stood (the earlier run's
value); `after` is the whole fact as written (same id, `from` and `until`, the new `value` and `about`).

#### Story settings (`guided.json` `setup`, additions)

```ts
// src/shared/guided.ts
export interface GuidedSetup {
  // ... every S1-S3 key
  /** S3, unchanged: start the next scene by itself after an Approve. null or missing = on. */
  autoQuestions?: boolean | null
  /** S4: skip the questions for every scene (Start this scene makes the plan straight away). null or missing = off. */
  skipQuestions?: boolean | null
  /** S4: questions per round, a whole number 1-8. null or missing = 5. */
  questionsPerRound?: number | null
  /** S3, unchanged. */
  draftMethod?: GuidedDraftMethod | null
  /** S4: the author name written into the book (12.7). 1-200 characters, no line breaks; null or missing = none. */
  bookAuthor?: string | null
  /** S4: the book's language, a BCP 47 tag ("en", "de", "pt-BR"): /^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,3}$/
   *  (so at most 30 characters). null or missing = "en". */
  bookLanguage?: string | null
}
```

- **The two switches** (the owner confirmed, 2026-12-10). The brief mapped "skip Q&A for every scene" to S3's
  `autoQuestions`, but in the S3 code that key means "start the next scene's questions by itself after an Approve"
  (`guidedAutoQuestions`, default on), which is the brief's other switch. So `autoQuestions` keeps its S3 meaning
  and label, and "skip Q&A for every scene" is the new key `skipQuestions`.
- **Author and language** (the owner's answer, 2026-12-10): the export dialog shows both, prefilled from these keys,
  and saves them here. They go into the Word and EPUB metadata and the Markdown and text title block (12.7). The
  author name is only what the author typed; nothing is taken from the PC's user account.
- `cleanSetup` and `checkSetupPatch` take the four new keys exactly like S3's: a missing key stays missing when the
  file is written again, a wrong value in the file reads as null, and a wrong value in a patch is refused with a
  sentence ("Questions per round must be a whole number from 1 to 8.", "The author name must be 1 to 200
  characters on one line.", "The language must be a language tag such as en, de or pt-BR."). An author name is
  trimmed; an empty one is saved as null. They are saved by S1's `guided:setSetup` with the story's `rev`, as every
  setup key is.
- `guidedSkipQuestions(setup)`, `guidedQuestionsPerRound(setup)`, `guidedBookAuthor(setup)` and
  `guidedBookLanguage(setup)` are the readers (pure, `guided.ts`).
- `GUIDED_SCENE_LIMITS.questions` becomes 8. Main's answers check (`sceneRuns.ts`) uses it. `parseRound` never
  limited the count, so a round with 8 questions reads everywhere.

#### Migration

Nothing is migrated. An S3 scene becomes format 2 only in the write that brings in an S4 field (`reopened`,
`earlier`, or an S4 intent). `training.json` is created by the first recorded request of a scene.

### 12.2 The state machine (additions to 11.2)

**Why Reopen goes to step `review` and not to a new step.** A 0.7.0 phone knows five steps. Its copy of the rules
would show nothing for an unknown step. With step `review` and a `reopened` field, an old phone shows a normal
Review (versions, Ask for changes, Approve), and main, which holds the S4 rules, does the right thing when it
approves. Only the new buttons (Cancel reopen, Check) are missing there.

New and changed rows of the 11.2 table (`sceneActions` / `checkSceneAction`, pure, `guidedScene.ts`):

| From | Action | Who | Checked on fresh data | Stored | To |
| --- | --- | --- | --- | --- | --- |
| approved | **Reopen** | either screen | `approvalId` is `approved.id`; `fileHash` is the scene file's byte hash now; no job; no `approving`; continuity not `running`; open Undo or Edit ops settled first (11.5) | when the file differs from the approved text: a version `file` with the file text (made active); then `index.json`: `reopened`, `approved: null`, step `review`, `activeVersion`, `fileBase` (12.4) | review (reopened) |
| review, reopened | **Cancel reopen** | either screen | `approvalId` is `reopened.approval.id`; no job; no `approving` | `index.json`: `approved` = `reopened.approval`, `reopened: null`, step `approved` (versions made meanwhile stay) | approved |
| review, reopened | **Approve** | either screen | as S3 (version, `textHash`, no job, `file` and `journal` conflicts) | 12.4: the intent with `previous`, the manuscript, the snapshot, the rerun record, then `approved` and `earlier` | approved (continuity runs again) |
| approved, Changed since approval (continuity in any status but `running`, `blocked` included) | **Update continuity** | either screen | `approvalId` is `approved.id`; `fileHash` is the file's byte hash now and is not `approved.fileHash`; no journal for the file; no job; open ops settled first | 12.4: a version `file` with the intent `kind: 'update'`, the snapshot, the rerun record, then `approved` and `earlier` | approved (continuity runs again) |
| review | **Check** | either screen | `versionId` and its `textHash`; no job | `index.json` `check` when the job ends | review |
| review | **Fix** (a finding) | either screen | as **Ask for changes**, the selected part (11.3) | a change file, scope `part`, the suggestion as its note | review |
| review | **Dismiss** / bring back a finding | either screen | none (S3's `novel:dismissFinding`) | `.rulz/checks.json` | review |
| review, reopened (the record of `reopened.approval`) | Undo or Edit an item | either screen | as S3, with `approvalId` = the record's approval | as S3 | unchanged |
| any step, `approving` set with an S4 intent | Undo, Edit, Cancel reopen | either screen | refused with `busy` ("An approval of this scene is being saved. Try again in a moment."), nothing stored | | unchanged |
| review, reopened, or approved with Changed since approval | **Approve** / **Update continuity** when `carryPlan` is over the size limit | either screen | refused with `conflict`, cause `size`, before anything is written (12.4, "Size check") | nothing | unchanged |

The rows "approved, continuity `blocked` → Update continuity from the changed text", "approved → Reopen" and
"review → Check" that 11.2 marked S4 are these rows.

**Rules that go with them.**

- **The record's approval.** While a scene is reopened, its `continuity.json` still belongs to
  `reopened.approval.id`. Undo and Edit name that id, and main accepts it as "the current approval" for those two
  calls only. **Retry continuity**, **Save continuity now** and **Stop continuity** are refused while reopened
  ("This scene is reopened. Approve it, or cancel the reopen, first."), because the record's approval is no longer
  in force.
- **Review actions while reopened.** Every Review action stays (Ask for changes, Write it again, versions, Check)
  except **Back to plan**, which is refused so a reopened scene never leaves review for the plan. Write it again
  passes through step `drafting` and comes back to `review`, still reopened; the parser accepts `reopened` with
  step `review` or `drafting` (never `approved`, never with `approved` set).
- **Next scene.** A reopened scene is not approved, so `nextScene` stops at it and `GuidedSceneList.finished` is
  false until it is approved again. That is the point of reopening.
- **Continuity first.** `earlierContinuityFirst` (11.5 step 5) looks only at approved scenes, so a reopened scene's
  `waiting` record never runs before a later scene's job. It is superseded at the next approval, or runs again after
  Cancel reopen.
- **Later scenes.** Scenes after the reopened one keep their text, their approval and their continuity (plan 5.7).
  When a scene has `earlier` approvals, every approved scene after it in outline order whose `approved.at` is older
  than that scene's `approved.at` shows a line: "Written before Chapter 1, Scene 2 was approved again." It is worked
  out on read (`writtenBefore`, pure), never stored, opens that scene, and blocks nothing.
- **Busy, two screens, crash safety** are 11.2's rules. The new rows' crash points are in 12.4.

**`skipQuestions` and `autoQuestions` together.**

| `skipQuestions` | `autoQuestions` | **Start this scene** (button) | After continuity of an Approve (`then`) |
| --- | --- | --- | --- |
| off (default) | on (default) | questions `first` | the next scene's questions (S3) |
| off | off | questions `first` | nothing; the screen offers **Start this scene** |
| on | on | plan `skip` | the next scene's **plan** job, mode `skip` (`then: { kind: 'plan', sceneId }`) |
| on | off | plan `skip` | nothing |

- With `skipQuestions` on, the plan card still offers **Ask more questions**, so a single scene can still have a Q&A.
- The rule "a `waiting` continuity of an earlier scene runs first" (11.5 step 5) applies to the plan job as it does
  to questions.
- `then` stays S3's: only after continuity ends `saved` or `partial`, only for the next scene in the same chapter or
  in the next chapter whose scene list is accepted (11.7).
- Continuity of a rerun (12.5) ends with the same `then` rule, worked out as S3 does (`scenes.list().next` with
  11.7's chapter limits). In a finished story there is no next scene, so re-approving a scene there starts nothing.

### 12.3 Channels, events and conflict rules

```ts
// ---- src/shared/guidedScene.ts (synced to the phone)
export type GuidedSceneJobKind = 'questions' | 'plan' | 'draft' | 'change' | 'continuity' | 'check'

// Named GuidedSceneCheckFinding: guided.ts already has a GuidedCheckFinding (S2's Story check).
export interface GuidedSceneCheckFinding extends CheckFinding { // CheckFinding from novel.ts: type, quote, problem, conflictsWith, suggestion
  /** findingKey(type + normalised quote), the key .rulz/checks.json dismisses (Stage 3). */
  key: string
}

export interface GuidedCheck {
  id: string // 'c-' + 10 characters
  versionId: string
  textHash: string
  at: string
  modelId: string
  /** At most 20, after dedupeFindings; quote cut to 500 characters, the other fields to 1,000. */
  findings: GuidedSceneCheckFinding[]
  warnings: string[]
}

// GuidedSceneView gains (worked out on read, never stored):
//   dismissed: string[]                  this scene's dismissed finding keys from .rulz/checks.json
//   writtenBefore: { sceneId: string; label: string }[]   the "Written before ... was approved again" lines (12.2)
//   earlier: { approvalId: string; at: string; versionId: string; hasRecord: boolean }[]
//                                        superseded approvals, newest first; the records themselves are read one at a
//                                        time with guided:supersededRecord (a view never carries up to 10 × 4 MB)
// GuidedSceneSummary gains (all optional): reopened: boolean; approvalId: the approval in force (or reopened.approval);
//   fileHash: the scene file's byte hash now; reapproved: has earlier approvals; writtenBefore: the 12.2 lines (only
//   in guided:scenes' list, not in a single guided:sceneChanged summary)
// GuidedTrackedChange gains an optional findingKey (a Fix's finding, kept on the change file: "Fix waiting")
// GuidedSceneConflictCause gains 'size': the continuity list is too long to run again (12.4, "Size check"); the
// message names the item count. An S3 phone shows a conflict's message as it does for any cause.

// ---- requests (GuidedSceneJobRequest gains)
  | (SceneRef & { kind: 'check'; versionId: string; textHash: string })
// The part change (kind 'change', scope 'part') gains an optional findingKey; it is stored on the change file and
// the version's note holds the suggestion (12.6). An S3 computer ignores the extra field.

// ---- the book: these types in src/shared/guided.ts (synced); the assembly and the writers in the new
// src/shared/guidedBook.ts (desktop and main only; the phone gets the preview and text, never that file)
export type GuidedBookFormat = 'markdown' | 'docx' | 'epub' | 'text'
export type GuidedBookSource = 'approved' | 'changed' | 'unreadable'

export interface GuidedBookPreview {
  folder: string
  title: string
  finished: boolean
  /** Only non-blank chapters, in outline order. */
  chapters: {
    chapterId: string
    heading: string // "Chapter 3: Night crossing", or "Chapter 3"
    scenes: {
      sceneId: string
      label: string // "Chapter 3, Scene 2"
      /** approved: the approved version is readable and the file still matches it. changed: Changed since approval.
       *  unreadable: the approved version file is missing, damaged or no longer matches approved.textHash. */
      source: GuidedBookSource
      approvalId: string
      fileHash: string
      words: number // of the approved text, or of the file for 'unreadable'
    }[]
  }[]
  words: number
  chars: number
  /** Why the book cannot be exported now ("Chapter 2, Scene 3 is not approved."); empty when it can. */
  problems: string[]
}

/** What the screen showed when the author pressed Export: every scene's approval id and file hash. */
export type GuidedBookShown = Record<string, { approvalId: string; fileHash: string }>

export interface GuidedBookRequest {
  folder: string
  /** For scenes that are 'changed' or 'unreadable': which text goes into the book (asked when any exists, 12.7). */
  changed: 'approved' | 'file'
  shown: GuidedBookShown
  /** S4, the owner's answer: the dialog's author name (null = none) and language tag, checked like the setup keys
   *  (12.1). Main saves them into the story settings before it builds the book (12.7). */
  author: string | null
  language: string
  /** The story's rev the dialog read the two fields from, for that save. */
  rev: number
}

/** Every book result (both channels, every variant below) also carries `saved: GuidedStory | null`: the story with
 *  its new rev when this call saved the author / language (12.7), else null. The screen takes it as its story, so
 *  its next settings save is not stale. It is set even when the book step failed after the save. It is part of
 *  the types: each union is intersected with GuidedBookSaved. */
export interface GuidedBookSaved { saved: GuidedStory | null }
export type GuidedBookResult = GuidedBookSaved & (
  | { ok: true; files: string[]; warnings: string[] } // file names only, never a full path
  | { ok: false; reason: 'stale'; message: string; preview: GuidedBookPreview }
  | { ok: false; reason: 'notReady'; message: string; preview: GuidedBookPreview }
  /** The author / language save failed (12.7): story = the guided story now when its rev was stale (the dialog shows
   *  its values), null when a value was refused (message = the setup sentence). Nothing was exported. */
  | { ok: false; reason: 'settings'; message: string; story: GuidedStory | null }
  | { ok: false; reason: 'error'; error: string }
)

export type GuidedBookTextResult = GuidedBookSaved & (
  | { ok: true; text: string; name: string; chars: number; warnings: string[] }
  | { ok: false; reason: 'stale' | 'notReady'; message: string; preview: GuidedBookPreview }
  | { ok: false; reason: 'settings'; message: string; story: GuidedStory | null }
  | { ok: false; reason: 'tooLong'; message: string; chars: number }
  | { ok: false; reason: 'error'; error: string }
)

// ---- GuidedIpcInvoke gains
'guided:reopen': (req: { folder: string; sceneId: string; approvalId: string; fileHash: string }) => GuidedSceneResult
'guided:cancelReopen': (req: { folder: string; sceneId: string; approvalId: string }) => GuidedSceneResult
'guided:updateContinuity': (req: { folder: string; sceneId: string; approvalId: string; fileHash: string }) => GuidedSceneResult
/** One superseded record, read-only (12.5); damaged = why it cannot be read. */
'guided:supersededRecord': (folder: string, sceneId: string, approvalId: string) =>
  { record: GuidedSupersededRecord | null; damaged: string | null }
'guided:book': (folder: string) => GuidedBookPreview
/** to.kind 'folder' = a folder the author picked on the computer (window only); 'project' = <project>/Exports. */
'guided:exportBook': (req: GuidedBookRequest & { formats: GuidedBookFormat[]; to: { kind: 'folder'; path: string } | { kind: 'project' } }) => GuidedBookResult
/** The whole book as one Markdown or plain text, for Copy on the desktop and Share on the phone. */
'guided:bookText': (req: GuidedBookRequest & { format: 'markdown' | 'text' }) => GuidedBookTextResult
```

No new events.
- Reopen, Cancel reopen and Update continuity send `guided:sceneChanged` for the scene and `guided:changed` with
  kind `scenes`, as Approve does.
- A check job sends `guided:sceneJob` like every scene job.
- The settings change sends S1's `guided:changed` with the new story (kind missing, which means `story`), as every
  `setSetup` does.
- An export or a book text that **saved the author or language** sends the same `guided:changed` (kind `story`,
  the new story) right after that save, before the book is built, so it is sent even when the book step then
  fails. The result also carries the story (`saved`). An export that saved nothing changes no guided file and sends
  nothing.

#### Ownership, queue and checks

- **Phone.** Every new channel goes into `PHONE_GUIDED_CHANNELS`. `guided:book` and `guided:supersededRecord` go
  into the registry's folder-first set; the other new channels go into `FOLDER_IN_REQUEST`.
  - `guided:exportBook` from a phone is refused unless `to.kind` is `'project'` ("Choose a folder on the
    computer."). The phone dispatcher checks this, as it checks Adventure's `worldFolder`.
  - Handlers are wrapped in `asPhone` and `runAs(owner)`, as in S3.
- **Queue.** Reopen, Cancel reopen, Update continuity and the check job's store step run on the ipc per-project
  `serial` queue, each write a step of its own (11.3). `guided:exportBook` and `guided:bookText` also run on the
  `serial` queue. They write no guided file, but this way no Reopen or Approve of the same project can run halfway
  through the read of the scenes. They read the versions and files under no store lock, with `readBytes`.
- **Compare-and-set, by what each new call names:**

  | Call | Refused as `stale` unless | Other conflict |
  | --- | --- | --- |
  | `reopen` | `approvalId` is `approved.id` and `fileHash` is the scene file's byte hash now | `busy` while a job runs or continuity is `running` |
  | `cancelReopen` | the scene is reopened and `approvalId` is `reopened.approval.id` | `busy` while `approving` is set |
  | `updateContinuity` | `approvalId` is `approved.id`, and `fileHash` is the file's byte hash now and differs from `approved.fileHash` | `journal`: "This scene has unsaved edits in the Editor on the computer. Save or discard them there first."; `conflict` cause `size` (12.4) |
  | `approve` of a reopened scene | as S3 | S3's conflicts; `conflict` cause `size` (12.4) |
  | `sceneJob check` | the version exists, is readable, and its `textHash` matches; step `review` | |
  | `undoItem`, `editItem` | `approvalId` is `approved.id`, or `reopened.approval.id` while reopened; `itemRev` is the item's rev; the item is in `continuity.json` (never in a superseded record) | `changed` (11.5); `busy` while `approving` is set |
  | `exportBook`, `bookText` | every scene of `shown` has the same `approvalId` and `fileHash` now, and the preview has the same scene set | `notReady` while `problems` is not empty |

- **Late answers.** The screens drop a result or event for a folder, scene or job they do not show (11.7). A book
  result is dropped when the Story finished view is no longer open.

### 12.4 Reopen, Update continuity and the new approval, step by step

All three run on the `serial` queue, as the caller's origin. Each numbered write is a step of its own (11.1, "Lock
order"); none is nested in another.

**Before any of them: settle the old record.** In its own steps, before step 1:

- every open Undo or Edit op of `continuity.json` is settled by 11.5's settle table (always concludes: it only
  closes or clears `pending`);
- a record that is `running` with a live job: the call returns `busy`;
- every `pending` recording entry of the scene is tried once, between steps, and becomes `failed` if it still
  fails (12.8, "Before an approval is superseded");
- then the record is read again and **reconciled** (below), read again, and the call decides.

**Reconcile.** Nothing is replayed or applied. Each `planned` item, whatever the record's status or `runId`
(stopped, blocked, failed, partial, saved, or left running by a crash), is checked against the novel as it is now:

| The novel holds | The item becomes |
| --- | --- |
| the item's new value (its apply ran, its mark was lost) | `saved`, live, with Undo and Edit; a replacing item makes the carried item it replaces `replaced`, as the apply does |
| the item's earlier value (proven not applied) | stays `planned` (not carried, 12.5) |
| neither (changed outside since) | `skipped`, with the kind's changed-outside reason (its Undo would be refused anyway) |

Every kind can be decided from the item alone, because Record writes the earlier value and every id before the
apply: summary and chapter summary (the outline fields), `stateAdd` (the fact id chosen at Record), `stateEdit` and
`stateEnd` (the fact by id), and a new entry (the bible file whose front matter carries `guided_item: <item id>`; the
entry id is its file name and the hash is of the text Record stored, as `createGuidedEntry`'s marker answer gives
it). A fact item compares only the fields it set itself (`stateAdd`: entity, kind, value, about, from; `stateEdit`:
value and about), so a later item that changed another field (a `stateEnd`'s `until`) does not make it read as
changed. A record whose run is no live job also ends here: its status from its steps and items, `runId` null.

The reconcile is one scene step: it holds the project chain (`withScene`), reads the outline, `state.json` and the
bible inside it, and writes its verdicts before any outline or state change sent meanwhile can land, so a verdict
always matches the novel at the time it is written. The bible is read holding the entry files' own locks too (after
the chain, sorted, as `withFileLocks` takes them), so an in-app save of an entry is never seen half-way. A read that fails is never counted as "absent": a bible folder
that cannot be listed (anything but "does not exist"), or a damaged `state.json` when a fact item is planned,
refuses the reconcile.

The decision reads neither status nor `runId`: the supersede goes on for every state, `blocked` included (Update
continuity is the author's way out of a blocked record). It is refused only when a read or a write fails (or an
op stayed open), with `busy`, "Continuity for this scene could not be finished: <reason>. Try again.". A refusal
writes nothing of the **new** action (no intent, no snapshot, no new approval or record), but the settles before
it are their own steps and stay done: a leftover intent settled, a pending op closed, a recording marked `failed`,
items reconciled before a later step failed. The reconcile runs before, and apart from, the call's own check of
the scene file. The warnings of the settle (a recording that became `failed`) come with every result, refused ones
included.

**A replay checks again when it runs.** A replay queued by a read (a view of a crashed record) runs after any call
queued before it. When it runs it does nothing unless the record still belongs to the same approval, the scene is
approved and not `approving`, the record's `runId` is the one it was queued for, and the record is still an
interrupted run (`running`, or a `runId` with planned items). So a Reopen or Update continuity that reconciled the
record first is never followed by an apply of an item it left planned. A replay keeps the interrupted run's `runId`
while it runs, so a crash during the replay is replayed again by the next app run. A record left `running` with no
`runId` (by an older app's replay that crashed) is not replayed: the first read ends it as the reconcile ends a
crashed run (nothing applied, status from its steps), so Retry and Stop work on it again.

The same reconcile runs at the two other places planned items are dropped: **Stop continuity** (before they become
`abandoned`) and **Retry's Record of a step** (before the step's planned items are replaced). A run that fails
while applying ends as S3 says (`runId` null); its item applied without a mark is found by the next reconcile, or
recognized by Retry's apply.

So the snapshot of step 3.0 never holds a `pending` op or a half-applied item.

**While an S4 intent is set, the old record does not change.** Undo and Edit are refused while `approving` is set
("An approval of this scene is being saved. Try again in a moment."). The intent is settled before any other
changing call on the scene (12.4 "Replay"), so this refusal is seen only in the moment between two steps of the
same call.

**Order.** Settle a leftover `approving` intent (12.4 "Replay"), then pending recordings and the old record (above,
their own steps, which may write), then the size check (reads only), then step 1 (12.8 gives the same order). A refusal by the size check leaves the files exactly as the settle left them.

**Size check, before anything of the approval is written** (Approve after Reopen and Update continuity). `carryPlan(record)` (pure,
12.5) works out what the new record would carry. When the **live** items alone would be over 2.5 MB or over 600
items, the call is refused with `conflict`, cause `size`, and nothing is written: "This scene's continuity list is too long to run again (712
items). Undo items you no longer need in the continuity panel, then try again." Replaced items never cause the
refusal: they are trimmed instead (12.5, "Size"). So a new record always fits under the 4 MB guard with a full
run's new items, and every item that is kept keeps its Undo.

#### Reopen

1. **One `withScene` step.**
   - When the scene file's byte hash is still `approved.fileHash`: one write of `index.json`: `reopened: { approval:
     approved, at }`, `approved: null`, step `review`, `activeVersion: approved.versionId`, `fileBase:
     approved.fileHash`, format 2.
   - When the file differs (Changed since approval): the file text becomes a new version `file` first, with S3's
     crash-safe version add: stage the `.part`, then the `index.json` write that lists the version **and** sets the
     fields above (with `activeVersion` = the new version and `fileBase` = the file's byte hash now), then the
     rename. So the author reviews what the file holds now, and the text edited in the Editor is never lost. The
     approved version stays in Versions.
   - The file is decoded as strict UTF-8, as `importFile` does. A file that does not decode refuses the Reopen with
     `importFile`'s sentence.
   - A scene with 100 versions whose file differs is refused with the S3 sentence ("This scene has 100 versions.
     ..."). A scene whose file still matches never needs a version.
   - **A missing or empty scene file** counts as changed (11.6), but there is no text to keep. Reopen then imports
     nothing: it reopens on the approved version, with `fileBase` = the file's hash now (`''` when missing). Approve
     then writes the approved text back into the file.
2. Nothing else. Reopen undoes no continuity item, writes no manuscript and starts no job.

| Crash point | On disk | Settle (next changing call on the scene, while no job owns it) |
| --- | --- | --- |
| after staging the `.part`, before the index write | an unlisted `.part`; the scene still approved | The `.part` is removed: an approved scene never drafts, so an unlisted `.part` there can only be a Reopen or Update continuity that did not finish. The file still holds the text. The author presses Reopen again |
| after the index write, before the rename | a listed `.part`; the scene reopened | S3's `settleParts` renames it (a listed `.part` is not damaged) |

#### Cancel reopen

One `withScene` write of `index.json`: `approved` = `reopened.approval`, `reopened: null`, step `approved`,
`activeVersion` unchanged. Format 1 again when `earlier` is empty. It needs no crash rule. The scene then shows
Changed since approval if its file differs from the restored approval, and its continuity record carries on in
whatever status it had.

#### Approve after Reopen

S3's Approve (11.5), with these changes:

1. **Record the intent.** `approving` gains `previous: reopened.approval.id` (and no `kind`, meaning `approve`),
   and, when Recording is on, `record` (12.8), in the same atomic write. The index is format 2 (it holds
   `reopened` and `previous`).
2. **Write the manuscript.** Unchanged.
3. **Mark it approved.** One `withScene` step, four writes in this order:
   0. **The snapshot (provisional).** `continuity-old/<previous>--<new id>.json` is the current `continuity.json`
      (which belongs to `previous`), plus `supersededBy` (the new approval id), `supersededAt` and `sourceRev` (the
      record's `rev`).
      - The name ties it to this exact intent, so a snapshot of an intent that was cleared can never be taken for
        the snapshot of a later one.
      - While `continuity.json` still belongs to `previous`, 3.0 always writes the snapshot again from it,
        overwriting a copy left by a crash. Nothing can change the record meanwhile (Undo and Edit are refused
        while the intent is set), so the copy is the same, and a stale copy is never used.
      - Once 3.1 has run, the snapshot is never written again.
      - When `continuity.json` is missing, damaged or for another approval, there is no snapshot. A damaged file is
        moved aside as 11.5 does (`continuity.damaged-<time>.json`, at most 5).
   1. **The new record** (`continuity.json`, format 2, `mode: 'rerun'`, `previous: { approvalId }`, status
      `waiting`, every step `todo`, `fileHash`). Its items are the old record's live and replaced items, carried by
      `carryItems(snapshot)` (pure, 12.5) from this intent's snapshot. Without a snapshot it carries nothing and
      gets the note "The earlier continuity record was missing or damaged, so its items cannot be undone from
      here."
   - **1b. The recording entry** (`training.json`, 12.8), only when `approving.record` is set: the approval's entry,
     copied from it. Skipped when an entry with that `choiceId` exists, so a replay writes it once. It always comes
     right before 3.2: **no write and no replay row marks an approval with a `record` approved without doing 1b
     first.** Without `record` there is no 1b.
     - **Recording never blocks an approval.** When 1b cannot write the entry (`training.json` is damaged, or the
       write fails), 3.2 still finalizes the approval: it writes the index without `approving` (so without `record`)
       and no entry exists. That approval is never recorded and never replayed (no `record` = no entry). The result
       carries the warning "This approval was not recorded for training: <reason>." (`guidedNotRecordedWarning`).
       A crash before 3.2 replays 1b once more by the same rule.
   2. **The index.** `approved: { id, versionId, textHash, fileHash, at }`, `earlier` gains `reopened.approval` with
      `supersededBy` = the new id and `snapshot` = whether 3.0 wrote one, `reopened: null`, `approving: null`, step
      `approved`, format 2. **This write publishes the snapshot as history**: from now on the index names it.
   - **Pruning**, after 3.2, its own `withScene` step: when more than 10 `earlier` entries have `snapshot: true`,
     the index is written first with the oldest of them set to `snapshot: false`, then that file is removed. A crash
     between leaves a file the index no longer names, removed as a leftover (12.1). The `earlier` entry itself stays
     (metadata only, `hasRecord: false` in the view).
4. **Scene status.** Unchanged (S3 step 4).
5. **Start continuity.** The rerun job (12.5), with `then` by 12.2's table.
6. **Recording** (12.8), when there is an entry.

**A first approval** (S3's Approve, no `previous`):
- **Recording on:** the same two additions: `approving.record` in its intent write, and 1b between S3's step 3.1
  (`continuity.json`) and 3.2 (the index). Because `record` is an S4 field, **its intent is format 2** (12.1) until
  3.2 clears it. So a crash before 3.2 leaves a scene that 0.54.0 refuses to write, and S3's own replay can never
  mark it approved without the entry. Once 3.2 has run, nothing S4-only is left and the index is format 1 again.
- **Recording off (or unavailable):** no `record`, no 1b. The intent and every write are S3's, byte for byte, at
  format 1, with S3's crash rules unchanged; a 0.54.0 desktop may finish it, and loses nothing, because nothing is
  recorded for it.

**Clearing an intent** (any "Clear `approving`" row below, and the `file` / `journal` conflicts of step 2) is one
`withScene` step that, in this order, removes this intent's provisional snapshot
(`continuity-old/<previous>--<approvalId>.json`), drops its `training.json` entry, and then writes the index
without `approving`. A crash between leaves only files that no index names, which the next changing call removes
(12.1).

#### Update continuity

1. **The intent and the version, one `withScene` step.** Main reads the scene file with `readBytes` and decodes it
   as strict UTF-8. Then, with S3's crash-safe version add: it stages the `.part`, then writes `index.json`, which
   lists the version (`from: 'file'`, made active) **and** sets `approving: { approvalId: 'a-...', versionId,
   textHash, baseHash: <the file's byte hash>, at, kind: 'update', previous: approved.id }`, then renames. The scene
   stays approved, on its old approval, until step 3.2.
   - **That index write is format 2** (`indexFormatFor`: an `approving` with `kind`). So a crash anywhere before
     step 3.2 leaves a scene that 0.54.0 refuses to write. S3's own Approve replay never sees this intent.
   - `approving.record` is in the same write when Recording is on, as in Approve after Reopen.
   - **A missing or empty scene file** is refused: "The scene file is empty, so there is no text to approve. Reopen
     the scene to approve a version again." A file that does not decode as UTF-8 is refused with `importFile`'s
     sentence.
2. **No manuscript write.** The file already holds the text.
3. **Mark it approved.** As "Approve after Reopen" step 3 (snapshot, new record, recording entry, index), with `fileHash` =
   `approving.baseHash` and `earlier` gaining the old `approved`.
   - **The file is read again first, in the same step,** holding the scene file's own lock (the one `saveFile` and
     every other in-app manuscript write take; the project chain first, then the file lock). A file changed since
     step 1 clears the intent (the replay's row for `kind: 'update'`) and the call answers stale: "The scene file
     was changed again while continuity was being updated. Look at it and try again."
   - An in-app save is ordered against this step: before it, the read sees it; after it, the scene shows Changed
     since approval. **An outside program's write** between the read and the 3.2 write cannot be locked out: the
     approval then names the old hash, the scene shows Changed since approval, and Update continuity is offered
     again.
4. to 6. As above.

#### Replay of a new approval

For `approving` without `kind` and without `previous` (a first approval), S3's replay table (11.5) is used with one
change: **when `approving.record` is set, every row that marks the approval approved does 1b first.** An intent
without `record` (Recording off, or written by 0.54.0) gets no entry, and S3's rows run unchanged. For the S4
intents, the rows are checked **in this order, first match wins** ("Do 3.2" means 1b when `record` is set, then
3.2):

| On disk | Crash point | Settle |
| --- | --- | --- |
| `continuity.json` belongs to `approving.approvalId` | between 3.1 and 3.2 (before or after 1b) | Do 1b (skipped when the entry exists) and 3.2 with the record's `fileHash` (the snapshot of this intent, if any, is the one 3.1 used) |
| `kind: 'update'`; the file's byte hash is `approving.baseHash` | after step 1 or 3.0 | Do 3.0 (written again from `continuity.json`), 3.1, 1b and 3.2 |
| `kind: 'update'`; anything else | the file was changed again before the approval was marked | Clear the intent (above). The new version stays in Versions; the scene stays approved on its old approval and shows Changed since approval. The author presses Update continuity again, which is a new intent with a new id and a new snapshot |
| `previous` set (Approve after Reopen); the file's decoded text equals the version text | after the manuscript write, or after 3.0 | Do 3.0 (written again), 3.1, 1b and 3.2 with the file's byte hash |
| `previous` set; the file's hash is still `approving.baseHash` | before the manuscript write | Clear the intent; the scene stays reopened in Review |
| `previous` set; anything else | the file was changed elsewhere meanwhile | Clear the intent; the scene stays reopened; the next Approve reports the `file` conflict |

**A missing snapshot.** When `continuity.json` was missing or damaged at 3.0, there is none, and 3.1 is built
without it, as step 3.1 says. A replay of 3.1 builds the same items, because it reads the same snapshot or the same
absence.

**After an intent is cleared, the old approval is current again.** Its record can be undone and edited as usual.
Its Undo history is never mixed with a later snapshot: a later Update continuity or Approve is a new intent, so it
copies the record as it then is into a new file.

**Cancel reopen** never meets a snapshot. Snapshots exist only between step 3.0 and the end of an approval intent,
and Cancel reopen is refused while `approving` is set.

**Why the update kind needs its own rows.** It writes no manuscript, so the file hash always equals `baseHash`. S3's
row "hash still `baseHash` → clear `approving`" would wrongly cancel every interrupted Update continuity.

### 12.5 Continuity runs again, with Undo

The owner's rule: on a new approval, continuity runs again for the new text. What no longer fits (the scene summary,
the chapter summary, tracked facts) is replaced and listed with Undo. Entries the earlier run created stay unless the
author undoes them. Undo and Edit keep S3's compare-and-set: they never overwrite a later author edit.

#### What the earlier record becomes

- **It is superseded and read-only.** Step 3.0 copies it into `continuity-old/<oldId>--<newId>.json` with
  `supersededBy`, `supersededAt` and `sourceRev`. The copy is provisional until step 3.2 names it in `earlier`, and
  it is removed if the intent is cleared (12.4). Once published, it is never written again. No call accepts its approval id for Undo, Edit,
  Retry or Stop (they name the current approval, 12.3). The panel shows it folded under **Earlier approvals**: its
  steps, items and statuses as they were, with "Replaced by the approval of <time>".
  - A `planned` item in it shows as "Not saved (replaced by a later approval)"; that is worked out on read.
  - A `blocked`, `waiting`, `failed` or `partial` record is superseded the same way. What it did not save is never
    applied: the new run works from the new text. Its planned items are reconciled first (12.4): one whose value is
    already in the novel is marked `saved` and so carried with its Undo; one proven not applied stays `planned`.
- **Its live and replaced items move to the new record.** `carryItems(snapshot)` (pure, `guidedScene.ts`) copies
  every item whose status is `saved`, `edited` or `replaced` into the new record:
  - the same id, kind, label, target, `before`, `after`, `savedAt`, status, rev, `replaces` and `replacedFrom`;
  - `carriedFrom: <old approval id>` (kept from the first record it came from), `pending: null` (pending ops were
    settled before the snapshot, 12.4).

  Items that are `undone`, `skipped`, `notSaved`, `abandoned` or `planned` are not carried: their value is not in
  the story and no Undo can bring it back.

  **Why `replaced` items are carried too.** Undo of a replacing item revives the item it replaced (below). If that
  item stayed behind in a snapshot, a fact or summary would come back into the story with no Undo anywhere. So the
  current record always holds every guided value in force for this scene, each with its own Undo and Edit, and the
  whole chain of replacements behind it. Undo works only from the current record.
- **The same id is kept on purpose.** An entry's file carries `guided_item: <itemId>`. `createGuidedEntry` and the
  entry Undo proof (11.5) find the entry by it, so a carried entry item still matches its file.

#### The rerun job

It is S3's continuity job (11.5) with the same steps, order, guards, replay and size ceilings. These differences
are worked out by pure functions in `guidedScene.ts`, so they are tested without a model:

| Step | First run (S3) | Rerun (S4) |
| --- | --- | --- |
| summary | writes the scene summary | the same request on the new text. The new `summary` item has `before` = the outline value read fresh, and `replaces` = the live carried `summary` item, if any. **Outside-edit rule at Record time:** when a live carried `summary` item exists and the fresh value is not its recorded `after`, the summary was changed outside guided writing since. The new item is then recorded as `skipped` and never applied (below). With no carried item, S3's rule applies (the summary is replaced, with Undo back to what it held) |
| entries | every new entity | the same request; `known` includes the carried entries, so only names not already in the bible become items (11.5 drops a name match). Carried entries stay, each with its Undo. An entry the new text no longer mentions is **not** removed by itself |
| state | the changes the model proposes | 12.5 "Facts", below |
| chapter | only for the chapter's last scene, when every scene of the chapter is approved and unchanged | when every scene of the chapter is approved and unchanged, **and** this scene is the chapter's last scene **or** the chapter already has a summary. A re-approval of a middle scene makes that summary out of date, so it is written again. `replaces` = the live carried `chapterSummary` item, if any, with the same outside-edit rule as the summary |

**When a replacing item is applied** (its guarded call succeeds), the same `continuity.json` write that marks it
`saved` sets the carried item it `replaces` to `replaced`. That is one write, so no crash point lies between them.
A `replaced` item shows "Replaced by the new text" and has no buttons.

**When the new value cannot be written**, the carried item stays as it is, live, with its Undo.
- An outside change, found at Record time (the rule above) or by the guarded compare-and-set at apply time, makes
  the new item `skipped` with the reason "The scene's summary was changed outside guided writing; it was kept."
  The proposed text stays readable in the item and in the reply file.
- A failed or `notSaved` step writes nothing.

#### Facts

**What the model is shown.** The existing Update state request lists two things (`novelRun.ts`): the facts in force
before the scene (`stateBefore`, which leaves out facts with `from` = this scene and keeps facts ended at it), and
"already recorded at this scene" (`factsAtScene`). With the earlier run's facts listed as recorded, the model would
propose only new changes and could never say an earlier fact is wrong. So the rerun builds the request's `facts` as
if the earlier run had not happened:

- facts that are targets of a live carried `stateAdd` or `stateEdit` item are left out;
- facts that are targets of a live carried `stateEnd` item are listed with `until: null`.

This is a copy made for the request; nothing is written. Facts added or ended at this scene outside guided writing
are listed as they are.

**Matching the new changes to the carried ones** (`matchRerunState(carried, proposed)`, pure). A fact's key is its
entity, kind and `about`.

| New proposal | Carried item | Result |
| --- | --- | --- |
| add, same key, same value (compared after trimming and folding case) | live `stateAdd` or `stateEdit` | Nothing new. The carried item stays, with its Undo |
| add, same key, a different value | live `stateAdd` or `stateEdit` | A **`stateEdit`** item: the same fact id, `before` = the fact as it stands (the carried item's `after`), `after` = the fact with the new value and `about`, `replaces` = the carried item. Applied with `statePatch([{ op: 'edit', factId, changes: { value, about }, expect: <before without id> }], { file, hash })`, the real `StateOp` shape (`novel.ts`: `changes` and `expect` are `Partial<Omit<StateFact, 'id'>>`); the id is stripped from `before` as S3's Undo does (`scenes.ts`) |
| add with no carried fact of that key | none | A new `stateAdd` item (S3) |
| end of a fact | a live carried `stateEnd` of the same fact | Nothing new; the carried item stays |
| end of a fact | none | A new `stateEnd` item (S3) |
| (nothing) | a live carried `stateAdd`, `stateEdit` or `stateEnd` the new reply does not mention | **Kept**, with its Undo. Listed under "Kept from the earlier approval" |
| several proposals of one key | several carried facts of that key | Equal values pair first; the rest pair in list order; what is left over is a new item or kept, by the rows above |

- **Why an unmentioned fact is kept and not removed.** A model run is not repeatable: a second reading of almost
  the same scene often leaves out facts that are still true. Removing them would lose good facts without the
  author asking. The author can undo any kept fact. Decision 2 in 12.12 checks this.
- **Why a replaced fact is edited in place and not ended and re-added.** The fact keeps its id, so later scenes'
  records, `stateEnd` items and basis hashes that name it stay valid.

**Edit-in-place guard.** The `stateEdit` apply compare-and-sets on `before`, which is the carried item's recorded
`after`. That value includes any Edit the author made through guided writing, because S3's Edit writes the edited
value into `after`.
- A fact the author changed **outside** guided writing (state tab, phone) does not match. That proposal is `skipped`
  with "This fact was changed outside guided writing; it was kept."
- So an author edit is never overwritten without a recorded value to undo back to.

**What the real store checks** (`applyStateOps` and `expectHolds` in `src/main/novel/state.ts`, read 2026-12-10).
The op shapes above were checked against them:
- `expect` may name only `entity`, `kind`, `value`, `about`, `from` and `until`. An `id` in it is refused as "The
  expected fact is not valid.", so `before` / `after` are always passed without their id. A null and a missing
  `about` / `until` count as equal.
- `changes` fields equal to the fact's (after trimming `value`) are ignored. If nothing is left, the op is refused
  ("There is nothing to change."). A `stateEdit` is made only when the folded values differ, so its apply always
  has a change. An Undo whose `before` equals the fact now cannot happen while the fact is still `after`.
- An edit that would make the fact equal to another recorded fact is refused ("That would repeat a fact that is
  already recorded."), and so is a fact that fails `checkFact`.
- **Any rejection of a `stateEdit` apply** (`rejected` not empty) makes the item `skipped`, with the store's reason
  in its note: "This fact was changed meanwhile." for the `expect` refusal, and the store's own sentence for the
  others. The carried item stays live, with its Undo. An Undo or Edit that the store rejects is refused with
  `changed` and the store's sentence, as S3 does (`scenes.ts`, "Edit it instead.").

**Replay rows for the new kind** (added to 11.5's table):

| Kind | Apply | Already applied when |
| --- | --- | --- |
| `stateEdit` | `statePatch([{ op: 'edit', factId, changes: { value: after.value, about: after.about }, expect: <before without id> }], { file, hash })` | The fact equals `after`. If it equals neither `before` nor `after`, the item is `skipped`: "This fact was changed meanwhile." |

#### Undo and Edit on a rerun record

S3's three steps (pending op, guarded store write, close), its no-op refusals and its settle table, unchanged. What
each item undoes:

| Item | Undo (compare-and-set on `after`) | Undo also |
| --- | --- | --- |
| a new `summary` / `chapterSummary` that `replaces` a carried item | `setScene` / `setChapter` back to `before`, which is normally the earlier run's value | The close write (step 3) sets the replaced item back to its status before it was replaced (`saved` or `edited`), so it is live again with its own Undo |
| a `stateEdit` | `statePatch([{ op: 'edit', factId, changes: { value: before.value, about: before.about }, expect: <after without id> }])`: back to the earlier run's value. Edit of a `stateEdit` uses S3's stateAdd Edit path (`changes` = the new fact without id, `expect` = `after` without id) | As above, for the carried `stateAdd` or `stateEdit` it replaced |
| a new `stateAdd` / `stateEnd` / `entry` | as S3 | nothing |
| a carried item (live) | exactly as S3: it is the same item | nothing |

- **Edit** of a `stateEdit` is a fact Edit (`{ kind: 'fact', ... }`), as for `stateAdd`.
- **Undo of a carried `stateAdd` or `stateEdit` that was replaced** is not offered: its status is `replaced`. The
  author undoes the replacing item first, which makes it live again.
- **The status a replaced item returns to** is kept on the item while it is replaced (`replacedFrom: 'saved' |
  'edited'`, set in the same write that sets `replaced`), so the Undo close step needs no guess.
- **Settle** of a pending Undo of a replacing item uses S3's table. When it closes the op, it also restores the
  replaced item, in the same write.

#### A third approval and beyond

Each new approval supersedes the record before it and carries its live and replaced items. The current record
therefore holds every guided value in force and the chain of replacements behind each one; the snapshots are only
history.

- Undo of run 3's replacing item restores run 2's value, and run 2's item becomes live again, with its Undo.
- Undo of that run-2 item restores run 1's value, and run 1's item (carried as `replaced`) becomes live again, with
  its Undo.
- So any number of Undos walks back down the chain, and every value it restores has an item of its own.
- At most 10 snapshots are kept (12.1). Undo never needs a snapshot.

#### Size

- The ceilings of 11.1 (60 new entries, 100 new state items per run) apply to the **new** items of a run. A full
  set of new items stays under about 1.2 MB (11.1).
- **The chain is trimmed, never the live items.** `carryItems` keeps every live item. Replaced items are kept
  newest first, while the carried part stays under 2.5 MB. That leaves room for a full run's new items under the
  4 MB guard.
  - When an old replaced item is dropped, the item that replaced it keeps its Undo. Its `replaces` becomes null, so
    an Undo there restores the older value by value, and that value then has no item of its own. The record notes
    "Older values of 3 items are no longer listed."
  - At the field limits this happens after about two replacements per item. With real text sizes it happens much
    later.
- **Live items grow with each rerun**: new entries and new facts are kept, and none is dropped by itself. So
  `carryPlan(record)` (pure; it returns the live size, the live count and the trimmed replaced set) is checked
  **before** an Approve after Reopen or an Update continuity writes anything (12.4, "Size check"). Over 2.5 MB or
  600 live items, the approval is refused with a plain sentence, and nothing is written. The author can Undo items
  they no longer need (an undone item is not carried) and try again. Nothing is ever dropped without the author,
  and no kept item loses its Undo.
- The candidate record's size (carried part plus the ceiling allowance of 1.2 MB for new items) is therefore always
  under the 4 MB guard. The guard stays as the last check at Record time, as in 11.5.
- The 4 MB guard and the reply files are unchanged (11.5, "Size"). The test list (12.11) has a rerun of a full record.

#### Later scenes

- S4 does not re-run continuity of later scenes by itself. Their summaries and facts were made from the old text.
  They keep their own Undo, and their rows show 12.2's "Written before ... was approved again" line.
- A later scene's `chapterSummary` item whose value a rerun replaced gives `changed` on Undo, by S3's
  compare-and-set. It is never overwritten.
- A scene not approved yet, whose round or plan used a summary or fact the rerun changed, shows **Redo with the
  change** (11.6).

### 12.6 Check before approve

**It is the Writing consistency check, run on the version under review.** It uses the existing Stage 3 check
(`writing-mode-design.md`, "Consistency check"): the same request, `CHECK_SCHEMA`, `parseCheckReplyResult`,
`dedupeFindings` and at most 20 findings. A new guided prompt would need its own real-model check, and the
existing one already reads the bible, the story so far and the state before the scene.

| Job | Vehicle: `action` and context | Task | Reply budget | Schema and parser | Stores |
| --- | --- | --- | --- | --- | --- |
| **Check** | `checkScene`, the scene, `text` = the version text (not the file), cursor at the end, no selection, no note; `fitRequest` as `WritingRuns` builds it; `wholeSceneProblem` refuses a scene too long for the model | the existing check task | `max(1024, project replyTokens)`, as `WritingRuns` | `CHECK_SCHEMA`, `parseCheckReplyResult`, `dedupeFindings`; each finding gets `key = findingKey(f)` | `index.json` `check` |

- **Model.** The Planning model (the project's model when the story has no separate Planning model), with 11.4's load
  rules, gate, hold and busy mark.
- **Storing.** When the job ends `done`, one `withScene` write sets `check` (12.3), bound to `versionId` and
  `textHash`. A newer check replaces the older one. Approve does not read it.
- **Failure.** Stop, a reply that does not parse, a refusal or a cut reply stores nothing, by 11.4's rules (**Show
  the reply**, **Retry**). Nothing needs replaying after a crash: the only write is that one step.
- **Not recorded** for training data, as the Editor's Check is not (12.8).

**The findings on the screen.**

- The list shows the findings of `check` that are not in the scene's `dismissed` keys (from `.rulz/checks.json`, so
  a finding dismissed in the Editor's Checks tab is hidden here too, and the other way round). **Show dismissed**
  brings them back with **Bring back**.
- When `check.versionId` is not the active version, or its text hash differs: "This check was made for another
  version." with **Check again**.
- Each finding shows its type, quote, problem, what it conflicts with and the suggestion, with:
  - **Open**: `locateQuote(versionText, quote)` (Stage 3, pure). Desktop: the quote is selected and scrolled to in
    the Review text. Phone: the paragraph that holds it is marked and scrolled to. A quote that is not found says
    "Not found in the text", and Fix still works on a paragraph the author picks.
  - **Fix**: the selected part (the quote's range, widened to whole paragraphs, 11.4) goes to **Ask for changes**,
    with the suggestion in the note box. The author can change the note before sending. It is S3's part change
    (`kind: 'change', scope: 'part'`), plus `findingKey`, so the result is a normal tracked change with
    accept / reject. It makes a version `part`, whose note is the note that was sent.
  - **Dismiss**: `novel:dismissFinding(folder, sceneId, key, true)` (Stage 3, already on the phone's list).
- **Approve stays possible** with open findings. Approve shows no warning; the findings stay listed until the
  version changes.

**Why no `'fix'` kind.** A Fix is a part change with a note. A new `from` or change kind would make an S3 copy of the
parser call the index damaged (`parseSceneIndex` checks `from` against its list). Versions shows the version's note
(the suggestion as sent), which is enough to tell a Fix apart. `findingKey` lives only on the change file while it
waits, so the finding can be marked "Fix waiting".

### 12.7 Story finished and Export the book

#### Story finished

- **When.** `GuidedSceneList.finished` (S3): every scene of every non-blank chapter is approved. A reopened scene is
  not approved, so a reopened story is not finished.
- **The view** replaces the Ready to write card while the story is finished:
  - "Story finished", the word count per chapter and in all;
  - the scenes that show Changed since approval, each with **Update continuity** and **Open in the Editor**;
  - **Export the book**, **Add a chapter** (S2's chapter guide action) and **Reopen a scene** (opens the chapter
    guide).
- `guided:book(folder)` gives the preview (12.3) on both screens. It reads the outline, each scene's index and its
  approved version, and writes nothing. A scene that is not approved, reopened, or damaged so that its approval
  cannot be read gives a line in `problems` ("Chapter 2, Scene 3 is not approved."), and Export is off while
  `problems` is not empty. Each scene of the preview carries `journal` (added in S4 phase 2, optional): the scene
  file has unsaved Editor edits, which the book never uses, so the dialog can say so.

#### What goes into the book

`buildBook(preview, texts, opts)` (pure, `guidedBook.ts`) makes one model of the book that all four writers use.

- **Title**: the project's title.
- **Author and language** (the owner's answer, 2026-12-10): the request's `author` and `language` (12.3), which
  the dialog shows prefilled from the story settings `bookAuthor` and `bookLanguage` (12.1). Main checks them with
  the same rules as `checkSetupPatch`.
  - Author: optional, and written only when set. Nothing is taken from the PC's user account.
  - Language: default `en`.
- **Chapters**: non-blank chapters in outline order. The heading is "Chapter N: <title>", or "Chapter N" when the
  title is empty or already reads "Chapter N". N counts non-blank chapters.
- **Scenes**: in outline order, separated by a scene break (`* * *`). Scene titles are not printed, as in a printed
  book (decision 5 in 12.12).
- **Which text.**
  - `approved`: the approved version's text (`versions/<approved.versionId>.md`, its `textHash` checked against
    `approved.textHash`).
  - `changed` (Changed since approval) and `unreadable` (the approved version is missing, damaged or does not match
    its hash): **the author is asked**. When the preview has any such scene, Export asks once: "2 scenes were
    changed in the Editor after approval: Chapter 1, Scene 2; Chapter 4, Scene 1." with **Use the approved text**
    (the default) and **Use the text in the files**. For an `unreadable` scene, "approved text" is impossible: the
    dialog says "The approved text of Chapter 3, Scene 1 cannot be read; its file text is used." and that scene
    always uses its file.
  - The file text is read with `readBytes` and decoded as strict UTF-8. A file that does not decode makes the export
    fail with the scene's name. The desktop's unsaved edits (journal) are never used; the dialog says so when a
    scene has a journal.
- **The text itself** (`bookBlocks(text)`, pure). Scene files are Markdown-flavoured prose, so a small, fixed subset
  is understood and everything else is literal text:

  | In the scene text | Markdown file | Plain text | Word and EPUB |
  | --- | --- | --- | --- |
  | Blocks split by blank lines | kept as written | blank line between paragraphs | one paragraph each |
  | A single line break inside a block | kept | kept | a line break (`<w:br/>`, `<br/>`) |
  | A block that is only `***`, `* * *`, `---` or `___` (a break inside a scene) | kept | `* * *` | a scene break |
  | A block starting with `#` to `######` and a space | kept | the text without the `#`s | a subheading (Word style `Heading2`, EPUB `<h3>`) |
  | `**bold**`, `__bold__` | kept | the markers removed | bold |
  | `*italic*`, `_italic_` (for `_`, only at word edges) | kept | the markers removed | italic |
  | `\*`, `\_`, `\#` | kept | the character alone | the character alone |
  | Anything else (lists, links, HTML, tables) | kept | literal | literal text, escaped |

  - Line endings become LF in every output.
  - A tab stays a tab in Markdown and plain text, and becomes `<w:tab/>` in Word and a space in EPUB.
  - Unmatched markers are literal.
- **Characters XML cannot hold** (U+0000-U+0008, U+000B, U+000C, U+000E-U+001F, U+FFFE, U+FFFF and lone
  surrogates) are removed from Word and EPUB output, with one warning: "3 characters that Word and EPUB cannot hold
  were left out." Markdown and plain text keep them. Every XML text is escaped (`&`, `<`, `>`, `"`, `'`).
- **Limits.** A book over 20,000,000 characters is refused before anything is written: "The book is too long to
  export in one file." It is refused before the texts are read in full: the approved versions' file sizes are summed
  first (more than 3 bytes per character is impossible in UTF-8, so over 60,000,000 bytes is surely over), and then
  the texts stop being read as soon as the running count passes the limit. The preview gives it as its problem.

#### The four formats

| Format | File | Contents |
| --- | --- | --- |
| Markdown | `<name>.md` | `# <title>`, then `by <author>` on its own line when an author is set, a blank line, then per chapter `## <heading>` and the scene texts as written, `* * *` between scenes; UTF-8 without BOM, LF. The language is not written (Markdown has no standard place for it) |
| Plain text | `<name>.txt` | The title, `by <author>` when set, a blank line, then per chapter the heading, a blank line and the paragraphs, `* * *` between scenes; UTF-8 without BOM, LF |
| Word | `<name>.docx` | A minimal WordprocessingML package (below) |
| EPUB | `<name>.epub` | EPUB 3 (below) |

**Word (.docx) parts**, each hand-built XML from `guidedBook.ts`'s writers:

- `[Content_Types].xml`: defaults for `rels` and `xml`, overrides for `/word/document.xml`, `/word/styles.xml`,
  `/docProps/core.xml`;
- `_rels/.rels`: officeDocument → `word/document.xml`, core-properties → `docProps/core.xml`;
- `word/_rels/document.xml.rels`: styles → `styles.xml`;
- `word/styles.xml`: `docDefaults` with `<w:lang w:val="<language>"/>` (so Word's spelling check uses the book's
  language), then `Normal` (12 pt, space after 8 pt, line 1.15), `Title`, `Subtitle` (the author line),
  `Heading1` (`pageBreakBefore`, `keepNext`), `Heading2`, `SceneBreak` (centred);
- `word/document.xml`: the title paragraph, a `Subtitle` paragraph "by <author>" when an author is set, then per
  chapter a `Heading1` paragraph and the paragraphs. Each run is
  `<w:r>` with `<w:b/>` / `<w:i/>` as needed, and the text in `<w:t xml:space="preserve">`. No `sectPr`: Word uses
  its default page;
- `docProps/core.xml`: `dc:title`, `dc:language`, `dc:creator` (only when an author is set), `dcterms:created` and
  `dcterms:modified`. No last-modified-by, and nothing from the PC's user account.

**EPUB 3 parts**, in this order in the zip:

1. `mimetype`: the bytes `application/epub+zip` (no newline). The **first** entry, **stored** (compression level 0),
   with no extra field.
2. `META-INF/container.xml`: one `rootfile`, `full-path="OEBPS/content.opf"`,
   `media-type="application/oebps-package+xml"`.
3. `OEBPS/content.opf`: `<package version="3.0" unique-identifier="bookid" xml:lang="<language>">`.
   - Metadata: `dc:identifier id="bookid"` (below), `dc:title`, `dc:creator` (only when an author is set),
     `dc:language` (the book's language), and `<meta property="dcterms:modified">` in `CCYY-MM-DDThh:mm:ssZ`.
   - Manifest: `nav.xhtml` with `properties="nav"`, `style.css`, `title.xhtml`, `chapter-NNN.xhtml`.
   - Spine: `title.xhtml`, then the chapters in order.
4. `OEBPS/nav.xhtml`: `<nav epub:type="toc" id="toc">` with an `<ol>` of the chapter headings linking to their
   files.
5. `OEBPS/title.xhtml`, `OEBPS/chapter-001.xhtml` and on: XHTML 5 (`<!DOCTYPE html>`, `xmlns` and `xmlns:epub`,
   `xml:lang` and `lang` = the book's language, a `<title>`). The title page has the title and, when set, "by
   <author>". A chapter is `<h2>` plus `<p>` paragraphs; a scene break is `<hr
   class="break"/>`.
6. `OEBPS/style.css`: a few rules (paragraph spacing, a centred break, headings).

- **The identifier** is `urn:uuid:` plus a UUID made from a hash of `guided.json`'s `createdAt` and the words
  "rulz-book". It is stable across exports of the same story, so a reader replaces the old copy, and it holds no
  path or name.
- **Author and language** come from the request (above). With no author set, no `dc:creator` and no "by" line are
  written anywhere.
- **No `toc.ncx`.** EPUB 3 does not require it; EPUB 2-only readers are not a target.

#### The zip library: fflate

**Choice: one small pure-JS zip library, [fflate](https://github.com/101arrowz/fflate), and hand-built XML for
both Word and EPUB.** A library per format was turned down.

| | fflate + hand-built XML | A library per format (e.g. a docx library and an EPUB library) |
| --- | --- | --- |
| Size | One package; the zip part is a few kB minified. LLM Suite bundles it into `out/main` (main's devDependencies are bundled, as `pdfjs-dist` is), so nothing is added to the installer's `node_modules` | Two packages, each with its own dependency tree; the common docx libraries pull in a zip library and more |
| License | MIT | Varies; each must be checked, and its dependencies too |
| Native code | None | Usually none, but each tree must be checked |
| CI | Pure JS, runs in vitest on Windows and Linux; no binaries | More to install and update |
| EPUB control | We decide the order and the stored `mimetype` (`zipSync` keeps the order of the object's keys, and a per-file `level: 0` stores) | Depends on the library |
| Work | About 400 lines of XML writers and their tests | Less writing, more checking of what the libraries emit |

- **Use.** `zipSync` (not the async `zip`, so the order is certain) with the entries in the order above,
  `mimetype` given as `[bytes, { level: 0 }]`, the rest at level 6, and `mtime` set to the export time. This was
  checked in fflate's documentation (2026-12-10). The builder checks two more things in the tests instead of
  trusting it: that the `mimetype` entry has no extra field, and that the order is kept (12.11).
- **Pinned** to an exact version, as every dependency of the app is. The **orchestrator** adds it to
  `apps/rulz-llm-suite/package.json` (`devDependencies`) and installs it before phase 1, because worktree tests use
  the shared `node_modules` (no `npm ci` per worktree).

#### Where the files go

- **Desktop: a folder the author picks.** **Export the book…** opens the export dialog: **Author name** (a text
  box, empty allowed) and **Language** (a list of common languages with English first and selected by default, plus
  "Other…" for a typed tag), both prefilled from the story settings; the four formats as checkboxes (all on); the ask
  about changed scenes (when any); and **Choose a folder…** (`dialog:pickFolder`). Then
  `guided:exportBook({ ..., author, language, rev, to: { kind: 'folder', path } })`.
  - **Saving the two fields.** Before building, main saves `bookAuthor` and `bookLanguage` through the same code as
    `guided:setSetup` (`GuidedStore.setSetup`), with the request's `rev`, as a step of its own; it is skipped when
    both are unchanged. `setSetup` throws S1's stale error for an old rev; the handler turns it into the result
    `reason: 'settings'` with `GUIDED_STALE_MESSAGE` and the story now, and nothing is exported. The dialog
    **keeps what the author typed** in both fields and offers the story's saved values beside them with **Use
    these** (typed text is never lost; both apps do it); the next Export sends the new `rev`. A wrong value gives `reason: 'settings'` with the setup sentence (12.1) and `story: null`.
  - **After a save** main sends `guided:changed` (kind `story`) with the new story at once, and every result of
    that call, success or failure of the book step, carries it as `saved` (12.3). Both screens and the other
    screen then hold the new rev. `guided:bookText` takes the same three
    fields and saves them the same way.
  - The folder must exist, be absolute, and lie **outside the project**, or be the project's `Exports` folder or a
    folder inside it. `.rulz`, `manuscript`, `bible` and the project folder itself are always refused
    (realpath, case-insensitive, `isInside`, as `exportRecords` checks). The message is "Choose a folder outside the
    project, or its Exports folder."
- **Phone: the project's `Exports` folder** (`to: { kind: 'project' }`, 12.7 "Phone"). Main creates
  `<project>/Exports` when missing. The store's watcher reports changes there, but `onExternalChange` ignores any
  path outside `USER_PATH` (`style.md`, `bible/*.md`, `manuscript/*.md`), so these files never become entries or
  scenes. A test keeps this true (12.11).
- **Names.** `<name>` is the project title slugged (`slugify`, as the records export). When any of the chosen formats
  already exists under that name, all of them get the same suffix: `<name> (2).md`, `<name> (2).epub`, ... So the
  set matches. That first look only picks a likely-free suffix; what guarantees **nothing is ever overwritten** is
  the publish below.
- **Writing: publish without replace.** No check-then-rename (another program could create the name in between).
  Every file is built in memory first. Then, per format:
  1. Write it to `.~<name>.<tag>.tmp` in the same folder, opened with `'wx'` (exclusive create; `<tag>` is 8 random
     hex characters), and fsync it.
  2. Publish it with `fs.link(tmp, final)`, which fails with `EEXIST` when the name exists and never replaces a
     file, then unlink the tmp.
     - Where hard links are not supported (`EPERM`, `ENOTSUP`, `EXDEV`, for example on FAT or exFAT drives and
       some network shares), it writes the final name directly with `fs.open(final, 'wx')` and fsyncs. That is
       also an exclusive create.
  3. Record what this export owns: the final name, the `dev` and `ino` from `fstat(fd, { bigint: true })` of its
     own handle (or of the tmp, which the link shares), and the bytes' sha256. `bigint` because a Windows file id
     can pass `Number.MAX_SAFE_INTEGER`, and a rounded number could match another file.
  - **A name taken at the boundary** (`EEXIST` on publish): the whole set moves to the next suffix. The files of
    this export already published are removed by the rollback rule below, and the export starts again at the next
    suffix, at most 20 times ("Could not find a free file name in that folder.").
  - **Rollback** on any failure removes only what this export owns. Each recorded final name is `lstat`ed
    (`bigint`) and read, and unlinked only when its `dev`, its `ino` **and** its sha256 all still match. A file of
    the same name that another program put there **before that check** is not touched.
    - The hash is there because file ids are not dependable everywhere. On FAT and exFAT (where the fallback runs)
      Windows makes the id from the directory entry, so a replaced file can get the same id. With the hash, a file
      that passes the check holds exactly the bytes this export wrote.
    - **The rule is not airtight.** Between the check and the unlink there is a short window (Node has no unlink by
      handle). If another program deletes this export's file and puts its own under the same name inside that
      window, the rollback removes the other program's file. That is accepted as a race the app cannot close on
      Windows; it needs another program to replace a just-written export file within milliseconds of a failed export.
    - Its own tmp files are removed the same way. The error names the format: "The export failed
    while writing the EPUB: <reason>."
  - **After a crash** (the app or the PC stops mid-export) there is no restart recovery, by design: what is left is
    clearly named and never damages anything.
    - Leftovers are some published files of the set. On the link path they are complete, because each was fsynced
      before it got its name.
    - **On the `'wx'` fallback a crash can leave a partial file under its final name**, because that path writes
      the final name directly. The app cannot tell it from a finished file afterwards. It is accepted: the fallback
      runs only where hard links fail, the next export still uses a new suffix, and the result of every finished
      export lists its files, so a file not listed there was not finished.
    - Also possibly a tmp file `.~<name>.<tag>.tmp`.
    - The next export to that folder picks a new suffix for its whole set, so it never mixes with them.
    - **Nothing is removed automatically after a crash.** A name and an age do not prove that this app made a file
      in a folder the author chose, so the app never deletes a file there that it cannot prove it made in the same
      export. Leftovers stay until the author removes them.
    - The author is told: an export after a crash looks for files matching the tmp pattern (`.~`, the slug, a dot,
      8 hex characters, `.tmp`) in the chosen folder and, when there are any, adds a warning to the result: "This
      folder has 2 unfinished export files from an earlier export (names starting with .~). You can delete them."
      It only lists them; it deletes nothing.
  - The result lists file names only, never a full path.

#### Phone

The phone can do two things, and the PC does the work in both:

1. **Share the book as Markdown or plain text** (`guided:bookText`). The phone passes the text to Android's share
   sheet (`navigator.share({ title, text })`), or copies it when sharing is not available. This is what Adventure
   already does with `adventure:exportMarkdown` on the phone. It is the format a phone can use at once: a notes
   app, an e-mail, a chat.
   - **Limit: 300,000 characters** (about 50,000 words). Android's share sheet passes the text through a system
     message that fails at about 1 MB, and the phone link takes 4 MB per message. Over the limit: "The book is too
     long to share from the phone (412,000 characters). Save it on the computer instead."
2. **Save on the computer** (`guided:exportBook` with `to: { kind: 'project' }`). All four formats are written into
   `<project>/Exports`, and the result lists the file names. This is how a phone author gets the Word and EPUB files:
   the phone cannot pick a folder on the computer, and the files land somewhere fixed and easy to find from the PC,
   or through whatever sync the author uses for the project folder.

Both show the same **Author name** and **Language** fields as the desktop dialog, prefilled from the story
settings, and send them with the request. (A 0.7.0 phone has no book channels at all, 12.10, so every caller sends
the three fields; they are required.)

The phone never receives a .docx or .epub over the link: building them is the PC's job, and sending binary files to
the phone's share sheet would need a file plugin the app does not have.

### 12.8 Recording for training data

**It uses the existing Stage 4 recording** (`writing-mode-design.md`, "Stage 4 design"): `.rulz/records/<date>.jsonl`,
`NovelStore.record` (which checks the project's **Recording** switch on every line, and validates the line), and
`novel:exportRecords` (`train.jsonl`, `pairs.jsonl`, `manifest.json`). Guided writing adds lines; it adds no file
of its own beside the records.

#### When something is recorded

- **Only when the project's Recording switch is on** (`project.recording !== false`, on by default). Main checks it
  through `NovelStore.record` on every line; with the switch off, every call returns false and nothing is written.
  Turning it on later does not record what happened before.
  - **For an approval, the switch is read once**, when its intent is written (step 1 of 12.4). When it is on,
    `approving.record` is saved in that same write and copied into `training.json` before the approval becomes
    final (below). When it is off, nothing is saved, and an approval without `record` is never recorded, even after
    a crash and even when the switch is on by the time it is replayed. An approval decided "on" whose lines are not yet
    written stops for good if the switch is turned off before they are written (below).
- **Only requests started from the computer's window.** A job whose owner is a phone is not recorded, which is
  today's rule: the phone cannot call `novel:record`, and its Writing jobs record nothing.
  - **Outcomes are written whichever screen approves.** An approval is the author's choice about requests that
    were already recorded on the computer, not a new request. So approving from the phone still turns them into
    training rows. Decision 4 in 12.12 checks this.
  - A version drafted on the phone has no request line, so it is never chosen or rejected in the data.
- **What is recorded:** model-written prose. That means drafts (beat by beat or whole), Write it again, and the
  selected-part change (with Fix).
- **Not recorded**, like the Editor's structured actions: Q&A, plans, the whole-scene change (its reply is a JSON list
  of edits, not prose), Check and continuity.

#### The lines

Every request line gets a new optional field (record format stays 1; an older app drops the field and still reads
the line):

```ts
// src/shared/novel.ts
export interface RecordRequestLine {
  // ... every Stage 4 field
  /** S4 guided writing: where the request belongs. variant is 'guided'. */
  guided?: { sceneId: string; versionId: string | null; planId: string | null; beat: number | null; changeId: string | null }
}

/** S4: written at an approval; joins chosen and rejected versions for the pairs (12.8). */
export interface RecordChoiceLine {
  format: 1
  type: 'choice'
  id: string // 16 hex
  at: string
  sceneId: string
  approvalId: string
  chosenVersionId: string
  /** Versions of this scene the approval replaced: drafted from a plan by the model (draft, again) and not on the
   *  approved version's line. */
  rejectedVersionIds: string[]
}
```

| When | Line(s) | Content |
| --- | --- | --- |
| A draft or Write it again ends, **whole** method | one `request` | `action: 'draftScene'`, `variant: 'guided'`, the messages exactly as sent, model, sampling, adapters, `alts: [{ index: 0, seed, generated: <the version text>, finish }]` (`stop`, `stopped`, or `length` for a cut reply), `guided: { sceneId, versionId, planId, beat: null }` |
| A draft or Write it again ends, **beat by beat** | one `request` **per beat** | Beat 1: `action: 'draftScene'`; beat k > 1: `action: 'continue'`. `generated` = that beat's text only, `guided.beat` = k - 1 |
| A selected-part change job ends | one `request` | `action: 'rewrite'`, `variant: 'guided'`, `generated` = the new text of the range, `guided.changeId` |
| The author decides a part change (`decideChange`) | one `outcome` | `accepted` (the edit kept) with `region` = the new text's offsets in the new version and `replaced` = the base range's text; or `rejected` |
| Approve (also Approve after Reopen and Update continuity) | `outcome` + `final` per request of the approved version's line; one `choice` | below |

**At an approval.** The approved version's **line** is the version and its parents (`parent`) back to the root
draft or again version it was made from (via edits, whole changes, part changes), plus the part changes on that
line.

- **Root draft requests on the line: `accepted`, alt 0.**
  - Whole method: `region: { start: 0, end: <root length> }`, `replaced: ''`.
  - Beat by beat: each beat's region is its span in the root version text, `replaced: ''`.
  - Then a `final` line with reason `action`, worked out by Stage 4's rule against the approved text. A whole draft
    always locates, so `final.text` is the approved text, and the author's edits on the line become the training
    target (`meta.final: true`, and an edit pair with the export's **Edit pairs** option). A beat locates when the
    text before and after its span is unchanged, else `final` is null with reason `outside`, and the beat's own
    text is used (`meta.final: false`). This is Stage 4's rule as it stands.
- **Part-change requests on the line** already have their outcome. They get a `final` the same way.
- **Root draft requests of other versions of this scene** get **no** outcome line. With no outcome, the export
  already makes no train row from them (`noOutcome`), and their part in the data is the `choice` line's rejected
  side. Writing `rejected` would lock them out for good, because the first outcome per id wins: a draft passed
  over at one approval and chosen after a Reopen could then never become a train row.
- **One `choice` line**: the approved root version, and every replaced root version (draft or again) of the scene
  that has a recorded request.

**`training.json`** (scene folder, `withScene`, its own rev) keeps the request ids per version and per change, and
per approval:

```ts
approvals[approvalId]: {
  /** Copied from approving.record (which exists only when Recording was on): every replay writes the same lines,
   *  with the choice line's id and the time on every line. */
  choiceId: string; at: string
  /** The approved version, so the lines can be built even after a later approval replaced this one. */
  versionId: string
  /** 'off' = the switch was turned off before step 6 wrote the lines; final, like 'done' and 'failed'. */
  state: 'pending' | 'done' | 'off' | 'failed'
  tries: number
}
```

- **Write order at a job's end.** The version is listed first (S3), then the request line, then `training.json`. A
  crash between leaves a request line with no version link. It gets no outcome, and the export already drops such
  lines as `noOutcome`.
- **The decision, in the intent (step 1 of 12.4).** Main reads the switch (`NovelStore.recordingState(folder)`, a
  new reader: `'on' | 'off' | 'unavailable'`) just before the intent write. **Only when it is `'on'`** does it put
  `approving.record = { choiceId, at }` into that write. `'off'` and `'unavailable'` (the records are blocked, being
  deleted, or the project is closing) write no `record`: a missing `record` and "off" behave the same everywhere
  (no entry, no lines, nothing replayed), so "off" is not stored. There is no crash point between the intent and the
  decision: they are one atomic write.
- **The entry (write 1b of 12.4), right before the index marks the approval, only when `record` is set.**
  `training.json` gets `approvals[approvalId]` from `approving.record` and `approving.versionId`, with `state:
  'pending'`, `tries: 0`. It is skipped when an entry with that `choiceId` exists. Every write and replay row that
  marks an approval with a `record` approved does 1b first (12.4), so such an approval is never final without its
  entry **unless 1b failed**: a damaged `training.json` or a failed write never blocks the approval. Write 3.2 then
  finalizes it without the entry (and without `record`), the approval is never recorded, and the result carries
  "This approval was not recorded for training: <reason>." A crash before 3.2 tries 1b once more.
- A first approval with Recording on is format 2 while its intent is set (12.1), so 0.54.0 cannot replay it
  without the entry; its index is format 1 again after 3.2. A first approval with Recording off writes S3's exact
  format-1 intent and path. An intent without `record` (Recording off, or written by 0.54.0) gets no entry.
- **Step 6, after the approval is final.** For a `pending` entry, the lines are built (they depend only on the
  entry's `versionId`, the versions, the stored request ids, `choiceId` and `at`) and appended.
  Then:
  - all appended → `done`;
  - an append returned false → main asks `recordingState`: `'off'` → `off` (final: the author turned recording off
    before these lines were written, and nothing more is written for this approval, ever); otherwise (an I/O error,
    the project closing) → it stays `pending`, `tries` + 1, and is tried again by the next changing call on the
    scene. After 3 tries it becomes `failed`, with one warning: "Training data for this approval could not be saved."
- **Replay.** Only `pending` entries are ever replayed. An entry is replayed when the index names its approval: as
  `approved.id`, as `reopened.approval.id`, or in `earlier`. An entry for an id the index does not name belongs to
  an intent that was cleared, and is dropped (12.4, "Clearing an intent"). Repeating is safe: for an id, the first
  outcome wins and the last final wins (Stage 4's join), and the export takes a choice id once, so lines a crashed
  try already appended do no harm.
- **Before an approval is superseded, its recording is settled.** Reopen, Update continuity and Approve after
  Reopen, in their "settle the old record" phase (12.4), try every `pending` entry of the scene once. One that
  still fails becomes `failed` (with the warning) and is never tried again, so nothing waits on an approval that is
  no longer in force. An entry left `pending` by a crash after that phase is still named in `reopened` or
  `earlier`, so the next changing call tries it once by the same rule, and then it is `done`, `off` or `failed`.
- **Order inside one changing call:** first the leftover `approving` intent is settled (12.4 "Replay", which may
  finish an approval and write its entry), then `pending` recordings are tried (one try each, the supersede rule
  above when the call is Reopen, Update continuity or Approve after Reopen, otherwise the 3-try rule), then the
  old record's settle and the size check, then the call's own step 1. Recording never blocks the call: a failed
  try only counts.
- **Nothing is lost between the approval and step 6**: the entry exists before the index marks the approval, so a
  crash between them leaves a `pending` entry that the next changing call writes.
- **Lock order.** `NovelStore.record` is called only between steps, never inside `withScene` or any store step. It
  takes only the records file's own `serialized` lock, and 11.5 already lists `record` among the users of that lock
  that never take the project chain. So recording adds no lock path.
- A damaged `training.json` stops recording for that scene, with one warning, and blocks nothing; at write 1b that
  means the approval completes without an entry (12.4, "Recording never blocks an approval").
- Recording never fails a guided action: `NovelStore.record` returns false instead of throwing, and guided writing
  logs it once.

**A re-approval** (Reopen or Update continuity) writes a new `choice` and outcomes for the new line's requests.
Stage 4's join keeps the **first** outcome per request, so a draft accepted at the first approval stays accepted
in `train.jsonl` even when a later approval replaces it. The new `choice` still lists it as rejected, so the pairs
show the later preference. This is a limit of the existing format, accepted here (12.12).

#### The export (`novel:exportRecords`)

- **Train rows:** no change. Guided requests are ordinary prose requests (`draftScene`, `continue`, `rewrite`) with
  outcomes and finals, so `exportRequest` makes their rows.
- **Pairs: a new source, `guided`.** The approved version is chosen, and the versions it replaced are rejected.
  - Pass 1 also collects `choice` lines (by id, once).
  - Pass 2 keeps, for the requests those choices name, their messages, generated text, finish, plan and beat.
  - Then one pair per (chosen request, rejected request) that answer the same task: the same scene, the same beat
    index (`null` for whole), both `finish: 'stop'`, texts that differ, and both at least 20 characters.
- **Which requests count as the same task** (decision 3 in 12.12):
  - **strict (default):** the two requests' messages are exactly equal. That holds for a draft and a Write it again
    with an empty note, written while nothing they read changed, and for beat 1 of such versions. Later beats differ
    by the draft so far, and a note changes the prompt.
  - **from the same plan (an option, off by default):** the same `planId` and beat. The prompt in the pair is the
    chosen request's messages, so a rejected text written with another note is paired with a prompt it did not
    see.
- **Expected yield.** Under the strict rule, few pairs. Usually one or two per scene where the author pressed
  Write it again without a note, and none where they asked for changes. Most of guided writing's value lands in
  `train.jsonl` (approved and edited text) and in edit pairs. The option raises the yield at the cost of
  mismatched prompts.
- `RecordsExportOptions` gains `guidedPairs: 'strict' | 'samePlan'` (default `'strict'`), shown in the desktop's
  export dialog as "Pair versions written from the same plan, even with a different note". Pair rows get
  `meta.source: 'guided'`. The manifest counts guided pairs per action and their drop reasons (`guidedNoMatch`,
  `guidedCut`, `guidedSame`, `guidedShort`).
- An older app reading these records: `validateRecordLine` refuses the unknown type `choice` (counted as
  `badShape`) and drops the unknown field `guided`. Everything else exports as before.

### 12.9 Screens

#### Desktop

| Where | What S4 adds |
| --- | --- |
| `SceneHeader` | "Reopened" mark beside the step marks while reopened, with **Cancel reopen** |
| `ReviewStep` | **Check** (and **Check again**), the `CheckPanel` below the text; while reopened, the line "Reopened from the approval of <time>. Approve to save it again; continuity then runs again with Undo." |
| `CheckPanel` (new) | The findings (12.6) with **Open**, **Fix**, **Dismiss**; **Show dismissed**; "made for another version"; the job strip while it runs |
| `ContinuityPanel` | Groups: **This run** (new items), **Kept from the earlier approval** (live carried items, each with Undo / Edit), **Replaced** (folded; "Replaced by the new text"); a replacing item shows "Replaces: <the old value>" and its Undo says "Undo (back to the earlier value)"; **Earlier approvals** (folded, read-only: the list from `view.earlier`, each record read with `guided:supersededRecord` when unfolded) |
| The approved scene's actions | **Reopen** (asks nothing: it undoes nothing; the line under it says "Continuity runs again when you approve it again."); with Changed since approval: **Update continuity** (says "Uses the text in the scene file now as the approved text, and runs continuity again with Undo.") and **Open in the Editor** |
| `ChapterGuide` rows | "Reopened" step mark; the "Written before ... was approved again" line (12.2) |
| `StoryFinished` (new, in `ReadyToWrite.tsx`'s place when finished) | 12.7's view |
| `ExportBookDialog` (new) | **Author name** and **Language** (English by default, prefilled from the story settings and saved with them, 12.7), formats, the changed-scenes question, **Choose a folder…**, the result (file names, **Show in folder** with the chosen folder, which the window already knows), **Copy as Markdown** (`guided:bookText`) |
| Story settings (S1's setup form) | Two switches, a number and a choice: **Start the next scene by itself** (`autoQuestions`), **Skip the questions for every scene** (`skipQuestions`), **Questions per round** 1-8 (`questionsPerRound`), **Draft method**: Beat by beat / In one go (`draftMethod`); saved with the story's `rev` |
| `ProjectPanel` (Writing, existing) | The export option "Pair versions written from the same plan, even with a different note" (12.8) |

- **Two screens.** Every new call names the ids and hashes of 12.3. A `stale` answer reloads the view; typed text
  stays (11.7).
- **The export dialog's "shown".** It sends the `GuidedBookShown` of the preview it displays. A `stale` answer
  shows the fresh preview and asks again.

#### Phone

- `ReviewSection`: **Check**, the findings list (Open marks the paragraph, Fix opens Ask for changes with that
  paragraph selected and the suggestion in the note, Dismiss), **Cancel reopen** while reopened.
- `ContinuitySection`: the same groups as the desktop's panel; Earlier approvals as a read-only sheet.
- The scene sheet's approved state: **Reopen**; with Changed since approval: **Update continuity**.
- `StoryFinishedSection` (new): the word counts, **Author name** and **Language** (as the desktop dialog), **Share
  as Markdown**, **Share as text**, **Save on the computer** (lists the file names it wrote in the project's Exports
  folder), the changed-scenes question before each.
- Story settings sheet: the same four settings.
- The pure logic comes from the synced `guidedScene.ts` and `guided.ts`. The phone's `lib/guidedScene.ts` gains the
  view rules for the new buttons, `sceneJobTitle` gains `check` ("Checking the scene…").

#### Typed text

S3's rules apply to the new boxes: the Fix note box (a `DraftCore` keyed by the finding and the version) and the
settings form (S1's rules). A `stale` Reopen or Update continuity loses no typed text, because neither takes any.

### 12.10 Old and new versions together

| Phone | Computer | What happens |
| --- | --- | --- |
| 0.8.0 | 0.55.0 | Everything in this section |
| 0.8.0 | 0.54.0 (S3) | The new channels are refused ("That is not available from the phone."). `isGuidedRefusal` catches it, and the phone shows `GUIDED_PHONE_UPDATE_MESSAGE` in place of Reopen, Update continuity, Check, Story finished and the export. A settings patch with a new key is refused with `"skipQuestions" is not a guided story setting.`; S4 adds that sentence to `isGuidedRefusal`, so the settings sheet shows the update line, and the phone sends only S3 keys after the refusal. The view fields S4 adds (`dismissed`, `earlier`, `writtenBefore`, `reopened`, `check`) are missing in an S3 computer's answers, and the phone reads them as empty. The S3 loop keeps working |
| 0.7.0 (S3) | 0.55.0 | The phone never calls the new channels. A reopened scene shows as a normal Review (step `review`, 12.2) and can be approved; main does the re-approval. A check job's events show with an empty title in its job strip (its `sceneJobTitle` has no `check` case; nothing breaks). Carried and `stateEdit` items show their labels. The status `replaced` shows whatever the old phone shows for a status it does not know (the phone builder checks that it does not throw, and adds a 0.7.0-shaped test fixture). Any Undo or Edit the old phone offers that does not fit is refused by main with its sentence. Rounds with up to 8 questions show and submit (the phone lists them all, and main checks the count). It receives no S4 event it does not know |
| 0.6.0 or older | 0.55.0 | As in 11.8 |

**Desktop with desktop.** A 0.54.0 LLM Suite on a project that 0.55.0 wrote:
- Scenes that S4 reopened or approved again, or that hold an unfinished S4 intent (Update continuity or Approve
  after Reopen cut off by a crash), are format 2. 0.54.0 blocks them for writing with "This scene was saved
  by a newer RulZ LLM Suite." (12.1 says why). Its `nextScene` stops at such a scene.
- Every other scene works as before.
- `guided.json` keeps the new setup keys (S3's `cleanSetup` keeps unknown keys).
- Its records export counts `choice` lines as dropped.
- The `Exports` folder means nothing to it.

**Format checks.** `GUIDED_SCENE_FORMAT` is 2. A format above 2 blocks the scene for writing, as in 11.8.

### 12.11 Builders, files and tests

Four builders, and no two of them edit the same file. Paths are relative to `apps/rulz-llm-suite/` unless they start
with `apps/rulz-writer-android/`.

- **Engine:** one **Opus** builder for all of main, in two phases, as in S3. The orchestrator checks phase 1 (diff,
  tests, Codex review and a second provider's review) before phase 2 starts.
- **Export:** **Sonnet**. It owns the book assembly and the file writers, which touch no project data. It starts
  after phase 0, in parallel with engine phase 1.
- **Desktop:** Sonnet.
- **Phone:** Sonnet.

The orchestrator adds `fflate` (exact version, `devDependencies`) to `package.json` and installs it before phase 1.
It also keeps the versions (`package.json` of both apps), `ship.json` and the wiki.

#### Phase 0: the contract (engine builder, before anyone else starts)

| File | What |
| --- | --- |
| `src/shared/guidedScene.ts` (synced) | The types of 12.1 and 12.3 (`reopened`, `earlier`, `approving.kind` / `previous`, `GuidedCheck`, `stateEdit`, `replaced`, `carriedFrom`, `replaces`, `replacedFrom`, record `mode` / `previous`, `GuidedSupersededRecord`); `GUIDED_SCENE_FORMAT` 2 with `indexFormatFor(index)` / `recordFormatFor(record)` (format 2 for any S4 field, the S4 intent fields included, 12.1); `carryPlan` (the size check of 12.4 and 12.5); `snapshotName(oldId, newId)` and the pattern that tells published from provisional snapshots; `parseSceneIndex` and `parseContinuity` reading formats 1 and 2, `parseSupersededRecord`; the 12.2 rows in `sceneActions` / `checkSceneAction`; `GUIDED_SCENE_LIMITS.questions` 8; pure `carryItems`, `rerunStateFacts` (the copy of the facts the rerun's request lists), `matchRerunState`, `rerunChapterNeeded`, `settleNewApproval` (12.4's replay table, from what main read), `restoreReplaced` (the status a replaced item returns to), `writtenBefore`; the messages and labels of this section |
| `src/shared/guided.ts` (synced) | The channels and result types of 12.3 (the book types included); `skipQuestions`, `questionsPerRound`, `bookAuthor`, `bookLanguage` in `GuidedSetup`, `cleanSetup`, `checkSetupPatch`, `guidedSkipQuestions`, `guidedQuestionsPerRound`, `guidedBookAuthor`, `guidedBookLanguage`; `author` / `language` / `rev` in `GuidedBookRequest`; `isGuidedRefusal` also matching "is not a guided story setting" |
| `src/shared/novel.ts` | `RecordRequestLine.guided`, `RecordChoiceLine`, `RecordLine` union, `RecordsExportOptions.guidedPairs` |
| `src/shared/phone.ts` | The new channels in `PHONE_GUIDED_CHANNELS` |
| `tests/guided-scene.test.ts`, `tests/guided-contract.test.ts` (extend) | The pure functions above |

#### Engine phase 1: Reopen, Update continuity, the rerun, Check, settings (Opus)

| Files | What |
| --- | --- |
| `src/main/guided/scenes.ts` | Reopen, Cancel reopen, Update continuity, Approve after Reopen; the old-record settle before them; snapshot, rerun record and index writes; 12.4's replays; the unlisted-`.part` rule of approved scenes; `earlier` and `writtenBefore` in the view; Undo / Edit with `replaces` (the replaced item restored in the close write and in the settle); the record's approval while reopened |
| `src/main/guided/continuity.ts` | The rerun: carried items, the rerun facts copy, `matchRerunState`, `stateEdit` apply and replay, the chapter rule, `replaced` set in the apply write, `skipped` when an outside change blocks a replacement |
| `src/main/guided/sceneRuns.ts`, `src/shared/guidedScenePrompts.ts` | The check job; `qaTask(n)` / `QA_SCHEMA(n)` with `questionsPerRound`; the questions reply budget `1536 + 256 × max(0, n - 5)`; `skipQuestions` in Start this scene and in `then` (12.2's table); the answers check at 8 |
| `src/main/guided/store.ts` | Snapshot (provisional per intent, published by the index, removed on clear, at most 10 published; unnamed leftovers removed), the format rule on every index write, the Undo / Edit refusal while `approving` is set, main's copy of `checkSetupPatch` with the new keys |
| `src/main/guided/ipc.ts`, `src/main/phone/registry.ts` | Phase 1 channels, routing, folder sets |
| `src/main/guided/scenes.ts`, `src/main/guided/trainingEntries.ts` (new) | **The recording parts that sit inside the approval write sequence** (12.4, 12.8), built and crash-tested with it: `approving.record` in every approval's intent write (only when Recording is on) and its format rule; write 1b (the `training.json` approval entry, before every write or replay row that marks an approval with a `record` approved, S3's rows included); the `training.json` approval-entry read / write, the drop on "Clearing an intent", and the settle of `pending` entries before a supersede (one try, then `failed`) and in the order of 12.8. Step 6 after an approval and every try call one interface, `GuidedRecorder.writeApproval(entry)` (returns `'done' \| 'off' \| 'retry'`; phase 1 applies the result to the entry). Phase 1 ships a recorder that is **not enabled** (`enabled: false`): `scenes.ts` then treats Recording as off for guided approvals, so no `record` is written and no entry exists. Phase 1's tests use a fake enabled recorder |
| `src/main/novel/store.ts` | `NovelStore.recordingState(folder)` (`'on' \| 'off' \| 'unavailable'`, the same tests as `recordsLive`) |

#### Engine phase 2: recording, book channels (Opus)

Phase 2 changes **nothing in `scenes.ts`' approval sequence**: it plugs into the recorder interface and the job ends.

| Files | What |
| --- | --- |
| `src/main/guided/training.ts` (new), `sceneRuns.ts` | Request lines at job end (window jobs only) and their `training.json` request ids, outcomes at `decideChange`, the enabled `GuidedRecorder`: step 6 of an approval (outcomes, finals, `choice`) built from an entry, its replay, the 3-try rule and the `off` / `failed` ends |
| `src/main/novel/records.ts`, `src/main/novel/store.ts` | `validateRecordLine` for `guided` and `choice`; `exportRecords`: the guided pairs (12.8), the option, the manifest counts |
| `src/main/guided/ipc.ts`, `src/main/phone/registry.ts` | `guided:book`, `guided:exportBook` (the phone's `to.kind` check), `guided:bookText`, on the `serial` queue; the author and language save before building (12.7); calls the export builder's functions |

#### Export builder (Sonnet)

| Files | What |
| --- | --- |
| `src/shared/guidedBook.ts` (new, not synced) | `buildBook`, `bookBlocks` and the inline subset (12.7), the Markdown and text writers, the Word and EPUB XML writers, the identifier, `xmlText` (escape and drop illegal characters, counted) |
| `src/main/guided/bookFiles.ts` (new) | Zipping with fflate (order, stored `mimetype`), the folder rules, names with a shared suffix, the no-replace publish (`'wx'` tmp, `fs.link`, the `'wx'` fallback), owned-file rollback by `dev` / `ino` / sha256, the leftover-tmp warning (no deletion); plain functions taking paths main already checked, no Electron |
| `tests/guided-book.test.ts`, `tests/guided-book-files.test.ts`, `tests/helpers/xmlWellFormed.ts` (new) | Below |

#### Desktop builder (Sonnet)

| Files | What |
| --- | --- |
| `src/renderer/src/stores/guidedScene.ts`, `src/renderer/src/lib/guidedSceneView.ts` | The new actions and view rules, the check findings state, the Fix note `DraftCore` |
| `src/renderer/src/components/writing/guided/` | `SceneHeader`, `ReviewStep`, `ContinuityPanel`, `ChapterGuide` (and its row), `ReadyToWrite`; new `CheckPanel`, `StoryFinished`, `ExportBookDialog`; S1's setup form (the four settings) |
| `src/renderer/src/components/writing/ProjectPanel.tsx`, `src/renderer/src/stores/novel.ts` | The guided pairs option of the records export |
| The off-screen app run with a fake model | **Required** (below) |

#### Phone builder (Sonnet)

| Files | What |
| --- | --- |
| `apps/rulz-writer-android/src/stores/guidedScene.ts`, `src/lib/guidedScene.ts`, `src/stores/guided.ts` | New actions, view rules, `sceneJobTitle` `check`, the update-line handling of 12.10 |
| `apps/rulz-writer-android/src/components/guided/` | `ReviewSection`, `ContinuitySection`, `SceneSheet`, `ReadyToWrite`; new `CheckList`, `StoryFinishedSection`, the settings sheet |
| The synced `src/shared` copies | Only by running `sync-shared.mjs` |

Every build is reviewed by Codex. A second reviewer from another provider takes the engine's phase 1 and phase 2
diffs (core data: continuity, facts, records).

#### Tests

Crash tests stop the work at the named point with a fake store or a thrown error, then build a fresh store on the
same folder and read the scene (as in 11.9).

| Who | Test file | Cases |
| --- | --- | --- |
| Contract | `tests/guided-scene.test.ts` (extend) | Every new 12.2 row allowed, everything else refused (a reopened scene: Retry / Stop continuity refused, Undo allowed on its record); `indexFormatFor` (format 1 unless `reopened`, `earlier`, `approving.kind`, `approving.previous` or `approving.record`; an index with only an S4 intent is 2, a first approval's intent with `record` included, and a first approval's intent without `record` is 1; a cleared intent with nothing else back to 1; Cancel reopen with no `earlier` back to 1); `carryPlan` (live size and count, the refusal threshold, replaced items trimmed and never counted toward the refusal); `snapshotName` and the published / provisional rule; both parsers on format 1, 2 and 3; `carryItems` (`saved`, `edited` and `replaced` carried, the rest not; ids, `replaces` and `replacedFrom` kept; the chain trimmed oldest-replaced-first past 2.5 MB, never a live item); `rerunStateFacts`; `matchRerunState` for every row of 12.5's table (same value, other value, unmentioned, end matched, several of one key); `rerunChapterNeeded`; `settleNewApproval` for every row of 12.4's table, the update kind's "hash is `baseHash`" row in particular; `restoreReplaced`; `writtenBefore`; `checkSetupPatch` / `cleanSetup` with the new keys (refused values, missing keys kept missing; `bookAuthor` trimmed, empty saved as null, over 200 characters or with a line break refused; `bookLanguage` `en`, `de`, `pt-BR`, `zh-Hant-TW` accepted, `english`, `e`, `en_US`, `en-a-b`, a tag with four subtags refused; missing reads as `en`) |
| Contract | `tests/guided-contract.test.ts` (extend) | Channels in `PHONE_GUIDED_CHANNELS` and the folder sets; `isGuidedRefusal` on the settings sentence |
| Engine 1 | `tests/guided-reopen.test.ts` (new) | Reopen unchanged and changed (file imported as a version, nothing lost); refused while continuity runs, with a stale approval id or file hash; open ops settled first; Cancel reopen; Approve after Reopen and Update continuity end to end; **a crash on both sides of every write** of 12.4 (staging, index, rename; intent, manuscript, snapshot, record, index), each settled as the tables say; Update continuity's interrupted intent is **not** cancelled by S3's `baseHash` row; the file changed again before 3.2 (the update is cleared, the version kept); a damaged old record (moved aside, the note, nothing carried); journal refusal; two screens (the second is `stale`, nothing lost); a 0.54.0-shaped reader sees format 2 and blocks only that scene; **a 0.54.0-shaped reader (S3's `parseSceneIndex` and Approve replay, run on the files) at every Update continuity and Approve-after-Reopen crash point** (after the intent write, after 3.0, after 3.1, after 1b), and the same for a **first approval with Recording on** after its intent write and after the manuscript write (before 1b), sees format 2 and blocks the scene, so S3's replay never runs on an S4 intent; **stale snapshot**: Update writes the snapshot and crashes, the file changes, the replay clears the intent (the provisional snapshot removed), the author undoes and edits items of the old record, a second Update copies the record as it is now (its own file name), and its carried items, Undo history and `supersededBy` match the second intent, never the first; the same with a provisional snapshot left by a crash between its removal and the index write (removed by the next call, never read); Undo and Edit refused while `approving` is set; **size refusal**: repeated reruns that each add distinct live entries and facts until `carryPlan` is over 2.5 MB or 600 items, then Approve after Reopen and Update continuity are refused with `conflict` cause `size` and the sentence, nothing written (index, record, snapshots and `training.json` byte-identical to their state after the settle step, which runs first), and after the author undoes items the next approval goes through |
| Engine 1 | `tests/guided-continuity-rerun.test.ts` (new) | A published snapshot is never rewritten; **against the real `NovelStore` (no fake)**: the `stateEdit` apply op is `{ op: 'edit', factId, changes: { value, about }, expect }` with no `id` in `expect` or `changes`, it applies, and a fact changed meanwhile is rejected (`rejected` non-empty → `skipped`); a `stateEdit` whose new value equals another recorded fact of that key is rejected by the store's repeat rule and becomes `skipped` with the store's sentence, the carried item still live; its Undo and Edit ops have the same shape and are rejected when the fact is no longer `after`; carried items with Undo and Edit; a new summary replaces a carried one and its Undo restores the earlier value and revives the carried item; `stateEdit` in place (same fact id), its Undo back to the earlier value; an outside change to a fact or summary is kept (`skipped`), never overwritten; an author's guided Edit is the recorded value and is replaced with Undo back to it; unmentioned facts kept; entries never removed by the rerun; a carried entry's Undo by the entry proof; the request lists the facts as if the earlier run had not happened (no "already recorded" lines for carried facts); chapter summary rewritten for a middle scene of a finished chapter; a third approval (Undo chain by value, run 1's item not revived); a full record rerun stays under the size guard; crash at every rerun point including the apply write that sets `replaced`; Undo of a replacing item crashing on both sides of its three writes |
| Engine 1 | `tests/guided-training-entries.test.ts` (new; a fake enabled `GuidedRecorder`) | **Recording off: a first approval writes no `record`**, its intent and every write byte-identical to S3's at format 1, S3's crash rows unchanged, no `training.json` entry; Recording off, the switch turned on, a replay and later approvals never record that approval; **Recording on**: `record` in the intent write, the index format 2 until 3.2 and format 1 after; **a first approval crashing before 1b** (after the intent, after the manuscript write, after 3.1): S4's replay does 1b before 3.2, and a 0.54.0-shaped reader blocks the scene instead of marking it approved; an intent without `record` (0.54.0-written) is finished by S3's rows with no entry; **a crash between the index marking the approval and step 6**: the `pending` entry is handed to the recorder by the next call; **a pending entry and a supersede**: the fake returns `retry`, then Reopen (and separately Update continuity and Approve after Reopen) tries it once before its own step 1 and marks it `failed`; a crash after that phase leaves the entry named in `reopened` / `earlier`, tried once by the next call; the order intent settle → pending recordings → old record → size check → step 1 in one call; an entry of a cleared intent is dropped; **1b cannot write** (a damaged `training.json`, and a failing write, each with a crash before and after 1b): without a crash the approval completes, the index has no `approving` and no `record`, no entry exists, nothing is ever replayed, and the result carries "This approval was not recorded for training: <reason>."; a crash before 3.2 (before or after 1b) tries 1b once more on the replay, as 12.4 says: a damaged `training.json` still gives no entry, a write that now works writes the entry once, and either way the approval completes; **the not-enabled recorder** (the phase 1 shipping state): no `record`, no entry, every scene at S3's format 1 path |
| Engine 1 | `tests/guided-check.test.ts` (new) | Check on the version text (not the file); stored with its version and hash; dismissed keys from `checks.json` hidden; "made for another version"; Stop / bad reply / refusal store nothing; Fix sends a part change with the suggestion as note |
| Engine 1 | `tests/guided-scene-runs.test.ts` (extend) | `questionsPerRound` 1 and 8 (schema, budget, answers check); `skipQuestions` × `autoQuestions` (12.2's table), the plan `then` after a rerun and in a finished story (none) |
| Engine 2 | `tests/guided-training.test.ts` (new) | Nothing recorded with the switch off; nothing for phone-owned jobs; outcomes written when the phone approves; whole and beat requests; part changes and their outcome at `decideChange`; the approved line (edits, changes, parts) accepted with finals, the other drafts given no outcome (a draft passed over, then chosen after a Reopen, becomes a train row); `choice` lines; with the real recorder: replay of an approval left `pending` (no duplicate rows at export); the lines of an entry use its stored `versionId`, not a later approval's; **switch turned off after 1b, before step 6**: `writeApproval` returns `off` and the entry ends `off`, never written later even with the switch on again; **a retryable failure** (`record` false while `recordingState` is `on`): `retry`, stays `pending`, `failed` after 3 tries with one warning; replayed lines are byte-identical (same `choiceId` and `at`); a damaged `training.json` blocks nothing; **phase 2 leaves `scenes.ts` untouched** (the approval sequence tests of Engine 1 pass unchanged with the real recorder plugged in) |
| Engine 2 | `tests/novel-records.test.ts`, `tests/novel-records-store.test.ts` (extend) | `choice` and `guided` validated; guided pairs strict and same-plan; drop reasons; an S3-era records folder exports exactly as before |
| Engine 2 | `tests/guided-scene-ipc.test.ts` (extend) | Phone routing of every new channel; `exportBook` with `to.kind: 'folder'` refused from a phone; compare-and-set of 12.3 per call; book `stale` and `notReady`; author and language saved into the setup before the build (skipped when unchanged; a stale `rev` returns `reason: 'settings'` with the story now and exports nothing; a wrong value returns `reason: 'settings'` with the setup sentence; a request missing any of the three fields is refused); after a save the result carries `saved` (the new story and rev) and one `guided:changed` kind `story` is sent, on success, on `stale` / `notReady`, and when the file writing fails after the save, for `exportBook` and `bookText` alike; no save, no event and `saved: null` |
| Export | `tests/guided-book.test.ts` (new) | `buildBook`: headings, blank chapters, scene breaks, which text per source and choice; `bookBlocks` and the inline subset row by row (unmatched markers, escapes, `_` inside words); illegal characters removed and counted; the four writers on a fixture book, compared with expected files, with and without an author and with language `de` (Markdown and text "by" line only when set; no language in Markdown); an author name with `&`, `<` and quotes escaped in every XML part; the identifier is stable and holds no path |
| Export | `tests/guided-book-files.test.ts` (new) | **EPUB bytes:** the first local header is `mimetype` (name length 8, extra length 0, method 0) and its data is exactly `application/epub+zip`; the entry order is as 12.7 lists; every XML part (EPUB and Word) is well-formed by the test helper and has the required elements (`rootfile`, `dc:identifier` / `dc:title` / `dc:language`, `dcterms:modified`, `properties="nav"`, the spine); `dc:language` / `xml:lang` / `lang` / `w:lang` carry the chosen language; `dc:creator` in `content.opf` and `docProps/core.xml` exactly when an author is set, and no last-modified-by ever; folder rules (inside `.rulz` / `manuscript` / `bible` / the project root refused, `Exports` allowed, outside allowed); names with a shared suffix and nothing overwritten; **a name taken at the boundary**: a test hook creates the final name (as an outside program) between the tmp write and the publish, so the publish gets `EEXIST`, the outside file is byte-identical afterwards, and the set moves to the next suffix; the same with the `'wx'` fallback (link forced to fail with `ENOTSUP`); **rollback ownership**: a failure halfway removes only this export's files, and a file an outside program put in place of one of them (other `ino`, or the same `ino` with other bytes, as FAT can give) is not removed; leftover `.~<slug>.<hex8>.tmp` files, old and new, are never deleted and are listed in one warning, a non-matching name not listed; `onExternalChange` ignores `Exports/` |
| Desktop | `tests/renderer-guided-scene.test.ts` (extend) | Button states of the new actions; check list filtering and "another version"; continuity groups; the export dialog's ask; the author and language fields prefilled from the setup, English by default, "Other…" with a typed tag, the setup sentence shown on a refused value; typed Fix note kept on `stale` |
| Desktop | **Off-screen app run with a fake model** (required), on the **built** app (`electron-vite build` output, not the dev server) | Clicked through: Check, Open, Fix, Dismiss; Approve; Reopen (unchanged, and after an Editor edit); Cancel reopen; Approve again with continuity rerun, Undo of a replacing summary and of a `stateEdit`; an Editor edit, Update continuity; settings (skip questions, questions per round, draft method); **the S3 gaps**: a draft with the `whole` draft method, **Write it again**, and **Retry** after a job the fake model makes fail; Story finished; **export of all four formats from the built app** into a temp folder (this proves fflate is bundled), with an author name and a language other than `en`; the EPUB unzipped and checked by the test helper; then, **when the tool exists on the PC**, `epubcheck` on the EPUB (must report no errors) and LibreOffice headless (`soffice --headless --convert-to pdf`) on the `.docx` (must convert without error). A tool that is not there is reported as "not opened in a real reader", never as passed |
| Phone | `apps/rulz-writer-android/tests/guided-scene.test.ts` (extend) | The new view rules; the update line against a 0.54.0 refusal (channels and the settings sentence); share over and under 300,000 characters; Save on the computer result; author and language sent with both |

**Manual, owed (not in CI):**
- open the `.docx` in Word;
- `epubcheck` and LibreOffice, only where the off-screen run reported "not opened in a real reader";
- open the `.epub` in one phone reader.

The orchestrator does them once before the merge, or lists them as owed in the release notes.

#### The cut line: recording to 0.56.0

**If the phase 1 reviews find real bugs in the approval path** (the intent, snapshot, record and index writes, the
replays, the supersede settle), phase 2's recording part moves to 0.56.0, and S4 ships with the phase 1 recorder
not enabled. That cut is clean by construction:
- with the recorder not enabled, no approval writes `record`, so no `training.json` entry exists and first
  approvals take S3's exact format-1 path;
- "no `record` = no entry = nothing recorded" is a rule phase 1 already builds and tests, so 0.56.0 only enables
  the recorder and adds its own code; it changes no approval write and needs no migration (approvals made by 0.55.0
  are simply not recorded, as with Recording off).

What moves with the cut: request lines at job end, outcomes at `decideChange`, step 6, the guided pairs and the
export option. The book channels stay in S4.

**The cut was taken (2026-12-11).** The fourth review of the phase 1 approval path still found real bugs (the
reconcile's read errors, a queued replay after a supersede, the reconcile's read and write in separate steps, fact
items compared on every field), so recording moved to 0.56.0. S4 (0.55.0) ships:
- phase 1 as built, with its recorder **not enabled**: the intent's `record`, write 1b, the settle of `pending`
  entries and their tests stay in the code, and no approval writes a `record` or a `training.json` entry;
- phase 2's book part only: `guided:book` (with the per-scene `journal` flag, 12.3), `guided:exportBook` and
  `guided:bookText` in `src/main/guided/book.ts`, routed in `ipc.ts` and `phone/registry.ts`, and the test that
  `onExternalChange` ignores `Exports/` (`tests/guided-book-ipc.test.ts`).

Not in S4 (built in 0.56.0, 12.13): `src/main/guided/training.ts`, request lines, outcomes, step 6 and the enabled recorder,
`choice` lines, and the guided pairs in `records.ts` / `store.ts` (`tests/guided-training.test.ts` and the
`novel-records` extensions go with them).

#### If S4 has to shrink (S4.1)

Order of removal:

1. Recording's guided pairs (`choice` lines and the export source). Request, outcome and final lines stay.
2. The phone's Save on the computer (Share stays).
3. The "Written before ... was approved again" line.

Reopen, Update continuity, the rerun with Undo, the snapshot, every replay, Check, and the four export formats
never move.

### 12.12 Risks, what is owed, and decisions

**Risks**

- **The rerun is the riskiest part.** It changes facts and summaries that later scenes were planned on.
  - Facts are edited in place only when the model contradicts them; everything else is kept.
  - Every change has Undo back to the recorded value.
  - Outside changes are never overwritten.
  - The tests in 12.11 cover each match row and every crash point.
- **Model variance.** A rerun on almost the same text can still propose different wordings for the same fact
  ("at the lighthouse" vs "in the lighthouse"). Values are compared after trimming and folding case only, so such a
  pair becomes a `stateEdit` with Undo. That is noisy, not harmful.
- **A damaged earlier record** cannot be carried. Its items stay in the story without Undo from the new record, and
  the rerun may add a fact beside one the earlier run added (the note says so).
- **An older desktop** blocks scenes that S4 reopened or approved again, or left with an unfinished S4 intent
  (format 2). This is on purpose (12.1). Its `nextScene` stops there.
- **A long-lived scene can reach the size refusal** after many reruns that each add new entries and facts (12.5).
  The author then has to Undo items before approving again; nothing is dropped for them.
- **Export leftovers after a crash** are possible by design: clearly named files of a partial set (complete on the
  hard-link path, possibly partial on the `'wx'` fallback used where links fail), and tmp files that later exports
  list in a warning but never delete (12.7). A rollback can, in a millisecond race, remove a file another program
  put in place of this export's own (12.7, "Rollback").
- **Training data from re-approvals.** The first outcome per request wins in the existing join, so an earlier
  acceptance stays in `train.jsonl` after a re-approval replaces it (12.8).
- **Guided pairs are few** under the strict rule (12.8).
- **Share size on the phone.** Books over 300,000 characters cannot be shared from the phone; Save on the computer
  covers them.
- **Word and EPUB checked by tests, not by the real readers in CI.** The manual checks are owed (12.11).
- **The versions cap.** A scene with 100 versions cannot be reopened after an Editor edit or updated (each needs a
  version `file`); the S3 sentence says how to go on.

**Owed (not in S4)**

- Recording of guided work for training data (12.8): moved to 0.56.0 by the cut line (12.11), and built there
  (12.13).

- The real-model run (the owner skipped it again): S3's and S4's prompts, the rerun on a real model, `beatText`'s
  lines, the swap cost.
- A real phone over Tailscale for S3's and S4's screens.
- The manual Word / LibreOffice / epubcheck / phone-reader checks, unless the orchestrator runs them before the
  merge.

**Decisions taken in this design** (1, 2, 3 and 6 confirmed by the owner, 2026-12-10; the rest for the owner or the
orchestrator to check)

1. "Skip Q&A for every scene" is a new key `skipQuestions`. S3's `autoQuestions` keeps its meaning, "start the next
   scene by itself", which is the brief's other switch. Owner: two switches, as designed.
2. A rerun keeps facts the new reply does not mention; it replaces only facts it contradicts, in place. Owner: kept,
   as designed.
3. Guided pairs use the strict rule (identical prompts) by default. Pairing within the same plan is an export option.
   Owner: as designed.
4. Outcomes are recorded whichever screen approves. Requests started on the phone are never recorded. Whether an
   approval is recorded is decided once, in its intent write; only "on" is stored (`approving.record`), so a first
   approval with Recording off stays on S3's exact format-1 path (12.8).
5. Scene titles are not printed in the book; chapters are "Chapter N: <title>".
6. The export dialog has an author name (optional) and a language (English by default), saved in the story settings
   and written into the Word and EPUB metadata and the Markdown and text title block (the language only where the
   format has a place for it). Owner: as asked.
7. Reopen goes to step `review` with a `reopened` field, not a new step, so 0.7.0 phones keep working.
8. Fix is a part change, not a new `'fix'` kind.
9. The earlier record becomes a snapshot named by the old and the new approval. It is provisional until the new
   approval is marked, removed if that intent is cleared, then never rewritten. Its live and replaced items are
   carried into the new record with the same ids and their Undo, so Undo can walk back through every earlier value;
   at most 10 snapshots per scene. A rerun skips (never overwrites) a summary changed outside guided writing since
   its carried item. A rerun whose live items would pass 2.5 MB or 600 items is refused before anything is written.
10. Format 2 is written into any scene that holds an S4 field (reopened, earlier approvals, or an unfinished S4
    intent), in the same write that adds it.
11. Check is the existing Writing check on the version text; Dismiss shares `.rulz/checks.json` with the Editor.
12. Export: fflate plus hand-built XML; any folder outside the project, or `<project>/Exports`; never overwrite,
    guaranteed by an exclusive-create publish (hard link, or `'wx'` where links are not supported), with rollback
    only of files this export owns and no restart recovery; changed scenes are asked once per export (approved text
    by default).
13. The phone shares Markdown or text (up to 300,000 characters) and can save all four formats into
    `<project>/Exports` on the computer.
14. Questions per round: 1 to 8, default 5.
15. Reopen asks nothing (it undoes nothing); Cancel reopen exists.
16. One Opus engine builder in two phases, plus a Sonnet export builder. Phase 1 builds every recording part that
    sits inside the approval write sequence (`record`, write 1b, the entries, the supersede settle) behind a recorder
    interface; phase 2 adds the recorder and touches no approval write.
17. **The cut line**: if the phase 1 reviews find real approval-path bugs, recording (phase 2's part) moves to
    0.56.0 and S4 ships with the recorder not enabled. No `record` = no entry keeps that cut clean (12.11).
    **Taken on 2026-12-11** after the fourth review of phase 1 (12.11, "The cut line"): S4 ships the book channels
    and no recording; decisions 3 and 4 (guided pairs, outcomes) apply from 0.56.0.

**Questions only the owner can answer**

None open. The four questions of the first draft were answered on 2026-12-10 (decisions 1, 2, 3 and 6 above).

### 12.13 0.56.0 additions: recording switched on

0.56.0 enables the recorder that 12.11's cut line held back. What is built, and the decisions taken while building
it. Where this section and 12.8 differ, this section is what the code does.

**Files**

- `src/main/guided/training.ts` (new): the request ids in `training.json`, the pure builders (`locateFinal`,
  `placeParts`, `approvedLine`, `approvalLines`) and `GuidedTraining`, the enabled `GuidedRecorder`. One instance per
  app run, built by the guided handlers when `src/main/index.ts` passes `recordLines` (NovelStore.record and the app
  version). A test recorder that is not enabled turns the request lines and outcomes off too.
- `sceneRuns.ts`: a job remembers, when it starts, whether its request came from the computer's window
  (`currentOrigin()` in `novel/store.ts`). A draft collects what each prose request sent (messages, sampling,
  adapters, seed) and its own text; a selected-part change collects its one request.
- `scenes.ts`: `decideChange` links a selected-part change's outcome in its own step and appends the outcome line
  after it. A whole-scene change is not recorded (its reply is a list of edits, not prose).
- `records.ts` / `store.ts`: the `guided` field and the `choice` line are validated; the export builds guided pairs
  (`GuidedPairs`) after the other rows. The manifest gains `guided: { choices, pairs: { <action>: n } }` and
  `options.guidedPairs`; guided drops are counted in `dropped`.
- `ProjectPanel.tsx`: the export dialog's second check box, "Pair versions written from the same plan, even with a
  different note" (`guidedPairs: 'samePlan'`; unchecked = `'strict'`).

**`training.json` requests** (format stays 1; unknown keys kept). Next to `approvals`, a map `requests` from record
id to `{ versionId, changeId, beat, region, state, outcome?, outcomeState? }`. `state` is `pending` (allocated, line
not yet confirmed), `written` (NovelStore.record took it) or `lost` (it refused: Recording off, I/O; the request counts
as never recorded). A draft request names its version and beat (0-based; null for a whole draft); a part change names
its change, then, once decided, the version it became and its outcome.

**Write order** (this corrects 12.8, which had the request lines appended before the version is listed). At a draft's
end, in the step that lists the version: the index (and the rename of the version file) first, then the request ids
into `training.json` as `pending`. A crash between leaves a version with no ids: never recorded. After the step,
while the job is still live (an Approve of the scene is refused busy meanwhile), the request lines are appended, then
one step marks each id `written` or `lost`. A part change allocates its id in the step that stores the change, and
appends after it in the same way. Recording never fails a job: every recording read and write is caught, and the
version is listed whatever happens to its ids. Nothing is allocated when the recorder is not enabled, the job came
from a phone, or Recording is not `on` at the job's end.

**A stopped or cut draft** records the requests that returned prose, each with its finish (`stopped`, `length`,
`error`). Regions are measured against the text actually kept in the version; a part that cannot be found exactly
(a stopped draft's text taken from the stream, a cut) gets region null, so its final is `outside`.

**A. No incomplete line sets.** The ids are allocated in the same step that lists the version (or stores the change).
`writeApproval` tells "never recorded" (no ids, or `lost`) from "allocated but not confirmed" (`pending`): when a
request on the approved line is `pending`, it returns `retry`, never `done`, and the entry's three tries (12.8) end it
`failed` if the ids are never confirmed. A rejected version whose ids are still `pending` is left out of the choice
line (the approval does not wait for it). The export tolerates an outcome or a choice that names a request it does
not have, and counts it (`noRequest`, `guidedNoChosen`, `guidedNoRejected`).

**B. The newest choice per scene wins in the export**: by `at`, ties broken by line order (the later line). Older
choices of the scene are counted as `guidedSuperseded` and make no pairs. The same root approved twice makes one set
of pairs; a choice id read twice counts once.

**C. Orphans.** Guided requests are joined to a choice by scene id and version id together (never a version id
alone); change requests (`changeId` set) are never a side of a pair. When the chosen root has no request, or only
requests with no outcome line, the choice makes no pairs and is counted as `guidedNoChosen`.

**D. A version taken from the file has no parent.** Update continuity, and Reopen after an Editor edit, list the
file's text as a version `file` with `parent: null`. The approved line walks parents back to the root; at a `file`
version with no parent it continues on the version of the approval this one replaced (`earlier[].supersededBy`
equal to the approval being walked), when the `file` version is not older than that earlier approval. The choice
then names the walked root (the original draft), and the finals are measured against the new approved text. Built
in the recorder's line walk (`approvedLine`); no index field was added.

**E. Outcomes are recorded whichever screen approves**; requests started on a phone are never recorded (the job
records its origin when it starts).

**Finals.** Stage 4's rule is kept as it is: a final is found only when the text before and after the request's region
is unchanged in the approved text. In a beat-by-beat draft an edit of one beat therefore makes the finals of the
beats before and after it `outside`, not just its own; the edited beat's final is its new text. This is conservative
(no wrong finals, fewer finals) and can be widened later. No training row is lost by it: an accepted request whose final is `outside` (text null) is exported with its generated text, as in Stage 4 (`meta.final: false`).

**After the reviews** (2026-12-11):

- `writeApproval` answers `wait` (not `retry`) when a request on the line is unconfirmed while a job of the scene is
  live. `wait` spends no try (`applyRecordTry`); on a supersede try it fails like `retry`.
- `decideChange` links a part change's request to the version it became whatever the Recording switch says
  (`training.json` is not the records file). Only the outcome line depends on Recording: off at decide time, or
  turned off before the append (an explicit `off` only), it is `lost`; `unavailable`, or any other failed append,
  leaves it unconfirmed, and the next approval of
  a line holding it writes it again. A rejected change's unconfirmed outcome is not written again (it is on no line).
- A mark step (written / lost) that fails is tried up to three times, so a line that was appended is not later swept.
- A job keeps no prompts once it ends (`sent` is cleared after its lines are appended, and at its end).
- A changing call whose leftover intent is settled in the recording pass sends `guided:sceneChanged` even when its own
  step then writes nothing. So do Reopen, Update continuity and Approve after Reopen when their old-record settle
  finishes an intent and the call is then refused.
- Known gap: `decideChange` writes the index (and renames the version) before it links the request, in one step. A
  crash between leaves the change's request with no version, so it is never on an approved line (its request line
  stays without outcome: `noOutcome` in the export). No cheap link exists afterwards (the change file is gone).

**The choice line** is written for every recorded approval (with an entry), even when the chosen root has no request;
its rejected list holds the `draft` and `again` versions of the scene made before the approval, not on its line,
with a confirmed request.

**Tests.** `tests/guided-training.test.ts` (end to end on the real stores, and the pure builders),
`tests/novel-records.test.ts` (the new lines, a frozen 0.55.0 copy of `records.ts` in `tests/fixtures` reading them:
a choice line is `badShape`, a guided request loses its `guided` field and exports as before, and `GuidedPairs`),
and the S4 suites run once per recorder mode (`vitest.config.ts` projects `recorder-enabled`, `-slow`, `-retry`,
`-off`, `-throwing`; the `unit` project runs them with the recorder disabled, as in 0.55.0). A plain `vitest run`
(`npm test`, CI) runs `unit` and `recorder-enabled` only; `npm run test:recorders` runs every recorder project and
is run before shipping. Two kill-rule tests
skip `writeTraining` when they count an action's writes: a pending recording's try is written before the action's
own step and its failure is caught.

**The sweep of pending ids** (decided 2026-12-11). A crash between the request append and its confirm would leave
ids `pending` for good, and every approval of that line would end `failed`. So `writeApproval`, in its read step,
turns every `pending` request id of the scene into `lost` when no job of the scene is live in this app run (the scene
jobs' registry, `sceneRuns.live`). The job that allocated ids appends and confirms them before it ends, so a pending
id with no live job belongs to a dead job (a crash, or an earlier app run). A live job's ids are never swept: the
approval then retries as above. Swept requests count as never recorded (no outcome, no final, not in the choice's
rejected list).

## 13. 0.58.0: scene ranges per chapter

Scenes per chapter is a range (for example 3 to 6) instead of one number, for the story and, if the author wants,
for each chapter. The model picks the number of scenes within the range that suits the chapter. A story that never
set a range behaves exactly as before: a stored `scenesPerChapter: n` is the range n to n, and the length presets
are exact (short 2-2, novella 3-3, novel 2-2).

### 13.1 Data

- **guided.json** (`setup`, format stays 1). New optional key `sceneRange: { min, max }`, stored **only when
  min < max**; then `scenesPerChapter` holds its min, which is what an older reader uses. An exact count is stored in
  `scenesPerChapter` alone. `cleanSetup` follows the S3 rule: missing stays missing; a value that is not two whole
  numbers 1-12 with min < max reads as `null` (no range).
- **Reading the story's range** (`storySize(setup).sceneRange`, `storedSceneRange(setup)`): a valid `sceneRange`
  wins; else a valid `scenesPerChapter` n gives n-n; else the length's exact preset. `storySize().scenesPerChapter`
  stays and is the range's min.
- **plan.json**, top-level optional `chapterScenes: Record<chapterId, { min, max }>` (min <= max, whole numbers 1-12;
  min = max means exactly n). A chapter without an entry uses the story's range. Invalid entries read as absent; the
  key is left out when no entry is left. `prunePlan` leaves out the entries of chapters no longer in the outline (in
  memory for `guided:get`, and written with the next plan write; there is no deletion hook).
- **Scene list proposals** gain `range: { min, max }`, the range they were planned with (min = max for an exact
  count), so Try again repeats it. A proposal from before 0.58.0 has none; Try again then sends the list's length as
  `count`, as before.

### 13.2 Setup patch rules

`checkSetupPatch` (shared, also main's) accepts the new key `sceneRange: { min, max } | null` (min <= max). A client
that saw `sceneRanges` in `guided:get` sends only `sceneRange` (`null` = the length's default); an older client sends
only `scenesPerChapter`. A patch with both is refused: "Scenes per chapter can be set as one number or as a range, not
both." A bad pair is refused with "Scenes per chapter must be whole numbers from 1 to 12, the first no larger than the
second." (the single number keeps its own sentence). Any patch that touches either key rewrites both
(`applySetupPatch`, used by `guided:start`, `guided:setSetup` and the overview's `guided:saveDoc`):

| Patch | `scenesPerChapter` | `sceneRange` |
| --- | --- | --- |
| `sceneRange` min < max | min | `{ min, max }` |
| `sceneRange` min = max = n | n | removed |
| `scenesPerChapter` n (an older client) | n | removed (an older client turns a range into an exact count, as intended) |
| `sceneRange: null` or `scenesPerChapter: null` | null | removed (the length's default) |

The two keys are compared by value, so sending the same range again writes nothing.

### 13.3 API

- `guided:get` result gains `sceneRanges: true`. A phone shows ranges only when it is there; an older computer
  sends no flag, and the phone then keeps its old controls and shows the update message where a range would be set.
- **New channel** `guided:setChapterScenes`, window and phone (`PHONE_GUIDED_CHANNELS`; the phone registry checks the
  request's `folder`, like `guided:planJob`):

  ```ts
  'guided:setChapterScenes': (req: { folder: string; chapterId: string; range: { min: number; max: number } | null }) => { plan: GuidedPlanFile }
  ```

  `range` null removes the chapter's entry (back to the story's range). Refused with a sentence for a bad range (the
  pair sentence above), a chapter no longer in the outline ("That chapter is no longer in the outline."), a damaged
  plan.json or a project that is not a guided story. It writes through the serialized plan update (rev + 1,
  `guided:planChanged`) and writes nothing when the entry already is the one asked for. Last write wins (no
  compare-and-set). The result is the plan pruned as `guided:get` sends it.
- **Plan scenes request** (`guided:planJob`, kind `planScenes`) gains optional `range: { min, max }`; `count` is still
  accepted (older clients) and is an exact count for that run. Both together are refused (the "not both" sentence).
  At job start the PC takes, in order: the request's `range`; its `count` n as n-n; the chapter's `chapterScenes`
  entry; the story's range. The run's range is not saved (`guided:setChapterScenes` keeps one for the chapter).
- **Plan all remaining** keeps its request shape. Each target chapter uses its own entry or the story's range, all
  read when the job starts (a change during the job applies to the next job).
- Shared helpers for the screens (`src/shared/guidedPlan.ts`): `chapterSceneRange(plan, setup, chapterId)` (`{ range,
  own }`), `chapterOwnRange(plan, chapterId)`, `sceneRangeText` ("3-6" or "4"), `sceneRangeLabel` ("Scenes 3-6"),
  `sceneRangeFromFields(from, to)` (both empty = null, one filled = that exact count, both = the range, else the pair
  sentence). In `src/shared/guided.ts`: `GuidedSceneRange`, `isSceneRange`, `guidedSceneRangeProblem`,
  `applySetupPatch`, `GUIDED_SCENE_RANGE_MESSAGE`, `GUIDED_SCENE_BOTH_MESSAGE`, `GUIDED_CHAPTER_GONE_MESSAGE`,
  `GuidedSetChapterScenesRequest` and `GuidedSetChapterScenesResult`.

### 13.4 Planning

- **min = max**: the request is exactly the one before 0.58.0: the same task text ("Outline n scenes ..."), the shared
  `OUTLINE_SCENES_SCHEMA`, `scenesBudget(n)`, and the old cut at 12 scenes. Exact plans do not change.
- **min < max**: the task text starts "Plan between {min} and {max} scenes for this chapter: choose the number that
  best suits its synopsis and events." and goes on with the rest of the outlineScenes text, which states no count
  (`taskText` option `sceneRange`, read only by `outlineScenes`; the Editor never passes it). The schema is a copy per
  request (`scenesRangeSchema`) with `minItems: min, maxItems: max` on the scenes array; the shared schema is never
  changed. The budget is `scenesBudget(max)`.
- **After parsing (min < max)**: more than max keeps the first max, with the warning "The model wrote N scenes; the
  first {max} were kept."; fewer than min keeps them, with "The model wrote N scenes, fewer than the {min} asked
  for." Neither fails the job. A reply with no scenes at all still fails, as before (the shared scenes parser needs at
  least one, and an empty list would leave nothing to accept).

### 13.5 Old and new versions together

| Combination | What happens |
| --- | --- |
| Older phone (Writer 0.6.0-0.9.0), new desktop | It shows `scenesPerChapter` (the range's min). Editing it sets an exact count and drops the range; picking a length sends `null`, which drops it too. An overview save that leaves the number alone sends no scenes key, so the range stays. Its Plan scenes `count` is exact for that run. Its Plan all uses each chapter's range. It cannot see or set chapter ranges. |
| New phone, older desktop | No `sceneRanges` flag: the phone keeps the old single-number controls and shows the update message where a range would be set. |
| Older desktop opening a new project | It uses `scenesPerChapter` (the min), ignores `chapterScenes`, and keeps both keys (unknown keys are kept). If it edits `scenesPerChapter` under a stored range, the two keys disagree and the new desktop reads the range (it wins); the author sets the range again. |

### 13.6 Tests

`tests/guided-scene-ranges.test.ts`: `storySize` precedence and old files; the patch rules (range, exact, null, old
key, both refused, bad values, the pair sentence); `cleanSetup`; plan.json read and write of `chapterScenes` (bad
entries dropped, pruned for gone chapters); `guided:setChapterScenes` (set, clear, same again, gone chapter, the
event, the phone's folder check); the request resolution (range, count, chapter entry, story; both refused) and Plan
all's per-chapter ranges taken at start; the prompt text, the per-request schema in the request body
(`buildRequestBody`) and the budget by max; the fewer/more warnings; the proposal's `range` and Try again with it.
The desktop and phone screens are tested by their own suites.

## 14. 0.59.0: act guide and canon rules

The author can plan the story's major acts before its chapters, and keep a list of canon rules that every guided
planning and writing request is asked to follow. Both are optional. With no act guide and no rules, every request is
byte for byte what 0.58.0 sent. This was checked once, by capturing 13 requests before and after the change and
comparing them with seeds, ids and times masked: Plan chapters, Redo, Plan scenes (exact and range), Plan all, Story
check, the setup help Fill, Options, Suggest, Interview and Describe my style, and the scene questions, plan, draft,
change and Check. Sample, Interview fill, plan changes, write again and continuity were not captured; the code adds
nothing to them without rules or a guide.

### 14.1 Data

No format bump. Releases 0.53.0-0.58.0 keep unknown top-level plan.json keys and unknown setup keys when they rewrite
the files, so an older desktop keeps the new keys and ignores them.

- **plan.json `actGuide`** (the accepted guide): `{ "split": "model" | "author", "list": [{ "id", "name", "summary",
  "chapters" }] }`. `id` is `a-` and 10 base-36 characters, made by main and kept when the act is renamed. `chapters`
  is null with split `model` (the model divides the chapters) and a whole number 1-100 with split `author` (the act's
  chapters, existing ones included). Absent or null = no guide.
- **plan.json `actProposal`** (one pending act suggestion): `{ kind: "acts", id, jobId, at, modelId, note, warnings,
  basis: { acts: <the accepted guide when the job ran, or null> }, acts: [{ id, name, summary }] }`.
- **guided.json `setup.canonRules`**: a list of strings. Missing, null or empty = no rules; a patch that leaves none
  removes the key, so a story without rules keeps its file as it was.
- **Story check `basis`**: `actsCanonHash(guide, rules)`, a hash of the guide (split, names, summaries, counts; not the
  ids) and the rules the check was made with; left out when there were neither.

Limits (`GUIDED_ACT_LIMITS`, `GUIDED_CANON_LIMITS`): 1-20 acts; a name of 1-120 characters on one line, unique after
trim and case folding; a summary of 1-4,000 characters (1-2,000 in 0.59.0: Writer 0.11.0 reads a guide with a longer
summary as no guide, so it shows none until it is updated); up to 50 rules, each one line of 1-500 characters, 10,000
characters in all.

Reading is lenient, writing strict. The files keep a stored value as it is (parsePlanFile and cleanSetup pass the keys
through), so an unrelated write never erases it. Every reader goes through the validators: `actGuideOf(plan)`,
`actProposalOf(plan)` and `canonRulesOf(setup)` return a valid value or "none" (null, null, []). guided:get and the plan
events carry the stored values as they are, so screens use the validators too.

Matching: a chapter belongs to an act when its `act` label equals the act's name after trim and case folding
(`actKey`). A placeholder chapter (a default title, no synopsis and only blank scenes, whatever its label) counts
toward no act and is never used to place a chapter.

### 14.2 Contract

- `guided:get` answers `actsCanon: true`. Without it (an older computer) the phone leaves the two checklist items out
  (`guidedChecklist(..., actsCanon)`) and shows "Update RulZ LLM Suite on the computer to use the Act guide and Canon
  rules." where they would be.
- **Plan job** `{ kind: "planActs", folder, note }`; its job has `chapterId` null. Result: plan.json `actProposal`.
- **Accept** `guided:applyProposal` `{ folder, proposalId, kind: "acts", guide: { split, list: [{ id, name, summary,
  chapters }] } }`. Each `id` is one of the proposal's act ids, or "" for an act the author added (main makes its id);
  another id is refused ("The request does not match this proposal."). One plan.json write sets `actGuide` and removes
  `actProposal`. When the accepted guide is not the proposal's basis any more, the answer is `{ ok: false, reason:
  "conflict", message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false }`; a proposal that is no longer pending is
  `{ ok: false, reason: "gone" }`.
- **Discard** `guided:dropProposal` takes the act proposal's id too.
- **New channel** `guided:saveActGuide`, window and phone (`PHONE_GUIDED_CHANNELS`; the phone registry checks the
  request's `folder`):

  ```ts
  'guided:saveActGuide': (req: { folder: string; basis: GuidedActGuide | null; guide: GuidedActGuide | null }) =>
    { ok: true; plan: GuidedPlanFile; relabeled: number } | { ok: false; reason: 'conflict'; message: string }
  ```

  `basis` is the guide the screen edited (null for none), `guide` the new one (null removes it). Each `id` is one of
  the basis guide's ids or "" for a new act. A stale basis is the conflict answer; a bad guide or an unknown id is
  refused with a sentence. The same guide again writes nothing. `relabeled` is the number of chapters relabelled.
- **Setup patch key** `canonRules`: a list of strings or null. Lines are trimmed and empty ones dropped; null or an
  empty list removes the key. Over the limits: "Use up to 50 rules, each up to 500 characters, and no more than 10,000
  characters in total." It is compared by value, so the same list again writes nothing. An older computer refuses the
  key with '"canonRules" is not a guided story setting.' (isGuidedRefusal).
- **Checklist**: "Canon rules" (optional, after "World and rules"; done with at least one rule, `count` = rules) and
  "Act guide" (optional, before "Chapter guide"; done with a guide, `count` = acts). Both have `template: null`; the
  screens open them by id.
- **Shared helpers** (`src/shared/guidedPlan.ts`): `actGuideProblem`, `cleanActGuide`, `actGuideOf`, `sameActGuide`,
  `actProposalOf`, `actIndexOf`, `actGroups` (the chapter guide grouped by act, "Other chapters" last, `outOfOrder`),
  `actCounts`, `authorPlanCheck`, `matchActCounts` ("Match the counts to the chapters"), `actRenames`,
  `actRenameClash`, `actsCanonHash`, `storyCheckStale`. In `src/shared/guided.ts`: `canonRulesFromText`,
  `canonRulesText`, `canonRulesProblem`, `canonRulesOf`, the types and the messages of 14.9.

### 14.3 Act proposals

A planActs job sends the story context, the canon rules, the chapters that exist (title, act label, synopsis), the
current guide if any, the story's chapter count ("The story is planned to have N chapters, so give at most M acts.")
and the author's note. The schema (`actsSchema`) allows 1 to min(20, chapters) acts, each a name and a summary; the
reply budget is 3,072 tokens. Names are cut to one line of 120 characters, summaries to 4,000 (2,000 in 0.59.0, raised in 0.60.0); an act without a name
and a repeated name are left out and acts past the maximum are cut, each with a warning; an empty summary is kept with
a warning (the author fills it in before Accept). No acts at all is a failed job. Redo with a note keeps the old
proposal until the new one is stored; a failed, stopped or unreadable reply leaves it.

### 14.4 Chapters within acts

With no guide, Plan chapters is unchanged. With one, it is one request for the whole story: the flat chapter list with
an exact total (`minItems` = `maxItems` = the new chapters) and `"act": { "type": "string", "enum": [act names in
guide order] }` on each chapter (`actChaptersSchema`), the act guide in the prompt (split `author`: each act's count,
its chapters and how many to plan) and the rule to plan in act order. Split `model` plans the request's `count` (or
the story's chapters) and divides them. Split `author` plans each act's count minus the chapters it has; the request's
`count` is not used (a warning says so when it differs), and the job is refused, in this order, while a counted
chapter's label names no act, an act has more chapters than its count, the counts do not add up to the story's
chapters, or every act has all its chapters.

The reply is kept leniently: a name that matches no act goes to the act of the chapter before it (the first act for
the first), with a warning; chapters out of act order, a different total, a different count per act (split `author`)
and an act left with no chapters at all (split `model`) are kept with a warning naming the act and the numbers.

Accepting a chapter card with a guide puts it after the last chapter of its act, else before the first chapter of a
later act, else at the end; with no guide or a label that names no act, at the end as before. Labels are never
rewritten, except by a rename in guided:saveActGuide.

Redo a chapter, Plan scenes and Plan all remaining get the chapter's act line (14.6). A redo of a chapter whose label
names an act keeps that label (the model's act is not used).

The grammar: llama.cpp's json-schema-to-grammar (checked in the local checkout at 15dd330d, 2026-12-04) reads `enum`
before `type` (`common/json-schema.cpp`) and turns it into alternatives, and reads `minItems` and `maxItems`; the
shipped Story check and scene Check schemas already use `enum`. The local path sends the schema as
`response_format: json_schema`. The cloud path (OpenRouter) sends it only to models that support structured outputs,
with `require_parameters`; with `json_object` alone the schema is not enforced, and the lenient reading above applies.

### 14.5 Rename

A rename is an act kept (same id) under another name; a case-only change is a rename too. guided:saveActGuide then:

1. checks the basis (a conflict changes nothing) and refuses a rename to the old name of another act renamed in the
   same save (a swap or a chain): "An act cannot take the old name of another act renamed in the same save. Give it a
   different name first, save, then rename it.";
2. relabels the outline: each chapter whose label matches an old name gets the new one, with the old label expected
   (a chapter changed meanwhile is a conflict);
3. writes plan.json once: the basis checked again, the guide, and the rename in the pending proposals. Each chapter
   card's act and each redo's proposed act name an act, so they always follow it. A redo's basis and a scene list's
   basis chapterKey record what an outline chapter looked like, so they change only for the chapters step 2 relabelled
   (`relabelPendingProposals(plan, renames, relabeled)`, with the chapter ids of step 2's ops). A chapter the author
   moved to the new name by hand before the save is not relabelled, so its proposals keep their old basis and stay
   stale: Accept is a conflict and does not undo the author's change.

The outline goes first. If step 3 fails, the guide is still the old one, so saving the same request again passes the
basis check, step 2 finds nothing left to relabel, and step 3 runs; in between, the relabelled chapters show under
"Other chapters". The retry relabels no chapter, so the redos and scene lists of the chapters relabelled by the failed
save keep their old basis and are stale (a conflict on Accept, which is safe; the author plans them again). If step 2
fails, nothing was written. The swap and chain refusal keeps step 2 from relabelling a chapter twice when it runs
again.

A guide save or an act Accept is not refused while a planning job runs. A Plan chapters job made with a guide maps
each card's act, when it stores the cards, through the act's id in the guide it used to the guide as it is then
(`actsNow`): a renamed act gives its current name; an act no longer there keeps its name, with the warning 'The act
"{name}" was removed from the act guide while the chapters were planned; its chapters keep that name.' (or, when the
whole guide was removed, "The act guide was removed while the chapters were planned; they keep the act names they were
planned with."). Accept puts chapters whose act is gone at the end, where they show under "Other chapters" until the
author picks their act. A Redo or scene list stored after a rename has the old label in its basis, so the existing
stale handling for a changed chapter applies to it (a conflict on Accept). Nothing is lost in either case.

### 14.6 Canon rules and the act line in requests

The block (`canonBlock`, left out when there are no rules):

```
## Canon rules
The author has established these rules for this story. Follow every rule when planning or writing. Do not invent an exception. If the task asks for a check, report a supported conflict with a rule instead of changing the rule.

<canon_rules>
1. {rule}
</canon_rules>
```

A rule cannot close the block: a `<canon_rules>` or `</canon_rules>` tag inside one is written with square brackets.

It goes into Suggest acts, Plan chapters, Redo, Plan scenes, Plan all remaining and the Story check (right after the
story context), the setup AI help (all kinds but Describe my style), and the scene questions, plan, plan changes,
drafts, write again, changes and Check. Not into continuity (summaries, entries, state, chapter summary). In the scene
requests it is fixed text inside the task part (`RunContext.guidedFixed`), before the task: the packer cuts optional
context first and never cuts the rules.

Scene requests also get "This chapter is in act {i} of {n}: {name}. {summary}" (`actPositionLine`) after the rules when
there is a guide and the chapter's label names an act; Redo and Plan scenes get it after the chapter guide.

The Story check adds the act guide (before the chapter guide) and, with rules, "Check the accepted act guide and
chapter plan against every canon rule. Report a supported break as a contradiction; identify the rule and where the
plan breaks it. Do not report a merely unspecified detail as a break." Its result's `basis` (14.1) makes a check made
with another guide or other rules stale: "The act guide or canon rules changed since this check. Run it again." The
scene Check adds after its task "Check the scene against every canon rule. For an apparent break, quote the relevant
scene text, explain the conflict, and put the exact rule in conflictsWith. Report only supported conflicts."

When a request with rules does not fit once the optional context is cut, it is refused with "The canon rules and this
request do not fit. Shorten the rules or load a model with a longer context." (planning: the room check and the
packer; AI help: the same; scenes: fitRequest, and the Check's whole-scene check). With rules, this sentence replaces
the usual one even when the request would not fit without them either (a very short context, an overview that alone
does not fit); shortening the rules then does not help, a longer context does.

When `guided.json` cannot be read, wizard and scene jobs still run, with a warning that gives the reason and ends "The
canon rules were not used." (0.115.0).

### 14.7 Room

The longest rules the limits allow (10,000 characters) are about 2,600 tokens at four characters a token, block text
included (20 rules of 500 characters; 50 shorter rules add about 50 tokens of numbering). Measured
with the real builders at the default 8,192 context, an empty story and a three-act guide (tokens left for the story
context after the prompt, the reply budget and the margin):

| Request | Prompt | Reply budget | Left |
| --- | --- | --- | --- |
| Suggest acts | 2,815 | 3,072 | 2,049 |
| Plan chapters (20) | 2,848 | 2,456 | 2,632 |
| Redo | 2,742 | 1,024 | 4,170 |
| Plan scenes (2) | 2,777 | 1,024 | 4,135 |
| Story check | 2,927 | 2,048 | 2,961 |

Text in scripts that take about one token a character (Chinese, Japanese) can reach 10,000 tokens and does not fit
8,192 at all. The smallest contexts the app accepts (512 for a local model, 2,048 in the cloud) do not fit Suggest
acts' reply budget with or without rules, and no planning request with a reply budget of 2,048 or more (Suggest acts,
Plan chapters for more than a few chapters, Story check) fits a 2,048 context even without rules. So the limit is set
against the default context, not the smallest: at 2,048 with no story context at all, Redo and Plan scenes would leave
room for about 2,000 characters of rules. The limit stays one constant (`GUIDED_CANON_LIMITS.total`); the refusal at
run time is the guard.

### 14.8 Old and new versions together

| Combination | What happens |
| --- | --- |
| Older phone (Writer 0.6.0-0.10.0), new desktop | It shows no new controls (its checklist is its own code). A Suggest acts job started on the desktop is never shown there: the phone shows only jobs it started (`shownJobId` is set only when it starts one, `planBusy` counts its own jobs); if it were, `planJobTitle` would fall back to "Planning scenes…" (checked against Writer 0.6.0, 0.9.0 and 0.10.0). Its plan requests get the guide and the rules from the desktop, and its Accept of chapter cards places them by act. Its setup patches never name `canonRules`, so the rules stay. |
| New phone, older desktop | No `actsCanon`: the phone leaves the two items out and shows the update message. A `canonRules` patch would be refused as an unknown setting. |
| Older desktop opening a new project | It keeps `setup.canonRules`, `actGuide`, `actProposal` and a check's `basis` (unknown keys are kept) and ignores them: no rules in its requests, chapters added at the end. A chapter label changed there that no longer names an act shows under "Other chapters" on the new desktop. |

### 14.9 Messages

| Constant | Text |
| --- | --- |
| `GUIDED_CANON_INVALID_MESSAGE` | Use up to 50 rules, each up to 500 characters, and no more than 10,000 characters in total. |
| `GUIDED_CANON_TOO_LARGE_MESSAGE` | The canon rules and this request do not fit. Shorten the rules or load a model with a longer context. |
| `GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE` | Update RulZ LLM Suite on the computer to use the Act guide and Canon rules. |
| `GUIDED_ACT_CONFLICT_MESSAGE` | The act guide or chapter labels changed. Review the latest guide and try again. |
| `GUIDED_ACT_UNMATCHED_MESSAGE` | Some chapters do not match an act. Assign them before planning chapters with this guide. |
| `GUIDED_ACT_OVERFULL_MESSAGE` | This act already has more chapters than its count. Change the count or reassign chapters. |
| `guidedActSumMessage(n)` | Act counts must add up to the story's chapter count of {n}. |
| `GUIDED_ACTS_FULL_MESSAGE` | Every act already has all its chapters. Raise a count to plan more. |
| `GUIDED_ACT_RENAME_SWAP_MESSAGE` | An act cannot take the old name of another act renamed in the same save. Give it a different name first, save, then rename it. |
| `GUIDED_ACT_ORDER_WARNING` | Acts are out of order in the chapter guide. |
| `GUIDED_OTHER_CHAPTERS_LABEL` | Other chapters |
| `GUIDED_STALE_CHECK_MESSAGE` | The act guide or canon rules changed since this check. Run it again. |

`actGuideProblem` refuses with: "The act guide is missing.", 'Chapters per act must be "model" or "author".', "An act
guide has 1 to 20 acts.", "An act is not valid.", "An act id is not valid.", "An act is listed twice.", "Every act
needs a name of 1 to 120 characters on one line.", "Two acts have the same name: {name}.", "Say what happens in every
act, in 1 to 4,000 characters." (2,000 in 0.59.0), "Each act's chapters must be a whole number from 1 to 100."

Job warnings: "Two acts were called "{name}"; the second was left out.", "The act "{name}" has no description yet.",
"{n} act(s) without a name was/were left out.", "The model gave {n} acts; the first {max} were kept.", "A chapter named
an act that is not in the act guide ("{label}"), so it was put in "{act}".", "The model planned the chapters out of act
order; Accept puts each chapter in its act.", "The model planned {n} new chapters instead of {count}.", 'Act "{name}":
the model planned {n} new chapters instead of {m}.', 'Act "{name}" has no chapters.', "The act guide's counts leave
{n} new chapters to plan, so the number {asked} was not used.", 'The act "{name}" was removed from the act guide while
the chapters were planned; its chapters keep that name.', "The act guide was removed while the chapters were planned;
they keep the act names they were planned with."

### 14.10 Tests

`tests/guided-acts-canon.test.ts` covers:

- the canon limits, text in and out, the patch rules (trim, empty, none, checked twice) and the lenient read;
- `actGuideProblem`'s sentences, the lenient guide and proposal reads and plan.json keeping a wrong value and unknown
  keys;
- groups, placeholders and order;
- `authorPlanCheck`'s order and `matchActCounts`;
- placement on Accept with and without a guide;
- renames, swaps and chains, `relabelOps`, `relabelPendingProposals`;
- the check hash and staleness;
- the canon block's text and escaping, the act line, the Suggest acts, act-aware Plan chapters, Redo, Plan scenes and
  Story check prompts and schemas;
- the room table above (chars / 4) at 8,192;
- the checklist with and without `actsCanon`;
- Suggest acts end to end (warnings, the request body, redo, discard);
- Accept (ids, gone, conflict);
- guided:saveActGuide (create, same, stale, remove, rename with pending proposals, swap refused, both failure retries
  and the stale redo after a failed plan write, a chapter moved by hand before a rename keeping its proposals stale);
- Plan chapters within acts in both splits (the enum and the exact total in `buildRequestBody`, refusals, warnings,
  placement, a guide saved while the model writes, `actsNow`);
- the rules in every planning kind, AI help kind and scene kind, not in Describe my style or continuity, and the
  refusal on each path;
- setSetup `canonRules`;
- the phone's channel and folder check;
- the phone's copies of guided.ts and guidedPlan.ts byte for byte;
- a 0.58.0 guided.json and plan.json, as 0.58.0 writes them, read and written back unchanged (unknown keys kept), and
  such a project planning as before.

The desktop and phone screens are tested by their own suites.
