# Guided writing: design (stages S1, S2 and S3)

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
- Size limits (main refuses or cuts with a warning): 40 planned chapters, 12 planned scenes, title 200 characters,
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
  /** S2. null or missing = the length's default. */
  chapters: number | null // whole number, 1-40
  scenesPerChapter: number | null // whole number, 1-12
  wordsPerScene: number | null // whole number, 300-10,000
}

export const GUIDED_SIZE_LIMITS = {
  chapters: [1, 40],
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
    other value is refused with a sentence such as "Chapters must be a whole number from 1 to 40." It is never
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
- **Use.**
  - Plan chapters sends `count = storySize().chapters`; Plan scenes and Plan all remaining send
    `count = storySize().scenesPerChapter`. The Plan dialogs show these numbers prefilled and may change them for
    that one run (`count` stays a request field, 1-40 and 1-12); the dialog's change is not saved to the setup.
  - `targetWords` on Accept is `storySize().wordsPerScene`, read on the PC at Accept time. A scene's target can still
    be changed per scene afterwards.
  - Ready to write and the checklist do not depend on the numbers.
- **Context.** S0 found that a whole scene of up to about 10,900 words fits the summary and state requests at 16k.
  At 10,000 words a scene fits at 16k with little room left, and S3's "scene too long for this model" outcome
  covers smaller contexts. The overview form shows a quiet note when `wordsPerScene` is above 6,000: "Long scenes
  need a model with a large context for continuity."

| Job | What goes in | Reply budget | Schema and parser | Result |
| --- | --- | --- | --- | --- |
| **planChapters** | Story context; the existing chapters, if any (title, act, synopsis; "keep them; the new chapters come after them"); the ending choice and text from the overview; the note; "Plan the whole story from beginning to end" when there are no chapters | `clamp(256 + 110 × count, 1024, 4096)` | `OUTLINE_CHAPTERS_SCHEMA`, `parseOutlineChapters`; more than `count + 2` items are cut with a warning | One `GuidedChaptersProposal` (replaces an earlier pending one) |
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
  | Rounds per scene | 30 |
  | Plans per scene | 60 |
  | Pending changes per scene | 1 (a new change replaces the waiting one) |
  | Answer, extra note, change note | 4,000 characters each |
  | Plan text fields | beats 7 × 1,000, `where` / `mood` / `ending` 1,000, `mustInclude` / `avoid` 10 × 300 |
  | `index.json` | 256 KB |
  | `continuity.json` | 4 MB; the raw reply kept for a failed step is cut to 20,000 characters |
  | Continuity items per scene | new entries 60 (name 100 characters, description 2,000), tracked-state items 100; one summary and one chapter summary. Each item is at most about 6 KB with its `before`, `after` and `pending`, so a full record stays under about 1.2 MB, well inside the file limit (11.5, "Size") |

#### `index.json`

```ts
// src/shared/guidedScene.ts (synced to the phone)
export const GUIDED_SCENE_FORMAT = 1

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

**Models.**
- Continuity runs on the continuity model: `setup.continuityModelId`, or the project's model when that is null.
- Everything else runs on the project's model.
- Both are loaded with `models.ensure(id, 'writing')`. S3 adds no swap code of its own: `startLoad` already unloads
  the previous model on the same host when the app's "Unload the previous model" setting is on. With that setting
  on, the models take turns per scene (the owner's choice): the writing model, then the continuity model after
  each Approve, then the writing model again at the next Q&A. With it off, both stay loaded if they fit.
- **A load that fails, or Stop during a load.** `startLoad` unloads the previous model **before** the new one is
  ready, and the plan-job code checks Stop only after `ensure` returns. S3 defines the outcome:

  | Case | Job ends | Scene and continuity | Gate, holds, `then` |
  | --- | --- | --- | --- |
  | The writing model fails to load (questions, plan, draft, change) | `error`: "The project's model could not be loaded: <reason>. Load it in LLM Suite, then Retry." | Nothing stored; the step is unchanged; the screen shows **Retry** (submitted answers stay submitted) | The gate and the NovelStore hold are released, and the busy mark cleared, in `finally`. No `then` |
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

**Format checks.** `GUIDED_SCENE_FORMAT` is 1. A newer `format` in `index.json` or `continuity.json` blocks that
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
