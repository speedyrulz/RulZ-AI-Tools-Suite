# Guided writing: design (stages S1 and S2)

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
