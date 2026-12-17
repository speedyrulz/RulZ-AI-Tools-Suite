# Writing Mode

The **Writing** page (`Ctrl+7`, or **Writing** in the left rail) is for writing a novel with a local model. You write; the model drafts, continues and rewrites when you ask, and nothing it writes goes into your text until you accept it.

New in 0.21.0; consistency check, tracked state, character interviews and voice notes added in 0.22.0; recording, training-data export, adapter hints and the writing benchmark added in 0.23.0; guided stories added in 0.52.0, their chapter guide in 0.53.0, scene-by-scene writing in 0.54.0, reopening scenes, checks, settings and book export in 0.55.0, recording of guided stories for training data in 0.56.0. Not yet tried with a real model.

## Guided stories

New in 0.52.0. A guided story walks you through setting up the story bible with forms, so you know what to fill in before writing. Since 0.54.0 it also writes the story scene by scene with you (see [Writing scenes](#writing-scenes)).

- **Starting one:** **New project** offers **Guided story** (recommended) or **Blank project**. An existing project gets **Make this a guided story**.
- **Guided / Editor:** the switch above the page. A guided story opens in Guided; the Editor is always one click away and shows the same files.
- **Checklist:** the parts to set up (story overview, style, characters, places, groups, important items, world and rules, canon rules, act guide, chapter guide), each marked done or not yet; canon rules and the act guide are optional (since 0.59.0). **Story setup** holds the planning style; it is fixed once a scene has words.
- **Forms:** each part opens a form. Saving writes the normal story bible files, so everything stays editable in the Editor. An entry's own settings (priority, **Always include**, aliases) are kept.
- **Suggest:** asks the model to fill the empty fields, or on the Characters, Places, Groups and Items lists to propose new entries. Each suggestion can be taken on its own, or all at once with **Use all**. Nothing is saved until you press **Save**.
- **Unsaved changes:** forms keep their text while you move between them. Leaving Guided, or opening, closing or creating another project, asks first when a form has unsaved changes.
- **Changed elsewhere:** if the phone or the Editor changed the same file, or the story's title or point of view, since you opened the form, **Save** stops instead of overwriting. For a file you choose **Load the new version** or **Keep my changes**; for the title or point of view the new value is loaded and you press **Save** again.
- **Phone:** the same setup is in [Writer for Android](Writer-Android-App) 0.5.0, in its **Guided** tab.

### Chapter guide

New in 0.53.0. The last item on the checklist plans the story's chapters and scenes with the model, one step at a time.

- **Story size:** the **Story overview** form sets chapters, scenes per chapter and words per scene. They start from the story length (short story 3 chapters × 2 scenes × 1,800 words; novella 8 × 3 × 2,250; novel 20 × 2 × 3,750) and can be set per story (1-100 chapters since 0.57.0, 40 before; 1-12 scenes; 300-10,000 words). A plan of many chapters is one long reply (about 11,000 tokens for 100 chapters), so it takes a while and needs room in the model's context; with too little room the story bible is shortened to fit, with a warning. **Use default** goes back to the length's value.
- **Scenes per chapter as a range** (0.58.0): story size takes **From** and **To**, for example 3 to 6; one number means exactly that many. Each chapter can have its own range through **Scenes per chapter…** in its menu in the chapter guide (**Use the story's default** removes it); the row shows it, for example *Scenes 2-4*, or *(story default)* when the chapter has none. When planning a chapter's scenes, the model picks a number within the range that suits the chapter. A longer reply keeps the first scenes up to the top of the range, and a shorter one is kept; both say so. An exact count plans as before. Projects from older versions keep their exact number.
- **Plan chapters:** the model proposes the chapter list. **Plan scenes** on a chapter proposes its scenes; its dialog starts at the chapter's range, and a change there is for that run only. With the **Everything up front** planning style, **Plan all remaining** plans every chapter still without scenes in turn; **Stop** ends it, and starting again carries on with the chapters still left.
- **Proposals:** each is accepted on its own, after editing if you like, or dropped. **Redo** asks again with a note. There is no accept-all. Proposals are kept with the project until you act on them.
- **Safe to accept:** the chapter and scene lists are the same outline the Editor shows. If the outline changed since a proposal was made, **Accept** stops with a conflict instead of overwriting. Scenes a new list replaces go to the project's trash only while they have no words, no unsaved edit and no change since planning; otherwise they are kept with a note.
- **Written chapters are locked:** a chapter with a written scene can't be redone or replanned here; plan its rest in the Editor.
- **Ready to write:** lists what the story still lacks, each with **Fix it**, then shows the next scene to write with **Start this scene** (or **Write in the Editor instead**).
- **Story check:** reads the whole plan and lists up to 10 problems, each with **Open** to go to it.
- **Phone:** the same chapter guide is in [Writer for Android](Writer-Android-App) 0.6.0.

### Act guide and canon rules

New in 0.59.0. Two optional items on the checklist.

- **Canon rules** (after World and rules): rules the story must never break, one per line, for example *Magic always costs blood.* They are sent with every planning, setup-help and scene-writing request, and the Story check and the scene **Check** point out breaks. Up to 50 rules, 500 characters each and 10,000 in total. If another screen changes the rules while you type, your text is kept and **Use these** takes theirs.
- **Act guide** (before Chapter guide): **Suggest acts** (with an optional note) asks the model for the story's acts, each a name and what happens in it (up to 4,000 characters per act since 0.60.0, 2,000 before). The **Suggested acts** card can be edited, then accepted, redone with a note, or discarded.
- **Chapters per act:** chosen per story. **Let the model decide** has the model split the chapters over the acts; **Set the counts myself** gives each act a number of chapters, and the counts should add up to the story's chapters.
- **Editing the guide:** the accepted guide is edited and saved in the same pane; renaming an act renames it on its chapters. **Remove the act guide** keeps the chapters' act names. If the guide was changed on another screen in the meantime, your edits are kept: **Load the latest guide** drops them, and **Use my edits on the latest guide** keeps the fields you changed and takes the rest from the latest guide.
- **Chapters by act:** the chapter guide groups chapters under their act's heading (with *{have} of {count} chapters* when you set the counts), and chapters in no act under **Other chapters**. **Act…** in a chapter's menu moves it to another act or to none.
- **Plan chapters with acts:** plans the new chapters inside the acts and places each in its act. With your own counts, the dialog shows how many each act still needs and stops while the counts don't fit, offering **Use {n} chapters** or **Match the counts to the chapters**. When the model plans a different number for an act, the proposal says so.
- **Acts in scene requests:** when writing a scene, the model is told which act the chapter is in and what happens in it.
- **Story check:** shows *The act guide or canon rules changed since this check. Run it again.* after either changed.
- **Older projects** open with both items empty; nothing changes until you use them.
- **Phone:** the same is in [Writer for Android](Writer-Android-App) 0.11.0, which shows both only with LLM Suite 0.59.0 or later on the computer.

### Writing scenes

New in 0.54.0. Each scene is written with the model in steps, and nothing goes into the manuscript until you approve it.

- **Questions:** before a scene the model asks a few questions about it, with suggestions you can pick, **You decide**, or your own answer. **Ask me more** asks another round; **Skip questions** goes straight to the plan.
- **Scene plan:** the model proposes the scene's beats and length. **Edit** it, **Change something** with a note, or **Write this scene**.
- **Drafting:** the scene is written beat by beat and appears as it is written, on the computer and the phone. **Stop** keeps what was written so far.
- **Review:** **Approve**, **Edit the text**, **Ask for changes** (to the whole scene or a selected part, shown as changes to accept or reject one by one), **Write it again**, or **Back to the plan**. Every draft, edit and accepted change is kept under **Versions**, with **Compare**.
- **Scenes written in the Editor:** a scene that already has text can be reviewed as its first version.
- **Approve:** writes the scene to the manuscript. If the Editor holds different unsaved edits of that scene, Approve stops and asks.
- **Saved for continuity:** after Approve the model saves the scene summary, every new character, place, group and item it finds, changes to tracked facts, and, after a chapter's last scene, the chapter summary. Each saved item has **Undo** and **Edit**. Undo and Edit never overwrite a change you made since; they stop and say so. Continuity can use a different model from the writing one; the two take turns.
- **Next:** **Start the next scene** goes on in outline order, into the next chapter at the end of one. When something a plan used has changed since (a summary, an entry, a fact, the previous scene), the scene shows it with **Redo with the change**.
- **Changed since approval:** an approved scene later edited in the Editor is marked. Since 0.55.0 its **This scene** card offers **Update continuity**, **Open in the Editor** and **Reopen** (see below).
- **Phone:** the same scene loop is in [Writer for Android](Writer-Android-App) 0.7.0.

### Reopening, checks and settings

New in 0.55.0.

- **Check:** in Review, the model reads the scene against the story bible and earlier scenes and lists up to 20 findings, each with the quoted text, what it conflicts with and a suggestion. **Open** selects the quote, **Dismiss** hides it, **Fix** asks for that change. **Check again** after edits. Approve is always possible.
- **Reopen:** an approved scene goes back to Review with its text. **Cancel reopen** returns to the approved scene unchanged.
- **Approving again** reruns continuity. The result shows what **This run** saved, with **Replaces:** the earlier value and **Undo (back to the earlier value)**; facts the new text no longer mentions are kept, under **Kept from the earlier approval**. **Replaced** and **Earlier approvals** keep the history.
- **Update continuity:** for a scene edited in the Editor after approval, takes the scene file as it is now as the approved text and reruns continuity the same way. It stops when the Editor holds unsaved edits of the scene, or when the scene file is empty.
- **Writing settings** (per story): **Skip the questions for every scene**, **Questions per round** (1-8), **Start the next scene by itself**, and **Draft method** (**Beat by beat** or **In one go**).
- **Phone:** the same is in [Writer for Android](Writer-Android-App) 0.8.0.

### Models

New in 0.61.0. The **Models** group in the story settings has two pickers:

- **Planning model** (or **Same as the Writing model**): runs the bible wizards, act, chapter and scene planning, the questions before each scene, Story check, and the updates after Approve.
- **Writing model** (or the model that is active on the computer): writes and rewrites scene text, and the style wizard's writing sample. It is also the project's model in Writing mode.
- Each job loads the model it needs by itself. When both fit in memory together, both stay loaded; otherwise the other one is unloaded first. A model in use, an OpenRouter model or a rental model is never unloaded.
- With a separate Planning model, choose a Writing model too: a draft is refused while the Writing model is left on the active model, since that could be the Planning model.
- The story's adapters go to the Writing model only.
- A new story starts from the pair the last guided job used.
- **Phone:** the same is in [Writer for Android](Writer-Android-App) 0.13.0.

### Finishing the book

New in 0.55.0. When every scene is approved, Guided shows **The story is finished** with the chapters and any scene **Changed since approval**.

- **Export the book:** Markdown, Word (.docx), EPUB and plain text, any or all at once. **Author** and **Language** go into the files and are saved with the story.
- **Scenes changed since approval:** choose the approved text or the text in the scene file now.
- **Safe to save:** an export never overwrites a file; a second one gets " (2)" names. A folder you choose inside the project is refused.
- **Copy as Markdown** copies the whole book.
- **Phone:** shares the book as Markdown or text, or saves all four formats on the computer in the project's `Exports` folder.
- **Not yet checked:** the Word and EPUB files were checked for structure only, not yet opened in Word or an e-reader.

## Projects

A project is a plain folder of Markdown files, so other editors and sync tools can open it too.

<details>
<summary>More details</summary>

A project is a plain folder of Markdown files, so you can also open it in Obsidian, VS Code or a sync client while LLM Suite is open.

| In the folder | What it is |
| --- | --- |
| `manuscript/` | One Markdown file per scene. |
| `bible/` | One Markdown file per story-bible entry. |
| `style.md` | Your style notes; they go into every request. |
| `outline.json`, `project.json` | The outline and the project settings. LLM Suite keeps these; edit them by hand only if you know the format. |
| `state.json` | Tracked state: facts per character or thing, scene by scene (see [Tracked state](#tracked-state)). |
| `.rulz/` | History snapshots, the unsaved-text journal, the trash, and `checks.json` (dismissed check findings). |

Projects live in `Documents\RulZ Novels` unless you pick another **Projects folder** in **Settings → Writing**. Use **New project**, a recent project, or **Open folder…** on the left of the page.

</details>

## Outline

Chapters hold scenes; each scene has its beats, point-of-view character, the characters present and a target length.

<details>
<summary>More details</summary>

Chapters hold scenes. Each scene has a title, **beats** (what happens), a **POV** character, the characters **present**, a target word count, a status and a summary. Add, rename, reorder (drag, or the up and down buttons) and delete chapters and scenes in the tree. Files in `manuscript/` that are not in the outline are listed with **Add to outline**.

- **Plan chapters** asks the model for a chapter plan of the book; **Plan scenes** asks for the scenes of one chapter.
- **Summarize** writes a scene's summary from its text, or a chapter's from its scene summaries. A summary is marked out of date when the scene's text changes.

Each of these comes back as a card with **Accept**, **Edit** and **Reject**; only **Accept** changes the outline. On a chapter or scene plan, the **X** on an item leaves out just that chapter or scene and **Accept** adds the rest; **Reject all** throws the whole plan away (since 0.26.1). Names the model gives that are not in your story bible are shown on the card and left out.

</details>

## Story bible

Entries for characters, places and things. Each is put into a request only when it's relevant to the scene.

<details>
<summary>More details</summary>

Entries for characters, places, objects and anything else, each with a name, aliases, keyword triggers, a priority and an **Always include** switch. An entry is put into a request when:

- it is set to **Always include**, or it is the scene's POV or one of the characters present;
- its name, an alias or a trigger appears in the scene's beats, the text before the cursor, the selection or your note (whole words, any letter case);
- it was used earlier in the same scene;
- another included entry mentions it (at half priority).

</details>

## The editor

Write the scene yourself, or have the model draft, continue or rewrite. Its suggestions only go in when you accept them.

<details>
<summary>More details</summary>

Scene text is Markdown with soft wrap. `Ctrl+F` opens a search box in the editor. Since **0.70.0** the toolbar is grouped as **Write** (Draft scene, Continue, Dialogue), **Change the selected text** (Rewrite, Expand, Condense) and **Review** (Check, Update state); a greyed-out button says why when you point at it, and **Esc** stops a running action. The status bar under the editor counts the words in the scene, the chapter and the book. The toolbar has:

| Action | What it does |
| --- | --- |
| **Draft scene** | Writes the scene from its beats (when the scene is empty). |
| **Continue** | Writes on from the cursor. |
| **Rewrite** | Rewrites the selection: **Tighter**, **More vivid**, **Different tone…**, **Show, don't tell** or **Custom…** with your own note. |
| **Expand** / **Condense** | Makes the selection longer or shorter. |
| **Dialogue** | Writes dialogue for the current beat. |
| **Check** | Reads the scene for problems (see [Consistency check](#consistency-check)). |
| **Update state** | Asks what changed in the scene (see [Tracked state](#tracked-state)). |

Add a note for the model, and ask for up to four alternatives. The result shows as a pending change, with **Accept** or **Reject** for each change, **Accept all** and **Reject all**, and a tab for each alternative. The text cannot be edited while a change is pending; if it changed some other way since the request was sent, **Accept** is refused and you can regenerate. **Stop** ends a request.

</details>

## Side panel

The scene's details, what the last request was made of, and more. `Ctrl+B` shows or hides it.

<details>
<summary>More details</summary>

`Ctrl+B` shows or hides it.

- **Scene**: the scene's title, beats, POV, present, target words, status and summary.
- **Context**: what the last request was made of: each part's tokens against its share of the context, the bible entries included and why, and what was shortened or left out to fit. A request that does not fit is not sent.
- **Checks**: findings of the last check for this scene.
- **State**: the tracked state at this scene.
- **Interview**: chat with a character (see [Character interview](#character-interview)).
- **Project**: title, a point-of-view and tense line, the model (the active chat model or a loaded one), sampling (including [Repetition and variety](LLM-Suite-Chat#repetition-and-variety)), adapters, the token budget and `style.md`.

</details>

## Consistency check

The model reads a scene or chapter against the story bible and lists continuity, character, timeline and tense problems.

<details>
<summary>More details</summary>

**Check** in the scene toolbar, or **Check chapter** in a chapter's menu (one scene after another, with progress and **Stop**), asks the model to read the scene against the story bible, the story so far and the tracked state, and list problems: continuity, character, timeline, point of view and tense. The whole scene must fit in the context; if it does not, the check is not sent.

Each finding quotes the scene and is underlined there, with a dot in the margin. In the **Checks** tab:

- **Jump** selects the quoted text.
- **Fix** asks for a Rewrite of that text with the problem as the note; it comes back as a pending change you accept or reject.
- **Dismiss** hides the finding for this scene; it stays dismissed after later checks. **Bring back** shows dismissed findings again.

A finding whose quote is no longer in the text is listed without a mark. Findings are kept until the project is closed.

</details>

## Tracked state

Facts about characters and things (where they are, what they know or carry) that hold from one scene until another.

<details>
<summary>More details</summary>

`state.json` holds facts about characters and things: where they are, what they know, what they carry, their condition, their relationships, or anything else. Each fact is true from one scene until another, in reading order, so the outline decides what is true where.

- **Update state** asks the model what changed in the current scene. The changes come back as a card above the side panel; accept or reject each one, then **Apply**. Nothing is written before that, and the card is refused if the scene text changed since.
- The **State** tab shows the state **before** or **after** the current scene, or **All** facts. Add, edit, end (from this scene) or remove facts.
- Facts whose scene or entry was deleted, or that end before they start after a scene move, are listed for repair. Lines of `state.json` that cannot be read are kept as they are and listed, with **Remove**.
- If `state.json` itself cannot be read, the state is read-only until the file is fixed (or, when it is missing or empty, **Start empty state**).

The state before the scene goes into every request: for always-included characters in its own part after the story so far, for matched entries inside their entry. It takes at most 8% of the context; when it does not fit, whole characters are left out, the POV character last.

</details>

## Character interview

Chat with a character in their own voice; they know only what they know at the current scene.

<details>
<summary>More details</summary>

The **Interview** tab is a chat with a character, in their voice, who knows only what they know by the current scene: their bible entry, their tracked state, and summaries of earlier scenes where they were the POV or present. Type a question and press `Ctrl+Enter` (or **Ask**) to ask it. Each character has a separate conversation per scene; **Clear** starts it again. Conversations are not saved.

**Add to voice notes** appends an answer (or the selected part of it) to a `## Voice` section in the character's entry, through the entry's normal save. For **Dialogue**, or a selection that names a character, that character's voice notes come first in the request.

</details>

## How a request is put together

A novel does not fit in a model's context, so each request is assembled, in this order: system text with your style notes, always-included entries, the story so far (summaries of earlier chapters and scenes), the tracked state, this scene, the other entries that matched, the latest text, and the task. The parts at the start change least, so llama-server can reuse its prompt cache between requests. The latest text is taken in steps, so it does not shift with every new paragraph.

## Your text is kept safe

Saves can't leave half a file, unsaved text is restored after a crash, and changes made by another program are never silently overwritten.

<details>
<summary>More details</summary>

- Saves are atomic: a crash or a full disk never leaves half a file.
- Unsaved text is journalled a few hundred milliseconds after each edit. After a crash, the page offers **Restore** or **Discard**.
- If another program changed a file you are editing, a banner offers **Reload from disk** or **Keep mine**; keeping yours first stores the other version in history.
- **History** lists snapshots of each file, with a preview and **Restore**.
- Deleted scenes, chapters and entries go to **Trash** in the project, where **Restore** puts them back. **Empty trash** moves them to the Windows Recycle Bin.
- If `project.json` or `outline.json` cannot be read, the project opens read-only with a message and **Show in folder**, and nothing is written until the file is fixed.
- Closing the window or quitting first saves or journals the open text.

</details>

## Writing from your phone

Since 0.26.0 you can write from an Android phone with [RulZ Writer for Android](Writer-Android-App): turn on **Settings → Phone access → Let my phone connect** and scan the QR code. The phone opens projects in the Writing folder and edits them with the same save rules; its AI actions run here on the computer and are not recorded.

## Recording and training data

Every AI action and what you did with it is recorded in the project, so you can fine-tune a model on your own choices. You can turn it off.

<details>
<summary>More details</summary>

Recording is on by default and can be turned off in the **Project** panel. Every AI action is written to `.rulz\records\<day>.jsonl` in the project: the request, the alternatives you looked at, what you did with the result (accepted, mixed, rejected, abandoned, or edited cards) and, once you stop editing for a few seconds or leave the scene, the final text. Recording never makes your writing wait, and a project opened read-only is never written. The panel shows how much has been recorded; **Delete records…** moves the files to the Recycle Bin.

**Export training data…** writes a new folder outside the project with:

- `train.jsonl`: prompt and final text pairs for supervised fine-tuning (SFT).
- `pairs.jsonl`: preference pairs for DPO, the alternative you accepted over the ones you viewed, and optionally your edited text over the model's.
- `manifest.json`: what was exported and what was left out.

Cut-off, rejected, abandoned and very short outputs are left out, and a damaged line is counted and skipped rather than stopping the export.

### Guided stories

Since 0.56.0 [guided stories](#guided-stories) are recorded too, by the same switch:

- **Recorded:** the prose the model writes (drafts, beat by beat or whole, **Write it again**, changes to a selected part) and whether you accepted or rejected each part change. Questions, plans, **Check** and continuity are not recorded.
- **At Approve:** the approved version becomes the training text, with your edits in it, and the versions it replaced become the rejected side of preference pairs.
- **Pairs:** by default only versions written from exactly the same prompt are paired (usually **Write it again** without a note). **Pair versions written from the same plan, even with a different note** pairs more. Only the newest approval of each scene makes pairs, so reopening and approving again never gives pairs that contradict each other.
- **Phone:** a request started on the phone is never recorded; approving on the phone still records the result of requests started on the computer.
- **Off:** with the switch off nothing is recorded, and approvals made then are never recorded later. Approvals made with 0.55.0 or older are not recorded either.
- Recording never makes a guided action wait or fail.

</details>

## Settings per model

A model can have its own sampling, load settings and extra prompt for Writing: see [Settings per mode](LLM-Suite-Loading-Models#settings-per-mode) (0.33.0+). A **new** project starts with the Writing sampling of the newest loaded model, when that model has its own; otherwise with the built-in fiction preset (projects you already have keep theirs). A model's Writing load settings are used when Writing loads the model, and its Writing prompt is added after the built-in system text, also in character interviews.

## Adapters

When a project uses a LoRA adapter, the **Project** panel shows the base model it was trained on and warns if the project's model is a different one. The PEFT converter on **My Models** says where a converted adapter can be used.

## Writing benchmark

**Judge…** on a finished run (new in 0.76.0) lets a model vote on the pairs too, beside your votes; see [Judge model](LLM-Suite-Chat#judge-model-0760).

Compares 2 to 6 models or settings on the same prompts; you vote blind on pairs and a scoreboard ranks them.

<details>
<summary>More details</summary>

**Benchmark** on the Writing start page compares 2 to 6 candidates (a model, its adapters and sampling settings). Each writes the same prompts with the same seeds; you then vote on pairs without seeing which candidate wrote which (**A is better**, **B is better**, **Tie** or **Skip**, keys 1, 2, 3 and S; after a vote **N** goes to the next pair, and the keys are ignored while you type in a field), and an Elo scoreboard ranks them once the run is over (**Show scores** shows them earlier). **Adjust settings** on a candidate (new in 0.24.0) changes its sampling (temperature, min P, top P and K, repeat penalty, DRY, XTC, avoid words; the Sampling list then shows **Custom**) and its load settings (the same form as loading a model, with a memory estimate). Both start from what you picked and apply to that run only: presets and the model's saved settings are not changed, and **Use the model's saved settings** undoes load changes. Every candidate is loaded with exactly its own settings, its custom ones or else the model's saved ones. **Settings for all candidates** (new in 0.25.0) sets the same sampling and load settings for every candidate in the run; a setting a candidate changed in its own Adjust settings still wins for that candidate, and the candidate shows which ones it overrides. Every output's generation speed and prompt speed are saved, and the scoreboard shows each candidate's average **Tokens/s** and **Prompt t/s**, weighted by tokens (prompt speed counts only tokens the server actually processed, not ones reused from its cache). Speeds never appear while you vote. Use the bundled prompts or your own. Each run is one file you can stop and resume; a damaged file is listed but never rewritten. While a benchmark runs, chat, batch runs, the hardware benchmark and loading or unloading models wait for it.

</details>
