# RulZ Huggingface Manager: plan for the new look

**Status:** the preview shipped in 1.14.0 and is still a preview in 1.15.6: the old UI is the default. Not done yet:

- Lucide icons inside the pages (cards, toolbars, tables, row menus, dialogs).
- The new UI as the default (2.0.0) and the removal of the old one (2.1.0): both wait for the owner's OK.

## What 1.14.0 built

All twelve proposals, with these differences from the original plan (at the end of this page):

- The old frame stayed in `ui/common.py` as `old_frame()` instead of moving to `ui/old_frame.py`; `frame()` picks
  between it and `ui/new/frame.py`. 2.1.0 deletes `old_frame()` and the old top bar from `common.py`.
- The Settings cards are unchanged inside; the new look adds its page header, and Appearance gains Page size and
  **Back to the old UI**.
- Lucide icons are in the rail, the top and bottom bars and the Activity panel. Icons inside the pages (cards,
  toolbars, tables) are still Material in 1.15.6: moving them to Lucide was planned for 1.15.0 and is not done.
- No Help panel was added: the app has none today, and the wiki links stay where they were.
- Activity jobs have no Cancel, as before: the jobs themselves cannot be stopped.
- Ask-first on switching covers a running command in the command prompt only. Uploads and the file editor run in
  dialogs that cover the page, so the switch cannot be pressed while they are open; other jobs keep running.
- Fixes found in the browser check: a select you can type in (Namespace) keeps a 56px field so its label and value
  do not touch; Esc closes Activity also while a button has focus, and opening Activity moves focus into it; the
  72px rail has no sideways scroll bar; the phone's top-bar ring is 28px.
- Tests: `tests/test_ui_new_look.py` (23): the setting, the scoped stylesheet, the old stylesheet's SHA-256, the
  switch both ways, ask-first, My Hub's carried type and filter, the rail, pinned repos, the Activity card and
  panel, the meter, the open box, the three page headers, vast.ai's first view and the page-size clamp.

## How the rollout works (the same for every app)

| Stage | Version | What the user sees |
| --- | --- | --- |
| Preview | **1.14.0**, then 1.15.0… as it changes | The old UI is the default. **Try the new UI** in the top bar, left of Activity, opens the new one; its Settings page has **Back to the old UI**. |
| New UI is the default | **2.0.0** (after you OK it) | The new UI opens by default. The button goes the other way: **Use the old UI**. |
| Old UI removed | 2.1.0 (when you say so) | The old UI, its button, its settings key and every file only it uses are deleted. |

- The choice is kept in `settings.json` as `ui: "new"` (left out while it is `"old"`), so every browser tab and the
  next start agree. At 2.0.0 the app reads a new key instead, so everyone lands on the new UI once.
- **Switching reloads the page at the same address.** The address keeps the page, the repo, the folder and the
  branch; My Hub's type and filter text are carried over the reload. Everything in the Activity list runs in the server
  and carries on. Other open tabs follow at their next page change (they are not reloaded under you: see Proposal 9).
- Both UIs use the same pages' code, `hub`, `jobs` and `vast`, so every action behaves the same in both.

## Releases

- **1.14.0**: the preview. README section *The new look (preview)* with a screenshot, Lucide's ISC notice, the wiki's
  HF-Manager page (version line and a short section), the catalog synced.
- **1.15.0…**: your feedback from trying it.
- **2.0.0**: after your OK. The new UI is the default, the button reads **Use the old UI**, README and screenshots
  show the new look.
- **2.1.0**: when you say so. Delete `ui/old_frame.py`, the old CSS, the top bar, the switch and its settings key,
  and the old screenshots.
- **Design guide**, with 1.14.0: add the app to the NiceGUI row's "new look", and record **Pinned** (if you OK it) and
  the Activity card for apps whose jobs are a list.

## Proposals (accepted 2026-12-19)

<details>
<summary>The twelve proposals</summary>

1. **Two places, My Hub and vast.ai,** with the full rail (names shown), as in Model Library. Settings moves to the
   rail's foot. A repo's page is reached from My Hub and keeps My Hub marked current.
2. **Pinned repos in the rail:** your Favorites (the first 12), then up to five Recent ones, one click to open. They leave My Hub's
   chip row on wide windows. (The guide has no such list yet; it would add it.)
3. **The Activity card replaces the Activity button**, and the drawer becomes the 480px Activity panel. It **no longer
   opens by itself** when a job starts: the card shows the new job at once. (Today the drawer opens over the page each
   time a job starts; say if you want to keep that.)
4. **One disk meter**: free space on the drive of the download folder, read once a minute.
5. **The open box moves into the rail** as "Open a repo or URL", with Ctrl+K. It works as today.
6. **My Hub's four type tiles become the totals line** under the title, and the type toggle becomes chips with
   counts. Clicking a type still filters the table.
7. **A repo's toolbar shows the ticked-files actions only while files are ticked**, after "N ticked"; Upload stays the
   one primary.
8. **vast.ai gets three view tabs**: Send, Command prompt, Connection, with the attached instance and its Test /
   Browse files / Detach in the page header. Today all five sections are one long page.
9. **Switching looks asks first** when it would stop something on the page: a command running in the command prompt,
   an upload through the browser, unsaved text in the editor. Other open tabs switch at their next page change, not
   at once, for the same reason.
10. **Lucide icons in the new frame**, the PageHeaders and the toolbar; the icons in the tables' row menus and the
    dialogs were to follow in 1.15.0 (not done yet).
11. **Page size per browser** (localStorage); the look (old/new) in `settings.json`.
12. **Versions:** 1.14.0 preview, 2.0.0 default, 2.1.0 removal.

</details>

## The original plan

What was written before 1.14.0, kept as it was. "Today" means version 1.13.0.

<details>
<summary>Background: the app at 1.13.0 and what makes it different</summary>

Written 2026-12-19 against the RulZ Design Guide (GitHub copy `speedyrulz/RulZ-Design-Guide`, main of that day, with
the page-size rule and the new *The new look in NiceGUI* section from Model Library). The app then: version **1.13.0**,
a local web page made with NiceGUI 4 (Quasar), its own `--rz-*` CSS variables in the compact look (a 60px top bar,
14px text, Material icons, content 1400px wide at most). The preview ships in **1.14.0**.

This is the fifth app, and the second web app with a rail after Model Library 0.12.0. It can reuse what Model Library
built: the stylesheet scoped to `body.rz-new` and generated from `tokens.json`, the rail at 256 / 72px and the phone
bars, the page size by CSS `zoom` kept per browser, Lucide icons in the frame. Three things make it different:

- **It has several pages with their own addresses** (`/`, `/browse/…`, `/vast`, `/settings`), not tabs on one page.
  Each page draws the frame through `common.frame()`. That makes the switch simpler: the address already says where
  you are.
- **Its stylesheet is shared** (`ui.add_css(CSS, shared=True)`, added once for every page). The new look's rules are
  added per page, only in the new look, and scoped to `body.rz-new`.
- **Some work belongs to the open page**: a command running in the vast.ai command prompt is stopped when its page
  goes away, an upload through the browser is cut off, and an open text editor loses unsaved changes. Switching looks
  reloads the page, so it must ask first in those cases (Proposal 9).

</details>

<details>
<summary>What the app had before the new look</summary>

### What the app has today (nothing below is dropped)

| Where | What |
| --- | --- |
| Top bar | Mark and "HUGGINGFACE MANAGER" (a link to My Hub); **My Hub**, **vast.ai**, **Settings**; the open box ("Open repo / bucket / URL ...", Enter opens it); **Activity** (count badge); theme; the account (avatar menu: name, token name and role, **Settings**, **Open my profile on huggingface.co**) or **Add token** |
| Activity drawer (right, 400px) | Every job (uploads, downloads, moves, syncs…): title, time, progress, message, error, **Open folder** for a download; **Clear finished**; opens by itself when a new job starts |
| First start | **Choose your look** dialog (Dark or Light) |
| My Hub | **Namespace** (your account and organizations, or any username), the type toggle (All, Models, Datasets, Spaces, Buckets), **Filter by name**, refresh, **To vast.ai** (send the ticked repos, or add them to the transfer list), **New**; four type tiles with counts and sizes (click to filter); **Favorites** and **Recent** chips; the table (name with star, type, visibility, size, updated, stats; **Browse**, **Open on huggingface.co**, the row menu: favourite, send to vast.ai, add to transfer list, Rename / transfer, Make private / public, Duplicate, Delete); the welcome card without a token (**Add my token**, **Get a token on huggingface.co**) |
| Repo or bucket | Header: type, id with copy, badges, **Branch**, favourite, **Open on HF**, **Manage** (Rename / transfer, Change visibility, Create branch, Duplicate, Delete); **Files** and **History** tabs (not for buckets); toolbar: **Upload** (from this computer, drag & drop, push or sync a folder), **New folder**, **Download** (to the download folder or through the browser), **To vast.ai**, **Rename**, **Move**, **Copy**, **Copy to...**, **Delete**, filter, refresh; breadcrumbs with copy; the file table (name with LFS/Xet badges, size, Updated, Uploaded, row actions); the "new folder" note; footer; the history list |
| Dialogs | Upload (with the public-repo and overwrite warnings), model card upload, upload through the browser, Sync folder with bucket (preview, run), Push a whole folder, Rename, Move / Copy, Copy to, Delete, New folder, Create / Rename / Visibility / Duplicate / Delete repo, the file viewer and editor (1100px, Markdown, code, images; **Save changes**), the local file picker, the vast.ai folder picker, confirms |
| vast.ai | Intro line; **Instance** (attached instance with **Test**, **Browse files**, **Detach**; the instances on your account with **Attach**; refresh; *Connect with an ssh command instead*; *vast.ai API key and ssh key*); **Command prompt** (**Clear**, **Copy ssh command**, **Open terminal**, the output, the command line with history, **Run**, **Stop**); **Pick what to send** (paste ids or links, **Add**, search the Hub); **Transfer list** (**Clear**, **Send to vast.ai...**); **Transfers on the instance** (progress, **Cancel**, **Retry**, **Forget**) |
| Settings | **Hugging Face access token** (save & test, test, import from `hf auth login` / HF_TOKEN, remove; who you are, organizations, expiry and read-only notes); **Downloads** (download folder, browse); **Appearance & behaviour** (Look, show hidden files, repo dates, rows per page); **Server** (port, listen on, save) |

</details>

<details>
<summary>Steps 0 to 4: how it was planned</summary>

### Step 0: make the frame swappable (no visible change)

- `common.frame(active)` becomes the one switch: it reads the look and builds either the old frame (today's code,
  moved unchanged into `ui/old_frame.py`) or the new one (`ui/new/frame.py`). Both yield the same `PageLook` and give
  the page the same things: where to put its header, its content, and the Activity count.
- The pages keep their content. Where a page needs a different arrangement in the new look (a PageHeader, view tabs on
  vast.ai), it asks `frame.new_look` and branches there, without a copy of the page.
- The old look's stylesheet (`theme.CSS`) is not touched; a test pins its SHA-256 to 1.13.0's.
- The app has no page tests today (its tests cover `hub`, `vast`, jobs and helpers). Step 4 adds page tests with
  NiceGUI's `user_simulation` and a fake `hub`, for both looks.

### Step 1: tokens and page size (`ui/new/style.py`, `ui/design/tokens.json`)

- The guide's `tokens.json` (with `SOURCE.md`), and the new look's CSS generated from it at start, as in Model
  Library: the `--rz-*` names point at the `comfortable-*` values in both themes, Quasar's `--q-primary` and friends
  follow. Added per page with `ui.add_css`, only in the new look; every rule starts with `body.rz-new`.
- Type: 16px body, 14px captions (nothing under 14px), 22–34px titles; heights 40 / 48 / 58px; radii 10 / 12 / 16.
- **Page size**: `zoom` on `<html>`, 75% to 110% in 5% steps, **90%** by default, kept per browser
  (`localStorage`, `rulz-hf-manager.zoom`) and stored only when it is not 90%; set by a script in `<head>` before the
  page is drawn. The focus ring stays two screen pixels.

### Step 2: the controls

Quasar's controls get the new sizes through CSS scoped to the new look (as in Model Library): buttons 40 / 48px with
radius 10 / 12 and one solid primary per view, fields 48px, toggles and checkboxes, chips 40px, badges, tables with
52px rows, menus radius 12, dialogs radius 16, toasts at the bottom right. Focus only from the keyboard; a *Skip to
the page* link first. The file viewer's CodeMirror keeps its own colours (githubDark / githubLight).

### Step 3: the frame and the places

The app has two places today (My Hub and vast.ai) and Settings. A repo's page is not a place: you reach it from My
Hub, Favorites, Recent or the open box.

```
┌──────────────────────┬──────────────────────────────────────────────────────────────────────┐
│ R  Huggingface       │ My Hub                                     [To vast.ai] [New]         │
│    Manager           │ speedyrulz ▾ · 41 models · 3 datasets · 2 spaces · 1 bucket · 212 GB │
│                      ├──────────────────────────────────────────────────────────────────────┤
│ ▣ My Hub             │ [All] [Models 41] [Datasets 3] [Spaces 2] [Buckets 1]  ⌕ Filter      │
│ ☁ vast.ai            │ ┌──────────────────────────────────────────────────────────────────┐ │
│                      │ │ ☐ NAME                 TYPE   VISIBILITY  SIZE    UPDATED   …    │ │
│ PINNED               │ │ ☐ ★ me/portrait-lora   Model  private     2.1 GB  2 h ago   ⋮    │ │
│ ★ me/portrait-lora   │ │ ☐   me/captions        Dataset public     88 MB   3 days    ⋮    │ │
│ ★ me/train-bucket    │ │ …                                                                 │ │
│ ◷ org/base-model     │ └──────────────────────────────────────────────────────────────────┘ │
│                      │                                                                      │
│ ◔ Uploading 2 files  │                                                                      │
│   1.2 of 4.0 GB      │                                                                      │
│ ▮ F: 310 GB free     │                                                                      │
│ ⌕ Open a repo Ctrl K │                                                                      │
│ (●) @me   ☾  ⚙       │                                                                      │
└──────────────────────┴──────────────────────────────────────────────────────────────────────┘
```

- **Rail** (Proposal 1), 256px at 1240px and wider, 72px from 700 to 1239px, a top bar and a bottom bar under 700px,
  exactly as Model Library: the R mark with **Huggingface Manager**; the places **My Hub** and **vast.ai** (no count:
  the instance's transfers are read over ssh, only on the vast.ai page); **Pinned** (Proposal 2); the **Activity card**; the **download
  folder's meter**; **Open**; the foot.
- **Pinned** (Proposal 2): your Favorites, then up to five Recent repos, as rows with the type icon; the repo whose
  page is open is marked current. On the 72px rail and the phone they are left out (My Hub still shows them).
- **Activity card** (Proposal 3) replaces the Activity button: nothing running, it is left out; one job, its title,
  progress and message (jobs have no Cancel today, and none is added); several, "3 running" and the newest one's progress. A click opens the
  **Activity panel**: the same list as today, 480px over the right of the page, with **Clear finished**; Esc closes
  it.
- **The download folder's free space** as one meter (Proposal 4); red under 10% free.
- **Open** (Proposal 5): the open box moves into the rail as the guide's search, labelled **Open a repo or URL**, with
  Ctrl+K. It opens what you type, as today (`user/name`, a huggingface.co link, an `hf://` path); My Hub's own
  **Filter** stays on My Hub.
- **The foot**: the account (avatar and @name; its menu as today), the theme, **Settings**. Without a token the
  account is an **Add token** button.
- **PageHeader** on every page: title, one line under it, the page's actions at the right.
  - **My Hub**: title "My Hub"; under it the namespace picker and the totals (41 models · 3 datasets · … · 212 GB),
    which replace the four type tiles (Proposal 6); actions **New** (primary) and **To vast.ai**; refresh in the …
    menu. Under the header: the type chips with counts (All, Models, Datasets, Spaces, Buckets) and **Filter**; then
    the table at the full width. Favorites and Recent chips stay above the table on the phone only (the rail has
    them elsewhere).
  - **A repo or bucket**: a back link "My Hub" above the title; the type tile, the id with copy, the badges; actions
    **Branch**, favourite, **Open on HF**, **Manage** (…). View tabs **Files** and **History** (repos only). The
    toolbar keeps **Upload** as the one primary; **New folder**, **Download** and **To vast.ai** next to it; the
    actions on ticked files (**Rename**, **Move**, **Copy**, **Copy to...**, **Delete**) gather after "3 ticked" and
    show only while something is ticked (Proposal 7). Breadcrumbs, filter and the table as today.
  - **vast.ai** (Proposal 8): title "vast.ai"; under it the attached instance (name, GPU, state) or "No instance
    attached"; actions **Test**, **Browse files**, **Detach**. View tabs: **Send** (Pick what to send, Transfer list,
    Transfers on the instance, with counts), **Command prompt**, **Connection** (the instances on your account, the
    ssh command, the keys). It opens on **Connection** while no instance is attached, else on **Send**.
  - **Settings**: a page opened from the foot (it is one already). Its four sections stay cards: Hugging Face access
    token, Downloads, Appearance & behaviour, Server. **Appearance** gets the page size (a slider 75% to 110%) and
    **Back to the old UI**.
- **Dialogs** keep their content and get the new controls; the file viewer stays a large dialog (it edits text).
- **Short confirmations** (Copied id, Added to favorites) become toasts at the bottom right.
- **Help**: none today, and none added; the README and the wiki stay the help.

### Step 4: check it

- The old UI unchanged: its stylesheet pinned, every existing test passing.
- New tests (`user_simulation` with a fake `hub` and `vast`): the switch keeps the address, My Hub's type and filter;
  the switch asks first while a command runs, a browser upload runs or the editor has changes; the rail's places,
  Pinned and the current marks; the Activity card for one and several jobs, its panel and Esc; Open with Ctrl+K; My
  Hub's header and chips; a repo's view tabs and the ticked-files actions; vast.ai's view tabs and the tab it opens on;
  the page size stored only when not 90; Back to the old UI; the download folder's meter.
- In a real browser, both themes, at 1280, 1440 and 1920px wide and at 390 × 844, with the fake hub (demo repos and
  files, never your account, no token in view, no paths with your user name in screenshots).

</details>
