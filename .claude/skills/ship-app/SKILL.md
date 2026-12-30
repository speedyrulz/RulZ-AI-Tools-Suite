---
name: ship-app
description: Take a finished change to an app or the launcher in this repository to its release - version files, Android versionCode, wiki entry, catalog README, pull request, merge, and the check that the release came out. Use when a change to an app's code is ready to ship or the user says to ship or release an app.
---

# Ship an app

`.claude/ship.json` has the rules and the owner's standing approval; its `notes` and the app's own `notes` win over this
page. Work only from a branch or worktree off `origin/main`, never from uncommitted work of another session.

Below, `APP` is the app's id in ship.json (`python .claude/skills/ship-app/bump.py list`). On Windows without `python3`,
use `python`.

## 1. Test

Run the app's own tests (the step for it in `.github/workflows/apps.yml`; `npm run typecheck && npm test` in the root for
the launcher). Do not go on with red tests. If rental code changed, have the `rental-safety-reviewer` agent read the diff.
For RulzTrainer also: `vast-compat-guard` when SaladCloud work or a shared cloud file changed, `trainer-screen-checker` when
a screen changed.
GPU runs and rentals need the owner's yes first.

## 2. Pages

1. **App README**, if what the user sees changed.
2. **Wiki**: `python .claude/skills/ship-app/bump.py APP` names the pages. Put the new version on top of the list on the
   app's home page (**Recent versions** or **What's new**), in the style of the entries there: what the user notices, what
   was measured, what was not tested. The launcher's list is in `wiki/Settings-and-Launcher-Updates.md`. Keep the page's
   line endings (`git ls-files --eol wiki/PAGE.md`). A new page is linked from `_Sidebar.md`. The wiki is public: no
   personal details, local paths or datasets.
3. **Catalog**: only if the app's README or icon changed, `python tools/sync_catalog.py APP` (needs Pillow). It changes
   `catalog/`, which belongs to the launcher, so the launcher gets a version too.

## 3. Version, last

New feature: raise the minor version. Fix: the patch version. Then:

```bash
git fetch origin main                                   # another session may have taken the number
git log --oneline HEAD..origin/main -- apps/FOLDER
python .claude/skills/ship-app/bump.py APP 1.2.3        # all version files; versionCode + 1 for Android
```

## 4. Pull request and merge

- Stage by name and look at `git diff --cached --stat`: only your files, no other app's wiki pages.
- Title: `<App> X.Y.Z: <what changed>`.
- Wait for every check, then merge with a merge commit. If only the number must change, let the running checks finish first.

## 5. Look whether it came out

After the merge, `auto-tag.yml` pushes the tag and starts the build. With `gh api`:

```bash
gh api repos/speedyrulz/RulZ-AI-Tools-Suite/git/ref/tags/APP-v1.2.3 --jq .ref
gh api repos/speedyrulz/RulZ-AI-Tools-Suite/releases/tags/APP-v1.2.3 --jq '.assets[].name'
```

Compare the files with `release.expectAssets` in ship.json (an empty list: none are expected). The launcher's tag is
`v1.2.3`. Push a tag by hand only when the Auto tag run failed.

In the last message, give the version and the release link, and say what was never tried with a real model, GPU or phone.
