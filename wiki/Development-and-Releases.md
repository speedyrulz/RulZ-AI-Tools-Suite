# Development and Releases

How to run the launcher from source, where its code lives, and how the apps are released. You only need this page
if you want to change the launcher or an app; to use them, see [Home](Home).

## Run the launcher from source

Double-click `install.bat` (needs Node.js 22 or newer), then `run.bat`. `run.bat dev` starts it with hot reload, and
`run.bat build` rebuilds it first.

<details>
<summary>More details</summary>

`install.bat` runs `npm install`, downloads Electron's runtime (Electron fetches it lazily, so a plain
`npm install` is not enough) and builds the launcher once. The same steps by hand:

```
npm install
node node_modules/electron/install.js   # first time only: downloads Electron
npm run dev          # run with hot reload
npm test             # unit tests (catalog, README handling, versions, command lines, archives)
npm run typecheck
npm run build:win    # installer in dist/RulZ-AI-Tools-Suite-Setup-<version>.exe
```

Dev runs (`npm run dev` and `npm start`) show the READMEs and screenshots in your local `catalog/` folder and skip
the ones cached from GitHub, so your edits show. Set `RULZ_CATALOG_CACHE=1` to use the cache anyway.

</details>

## Where things are

The app list is in `src/shared/catalog.ts`, each app's screenshots and README copy in `catalog/<app id>/`, and the
apps' own source in `apps/`.

<details>
<summary>More details</summary>

| Part | Where |
| --- | --- |
| The app list: names, descriptions, how each installs and launches | `src/shared/catalog.ts` |
| Screenshots, icons and a README copy for each app | `catalog/<app id>/` |
| Install, update, launch, uninstall, shortcuts | `src/main/apps.ts`, `src/main/shortcuts.ts` |
| GitHub releases and downloads | `src/main/github.ts`, `src/main/download.ts`, `src/main/archive.ts` |
| Requirement checks and winget installs | `src/main/requirements.ts` |
| The launcher updating itself | `src/main/selfUpdate.ts` |
| READMEs and screenshots fetched from GitHub | `src/main/catalogCache.ts` |
| UI (React + Tailwind) | `src/renderer/src/` |
| Workflows: the window, the launcher's side and the runner | `src/renderer/src/flow/`, `src/main/flow.ts`, `src/runner/`; rules in `docs/workflow-runner.md` and `docs/job-contract.md` |
| Maintenance checks and Rentals | `src/main/healthCheck.ts`, `src/main/rentals.ts` |
| Job notifications, Send to, settings backup | `src/main/jobNews.ts`, `src/main/sendTo.ts`, `src/main/settingsBackup.ts`; rules in `docs/job-notes-contract.md`, `docs/send-to-contract.md` and `docs/settings-backup.md` |
| The phone apps' download QR codes (the newest release of each of the four) | `src/main/phoneApp.ts`, `src/renderer/src/components/PhoneAppQr.tsx` |
| Logo and icon generation from `assets/logo-source.webp` | `tools/make_logo.py` |
| How the screenshots were made (demo content only) and how to make them again | `tools/screenshots/` |
| The apps' source | `apps/` |
| App builds and releases; the source apps' branches | `.github/workflows/apps.yml`, `.github/workflows/app-branches.yml` |
| Launcher builds and releases | `.github/workflows/ci.yml`, `.github/workflows/release.yml` |

</details>

## Who runs the tests

GitHub's own runners come first. When more than 5 workflow runs are waiting, the *Apps* workflow sends up to two test
jobs at a time to the owner's own Windows runners. It keeps releases, builds and pull requests from forks on GitHub's.

<details>
<summary>More details</summary>

- Only the tests of RulZ AI Trainer, Music Trainer and LLM Trainer can go there. They run on the CPU, with a Python, home
  folder and temp folder of their own.
- `.github/scripts/pick_runners.py` picks them in the *plan* job, which itself waits for one of GitHub's runners.
- Repository variables (*Settings > Secrets and variables > Actions > Variables*): `LOCAL_RUNNERS` = `off` stops it, and
  `LOCAL_RUNNERS_QUEUE` sets how many waiting runs are still fine.
- The workflow cannot see whether those PCs are on. If a job waits for one that is off, cancel the run and re-run its failed
  jobs: a re-run always uses GitHub's runners.
- A fork can change the workflow in its own pull request, so the repository must require approval for all outside
  contributors (*Settings > Actions > General*). Read a fork's changes to `.github` before approving its run.
- The PC needs the labels `self-hosted`, `Windows` and `X64`, plus Git and PowerShell 7 (`pwsh`).

</details>

## Releasing an app

Raise the version in the app's source and merge it. GitHub Actions (`.github/workflows/auto-tag.yml`) tags the merge
commit with the app's name and version, such as `image-organizer-v1.3.0`, then builds the app and publishes the release,
where the launcher finds it.

<details>
<summary>More details</summary>

Each merge gets its own *Auto tag* run, so merges seconds apart are all tagged. Only if that run failed, push the tag on the merge commit by hand:

```
git tag image-organizer-v1.3.0 <merge commit>
git push origin image-organizer-v1.3.0
```

The tag prefixes are `rulz-trainer-v`, `music-trainer-v`, `llm-trainer-v`, `trainer-optimizer-v`, `training-captioner-v`,
`image-preparer-v`, `hf-manager-v`, `model-library-v`, `image-organizer-v`, `image-tournament-v`,
`rulz-image-crawler-v`, `image-grid-v`, `pose-match-v`, `clip-extractor-v`, `llm-suite-v`, `coding-agent-v`, `comfyui-launcher-v`,
`model-merger-v`, `rulz-studio-v` (RulZ Render), `file-manager-v`, `workflow-to-bucket-v`, `quantization-optimizer-v`,
`coding-agent-android-v`, `writer-android-v`, `studio-android-v` and `comfyui-android-remote-v`. The launcher's own releases use plain `v1.2.3`
tags and are the only ones marked *Latest*.

- **Push app tags one at a time.** GitHub starts no workflow for any of them when more than three tags arrive in one
  push.
- **Every push to `main` and every pull request builds each app whose folder changed**
  (`.github/workflows/apps.yml`; all of them when that file changed), so a broken build shows up before it is tagged.
  The tag has to match the version in the app's source, or the build stops.
- **Apps installed from source** get a release with the change notes and no files: installs still come from the
  app's branch (see below).
- **The launcher** gets a `v<version>` tag the same way: `release.yml` builds the installer and attaches it to the
  release. It does not compare the tag with `package.json`, so set the same version in `package.json` and
  `package-lock.json` first.

</details>

## The Android apps

The four phone apps are released like the other apps. The launcher's QR codes switch to the new APK by themselves.

| App | Tag | APK |
| --- | --- | --- |
| RulZ Coding Agent for Android | `coding-agent-android-v<version>` | `RulZ-Agent-<version>.apk` |
| RulZ Writer for Android | `writer-android-v<version>` | `RulZ-Writer-<version>.apk` |
| RulZ Render for Android | `studio-android-v<version>` | `RulZ-Render-<version>.apk` |
| RulZ ComfyUI Android Remote | `comfyui-android-remote-v<version>` | `RulZ-ComfyUI-Remote-<version>.apk` |

<details>
<summary>More details</summary>

- The version of the first three is in `package.json` and, as `versionName`, in `android/app/build.gradle`; the build stops if the two
  differ. Raise `versionCode` in the same file by 1 as well.
- RulZ ComfyUI Android Remote has its version only in `app/build.gradle.kts` (`versionName` and `versionCode`).
- The APKs are signed with the debug key in the
  `ANDROID_DEBUG_KEYSTORE` repository secret so a new APK installs over the copy already on a phone.
- The launcher looks for the newest release of each when it starts, every 30 minutes and on **Check for updates**,
  and its QR codes point at that release's APK.

</details>

## Apps installed from source

RulZ AI Trainer, RulZ Music Trainer, RulZ LLM Trainer, RulZ AI Trainer Optimizer, Rulz Training Captioner, RulZ Image Crawler,
RulZ Image Preparer, RulZ Huggingface Manager, RulZ Model Library, RulZ Pose and Body Match, RulZ Workflow to Bucket Helper
and RulZ Model Quantization Optimizer install with `git clone` from a branch that holds just their folder, and update with
`git pull`.

<details>
<summary>More details</summary>

The branches are `app/rulz-trainer`, `app/music-trainer`, `app/llm-trainer`, `app/trainer-optimizer`, `app/training-captioner`,
`app/rulz-image-crawler`, `app/image-preparer`, `app/hf-manager`, `app/model-library`, `app/pose-match`,
`app/workflow-to-bucket` and `app/quantization-optimizer`.
`.github/workflows/app-branches.yml` rebuilds them from `main` with `git subtree split` on every change. It also gives
each release a source tag (such as `rulz-trainer-src-v4.123.2`), which **Other versions** in the launcher installs from;
`auto-tag.yml` starts it after tagging a release of one of these apps.

The older apps were imported from their own repositories with their full history (those repositories are archived),
so the branch continues the old repository commit for commit and copies cloned from there update with a
fast-forward. The launcher switches such copies over to the branch on their next update. Apps that started in the
suite have branches that start at their first commit here. RulZ Model Quantization Optimizer was imported as one
squashed commit (`git subtree add --squash`), so its branch starts at that commit. The squash names a commit of the
repository it came from, which the suite does not have, so `app-branches.yml` splits that app with `--ignore-joins`.

Without Git, the launcher downloads the latest source as a zip instead.

</details>

## Adding an app

Put its source in `apps/<folder>/`, add it to `src/shared/catalog.ts`, give it a build in the workflows, copy its
README into `catalog/` and add 2–4 screenshots.

<details>
<summary>More details</summary>

1. Put its source in `apps/<folder>/` (to keep an existing repository's history:
   `git subtree add --prefix=apps/<folder> <url> <branch>`; with `--squash`, also give the app `--ignore-joins`
   in `app-branches.yml`, or its split fails).
2. Add an entry to `src/shared/catalog.ts`. `install.kind` is `zip` (a portable zip on its latest release),
   `installer` (an NSIS setup .exe on its latest release) or `source` (its `app/<id>` branch plus setup commands),
   and `launch.target` is the program to start, relative to the install folder. `launch.options` adds switches to
   the app's page, each setting environment variables for the Launch button while it is on.
3. Add a build for it to `.github/workflows/apps.yml`: its tag prefix in the tag list, its folder in the list of
   apps in the *plan* job, an entry in the *Describe the app* step (`kind` is `source`, `python`, `dotnet`,
   `electron` or `android`) and, if the version is not read from a `package.json`, a line in *Read the version in the
   source*. A source app goes in `app-branches.yml` too.
4. Add it to `tools/sync_catalog.py` (and `tools/make_app_icons.py`, which makes its icon), then run
   `npm run sync-catalog` to copy its README, README images and icon into `catalog/<id>/`.
5. Put 2–4 screenshots in `catalog/<id>/screenshots/` (`01-…` is the card thumbnail).
6. List it in the suite's root `README.md`: a row in the app table as `[Name](apps/<folder>)` with a **Guide** link,
   and its backticked tag prefix (such as ``model-library-v``) in the tag-prefix line. A per-app test such as
   `tests/model-library.test.ts` checks both, and that the workflows and the tools above list the app.
7. Give it a page in this wiki and a section in `_Sidebar.md`. Edit pages in the
   repository's `wiki/` folder: *Wiki sync* publishes them on merge, and overwrites changes made on the wiki itself.
8. Run `npm test` before you push: the tests check the catalog, the README and the workflows.

</details>

## How READMEs and screenshots reach users

The launcher fetches changed READMEs and screenshots from the `catalog/` folder on GitHub's `main` branch, so a
merged change reaches users without a launcher release. After changing an app's README, run
`npm run sync-catalog` and merge the result.

<details>
<summary>More details</summary>

At startup (and on **Check for updates**), at most every 30 minutes, the launcher asks GitHub for the catalog's file
list (two API requests), downloads only the READMEs, README images, screenshots and icons that differ from its
bundled copy, checks each against git's hash and keeps them in `%APPDATA%\RulZ AI Tools Suite\catalog-cache`.
Offline, it shows what it has. A launcher update clears the cache, since the new bundled copy is at least as new.

Only what is in `catalog/` is picked up, which is why `npm run sync-catalog` matters. Users can turn it off with
**Get the latest READMEs and screenshots from GitHub** in [Settings](Settings-and-Launcher-Updates).

</details>
