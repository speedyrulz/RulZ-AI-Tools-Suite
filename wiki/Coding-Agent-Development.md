# Development

Needs [Node.js](https://nodejs.org) 22.12 or newer.

```
npm install
node node_modules/electron/install.js   # first time only: Electron downloads its binary lazily
npm run dev          # run with hot reload
npm test             # unit tests
npm run test:e2e     # builds, then drives the app with Playwright against a mock RulZ server
npm run typecheck
npm run build:win    # installer → dist/RulZ-Coding-Agent-Setup-<version>.exe
```

## Real-model check

This needs RulZ LLM Suite serving a model. It builds a to-do app, adds dark mode, undoes it, and writes `test-results/real-model.md`:

```
$env:RULZ_REAL = '1'; npx vitest run --config vitest.e2e.config.ts real-model
```

Add `$env:RULZ_REAL_REA = '1'` to also run the REA check, which needs REA set up in RulZ LLM Suite.

## Layout

| Folder | What's there |
| --- | --- |
| `src/main` | Electron main process: agent loop (`agent/`), RulZ client (`rulz/`), projects and Undo (`project/`), tool servers (`mcp/`), PDF reading (`pdf/`), phone access (`remote/`), Save to GitHub (`github/`), settings |
| `src/renderer` | React UI: pages, components (including `ModelSettings.tsx`), stores |
| `src/shared` | Types, defaults and IPC channels shared by both |
| `tests` | Unit tests, e2e tests and the mock RulZ server (`tests/helpers/mockRulz.ts`) |

## Releases

The desktop app lives in `apps/rulz-coding-agent` of the suite repository. The Android app is released separately (see [Android app](#android-app) below).

**Merging a new `version` to `main` makes the release**, so merge a version bump only when you want one:

1. The **Auto tag** workflow (`.github/workflows/auto-tag.yml`) pushes the tag `coding-agent-v<version>` (for example `coding-agent-v0.18.1`) and starts the suite's **Apps** workflow (`.github/workflows/apps.yml`). Pushing the tag by hand does the same.
2. The Apps workflow type-checks, runs the unit tests and builds the installer.
3. It attaches the installer to a GitHub Release in the suite repository, which is where the launcher downloads it from.

The tag's version must match `version` in `package.json`, or the release stops.

## Android app

[RulZ Coding Agent for Android](Coding-Agent-Android-App) is in `apps/rulz-coding-agent-android` (React, Tailwind and zustand in a Capacitor shell). Building the APK needs Node.js 22 or newer, Java 21 and the Android SDK (platform 36 and build-tools; Android Studio installs them).

```
npm install
npm run dev          # the app in a desktop browser at http://127.0.0.1:5199
npm test
npm run typecheck
npm run android:apk  # builds the web part, syncs it into android/, and runs Gradle
npm run sync-shared  # copies src/shared from the desktop app
```

The debug APK is `android/app/build/outputs/apk/debug/app-debug.apk`. To try the phone app against a computer app on the same machine, start RulZ Coding Agent with `RULZ_AGENT_REMOTE_HOST=127.0.0.1` so phone access listens there, and add the computer as `127.0.0.1`.

To release, raise `version` in `package.json` and `package-lock.json`, `versionName` in `android/app/build.gradle`, and `versionCode` there by one, then merge to `main`. The **Auto tag** workflow pushes the tag `coding-agent-android-v<version>`, and the **Apps** workflow checks the version, runs the tests, builds the APK and attaches it to a GitHub Release as `RulZ-Agent-<version>.apk`. See [Development and Releases](Development-and-Releases).
