# Instructions for Claude

## Shipping: always merge, release and update the wiki

Read `.claude/ship.json` before finishing any change in this repository and follow it. It holds the owner's standing
approval and the exact steps (`approval.default: "auto"`):

1. Open a pull request against `main`, wait for CI, and **merge it yourself** with a merge commit once every check is
   green and there is no merge conflict. Do not ask first. Do not merge while CI is red or still running: fix the
   failure. Never skip, disable or weaken a test to get green.
2. **Release**: bump the changed app's version in the pull request (`version` in ship.json lists the files). The
   merge does the rest: `.github/workflows/auto-tag.yml` sees the bump on main and pushes the tag on the merge commit
   (`{id}-v{version}`, e.g. `rulz-trainer-v3.32.0`; the launcher uses `v{version}`), and CI builds and publishes the
   release. Check that the tag appeared; push it by hand only if the run failed.
3. **Wiki**: update the app's pages in the `wiki/` folder of the same pull request (or a follow-up one).
   `.github/workflows/wiki-sync.yml` copies every changed file in `wiki/` to the GitHub wiki on merge. Keep each page's
   own line endings (`wiki/** -text`), stage pages by name only, no `git add -A` / `commit -a`. Never edit the wiki on
   github.com: the next sync of that page overwrites it.

**A version-only renumber does not need the full checks again.** CI skips an app's tests when the same code, its
version number aside, already passed them (`.github/scripts/tested_before.py`; skipped checks count as green). So:

- If checks are running and only the version number has to change, let them finish, then push the renumber: a push to
  a pull request cancels its running checks, and an app whose checks did not finish leaves nothing to reuse.
- Renumber last, just before merging.
- Merging `main` in when it changed the same app's code is a real change and is tested again.
- A pass is remembered for 7 days. An app whose tests name its current version is always tested again.
- To force the tests, re-run all jobs ("Re-run failed jobs" keeps the skips).

## Cloud sessions

A cloud session's GitHub access may only allow pushing its own branch. That is enough now: tags and the wiki are
pushed by the workflows above.

## Hooks

Two hooks in `.claude/hooks` check every Bash and PowerShell command (tests: `tests/claudeHooks.test.ts`):

- `gpu-approval.mjs` asks the owner before a command that rents or starts a vast.ai machine, or trains, renders or
  measures on a GPU. A new command line that does one of these goes into its list. It cannot see what an app or script
  does inside, so ask first there too.
- `no-sweeping-add.mjs` refuses `git add -A`, `git add .`, `git add wiki` and `git commit -a`: stage files by name.
