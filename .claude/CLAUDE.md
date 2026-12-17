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

## Cloud sessions

A cloud session's GitHub access may only allow pushing its own branch. That is enough now: tags and the wiki are
pushed by the workflows above. If auto-tag says RELEASE_TAG_TOKEN is missing, tell the owner (the tag exists but no
release was built).
