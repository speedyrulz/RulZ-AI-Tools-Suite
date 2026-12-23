// The git commands behind a source app's update and its rollback to an older release. The commands are run through
// `GitRun`, so a test can record them instead of starting git.

/** Runs one command in the install folder (and logs it); resolves with its exit code. */
export type GitRun = (step: string[]) => Promise<number>
/** Runs `git -C <folder> <args>` and gives its trimmed output, or null when it fails. */
export type GitCapture = (args: string[]) => Promise<string | null>

export interface GitTools {
  run: GitRun
  capture: GitCapture
  log: (line: string) => void
}

/** What a failed step says, as the update has always said it. */
function failed(step: string[]): Error {
  return new Error(`${step.slice(0, 2).join(' ')} failed (local changes in the folder?). See the log for details.`)
}

async function runOrThrow(t: GitTools, step: string[]): Promise<void> {
  if ((await t.run(step)) !== 0) throw failed(step)
}

/** Refuses to go on while a tracked file has local changes (untracked ones, like the venv, are kept either way). */
export async function refuseLocalChanges(t: GitTools, folder: string): Promise<void> {
  const changes = await t.capture(['status', '--porcelain', '--untracked-files=no'])
  if (changes === null) throw new Error(`Couldn't check ${folder} for local changes (git status failed). See the log for details.`)
  if (changes) {
    throw new Error(`Local changes in ${folder}; undo or save them (git stash) first, then try again. Files you added yourself are kept.`)
  }
}

/**
 * Refuses a folder whose HEAD is detached, before anything is changed: `git branch --set-upstream-to` at the end of an
 * update fails on it, after the files have already moved. A folder git can't read at all (it belongs to another Windows
 * user, or .git is damaged) gives no answer either: it is told apart, and git's own reason goes to the log.
 */
export async function refuseDetachedHead(t: GitTools, folder: string, branch: string): Promise<void> {
  if (!(await t.capture(['symbolic-ref', '-q', 'HEAD']))) {
    if ((await t.run(['git', 'rev-parse', 'HEAD'])) !== 0) throw new Error(`Git can't read ${folder}. See the log for git's reason.`)
    throw new Error(`The folder ${folder} is not on a branch (HEAD is detached). Check out ${branch} in it first, then try again.`)
  }
}

/**
 * Brings a git install up to the app's branch. Also moves clones of the app's old repository over: its branch here
 * continues that history commit for commit, so they fast-forward. Afterwards a plain `git pull` in the folder works too.
 *
 * Installs are `--depth 1` clones. After a rollback the folder's HEAD is an older shallow commit, and then the
 * fast-forward can fail on the shallow history. In a shallow clone that cannot fast-forward (HEAD is not behind the
 * branch head, or the merge refuses) the branch is fetched at depth 1 and the folder is moved to it with `git reset
 * --keep`, which keeps untracked files and stops when a tracked file has local changes. A full clone is never reset:
 * its commits could be the owner's own, so it keeps the fast-forward and its error. Even a shallow clone is moved
 * only when its HEAD is the launcher's own history: behind the branch, or the commit of a source tag the launcher
 * fetched (`sourceTagPrefix`, "<id>-src-v"). A local tag alone proves nothing (anyone can make one), so the tag is
 * checked against origin: it must be there and name HEAD's commit (launcherTagAtHead). Anything else may hold the
 * owner's commits, and reset would drop them from the branch, so it is refused.
 */
export async function gitUpdate(t: GitTools, folder: string, url: string, branch: string, sourceTagPrefix: string): Promise<void> {
  await refuseDetachedHead(t, folder, branch)
  for (const step of [
    ['git', 'remote', 'set-url', 'origin', url],
    ['git', 'remote', 'set-branches', 'origin', branch],
    ['git', 'fetch', '--progress', 'origin']
  ]) {
    await runOrThrow(t, step)
  }
  const merge = ['git', 'merge', '--ff-only', `origin/${branch}`]
  const shallow = (await t.capture(['rev-parse', '--is-shallow-repository'])) === 'true'
  if (!shallow) {
    await runOrThrow(t, merge)
  } else {
    // Exit 0: HEAD is an ancestor, 1: it is not. Anything else is an error, which says nothing about the history.
    const code = await t.run(['git', 'merge-base', '--is-ancestor', 'HEAD', `origin/${branch}`])
    if (code !== 0 && code !== 1) {
      throw new Error(`Couldn't compare ${folder} with the branch ${branch} (git merge-base failed, exit code ${code}). See the log for details.`)
    }
    const behind = code === 0
    if (!behind || (await t.run(merge)) !== 0) {
      if (!behind && !(await launcherTagAtHead(t, sourceTagPrefix))) {
        throw new Error(
          `${folder} has commits that are not on the app's branch (${branch}), so the launcher won't move it. ` +
            'Save them somewhere else or check out the branch yourself, then try again.'
        )
      }
      t.log('The folder is a shallow clone that cannot fast-forward; moving it to the branch instead.')
      await refuseLocalChanges(t, folder)
      await runOrThrow(t, ['git', 'fetch', '--progress', '--depth', '1', 'origin', branch])
      await runOrThrow(t, ['git', 'reset', '--keep', `origin/${branch}`])
    }
  }
  await runOrThrow(t, ['git', 'branch', `--set-upstream-to=origin/${branch}`])
}

/**
 * Whether HEAD is the commit of one of the launcher's source tags: a local tag with the prefix points at HEAD and
 * origin has that tag at the same commit (a lightweight tag's own line, or an annotated tag's peeled "^{}" line).
 */
export async function launcherTagAtHead(t: GitTools, sourceTagPrefix: string): Promise<boolean> {
  const head = (await t.capture(['rev-parse', 'HEAD']))?.trim().toLowerCase()
  if (!head) return false
  const tags = ((await t.capture(['tag', '--points-at', 'HEAD'])) ?? '')
    .split(/\r?\n/)
    .map((x) => x.trim())
    .filter((x) => x.startsWith(sourceTagPrefix))
  for (const tag of tags) {
    const listed = await t.capture(['ls-remote', 'origin', `refs/tags/${tag}`])
    for (const line of (listed ?? '').split(/\r?\n/)) {
      const [sha, ref] = line.trim().split(/\s+/)
      if ((ref === `refs/tags/${tag}` || ref === `refs/tags/${tag}^{}`) && sha?.toLowerCase() === head) return true
    }
  }
  return false
}

/**
 * Moves a git install to the release's source tag (a tag on the split branch, see sourceTagFor): the tag is fetched at
 * depth 1, as the install itself was cloned, and the folder is moved to it with `git reset --keep`.
 */
export async function gitRollback(t: GitTools, folder: string, url: string, sourceTag: string, branch: string): Promise<void> {
  await refuseDetachedHead(t, folder, branch)
  await refuseLocalChanges(t, folder)
  await runOrThrow(t, ['git', 'remote', 'set-url', 'origin', url])
  await runOrThrow(t, ['git', 'fetch', '--progress', '--depth', '1', 'origin', 'tag', sourceTag])
  await runOrThrow(t, ['git', 'reset', '--keep', sourceTag])
}
