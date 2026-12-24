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
  await fetchBranch(t, folder, url, branch)
  const merge = ['git', 'merge', '--ff-only', `origin/${branch}`]
  if (!(await isShallow(t))) {
    await runOrThrow(t, merge)
  } else {
    const behind = await isBehind(t, folder, branch)
    if (!behind || (await t.run(merge)) !== 0) {
      if (!behind) await refuseOwnCommits(t, folder, branch, sourceTagPrefix)
      t.log('The folder is a shallow clone that cannot fast-forward; moving it to the branch instead.')
      await refuseLocalChanges(t, folder)
      await runOrThrow(t, ['git', 'fetch', '--progress', '--depth', '1', 'origin', branch])
      await runOrThrow(t, ['git', 'reset', '--keep', `origin/${branch}`])
    }
  }
  await runOrThrow(t, ['git', 'branch', `--set-upstream-to=origin/${branch}`])
}

/** Points origin at the app's repository and branch and fetches it. Changes nothing the app uses. */
async function fetchBranch(t: GitTools, folder: string, url: string, branch: string): Promise<void> {
  await refuseDetachedHead(t, folder, branch)
  for (const step of [
    ['git', 'remote', 'set-url', 'origin', url],
    ['git', 'remote', 'set-branches', 'origin', branch],
    ['git', 'fetch', '--progress', 'origin']
  ]) {
    await runOrThrow(t, step)
  }
}

async function isShallow(t: GitTools): Promise<boolean> {
  return (await t.capture(['rev-parse', '--is-shallow-repository'])) === 'true'
}

/** Whether HEAD is an ancestor of the fetched branch. */
async function isBehind(t: GitTools, folder: string, branch: string): Promise<boolean> {
  // Exit 0: HEAD is an ancestor, 1: it is not. Anything else is an error, which says nothing about the history.
  const code = await t.run(['git', 'merge-base', '--is-ancestor', 'HEAD', `origin/${branch}`])
  if (code !== 0 && code !== 1) {
    throw new Error(`Couldn't compare ${folder} with the branch ${branch} (git merge-base failed, exit code ${code}). See the log for details.`)
  }
  return code === 0
}

function ownCommits(folder: string, branch: string): Error {
  return new Error(
    `${folder} has commits that are not on the app's branch (${branch}), so the launcher won't move it. ` +
      'Save them somewhere else or check out the branch yourself, then try again.'
  )
}

async function refuseOwnCommits(t: GitTools, folder: string, branch: string, sourceTagPrefix: string): Promise<void> {
  if (!(await launcherTagAtHead(t, sourceTagPrefix))) throw ownCommits(folder, branch)
}

/** An update whose commit is fetched and which nothing known stands in the way of: only the files have to be moved. */
export interface GitPlan {
  /** The commit the folder is at now, and the one it is moved to. */
  head: string
  commit: string
  shallow: boolean
  behind: boolean
}

/**
 * The first half of gitUpdate, for an app that is still open: everything that needs the network or can refuse. The app's
 * files stay as they are. Any local change is refused here (gitUpdate lets git decide), because by the time git would
 * decide the app is closed.
 */
export async function gitPrepare(t: GitTools, folder: string, url: string, branch: string, sourceTagPrefix: string): Promise<GitPlan> {
  await refuseLocalChanges(t, folder)
  await fetchBranch(t, folder, url, branch)
  const shallow = await isShallow(t)
  const behind = await isBehind(t, folder, branch)
  if (!behind) {
    if (!shallow) throw ownCommits(folder, branch)
    await refuseOwnCommits(t, folder, branch, sourceTagPrefix)
    await runOrThrow(t, ['git', 'fetch', '--progress', '--depth', '1', 'origin', branch])
  }
  const head = await t.capture(['rev-parse', 'HEAD'])
  const commit = await t.capture(['rev-parse', `origin/${branch}`])
  if (!head || !commit) throw new Error(`Git can't read ${folder}. See the log for git's reason.`)
  await refuseFilesInTheWay(t, folder, head, commit)
  return { head, commit, shallow, behind }
}

/** Git moves nothing when the new version brings a file that is already there and is not git's: found while the app is open. */
async function refuseFilesInTheWay(t: GitTools, folder: string, head: string, commit: string): Promise<void> {
  const unknown = (): Error => new Error(`Couldn't check ${folder} for files in the way of the update. See the log for details.`)
  const added = await t.capture(['diff', '--name-only', '--no-renames', '--diff-filter=A', '-z', head, commit])
  if (added === null) throw unknown()
  const names = added.split('\0').filter(Boolean)
  const found: string[] = []
  // In parts: a command line has a limited length.
  for (let i = 0; i < names.length; i += 100) {
    // Ignored files don't count: git replaces those.
    const there = await t.capture(['--literal-pathspecs', 'ls-files', '--others', '--exclude-standard', '-z', '--', ...names.slice(i, i + 100)])
    if (there === null) throw unknown()
    found.push(...there.split('\0').filter(Boolean))
  }
  if (!found.length) return
  const more = found.length > 3 ? ` and ${found.length - 3} more` : ''
  throw new Error(`The new version brings files that you already have in ${folder}: ${found.slice(0, 3).join(', ')}${more}. Move or rename yours first, then try again.`)
}

/** The second half: moves the folder to the commit that was fetched, whatever the branch is at by now. No network. */
export async function gitApply(t: GitTools, folder: string, branch: string, plan: GitPlan): Promise<void> {
  const merge = ['git', 'merge', '--ff-only', plan.commit]
  if (!plan.shallow) {
    await runOrThrow(t, merge)
  } else if (!plan.behind || (await t.run(merge)) !== 0) {
    t.log('The folder is a shallow clone that cannot fast-forward; moving it to the branch instead.')
    await refuseLocalChanges(t, folder)
    await runOrThrow(t, ['git', 'reset', '--keep', plan.commit])
  }
  await runOrThrow(t, ['git', 'branch', `--set-upstream-to=origin/${branch}`])
}

/** After a gitApply that failed: the folder is certainly as it was before (same commit, no tracked file changed). */
export async function gitUntouched(t: GitTools, plan: GitPlan): Promise<boolean> {
  return (await t.capture(['rev-parse', 'HEAD'])) === plan.head && (await t.capture(['status', '--porcelain', '--untracked-files=no'])) === ''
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
