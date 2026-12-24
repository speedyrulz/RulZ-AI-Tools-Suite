import { describe, expect, it } from 'vitest'
import { gitRollback, gitUpdate, type GitTools } from '../src/main/gitVersions'

const URL = 'https://github.com/o/r.git'

/**
 * Records every command. `codes` gives the exit code of a command by its text (default 0); `answers` what `git -C
 * <folder> <args>` prints, by the arguments' text (null for a failure).
 */
function tools(codes: Record<string, number> = {}, answers: Record<string, string | null> = {}): { t: GitTools; ran: string[]; asked: string[]; logs: string[] } {
  const ran: string[] = []
  const asked: string[] = []
  const logs: string[] = []
  const t: GitTools = {
    run: async (step) => {
      const text = step.join(' ')
      ran.push(text)
      return codes[text] ?? 0
    },
    capture: async (args) => {
      const text = args.join(' ')
      asked.push(text)
      return text in answers ? answers[text] : text === SYMREF ? 'refs/heads/app/x' : ''
    },
    log: (line) => logs.push(line)
  }
  return { t, ran, asked, logs }
}

const FETCH = ['git remote set-url origin ' + URL, 'git remote set-branches origin app/x', 'git fetch --progress origin']
const MERGE = 'git merge --ff-only origin/app/x'
const ANCESTOR = 'git merge-base --is-ancestor HEAD origin/app/x'
const UPSTREAM = 'git branch --set-upstream-to=origin/app/x'
const SHALLOW = 'rev-parse --is-shallow-repository'
const STATUS = 'status --porcelain --untracked-files=no'
const SYMREF = 'symbolic-ref -q HEAD'
const TAGS = 'tag --points-at HEAD'
const HEAD = 'rev-parse HEAD'
const SHA = 'a'.repeat(40)
const LSREMOTE = 'ls-remote origin refs/tags/app-src-v4.0.0'
/** The answers for a HEAD that is the commit of the launcher's tag app-src-v4.0.0 on origin. */
const ON_TAG = { [SHALLOW]: 'true', [TAGS]: 'app-src-v4.0.0', [HEAD]: SHA, [LSREMOTE]: `${SHA}\trefs/tags/app-src-v4.0.0` }

describe('gitUpdate', () => {
  it('fast-forwards a full clone, as it always has', async () => {
    const { t, ran } = tools({}, { [SHALLOW]: 'false' })
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toEqual([...FETCH, MERGE, UPSTREAM])
  })

  it('fails a full clone that cannot fast-forward, and never resets it (its commits may be the owner\'s)', async () => {
    const { t, ran } = tools({ [MERGE]: 128 }, { [SHALLOW]: 'false' })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow('git merge failed (local changes in the folder?)')
    expect(ran.some((c) => c.includes('reset'))).toBe(false)
  })

  it('fast-forwards a shallow clone that is behind the branch', async () => {
    const { t, ran } = tools({}, { [SHALLOW]: 'true' })
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toEqual([...FETCH, ANCESTOR, MERGE, UPSTREAM])
  })

  it('moves a shallow clone that is not behind the branch (a rolled-back folder) with fetch --depth 1 and reset --keep', async () => {
    const { t, ran, asked } = tools({ [ANCESTOR]: 1 }, ON_TAG)
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toEqual([...FETCH, ANCESTOR, 'git fetch --progress --depth 1 origin app/x', 'git reset --keep origin/app/x', UPSTREAM])
    expect(asked).toContain(STATUS)
  })

  it("accepts an annotated tag: origin's peeled line names HEAD", async () => {
    const { t, ran } = tools({ [ANCESTOR]: 1 }, { ...ON_TAG, [LSREMOTE]: `${'b'.repeat(40)}\trefs/tags/app-src-v4.0.0\n${SHA}\trefs/tags/app-src-v4.0.0^{}` })
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toContain('git reset --keep origin/app/x')
  })

  it('does not trust a local tag that origin does not have, or has at another commit', async () => {
    for (const listed of ['', null, `${'b'.repeat(40)}\trefs/tags/app-src-v4.0.0`]) {
      const { t, ran } = tools({ [ANCESTOR]: 1 }, { ...ON_TAG, [LSREMOTE]: listed })
      await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow(/commits that are not on the app's branch/)
      expect(ran.some((c) => c.includes('reset') || c.includes('--depth'))).toBe(false)
    }
  })

  it('stops on a merge-base error (exit code other than 0 and 1) instead of going on to the reset', async () => {
    const { t, ran } = tools({ [ANCESTOR]: 128 }, ON_TAG)
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow(/Couldn't compare C:\\app.*exit code 128/)
    expect(ran).toEqual(FETCH.concat(ANCESTOR))
  })

  it('does the same when the fast-forward of a shallow clone is refused', async () => {
    const { t, ran } = tools({ [MERGE]: 128 }, { [SHALLOW]: 'true' })
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toEqual([...FETCH, ANCESTOR, MERGE, 'git fetch --progress --depth 1 origin app/x', 'git reset --keep origin/app/x', UPSTREAM])
  })

  it('refuses to move a shallow clone with local changes to tracked files', async () => {
    const { t, ran } = tools({ [ANCESTOR]: 1 }, { ...ON_TAG, [STATUS]: ' M run_webui.bat' })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow('Local changes in C:\\app')
    expect(ran.some((c) => c.includes('reset') || c.includes('--depth'))).toBe(false)
  })

  it("refuses to move a shallow clone whose HEAD is neither behind the branch nor a source tag's commit (the owner's own commits)", async () => {
    const { t, ran } = tools({ [ANCESTOR]: 1 }, { [SHALLOW]: 'true', [TAGS]: 'v-something\nother-tag' })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow(/commits that are not on the app's branch/)
    expect(ran.some((c) => c.includes('reset') || c.includes('--depth'))).toBe(false)
  })

  it('refuses a detached HEAD before changing anything', async () => {
    const { t, ran } = tools({}, { [SYMREF]: null })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow(/not on a branch.*Check out app\/x/)
    expect(ran).toEqual(['git rev-parse HEAD'])
  })

  it("says that git can't read the folder instead of calling its HEAD detached", async () => {
    const { t, ran } = tools({ 'git rev-parse HEAD': 128 }, { [SYMREF]: null })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow("Git can't read C:\\app. See the log")
    expect(ran).toEqual(['git rev-parse HEAD'])
  })

  it('stops at a failed fetch', async () => {
    const { t, ran } = tools({ [FETCH[2]]: 1 }, { [SHALLOW]: 'true' })
    await expect(gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')).rejects.toThrow('git fetch failed')
    expect(ran).toEqual(FETCH)
  })

  it('treats git that cannot say whether the clone is shallow like a full clone', async () => {
    const { t, ran } = tools({}, { [SHALLOW]: null })
    await gitUpdate(t, 'C:\\app', URL, 'app/x', 'app-src-v')
    expect(ran).toEqual([...FETCH, MERGE, UPSTREAM])
  })
})

describe('gitRollback', () => {
  it('fetches the source tag at depth 1 and resets to it with --keep', async () => {
    const { t, ran, asked } = tools()
    await gitRollback(t, 'C:\\app', URL, 'app-src-v1.2.0', 'app/x')
    expect(asked).toEqual([SYMREF, STATUS])
    expect(ran).toEqual([
      'git remote set-url origin ' + URL,
      'git fetch --progress --depth 1 origin tag app-src-v1.2.0',
      'git reset --keep app-src-v1.2.0'
    ])
  })

  it('refuses a detached HEAD before changing anything', async () => {
    const { t, ran } = tools({}, { [SYMREF]: null })
    await expect(gitRollback(t, 'C:\\app', URL, 'app-src-v1.2.0', 'app/x')).rejects.toThrow(/not on a branch/)
    expect(ran).toEqual(['git rev-parse HEAD'])
  })

  it('refuses before any change when tracked files have local changes', async () => {
    const { t, ran } = tools({}, { [STATUS]: ' M install.bat\nM  README.md' })
    await expect(gitRollback(t, 'C:\\app', URL, 'app-src-v1.2.0', 'app/x')).rejects.toThrow(/^Local changes in C:\\app;/)
    expect(ran).toEqual([])
  })

  it("refuses when git can't say whether there are local changes", async () => {
    const { t, ran } = tools({}, { [STATUS]: null })
    await expect(gitRollback(t, 'C:\\app', URL, 'app-src-v1.2.0', 'app/x')).rejects.toThrow(/Couldn't check C:\\app/)
    expect(ran).toEqual([])
  })

  it('stops when the tag cannot be fetched (not reset to anything)', async () => {
    const { t, ran } = tools({ 'git fetch --progress --depth 1 origin tag app-src-v1.2.0': 128 })
    await expect(gitRollback(t, 'C:\\app', URL, 'app-src-v1.2.0', 'app/x')).rejects.toThrow('git fetch failed')
    expect(ran.some((c) => c.includes('reset'))).toBe(false)
  })
})
