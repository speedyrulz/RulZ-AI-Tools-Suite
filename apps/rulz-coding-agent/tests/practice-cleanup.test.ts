// The 30-day clean-up of coding practice folders: an old run's folders go with each folder's project file, Undo
// snapshot (read-only git files included), backups and attachments; a recent run stays; a junction inside is removed
// as a link and what it points at survives; nothing outside the practice root is ever touched.
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, symlinkSync, utimesSync, writeFileSync, promises as fsp, type PathLike, type Stats } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { CLEANUP_FILE, cleanupPractice, forgetKeys, forgetProjectKey, insideRoot, PRACTICE_MAX_AGE_MS, removeInside, removeRunFolders, retryPendingForget, verifyDir, withWritable, type IdentityFs } from '../src/main/project/practiceCleanup'
import { projectKey } from '../src/main/project/store'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-cleanup-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }))
let n = 0
const DAY = 24 * 60 * 60 * 1000
const NOW = Date.now()
const RUN_A = '11111111-1111-4111-8111-111111111111'
const RUN_B = '22222222-2222-4222-8222-222222222222'

function setup() {
  const userData = join(base, `ud-${++n}`)
  const root = join(userData, 'coding-practice')
  mkdirSync(root, { recursive: true })
  /** A run folder with one task folder, opened once as a project: its project file, snapshot and backups exist. */
  const makeRun = (runId: string, ageDays: number): { runDir: string; task: string; key: string } => {
    const runDir = join(root, runId)
    const task = join(runDir, 'build-counter-1')
    mkdirSync(task, { recursive: true })
    writeFileSync(join(task, 'index.html'), '<p>Count: 0</p>')
    const key = projectKey(task)
    mkdirSync(join(userData, 'projects'), { recursive: true })
    writeFileSync(join(userData, 'projects', `${key}.json`), '{}')
    const objects = join(userData, 'snapshots', `${key}.git`, 'objects', 'ab')
    mkdirSync(objects, { recursive: true })
    const obj = join(objects, 'cdef')
    writeFileSync(obj, 'x')
    chmodSync(obj, 0o444)
    mkdirSync(join(userData, 'backups', key), { recursive: true })
    writeFileSync(join(userData, 'backups', key, 'b.txt'), 'b')
    mkdirSync(join(userData, 'attachments', key), { recursive: true })
    const t = (NOW - ageDays * DAY) / 1000
    utimesSync(runDir, t, t)
    return { runDir, task, key }
  }
  return { userData, root, makeRun }
}

describe('practice folder clean-up', () => {
  it('deletes an old run folder with its project file, snapshot, backups and attachments; keeps a recent one', async () => {
    const { userData, root, makeRun } = setup()
    const old = makeRun(RUN_A, 31)
    const fresh = makeRun(RUN_B, 2)
    // Another project's data is never touched.
    writeFileSync(join(userData, 'projects', 'someone-else.json'), '{}')
    const gone = await cleanupPractice({ userData, practiceRoot: root, now: NOW })
    expect([...gone]).toEqual([RUN_A])
    expect(existsSync(old.runDir)).toBe(false)
    expect(existsSync(join(userData, 'projects', `${old.key}.json`))).toBe(false)
    expect(existsSync(join(userData, 'snapshots', `${old.key}.git`))).toBe(false)
    expect(existsSync(join(userData, 'backups', old.key))).toBe(false)
    expect(existsSync(join(userData, 'attachments', old.key))).toBe(false)
    expect(existsSync(fresh.task)).toBe(true)
    expect(existsSync(join(userData, 'projects', `${fresh.key}.json`))).toBe(true)
    expect(existsSync(join(userData, 'snapshots', `${fresh.key}.git`))).toBe(true)
    expect(existsSync(join(userData, 'projects', 'someone-else.json'))).toBe(true)
  })

  it('goes by the run\'s start when the saved runs know it, not the folder\'s time', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    const gone = await cleanupPractice({ userData, practiceRoot: root, now: NOW, startedAt: (id) => (id === RUN_A ? NOW - PRACTICE_MAX_AGE_MS - DAY : undefined) })
    expect([...gone]).toEqual([RUN_A])
    expect(existsSync(r.runDir)).toBe(false)
  })

  it('removes a junction inside as a link: what it points at survives', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 40)
    const outside = join(base, `precious-${n}`)
    mkdirSync(outside)
    writeFileSync(join(outside, 'keep.txt'), 'keep me')
    symlinkSync(outside, join(r.task, 'link-out'), 'junction')
    const t = (NOW - 40 * DAY) / 1000
    utimesSync(r.runDir, t, t)
    await cleanupPractice({ userData, practiceRoot: root, now: NOW })
    expect(existsSync(r.runDir)).toBe(false)
    expect(readFileSync(join(outside, 'keep.txt'), 'utf8')).toBe('keep me')
  })

  it('a junction as a run folder is removed as a link, never followed', async () => {
    const { userData, root } = setup()
    const outside = join(base, `precious-run-${n}`)
    mkdirSync(join(outside, 'build-counter-1'), { recursive: true })
    writeFileSync(join(outside, 'build-counter-1', 'keep.txt'), 'keep me')
    const link = join(root, RUN_A)
    symlinkSync(outside, link, 'junction')
    // lstat of a link gives the link's own time: make the run look old through the saved runs.
    await cleanupPractice({ userData, practiceRoot: root, now: NOW, startedAt: () => 0 })
    expect(existsSync(link)).toBe(false)
    expect(readFileSync(join(outside, 'build-counter-1', 'keep.txt'), 'utf8')).toBe('keep me')
  })

  it('never touches a path outside the root', async () => {
    const { root } = setup()
    const outside = join(base, `outside-${n}`)
    mkdirSync(outside)
    writeFileSync(join(outside, 'keep.txt'), 'keep')
    await expect(removeInside(root, outside)).rejects.toThrow(/not inside/)
    await expect(removeInside(root, join(root, '..', `outside-${n}`))).rejects.toThrow(/not inside/)
    await expect(removeInside(root, root)).rejects.toThrow(/not inside/)
    expect(readFileSync(join(outside, 'keep.txt'), 'utf8')).toBe('keep')
    // Through a link inside the root: the parent's real path leads out, so it is refused.
    const link = join(root, 'link')
    symlinkSync(outside, link, 'junction')
    await expect(removeInside(root, join(link, 'keep.txt'))).rejects.toThrow(/leads out/)
    expect(existsSync(join(outside, 'keep.txt'))).toBe(true)
    await expect(removeRunFolders(join(root, '..'), root, '..')).rejects.toThrow()
    expect(existsSync(outside)).toBe(true)
  })

  it('a root that is itself a link is left alone', async () => {
    const userData = join(base, `ud-link-${++n}`)
    mkdirSync(userData)
    const outside = join(base, `real-root-${n}`)
    mkdirSync(join(outside, RUN_A), { recursive: true })
    symlinkSync(outside, join(userData, 'coding-practice'), 'junction')
    const gone = await cleanupPractice({ userData, practiceRoot: join(userData, 'coding-practice'), now: NOW, startedAt: () => 0 })
    expect(gone.size).toBe(0)
    expect(existsSync(join(outside, RUN_A))).toBe(true)
  })

  it('a missing root is fine', async () => {
    const gone = await cleanupPractice({ userData: base, practiceRoot: join(base, 'none-here'), now: NOW })
    expect(gone.size).toBe(0)
  })

  it('knows inside from outside, case ignored on Windows only', () => {
    if (process.platform === 'win32') {
      expect(insideRoot('C:\\Data\\coding-practice', 'c:\\data\\Coding-Practice\\x\\y', 'win32')).toBe(true)
      expect(insideRoot('C:\\Data\\coding-practice', 'C:\\Data\\coding-practice-2\\x', 'win32')).toBe(false)
      expect(insideRoot('C:\\Data\\coding-practice', 'D:\\Data\\coding-practice\\x', 'win32')).toBe(false)
    }
    // Elsewhere, folders that differ in case are different folders.
    expect(insideRoot('/data/Root', '/data/Root/x', 'linux')).toBe(true)
    expect(insideRoot('/data/Root', '/data/root/x', 'linux')).toBe(false)
    expect(insideRoot('/data/Root', '/data/Root-2/x', 'linux')).toBe(false)
    expect(insideRoot('C:\\Data\\Root', 'c:\\data\\root\\x', 'win32')).toBe(true)
  })

  it('Remove refuses a practice root or a run folder that is a link, and deletes nothing through it', async () => {
    const userData = join(base, `ud-rootlink-${++n}`)
    mkdirSync(userData)
    const outside = join(base, `real-root-rm-${n}`)
    mkdirSync(join(outside, RUN_A, 'build-counter-1'), { recursive: true })
    writeFileSync(join(outside, RUN_A, 'build-counter-1', 'keep.txt'), 'keep')
    symlinkSync(outside, join(userData, 'coding-practice'), 'junction')
    await expect(removeRunFolders(userData, join(userData, 'coding-practice'), RUN_A)).rejects.toThrow(/is a link/)
    expect(existsSync(join(outside, RUN_A, 'build-counter-1', 'keep.txt'))).toBe(true)
    // A run folder that is a link.
    const { userData: ud2, root } = setup()
    const target = join(base, `real-run-${n}`)
    mkdirSync(target)
    writeFileSync(join(target, 'keep.txt'), 'keep')
    symlinkSync(target, join(root, RUN_B), 'junction')
    await expect(removeRunFolders(ud2, root, RUN_B)).rejects.toThrow(/is a link/)
    expect(existsSync(join(target, 'keep.txt'))).toBe(true)
  })

  it('deletes the recorded project data even when the folder is gone already', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    rmSync(r.runDir, { recursive: true, force: true })
    await removeRunFolders(userData, root, RUN_A, { keys: [{ key: r.key, folder: r.task }] })
    expect(existsSync(join(userData, 'projects', `${r.key}.json`))).toBe(false)
    expect(existsSync(join(userData, 'snapshots', `${r.key}.git`))).toBe(false)
  })

  it('project data that could not be deleted (a locked snapshot) is noted and deleted at the next start', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 40)
    // The snapshot is locked this time.
    const locked = async (_ud: string, key: string): Promise<void> => {
      throw new Error(`snapshots/${key}.git is in use`)
    }
    await cleanupPractice({ userData, practiceRoot: root, now: NOW, forget: locked })
    expect(existsSync(r.runDir)).toBe(false)
    expect(existsSync(join(userData, 'snapshots', `${r.key}.git`))).toBe(true)
    expect(JSON.parse(readFileSync(join(userData, CLEANUP_FILE), 'utf8'))).toEqual({ v: 2, items: [{ key: r.key, folder: r.task }] })
    // The next start: the lock is gone.
    expect(await retryPendingForget(userData, root, forgetProjectKey)).toEqual([])
    expect(existsSync(join(userData, 'snapshots', `${r.key}.git`))).toBe(false)
    expect(existsSync(join(userData, 'projects', `${r.key}.json`))).toBe(false)
    expect(existsSync(join(userData, CLEANUP_FILE))).toBe(false)
  })
})

describe('practice clean-up: second review fixes', () => {
  /** A Stats stand-in for the identity check. */
  const stat = (ino: number, kind: 'dir' | 'link' | 'file' = 'dir'): Stats =>
    ({ dev: 1, ino, isDirectory: () => kind === 'dir', isSymbolicLink: () => kind === 'link' }) as unknown as Stats

  it('checks a folder\'s identity before each operation in it: a folder swapped for a link or another folder is left alone', async () => {
    const root = process.platform === 'win32' ? 'C:\\ud\\coding-practice' : '/ud/coding-practice'
    const dir = join(root, 'run', 'task')
    const io = (now: Stats | null, real: string | null): IdentityFs => ({
      lstat: async () => {
        if (!now) throw Object.assign(new Error('gone'), { code: 'ENOENT' })
        return now
      },
      realpath: async () => {
        if (!real) throw Object.assign(new Error('gone'), { code: 'ENOENT' })
        return real
      }
    })
    await expect(verifyDir(dir, stat(7), root, io(stat(7), dir))).resolves.toBeUndefined()
    // Another folder now (new inode), a link, a file, or nothing there.
    await expect(verifyDir(dir, stat(7), root, io(stat(8), dir))).rejects.toThrow(/changed while it was being deleted/)
    await expect(verifyDir(dir, stat(7), root, io(stat(7, 'link'), dir))).rejects.toThrow(/changed/)
    await expect(verifyDir(dir, stat(7), root, io(stat(7, 'file'), dir))).rejects.toThrow(/changed/)
    await expect(verifyDir(dir, stat(7), root, io(null, dir))).rejects.toThrow(/changed/)
    // The same inode, but its real path leads somewhere else (a parent above it was swapped for a link) or out of the root.
    await expect(verifyDir(dir, stat(7), root, io(stat(7), join(root, 'elsewhere')))).rejects.toThrow(/changed/)
    const out = process.platform === 'win32' ? 'C:\\Users\\owner\\project' : '/home/owner/project'
    await expect(verifyDir(out, stat(7), root, io(stat(7), out))).rejects.toThrow(/changed/)
  })

  it('a run folder swapped while its data was being deleted is left alone', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    const moved = join(base, `moved-${n}`)
    // The swap happens during the (slow) data deletes: the run folder is now another folder with the owner's files.
    const swap = async (): Promise<void> => {
      renameSync(r.runDir, moved)
      mkdirSync(r.runDir)
      writeFileSync(join(r.runDir, 'keep.txt'), 'keep')
    }
    await expect(removeRunFolders(userData, root, RUN_A, { forget: swap })).rejects.toThrow(/changed while it was being deleted/)
    expect(readFileSync(join(r.runDir, 'keep.txt'), 'utf8')).toBe('keep')
  })

  it('an old run whose whole folder is gone still has its recorded data deleted; recent and finished runs are left', async () => {
    const { userData, root, makeRun } = setup()
    const old = makeRun(RUN_A, 40)
    const fresh = makeRun(RUN_B, 2)
    rmSync(old.runDir, { recursive: true, force: true })
    rmSync(fresh.runDir, { recursive: true, force: true })
    const RUN_C = '33333333-3333-4333-8333-333333333333'
    writeFileSync(join(userData, 'projects', 'cccccccccccccccc.json'), '{}')
    const gone = await cleanupPractice({
      userData,
      practiceRoot: root,
      now: NOW,
      runs: () => [
        { id: RUN_A, startedAt: NOW - 40 * DAY, keys: [{ key: old.key, folder: old.task }], done: false },
        { id: RUN_B, startedAt: NOW - 2 * DAY, keys: [{ key: fresh.key, folder: fresh.task }], done: false },
        { id: RUN_C, startedAt: NOW - 40 * DAY, keys: [{ key: 'cccccccccccccccc', folder: join(root, RUN_C, 'x-1') }], done: true }
      ]
    })
    expect([...gone]).toEqual([RUN_A])
    expect(existsSync(join(userData, 'projects', `${old.key}.json`))).toBe(false)
    expect(existsSync(join(userData, 'snapshots', `${old.key}.git`))).toBe(false)
    expect(existsSync(join(userData, 'projects', `${fresh.key}.json`))).toBe(true)
    expect(existsSync(join(userData, 'projects', 'cccccccccccccccc.json'))).toBe(true)
  })

  for (const which of ['lstat', 'realpath'] as const) {
    it(`a ${which} that fails (not "not there") keeps the key for the next start instead of counting it deleted`, async () => {
      const { userData, root, makeRun } = setup()
      const r = makeRun(RUN_A, 1)
      const projects = join(userData, 'projects')
      const real = fsp[which].bind(fsp) as (p: string) => Promise<unknown>
      const spy = vi.spyOn(fsp, which).mockImplementation((async (p: PathLike) => {
        if (String(p).toLowerCase().includes(projects.toLowerCase())) throw Object.assign(new Error('access denied'), { code: 'EPERM' })
        return real(String(p))
      }) as never)
      try {
        expect(await forgetKeys(userData, root, [{ key: r.key, folder: r.task }])).toEqual([r.key])
      } finally {
        spy.mockRestore()
      }
      expect(existsSync(join(projects, `${r.key}.json`))).toBe(true)
      expect(JSON.parse(readFileSync(join(userData, CLEANUP_FILE), 'utf8'))).toEqual({ v: 2, items: [{ key: r.key, folder: r.task }] })
      // Next start, the error is gone: deleted, and the note too.
      expect(await retryPendingForget(userData, root)).toEqual([])
      expect(existsSync(join(projects, `${r.key}.json`))).toBe(false)
      expect(existsSync(join(userData, CLEANUP_FILE))).toBe(false)
    })
  }

  it('deletes by a key (now, or from the retry file) only when it is its practice folder\'s: never the owner\'s data', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    const ownerFolder = join(base, `owner-${n}`)
    const ownerKey = projectKey(ownerFolder)
    writeFileSync(join(userData, 'projects', `${ownerKey}.json`), '{"owner":true}')
    // Given directly: an owner's key under a practice folder's name, the owner's folder itself, a folder too deep.
    expect(
      await forgetKeys(userData, root, [
        { key: ownerKey, folder: r.task },
        { key: ownerKey, folder: ownerFolder },
        { key: projectKey(join(r.task, 'deeper')), folder: join(r.task, 'deeper') }
      ])
    ).toEqual([])
    expect(existsSync(join(userData, 'projects', `${ownerKey}.json`))).toBe(true)
    // An edited retry file: the bad entries are dropped from it, never deleted by; the good one is deleted.
    writeFileSync(join(userData, CLEANUP_FILE), JSON.stringify({ v: 2, items: [{ key: ownerKey, folder: r.task }, { key: ownerKey, folder: ownerFolder }, { key: r.key, folder: r.task }] }))
    expect(await retryPendingForget(userData, root)).toEqual([])
    expect(existsSync(join(userData, 'projects', `${ownerKey}.json`))).toBe(true)
    expect(existsSync(join(userData, 'projects', `${r.key}.json`))).toBe(false)
    expect(existsSync(join(userData, CLEANUP_FILE))).toBe(false)
    // An older file of bare keys can't be checked: ignored.
    writeFileSync(join(userData, CLEANUP_FILE), JSON.stringify({ v: 1, keys: [ownerKey] }))
    expect(await retryPendingForget(userData, root)).toEqual([])
    expect(existsSync(join(userData, 'projects', `${ownerKey}.json`))).toBe(true)
  })
})

describe('practice clean-up: third review fixes', () => {
  it('a data folder (backups) that is a junction is never deleted through; the other folders still are', async () => {
    const { userData, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    const outside = join(base, `outside-backups-${n}`)
    renameSync(join(userData, 'backups'), outside)
    symlinkSync(outside, join(userData, 'backups'), 'junction')
    await expect(forgetProjectKey(userData, r.key)).rejects.toThrow(/backups.*is a link/)
    expect(readFileSync(join(outside, r.key, 'b.txt'), 'utf8')).toBe('b')
    expect(existsSync(join(userData, 'projects', `${r.key}.json`))).toBe(false)
    expect(existsSync(join(userData, 'snapshots', `${r.key}.git`))).toBe(false)
  })

  it('the retry after clearing read-only checks the folder again first', async () => {
    const calls: string[] = []
    const eperm = Object.assign(new Error('read-only'), { code: 'EPERM' })
    const fn = async (): Promise<void> => {
      calls.push('delete')
      if (calls.length === 1) throw eperm
    }
    await withWritable('x', fn, async () => void calls.push('check'), async () => void calls.push('chmod'))
    expect(calls).toEqual(['delete', 'chmod', 'check', 'delete'])
    // The folder changed meanwhile: no second delete.
    calls.length = 0
    await expect(
      withWritable(
        'x',
        fn,
        async () => {
          calls.push('check')
          throw new Error('changed while it was being deleted')
        },
        async () => void calls.push('chmod')
      )
    ).rejects.toThrow(/changed/)
    expect(calls).toEqual(['delete', 'chmod', 'check'])
  })

  it('deleting a run checks the practice root against the folder first seen, not a fresh look', async () => {
    const { root, makeRun } = setup()
    const r = makeRun(RUN_A, 1)
    const other = join(base, `other-root-${n}`)
    mkdirSync(other)
    // Stats of another folder stand for "the root was swapped since the start".
    await expect(removeInside(root, r.runDir, { rootSt: lstatSync(other) })).rejects.toThrow(/changed while it was being deleted/)
    expect(existsSync(r.task)).toBe(true)
    await removeInside(root, r.runDir, { rootSt: lstatSync(root) })
    expect(existsSync(r.runDir)).toBe(false)
  })

  it('the start-up clean-up leaves the open project\'s folder alone', async () => {
    const { userData, root, makeRun } = setup()
    const r = makeRun(RUN_A, 40)
    const gone = await cleanupPractice({ userData, practiceRoot: root, now: NOW, openProject: () => r.task })
    expect(gone.size).toBe(0)
    expect(existsSync(r.task)).toBe(true)
    expect(existsSync(join(userData, 'projects', `${r.key}.json`))).toBe(true)
  })
})
