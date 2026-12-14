// The 30-day clean-up of coding practice folders: an old run's folders go with each folder's project file, Undo
// snapshot (read-only git files included), backups and attachments; a recent run stays; a junction inside is removed
// as a link and what it points at survives; nothing outside the practice root is ever touched.
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { cleanupPractice, insideRoot, PRACTICE_MAX_AGE_MS, removeInside, removeRunFolders } from '../src/main/project/practiceCleanup'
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

  it('knows inside from outside, case ignored', () => {
    expect(insideRoot('C:\\Data\\coding-practice', 'c:\\data\\Coding-Practice\\x\\y')).toBe(true)
    expect(insideRoot('C:\\Data\\coding-practice', 'C:\\Data\\coding-practice-2\\x')).toBe(false)
    expect(insideRoot('C:\\Data\\coding-practice', 'D:\\Data\\coding-practice\\x')).toBe(false)
  })
})
