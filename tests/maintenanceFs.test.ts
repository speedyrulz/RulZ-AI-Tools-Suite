import { spawn } from 'node:child_process'
import { lstat, mkdir, mkdtemp, realpath, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import { GB, JOBS_RUNNING, type CleanupContext, type Install } from '@shared/maintenance'
import type { AppView, InstalledInfo } from '@shared/types'
import { CleanupSession, CONFIRM_TTL_MS, parentIsPlain } from '../src/main/cleanup'
import { folderSize, measureAll, measureInstall } from '../src/main/diskUse'
import { checkAll, guard, mapLimit, realDeps, runPythonProbe, type HealthDeps } from '../src/main/healthCheck'
import { Maintenance } from '../src/main/maintenance'
import { killTreeAndWait, TREE_LIST_TIMEOUT_MS } from '../src/main/process'

let root: string
beforeEach(async () => {
  // The real path of the temp folder (no short 8.3 names), so the "no link in the path" check sees a plain tree.
  root = await mkdtemp(join(await realpath(tmpdir()), 'rulz-maint-'))
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

async function file(path: string, bytes: number): Promise<void> {
  await mkdir(join(path, '..'), { recursive: true })
  await writeFile(path, Buffer.alloc(bytes, 1))
}

describe('folderSize', () => {
  it('adds up files in nested folders', async () => {
    await file(join(root, 'a.bin'), 100)
    await file(join(root, 'sub', 'b.bin'), 250)
    await file(join(root, 'sub', 'deeper', 'c.bin'), 1000)
    expect(await folderSize(root)).toBe(1350)
  })

  it('counts a missing folder as nothing', async () => {
    expect(await folderSize(join(root, 'nope'))).toBe(0)
  })

  it('does not follow a junction, also one that points back up the tree', async () => {
    const big = join(root, 'elsewhere')
    await file(join(big, 'huge.bin'), 50_000)
    const tree = join(root, 'tree')
    await file(join(tree, 'small.bin'), 10)
    await symlink(big, join(tree, 'link-to-big'), 'junction')
    await symlink(tree, join(tree, 'link-to-self'), 'junction')
    const link = await lstat(join(tree, 'link-to-big'))
    expect(link.isSymbolicLink()).toBe(true)
    const size = await folderSize(tree)
    // The 10-byte file plus the links themselves, never the 50,000 bytes behind one of them.
    expect(size).toBeGreaterThanOrEqual(10)
    expect(size).toBeLessThan(5_000)
  })

  it('counts a link given as the root as the link only', async () => {
    const big = join(root, 'elsewhere')
    await file(join(big, 'huge.bin'), 50_000)
    const link = join(root, 'link')
    await symlink(big, link, 'junction')
    expect(await folderSize(link)).toBeLessThan(5_000)
  })

  it('reports progress and stops when cancelled', async () => {
    for (let i = 0; i < 30; i++) await file(join(root, `d${i}`, 'f.bin'), 1)
    let seen = 0
    await folderSize(root, { onEntries: (n) => (seen += n) })
    expect(seen).toBe(60)
    const abort = new AbortController()
    abort.abort()
    expect(await folderSize(root, { signal: abort.signal })).toBe(0)
  })

  it('keeps going over a big tree without holding its files (a few thousand files)', async () => {
    // Its own copy of the folder: if this test ever times out, its loop must not write into the next test's folder.
    const here = root
    for (let d = 0; d < 20; d++) for (let f = 0; f < 150; f++) await file(join(here, `d${d}`, `f${f}`), 2)
    expect(await folderSize(here)).toBe(20 * 150 * 2)
  }, 60_000)
})

describe('measureInstall and measureAll', () => {
  it('splits an install folder into program, environment, models, outputs and other', async () => {
    await file(join(root, 'run.bat'), 10)
    await file(join(root, 'pkg', 'code.py'), 20)
    await file(join(root, '.venv', 'Lib', 'x.py'), 400)
    await file(join(root, 'models', 'w.safetensors'), 8000)
    await file(join(root, 'output', 'a.png'), 300)
    await file(join(root, 'datasets', 'img.png'), 50)
    expect(await measureInstall(root)).toEqual({ program: 30, venv: 400, models: 8000, outputs: 300, other: 50 })
    expect(await measureInstall(join(root, 'nope'))).toBeNull()
  })

  it('counts an install folder that is itself a link as the link only', async () => {
    const real = join(root, 'RealInstall')
    await file(join(real, 'models', 'w.bin'), 70_000)
    const link = join(root, 'LinkedInstall')
    await symlink(real, link, 'junction')
    const sizes = (await measureInstall(link))!
    expect(sizes.models).toBe(0)
    expect(sizes.program).toBeLessThan(5_000)
    const report = await measureAll([{ appId: 'a', name: 'A', dir: link }], {}, root)
    expect(report?.apps[0].total).toBeLessThan(5_000)
  })

  it('measures installs and caches, skips an install whose folder is gone, and gives nothing when cancelled', async () => {
    const app = join(root, 'App')
    await file(join(app, 'a.bin'), 100)
    await file(join(app, 'models', 'm.bin'), 900)
    const hf = join(root, 'hf')
    await file(join(hf, 'blob'), 5000)
    const progress = vi.fn()
    const report = await measureAll(
      [
        { appId: 'a', name: 'App', dir: app },
        { appId: 'gone', name: 'Gone', dir: join(root, 'Gone') }
      ],
      { HF_HOME: hf, TORCH_HOME: join(root, 'no-torch'), LOCALAPPDATA: join(root, 'no-local') },
      join(root, 'home'),
      { onProgress: progress, now: () => 42 }
    )
    expect(report?.measuredAt).toBe(42)
    expect(report?.apps).toEqual([{ appId: 'a', name: 'App', dir: app, total: 1000, program: 100, venv: 0, models: 900, outputs: 0, other: 0 }])
    expect(report?.caches.map((c) => [c.id, c.bytes])).toEqual([
      ['huggingface', 5000],
      ['pip', null],
      ['torch', null]
    ])
    expect(progress).toHaveBeenCalled()
    expect(progress.mock.calls.at(-1)![0].files).toBeGreaterThan(0)

    const abort = new AbortController()
    abort.abort()
    expect(await measureAll([{ appId: 'a', name: 'App', dir: app }], {}, root, { signal: abort.signal })).toBeNull()
  })
})

describe('Clean up on real folders', () => {
  let installs: Install[]
  let busy: boolean
  let clock: number
  let jx: boolean
  let session: CleanupSession
  let trash: ReturnType<typeof vi.fn<(p: string) => Promise<void>>>
  const pip = () => join(root, 'Local', 'pip', 'Cache')
  const app = (n: string) => join(root, 'Apps', n)
  const ctx = (over: Partial<CleanupContext> = {}): CleanupContext => ({ installs, realDirs: [], pipCache: pip(), anyBusy: () => busy, ...over })
  const env = (): Record<string, string> => ({ LOCALAPPDATA: join(root, 'Local') })
  const list = (c = ctx()) => session.list(c, env(), join(root, 'home'), (id) => id.toUpperCase())

  beforeEach(async () => {
    busy = false
    clock = 1_000
    jx = false
    trash = vi.fn(async (_p: string) => undefined)
    // "jx" makes every parent look like it is behind a link.
    session = new CleanupSession({ trash, now: () => clock, realpath: async (p) => (jx ? join(p, 'elsewhere') : p) })
    installs = [
      { appId: 'a', dir: app('A'), managed: true },
      { appId: 'b', dir: app('B'), managed: true }
    ]
    await file(join(app('A'), 'keep.txt'), 1)
    await file(join(app('B'), 'keep.txt'), 1)
    await file(join(app('A.rulz-old'), 'old.bin'), 700)
    await file(join(app('A.rulz-new'), 'new.bin'), 300)
    await file(join(app('B.rulz-new'), 'new.bin'), 40)
    await file(join(pip(), 'x', 'wheel.whl'), 2000)
  })

  it('lists ".rulz-new" and the pip cache to move, and ".rulz-old" only to look at', async () => {
    const l = await list()
    expect(l.blocked).toBe(false)
    expect(l.confirmId).toBeTruthy()
    expect(l.items.map((i) => [i.kind, i.appId, i.bytes])).toEqual([
      ['new', 'a', 300],
      ['new', 'b', 40],
      ['pip', null, 2000]
    ])
    expect(new Set(l.items.map((i) => i.id)).size).toBe(3)
    expect(l.kept.map((k) => [k.path, k.appId, k.bytes])).toEqual([[app('A.rulz-old'), 'a', 700]])
  })

  it('moves nothing while any job runs, says so, and still shows what is kept', async () => {
    busy = true
    const l = await list()
    expect(l).toMatchObject({ blocked: true, confirmId: null, items: [] })
    expect(l.kept).toHaveLength(1)
  })

  it('moves the chosen items, once: the confirmation is used up', async () => {
    const l = await list()
    const ids = l.items.map((i) => i.id)
    const r = await session.run(l.confirmId!, ids, async () => ctx())
    expect(r.moved).toEqual([app('A.rulz-new'), app('B.rulz-new'), pip()])
    expect(r.failed).toEqual([])
    expect(trash.mock.calls.map((c) => c[0])).toEqual(r.moved)
    trash.mockClear()
    const again = await session.run(l.confirmId!, ids, async () => ctx())
    expect(again.moved).toEqual([])
    expect(trash).not.toHaveBeenCalled()
  })

  it('moves only the ids it is given, never one that is not on the list, never a ".rulz-old"', async () => {
    const l = await list()
    const r = await session.run(l.confirmId!, [l.items[0].id, 'made-up-id', app('A.rulz-old'), app('A')], async () => ctx())
    expect(r.moved).toEqual([app('A.rulz-new')])
    // Items that were not on the list are one note, never a line with an id.
    expect(r.failed).toEqual([])
    expect(r.notes).toEqual(['3 items were not on the list you confirmed and left alone'])
    expect(JSON.stringify(r)).not.toContain('made-up-id')
    expect(trash).toHaveBeenCalledTimes(1)
    const wrong = await session.run('not-a-confirm-id', [l.items[1].id], async () => ctx())
    expect(wrong.moved).toEqual([])
    expect(wrong.error).toMatch(/no longer valid/)
    expect(wrong.failed).toEqual([])
  })

  it('leaves an item alone when the folder is not the one that was listed', async () => {
    const l = await list()
    await rm(app('A.rulz-new'), { recursive: true })
    await file(join(app('Filler'), 'x'), 1)
    await mkdir(app('A.rulz-new'), { recursive: true })
    await file(join(app('A.rulz-new'), 'other.bin'), 5)
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.failed.map((f) => f.reason)).toEqual(['It is not the same folder that was listed'])
    expect(r.moved).toEqual([app('B.rulz-new'), pip()])
  })

  it('leaves everything alone once the list is older than 10 minutes', async () => {
    const l = await list()
    clock += CONFIRM_TTL_MS + 1
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.moved).toEqual([])
    expect(r.failed).toEqual([])
    expect(r.error).toMatch(/expired/)
    expect(trash).not.toHaveBeenCalled()
  })

  it('stops when the list runs out during the first move, and reports the rest', async () => {
    const l = await list()
    let first = true
    trash.mockImplementation(async () => {
      if (first) {
        first = false
        clock += CONFIRM_TTL_MS + 1 // the first move is slow
      }
    })
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.moved).toHaveLength(1)
    expect(trash).toHaveBeenCalledTimes(1)
    expect(r.error).toMatch(/expired/)
    expect(r.failed).toHaveLength(l.items.length - 1)
    expect(r.failed.every((f) => /^Not moved: .*expired/.test(f.reason))).toBe(true)
  })

  it('stops when the list runs out between the checks and the move of an item', async () => {
    const l = await list()
    let calls = 0
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => {
      if (++calls === 2) clock += CONFIRM_TTL_MS + 1
      return ctx()
    })
    expect(r.moved).toHaveLength(1)
    expect(trash).toHaveBeenCalledTimes(1)
    expect(r.error).toMatch(/expired/)
  })

  it('looks at the rule again just before the move: a job that started since stops it', async () => {
    const l = await list()
    busy = true
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.moved).toEqual([])
    expect(r.failed).toEqual([])
    expect(r.error).toBe(JOBS_RUNNING)
  })

  it('refuses a candidate that holds or lies inside an install, at list time and again before the move', async () => {
    const inner = { appId: 'odd', dir: join(app('A.rulz-new'), 'Inner'), managed: false }
    const around = { appId: 'odd2', dir: join(root, 'Apps'), managed: false }
    expect((await list(ctx({ installs: [...installs, inner] }))).items.map((i) => i.appId)).toEqual(['b', null])
    expect((await list(ctx({ installs: [...installs, around] }))).items.map((i) => i.kind)).toEqual(['pip'])
    const l = await list()
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx({ installs: [...installs, inner] }))
    expect(r.failed).toHaveLength(1)
    expect(r.moved).toEqual([app('B.rulz-new'), pip()])
  })

  it('refuses a folder whose path goes through a junction, on a real tree, and a changed chain before the move', async () => {
    const real = join(root, 'RealApps')
    await file(join(real, 'C', 'keep.txt'), 1)
    await file(join(real, 'C.rulz-new', 'n.bin'), 9)
    await symlink(real, join(root, 'Via'), 'junction')
    const viaInstalls: Install[] = [{ appId: 'c', dir: join(root, 'Via', 'C'), managed: true }]
    const plain = new CleanupSession({ trash, realpath: realpath })
    const l = await plain.list(ctx({ installs: viaInstalls }), { LOCALAPPDATA: join(root, 'nope') }, root, (id) => id)
    expect(l.items).toEqual([])
    expect(await parentIsPlain(join(root, 'Via', 'C.rulz-new'))).toBe(false)
    expect(await parentIsPlain(join(real, 'C.rulz-new'))).toBe(true)

    // A junction put in the chain after the list was made.
    const fresh = await list()
    jx = true
    const r = await session.run(fresh.confirmId!, fresh.items.map((i) => i.id), async () => ctx())
    expect(r.moved).toEqual([])
    expect(r.failed.map((f) => f.reason)).toEqual(['A link lies in its path', 'A link lies in its path', 'A link lies in its path'])
  })

  it('refuses a junction with the right name, a file with it, and a folder that is gone', async () => {
    const target = join(root, 'precious')
    await file(join(target, 'model.safetensors'), 10)
    const l = await list()
    await rm(app('B.rulz-new'), { recursive: true })
    await symlink(target, app('B.rulz-new'), 'junction')
    await rm(app('A.rulz-new'), { recursive: true })
    await writeFile(app('A.rulz-new'), 'x')
    await rm(pip(), { recursive: true })
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(trash).not.toHaveBeenCalled()
    expect(r.failed.map((f) => f.reason)).toEqual(['It is a file, not a folder', 'It is a link, and links are never moved', 'It is already gone'])
    const after = await list()
    expect(after.items).toEqual([])
  })

  it('takes the install snapshot again before EACH move, and checks overlap against the new one', async () => {
    const l = await list()
    let calls = 0
    const intruder = { appId: 'odd', dir: join(app('B.rulz-new'), 'Inner'), managed: false }
    // Between the first and the second move another install appears inside B's leftover.
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => {
      calls++
      return calls >= 2 ? ctx({ installs: [...installs, intruder] }) : ctx()
    })
    expect(calls).toBe(3)
    expect(r.moved).toEqual([app('A.rulz-new'), pip()])
    expect(r.failed.map((f) => f.path)).toEqual([app('B.rulz-new')])
    expect(r.failed[0].reason).toMatch(/installed app/)
  })

  it('fails closed: a snapshot that cannot be made stops the cleanup before the next move', async () => {
    const l = await list()
    let calls = 0
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => {
      if (++calls === 2) throw new Error("Couldn't check where an installed app's folder really is")
      return ctx()
    })
    expect(r.moved).toEqual([app('A.rulz-new')])
    // The error only says what failed; what was moved is in `moved`.
    expect(r.error).toBe("Couldn't check where an installed app's folder really is")
    expect(r.error).not.toMatch(/moved/i)
    expect(r.failed.map((f) => f.path)).toEqual([app('B.rulz-new'), pip()])
    expect(trash).toHaveBeenCalledTimes(1)
    const first = await list()
    const none = await session.run(first.confirmId!, first.items.map((i) => i.id), async () => {
      throw new Error('no snapshot')
    })
    expect(none.moved).toEqual([])
    expect(none.failed).toEqual([])
    expect(none.error).toBe('no snapshot')
  })

  it('stops on a look at the disk that does not answer, awaits a move already started, and reports both', async () => {
    const hang = new CleanupSession({ trash, now: () => clock, stepMs: 40, realpath: async (p) => p })
    const l = await hang.list(ctx(), env(), join(root, 'home'), (id) => id)
    let calls = 0
    let trashDone = false
    trash.mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 60))
      trashDone = true
    })
    const r = await hang.run(l.confirmId!, l.items.map((i) => i.id), async () => {
      if (++calls === 2) return new Promise<CleanupContext>(() => undefined)
      return ctx()
    })
    // The first move was started and awaited to its end before the second look hung.
    expect(trashDone).toBe(true)
    expect(r.moved).toEqual([app('A.rulz-new')])
    expect(r.error).toMatch(/did not answer in time/)
    expect(r.failed.map((f) => f.path)).toEqual([app('B.rulz-new'), pip()])
  })

  it('refuses a folder whose parent cannot be resolved, instead of moving it', async () => {
    const odd = new CleanupSession({ trash, now: () => clock, realpath: async (p) => (p === app('B.rulz-new') || p.endsWith('Apps') ? Promise.reject(new Error('EACCES')) : p) })
    const l = await odd.list(ctx(), env(), join(root, 'home'), (id) => id)
    expect(l.items.map((i) => i.kind)).toEqual(['pip'])
  })

  it('goes on after a failing move', async () => {
    trash.mockImplementation(async (p: string) => {
      if (p.endsWith('A.rulz-new')) throw new Error('in use')
    })
    const l = await list()
    const r = await session.run(l.confirmId!, l.items.map((i) => i.id), async () => ctx())
    expect(r.failed).toEqual([{ path: app('A.rulz-new'), reason: 'in use' }])
    expect(r.moved).toEqual([app('B.rulz-new'), pip()])
  })
})

describe('Maintenance: the lock, one at a time, the kept folders', () => {
  let locks: boolean[]
  let busy: boolean
  let m: Maintenance
  let trash: ReturnType<typeof vi.fn<(p: string) => Promise<void>>>
  let opened: string[]
  const dirA = () => join(root, 'Apps', 'A')
  const pipDir = () => join(root, 'Local', 'pip', 'Cache')

  const make = (views: () => AppView[]) =>
    new Maintenance({
      userData: join(root, 'ud'),
      views,
      anyBusy: () => busy,
      setLock: (on) => locks.push(on),
      trash,
      open: async (p) => {
        opened.push(p)
        return ''
      },
      env: { LOCALAPPDATA: join(root, 'Local'), HF_HOME: join(root, 'x1'), TORCH_HOME: join(root, 'x2') },
      home: join(root, 'home'),
      emitRow: () => undefined,
      emitProgress: () => undefined
    })
  const viewOf = (id: string, dir: string, managed = true): AppView => ({ app: { ...findApp('rulz-trainer')!, id }, installed: { dir, managed } }) as unknown as AppView

  beforeEach(async () => {
    locks = []
    busy = false
    opened = []
    trash = vi.fn(async (_p: string) => undefined)
    await file(join(dirA(), 'keep.txt'), 1)
    await file(join(root, 'Apps', 'A.rulz-new', 'n.bin'), 10)
    await file(join(root, 'Apps', 'A.rulz-old', 'o.bin'), 20)
    await file(join(pipDir(), 'w'), 5)
    m = make(() => [viewOf('a', dirA())])
  })

  it('holds the lock from the check to the last move, and lets go after', async () => {
    const l = await m.cleanupList()
    let during: boolean[] = []
    trash.mockImplementation(async () => {
      during = [...locks]
    })
    const r = await m.cleanup(l.confirmId!, l.items.map((i) => i.id))
    expect(r.moved).toHaveLength(2)
    expect(during).toEqual([true])
    expect(locks).toEqual([true, false])
  })

  it('moves nothing and takes no lock while a job runs', async () => {
    const l = await m.cleanupList()
    busy = true
    const r = await m.cleanup(l.confirmId!, l.items.map((i) => i.id))
    expect(r.moved).toEqual([])
    expect(r.failed).toEqual([])
    expect(r.error).toBe(JOBS_RUNNING)
    expect(locks).toEqual([])
    expect(trash).not.toHaveBeenCalled()
  })

  it('runs Clean up calls one after the other', async () => {
    const l = await m.cleanupList()
    let running = 0
    let most = 0
    trash.mockImplementation(async () => {
      running++
      most = Math.max(most, running)
      await new Promise((r) => setTimeout(r, 15))
      running--
    })
    const ids = l.items.map((i) => i.id)
    await Promise.all([m.cleanup(l.confirmId!, ids), m.cleanup(l.confirmId!, ids)])
    expect(most).toBe(1)
    expect(locks).toEqual([true, false, true, false])
  })

  it('refuses the whole cleanup when an install\'s real path cannot be resolved, but not when it is just not there', async () => {
    const l = await m.cleanupList()
    const failing = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [viewOf('a', dirA())],
      anyBusy: () => false,
      setLock: (on) => locks.push(on),
      trash,
      open: async () => '',
      env: { LOCALAPPDATA: join(root, 'Local') },
      home: join(root, 'home'),
      emitRow: () => undefined,
      emitProgress: () => undefined,
      realpath: async () => {
        throw Object.assign(new Error('denied'), { code: 'EACCES' })
      }
    })
    await expect(failing.cleanupList()).rejects.toThrow(/Couldn't check where an installed app's folder really is/)
    const gone = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [viewOf('a', dirA())],
      anyBusy: () => false,
      setLock: () => undefined,
      trash,
      open: async () => '',
      env: { LOCALAPPDATA: join(root, 'Local') },
      home: join(root, 'home'),
      emitRow: () => undefined,
      emitProgress: () => undefined,
      realpath: async (p) => (p === dirA() ? Promise.reject(Object.assign(new Error('x'), { code: 'ENOENT' })) : p)
    })
    expect((await gone.cleanupList()).items.length).toBeGreaterThan(0)
    expect(l.items.length).toBeGreaterThan(0)
    // And a failure that appears after the list was made stops the run, with the lock released.
    let fail = false
    const late = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [viewOf('a', dirA())],
      anyBusy: () => false,
      setLock: (on) => locks.push(on),
      trash,
      open: async () => '',
      env: { LOCALAPPDATA: join(root, 'Local') },
      home: join(root, 'home'),
      emitRow: () => undefined,
      emitProgress: () => undefined,
      realpath: async (p) => (fail ? Promise.reject(Object.assign(new Error('x'), { code: 'EIO' })) : p)
    })
    const ll = await late.cleanupList()
    fail = true
    locks.length = 0
    const r = await late.cleanup(ll.confirmId!, ll.items.map((i) => i.id))
    expect(r.moved).toEqual([])
    expect(r.error).toMatch(/Couldn't check where an installed app's folder really is/)
    expect(r.error).not.toMatch(/moved/i)
    expect(locks).toEqual([true, false])
    expect(trash).not.toHaveBeenCalled()
  })

  it('attaches to a running measurement or gives the saved result, and never starts one', async () => {
    await mkdir(join(root, 'ud'), { recursive: true })
    expect(await m.attachDisk()).toBeNull()
    expect(m.diskStatus().running).toBe(false)
    for (let i = 0; i < 40; i++) await file(join(dirA(), 'd' + i, 'f'), 1)
    const run = m.measureDisk()
    const attached = m.attachDisk()
    expect(await attached).toEqual(await run)
    expect((await m.attachDisk())?.measuredAt).toBe((await run)?.measuredAt)
    expect(m.diskStatus().running).toBe(false)
  })

  it('opens only a kept ".rulz-old" folder of an install', async () => {
    await m.openKept(join(root, 'Apps', 'A.rulz-old'))
    expect(opened).toEqual([join(root, 'Apps', 'A.rulz-old')])
    for (const p of [join(root, 'Apps', 'A.rulz-new'), dirA(), root, 'C:\\Windows']) await expect(m.openKept(p)).rejects.toThrow()
    expect(opened).toHaveLength(1)
  })

  it('reports a running measurement and its progress, for a page that is opened again', async () => {
    for (let i = 0; i < 40; i++) await file(join(dirA(), 'd' + i, 'f'), 1)
    expect(m.diskStatus()).toEqual({ running: false, progress: null })
    const run = m.measureDisk()
    expect(m.diskStatus().running).toBe(true)
    expect(m.measureDisk()).toBe(run)
    await run
    expect(m.diskStatus()).toEqual({ running: false, progress: null })
  })

  it('keeps the measured sizes between runs, only a whole measurement', async () => {
    await mkdir(join(root, 'ud'), { recursive: true })
    expect(await m.cachedDisk()).toBeNull()
    const first = m.measureDisk()
    m.cancelDisk()
    expect(await first).toBeNull()
    expect(await m.cachedDisk()).toBeNull()
    const report = await m.measureDisk()
    expect(report?.apps[0].appId).toBe('a')
    expect((await m.cachedDisk())?.measuredAt).toBe(report?.measuredAt)
  })
})

// ---------- The health check on a fake PC ----------

function installed(over: Partial<InstalledInfo> = {}): InstalledInfo {
  return {
    dir: 'D:\\Apps\\T',
    launchPath: 'D:\\Apps\\T\\run_webui.bat',
    launchArgs: [],
    version: 'v1',
    method: 'git',
    managed: true,
    installedAt: '',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...over
  }
}

function view(id: string, info: Partial<InstalledInfo> | null, missing = false): AppView {
  return { app: findApp(id)!, installed: info ? installed(info) : null, missing } as unknown as AppView
}

/** A PC with D:\Apps\<name> folders; `files` are the paths that exist. */
function fakePc(over: Partial<HealthDeps> & { files?: string[]; site?: Record<string, string[]>; meta?: Record<string, string> } = {}): HealthDeps & { calls: Record<string, number> } {
  const files = new Set((over.files ?? []).map((f) => f.toLowerCase()))
  const calls: Record<string, number> = { nvidia: 0, wsl: 0, python: 0 }
  const deps: HealthDeps = {
    exists: async (p) => files.has(p.toLowerCase()),
    list: async (dir) => over.site?.[dir] ?? null,
    head: async (f) => over.meta?.[f] ?? null,
    python: async () => 'rulz-python-ok 3.12.4',
    nvidia: async () => 'CUDA Version: 12.9',
    wsl: async () => ['Ubuntu-24.04'],
    free: async () => 200 * GB,
    ...over
  }
  const counted = (name: 'nvidia' | 'wsl' | 'python', fn: (...a: never[]) => Promise<unknown>) => async (...a: never[]) => {
    calls[name]++
    return fn(...a)
  }
  deps.nvidia = counted('nvidia', deps.nvidia) as HealthDeps['nvidia']
  deps.wsl = counted('wsl', deps.wsl) as HealthDeps['wsl']
  deps.python = counted('python', deps.python) as HealthDeps['python']
  return Object.assign(deps, { calls })
}

const SITE = 'D:\\Apps\\T\\venv\\Lib\\site-packages'
const trainerFiles = ['D:\\Apps\\T', 'D:\\Apps\\T\\venv\\Scripts\\python.exe']

describe('checkAll on a fake PC', () => {
  it('passes a healthy app, with each fact in plain words', async () => {
    const pc = fakePc({ files: trainerFiles, site: { [SITE]: ['torch-2.9.0+cu128.dist-info'] }, meta: { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' } })
    const [row] = await checkAll([view('rulz-trainer', {})], pc)
    expect(row.level).toBe('ok')
    expect(row.repair).toBe(false)
    const text = row.items.map((i) => i.text).join('\n')
    expect(text).toContain('Install folder found')
    expect(text).toContain('Setup finished')
    expect(text).toContain('Python 3.12.4 runs in venv')
    expect(text).toContain('PyTorch 2.9.0+cu128 (CUDA 12.8) fits the driver (CUDA 12.9)')
    expect(text).toContain('D: has 200.0 GB free.')
    expect(text).not.toContain('::')
  })

  it('says a missing install folder is a problem and stops there', async () => {
    const [row] = await checkAll([view('rulz-trainer', {})], fakePc())
    expect(row.level).toBe('danger')
    expect(row.items).toHaveLength(1)
    expect(row.repair).toBe(false)
  })

  it('offers Repair for unfinished setup, and not for an app the launcher did not install', async () => {
    const pc = fakePc({ files: trainerFiles })
    const rows = await checkAll([view('rulz-trainer', { needsSetup: true }), view('music-trainer', { needsSetup: true, managed: false })], pc)
    expect(rows[0].items.some((i) => i.level === 'warn' && /Setup is not finished/.test(i.text))).toBe(true)
    expect(rows[0].repair).toBe(true)
    expect(rows[1].repair).toBe(false)
  })

  it('reports missing files as the cards do', async () => {
    const [row] = await checkAll([view('rulz-trainer', {}, true)], fakePc({ files: trainerFiles }))
    expect(row.items.find((i) => i.level === 'danger')?.text).toMatch(/Files missing/)
  })

  it('offers Repair when the environment\'s Python does not run, or the folder is gone', async () => {
    const [bad] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, python: async () => null }))
    expect(bad.level).toBe('danger')
    expect(bad.repair).toBe(true)
    const [gone] = await checkAll([view('rulz-trainer', {})], fakePc({ files: ['D:\\Apps\\T'] }))
    expect(gone.repair).toBe(true)
    expect(gone.items.some((i) => /environment folder.*missing/.test(i.text))).toBe(true)
  })

  it('skips the Python checks for an app without a Windows environment', async () => {
    const pc = fakePc({ files: ['D:\\Apps\\T'] })
    const [row] = await checkAll([view('image-grid', { dir: 'D:\\Apps\\T', launchPath: 'D:\\Apps\\T\\g.exe' })], pc)
    expect(pc.calls.python).toBe(0)
    expect(row.repair).toBe(false)
    expect(row.level).toBe('ok')
  })

  it('names a PyTorch that needs a newer CUDA than the driver', async () => {
    const pc = fakePc({
      files: trainerFiles,
      site: { [SITE]: ['torch-2.10.0+cu130.dist-info'] },
      meta: { [`${SITE}\\torch-2.10.0+cu130.dist-info\\METADATA`]: 'Version: 2.10.0+cu130\n' }
    })
    const [row] = await checkAll([view('rulz-trainer', {})], pc)
    expect(row.level).toBe('danger')
    expect(row.items.find((i) => i.level === 'danger')?.text).toContain('needs CUDA 13.0, but the NVIDIA driver offers only 12.9')
  })

  it('warns about a CPU build or no driver only for apps that need the GPU', async () => {
    const site = { [SITE]: ['torch-2.9.0+cpu.dist-info'] }
    const meta = { [`${SITE}\\torch-2.9.0+cpu.dist-info\\METADATA`]: 'Version: 2.9.0+cpu\n' }
    const [heavy] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site, meta }))
    expect(heavy.items.find((i) => /CPU build/.test(i.text))?.level).toBe('warn')
    const light = findApp('model-library')!
    expect(light.gpuHeavy).toBeFalsy()
    const lightSite = 'D:\\Apps\\L\\.venv\\Lib\\site-packages'
    const [other] = await checkAll(
      [view('model-library', { dir: 'D:\\Apps\\L', launchPath: 'D:\\Apps\\L\\start-windows.bat' })],
      fakePc({
        files: ['D:\\Apps\\L', 'D:\\Apps\\L\\.venv\\Scripts\\python.exe'],
        site: { [lightSite]: ['torch-2.9.0+cpu.dist-info'] },
        meta: { [`${lightSite}\\torch-2.9.0+cpu.dist-info\\METADATA`]: 'Version: 2.9.0+cpu\n' }
      })
    )
    expect(other.items.find((i) => /CPU build/.test(i.text))?.level).toBe('ok')

    const cuda = { [SITE]: ['torch-2.9.0+cu128.dist-info'] }
    const cudaMeta = { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' }
    const [noDriver] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site: cuda, meta: cudaMeta, nvidia: async () => null }))
    expect(noDriver.items.find((i) => /No NVIDIA driver found/.test(i.text))?.level).toBe('warn')
  })

  it('finds the onnxruntime clash on a real folder of dist-info names', async () => {
    const site = join(root, 'venv', 'Lib', 'site-packages')
    await mkdir(join(site, 'onnxruntime-1.20.1.dist-info'), { recursive: true })
    await mkdir(join(site, 'onnxruntime_gpu-1.20.1.dist-info'), { recursive: true })
    await mkdir(join(root, 'venv', 'Scripts'), { recursive: true })
    await writeFile(join(root, 'venv', 'Scripts', 'python.exe'), '')
    const real = realDeps()
    const pc = fakePc({ list: real.list, exists: real.exists })
    const [row] = await checkAll([view('rulz-trainer', { dir: root, launchPath: join(root, 'run_webui.bat') })], pc)
    expect(row.items.find((i) => /onnxruntime/.test(i.text))?.level).toBe('danger')
    const exe = join(root, 'venv', 'Scripts', 'python.exe')
    const text = row.items.find((i) => /onnxruntime/.test(i.text))!.text
    expect(text).toContain(`& '${exe}' -m pip uninstall -y onnxruntime`)
    expect(text).toContain(`& '${exe}' -m pip install --force-reinstall onnxruntime-gpu`)
  })

  it('treats a Python probe without the marker as a Python that does not run', async () => {
    const [row] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, python: async () => 'Python 3.12.4 (main)' }))
    expect(row.level).toBe('danger')
    expect(row.repair).toBe(true)
  })

  it('warns, not fails, when the driver is a CUDA minor version behind the PyTorch', async () => {
    const mk = (cu: string) =>
      fakePc({
        files: trainerFiles,
        site: { [SITE]: [`torch-2.9.0+${cu}.dist-info`] },
        meta: { [`${SITE}\\torch-2.9.0+${cu}.dist-info\\METADATA`]: `Version: 2.9.0+${cu}\n` },
        nvidia: async () => 'CUDA Version: 12.6'
      })
    const [minor] = await checkAll([view('rulz-trainer', {})], mk('cu128'))
    const item = minor.items.find((i) => /CUDA 12.8/.test(i.text))!
    expect(item.level).toBe('warn')
    expect(item.text).toContain('minor-version compatibility')
    expect(minor.level).toBe('warn')
    const [major] = await checkAll([view('rulz-trainer', {})], mk('cu130'))
    expect(major.items.find((i) => /CUDA 13.0/.test(i.text))?.level).toBe('danger')
    const [same] = await checkAll([view('rulz-trainer', {})], mk('cu126'))
    expect(same.items.find((i) => /CUDA 12.6/.test(i.text))?.level).toBe('ok')
  })

  it('does not stay silent when the packages cannot be inspected, or a GPU app has no PyTorch', async () => {
    const [unreadable] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles }))
    expect(unreadable.items.find((i) => /Couldn't read the packages/.test(i.text))?.level).toBe('warn')
    const [none] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site: { [SITE]: ['numpy-2.0.dist-info'] } }))
    expect(none.items.find((i) => /No PyTorch found/.test(i.text))?.level).toBe('warn')
    const [broken] = await checkAll(
      [view('rulz-trainer', {})],
      fakePc({ files: trainerFiles, site: { [SITE]: ['torch-2.9.0+cu128.dist-info'] }, meta: { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'garbage' } })
    )
    expect(broken.items.find((i) => /Couldn't read the version of the installed PyTorch/.test(i.text))?.level).toBe('warn')
    // An app that does not need the GPU says nothing about a missing PyTorch.
    const lightSite = 'D:\\Apps\\L\\.venv\\Lib\\site-packages'
    const [light] = await checkAll(
      [view('model-library', { dir: 'D:\\Apps\\L', launchPath: 'D:\\Apps\\L\\start-windows.bat' })],
      fakePc({ files: ['D:\\Apps\\L', 'D:\\Apps\\L\\.venv\\Scripts\\python.exe'], site: { [lightSite]: ['numpy-2.0.dist-info'] } })
    )
    expect(light.items.some((i) => /PyTorch/.test(i.text))).toBe(false)
  })

  it('warns about a missing PyTorch only for apps whose own setup installs it', async () => {
    expect(findApp('rulz-trainer')!.needsTorch).toBe(true)
    expect(findApp('training-captioner')!.gpuHeavy).toBe(true)
    expect(findApp('training-captioner')!.needsTorch).toBeFalsy()
    expect(findApp('image-preparer')!.needsTorch).toBeFalsy()
    const dir = 'D:\\Apps\\Cap'
    const site = `${dir}\\.venv\\Lib\\site-packages`
    const [cap] = await checkAll(
      [view('training-captioner', { dir, launchPath: `${dir}\\.venv\\Scripts\\pythonw.exe` })],
      fakePc({ files: [dir, `${dir}\\.venv\\Scripts\\python.exe`], site: { [site]: ['numpy-2.0.dist-info'] } })
    )
    expect(cap.items.some((i) => /PyTorch/.test(i.text))).toBe(false)
    const [tr] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site: { [SITE]: ['numpy-2.0.dist-info'] } }))
    expect(tr.items.find((i) => /No PyTorch found/.test(i.text))?.level).toBe('warn')
    // The CUDA-versus-driver check still runs for any app where torch is found.
    const meta = { [`${site}\\torch-2.10.0+cu130.dist-info\\METADATA`]: 'Version: 2.10.0+cu130\n' }
    const [found] = await checkAll(
      [view('training-captioner', { dir, launchPath: 'x' })],
      fakePc({ files: [dir, `${dir}\\.venv\\Scripts\\python.exe`], site: { [site]: ['torch-2.10.0+cu130.dist-info'] }, meta })
    )
    expect(found.items.find((i) => /CUDA 13.0/.test(i.text))?.level).toBe('danger')
  })

  it('says so when it could not look, for the install folder and for the Python environment, found installs too', async () => {
    const boom = async (): Promise<boolean> => {
      throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
    }
    const [folder] = await checkAll([view('rulz-trainer', {})], fakePc({ exists: boom }))
    expect(folder.level).toBe('warn')
    expect(folder.items[0].text).toMatch(/Couldn't look at the install folder/)
    expect(folder.items.some((i) => /not found/.test(i.text))).toBe(false)
    const onlyEnv = fakePc({
      files: ['D:\\Apps\\T'],
      exists: async (p) => {
        if (/python\.exe$/i.test(p)) throw new Error('EIO')
        return p.toLowerCase() === 'd:\\apps\\t'
      }
    })
    for (const managed of [true, false]) {
      const [row] = await checkAll([view('rulz-trainer', { managed })], onlyEnv)
      expect(row.items.find((i) => /Couldn't look at the Python environment/.test(i.text))?.level).toBe('warn')
      expect(row.items.some((i) => /environment folder.*missing/.test(i.text))).toBe(false)
      expect(row.repair).toBe(false)
    }
    // A hanging look is the same as a failing one.
    const hung = fakePc({ files: ['D:\\Apps\\T'], exists: (p) => (/python\.exe$/i.test(p) ? new Promise<boolean>(() => undefined) : Promise.resolve(p.toLowerCase() === 'd:\\apps\\t')) })
    const t0 = Date.now()
    const [h] = await checkAll([view('rulz-trainer', {})], hung)
    expect(h.items.some((i) => /Couldn't look at the Python environment/.test(i.text))).toBe(true)
    expect(Date.now() - t0).toBeGreaterThan(1000)
  }, 30_000)

  it('reports a Python probe that could not be stopped, and offers no Repair for it', async () => {
    const [row] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, python: async () => ({ stuck: true }) }))
    expect(row.level).toBe('danger')
    expect(row.items.find((i) => /could not stop the Python/.test(i.text))).toBeDefined()
    expect(row.repair).toBe(false)
  })

  it('reports a failed look at one venv folder even when the other one works', async () => {
    const pc = fakePc({
      files: trainerFiles,
      exists: (p) => (/\.venv\\Scripts/i.test(p) ? Promise.reject(new Error('EACCES')) : Promise.resolve(trainerFiles.some((f) => f.toLowerCase() === p.toLowerCase())))
    })
    const [row] = await checkAll([view('rulz-trainer', {})], pc)
    expect(row.level).toBe('warn')
    expect(row.items.some((i) => i.level === 'warn' && /Couldn't look at the Python environment/.test(i.text))).toBe(true)
    expect(row.items.some((i) => /Python 3\.12\.4 runs in venv/.test(i.text))).toBe(true)
  })

  it('offers no Repair when the probe is stuck, even when setup is not finished', async () => {
    const [row] = await checkAll([view('rulz-trainer', { needsSetup: true })], fakePc({ files: trainerFiles, python: async () => ({ stuck: true }) }))
    expect(row.items.some((i) => /Setup is not finished/.test(i.text))).toBe(true)
    expect(row.items.some((i) => /could not stop the Python/.test(i.text))).toBe(true)
    expect(row.repair).toBe(false)
  })

  it('names no WSL distro in what it reports', async () => {
    const files = ['D:\\Apps\\C']
    const a = view('comfyui-launcher', { dir: 'D:\\Apps\\C', launchPath: 'D:\\Apps\\C\\x.exe', managed: false })
    const [row] = await checkAll([a], fakePc({ files, wsl: async () => ['MyPrivateDistro'] }))
    expect(JSON.stringify(row)).not.toContain('MyPrivateDistro')
  })

  it('checks WSL once for the apps that run in it', async () => {
    const files = ['D:\\Apps\\C', 'D:\\Apps\\C\\RulZ ComfyUI Launcher.exe']
    const a = view('comfyui-launcher', { dir: 'D:\\Apps\\C', launchPath: 'D:\\Apps\\C\\x.exe', managed: false })
    const b = view('comfyui-launcher', { dir: 'D:\\Apps\\C', launchPath: 'D:\\Apps\\C\\x.exe', managed: false })
    const ok = fakePc({ files })
    const rows = await checkAll([a, b], ok)
    expect(ok.calls.wsl).toBe(1)
    expect(rows.every((r) => r.items.some((i) => i.level === 'ok' && /WSL distro Ubuntu-24.04 found/.test(i.text)))).toBe(true)
    const other = await checkAll([a], fakePc({ files, wsl: async () => ['Debian'] }))
    expect(other[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('warn')
    const none = await checkAll([a], fakePc({ files, wsl: async () => [] }))
    expect(none[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('warn') // a ComfyUI on Windows needs none
    const unreachable = await checkAll([a], fakePc({ files, wsl: async () => null }))
    expect(unreachable[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('warn')
  })

  it('asks nvidia-smi once however many apps use PyTorch', async () => {
    const meta = { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' }
    const pc = fakePc({ files: trainerFiles, site: { [SITE]: ['torch-2.9.0+cu128.dist-info'] }, meta })
    await checkAll([view('rulz-trainer', {}), view('rulz-trainer', {}), view('rulz-trainer', {})], pc)
    expect(pc.calls.nvidia).toBe(1)
  })

  it('rates free space', async () => {
    const lowest = async (free: number) => (await checkAll([view('image-grid', { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })], fakePc({ files: ['D:\\G'], free: async () => free })))[0]
    expect((await lowest(30 * GB)).level).toBe('ok')
    expect((await lowest(10 * GB)).level).toBe('warn')
    expect((await lowest(2 * GB)).level).toBe('danger')
    const unknown = (await checkAll([view('image-grid', { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })], fakePc({ files: ['D:\\G'], free: async () => null })))[0]
    expect(unknown.items.at(-1)?.level).toBe('warn')
  })

  it('runs at most three apps at once and one failing app never stops the others', async () => {
    let now = 0
    let most = 0
    const pc = fakePc({
      files: ['D:\\G'],
      free: async () => {
        now++
        most = Math.max(most, now)
        await new Promise((r) => setTimeout(r, 10))
        now--
        return 100 * GB
      }
    })
    const bad = view('rulz-studio', { dir: 'D:\\Boom', launchPath: 'x' })
    const original = pc.exists
    pc.exists = async (p) => {
      if (p.startsWith('D:\\Boom')) throw new Error('disk on fire')
      return original(p)
    }
    const good = (id: string) => view(id, { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })
    const seen: string[] = []
    const rows = await checkAll([good('image-grid'), good('image-organizer'), bad, good('image-tournament'), good('clip-extractor'), good('coding-agent')], pc, (r) => seen.push(r.appId))
    expect(most).toBeLessThanOrEqual(3)
    expect(most).toBeGreaterThan(1)
    expect(rows).toHaveLength(6)
    // A step that throws counts as failed (here: the folder cannot be confirmed), and the others go on.
    expect(rows[2].level).toBe('warn')
    expect(rows.filter((r) => r.level === 'ok')).toHaveLength(5)
    expect(seen).toHaveLength(6)
  })

  it('skips apps that are not installed', async () => {
    expect(await checkAll([view('rulz-trainer', null)], fakePc())).toEqual([])
  })
})

/**
 * The most killTreeAndWait can take on a busy runner: a cold PowerShell listing the tree (up to TREE_LIST_TIMEOUT_MS),
 * taskkill (up to 5 s) and the wait for the tree to be gone (2 s), with room to spare.
 */
const KILL_BUDGET_MS = TREE_LIST_TIMEOUT_MS + 5_000 + 2_000 + 13_000

describe('runPythonProbe', () => {
  it('gives null for a program that is not there', async () => {
    expect(await runPythonProbe(join(root, 'no-python.exe'))).toBeNull()
  })

  it('leaves nothing hanging when the program rejects the probe at once', async () => {
    // The probe's timer is a fake one that never runs out, so only the program's own exit can settle the probe: with a
    // real 300 ms timer a slow start of PING.EXE on a busy CI runner let the timer win, and the test then waited on a
    // real kill instead (2026-12-21). The kill must not be asked for, and the probe's timer must be cleared.
    const kill = vi.fn(async () => true)
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      const r = await runPythonProbe(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), 300, undefined, kill)
      expect(r).toBeNull()
      expect(vi.getTimerCount()).toBe(0)
      expect(kill).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('waits for the kill: the probe is stuck when the tree could not be ended, whatever the child does', async () => {
    const ping = join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE')
    let finished = false
    let release: (v: boolean) => void = () => undefined
    const kill = (): Promise<boolean> => new Promise((r) => (release = r))
    const run = runPythonProbe(ping, 150, ['-n', '30', '127.0.0.1'], kill).then((v) => ((finished = true), v))
    await new Promise((r) => setTimeout(r, 600))
    expect(finished).toBe(false) // the kill has not answered yet
    release(false)
    expect(await run).toEqual({ stuck: true })
    const ok = await runPythonProbe(ping, 150, ['-n', '30', '127.0.0.1'], async () => true)
    expect(ok).toBeNull()
  })

  it('killTreeAndWait ends a running process and says it is gone', async () => {
    const child = spawn(join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'PING.EXE'), ['-n', '60', '127.0.0.1'], { stdio: 'ignore', windowsHide: true })
    await new Promise((r) => setTimeout(r, 200))
    expect(await killTreeAndWait(child.pid)).toBe(true)
    expect(() => process.kill(child.pid!, 0)).toThrow()
    expect(await killTreeAndWait(undefined)).toBe(true)
  }, KILL_BUDGET_MS)
})

describe('guard and mapLimit', () => {
  it('gives the fallback for a step that hangs or fails', async () => {
    expect(await guard(() => new Promise<string>(() => undefined), 'late', 20)).toBe('late')
    expect(await guard(async () => Promise.reject(new Error('x')), 'failed', 20)).toBe('failed')
    expect(await guard(async () => 'fine', 'late', 20)).toBe('fine')
  })

  it('keeps to its limit', async () => {
    let now = 0
    let most = 0
    await mapLimit([1, 2, 3, 4, 5, 6, 7], 2, async () => {
      now++
      most = Math.max(most, now)
      await new Promise((r) => setTimeout(r, 5))
      now--
    })
    expect(most).toBe(2)
  })
})
