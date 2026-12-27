// What an audit found: searches with many results, many files at once, names that are there twice, and places that go away.
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { createHiddenNames, createHiddenPaths } from '../../src/main/hidden'
import { createHandlers, type Handlers, type IpcDeps } from '../../src/main/ipc'
import { FolderReader } from '../../src/main/listing'
import { OperationQueue } from '../../src/main/operationQueue'
import { Engine, type EngineDeps, type Reporter } from '../../src/main/operations'
import { search, type SearchDeps } from '../../src/main/search'
import { createPowerShell, system32 } from '../../src/main/systemPrograms'
import { FolderWatchers, type WatcherLike } from '../../src/main/watch'
import type { ConflictChoice, Entry, OperationResult, Problem, SearchBatch } from '../../src/shared/types'
import { drives, type Drives } from './driveFs'
import { failure } from './helpers'

const none = async (): Promise<Set<string>> => new Set()
const pause = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const report: Reporter = { signal: new AbortController().signal, progress: () => undefined }

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('search', () => {
  /** What a window gets: a copy of each batch as it was when it was sent. */
  async function find(d: Drives, folder: string, query: string, deps: Partial<SearchDeps> = {}): Promise<{ rows: Entry[]; last: SearchBatch }> {
    const out: SearchBatch[] = []
    await search({ fs: d.fs, hiddenNames: none, ...deps }, { id: 's', folder, query }, new AbortController().signal, (b) => out.push(structuredClone(b)))
    return { rows: out.flatMap((b) => b.entries), last: out.at(-1)! }
  }

  it('loses no result to a batch that is sent while the next row is read', async () => {
    const d = drives()
    const all = Array.from({ length: 80 }, (_, i) => d.write(`C:\\f${i % 8}\\hit ${i}`)).sort()
    let clock = 0
    const { rows } = await find(d, 'C:\\', 'hit', {
      now: () => (clock += 200), // every row sends a batch
      fs: { ...d.fs, lstat: async (p) => (await pause(1), d.fs.lstat(p)) }
    })
    expect(rows.map((r) => r.path).sort()).toEqual(all)
  })

  it('does not go into the Recycle Bin at the top of a drive', async () => {
    const d = drives()
    d.write('D:\\photos\\cat.jpg')
    d.write('D:\\photos\\$Recycle.Bin\\cat.jpg') // only a name
    d.write('D:\\$Recycle.Bin\\S-1-5-21\\$R1\\cat.jpg')
    const { rows, last } = await find(d, 'D:\\', '*.jpg')
    expect(rows.map((r) => r.path).sort()).toEqual(['D:\\photos\\$Recycle.Bin\\cat.jpg', 'D:\\photos\\cat.jpg'])
    expect(last.skippedFolders).toBe(0)
  })

  it('asks for the hidden ones among many folders together, and marks them all', async () => {
    const d = drives()
    const all = Array.from({ length: 200 }, (_, i) => d.write(`C:\\f${i}\\hit ${i}`))
    const hidden = new Set(all.filter((_, i) => i % 7 === 0))
    let programs = 0
    const { rows } = await find(d, 'C:\\', 'hit', {
      hiddenNames: async (folder) => (programs++, new Set([...hidden].filter((p) => win32.dirname(p) === folder).map((p) => win32.basename(p)))),
      hiddenPaths: async (paths) => {
        programs++
        await pause(100)
        return new Set(paths.filter((p) => hidden.has(p)))
      }
    })
    expect(rows.map((r) => r.path).sort()).toEqual([...all].sort())
    expect(new Set(rows.filter((r) => r.hidden).map((r) => r.path))).toEqual(hidden)
    expect(programs).toBeLessThan(100)
  })

  it('reads some folders ahead, but leaves a file thread free, and near results still come first', async () => {
    const d = drives()
    for (let i = 0; i < 20; i++) d.write(`C:\\${String(i).padStart(2, '0')}\\below\\deep hit`)
    let now = 0
    let most = 0
    const slowly = async <T>(work: () => Promise<T>): Promise<T> => {
      most = Math.max(most, ++now)
      await pause(1 + Math.random() * 4)
      now--
      return work()
    }
    const order: string[] = []
    const { rows, last } = await find(d, 'C:\\', 'below', {
      fs: { ...d.fs, lstat: (p) => d.fs.lstat(p), readdir: (p) => slowly(() => (order.push(p), p.endsWith('07') ? Promise.reject(failure('EPERM')) : d.fs.readdir(p))) }
    })
    expect(rows).toHaveLength(19)
    expect(last.skippedFolders).toBe(1)
    expect(most).toBe(3)
    expect(order.findIndex((p) => p.endsWith('below'))).toBe(21)
  })
})

describe('hidden files in many folders', () => {
  it('counts nothing as hidden without an answer, and does not ask about what Windows would take for another file', async () => {
    const asked: unknown[] = []
    let ok = true
    const hidden = createHiddenPaths(async (_script, input) => (asked.push(input), { ok, lines: [{ hidden: [1, 99, 'x'] }] }))
    expect(await hidden(['C:\\a', '\\\\server\\share\\b', 'C:\\c.', 'C:\\d'])).toEqual(new Set(['C:\\d']))
    expect(asked).toEqual([{ paths: ['C:\\a', 'C:\\d'] }])
    expect(await hidden(['\\\\server\\share\\b'])).toEqual(new Set())
    expect(asked).toHaveLength(1)
    ok = false
    expect(await hidden(['C:\\a', 'C:\\d'])).toEqual(new Set())
  })

  it.runIf(process.platform === 'win32')('finds them for real, the same ones as folder by folder', async () => {
    const d = drives()
    const dir = d.at('C:\\Zażółć 日本 & %TEMP% (1)')
    fs.mkdirSync(dir)
    const paths = ['日本 é.txt', "a & 'b'.txt", 'seen.txt'].map((n) => join(dir, n))
    for (const p of paths) fs.writeFileSync(p, 'x')
    const ask = createHiddenPaths(createPowerShell())
    expect(await ask([...paths, join(dir, 'gone.txt')])).toEqual(new Set())
    for (const p of paths.slice(0, 2)) execFileSync(win32.join(system32(), 'attrib.exe'), ['+h', p])
    expect(await ask([join(dir, 'gone.txt'), ...paths])).toEqual(new Set(paths.slice(0, 2)))
    expect([...(await createHiddenNames()(dir))].map((n) => join(dir, n)).sort()).toEqual(paths.slice(0, 2).sort())
  })
})

describe('files', () => {
  function engine(d: Drives): { engine: Engine; trashed: string[] } {
    const trashed: string[] = []
    const deps: EngineDeps = {
      fs: d.fs,
      trashItem: async (p) => {
        trashed.push(p)
        fs.rmSync(d.at(p), { recursive: true })
      },
      recycleLimit: async () => ({ ok: true, bytes: 1e12 })
    }
    return { engine: new Engine(deps), trashed }
  }

  async function paste(d: Drives, mode: 'copy' | 'move', sources: string[], choice: ConflictChoice): Promise<OperationResult> {
    const e = engine(d).engine
    const conflicts = (await e.conflicts(sources, 'D:\\all')).map((c) => c.name)
    return e.transfer({ mode, sources, target: 'D:\\all', conflicts, choice }, report)
  }

  function sameNames(): { d: Drives; sources: string[] } {
    const d = drives()
    fs.mkdirSync(d.at('D:\\all'))
    return { d, sources: [d.write('C:\\1\\config.json', 'one'), d.write('C:\\2\\config.json', 'two'), d.write('C:\\3\\config.json', 'three'), d.write('C:\\3\\other', 'o')] }
  }

  it('several with the same name are a question, and "Keep both" keeps every one of them', async () => {
    for (const mode of ['copy', 'move'] as const) {
      const { d, sources } = sameNames()
      expect(await engine(d).engine.conflicts([...sources, sources[3], 'C:\\gone\\other'], 'D:\\all')).toEqual([{ name: 'config.json', isFolder: false, severalSources: true }])
      const r = await paste(d, mode, sources, 'keep-both')
      expect(r.problems).toEqual([])
      expect(r.created).toEqual(['D:\\all\\config.json', 'D:\\all\\config (2).json', 'D:\\all\\config (3).json', 'D:\\all\\other'])
      expect(r.created.map((p) => fs.readFileSync(d.at(p), 'utf8'))).toEqual(['one', 'two', 'three', 'o'])
      expect(sources.map((p) => fs.existsSync(d.at(p)))).toEqual(Array(4).fill(mode === 'copy'))
    }
  })

  it('names that differ only in capitals are the same name, and one source given twice is not a question', async () => {
    const { d, sources } = sameNames()
    const other = d.write('C:\\4\\OTHER')
    expect(await engine(d).engine.conflicts([sources[3], sources[3], other], 'D:\\all')).toMatchObject([{ severalSources: true }])
    expect(await engine(d).engine.conflicts([sources[3], sources[3]], 'D:\\all')).toEqual([])
  })

  it('with "Skip" or "Replace" only the first one goes there, and the others stay and are named', async () => {
    for (const choice of ['skip', 'replace'] as const) {
      const { d, sources } = sameNames()
      const r = await paste(d, 'move', sources, choice)
      expect(r.created).toEqual(['D:\\all\\config.json', 'D:\\all\\other'])
      expect(r.problems.map((p) => p.path)).toEqual([sources[1], sources[2]])
      expect(fs.readFileSync(d.at('D:\\all\\config.json'), 'utf8')).toBe('one')
      expect(fs.readFileSync(d.at(sources[2]), 'utf8')).toBe('three')
    }
  })

  it('what is in the Recycle Bin is not deleted once more', async () => {
    const d = drives()
    const old = d.write('C:\\$Recycle.Bin\\S-1-5-21\\$R1.txt')
    const { engine: e, trashed } = engine(d)
    const r = await e.recycle([old, 'C:\\$Recycle.Bin'], report)
    expect(r.problems.map((p) => p.reason)).toEqual(Array(2).fill(expect.stringContaining('in the Recycle Bin already')))
    expect(trashed).toEqual([])
  })

  it('the work for each file does not grow with the number of files', async () => {
    const d = drives()
    fs.mkdirSync(d.at('D:\\all'))
    const make = (): string[] => Array.from({ length: 400 }, (_, i) => d.write(`C:\\out\\${i}.png`, 'x'))
    const lower = vi.spyOn(String.prototype, 'toLowerCase')
    const e = engine(d).engine
    const move = make()
    lower.mockClear()
    expect((await e.transfer({ mode: 'move', sources: move, target: 'D:\\all', conflicts: [], choice: 'skip' }, report)).created).toHaveLength(400)
    expect(lower.mock.calls.length).toBeLessThan(400 * 30)
    const remove = make()
    lower.mockClear()
    expect((await e.recycle(remove, report)).problems).toEqual([])
    expect(lower.mock.calls.length).toBeLessThan(400 * 30)
  })

  it('what is inside a folder that went away went along with it, but not a neighbour', async () => {
    const d = drives()
    const sources = [d.write('C:\\out\\dir\\sub\\a'), d.write('C:\\out\\dir2\\b')]
    const { engine: e, trashed } = engine(d)
    expect((await e.recycle(['C:\\out\\dir', sources[0], sources[1]], report)).problems).toEqual([])
    expect(trashed).toEqual(['C:\\out\\dir', sources[1]])
  })
})

describe('calls from a window', () => {
  function calls(d: Drives, change: Partial<IpcDeps>): Handlers {
    return createHandlers({ fs: d.fs, queue: new OperationQueue({ send: () => undefined }), searches: { stop: () => undefined }, ...change } as IpcDeps)
  }

  it('what did not work after its window was closed goes to another window, once', async () => {
    const d = drives()
    const left: Problem[][] = []
    let go: () => void = () => undefined
    const problem = { path: 'C:\\a', reason: 'It is in use.' }
    const engine = { recycle: () => new Promise((r) => (go = () => r({ created: [], problems: [problem], cancelled: false }))) } as unknown as Engine
    const watchers = new FolderWatchers({ watch: () => ({ close: () => undefined, on: () => undefined }), notify: () => undefined })
    const h = calls(d, { engine, watchers, problemsLeft: (p) => left.push(p) })
    const seen = h.calls.recycle(1, ['C:\\a'])
    await pause(5)
    go()
    await seen
    expect(left).toEqual([]) // its own window shows them
    const alone = h.calls.recycle(1, ['C:\\a'])
    await pause(5)
    h.forget(1)
    go()
    await alone
    expect(left).toEqual([[problem]])
  })

  it('a change between the listing and the watching is told, and nothing when there was none', async () => {
    const d = drives()
    d.write('C:\\out\\a')
    fs.utimesSync(d.at('C:\\out'), 1_600_000_000, 1_600_000_000)
    const told: string[] = []
    const watchers = new FolderWatchers({ watch: () => ({ close: () => undefined, on: () => undefined }), notify: (_o, f) => told.push(f) })
    const h = calls(d, { watchers })
    await h.calls.watch(1, 'C:\\out', 1_600_000_000_000)
    await h.calls.watch(1, 'C:\\out')
    await pause(400)
    expect(told).toEqual([])
    d.write('C:\\out\\b')
    await h.calls.watch(1, 'C:\\out', 1_600_000_000_000)
    await vi.waitFor(() => expect(told).toEqual(['C:\\out']))
    await h.calls.watch(1, null)
  })
})

describe('watching', () => {
  function setup(reach?: (folder: string) => Promise<unknown>): { opened: string[]; told: string[]; watchers: FolderWatchers; fail: () => void } {
    vi.useFakeTimers()
    const opened: string[] = []
    const told: string[] = []
    let fail: (e: Error) => void = () => undefined
    const watchers = new FolderWatchers({
      watch: (folder): WatcherLike => {
        opened.push(folder)
        return { close: () => undefined, on: (_e, l) => void (fail = l) }
      },
      notify: (_o, folder) => told.push(folder),
      reach
    })
    return { opened, told, watchers, fail: () => fail(failure('EPERM')) }
  }

  it('asks whether a folder is there again before it opens it, once at a time', async () => {
    const answers: { yes: () => void; no: (e: Error) => void }[] = []
    const { opened, told, watchers, fail } = setup(() => new Promise<void>((yes, no) => answers.push({ yes, no })))
    watchers.set(1, '\\\\nas\\photos\\a')
    fail()
    await vi.advanceTimersByTimeAsync(20_000)
    expect([opened.length, answers.length]).toEqual([1, 1]) // the server does not answer: nothing opened, no second question
    answers[0].no(failure('ENOENT'))
    await vi.advanceTimersByTimeAsync(3000)
    expect([opened.length, answers.length]).toEqual([1, 2])
    told.length = 0
    answers[1].yes()
    await vi.advanceTimersByTimeAsync(300)
    expect(opened).toHaveLength(2)
    expect(told).toEqual(['\\\\nas\\photos\\a'])
    fail()
    await vi.advanceTimersByTimeAsync(3000)
    watchers.set(1, 'C:\\') // went on meanwhile
    answers[2].yes()
    await vi.advanceTimersByTimeAsync(10_000)
    expect(opened).toEqual(['\\\\nas\\photos\\a', '\\\\nas\\photos\\a', 'C:\\'])
    expect(answers).toHaveLength(3)
  })

  it('a listing says how the folder was before it was read', async () => {
    const d = drives()
    d.write('C:\\out\\a')
    fs.utimesSync(d.at('C:\\out'), 1_600_000_000, 1_600_000_000)
    const reader = new FolderReader(
      { ...d.fs, readdir: async (p) => { const names = await d.fs.readdir(p); d.write('C:\\out\\b'); return names } },
      none,
      {}
    )
    const list = await reader.list('C:\\out')
    expect(list.entries.map((e) => e.name)).toEqual(['a'])
    expect(list.modified).toBe(1_600_000_000_000)
    expect(Number((await d.fs.stat('C:\\out')).mtimeMs)).not.toBe(list.modified)
  })
})
