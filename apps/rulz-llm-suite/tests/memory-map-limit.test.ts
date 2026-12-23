// mapLimit, and the two saved-run lists that read their files through it: the entries are the same ones, in the order of
// the file names, with at most 4 files being read at once.
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { newSession, newTurn, type CompareSession } from '@shared/compare'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { BUILTIN_PROMPTS, newRun, type WritingBenchRun } from '@shared/writingBench'
import { CompareStore } from '../src/main/compare/store'
import { mapLimit } from '../src/main/util/mapLimit'
import { WritingBenchStore } from '../src/main/wbench/store'

/** A call to mapLimit whose items finish only when the test says so. */
function held(items: number[], limit: number) {
  const started: number[] = []
  const finish = new Map<number, { ok: () => void; fail: (e: Error) => void }>()
  let running = 0
  let most = 0
  const done = mapLimit(items, limit, async (item) => {
    started.push(item)
    most = Math.max(most, ++running)
    try {
      await new Promise<void>((ok, fail) => finish.set(item, { ok, fail }))
    } finally {
      running--
    }
    return `r${item}`
  })
  return { done, started, finish, most: () => most }
}
const tick = (): Promise<void> => new Promise((r) => setImmediate(r))

describe('mapLimit', () => {
  it('keeps the order of the items and never runs more than the limit at once', async () => {
    const m = held([0, 1, 2, 3, 4, 5, 6], 3)
    expect(m.started).toEqual([0, 1, 2])
    // The latest one started finishes first, so the results come in far from their order.
    for (let done = 0; done < 7; done++) {
      const item = [...m.finish.keys()].pop()!
      m.finish.get(item)!.ok()
      m.finish.delete(item)
      await tick()
    }
    expect(await m.done).toEqual(['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6'])
    expect(m.most()).toBe(3)
  })

  it('passes each item its index', async () => {
    expect(await mapLimit(['a', 'b', 'c'], 2, async (item, i) => `${i}${item}`)).toEqual(['0a', '1b', '2c'])
  })

  it('rejects when a call does, and the other calls go on to the last item', async () => {
    const m = held([0, 1, 2, 3], 2)
    const failed = expect(m.done).rejects.toThrow('no')
    m.finish.get(1)!.fail(new Error('no'))
    await failed
    for (const item of [0, 2, 3]) {
      m.finish.get(item)!.ok()
      await tick()
    }
    expect(m.started).toEqual([0, 1, 2, 3])
  })

  it('gives an empty list for no items, without a call', async () => {
    const fn = vi.fn(async () => 1)
    expect(await mapLimit([], 4, fn)).toEqual([])
    expect(fn).not.toHaveBeenCalled()
  })

  it('runs every item at once when the limit is larger than the list', async () => {
    const m = held([0, 1], 10)
    expect(m.started).toEqual([0, 1])
    for (const f of m.finish.values()) f.ok()
    expect(await m.done).toEqual(['r0', 'r1'])
  })

  it.each([0, -1])('runs one at a time with a limit of %i', async (limit) => {
    const m = held([0, 1, 2], limit)
    for (const item of [0, 1, 2]) {
      expect(m.started).toHaveLength(item + 1)
      m.finish.get(item)!.ok()
      await tick()
    }
    expect(await m.done).toEqual(['r0', 'r1', 'r2'])
    expect(m.most()).toBe(1)
  })
})

const dirs: string[] = []
afterEach(async () => {
  vi.restoreAllMocks()
  await Promise.all(dirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })))
})

const BOM = String.fromCharCode(0xfeff)
const messageOf = async (job: () => unknown): Promise<string> => {
  try {
    await job()
  } catch (err) {
    return (err as Error).message
  }
  throw new Error('expected a failure')
}

/** Watches the reads and reports the most that were open at once. */
function countReads(): () => number {
  const real = fs.readFile.bind(fs)
  let running = 0
  let most = 0
  vi.spyOn(fs, 'readFile').mockImplementation((async (...args: Parameters<typeof fs.readFile>) => {
    most = Math.max(most, ++running)
    try {
      return await real(...args)
    } finally {
      running--
    }
  }) as typeof fs.readFile)
  return () => most
}

/** Good files (one with a byte order mark), damaged, misnamed and unreadable ones, and files that are not runs. */
async function fill(dir: string, make: (id: string) => object, other: (id: string) => object): Promise<void> {
  await fs.mkdir(dir, { recursive: true })
  const write = (name: string, text: string): Promise<void> => fs.writeFile(join(dir, name), text)
  for (const id of ['g6', 'g2', 'g5', 'g1', 'g4', 'g3']) await write(`${id}.json`, JSON.stringify(make(id), null, 2))
  await write('bom.json', BOM + JSON.stringify(make('bom')))
  await write('broken.json', '{bad')
  await write('empty.json', '')
  await write('invalid.json', '{"format":99}')
  await write('wrongname.json', JSON.stringify(make('somethingelse')))
  await write('changed.json', JSON.stringify(other('changed')))
  await fs.mkdir(join(dir, 'folder.json'))
  await write('notes.txt', 'not a run')
  await write('g1.json.123.tmp', '{half')
  await write('CAPS.JSON', JSON.stringify(make('CAPS')))
}

const NAMES = ['bom', 'broken', 'changed', 'empty', 'folder', 'g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'invalid', 'wrongname']

async function problems(dir: string): Promise<Record<string, string>> {
  return {
    broken: await messageOf(() => JSON.parse('{bad')),
    empty: await messageOf(() => JSON.parse('')),
    folder: await messageOf(() => fs.readFile(join(dir, 'folder.json'), 'utf8'))
  }
}

async function setup(): Promise<string> {
  const dir = await fs.mkdtemp(join(tmpdir(), 'map-limit-'))
  dirs.push(dir)
  return dir
}

const side = { label: 'A', modelId: 'm', modelName: 'M', systemPrompt: '', adapters: [], sampling: DEFAULT_SAMPLING, load: null }
function session(id: string): CompareSession {
  const s = newSession({ title: `T ${id}`, blind: false, a: side, b: side }, '2026-01-01', id)
  return { ...s, turns: [newTurn(s, 'hello', '2026-01-01', 't1', () => 0)] }
}

describe('the compare sessions list', () => {
  it('gives every entry in the order of the file names, reading at most 4 at once', async () => {
    const root = await setup()
    const dir = join(root, 'compare', 'sessions')
    // An older file that lacks a sampling field and was cut off while a reply was running.
    const older = (id: string): object => {
      const s = session(id)
      const sampling: Record<string, unknown> = { ...s.a.sampling }
      delete sampling.topK
      return { ...s, a: { ...s.a, sampling }, turns: [{ ...s.turns[0], a: { ...s.turns[0].a, status: 'running' } }] }
    }
    await fill(dir, session, older)
    const bad = await problems(dir)
    // What a saved session reads back as: a reply that never finished reads as stopped.
    const read = (id: string): CompareSession => {
      const s = session(id)
      s.turns[0].a.status = 'stopped'
      s.turns[0].b.status = 'stopped'
      return s
    }

    const most = countReads()
    const list = await new CompareStore(root).list()
    expect(most()).toBe(4)
    expect(list.map((e) => (e.ok ? e.session.id : e.id))).toEqual(NAMES)
    const failed = (id: string, problem: string): object => ({ ok: false, id, file: join(dir, `${id}.json`), problem })
    expect(list).toEqual(
      NAMES.map((id) => {
        if (id === 'invalid') return failed(id, 'Invalid compare session.')
        if (id === 'wrongname') return failed(id, 'Session id does not match its file name.')
        if (id in bad) return failed(id, bad[id])
        return { ok: true, session: read(id) }
      })
    )
  })

  it('is empty without the folder', async () => {
    expect(await new CompareStore(await setup()).list()).toEqual([])
  })
})

const bench = (id: string): WritingBenchRun =>
  newRun({ label: id, prompts: BUILTIN_PROMPTS.slice(0, 1), candidates: [{ id: 'a', label: 'A', modelId: 'a', modelName: 'A', adapters: [], sampling: DEFAULT_SAMPLING, load: null }], seeds: [1], maxTokens: 600 }, 'now', id)

describe('the writing benchmark runs list', () => {
  it('gives every entry in the order of the file names, reading at most 4 at once', async () => {
    const root = await setup()
    const dir = join(root, 'writing-bench', 'runs')
    await fill(dir, bench, (id) => ({ ...bench(id), status: 'running' }))
    const bad = await problems(dir)

    const most = countReads()
    const list = await new WritingBenchStore(root).list()
    expect(most()).toBe(4)
    expect(list.map((e) => (e.ok ? e.run.id : e.id))).toEqual(NAMES)
    const failed = (id: string, problem: string): object => ({ ok: false, id, file: join(dir, `${id}.json`), problem })
    expect(list).toEqual(
      NAMES.map((id) => {
        if (id === 'invalid') return failed(id, 'Invalid writing benchmark run.')
        if (id === 'wrongname') return failed(id, 'Run id does not match its file name.')
        if (id in bad) return failed(id, bad[id])
        return { ok: true, run: id === 'changed' ? { ...bench(id), status: 'stopped' } : bench(id) }
      })
    )
  })

  it('is empty without the folder', async () => {
    expect(await new WritingBenchStore(await setup()).list()).toEqual([])
  })
})
