import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { GridService } from '../src/main/grid/service'
import { NEWER_TEXT, ScoreStore, parseScores } from '../src/main/grid/scoreStore'
import { SCORES_VERSION, type ScoreEntry } from '../src/shared/scores'
import { makeGrid, type MadeGrid } from './scores-helpers'

let root: string
let g: MadeGrid
let store: ScoreStore

const n = (): number => g.job.cells.length
const entry = (col: number, over: Partial<ScoreEntry> = {}): ScoreEntry => ({
  reference: { kind: 'column', col },
  ssim: Array.from({ length: n() }, (_, i) => 1 - i / 100),
  lpips: Array.from({ length: n() }, () => 0.1),
  lpipsAbsent: null,
  notes: [],
  createdAt: 5,
  ...over
})
const file = (entries: Record<string, unknown>, version: unknown = SCORES_VERSION): string => JSON.stringify({ version, app: 'RulZ Model Merger', appVersion: '1', entries })

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'scores-store-'))
  g = await makeGrid(root, 'g1')
  store = new ScoreStore(root, '9.9.9')
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

describe('reading scores.json', () => {
  it('a missing file reads as no scores', async () => {
    expect(await store.read(g.job)).toEqual({ file: null, newer: false })
  })

  it('a damaged file reads as no scores', async () => {
    for (const text of ['{nope', '[]', 'null', JSON.stringify({ version: 'x', entries: {} }), JSON.stringify({ version: 1, entries: 5 }), JSON.stringify({ entries: {} })]) {
      await writeFile(join(g.dir, 'scores.json'), text)
      const r = await store.read(g.job)
      expect(r.file).toBeNull()
      expect(r.newer).toBe(false)
    }
  })

  it('a newer version reads as no scores and is marked', async () => {
    await writeFile(join(g.dir, 'scores.json'), file({ 'col:0': entry(0) }, 2))
    expect(await store.read(g.job)).toEqual({ file: null, newer: true })
  })

  it('keeps good entries and drops entries with a wrong length, a non-number, or a key that does not match', () => {
    const bad = {
      'col:0': entry(0),
      'col:1': { ...entry(1), ssim: [1, 2] },
      'col:2': { ...entry(2), lpips: Array.from({ length: n() }, () => 'x') },
      'col:5': entry(1),
      'col:9': entry(9),
      pureA: { ...entry(0), reference: { kind: 'pureA' } },
      weird: { reference: { kind: 'row' } }
    }
    const r = parseScores(file(bad), g.job)
    // col:5 holds the entry of column 1 (key mismatch), col:9 is outside the three columns, pureA has no render info.
    expect(Object.keys(r.file?.entries ?? {})).toEqual(['col:0'])
  })

  it('refuses NaN and infinite numbers (they cannot be in JSON, so null stays null)', () => {
    const e = entry(0)
    const text = file({ 'col:0': { ...e, ssim: e.ssim.map((v, i) => (i === 0 ? null : v)) } })
    const r = parseScores(text, g.job)
    expect(r.file?.entries['col:0'].ssim[0]).toBeNull()
    const text2 = text.replace('0.99', '1e999')
    expect(parseScores(text2, g.job).file?.entries['col:0']).toBeUndefined()
  })

  it('reads the kept Model A alone images and validates them', () => {
    const render = { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'http://x', serverVersion: null, renderedAt: 3 }
    const ok = parseScores(JSON.stringify({ version: 1, entries: {}, pureARender: render }), g.job)
    expect(ok.file?.pureARender).toEqual(render)
    const bad = parseScores(JSON.stringify({ version: 1, entries: {}, pureARender: { ...render, files: ['../x.png'] } }), g.job)
    expect(bad.file?.pureARender).toBeUndefined()
  })
})

describe('writing scores.json', () => {
  it('writes with a tmp file and leaves none behind', async () => {
    await store.update(g.job, (f) => {
      f.entries['col:0'] = entry(0)
    })
    expect((await readdir(g.dir)).some((f) => f.endsWith('.tmp'))).toBe(false)
    const r = await store.read(g.job)
    expect(Object.keys(r.file?.entries ?? {})).toEqual(['col:0'])
    expect(r.file?.appVersion).toBe('9.9.9')
  })

  it('writes at the same time without losing an entry', async () => {
    await Promise.all(
      [0, 1, 2].map((c) =>
        store.update(g.job, (f) => {
          f.entries[`col:${c}`] = entry(c)
        })
      )
    )
    expect(Object.keys((await store.read(g.job)).file?.entries ?? {}).sort()).toEqual(['col:0', 'col:1', 'col:2'])
  })

  it('never overwrites a file of a newer version', async () => {
    const text = file({ 'col:0': entry(0) }, 7)
    await writeFile(join(g.dir, 'scores.json'), text)
    await expect(store.update(g.job, () => undefined)).rejects.toThrow(NEWER_TEXT)
    expect(await readFile(join(g.dir, 'scores.json'), 'utf8')).toBe(text)
  })

  it('starts again from empty over a damaged file', async () => {
    await writeFile(join(g.dir, 'scores.json'), '{broken')
    await store.update(g.job, (f) => {
      f.entries['col:1'] = entry(1)
    })
    expect(Object.keys((await store.read(g.job)).file?.entries ?? {})).toEqual(['col:1'])
  })

  it('stars saved at the same time do not touch scores.json, and scores do not touch grid.json', async () => {
    const grids = new GridService({
      client: () => {
        throw new Error('no client')
      },
      getConnection: async () => {
        throw new Error('no connection')
      },
      appVersion: '1',
      gridsDir: root,
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: async () => undefined,
      openPath: async () => undefined
    })
    const before = await readFile(join(g.dir, 'grid.json'), 'utf8')
    await Promise.all([
      grids.setFavourites('g1', [{ col: 1, row: 1 }]),
      store.update(g.job, (f) => {
        f.entries['col:0'] = entry(0)
      }),
      grids.setFavourites('g1', [{ col: 1, row: 1 }, { col: 0, row: 0 }]),
      store.update(g.job, (f) => {
        f.entries['col:1'] = entry(1)
      })
    ])
    expect(Object.keys((await store.read(g.job)).file?.entries ?? {}).sort()).toEqual(['col:0', 'col:1'])
    const record = JSON.parse(await readFile(join(g.dir, 'grid.json'), 'utf8')) as { job: { favourites: unknown } }
    expect(record.job.favourites).toEqual([
      { col: 0, row: 0 },
      { col: 1, row: 1 }
    ])
    // The only change in grid.json is the favourites the stars wrote.
    const after = JSON.parse(await readFile(join(g.dir, 'grid.json'), 'utf8')) as Record<string, unknown>
    const was = JSON.parse(before) as { job: Record<string, unknown> }
    expect({ ...(after.job as Record<string, unknown>), favourites: undefined }).toEqual({ ...was.job, favourites: undefined })
  })
})
