import { mkdir, mkdtemp, readFile, readdir, rm, utimes, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { BLIND_NEWER_TEXT, BlindStore, parseBlind } from '../src/main/grid/blindStore'
import type { BlindVote } from '../src/shared/blind'
import { GRID_UNKNOWN, type GridJob } from '../src/shared/grid'
import { makeGrid, type MadeGrid } from './scores-helpers'

let root: string
let g: MadeGrid
let store: BlindStore

const known = async (id: string): Promise<GridJob | null> => (id === g.job.id ? structuredClone(g.job) : null)
const vote = (l: [number, number], r: [number, number], result: BlindVote['result'] = 'left'): BlindVote => ({ left: { col: l[0], row: l[1] }, right: { col: r[0], row: r[1] }, result })
const file = (): string => join(g.dir, 'blind.json')

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'blind-store-'))
  g = await makeGrid(root, 'g1', { skip: [[2, 1]] })
  store = new BlindStore(root, known)
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

describe('blind.json', () => {
  it('reads as no votes when missing, with the pictures that exist', async () => {
    const s = await store.load('g1')
    expect(s.votes).toEqual([])
    expect(s.problem).toBeNull()
    expect(s.images).toHaveLength(g.job.cells.length - 1)
    expect(s.images).not.toContainEqual({ col: 2, row: 1 })
  })

  it('keeps votes in order and replaces the vote on the same two cells', async () => {
    await store.vote('g1', vote([0, 0], [1, 0]))
    await store.vote('g1', vote([0, 0], [2, 0], 'tie'))
    await store.vote('g1', vote([1, 0], [0, 0], 'right'))
    expect((await store.load('g1')).votes).toEqual([vote([0, 0], [2, 0], 'tie'), vote([1, 0], [0, 0], 'right')])
    const saved = JSON.parse(await readFile(file(), 'utf8')) as { version: number; votes: Array<{ left: { file: string; size: number } }> }
    expect(saved.version).toBe(1)
    expect(saved.votes[1].left.file).toBe('c1-r0.png')
    expect(saved.votes[1].left.size).toBeGreaterThan(0)
  })

  it('calls made at once are all saved, and whenIdle waits for them', async () => {
    const all = [store.vote('g1', vote([0, 0], [1, 0])), store.vote('g1', vote([0, 0], [2, 0])), store.vote('g1', vote([1, 0], [2, 0]))]
    await store.whenIdle()
    expect(parseBlind(await readFile(file(), 'utf8')).votes).toHaveLength(3)
    await Promise.all(all)
    expect((await readdir(g.dir)).filter((n) => n.endsWith('.tmp'))).toEqual([])
  })

  it('takes one vote back, or all of them', async () => {
    await store.vote('g1', vote([0, 0], [1, 0]))
    await store.vote('g1', vote([0, 0], [2, 0]))
    await store.undo('g1', { col: 1, row: 0 }, { col: 0, row: 0 })
    expect((await store.load('g1')).votes).toEqual([vote([0, 0], [2, 0])])
    await store.clear('g1')
    expect((await store.load('g1')).votes).toEqual([])
  })

  it('a vote no longer counts when one of its pictures was rendered again', async () => {
    await store.vote('g1', vote([0, 0], [1, 0]))
    await store.vote('g1', vote([0, 1], [1, 1]))
    await writeFile(join(g.dir, 'c1-r0.png'), 'a new, longer picture')
    await utimes(join(g.dir, 'c0-r1.png'), new Date(2000, 0, 1), new Date(2000, 0, 1))
    expect((await store.load('g1')).votes).toEqual([])
  })

  it('leaves out a picture that is gone, and its votes', async () => {
    await store.vote('g1', vote([0, 0], [1, 0]))
    await rm(join(g.dir, 'c1-r0.png'))
    const s = await store.load('g1')
    expect(s.votes).toEqual([])
    expect(s.images).not.toContainEqual({ col: 1, row: 0 })
    await expect(store.vote('g1', vote([0, 0], [1, 0]))).rejects.toThrow('missing')
  })

  it('refuses votes that are not two pictures of one page', async () => {
    for (const bad of [
      null,
      {},
      vote([0, 0], [0, 0]),
      vote([0, 0], [1, 1]),
      vote([0, 0], [9, 0]),
      { ...vote([0, 0], [1, 0]), result: 'both' },
      { left: { col: '0', row: 0 }, right: { col: 1, row: 0 }, result: 'left' },
      vote([0, 1], [2, 1])
    ]) {
      await expect(store.vote('g1', bad)).rejects.toThrow()
    }
    await expect(readFile(file(), 'utf8')).rejects.toThrow()
  })

  it('works only for a grid the app knows', async () => {
    for (const id of ['nope', '../g1', 5, undefined]) await expect(store.load(id)).rejects.toThrow(GRID_UNKNOWN)
    await expect(store.clear('nope')).rejects.toThrow(GRID_UNKNOWN)
  })

  it('refuses a vote while the sweep runs', async () => {
    g.job.status = 'running'
    await expect(store.vote('g1', vote([0, 0], [1, 0]))).rejects.toThrow('running')
  })

  it('never opens a file name that is not a cell picture', async () => {
    g.job.cells[0].file = '../g1/c0-r0.png'
    expect((await store.load('g1')).images).not.toContainEqual({ col: 0, row: 0 })
  })

  it('starts again from a damaged file and drops broken votes', async () => {
    await writeFile(file(), '{nope')
    expect((await store.load('g1')).votes).toEqual([])
    await store.vote('g1', vote([0, 0], [1, 0]))
    const saved = JSON.parse(await readFile(file(), 'utf8')) as { votes: unknown[] }
    saved.votes.unshift(null, { result: 'left' }, { result: 'left', left: { col: 0, row: 0, file: '../x.png', size: 1, mtimeMs: 1 }, right: {} })
    await writeFile(file(), JSON.stringify(saved))
    expect((await store.load('g1')).votes).toHaveLength(1)
  })

  const kept = (time: number): string => join(g.dir, `blind.damaged-${time}.json`)

  it('sets a damaged file aside, says so, and never writes over it', async () => {
    for (const [i, text] of ['{nope', '', '[]', '{"version":1}', '{"version":0,"votes":[]}'].entries()) {
      store = new BlindStore(root, known, () => i)
      await writeFile(file(), text)
      // Also when a vote is the first to find it.
      if (i % 2) await store.vote('g1', vote([0, 0], [1, 0]))
      const s = await store.load('g1')
      expect(s.problem).toBeNull()
      expect(s.notice).toContain(kept(i))
      expect(s.votes).toHaveLength(i % 2)
      expect(await readFile(kept(i), 'utf8')).toBe(text)
    }
  })

  it('keeps a copy of a file with broken votes, once', async () => {
    store = new BlindStore(root, known, () => 7)
    await store.vote('g1', vote([0, 0], [1, 0]))
    expect((await store.load('g1')).notice).toBeNull()
    const saved = JSON.parse(await readFile(file(), 'utf8')) as { votes: unknown[] }
    saved.votes.push({ result: 'left' })
    const text = JSON.stringify(saved)
    await writeFile(file(), text)
    const s = await store.load('g1')
    expect(s.votes).toHaveLength(1)
    expect(s.notice).toContain(kept(7))
    expect(await readFile(kept(7), 'utf8')).toBe(text)
    expect(parseBlind(await readFile(file(), 'utf8')).damaged).toBeNull()
    // Said again for the rest of the session.
    expect((await store.load('g1')).notice).toBe(s.notice)
  })

  it('does not write over a damaged file it cannot set aside', async () => {
    // A folder where the copy would go: neither a rename nor a copy gets there.
    store = new BlindStore(root, known, () => 3)
    await mkdir(join(kept(3), 'in-the-way'), { recursive: true })
    await writeFile(file(), '{nope')
    expect((await store.load('g1')).problem).toContain('could not be set aside')
    await expect(store.vote('g1', vote([0, 0], [1, 0]))).rejects.toThrow('could not be set aside')
    await expect(store.clear('g1')).rejects.toThrow('could not be set aside')
    expect(await readFile(file(), 'utf8')).toBe('{nope')
    // On Windows a folder in the way looks like a locked file, so each of the three waits for about 3 seconds.
  }, 30_000)

  it('never changes a file from a newer app', async () => {
    const text = JSON.stringify({ version: 2, votes: [], more: true })
    await writeFile(file(), text)
    expect((await store.load('g1')).problem).toBe(BLIND_NEWER_TEXT)
    await expect(store.vote('g1', vote([0, 0], [1, 0]))).rejects.toThrow(BLIND_NEWER_TEXT)
    await expect(store.clear('g1')).rejects.toThrow(BLIND_NEWER_TEXT)
    expect(await readFile(file(), 'utf8')).toBe(text)
  })
})
