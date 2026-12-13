import type { Job, LibraryItem } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { seedCommit } from '@renderer/components/create/SeedBatchGpu'
import { onEscape } from '@renderer/components/create/LoraStack'
import { sameJob } from '@renderer/components/create/PreviewPane'
import { runOnce, stepAvailable } from '@renderer/components/gallery/Detail'
import { Tile } from '@renderer/components/gallery/Grid'
import { countLabel, kindPatch } from '@renderer/components/gallery/Toolbar'
import { numberAddResult } from '@renderer/components/test/parts'
import { seedAddResult } from '@renderer/components/test/PromptsSeeds'
import { boot, teardown } from './helpers'

beforeEach(async () => {
  await boot()
})
afterEach(() => teardown())

describe('B9 and B10: one request per click, and a clip closes the picture', () => {
  it('a second call while one runs does nothing, and the flag is released afterwards', async () => {
    const flag = { current: false }
    const busy: boolean[] = []
    let release: (ok: boolean) => void = () => undefined
    let calls = 0
    const fn = (): Promise<boolean> => {
      calls++
      return new Promise((r) => (release = r))
    }
    const first = runOnce(flag, (b) => busy.push(b), fn)
    const second = runOnce(flag, (b) => busy.push(b), fn)
    release(true)
    await Promise.all([first, second])
    expect(calls).toBe(1)
    expect(busy).toEqual([true, false])
    await runOnce(flag, (b) => busy.push(b), async () => true)
    expect(flag.current).toBe(false)
  })

  it('onOk runs only after a request that returned true (it closes the picture for a clip)', async () => {
    let closed = 0
    await runOnce({ current: false }, () => undefined, async () => true, () => closed++)
    await runOnce({ current: false }, () => undefined, async () => false, () => closed++)
    expect(closed).toBe(1)
  })

  it('the flag is released when the request throws', async () => {
    const flag = { current: false }
    await expect(runOnce(flag, () => undefined, async () => Promise.reject(new Error('x')))).rejects.toThrow('x')
    expect(flag.current).toBe(false)
  })
})

describe('B11: a typed seed switches Random mode to Fixed', () => {
  it('a new seed in random mode asks for Fixed', () => {
    expect(seedCommit('42', 7, 'random')).toEqual({ error: false, seed: 42, toFixed: true })
  })
  it('the same seed, or another mode, does not change the mode', () => {
    expect(seedCommit('7', 7, 'random')).toMatchObject({ toFixed: false })
    expect(seedCommit('42', 7, 'fixed')).toMatchObject({ toFixed: false })
    expect(seedCommit('42', 7, 'increment')).toMatchObject({ toFixed: false })
  })
  it('a bad seed is an error', () => {
    expect(seedCommit('abc', 7, 'random')).toEqual({ error: true })
    expect(seedCommit('-5', 7, 'random')).toEqual({ error: true })
  })
})

describe('B12: one kind filter at a time, and the count noun', () => {
  it('ticking one box unticks the other; unticking changes only itself', () => {
    expect(kindPatch('gridsOnly', true)).toEqual({ gridsOnly: true, videosOnly: false })
    expect(kindPatch('videosOnly', true)).toEqual({ videosOnly: true, gridsOnly: false })
    expect(kindPatch('gridsOnly', false)).toEqual({ gridsOnly: false })
    expect(kindPatch('videosOnly', false)).toEqual({ videosOnly: false })
  })
  it('the count says videos or grids when that is filtered', () => {
    expect(countLabel(5, { gridsOnly: false, videosOnly: false })).toBe('5 pictures')
    expect(countLabel(5, { gridsOnly: false, videosOnly: true })).toBe('5 videos')
    expect(countLabel(1, { gridsOnly: false, videosOnly: true })).toBe('1 video')
    expect(countLabel(2, { gridsOnly: true, videosOnly: false })).toBe('2 grids')
  })
})

describe('B13: invalid seed or number input says why', () => {
  it('seeds: a bad value, a duplicate and a full list each give a message and keep the list', () => {
    expect(seedAddResult('-5', [1], 16)).toEqual({ message: `A whole number from 0 to ${MAX_SEED}` })
    expect(seedAddResult('abc', [1], 16)).toEqual({ message: `A whole number from 0 to ${MAX_SEED}` })
    expect(seedAddResult('1', [1], 16)).toEqual({ message: 'Already in the list' })
    expect(seedAddResult('2', [1, 3], 2)).toEqual({ message: 'At most 2 seeds' })
    expect(seedAddResult(' 2 ', [1], 16)).toEqual({ seeds: [1, 2] })
  })
  it('numbers: nothing valid, out of range and duplicates give a message', () => {
    expect(numberAddResult('abc', [1], { min: 0, max: 10, integer: true })).toEqual({ message: 'A whole number from 0 to 10' })
    expect(numberAddResult('-5', [1], { min: 0, max: 10, integer: true })).toEqual({ message: 'A whole number from 0 to 10' })
    expect(numberAddResult('99', [1], { min: 0, max: 10 })).toEqual({ message: 'A number from 0 to 10' })
    expect(numberAddResult('1', [1], { min: 0, max: 10 })).toEqual({ message: 'Already in the list' })
    expect(numberAddResult('2, 3', [1], { min: 0, max: 10 })).toEqual({ values: [1, 2, 3] })
  })
})

describe('B16: Previous and Next', () => {
  const items = [{ id: 'a' }, { id: 'b' }, { id: 'c' }]
  it('are off at the ends, and both off when the picture is not in the loaded list', () => {
    expect(stepAvailable(items, 'a')).toEqual({ prev: false, next: true })
    expect(stepAvailable(items, 'b')).toEqual({ prev: true, next: true })
    expect(stepAvailable(items, 'c')).toEqual({ prev: true, next: false })
    expect(stepAvailable(items, 'zzz')).toEqual({ prev: false, next: false })
    expect(stepAvailable(items, null)).toEqual({ prev: false, next: false })
    expect(stepAvailable([], 'a')).toEqual({ prev: false, next: false })
  })
})

describe('B19: Escape and the badges', () => {
  it('onEscape runs the cancel on Escape only', () => {
    let n = 0
    const h = onEscape(() => n++)
    h({ key: 'a' })
    h({ key: 'Enter' })
    expect(n).toBe(0)
    h({ key: 'Escape' })
    expect(n).toBe(1)
  })
  it('the rating badge keeps a dark background in both themes (bg-scrim is 35% black in the light theme)', () => {
    const item = {
      id: 'x',
      kind: 'image',
      rating: 4,
      recipeLabel: 'R',
      settings: { recipeId: 'r', values: { prompt: 'p' }, models: {}, loras: [] },
      tags: []
    } as unknown as LibraryItem
    const html = renderToString(createElement(Tile, { item, isSelected: false, click: () => undefined })).replaceAll('<!-- -->', '')
    expect(html).toContain('4 / 5')
    expect(html).toContain('bg-black/70')
    expect(html).not.toContain('bg-scrim')
  })
})

describe('P4: sameJob compares what a row shows, field by field', () => {
  const base = (): Job =>
    ({
      id: 'j1',
      batchId: 'b1',
      index: 0,
      settings: { recipeId: 'r', recipeVersion: 1, variantId: 'v', values: { prompt: 'p', seed: 1 }, models: { unet: 'u' }, loras: [{ file: 'l', strength: 1, triggers: ['t'] }] },
      sentPrompt: 'p',
      state: 'running',
      serverId: 's1',
      createdAt: 1,
      progress: { value: 3, max: 20, node: '4' },
      sampling: { startedAt: 5 },
      resultIds: ['r1'],
      tags: ['a']
    }) as Job

  it('a fresh copy with the same content is the same', () => {
    expect(sameJob(base(), base())).toBe(true)
  })

  it('every field that changes gives false', () => {
    const changes: Record<string, (j: Job) => void> = {
      state: (j) => void (j.state = 'done'),
      index: (j) => void (j.index = 1),
      error: (j) => void (j.error = 'boom'),
      waitReason: (j) => void (j.waitReason = 'waiting for a card'),
      'progress.value': (j) => void (j.progress = { value: 4, max: 20, node: '4' }),
      'progress.max': (j) => void (j.progress = { value: 3, max: 30, node: '4' }),
      'progress removed': (j) => void (j.progress = undefined),
      'sampling.doneAt': (j) => void (j.sampling = { startedAt: 5, doneAt: 9 }),
      sampling: (j) => void (j.sampling = undefined),
      resultIds: (j) => void (j.resultIds = ['r2']),
      'resultIds longer': (j) => void (j.resultIds = ['r1', 'r2']),
      serverId: (j) => void (j.serverId = 's2'),
      pinnedServerId: (j) => void (j.pinnedServerId = 's2'),
      id: (j) => void (j.id = 'j2'),
      batchId: (j) => void (j.batchId = 'b2'),
      finishedAt: (j) => void (j.finishedAt = 9),
      sentPrompt: (j) => void (j.sentPrompt = 'q'),
      'settings.recipeId': (j) => void (j.settings.recipeId = 'r2'),
      'settings.values': (j) => void (j.settings.values.seed = 2),
      'settings.models': (j) => void (j.settings.models.unet = 'u2'),
      'settings.loras strength': (j) => void (j.settings.loras[0].strength = 2),
      'settings.loras triggers': (j) => void (j.settings.loras[0].triggers = []),
      tags: (j) => void (j.tags = ['b'])
    }
    for (const [name, change] of Object.entries(changes)) {
      const b = base()
      change(b)
      expect(sameJob(base(), b), name).toBe(false)
      expect(sameJob(b, base()), `${name} reversed`).toBe(false)
    }
  })
})
