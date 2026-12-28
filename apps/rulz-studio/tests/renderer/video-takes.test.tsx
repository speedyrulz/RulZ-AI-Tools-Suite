import type { WindowItem } from '@shared/ipc'
import type { LibraryItem } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { VideoBar, VideoPreview } from '@renderer/components/video/VideoPanels'
import { api } from '@renderer/lib/api'
import { batchRendering, batchTakes, estimateText, medianSeconds, takeSeeds, type TimeKey } from '@renderer/lib/takes'
import { useJobs } from '@renderer/stores/jobs'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads a store's initial state: serve the current one (same trick as smoke.test.tsx).
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const store = z.createStore(init)
      const live = { ...store, getInitialState: store.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, store)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement> | null): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
const v = () => useVideo.getState()
const fake = () => h.fake.fake
const lists = () => fake().state.submittedLists
const seedsOf = (i: number) => lists()[i].jobs.map((j) => j.settings.values.seed)

beforeEach(async () => {
  h = await boot({ withVideo: true })
  v().setPrompt('a sailor on a harbour wall')
})
afterEach(teardown)

/** Lets the fake render every queued job, then reads the batch as the preview does. */
async function renderAll(): Promise<WindowItem[]> {
  for (let i = 0; i < 40; i++) fake().advance()
  useJobs.getState().setJobs(await api().queue.list())
  await v().loadBatch(true)
  return v().batchClips
}

describe('take seeds', () => {
  it('counts up and goes on at 0 after the largest seed', () => {
    expect(takeSeeds('count', 10, 3)).toEqual([10, 11, 12])
    expect(takeSeeds('count', MAX_SEED, 3)).toEqual([MAX_SEED, 0, 1])
  })

  it('random seeds are all different, even when the dice repeat', () => {
    const seeds = takeSeeds('random', 0, 8, () => 0)
    expect(new Set(seeds).size).toBe(8)
  })
})

describe('Clips', () => {
  it('is kept from 1 to 8', () => {
    v().setClips(20)
    expect(v().clips).toBe(8)
    v().setClips(0)
    expect(v().clips).toBe(1)
  })

  it('one clip is the plain submit', async () => {
    expect(await v().generate()).toBe(true)
    expect(fake().state.submitted).toHaveLength(1)
    expect(lists()).toHaveLength(0)
  })

  it('fixed seed: one job per clip, seeds counting up, everything else the same, and "last" is the first', async () => {
    v().setClips(3)
    v().setSeedMode('fixed')
    v().setSeed(500)
    expect(await v().generate()).toBe(true)
    expect(fake().state.submitted).toHaveLength(0)
    expect(seedsOf(0)).toEqual([500, 501, 502])
    const rest = lists()[0].jobs.map((j) => ({ ...j.settings, values: { ...j.settings.values, seed: 0 } }))
    expect(rest[1]).toEqual(rest[0])
    expect(rest[2]).toEqual(rest[0])
    expect(v().lastSeed).toBe(500)
    v().setSeedMode('last')
    await v().generate()
    expect(seedsOf(1)).toEqual([500, 501, 502])
  })

  it('random: each clip its own seed; a reference picture stays linked', async () => {
    v().setClips(4)
    v().setMode('reference')
    const item = fake().state.items.find((i) => i.kind === 'image')!
    await v().openWithPicture(item)
    expect(await v().generate()).toBe(true)
    expect(new Set(seedsOf(0)).size).toBe(4)
    expect(v().lastSeed).toBe(seedsOf(0)[0])
    expect(lists()[0].sourceItemId).toBe(item.id)
  })

  it('the button says how many clips', () => {
    expect(html(VideoBar)).toContain('Generate')
    v().setClips(4)
    expect(html(VideoBar)).toContain('Render 4 clips')
  })
})

describe('the strip', () => {
  async function run(clips = 3): Promise<WindowItem[]> {
    v().setClips(clips)
    v().setSeedMode('fixed')
    v().setSeed(70)
    await v().generate()
    return renderAll()
  }

  it('keeps the live preview while other clips render, and offers no choice yet', async () => {
    v().setClips(2)
    v().setSeedMode('fixed')
    v().setSeed(70)
    await v().generate()
    // Until one of the two is done and the other has started.
    const mine = () => fake().state.jobs.filter((j) => j.batchId === v().batchId)
    while (!(mine()[0].state === 'done' && mine()[1].state === 'running')) fake().advance()
    useJobs.getState().setJobs(await api().queue.list())
    await v().loadBatch(true)
    expect(v().batchClips).toHaveLength(1)
    const out = html(VideoPreview)
    expect(out).toContain('Live preview')
    expect(out).toContain('Clip 2 of 2')
    expect(out).toContain('Seed 70')
    expect(out).not.toContain('Keep only this one')
  })

  it('labels each finished clip by seed and offers the choice', async () => {
    await run()
    const out = html(VideoPreview)
    for (const t of ['Your clips', 'Seed 70', 'Seed 71', 'Seed 72', 'Keep only this one']) expect(out).toContain(t)
    expect(out.match(/<video/g)).toHaveLength(3)
  })

  it('labels variations by prompt', async () => {
    await v().generateVariations(['a red boat', 'a blue boat'])
    await renderAll()
    const out = html(VideoPreview)
    expect(out).toContain('a red boat')
    expect(out).toContain('a blue boat')
    expect(out).not.toContain('Seed ')
  })

  it('shows a failed clip with its reason', async () => {
    v().setClips(2)
    await v().generate()
    const jobs = (await api().queue.list()).filter((j) => j.batchId === v().batchId)
    useJobs.getState().setJobs([{ ...jobs[0], state: 'failed', error: 'Out of memory on the card.' }, jobs[1]])
    const takes = batchTakes(useJobs.getState().jobs, [], v().batchId!, false)
    expect(takes).toMatchObject([{ kind: 'failed', state: 'failed', reason: 'Out of memory on the card.' }])
    expect(batchRendering(useJobs.getState().jobs, v().batchId!)).toBe(true)
    expect(html(VideoPreview)).toContain('Out of memory on the card.')
  })

  it('follows deletes made elsewhere', async () => {
    const [a, b, c] = await run()
    await api().library.trash([a.id])
    await v().loadBatch(true)
    expect(v().batchClips.map((i) => i.id)).toEqual([b.id, c.id])
    await api().library.trash([b.id, c.id])
    await v().loadBatch(true)
    expect(html(VideoPreview)).toContain('not in the library any more')
  })

  it('Keep only this one recycles the other clips of the batch and nothing else', async () => {
    const source = fake().state.items.find((i) => i.kind === 'video')!
    const [a, b, c] = await run()
    // Even if the caller names the source clip, it is not of this batch.
    await v().keepOnly(b.id, [a.id, c.id, source.id])
    expect(fake().state.trashed).toEqual([a.id, c.id])
    expect(v().batchClips.map((i) => i.id)).toEqual([b.id])
    expect(h.infos).toContain('2 clips moved to the Recycle Bin.')
  })

  it('moves nothing when the clip to keep is gone', async () => {
    const [a, b, c] = await run()
    await api().library.trash([b.id])
    await v().keepOnly(b.id, [a.id, c.id])
    expect(fake().state.trashed).toEqual([b.id])
    expect(h.errors[0]).toContain('nothing was moved')
  })

  it('reports clips that could not be moved and keeps them', async () => {
    const [a, b, c] = await run()
    const real = fake().state.items
    h.fake.library.trash = async (ids) => {
      fake().state.items = real.filter((i) => i.id !== ids[0])
      return { trashed: [ids[0]], failed: [{ id: ids[1], error: 'The file is in use.' }] }
    }
    await v().keepOnly(a.id, [b.id, c.id])
    expect(h.errors[0]).toBe('1 clip could not be moved to the Recycle Bin and stayed: The file is in use.')
    expect(v().batchClips.map((i) => i.id)).toEqual([a.id, c.id])
  })
})

describe('the time estimate', () => {
  const key: TimeKey = { recipeId: 'r', variantId: 'v', length: 124, width: 1024, height: 576, serverId: 's' }
  const clip = (execS: number, patch: Partial<TimeKey> = {}): LibraryItem => {
    const k = { ...key, ...patch }
    return {
      kind: 'video',
      server: { id: k.serverId },
      settings: { recipeId: k.recipeId, variantId: k.variantId, values: { length: k.length, width: k.width, height: k.height } },
      timings: { execS }
    } as unknown as LibraryItem
  }

  it('takes the middle time of clips alike on the same card only', () => {
    const others = (Object.entries({ recipeId: 'x', variantId: 'x', length: 56, width: 640, height: 640, serverId: 'x' }) as [keyof TimeKey, never][]).map(([k, val]) => clip(9999, { [k]: val }))
    expect(medianSeconds([clip(200), clip(900), clip(240), ...others], key)).toBe(240)
    expect(medianSeconds([clip(200), clip(300)], key)).toBe(250)
    expect(medianSeconds(others, key)).toBeNull()
  })

  it('says the time for all clips', () => {
    expect(estimateText(240, 4)).toContain('About 16 min for 4 clips')
    expect(estimateText(45, 1)).toContain('About 45 s for the clip')
  })
})
