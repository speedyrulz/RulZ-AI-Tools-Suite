import type { InputInfo, Job } from '@shared/types'
import { VIDEO_DEFAULT_FRAMES } from '@shared/video'
import { FAKE_RECIPES, fakeRef } from '@renderer/dev/fakeStudio'
import { groupRecipes } from '@renderer/lib/create'
import { recipesForTab, visibleTabs } from '@renderer/lib/edit'
import { filtersToQuery, EMPTY_FILTERS, detailRows } from '@renderer/lib/gallery'
import { formatLeft, recipeForMode, videoLoras, videoTimeLeft } from '@renderer/lib/video'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useApp } from '@renderer/stores/app'
import { useVideo } from '@renderer/stores/video'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  h = await boot({ withVideo: true })
})
afterEach(teardown)

const v = () => useVideo.getState()
const REF: InputInfo = { ref: fakeRef('ref-picture'), kind: 'image', width: 832, height: 1216, bytes: 1000 }

describe('video logic', () => {
  it('Create, Edit and the Test page never list the video recipes', () => {
    const recipes = useCatalog.getState().recipes
    expect(recipes.filter((r) => r.family === 'minimax-h3-video')).toHaveLength(3)
    expect(groupRecipes(recipes).map((g) => g.family)).not.toContain('minimax-h3-video')
    expect(useCreate.getState().recipeId).not.toMatch(/video/)
    for (const tab of ['image-to-image', 'inpaint', 'upscale', 'edit'] as const) {
      expect(recipesForTab(recipes, tab).some((r) => r.id.includes('video'))).toBe(false)
    }
    expect(visibleTabs(recipes)).not.toContain('text-to-video')
    expect(visibleTabs(recipes)).not.toContain('extend-video')
  })

  it('offers only video LoRAs and never the adapter file', () => {
    const recipe = recipeForMode(useCatalog.getState().recipes, 'text')
    const offered = videoLoras(useCatalog.getState().loras, recipe).map((l) => l.file)
    expect(offered).toEqual(['h3video/example_motion.safetensors'])
  })

  it('time left: progress based while sampling, then Decoding', () => {
    const job = (patch: Partial<Job>): Job => ({ id: 'j', batchId: 'b', index: 0, settings: FAKE_RECIPES[0] as never, sentPrompt: '', state: 'running', createdAt: 0, resultIds: [], ...patch })
    expect(videoTimeLeft(job({ state: 'queued' }), 0)).toBeNull()
    expect(videoTimeLeft(job({}), 0)).toBe('Starting')
    // startedAt is when step 1 had finished: the first report (value 1) has no speed yet
    expect(videoTimeLeft(job({ sampling: { startedAt: 0 }, progress: { value: 1, max: 6 } }), 5_000)).toBe('Estimating')
    // report 2 of 6 came 60 s after step 1: 60 s a step, 4 steps left, plus the 60 s decode
    expect(videoTimeLeft(job({ sampling: { startedAt: 0 }, progress: { value: 2, max: 6 } }), 60_000)).toBe('5 min left')
    // report 5 of 6 after 50 s: 4 steps done in 50 s (12.5 s each), 1 step left, plus the 60 s decode
    expect(videoTimeLeft(job({ sampling: { startedAt: 0 }, progress: { value: 5, max: 6 } }), 50_000)).toBe('73 s left')
    // the case that read 48 s for a 284 s job: 25 steps, step 2 reported 6 s after step 1, now 23 steps left (6 s each) plus the decode
    expect(videoTimeLeft(job({ sampling: { startedAt: 0 }, progress: { value: 2, max: 25 } }), 6_000)).toBe('3 min left')
    expect(videoTimeLeft(job({ sampling: { startedAt: 0, doneAt: 70_000 }, progress: { value: 6, max: 6 } }), 90_000)).toBe('Decoding')
    expect(videoTimeLeft(job({ state: 'collecting' }), 0)).toBe('Saving')
    expect(formatLeft(0)).toBe('1 s left')
  })

  it('the Gallery filter asks for kind video, and a clip lists its length', () => {
    expect(filtersToQuery({ ...EMPTY_FILTERS, videosOnly: true }).kind).toBe('video')
    expect(filtersToQuery({ ...EMPTY_FILTERS, gridsOnly: true, videosOnly: true }).kind).toBe('grid')
    const clip = h.fake.fake.state.items.find((i) => i.kind === 'video')!
    expect(detailRows(clip).find((r) => r.label === 'Length')?.value).toContain('124 frames')
  })
})

describe('video store', () => {
  it('starts on text mode with the 5 second default', () => {
    expect(v().mode).toBe('text')
    expect(v().seconds).toBe(5)
    expect(v().recipe()?.id).toBe('minimax-h3-video-t2v')
    expect(v().blocker()).toBe('Write a prompt first.')
  })

  it('Generate submits the clip with its frames, size and no image in text mode', async () => {
    v().setPrompt('a sailor on a harbour wall')
    v().setSeconds(5)
    expect(await v().generate()).toBe(true)
    const req = h.fake.fake.state.submitted[0]
    expect(req.settings.recipeId).toBe('minimax-h3-video-t2v')
    expect(req.settings.values).toMatchObject({ prompt: 'a sailor on a harbour wall', length: VIDEO_DEFAULT_FRAMES, width: 1024, height: 576 })
    expect(req.settings.values.image).toBeUndefined()
    expect(req.count).toBe(1)
    expect(v().batchId).not.toBeNull()
  })

  it('reference mode needs a picture and sends its ref', async () => {
    v().setMode('reference')
    v().setPrompt('she turns and smiles')
    expect(v().blocker()).toBe('Pick a reference picture first.')
    expect(await v().generate()).toBe(false)
    h.fake.fake.state.nextPick = REF
    expect(await v().pickFile()).toBe(true)
    expect(v().blocker()).toBeNull()
    expect(await v().generate()).toBe(true)
    const req = h.fake.fake.state.submitted[0]
    expect(req.settings.recipeId).toBe('minimax-h3-video-r2v')
    expect(req.settings.values.image).toBe(REF.ref)
  })

  it('seed modes: random, fixed and same as last', async () => {
    v().setPrompt('x')
    v().setSeedMode('fixed')
    v().setSeed(4242)
    await v().generate()
    expect(h.fake.fake.state.submitted[0].settings.values.seed).toBe(4242)
    v().setSeedMode('last')
    await v().generate()
    expect(h.fake.fake.state.submitted[1].settings.values.seed).toBe(4242)
    v().setSeedMode('random')
    await v().generate()
    expect(h.fake.fake.state.submitted[2].settings.values.seed).not.toBe(4242)
  })

  it('15 seconds is 362 frames, the longest clip', async () => {
    v().setPrompt('x')
    v().setSeconds(15)
    await v().generate()
    expect(h.fake.fake.state.submitted[0].settings.values.length).toBe(362)
  })

  it('Use these settings and Same with a new seed go back to the Video page', async () => {
    v().setPrompt('first')
    await v().generate()
    const clip = h.fake.fake.state.items.find((i) => i.kind === 'video')!
    useApp.getState().setPage('gallery')
    useCreate.getState().applyItem(clip)
    await new Promise((r) => setTimeout(r, 0))
    expect(useApp.getState().page).toBe('video')
    expect(v().prompt).toContain('sailor')
    expect(v().seedMode).toBe('fixed')
    expect(v().seconds).toBeCloseTo(124 / 24, 1)

    useApp.getState().setPage('gallery')
    expect(await useCreate.getState().sameWithNewSeed(clip)).toBe(true)
    expect(useApp.getState().page).toBe('video')
    const sent = h.fake.fake.state.submitted.at(-1)!
    expect(sent.settings.recipeId).toBe('minimax-h3-video-t2v')
    expect(sent.settings.values.seed).not.toBe(clip.settings.values.seed)
  })

  it('Use these settings reproduces the exact frame count (90 frames stays 90)', async () => {
    const clip = structuredClone(h.fake.fake.state.items.find((i) => i.kind === 'video')!)
    clip.settings.values.length = 90
    await v().applyItem(clip)
    expect(v().frames).toBe(90)
    await v().generate()
    expect(h.fake.fake.state.submitted.at(-1)!.settings.values.length).toBe(90)
  })

  it('an older, slower check never overwrites a newer one (changed adapter file)', async () => {
    const real = h.fake.recipes.check.bind(h.fake.recipes)
    let n = 0
    h.fake.recipes.check = async (...args: Parameters<typeof real>) => {
      const mine = ++n
      const out = await real(...args)
      if (mine === 1) await new Promise((r) => setTimeout(r, 30))
      return out.map((c) => ({ ...c, missingNodes: [`call${mine}`] }))
    }
    const first = v().runCheck()
    const second = v().runCheck()
    await Promise.all([first, second])
    expect(v().checks?.[0].missingNodes).toEqual(['call2'])
  })

  it('Make a video from a gallery picture opens reference mode with it', async () => {
    const picture = h.fake.fake.state.items.find((i) => i.kind === 'image')!
    expect(await v().openWithPicture(picture)).toBe(true)
    expect(v().mode).toBe('reference')
    expect(v().reference?.itemId).toBe(picture.id)
    expect(useApp.getState().page).toBe('video')
  })
})
