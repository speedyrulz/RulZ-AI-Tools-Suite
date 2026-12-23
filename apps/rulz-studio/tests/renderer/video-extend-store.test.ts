import type { ClipInfo, LibraryItem } from '@shared/types'
import { EXTEND_DEFAULT_FRAMES, EXTEND_MIN_FRAMES, extendedFrames } from '@shared/video'
import { fakeClipInfo, fakeRef } from '@renderer/dev/fakeStudio'
import { clipParts, detailRows } from '@renderer/lib/gallery'
import { modeOfTask, recipeForMode, snapExtendLength, addsText, totalText } from '@renderer/lib/video'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useVideo } from '@renderer/stores/video'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  h = await boot({ withVideo: true, withExtended: true })
})
afterEach(teardown)

const v = () => useVideo.getState()
const state = () => h.fake.fake.state
const sourceClip = (): LibraryItem => state().items.find((i) => i.kind === 'video' && !i.clip)!
const extendedClip = (): LibraryItem => state().items.find((i) => i.kind === 'video' && i.clip)!
const picture = (): LibraryItem => state().items.find((i) => i.kind === 'image')!
const later = (ms = 0) => new Promise((r) => setTimeout(r, ms))

describe('logic of the extend mode', () => {
  it('knows the mode and its recipe', () => {
    expect(modeOfTask('extend-video')).toBe('extend')
    expect(recipeForMode(useCatalog.getState().recipes, 'extend')?.id).toBe('minimax-h3-video-extend')
  })

  it('slider steps are 56 + 17 k and stay inside the room the clip leaves', () => {
    expect(snapExtendLength(124, 141)).toBe(141)
    expect(snapExtendLength(124, 145)).toBe(141)
    expect(snapExtendLength(124, 10)).toBe(EXTEND_MIN_FRAMES)
    // a 1400-frame clip has room for 73 frames of render only
    expect(snapExtendLength(1400, 141)).toBe(73)
    expect(snapExtendLength(null, 500)).toBe(500 - ((500 - 56) % 17))
  })

  it('says what the extension adds and how long the clip gets', () => {
    expect(addsText(141)).toBe('Adds 4.3 s')
    expect(totalText(124, 141)).toBe('9.4 s in total, at most 60 s')
    expect(totalText(328, 141)).toBe('17.9 s in total, at most 60 s')
  })
})

describe('Extend from the Gallery', () => {
  it('copies the clip, takes its settings and size, and opens the Video page', async () => {
    const clip = sourceClip()
    clip.settings.loras = [{ file: 'h3video/example_motion.safetensors', strength: 0.7, triggers: [] }]
    v().setSize(768, 448)
    expect(await v().openWithClip(clip)).toBe(true)
    expect(state().calls).toContain(`inputs.clipFromItem:${clip.id}`)
    expect(v().mode).toBe('extend')
    expect(v().clip).toMatchObject({ width: 1024, height: 576, frames: 124, joins: [], itemId: clip.id })
    expect(v().clip?.ref).toMatch(/^clip:[0-9a-f]{64}$/)
    expect([v().width, v().height]).toEqual([1024, 576])
    expect(v().prompt).toBe(clip.settings.values.prompt)
    expect(v().loras.map((l) => l.file)).toEqual(['h3video/example_motion.safetensors'])
    expect(v().seedMode).toBe('random')
    expect(v().extendFrames).toBe(EXTEND_DEFAULT_FRAMES)
    expect(useApp.getState().page).toBe('video')
    expect(v().recipe()?.id).toBe('minimax-h3-video-extend')
    expect(v().blocker()).toBeNull()
  })

  it('changes nothing and says why when the clip is refused', async () => {
    useApp.getState().setPage('gallery')
    v().setPrompt('mine')
    const before = { mode: v().mode, prompt: v().prompt, clip: v().clip, width: v().width }
    expect(await v().openWithClip(picture())).toBe(false)
    expect(h.errors.at(-1)).toContain('Only a clip can be extended')
    // a clip that is too short
    const short = structuredClone(sourceClip())
    short.video!.frames = 40
    state().items.unshift(short)
    short.id = 'short-clip'
    expect(await v().openWithClip(short)).toBe(false)
    expect(h.errors.at(-1)).toContain('too short')
    expect({ mode: v().mode, prompt: v().prompt, clip: v().clip, width: v().width }).toEqual(before)
    expect(useApp.getState().page).toBe('gallery')
  })

  it('refuses when the extend recipe is not installed', async () => {
    useCatalog.setState({ recipes: useCatalog.getState().recipes.filter((r) => r.task !== 'extend-video') })
    expect(await v().openWithClip(sourceClip())).toBe(false)
    expect(v().mode).toBe('text')
    expect(h.errors.at(-1)).toContain('not installed')
  })

  it('an answer that comes late does not overwrite what the user did meanwhile', async () => {
    const real = h.fake.inputs.clipFromItem.bind(h.fake.inputs)
    let release: () => void = () => undefined
    h.fake.inputs.clipFromItem = async (id) => {
      await new Promise<void>((r) => (release = r))
      return real(id)
    }
    useApp.getState().setPage('gallery')
    const pending = v().openWithClip(sourceClip())
    await later()
    v().setMode('reference')
    v().setPrompt('typed meanwhile')
    release()
    expect(await pending).toBe(false)
    expect(v().mode).toBe('reference')
    expect(v().clip).toBeNull()
    expect(v().prompt).toBe('typed meanwhile')
    expect(useApp.getState().page).toBe('gallery')
  })

  it('of two quick opens the newer one wins even when the older answer comes last', async () => {
    const real = h.fake.inputs.clipFromItem.bind(h.fake.inputs)
    const older = sourceClip()
    const second = structuredClone(older)
    second.id = 'second-clip'
    second.video = { fps: 24, frames: 226, durationS: 226 / 24 }
    state().items.unshift(second)
    const releases: Record<string, () => void> = {}
    h.fake.inputs.clipFromItem = async (id) => {
      if (id !== second.id) await new Promise<void>((r) => (releases[id] = r))
      return real(id)
    }
    const first = v().openWithClip(older)
    await later()
    expect(await v().openWithClip(second)).toBe(true)
    releases[older.id]()
    expect(await first).toBe(false)
    expect(v().clip?.itemId).toBe('second-clip')
    expect(v().clip?.frames).toBe(226)
  })
})

describe('switching modes', () => {
  it('keeps the text length and reference picture, and gives the other modes their size back', async () => {
    const clip = sourceClip()
    clip.width = 832
    clip.height = 480
    v().setSize(768, 448)
    v().setSeconds(7)
    v().setMode('reference')
    h.fake.fake.state.nextPick = { ref: fakeRef('ref'), kind: 'image', width: 640, height: 640, bytes: 5 }
    await v().pickFile()
    const reference = v().reference
    const frames = v().frames
    expect(await v().openWithClip(clip)).toBe(true)
    expect([v().width, v().height]).toEqual([832, 480])
    v().setSize(576, 1024) // no size choice in extend mode
    expect([v().width, v().height]).toEqual([832, 480])
    v().setExtendFrames(192)
    expect(v().frames).toBe(frames)
    expect(v().seconds).toBe(7)
    expect(v().reference).toEqual(reference)
    v().setMode('text')
    expect([v().width, v().height]).toEqual([768, 448])
    expect(v().frames).toBe(frames)
    expect(v().clip?.itemId).toBe(clip.id)
    v().setMode('extend')
    expect([v().width, v().height]).toEqual([832, 480])
    expect(v().extendFrames).toBe(192)
    v().setMode('reference')
    expect([v().width, v().height]).toEqual([768, 448])
    expect(v().reference).toEqual(reference)
  })

  it('opening a second clip keeps the size the other modes had', async () => {
    v().setSize(768, 448)
    await v().openWithClip(sourceClip())
    const other = structuredClone(sourceClip())
    other.id = 'other-clip'
    other.width = 576
    other.height = 1024
    state().items.unshift(other)
    await v().openWithClip(other)
    expect([v().width, v().height]).toEqual([576, 1024])
    v().setMode('text')
    expect([v().width, v().height]).toEqual([768, 448])
  })

  it('Use these settings of a picture restores that picture size even from extend mode', async () => {
    await v().openWithClip(sourceClip())
    const t2v = structuredClone(sourceClip())
    t2v.settings.values.width = 576
    t2v.settings.values.height = 1024
    await v().applyItem(t2v)
    expect(v().mode).toBe('text')
    expect([v().width, v().height]).toEqual([576, 1024])
    expect(v().plainSize).toBeNull()
  })
})

describe('building the job', () => {
  it('sends the clip, its size and the render length; the model recipe is the extend one', async () => {
    await v().openWithClip(sourceClip())
    v().setExtendFrames(192)
    const settings = v().buildSettings(5)!
    expect(settings.recipeId).toBe('minimax-h3-video-extend')
    expect(settings.values).toMatchObject({ clip: v().clip!.ref, width: 1024, height: 576, length: 192, seed: 5 })
    expect(settings.values.image).toBeUndefined()
  })

  it('cuts the length to the room the 60 second limit leaves', async () => {
    await v().openWithClip(sourceClip())
    useVideo.setState({ clip: { ...v().clip!, frames: 1400 }, extendFrames: 141 })
    expect(v().buildSettings(1)!.values.length).toBe(73)
    expect(v().blocker()).toBeNull()
    useVideo.setState({ clip: { ...v().clip!, frames: 1440 } })
    expect(v().blocker()).toBe('There is no room left to extend this clip: 60 seconds is the limit.')
  })

  it('blocks without a clip, in the words of the page', () => {
    v().setMode('extend')
    v().setPrompt('x')
    expect(v().blocker()).toBe('Open a clip in the Gallery and choose Extend.')
  })

  it('Generate and the prompt helper variations file the result under the clip', async () => {
    const clip = sourceClip()
    await v().openWithClip(clip)
    expect(await v().generate()).toBe(true)
    expect(state().submitted.at(-1)!.sourceItemId).toBe(clip.id)
    expect(state().submitted.at(-1)!.settings.values.clip).toBe(v().clip!.ref)
    expect(await v().generateVariations(['a', 'b'])).toBe(true)
    const list = state().submittedLists.at(-1)!
    expect(list.sourceItemId).toBe(clip.id)
    expect(list.jobs.map((j) => j.settings.values.prompt)).toEqual(['a', 'b'])
    expect(list.jobs.every((j) => j.settings.values.clip === v().clip!.ref && j.settings.values.length === EXTEND_DEFAULT_FRAMES)).toBe(true)
  })

  it('the extended clip is filed as a new item with its parts, the original stays', async () => {
    const clip = sourceClip()
    await v().openWithClip(clip)
    await v().generate()
    // the sample jobs of the fake go first
    let made: LibraryItem | null = null
    for (let i = 0; i < 40 && made?.settings.recipeId !== 'minimax-h3-video-extend'; i++) made = h.fake.fake.advance()
    if (!made) throw new Error('The extension was not made')
    expect(made.id).not.toBe(clip.id)
    expect(made.sourceItemId).toBe(clip.id)
    expect(made.video?.frames).toBe(extendedFrames(124, EXTEND_DEFAULT_FRAMES))
    expect(made.clip?.joins).toEqual([124])
    expect(state().items.find((i) => i.id === clip.id)?.video?.frames).toBe(124)
  })
})

describe('Use these settings and Same with a new seed of an extended clip', () => {
  it('restores the clip it went on from and the render length, not the length of the result', async () => {
    const item = extendedClip()
    v().setSeconds(9)
    const frames = v().frames
    await v().applyItem(item)
    expect(v().mode).toBe('extend')
    expect(v().clip).toMatchObject({ frames: 124, width: 1024, height: 576, itemId: item.sourceItemId })
    expect(v().extendFrames).toBe(EXTEND_DEFAULT_FRAMES)
    expect(v().extendFrames).not.toBe(item.video!.frames)
    expect(v().frames).toBe(frames)
    expect(v().prompt).toBe(item.settings.values.prompt)
    expect(v().note).toBeNull()
    expect(v().buildSettings(1)!.values.clip).toBe(item.settings.values.clip)
    expect(useApp.getState().page).toBe('video')
    expect(await v().generate()).toBe(true)
    expect(state().submitted.at(-1)!.sourceItemId).toBe(item.sourceItemId)
  })

  it('goes through Use these settings in the Gallery', async () => {
    useApp.getState().setPage('gallery')
    useCreate.getState().applyItem(extendedClip())
    await later()
    expect(useApp.getState().page).toBe('video')
    expect(v().mode).toBe('extend')
  })

  it('says plainly when the stored clip is gone, and still restores the rest', async () => {
    const item = extendedClip()
    delete state().clips[item.settings.values.clip as string]
    await v().applyItem(item)
    expect(v().mode).toBe('extend')
    expect(v().clip).toBeNull()
    expect(v().prompt).toBe(item.settings.values.prompt)
    expect(v().note).toContain('not stored any more')
    expect(v().blocker()).toBe('Open a clip in the Gallery and choose Extend.')
  })

  it('Same with a new seed is refused plainly when the stored clip is gone, and queues otherwise', async () => {
    const item = extendedClip()
    expect(await useCreate.getState().sameWithNewSeed(item)).toBe(true)
    const sent = state().submitted.at(-1)!
    expect(sent.sourceItemId).toBe(item.sourceItemId)
    expect(sent.settings.values.clip).toBe(item.settings.values.clip)
    delete state().clips[item.settings.values.clip as string]
    const n = state().submitted.length
    expect(await useCreate.getState().sameWithNewSeed(item)).toBe(false)
    expect(state().submitted.length).toBe(n)
    expect(h.errors.at(-1)).toContain('not stored any more')
  })

  it('an Use these settings that answers late does not overwrite a newer one', async () => {
    const real = h.fake.inputs.clipInfo.bind(h.fake.inputs)
    let release: () => void = () => undefined
    h.fake.inputs.clipInfo = async (ref) => {
      await new Promise<void>((r) => (release = r))
      return real(ref)
    }
    const slow = v().applyItem(extendedClip())
    await later()
    h.fake.inputs.clipInfo = real
    await v().applyItem(sourceClip())
    release()
    await slow
    expect(v().mode).toBe('text')
  })
})

describe('the Parts row of the Gallery', () => {
  it('lists each part of an extended clip, a plain clip has none', () => {
    const rows = detailRows(extendedClip())
    expect(rows.find((r) => r.label === 'Parts')?.value).toBe('2: 0.0 to 5.2 s, 5.2 to 9.4 s')
    expect(detailRows(sourceClip()).some((r) => r.label === 'Parts')).toBe(false)
    const twice = structuredClone(extendedClip())
    twice.clip = { joins: [124, 226] }
    twice.video = { fps: 24, frames: 328, durationS: 328 / 24 }
    expect(detailRows(twice).find((r) => r.label === 'Parts')?.value).toBe('3: 0.0 to 5.2 s, 5.2 to 9.4 s, 9.4 to 13.7 s')
  })

  it('never shows the clip reference as text, and skips numbers that do not add up', () => {
    const item = extendedClip()
    const text = JSON.stringify(detailRows(item))
    expect(text).not.toContain('clip:')
    expect(text).not.toContain(String(item.settings.values.clip))
    expect(clipParts({ ...item, clip: { joins: [226, 124] } })).toBeNull()
    expect(clipParts({ ...item, clip: { joins: [] } })).toBeNull()
  })

  it('fakeClipInfo is stable for one item', () => {
    const a: ClipInfo = fakeClipInfo(sourceClip())
    expect(fakeClipInfo(sourceClip())).toEqual(a)
  })
})
