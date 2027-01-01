// Clips made larger by RulZ Video Upscaler: the sizes, the dialog, the detail view, the take strip, the Video page's switch
// and the Queue page's card, clicked through on the fake API.
import { act, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { WindowItem } from '@shared/ipc'
import type { LibraryItem } from '@shared/types'
import { Actions, DetailDialog } from '@renderer/components/gallery/Detail'
import { Tile } from '@renderer/components/gallery/Grid'
import { TakeStrip } from '@renderer/components/video/Takes'
import { AutoUpscaleCard } from '@renderer/components/upscale/AutoUpscaleCard'
import { makeUpscaledItem, makeVideoItem, sampleClipUpscales } from '@renderer/dev/fakeStudio'
import { clipsToUpscale, entryOf, madeSize, upscaleLeft } from '@renderer/lib/clipUpscale'
import { detailRows } from '@renderer/lib/gallery'
import { GalleryPage } from '@renderer/pages/GalleryPage'
import { QueuePage } from '@renderer/pages/QueuePage'
import { useApp } from '@renderer/stores/app'
import { useClipUpscale } from '@renderer/stores/clipUpscale'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { useVideo } from '@renderer/stores/video'
import { focused, miniDom, type MiniNode } from './miniDom'
import { boot, teardown, type Harness } from './helpers'

vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
// Radix's dialog as far as these tests need it: the window is there while it is open.
vi.mock('@radix-ui/react-dialog', async () => {
  const { createElement: h } = await import('react')
  type P = { children?: ReactNode; open?: boolean }
  const plain = ({ children }: P): ReactNode => h('div', null, children)
  return {
    Root: ({ open, children }: P) => (open ? children : null),
    Portal: ({ children }: P) => children,
    Overlay: () => null,
    Title: plain,
    Close: () => null,
    Content: ({ children }: P) => h('div', { role: 'dialog' }, children)
  }
})
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', { addEventListener: () => undefined, removeEventListener: () => undefined, clearTimeout, setTimeout })

let h: Harness
let box: MiniNode
let root: Root
let stopEvents: () => void = () => undefined
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
/** Does something and lets every answer of the fake (which needs no time) arrive. */
const go = async (what: () => unknown): Promise<void> => {
  await act(async () => void what())
  await act(async () => new Promise((r) => setTimeout(r, 0)))
}
const button = (label: string): MiniNode | undefined => box.button(label)
const click = async (label: string, inside: MiniNode = box): Promise<void> => {
  const b = inside.button(label)
  if (!b) throw new Error(`No button "${label}"`)
  b.focus()
  await go(() => b.click())
}
const dialog = (): MiniNode => box.querySelectorAll('[role="dialog"]').at(-1)!
const radio = (text: string): MiniNode => dialog().all((n) => n.getAttribute('role') === 'radio' && n.textContent === text)[0]
const text = (): string => box.textContent
const fake = () => h.fake.fake
const calls = (): string[] => fake().state.calls.filter((c) => c.startsWith('clipUpscale.') && c !== 'clipUpscale.state')
const clip = (): LibraryItem => fake().state.items.find((i) => i.id === makeVideoItem().id)!

const MISSING = { ok: false as const, reason: 'RulZ Video Upscaler is not installed.' }

/** `upscales` fills the list, with its result in the library; `missing` is a PC without the upscaler. */
async function start({ upscales, missing, ...o }: NonNullable<Parameters<typeof boot>[0]> & { upscales?: boolean; missing?: boolean } = {}): Promise<void> {
  stopEvents()
  teardown()
  useClipUpscale.setState(useClipUpscale.getInitialState(), true)
  h = await boot({ withVideo: true, ...o })
  stopEvents = startEvents()
  const { state } = fake()
  if (missing) state.clipUpscale.upscaler = MISSING
  if (upscales) {
    state.items.unshift(makeUpscaledItem())
    state.clipUpscale.list = sampleClipUpscales()
    fake().emitClipUpscales()
  }
}

beforeEach(async () => {
  await start()
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(async () => {
  await act(async () => root.unmount())
  stopEvents()
  stopEvents = () => undefined
  teardown()
})

const actions = (item = clip()): ReactNode => <Actions item={item} onClose={() => undefined} />

describe('the numbers', () => {
  it('gives the sizes RulZ Video Upscaler makes', () => {
    expect(madeSize({ width: 1024, height: 1024 }, 'fullhd')).toEqual({ width: 1472, height: 1472 })
    expect(madeSize({ width: 1024, height: 1024 }, '2k')).toEqual({ width: 1536, height: 1536 })
    expect(madeSize({ width: 1024, height: 576 }, '2k')).toEqual({ width: 2048, height: 1152 })
  })

  it('says long times in hours', () => {
    expect([upscaleLeft(40), upscaleLeft(1800), upscaleLeft(8100)]).toEqual(['40 s left', '30 min left', '2 h 15 min left'])
  })

  it('leaves out clips that are upscaled, or wait or run already', () => {
    const a = makeVideoItem()
    const b = { ...makeVideoItem(), id: 'b' }
    const [waiting] = sampleClipUpscales()
    const plan = clipsToUpscale([a, b, makeUpscaledItem()], [{ ...waiting, itemId: 'b' }])
    expect(plan.ready.map((i) => i.id)).toEqual([a.id])
    expect(plan.leftOut).toEqual(['1 clip left out: upscaled already.', '1 clip left out: waiting or running already.'])
  })

  it('takes the entry that works before a newer one that ended', () => {
    const [waiting] = sampleClipUpscales()
    const list = [{ ...waiting, id: 'new', state: 'failed' as const }, { ...waiting, id: 'old' }]
    expect(entryOf(list, waiting.itemId)?.id).toBe('old')
  })
})

describe('a clip in the detail view', () => {
  it('asks for size and speed, shows the size this clip gets, and adds it', async () => {
    await show(actions())
    await click('Upscale')
    expect(text()).toContain('This clip is 1024 x 576 and becomes 1920 x 1088.')
    expect(text()).toContain('minutes to hours')
    await go(() => radio('2K').click())
    await go(() => radio('Full').click())
    expect(text()).toContain('becomes 2048 x 1152.')
    await click('Upscale', dialog())
    expect(calls()).toEqual([`clipUpscale.add:${clip().id}:2k:full`])
    expect(box.querySelectorAll('[role="dialog"]')).toHaveLength(0)
    expect(h.infos[0]).toContain('1 clip added')
  })

  it('shows the state and Cancel in the place of the button, and the focus goes along', async () => {
    await show(actions())
    await click('Upscale')
    await click('Upscale', dialog())
    expect(button('Upscale')).toBeUndefined()
    expect(text()).toContain('Waiting for ComfyUI to finish its work')
    expect(focused()).toBe(button('Cancel the upscale'))
    const { id } = fake().state.clipUpscale.list[0]
    await go(() => fake().setClipUpscale(id, { state: 'running', doing: 'Loading the models', progress: 0.25, left: 600 }))
    expect(text()).toContain('Loading the models')
    expect(text()).toContain('10 min left')
    expect(box.querySelectorAll('[role="progressbar"]')[0].getAttribute('aria-valuenow')).toBe('25')
    await click('Cancel the upscale')
    expect(focused()).toBe(button('Upscale'))
  })

  it('leads to the upscaled clip while it is there, also once the list was cleared, and can be upscaled again', async () => {
    await show(actions())
    await go(() => useClipUpscale.getState().add([clip().id], { size: 'fullhd', speed: 'fast' }))
    let made = ''
    await go(() => (made = fake().finishClipUpscale(fake().state.clipUpscale.list[0].id).id))
    expect(button('Upscale')).toBeDefined()
    await go(() => useClipUpscale.getState().clearFinished())
    await click('Show upscaled clip')
    expect(useGallery.getState().detailId).toBe(made)
    await go(() => h.fake.library.trash([made]))
    await show(null)
    await show(actions())
    await go(() => undefined)
    expect(button('Show upscaled clip')).toBeUndefined()
  })

  it('says why the last try failed', async () => {
    fake().state.clipUpscale.list = [{ ...sampleClipUpscales()[2], itemId: clip().id }]
    await go(() => fake().emitClipUpscales())
    await show(actions())
    expect(text()).toContain('The upscale failed: The graphics card ran out of memory.')
    expect(button('Upscale')).toBeDefined()
  })

  it('without the upscaler the window says so and cannot add', async () => {
    await start({ missing: true })
    await show(actions())
    await click('Upscale')
    expect(text()).toContain('RulZ Video Upscaler is not installed.')
    expect(dialog().button('Upscale')!.hasAttribute('disabled')).toBe(true)
  })

  it('a refusal stays in the window', async () => {
    await show(actions())
    fake().state.clipUpscale.fail = 'At most 200 clips may wait.'
    await click('Upscale')
    await click('Upscale', dialog())
    expect(dialog().querySelectorAll('[role="alert"]')[0].textContent).toBe('At most 200 clips may wait.')
    expect(dialog().button('Upscale')!.hasAttribute('disabled')).toBe(false)
  })
})

describe('an upscaled clip', () => {
  const up = makeUpscaledItem()

  it('has Show original, no Compare, no Upscale and no Extend', async () => {
    fake().state.items.unshift(up)
    await show(<DetailDialog />)
    await go(() => useGallery.getState().openDetail(up.id))
    for (const gone of ['Upscale', 'Extend', 'Compare']) expect(button(gone)).toBeUndefined()
    expect(text()).toContain('Full HD, Fast, with RulZ Video Upscaler')
    expect(text()).not.toContain('to render')
    await click('Show original')
    expect(useGallery.getState().detailId).toBe(clip().id)
    for (const there of ['Upscale', 'Extend', 'Back to the result', 'Show upscaled clip']) expect(button(there)).toBeDefined()
  })

  it('says when its original is gone', async () => {
    fake().state.items = [up]
    await show(<DetailDialog />)
    await go(() => useGallery.getState().openDetail(up.id))
    expect(button('Show original')!.hasAttribute('disabled')).toBe(true)
    expect(text()).toContain('The original clip is not in the Gallery any more.')
  })

  it('lists its real size and the one before, and its tile says what it is', async () => {
    const rows = Object.fromEntries(detailRows(up).map((r) => [r.label, r.value]))
    expect(rows).toMatchObject({ Size: '1920 x 1088', 'Size before': '1024 x 576' })
    await show(<Tile item={up} isSelected={false} click={() => undefined} />)
    expect(text()).toContain('Upscaled')
    expect(box.all((n) => n.nodeName === 'BUTTON')[0].getAttribute('aria-label')).toMatch(/, upscaled$/)
  })

  it('a new render of its settings names what its original was made from', async () => {
    const original = clip()
    fake().state.items.unshift(up)
    const sent = (): string | undefined => fake().state.jobs.at(-1)?.sourceItemId
    await useVideo.getState().sameWithNewSeed(up)
    expect(sent()).toBeUndefined()
    const picture = fake().state.items.find((i) => i.kind === 'image')!
    original.sourceItemId = picture.id
    await useVideo.getState().sameWithNewSeed(up)
    expect(sent()).toBe(picture.id)
  })

  it('Use these settings links the start picture, not the original clip', async () => {
    const picture = fake().state.items.find((i) => i.kind === 'image')!
    const info = await h.fake.inputs.fromItem(picture.id)
    const recipe = h.fake.fake.state.recipes.find((r) => r.task === 'reference-to-video')!
    const original = clip()
    Object.assign(original, { sourceItemId: picture.id, settings: { ...original.settings, recipeId: recipe.id, values: { ...original.settings.values, image: info.ref } } })
    const made = makeUpscaledItem(original)
    fake().state.items.unshift(made)
    await useVideo.getState().applyItem(made)
    expect(useVideo.getState().reference?.itemId).toBe(picture.id)
  })

  it('is no take of its batch', async () => {
    fake().state.items.unshift(up)
    useVideo.setState({ batchId: up.batchId })
    await useVideo.getState().loadBatch(true)
    expect(useVideo.getState().batchClips.map((i) => i.id)).toContain(clip().id)
    expect(useVideo.getState().batchClips.map((i) => i.id)).not.toContain(up.id)
  })
})

describe('the Gallery selection', () => {
  beforeEach(async () => {
    await start({ withExtended: true })
    await show(<GalleryPage />)
    await go(() => undefined)
  })
  const select = (items: WindowItem[]): Promise<void> => go(() => useGallery.setState({ selected: items.map((i) => i.id) }))

  it('of clips only opens the clip window for all of them', async () => {
    const clips = useGallery.getState().items.filter((i) => i.kind === 'video')
    expect(clips).toHaveLength(2)
    await select(clips)
    await click('Upscale')
    expect(text()).toContain('Upscale clips')
    expect(text()).toContain('As many pixels as 1920 x 1080')
    await click('Upscale 2 clips', dialog())
    expect(calls()).toEqual([`clipUpscale.add:${clips.map((i) => i.id).join(',')}:fullhd:fast`])
  })

  it('finds selected clips that a search left out of the list', async () => {
    const clips = useGallery.getState().items.filter((i) => i.kind === 'video')
    await select(clips)
    await go(() => useGallery.setState({ items: [] }))
    await click('Upscale')
    expect(text()).toContain('Upscale clips')
    expect(dialog().button('Upscale 2 clips')).toBeDefined()
  })

  it('with a picture in it keeps the picture window, which leaves the clip out', async () => {
    const { items } = useGallery.getState()
    await select([items.find((i) => i.kind === 'image')!, items.find((i) => i.kind === 'video')!])
    await click('Upscale')
    expect(text()).toContain('Upscale pictures')
    expect(text()).toContain('To upscale clips, select only clips')
  })
})

describe('the take strip', () => {
  it('offers Upscale for a finished clip and shows its state', async () => {
    await show(<TakeStrip takes={[{ kind: 'clip', key: 'a', label: 'Seed 1', item: clip() }]} ended />)
    await click('Upscale')
    await click('Upscale', dialog())
    expect(button('Cancel the upscale')).toBeDefined()
    expect(button('Upscale')).toBeUndefined()
  })
})

describe('the focus when an upscale ends by itself', () => {
  it('goes from Cancel to Upscale', async () => {
    await show(actions())
    await click('Upscale')
    await click('Upscale', dialog())
    expect(focused()).toBe(button('Cancel the upscale'))
    await go(() => fake().finishClipUpscale(fake().state.clipUpscale.list[0].id))
    expect(focused()).toBe(button('Upscale'))
  })

  it('stays where it is when it was elsewhere', async () => {
    await show(actions())
    await click('Upscale')
    await click('Upscale', dialog())
    const other = button('Move to Recycle Bin') ?? box.all((n) => n.nodeName === 'BUTTON').at(-1)!
    other.focus()
    await go(() => fake().finishClipUpscale(fake().state.clipUpscale.list[0].id))
    expect(focused()).toBe(other)
  })

  it('goes to the next button of its row on the Queue page', async () => {
    await start({ upscales: true })
    await show(<QueuePage />)
    const name = 'a paper boat drifts across a pond in the rain'
    button(`Cancel the upscale: ${name}`)!.focus()
    await go(() => fake().setClipUpscale('up-1', { state: 'failed', error: 'No.' }))
    expect(focused()).toBe(button(`Try again: ${name}`))
  })
})

describe('Keep only this one', () => {
  it('takes the upscaled versions of the other clips along, says so, and ends upscales that wait', async () => {
    const a = clip()
    const b = { ...structuredClone(a), id: 'take-b' }
    const c = { ...structuredClone(a), id: 'take-c' }
    const up = makeUpscaledItem(b)
    const kept = makeUpscaledItem(a)
    fake().state.items.unshift(b, c, up, kept)
    useVideo.setState({ batchId: a.batchId })
    await go(() => useClipUpscale.getState().add([c.id], { size: 'fullhd', speed: 'fast' }))
    await show(<TakeStrip takes={[a, b, c].map((item) => ({ kind: 'clip' as const, key: item.id, label: item.id, item }))} ended />)
    await click('Keep only this one')
    expect(text()).toContain('The other 2 clips of this batch go to the Recycle Bin, with the upscaled version.')
    await click('Move to the Recycle Bin')
    expect(fake().state.trashed).toEqual([b.id, c.id, up.id])
    expect(fake().state.clipUpscale.list[0].state).toBe('cancelled')
  })
})

describe('Upscale new clips', () => {
  const sw = (): MiniNode => box.querySelectorAll('[aria-label="Upscale new clips"]')[0]
  const flip = (): Promise<void> => go(() => sw().props.onClick({ defaultPrevented: false, isPropagationStopped: () => false, stopPropagation: () => undefined }))
  const has = (label: string): boolean => box.querySelectorAll(`[aria-label="${label}"]`).length > 0

  it('is off at first; on, it asks for size and speed and saves each change', async () => {
    await show(<AutoUpscaleCard />)
    await go(() => undefined)
    expect(text()).toContain('Clips from the Workflows page are left out.')
    expect(has('Speed')).toBe(false)
    await flip()
    await go(() => box.all((n) => n.textContent === '2K' && n.nodeName === 'BUTTON')[0].click())
    expect(calls()).toEqual(['clipUpscale.setSettings:true:fullhd:fast', 'clipUpscale.setSettings:true:2k:fast'])
    expect(has('Speed')).toBe(true)
  })

  it('goes back when it could not be saved', async () => {
    await show(<AutoUpscaleCard />)
    await go(() => undefined)
    fake().state.clipUpscale.fail = 'The settings could not be saved.'
    await flip()
    expect(h.errors).toEqual(['The settings could not be saved.'])
    expect(useClipUpscale.getState().settings?.auto).toBe(false)
  })

  it('without the upscaler it says why, cannot be switched on, but can be switched off', async () => {
    await start({ missing: true })
    await show(<AutoUpscaleCard />)
    await go(() => undefined)
    expect(text()).toContain('RulZ Video Upscaler is not installed.')
    expect(sw().hasAttribute('disabled')).toBe(true)
    await go(() => useClipUpscale.setState({ settings: { auto: true, size: 'fullhd', speed: 'fast' } }))
    expect(sw().hasAttribute('disabled')).toBe(false)
  })
})

describe('the Queue page', () => {
  it('has no card for clips while there are none', async () => {
    await show(<QueuePage />)
    expect(text()).not.toContain('Upscaling clips')
  })

  it('shows every entry with its state, also when there are no jobs', async () => {
    await start({ upscales: true })
    useJobs.getState().setJobs([])
    await show(<QueuePage />)
    for (const t of ['No jobs', 'Upscaling clips', 'Waiting for its turn', 'Upscaling shot 2 of 3', '2 h 15 min left', '2K, Full', 'added by itself', 'The graphics card ran out of memory.', 'Clip without a prompt']) expect(text()).toContain(t)
  })

  it('Cancel and Try again hand the focus to each other', async () => {
    await start({ upscales: true })
    await show(<QueuePage />)
    const name = 'a paper boat drifts across a pond in the rain'
    await click(`Cancel the upscale: ${name}`)
    expect(focused()).toBe(button(`Try again: ${name}`))
    await click(`Try again: ${name}`)
    expect(focused()).toBe(button(`Cancel the upscale: ${name}`))
    expect(calls()).toEqual(['clipUpscale.cancel:up-1', 'clipUpscale.retry:up-1'])
  })

  it('opens the upscaled clip', async () => {
    await start({ upscales: true })
    await show(<QueuePage />)
    const done = box.all((n) => n.nodeName === 'LI').find((n) => n.textContent.includes('Done'))!
    await go(() => done.all((n) => n.nodeName === 'BUTTON').at(-1)!.click())
    expect(useApp.getState().page).toBe('gallery')
    expect(useGallery.getState().detailId).toBe(makeUpscaledItem().id)
  })

  it('Clear finished keeps the focus on the page, with and without clips left', async () => {
    await start({ upscales: true })
    await show(<QueuePage />)
    await click('Clear finished upscales')
    expect(useClipUpscale.getState().list.map((u) => u.id)).toEqual(['up-1', 'up-2'])
    expect(focused()?.textContent).toBe('Upscaling clips')
    for (const id of ['up-1', 'up-2']) await go(() => fake().setClipUpscale(id, { state: 'done' }))
    await click('Clear finished upscales')
    expect(text()).not.toContain('Upscaling clips')
    expect(focused()?.textContent).toBe("RulZ Render's jobs")
  })
})
