import type { LibraryItem } from '@shared/types'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Actions } from '@renderer/components/gallery/Detail'
import { LengthSizeCard, ModeSwitch } from '@renderer/components/video/VideoPanels'
import { TooltipProvider } from '@renderer/components/ui'
import { VideoPage } from '@renderer/pages/VideoPage'
import { useCatalog } from '@renderer/stores/catalog'
import { useGallery } from '@renderer/stores/gallery'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown, type Harness } from './helpers'

// Same trick as the other smoke tests: serve the stores' current state as the server snapshot.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string => renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
beforeEach(async () => {
  h = await boot({ withVideo: true, withExtended: true })
  await useGallery.getState().load()
  // the stores of this file are not reset by boot (the mock above): start every test on the text mode
  useVideo.setState({ mode: 'text', clip: null, plainSize: null, prompt: '', note: null })
})
afterEach(teardown)

const items = (): LibraryItem[] => h.fake.fake.state.items
const plainClip = (): LibraryItem => items().find((i) => i.kind === 'video' && !i.clip)!

describe('the mode switch', () => {
  it('shows Extend a clip only when the recipe is installed', () => {
    expect(html(ModeSwitch)).toContain('Extend a clip')
    useCatalog.setState({ recipes: useCatalog.getState().recipes.filter((r) => r.task !== 'extend-video') })
    const out = html(ModeSwitch)
    expect(out).not.toContain('Extend a clip')
    expect(out).toContain('Reference picture')
  })
})

describe('the Video page in extend mode', () => {
  it('shows the Clip card, the added time and the total, and one primary Extend button', async () => {
    await useVideo.getState().openWithClip(plainClip())
    useVideo.getState().setPrompt('the sailor waves, gulls cry')
    const out = html(VideoPage)
    for (const text of [
      'Clip',
      '<video',
      'controls',
      'The new part starts from the last 1.6 seconds of this clip.',
      'Extending makes a new clip. The original stays in the gallery.',
      '5.2 s',
      '1024 x 576',
      'Adds 4.3 s',
      '9.4 s in total, at most 60 s',
      'the size of the clip',
      'Describe what happens next. Name sounds too: without them the new part tends to get quieter.',
      '141 frames are rendered. Adding 4.3 s'
    ]) {
      expect(out).toContain(text)
    }
    // no reference picker, no size choice, no raw reference
    expect(out).not.toContain('Open a picture...')
    expect(out).not.toContain('role="radiogroup" aria-label="Size"')
    expect(out).not.toContain('clip:')
    expect(out.match(/>Extend</g)).toHaveLength(1)
    expect(out).not.toContain('>Generate<')
    expect(out).toContain('Press Extend.')
    expect(out).toContain('type="range"')
  })

  it('without a clip it says how to get one', () => {
    useVideo.getState().setMode('extend')
    useVideo.getState().setPrompt('x')
    const out = html(VideoPage)
    expect(out).toContain('No clip yet. Open a clip in the Gallery and choose Extend.')
    expect(out.match(/Open a clip in the Gallery and choose Extend\./g)!.length).toBeGreaterThanOrEqual(2)
  })

  it('the length card follows the room the clip leaves, and says so when there is none', async () => {
    await useVideo.getState().openWithClip(plainClip())
    useVideo.getState().setExtendFrames(192)
    expect(html(LengthSizeCard)).toContain('Adds 6.4 s')
    useVideo.setState({ clip: { ...useVideo.getState().clip!, frames: 1440 } })
    const out = html(LengthSizeCard)
    expect(out).toContain('There is no room left to extend this clip: 60 seconds is the limit.')
    expect(out).toMatch(/<input[^>]*type="range"[^>]*disabled/)
  })

  it('the other modes keep their own page', () => {
    useVideo.getState().setMode('reference')
    const out = html(VideoPage)
    expect(out).toContain('Open a picture...')
    expect(out).toContain('>Generate<')
    expect(out).not.toContain('Adds ')
  })
})

describe('the Gallery button', () => {
  const actions = (item: LibraryItem): string => html(() => createElement(Actions, { item, onClose: () => undefined }))
  const extendTag = (out: string): string | null => out.match(/<button[^>]*>(?:(?!<\/button>).)*?Extend<\/button>/s)?.[0] ?? null

  it('is on a clip, also an extended one, and not on a picture', () => {
    expect(extendTag(actions(plainClip()))).not.toBeNull()
    expect(extendTag(actions(plainClip()))).not.toMatch(/ disabled=""/)
    expect(extendTag(actions(items().find((i) => i.clip)!))).not.toBeNull()
    expect(extendTag(actions(items().find((i) => i.kind === 'image')!))).toBeNull()
  })

  it('is off for a clip that is too short or already at 60 seconds', () => {
    const short = structuredClone(plainClip())
    short.video!.frames = 40
    expect(extendTag(actions(short))).toMatch(/ disabled=""/)
    const full = structuredClone(plainClip())
    full.video!.frames = 1440
    expect(extendTag(actions(full))).toMatch(/ disabled=""/)
  })

  it('is not there for a workflow clip or when the recipe is not installed', () => {
    const wf = structuredClone(plainClip())
    wf.settings.workflow = { snapshot: 'x', name: 'A workflow', values: {} }
    expect(extendTag(actions(wf))).toBeNull()
    useCatalog.setState({ recipes: useCatalog.getState().recipes.filter((r) => r.task !== 'extend-video') })
    expect(extendTag(actions(plainClip()))).toBeNull()
  })
})
