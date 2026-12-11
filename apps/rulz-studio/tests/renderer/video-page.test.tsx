import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { NavRail } from '@renderer/components/shell/NavRail'
import { Grid } from '@renderer/components/gallery/Grid'
import { VideoPage } from '@renderer/pages/VideoPage'
import { batchTitle } from '@renderer/lib/jobs'
import { useGallery } from '@renderer/stores/gallery'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown } from './helpers'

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

beforeEach(async () => {
  await boot({ withVideo: true })
  await useGallery.getState().load()
})
afterEach(teardown)

describe('the Video page', () => {
  it('shows the controls, the notes and one primary Generate button', () => {
    const out = html(VideoPage)
    for (const text of ['Text', 'Reference picture', 'Prompt', 'Length in seconds', '124 frames', 'Size', 'LoRAs', 'Seed', 'Advanced', 'RTX 50', '52 GiB', 'Generate', 'Ctrl+Enter', 'Nothing rendering yet']) {
      expect(out).toContain(text)
    }
    expect(out.match(/>Generate</g)).toHaveLength(1)
  })

  it('reference mode shows the picker', () => {
    useVideo.getState().setMode('reference')
    useVideo.getState().setPrompt('she turns and smiles')
    const out = html(VideoPage)
    expect(out).toContain('Open a picture...')
    expect(out).toContain('Pick a reference picture first.')
  })

  it('shows restored seconds rounded to two decimals, and a video batch heading says clips', async () => {
    const clip = structuredClone(useGallery.getState().items.find((i) => i.kind === 'video')!)
    await useVideo.getState().applyItem(clip)
    const out = html(VideoPage)
    expect(out).toContain('value="5.17"')
    expect(out).not.toContain('5.166666')
    expect(batchTitle(1, true)).toBe('Batch of 1 clip')
    expect(batchTitle(3, true)).toBe('Batch of 3 clips')
    expect(batchTitle(2, false)).toBe('Batch of 2 pictures')
  })

  it('has a Video entry in the nav', () => {
    expect(html(NavRail)).toContain('aria-label="Video"')
  })

  it('the Gallery shows a clip as a video tile with its length', () => {
    const out = html(Grid)
    expect(out).toContain('<video')
    expect(out).toContain('5.2 s')
  })
})
