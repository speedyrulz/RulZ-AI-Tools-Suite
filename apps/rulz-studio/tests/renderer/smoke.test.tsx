import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { NavRail } from '@renderer/components/shell/NavRail'
import { TopBar } from '@renderer/components/shell/TopBar'
import { CreatePage } from '@renderer/pages/CreatePage'
import { GalleryPage } from '@renderer/pages/GalleryPage'
import { QueuePage } from '@renderer/pages/QueuePage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { boot, teardown } from './helpers'

// renderToString reads a store's *initial* state (the server snapshot). These tests want the loaded state, so the
// stores of this file serve their current state as the server snapshot.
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
  await boot()
  await useGallery.getState().load()
  await useGallery.getState().loadTags()
})
afterEach(teardown)

describe('every page renders with the fake API', () => {
  it('Create', () => {
    const out = html(CreatePage)
    for (const text of ['Generate', 'Family', 'Krea 2', 'Add LoRA', 'Seed', 'More settings', 'Ctrl+Enter', 'Press Generate']) {
      expect(out).toContain(text)
    }
    expect(out).not.toContain('Negative prompt')
  })
  it('Create shows LoRA rows with their notes, and the batch preview once a batch exists', async () => {
    const s = useCreate.getState()
    s.addLora(useCatalog.getState().loras.find((l) => l.file.includes('example_person'))!)
    await s.generate()
    const out = html(CreatePage)
    expect(out).toContain('Trained for Qwen-Image 2.1')
    expect(out).toContain('Live preview')
  })
  it('Create shows the missing-model list when a server lacks a file', async () => {
    const h = await boot()
    const [s1, s2] = h.fake.fake.state.servers
    h.fake.fake.setMissing(s1.id, [{ folder: 'diffusion_models', file: 'krea2/x.safetensors' }])
    h.fake.fake.setMissing(s2.id, [{ folder: 'diffusion_models', file: 'krea2/x.safetensors' }])
    await useCreate.getState().runCheck()
    const out = html(CreatePage)
    expect(out).toContain('missing model krea2/x.safetensors')
    expect(out).toContain('Missing models window')
    expect(out).toMatch(/<button[^>]*disabled[^>]*>.*Generate/s)
  })
  it('Queue', () => {
    const out = html(QueuePage)
    for (const text of ['Queue', '5060 Ti', '4060 Ti', 'Online', 'Running', 'Queued', 'Waiting', 'Cancel all', 'Clear finished', 'Cancel batch', 'from other programs (not touched)']) {
      expect(out).toContain(text)
    }
  })
  it('Gallery', () => {
    const out = html(GalleryPage)
    expect(out).toContain('Search in the prompt')
    expect(out).toContain('6 pictures')
    expect(out).toContain('Picture: a lighthouse on a cliff')
  })
  it('Settings', () => {
    const out = html(SettingsPage)
    for (const text of ['RulZ Render never starts or stops a server', 'Library folder', 'Rebuild index', 'Memory safety', 'RAM margin', 'Dark', 'Light', 'RulZ Render 0.1.0']) {
      expect(out).toContain(text)
    }
  })
  it('the shell shows the server summary and the queue count', () => {
    useJobs.getState().setJobs(useJobs.getState().jobs)
    const out = html(TopBar) + html(NavRail)
    expect(out).toContain('2 of 2 servers running')
    expect(out).toContain('Create')
    expect(out).toContain('Queue, 3 jobs')
  })
})
