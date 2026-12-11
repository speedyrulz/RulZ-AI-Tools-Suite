import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { CreatePage } from '@renderer/pages/CreatePage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { VideoPage } from '@renderer/pages/VideoPage'
import { api } from '@renderer/lib/api'
import { MAX_SEED } from '@shared/types'
import { seedAfterBatch } from '@renderer/lib/create'
import { usePromptHelperBusy } from '@renderer/stores/promptHelper'
import { CANCELLED, clampVariations, helperErrorText, isCancelled, modelOptions, newRequestId, variationSeeds } from '@renderer/lib/promptHelper'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown, type Harness } from './helpers'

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
  h = await boot({ withVideo: true })
})
afterEach(teardown)

describe('prompt helper buttons', () => {
  it('the Create page has Expand, Rewrite for this model and Variations next to the prompt, none of them red', () => {
    const out = html(CreatePage)
    for (const text of ['>Expand<', '>Rewrite for this model<', '>Variations<', 'Number of variations']) expect(out).toContain(text)
    // Generate stays the one primary button
    expect(out.match(/>Generate</g)).toHaveLength(1)
    expect(out.match(/bg-accent text-accent-fg/g)).toHaveLength(1)
  })

  it('the Video page has them too', () => {
    const out = html(VideoPage)
    for (const text of ['>Expand<', '>Rewrite for this model<', '>Variations<']) expect(out).toContain(text)
    expect(out.match(/bg-accent text-accent-fg/g)).toHaveLength(1)
  })

  it('the buttons are off while the prompt is empty, and show no spinner, Cancel or Undo at rest', () => {
    useCreate.getState().setValue('prompt', '')
    const out = html(CreatePage)
    const at = out.indexOf('Expand</button>')
    expect(at).toBeGreaterThan(0)
    expect(out.slice(out.lastIndexOf('<button', at), at)).toContain('disabled=""')
    expect(out).not.toContain('>Undo<')
    expect(out).not.toContain('>Cancel<')
    expect(out).not.toContain('Asking LLM Suite')
  })

  it('recipes carry a promptStyle for the helper', () => {
    const styles = useCatalog.getState().recipes.map((r) => r.promptStyle)
    expect(styles.some((s) => typeof s === 'string' && s.length > 0)).toBe(true)
  })
})

describe('the helper through the API (fake LLM Suite)', () => {
  it('expand and rewrite give one prompt; variations give the count asked for', async () => {
    const one = await api().promptHelper.run({ id: 'a1', action: 'expand', prompt: 'a cat', kind: 'image' })
    expect(one.prompts).toEqual(['a cat, in rich detail'])
    const many = await api().promptHelper.run({ id: 'a2', action: 'variations', prompt: 'a cat', kind: 'image', count: 3 })
    expect(many.prompts).toHaveLength(3)
    expect(h.fake.fake.state.helper.requests.map((r) => r.action)).toEqual(['expand', 'variations'])
  })

  it('a held request can be cancelled and then says Cancelled.', async () => {
    h.fake.fake.state.helper.hold = true
    const p = api().promptHelper.run({ id: 'a3', action: 'expand', prompt: 'a cat', kind: 'image' })
    const caught = p.catch((e: Error) => e)
    await Promise.resolve()
    await api().promptHelper.cancel('a3')
    expect(isCancelled(await caught)).toBe(true)
  })
})

describe('Generate variations queues one job per prompt as one batch', () => {
  it('Create: the prompts differ, everything else stays, seeds follow the seed mode', async () => {
    useCreate.getState().setValue('prompt', 'a cat')
    useCreate.getState().setSeedMode('increment')
    useCreate.getState().setSeed(100)
    const ok = await useCreate.getState().generateVariations(['a cat on a roof', 'a cat in rain', 'a cat at a window'])
    expect(ok).toBe(true)
    const sent = h.fake.fake.state.submittedLists
    expect(sent).toHaveLength(1)
    expect(sent[0].jobs.map((j) => j.settings.values.prompt)).toEqual(['a cat on a roof', 'a cat in rain', 'a cat at a window'])
    expect(sent[0].jobs.map((j) => j.settings.values.seed)).toEqual([100, 101, 102])
    expect(new Set(sent[0].jobs.map((j) => j.settings.recipeId)).size).toBe(1)
    expect(h.fake.fake.state.submitted).toHaveLength(0)
    expect(useCreate.getState().batchId).toMatch(/^batch-/)
    expect(useCreate.getState().seed).toBe(103)
    expect(h.errors).toEqual([])
  })

  it('Create: refuses nothing to queue', async () => {
    expect(await useCreate.getState().generateVariations([])).toBe(false)
    expect(h.fake.fake.state.submittedLists).toHaveLength(0)
  })

  it('Video: one clip per prompt, same length and size', async () => {
    useVideo.getState().setPrompt('a boat at sea')
    const ok = await useVideo.getState().generateVariations(['a boat at dawn', 'a boat in a storm'])
    expect(ok).toBe(true)
    const sent = h.fake.fake.state.submittedLists[0]
    expect(sent.jobs).toHaveLength(2)
    expect(sent.jobs.map((j) => j.settings.values.prompt)).toEqual(['a boat at dawn', 'a boat in a storm'])
    expect(sent.jobs[0].settings.values.length).toBe(sent.jobs[1].settings.values.length)
    expect(sent.jobs[0].settings.values.width).toBe(sent.jobs[1].settings.values.width)
    expect(useVideo.getState().batchId).toMatch(/^batch-/)
  })

  it('Video: a reference clip keeps the link to its gallery picture, like a normal clip', async () => {
    useVideo.getState().setMode('reference')
    useVideo.getState().setPrompt('she turns and smiles')
    useVideo.getState().setReference({ ref: 'input:' + 'a'.repeat(64), width: 512, height: 512, itemId: null } as never, 'item-7')
    await useVideo.getState().generateVariations(['one', 'two'])
    expect(h.fake.fake.state.submittedLists[0]).toMatchObject({ sourceItemId: 'item-7' })
    expect(useVideo.getState().reference?.itemId).toBe('item-7')
  })

  it('the prompt box is read-only while a helper request runs (Create and Video)', () => {
    usePromptHelperBusy.getState().setBusy(true)
    try {
      for (const page of [CreatePage, VideoPage]) {
        const out = html(page)
        const at = out.indexOf('aria-label="Prompt"')
        expect(at).toBeGreaterThan(0)
        const tag = out.slice(out.lastIndexOf('<textarea', at), out.indexOf('>', at))
        expect(tag).toContain('readOnly=""')
      }
    } finally {
      usePromptHelperBusy.getState().setBusy(false)
    }
    expect(html(CreatePage)).not.toContain('readOnly=""')
  })

  it('Video: no prompt means no batch', async () => {
    useVideo.getState().setPrompt('')
    expect(await useVideo.getState().generateVariations(['x'])).toBe(false)
    expect(h.fake.fake.state.submittedLists).toHaveLength(0)
  })
})

describe('Settings: prompt helper card', () => {
  it('shows the address, the model list and the Refresh button', () => {
    const out = html(SettingsPage)
    for (const text of ['Prompt helper', 'LLM Suite address', 'value="http://127.0.0.1:1234"', 'First local model that is loaded', '>Refresh<']) {
      expect(out).toContain(text)
    }
  })
})

describe('helper functions', () => {
  it('keep the sentence of an Electron error and know a cancel', () => {
    expect(helperErrorText(new Error("Error invoking remote method 'studio:promptHelper.run': Error: LLM Suite is not running at http://127.0.0.1:1234. Start it and share a model in its Developer tab."))).toBe(
      'LLM Suite is not running at http://127.0.0.1:1234. Start it and share a model in its Developer tab.'
    )
    expect(helperErrorText('plain')).toBe('plain')
    expect(helperErrorText(undefined)).toBe('The prompt helper failed.')
    expect(isCancelled(new Error(`Error invoking remote method 'x': Error: ${CANCELLED}`))).toBe(true)
    expect(isCancelled(new Error('nope'))).toBe(false)
  })
  it('clamp the variations count to 2..8 and make ids the main process accepts', () => {
    expect([0, 1, 2, 5.4, 8, 99, NaN].map(clampVariations)).toEqual([2, 2, 2, 5, 8, 8, 2])
    const a = newRequestId()
    expect(a).toMatch(/^[A-Za-z0-9._-]{1,60}$/)
    expect(newRequestId()).not.toBe(a)
  })
  it('wrap the increment seeds at MAX_SEED without rounding', () => {
    expect(variationSeeds('increment', MAX_SEED, 3, MAX_SEED)).toEqual([MAX_SEED, 0, 1])
    expect(variationSeeds('increment', MAX_SEED - 1, 3, MAX_SEED)).toEqual([MAX_SEED - 1, MAX_SEED, 0])
    expect(seedAfterBatch('increment', MAX_SEED, 3)).toBe(2)
    expect(seedAfterBatch('increment', 10, 3)).toBe(13)
  })
  it('list the model choices local loaded first, then not loaded, then cloud, with the warnings', () => {
    const models = [
      { id: 'local-26b', loaded: false, cloud: false },
      { id: 'openrouter/a', loaded: true, cloud: true },
      { id: 'local-8b', loaded: true, cloud: false }
    ]
    expect(modelOptions(models, '')).toEqual([
      { value: 'local-8b', label: 'local-8b' },
      { value: 'local-26b', label: 'local-26b (not loaded: LLM Suite loads it on first use)' },
      { value: 'openrouter/a', label: 'openrouter/a (cloud: the prompt leaves this PC)' }
    ])
    expect(modelOptions(models, 'gone')[0]).toEqual({ value: 'gone', label: 'gone (not listed now)' })
  })
  it('make seeds: random rolls, fixed repeats, increment counts up and wraps', () => {
    let k = 0
    const rng = (): number => [0.1, 0.2, 0.3][k++ % 3]
    expect(variationSeeds('fixed', 7, 3, 1000)).toEqual([7, 7, 7])
    expect(variationSeeds('increment', 999, 3, 1000)).toEqual([999, 1000, 0])
    const r = variationSeeds('random', 7, 3, 1000, rng)
    expect(r[0]).toBe(7)
    expect(r[1]).not.toBe(r[2])
  })
})
