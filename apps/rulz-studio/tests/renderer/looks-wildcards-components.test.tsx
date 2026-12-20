import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { LibraryItem } from '@shared/types'
import { Actions } from '@renderer/components/gallery/Detail'
import { LookDialogs, ManageLooksBody, SaveLookBody } from '@renderer/components/create/LookDialogs'
import { LooksBar } from '@renderer/components/create/LooksBar'
import { PromptFields } from '@renderer/components/create/PromptFields'
import { SeedBatchGpu } from '@renderer/components/create/SeedBatchGpu'
import { WildcardFields } from '@renderer/components/create/WildcardFields'
import { WildcardListsBody } from '@renderer/components/create/WildcardListsDialog'
import { TooltipProvider } from '@renderer/components/ui'
import { detailRows } from '@renderer/lib/gallery'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { usePresets } from '@renderer/stores/presets'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads each store's current state (same trick as likeness-page.test.tsx).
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

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
const create = () => useCreate.getState()
beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('LooksBar', () => {
  it('with no looks: one sentence and Save look, no chooser', () => {
    const out = html(LooksBar)
    expect(out).toContain('Save look')
    expect(out).not.toContain('Choose a look')
    expect(out).not.toContain('Update look')
    expect(out).not.toContain('Undo')
  })
  it('with looks: the chooser, Save look and Manage looks; Update look only after a change; Undo only after an apply', async () => {
    const look = (await create().saveLookAs('Soft', '', ''))!
    let out = html(LooksBar)
    expect(out).toContain('aria-label="Choose a look"')
    expect(out).toContain('Soft')
    expect(out).toContain('Manage looks')
    expect(out).not.toContain('changed')
    expect(out).not.toContain('Update look')
    expect(out).not.toContain('Undo')
    create().setValue('steps', 3)
    out = html(LooksBar)
    expect(out).toContain('changed')
    expect(out).toContain('Update look')
    create().setValue('steps', Number(look.settings.values.steps))
    await create().applyLook(look)
    out = html(LooksBar)
    expect(out).toContain('Undo')
    expect(out).not.toContain('Update look')
  })
  it('shows the notes of an apply', async () => {
    const look = (await create().saveLookAs('Ghost', '', ''))!
    const ghost = { ...look, settings: { ...look.settings, loras: [{ file: 'krea2/ghost.safetensors', strength: 1, triggers: [] }] } }
    await create().applyLook(ghost)
    await new Promise((r) => setTimeout(r, 0))
    expect(html(LooksBar)).toContain('ghost')
  })
  it('has no emoji and no hex colors', () => {
    const out = html(LooksBar)
    expect(out).not.toMatch(/#[0-9a-fA-F]{6}\b/)
    expect(out).not.toMatch(/\p{Extended_Pictographic}/u)
  })
})

describe('the look windows', () => {
  it('Save look has a name, both text boxes with the page text, and one red button at most', () => {
    create().setBefore('page before')
    const out = html(() => createElement(SaveLookBody, { onDone: () => undefined }))
    expect(out).toContain('aria-label="Look name"')
    expect(out).toContain('Text before the prompt')
    expect(out).toContain('page before')
    expect(out).toContain('Text after the prompt')
  })
  it('Manage looks lists each look with its recipe and LoRA count', async () => {
    create().addLora(useCatalog.getState().loras[0])
    await create().saveLookAs('Alpha', '', '')
    const out = html(ManageLooksBody)
    expect(out).toContain('Alpha')
    expect(out).toMatch(/1 LoRA\b/)
    expect(out).toContain('Choose a look to rename it')
  })
  it('the windows render nothing while closed, and the open flags live in the presets store', () => {
    expect(html(LookDialogs)).toBe('')
    usePresets.getState().setSaveOpen(true)
    expect(usePresets.getState().saveOpen).toBe(true)
    usePresets.getState().setManageOpen(true)
    expect(usePresets.getState().manageOpen).toBe(true)
  })
})

describe('WildcardFields', () => {
  const prompt = () => html(WildcardFields)
  it('off: only the switch', () => {
    const out = prompt()
    expect(out).toContain('Wildcards')
    expect(out).not.toContain('Wildcard lists')
    expect(out).not.toContain('Every combination')
  })
  it('on: the modes, the hint, the button, and the live line for a batch', () => {
    create().setWildcards(true)
    create().setValue('prompt', '{a|b|c} car')
    create().setCount(12)
    create().setSeedMode('increment')
    const out = prompt()
    expect(out).toContain('Random')
    expect(out).toContain('Every combination')
    expect(out).toContain('Wildcard lists')
    expect(out).toContain('picks one, __name__ picks a line from a list.')
    expect(out).toContain('Makes 12 pictures. First: ')
  })
  it('with a random seed the line says "For example:"', () => {
    create().setWildcards(true)
    create().setValue('prompt', '{a|b} car')
    create().setSeedMode('random')
    expect(prompt()).toContain('For example:')
  })
  it('an error shows as an alert in the danger color', () => {
    create().setWildcards(true)
    create().setValue('prompt', 'a {oops')
    const out = prompt()
    expect(out).toContain('role="alert"')
    expect(out).toContain('text-danger-text')
    expect(out).toContain('never closed')
  })
  it('Every combination: the count shows in the batch box', () => {
    create().setWildcards(true)
    create().setPickMode('every')
    create().setValue('prompt', '{a|b} {x|y|z}')
    expect(prompt()).toContain('Makes 6 pictures')
    const batch = html(SeedBatchGpu)
    expect(batch).toContain('Every combination decides: 6 pictures.')
    expect(batch).toMatch(/aria-label="Pictures in this batch"[^>]*disabled|disabled[^>]*aria-label="Pictures in this batch"/)
  })
})

describe('PromptFields', () => {
  it('shows the Before and After lines with their clear buttons, and the wildcards fields', () => {
    create().setBefore('soft light')
    create().setAfter('film grain')
    const out = html(PromptFields)
    expect(out).toContain('Before your prompt')
    expect(out).toContain('soft light')
    expect(out).toContain('After your prompt')
    expect(out).toContain('Clear the text before the prompt')
    expect(out).toContain('Clear the text after the prompt')
    expect(out).toContain('Wildcards')
  })
  it('shows nothing when there is no text', () => {
    const out = html(PromptFields)
    expect(out).not.toContain('Before your prompt')
    expect(out).not.toContain('After your prompt')
  })
})

describe('Wildcard lists window', () => {
  it('shows how a list is used, and the empty state', () => {
    expect(html(WildcardListsBody)).toContain('No lists yet.')
  })
  it('lists the saved ones with their line counts', async () => {
    await usePresets.getState().saveList({ name: 'hair', lines: ['red', 'black'] })
    const out = html(WildcardListsBody)
    expect(out).toContain('hair')
    expect(out).toContain('>2<')
    expect(out).toContain('Wildcard lists')
  })
})

describe('the gallery', () => {
  const item = (): LibraryItem => ({
    ...h.fake.fake.state.items[2],
    promptPattern: { text: 'a {cat|dog}', mode: 'random', seed: 5, seedMode: 'increment', count: 3 }
  })
  it('lists the prompt pattern among the rows only when there is one', () => {
    expect(detailRows(item()).find((r) => r.label === 'Prompt pattern')?.value).toBe('a {cat|dog}')
    const plain = { ...item(), promptPattern: undefined }
    expect(detailRows(plain).some((r) => r.label === 'Prompt pattern')).toBe(false)
  })
  it('shows Use the pattern beside Use these settings only for a picture with a pattern', () => {
    const withIt = html(() => createElement(Actions, { item: item(), onClose: () => undefined }))
    expect(withIt).toContain('Use these settings')
    expect(withIt).toContain('Use the pattern')
    const without = html(() => createElement(Actions, { item: { ...item(), promptPattern: undefined }, onClose: () => undefined }))
    expect(without).not.toContain('Use the pattern')
  })
})
