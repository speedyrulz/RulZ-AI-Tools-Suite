// @vitest-environment happy-dom
// The third round of the 2 January 2027 audit: every page says in words that the Trainer does not answer, and the
// banner of a part that failed is true in every state.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, createElement, type ReactElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ComfyFolderDialog } from './ComfyFolder'
import { watchReport } from './fleetJobs'
import { KeysSection } from './KeysSection'
import { forgetSettingsKeep, SettingsPage } from './SettingsPage'
import { closeSearch, openSearch, SearchPalette } from './Search'
import { banners } from './statusModel'
import { useToasts } from './toast'
import { TokenBox } from './TrainLink'
import { draftFixture, schemaFixture } from './trainFixtures'
import { filledDraft, partValue } from './trainParts'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

const OFFLINE = 'RulZ AI Trainer does not answer.'
let root: Root | null = null
const flush = () => act(async () => { for (let i = 0; i < 40; i++) await Promise.resolve() })
async function show(el: ReactElement) {
  root = createRoot(document.body.appendChild(document.createElement('div')))
  await act(async () => { root!.render(el) })
  await flush()
}
const text = () => document.body.textContent ?? ''

beforeEach(() => {
  forgetSettingsKeep()
  vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
})
afterEach(async () => {
  await act(async () => { closeSearch(); root?.unmount() })
  root = null
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
})

describe('the Trainer does not answer', () => {
  const pages: [string, () => ReactElement][] = [
    ['Settings', () => createElement(SettingsPage)],
    ['the keys', () => createElement(KeysSection)],
    ['the ComfyUI folder', () => createElement(ComfyFolderDialog, { onClose: () => undefined, onSaved: () => undefined })],
    ['the Civitai token', () => createElement(TokenBox)]
  ]
  it.each(pages)('%s says so', async (_name, el) => {
    await show(el())
    expect(text()).toContain(OFFLINE)
    expect(text()).not.toContain('The request failed')
  })
  it('a report that is looked at says so', async () => {
    await show(createElement(() => createElement('p', null, useToasts().map((t) => t.text).join(' '))))
    await act(async () => { await watchReport('j1') })
    expect(text()).toContain(OFFLINE)
  })
  it('no page keeps the words for an answer of the server only', () => {
    const dir = join(process.cwd(), 'src')
    const bad = readdirSync(dir).filter((f) => /\.tsx?$/.test(f) && !/\.test\./.test(f))
      .filter((f) => /instanceof ApiError \? e\.message : '[^']/.test(readFileSync(join(dir, f), 'utf8')))
    expect(bad).toEqual([])
  })
})

describe('a part of a run that failed', () => {
  it('is told in words that are true while the run goes on and after it ended', () => {
    for (const live of [true, false]) {
      const out = banners({ rowError: null, notes: null, machine: null, bucket: null, live, status: { side_job_error: 'The final samples: OutOfMemoryError' } })
      expect(out.map((b) => b.text)).toEqual(['The final samples: OutOfMemoryError. The run itself was not stopped by this. The Log tab has the details.'])
    }
  })
})

describe('the screens in the light theme at 390 and 1400', () => {
  it('a part of the run whose number is empty names the default that the run uses', () => {
    const schema = schemaFixture()
    const uses = 777
    const own = { ...schema, settings: [...schema.settings.filter((x) => x.form_key !== 'steps'), { ...schema.settings[0], key: 'steps', form_key: 'steps', default: uses }] }
    const d = draftFixture({ values: { steps: null } })
    expect(partValue('training', filledDraft(d, own))).toBe('777 steps')
    expect(filledDraft({ ...d, values: { steps: 5 } }, own).values).toEqual({ steps: 5 })
    expect(filledDraft({ ...d, values: {} }, own).values).toEqual({})
  })
  it('the search names the lists it could not read as a sentence', async () => {
    await show(createElement(SearchPalette))
    await act(async () => openSearch())
    await flush()
    const box = document.querySelector<HTMLInputElement>('.sr__input')!
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(box, 'zzzz')
      box.dispatchEvent(new Event('input', { bubbles: true }))
    })
    expect(text()).toMatch(/Nothing found, but (the \w+, )*the [\w ]+ and the [\w ]+ could not be read\./)
  })
  it('a LoRA name in the scores of a test is not cut into single letters on a phone', () => {
    const css = readFileSync(join(process.cwd(), 'src', 'tests.css'), 'utf8')
    expect(css).toMatch(/\.tr-scores tbody th \{ min-width: \d+px; \}/)
  })
})
