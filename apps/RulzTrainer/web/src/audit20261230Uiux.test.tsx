// @vitest-environment happy-dom
// UI and UX audit of 2026-12-30: page titles, scroll and focus on a page change, words and colours that said the wrong thing.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { RemoveWaitingDialog } from './RunDialogs'
import { RunLine } from './RunBand'
import { pageKey } from './route'
import { valueText } from './RunSettingsView'
import { raceNote } from './statusModel'
import { stateLook, type VastInstance } from './gpusModel'


;(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true
const src = (f: string) => readFileSync(join(__dirname, f), 'utf8')

afterEach(() => { document.body.innerHTML = '' })

describe('what counts as one page', () => {
  it('a run is one page in every view, Train in every section; two datasets are two pages', () => {
    expect(pageKey('/app/runs/history%3Aa/charts')).toBe(pageKey('/app/runs/history%3Aa'))
    expect(pageKey('/app/runs/history%3Aa')).not.toBe(pageKey('/app/runs/history%3Ab'))
    expect(pageKey('/app/runs/history%3Aa')).not.toBe(pageKey('/app/runs'))
    expect(pageKey('/app/train/dataset')).toBe(pageKey('/app/'))
    expect(pageKey('/app/datasets/a')).not.toBe(pageKey('/app/datasets/b'))
    expect(pageKey('/app/gpus/')).toBe(pageKey('/app/gpus'))
  })
})

describe('removing one waiting run', () => {
  it('asks first, with the focus on Keep it, and removes only on the second press', async () => {
    const box = document.body.appendChild(document.createElement('div'))
    const root = createRoot(box)
    const onRemove = vi.fn()
    const onClose = vi.fn()
    await act(async () => root.render(<RemoveWaitingDialog name="night run" onClose={onClose} onRemove={onRemove} />))
    expect(box.textContent).toContain('Remove night run from the queue?')
    expect(document.activeElement?.textContent).toBe('Keep it')
    expect(onRemove).not.toHaveBeenCalled()
    const yes = [...box.querySelectorAll('button')].find((b) => b.textContent === 'Remove it')!
    await act(async () => yes.click())
    expect(onRemove).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
    await act(async () => root.unmount())
  })
  it('both queues and the run page go through it', () => {
    for (const f of ['RunsPage.tsx', 'FleetQueue.tsx', 'RunPage.tsx']) expect(src(f), f).toContain('<RemoveWaitingDialog')
  })
})

describe('words', () => {
  it('a list setting is written as its values, not as code', () => {
    expect(valueText([512, 768])).toBe('512, 768')
    expect(valueText([])).toBe('(empty)')
    expect(valueText([{ a: 1 }])).toBe('[{"a":1}]')
  })
  it('a race that is over does not say its winner still trains', () => {
    const race = { names: ['a', 'b'], round: 2, alive: ['a'], winner: 'a' } as unknown as Parameters<typeof raceNote>[0]
    expect(raceNote(race, true)).toBe('a won; it trains on to the end.')
    expect(raceNote(race, false)).toBe('a won.')
  })
})

describe('colours that mean something', () => {
  it('an instance that trains is green as a running run is, and an idle one is not', () => {
    const inst = (state: string) => ({ on_account: true, fleet: { state } }) as unknown as VastInstance
    expect(stateLook(inst('running')).tone).toBe('ok')
    expect(stateLook(inst('idle')).tone).toBe('neutral')
  })
  it('a key that is set is not marked in red', () => {
    expect(src('KeysSection.tsx')).toContain("st.set ? ' rz-badge--ok'")
  })
  it('a warning box is filled with the warning colour, not the error one', () => {
    for (const f of ['gpus.css', 'runPage.css']) {
      const warn = src(f).split('\n').filter((l) => /^\.(gp-note|rp-banner)--warn/.test(l))
      expect(warn.length, f).toBe(1)
      expect(warn[0]).toContain('var(--warn-bg)')
    }
  })
  it("the bar over a run's views knows how the run ended, as its ring does", () => {
    const m = { kind: 'step', headline: 'Step 3 of 3', pct: 100, dot: 'neutral', label: 'Progress', left: '', elapsed: '', ended: 'Finished', setup: false } as never
    expect(renderToStaticMarkup(<RunLine m={m} meta="" queuedText="" state="finished" />)).toContain('data-state="finished"')
  })
})

describe('the notes of the GPUs page', () => {
  it('keep their words in one box, so the icon stays beside them', () => {
    for (const f of ['GpusPage.tsx', 'GpusRent.tsx', 'GpusMore.tsx']) {
      const loose = src(f).match(/className="gp-note[^\n]*?<I\.\w+ className="rz-icon" aria-hidden \/>(?!\s*<span|\s*\n)/g)
      expect(loose, f).toBeNull()
    }
  })
})
