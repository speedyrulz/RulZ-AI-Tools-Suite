// Model settings on the phone: "Fill GPU n first" (RulZ LLM Suite 0.83.0) is shown, chosen and sent.
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { clampFillLimit, splitChoicePatch } from '@shared/split'
import type { LoadEstimate, LoadSettings, ModelLoadInfo } from '@shared/types'
import { changes, GpuSplit } from '../src/components/ModelSettings'

// The app store reads the system theme when it is loaded.
vi.hoisted(() => {
  const media = { matches: false, addEventListener: () => undefined }
  Object.assign(globalThis, { window: { matchMedia: () => media, addEventListener: () => undefined } })
})

const base: LoadSettings = {
  contextLength: null,
  gpuLayers: 'auto',
  flashAttention: 'auto',
  cacheTypeK: 'f16',
  cacheTypeV: 'f16',
  parallel: 1,
  splitMode: 'auto',
  mainGpu: 0,
  tensorSplit: '',
  fillLimitGb: null,
  useDraft: true
}
const gpus = [
  { index: 0, name: 'RTX 4090', memUsedMiB: 0, memTotalMiB: 24576 },
  { index: 1, name: 'RTX 3090', memUsedMiB: 0, memTotalMiB: 24576 }
]
const estimate: LoadEstimate = {
  gpuBytes: 1,
  totalBytes: 1,
  verdict: 'fits',
  perGpu: [],
  fill: { gpus: [{ index: 0, layers: 9 }, { index: 1, layers: 28 }], cpuLayers: 4, contextLength: 32768, autoContext: true, spill: 'cap' }
}
const render = (draft: LoadSettings, est?: LoadEstimate): string =>
  renderToStaticMarkup(createElement(GpuSplit, { info: { config: draft, custom: true, state: 'ready', gpus } as ModelLoadInfo, draft, estimate: est, change: () => undefined })).replaceAll('<!-- -->', '')
const options = (html: string): string[] => [...html.matchAll(/<option[^>]*>([^<]*)<\/option>/g)].map((m) => m[1])
const picked = (html: string): string | undefined => /<option[^>]* selected=""[^>]*>([^<]*)</.exec(html)?.[1]

describe('showing it', () => {
  it('offers one choice per GPU', () => {
    const html = render(base)
    expect(options(html)).toEqual(['All, automatically', 'One GPU only', 'Fill GPU0 first: RTX 4090', 'Fill GPU1 first: RTX 3090', 'Custom split'])
    expect(picked(html)).toBe('All, automatically')
    expect(html).not.toContain('Most VRAM')
  })
  it('does not offer it with an older RulZ LLM Suite', () => {
    const { fillLimitGb: _, ...old } = base
    expect(options(render(old))).toEqual(['All, automatically', 'One GPU only', 'Custom split'])
  })
  it('shows a model set to it, with its limit and where the layers go', () => {
    const html = render({ ...base, splitMode: 'fill', mainGpu: 1, fillLimitGb: 12.5 }, estimate)
    expect(picked(html)).toBe('Fill GPU1 first: RTX 3090')
    expect(html).toMatch(/aria-label="Most VRAM to use on GPU1 \(GB\)"[^>]*value="12.5"/)
    expect(html).toContain('9 layers on GPU0, 28 on GPU1, 4 in system RAM (the limit keeps these off the GPU). Context 32K, chosen to fit.')
  })
  it('shows an automatic limit as an empty box saying Auto', () => {
    expect(render({ ...base, splitMode: 'fill' })).toMatch(/placeholder="Auto"[^>]*value=""/)
  })
  it('never shows "All, automatically" for it, even when its GPU is gone or the limit is missing', () => {
    expect(picked(render({ ...base, splitMode: 'fill', mainGpu: 3 }))).toBe('Fill GPU3 first (not found)')
    const { fillLimitGb: _, ...noLimit } = base
    expect(picked(render({ ...noLimit, splitMode: 'fill', mainGpu: 1 }))).toBe('Fill GPU1 first: RTX 3090')
  })
})

describe('choosing and sending it', () => {
  it('sends only the mode, the GPU and the limit', () => {
    const draft = { ...base, ...splitChoicePatch('fill:1', base, [50, 50]), fillLimitGb: clampFillLimit(5000) }
    expect(changes(draft, base)).toEqual({ splitMode: 'fill', mainGpu: 1, fillLimitGb: 1024 })
  })
  it('sends null for an emptied limit', () => {
    const saved: LoadSettings = { ...base, splitMode: 'fill', fillLimitGb: 12 }
    expect(changes({ ...saved, fillLimitGb: clampFillLimit(null) }, saved)).toEqual({ fillLimitGb: null })
  })
})
