// "Fill GPU n first" (RulZ LLM Suite 0.83.0): which choices the GPU split offers, what one changes, and its summary.
import { describe, expect, it } from 'vitest'
import { clampFillLimit, fillChoices, fillSummary, splitChoice, splitChoicePatch } from '../src/shared/split'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz } from './helpers/mockRulz'

const gpus = [
  { index: 0, name: 'RTX 4090' },
  { index: 1, name: 'RTX 3090' }
]

describe('the choices', () => {
  it('has one per GPU when the server sends fillLimitGb, also when it is null', () => {
    expect(fillChoices({ splitMode: 'auto', fillLimitGb: null }, gpus)).toEqual([
      { value: 'fill:0', label: 'Fill GPU0 first: RTX 4090' },
      { value: 'fill:1', label: 'Fill GPU1 first: RTX 3090' }
    ])
  })
  it('has none with an older RulZ LLM Suite', () => {
    expect(fillChoices({ splitMode: 'auto', mainGpu: 0 }, gpus)).toEqual([])
  })
  it('always has the one a model is set to, so the menu never falls back to "All, automatically"', () => {
    for (const c of [
      { splitMode: 'fill', mainGpu: 1, fillLimitGb: 12 },
      { splitMode: 'fill', mainGpu: 1 },
      { splitMode: 'fill', fillLimitGb: null },
      { splitMode: 'fill', mainGpu: 3, fillLimitGb: null }
    ] as const)
      expect(fillChoices(c, gpus).map((o) => o.value), JSON.stringify(c)).toContain(splitChoice(c))
    expect(fillChoices({ splitMode: 'fill', mainGpu: 3, fillLimitGb: null }, gpus)[2].label).toBe('Fill GPU3 first (not found)')
  })
})

describe('choosing', () => {
  it('sets the mode and the GPU together', () => {
    expect(splitChoicePatch('fill:1', { splitMode: 'auto', mainGpu: 0 }, [50, 50])).toEqual({ splitMode: 'fill', mainGpu: 1 })
  })
  it('leaves the other modes as they were', () => {
    expect(splitChoicePatch('auto', { splitMode: 'fill', mainGpu: 1 }, [50, 50])).toEqual({ splitMode: 'auto' })
    expect(splitChoicePatch('single', { splitMode: 'fill', mainGpu: 1 }, [50, 50])).toEqual({ splitMode: 'single' })
    expect(splitChoicePatch('custom', { tensorSplit: '' }, [60, 40])).toEqual({ splitMode: 'custom', tensorSplit: '60,40' })
    expect(splitChoicePatch('custom', { tensorSplit: '3,1' }, [75, 25])).toEqual({ splitMode: 'custom' })
  })
  it('keeps the limit in the range the server accepts; empty is automatic', () => {
    expect([null, 0, 0.5, 12.5, 5000].map(clampFillLimit)).toEqual([null, 0.5, 0.5, 12.5, 1024])
  })
})

describe('the summary', () => {
  const fill = { contextLength: null, autoContext: false, spill: 'none' as const }
  it('names the layers per GPU and in RAM', () => {
    expect(fillSummary({ ...fill, gpus: [{ index: 0, layers: 28 }, { index: 1, layers: 9 }], cpuLayers: 4 })).toBe('28 layers on GPU0, 9 on GPU1, 4 in system RAM')
    expect(fillSummary({ ...fill, gpus: [{ index: 0, layers: 0 }, { index: 1, layers: 1 }], cpuLayers: 0 })).toBe('1 layer on GPU1')
    expect(fillSummary({ ...fill, gpus: [], cpuLayers: 0 })).toBe('Nothing goes on a GPU')
  })
})

describe('RulZ LLM Suite\'s load settings', () => {
  it('reads, previews and saves the mode with its limit', async () => {
    const mock = await startMockRulz({ loadConfig: true })
    try {
      const c = new RulzClient(() => ({ url: mock.url, apiKey: '' }))
      expect((await c.loadSettings('m')).config.fillLimitGb).toBeNull()
      const config = { splitMode: 'fill', mainGpu: 1, fillLimitGb: 12.5 } as const
      expect((await c.previewLoadSettings('m', config)).estimate?.fill?.gpus.map((g) => g.layers)).toEqual([29, 20])
      expect((await c.setLoadSettings('m', config)).config).toMatchObject(config)
      expect(mock.loadConfigPosts).toEqual([{ config, reload: true }])
    } finally {
      await mock.close()
    }
  })
  it('sends no limit from a version that does not know the mode', async () => {
    const mock = await startMockRulz({ loadConfig: true, noFill: true })
    try {
      const { config } = await new RulzClient(() => ({ url: mock.url, apiKey: '' })).loadSettings('m')
      expect(config).not.toHaveProperty('fillLimitGb')
      expect(fillChoices(config, gpus)).toEqual([])
    } finally {
      await mock.close()
    }
  })
})
