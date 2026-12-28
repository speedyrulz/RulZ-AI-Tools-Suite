// Settings that are slightly out of shape keep what the user meant instead of going back to the default.
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import { parseLoadConfig, parseSampling, parseSettings } from '../src/main/settings/schema'

const words = (n: number): string[] => Array.from({ length: n }, (_, i) => `w${i}`)

describe('lists that are too long', () => {
  it('keep their first entries', () => {
    const s = parseSampling({ avoidWords: words(501), drySequenceBreakers: words(65) })
    expect(s.avoidWords).toEqual(words(500))
    expect(s.drySequenceBreakers).toEqual(words(64))
    expect(parseLoadConfig({ sampling: { drySequenceBreakers: words(65) } }).sampling.drySequenceBreakers).toEqual(words(64))
  })

  it('still fall back when they are not lists of texts, and keep null and empty', () => {
    expect(parseSampling({ avoidWords: 'a', drySequenceBreakers: [1] })).toMatchObject({ avoidWords: [], drySequenceBreakers: DEFAULT_SAMPLING.drySequenceBreakers })
    expect(parseSampling({ drySequenceBreakers: [] }).drySequenceBreakers).toEqual([])
    expect(parseLoadConfig({ sampling: { drySequenceBreakers: null } }).sampling.drySequenceBreakers).toBeNull()
  })
})

describe('whole-number settings', () => {
  it('round a fraction instead of losing the setting', () => {
    expect(parseLoadConfig({ gpuLayers: 20.5, cpuMoe: 3.2, threads: 6.5, batchSize: 1000.4, ubatchSize: 255.6 })).toMatchObject({ gpuLayers: 21, cpuMoe: 3, threads: 7, batchSize: 1000, ubatchSize: 256 })
    const s = parseSettings({ rag: { gpuLayers: 10.4, topK: 5.6 }, re: { maxToolRounds: 200.5, cloneMaxToolRounds: 99.9 } })
    expect(s.rag).toMatchObject({ gpuLayers: 10, topK: 6 })
    expect(s.re).toMatchObject({ maxToolRounds: 201, cloneMaxToolRounds: 100 })
  })

  it('keep auto, all, off and null, and still refuse values out of range', () => {
    for (const gpuLayers of ['auto', 'all', 0] as const) expect(parseLoadConfig({ gpuLayers }).gpuLayers).toBe(gpuLayers)
    expect(parseLoadConfig({ cpuMoe: 'off', threads: null, seed: null, draftTokens: null })).toMatchObject({ cpuMoe: 'off', threads: null, seed: null, draftTokens: null })
    // A saved draft length is never replaced by Auto, also not the 2 that was the default before 0.108.0.
    for (const draftTokens of [2, 3, 'auto', null]) expect(parseLoadConfig({ draftTokens }).draftTokens).toBe(draftTokens)
    for (const draftTokens of [undefined, 0, 65, 'two']) expect(parseLoadConfig({ draftTokens }).draftTokens, String(draftTokens)).toBe('auto')
    expect(parseLoadConfig({ gpuLayers: -3, threads: 0.2, parallel: 65, batchSize: Infinity })).toMatchObject({ gpuLayers: DEFAULT_LOAD_CONFIG.gpuLayers, threads: null, parallel: DEFAULT_LOAD_CONFIG.parallel, batchSize: DEFAULT_LOAD_CONFIG.batchSize })
    expect(parseLoadConfig({})).toEqual(DEFAULT_LOAD_CONFIG)
    expect(parseSampling({})).toEqual(DEFAULT_SAMPLING)
  })
})
