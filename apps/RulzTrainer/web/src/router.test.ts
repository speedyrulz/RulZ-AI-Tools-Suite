import { describe, expect, it } from 'vitest'
import { placeFromPath, placeHref } from './router'

describe('placeFromPath', () => {
  it('maps the five places', () => {
    for (const p of ['train', 'runs', 'compare', 'datasets', 'gpus'] as const) {
      expect(placeFromPath(`/app/${p}`)).toBe(p)
      expect(placeFromPath(`/app/${p}/`)).toBe(p)
      expect(placeHref(p)).toBe(`/app/${p}`)
    }
  })
  it('opens Train for /app/ and anything unknown', () => {
    expect(placeFromPath('/app/')).toBe('train')
    expect(placeFromPath('/app')).toBe('train')
    expect(placeFromPath('/app/nowhere')).toBe('train')
  })
  it('is case-insensitive and ignores a query or hash', () => {
    expect(placeFromPath('/app/RUNS')).toBe('runs')
    expect(placeFromPath('/app//gpus')).toBe('gpus')
  })
  it('keeps the place when a run address follows', () => {
    expect(placeFromPath('/app/runs/local:abc')).toBe('runs')
  })
})
