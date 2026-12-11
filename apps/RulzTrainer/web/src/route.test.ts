import { describe, expect, it } from 'vitest'
import { compareHref, parseRoute, runHref } from './route'
import { placeFromPath } from './router'

describe('parseRoute', () => {
  it('knows the list, a run page, its views and settings', () => {
    expect(parseRoute('/app/runs')).toEqual({ page: 'runs' })
    expect(parseRoute('/app/runs/')).toEqual({ page: 'runs' })
    expect(parseRoute('/app/runs/history%3Aelena-2026')).toEqual({ page: 'run', id: 'history:elena-2026', view: 'overview' })
    expect(parseRoute('/app/runs/local%3Aabc/charts')).toEqual({ page: 'run', id: 'local:abc', view: 'charts' })
    expect(parseRoute('/app/settings')).toEqual({ page: 'settings' })
  })
  it('falls back to the overview for an unknown view and ignores other places', () => {
    expect(parseRoute('/app/runs/x/nonsense')).toEqual({ page: 'run', id: 'x', view: 'overview' })
    expect(parseRoute('/app/train')).toEqual({ page: 'place' })
    expect(parseRoute('/app/compare')).toEqual({ page: 'compare' })
    expect(parseRoute('/app/compare/')).toEqual({ page: 'compare' })
    expect(parseRoute('/app/')).toEqual({ page: 'place' })
  })
  it('keeps a raw id when it cannot be decoded', () => {
    expect(parseRoute('/app/runs/%E0%A4%A')).toEqual({ page: 'run', id: '%E0%A4%A', view: 'overview' })
  })
  it('encodes ids into paths and keeps Runs active for run pages', () => {
    expect(runHref('history:a b')).toBe('/app/runs/history%3Aa%20b')
    expect(runHref('local:x', 'log')).toBe('/app/runs/local%3Ax/log')
    expect(placeFromPath('/app/runs/history%3Aa/pictures')).toBe('runs')
    expect(compareHref(['history:a', 'local:b'])).toBe('/app/compare?runs=history%3Aa,local%3Ab')
  })
})
