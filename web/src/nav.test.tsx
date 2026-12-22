// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from 'vitest'
import { navigate } from './nav'

const at = () => location.pathname + location.search

describe('navigate', () => {
  beforeEach(() => history.replaceState(null, '', '/app/compare?runs=history%3Aa:1'))

  it('goes to the same page without its query: the Compare tab pressed on Compare is the way back to its start', () => {
    navigate('/app/compare')
    expect(at()).toBe('/app/compare')
  })

  it('adds no history entry for the address that is shown already', () => {
    const n = history.length
    navigate('/app/compare?runs=history%3Aa:1')
    expect(history.length).toBe(n)
    navigate('/app/runs')
    expect(history.length).toBe(n + 1)
  })
})
