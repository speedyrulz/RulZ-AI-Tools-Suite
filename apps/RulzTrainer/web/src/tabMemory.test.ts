// A place's tab goes back to the last address inside it; clicking the tab of the place you are in goes to its start.
import { afterEach, describe, expect, it } from 'vitest'
import { forgetAddresses, rememberAddress, tabHref } from './router'

afterEach(() => forgetAddresses())

describe('tabHref', () => {
  it('leads to the place start when nothing was seen there', () => {
    expect(tabHref('runs', false)).toBe('/app/runs')
  })
  it('goes back to the run that was open', () => {
    rememberAddress('/app/runs/history%3Aa/charts')
    rememberAddress('/app/train/training')
    expect(tabHref('runs', false)).toBe('/app/runs/history%3Aa/charts')
    expect(tabHref('train', false)).toBe('/app/train/training')
  })
  it('keeps the query (the Compare picks)', () => {
    rememberAddress('/app/compare', '?runs=a,b')
    expect(tabHref('compare', false)).toBe('/app/compare?runs=a,b')
  })
  it('after going back to the list, the tab leads to the list', () => {
    rememberAddress('/app/runs/x')
    rememberAddress('/app/runs')
    expect(tabHref('runs', false)).toBe('/app/runs')
  })
  it('from inside the place, the tab leads to its start', () => {
    rememberAddress('/app/runs/x')
    expect(tabHref('runs', true)).toBe('/app/runs')
  })
  it('ignores addresses outside the app and unknown places', () => {
    rememberAddress('/settings/x')
    rememberAddress('/app/nowhere/y')
    expect(tabHref('runs', false)).toBe('/app/runs')
  })
})
