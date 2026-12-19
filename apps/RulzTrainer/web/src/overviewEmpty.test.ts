// The Overview's empty Loss and Likeness charts (4.151.0): a run whose points have no clock says so in Time mode, as
// a run on vast.ai did before its clock reached the page; it read "The loss chart appears when the run starts.".
import { describe, expect, it } from 'vitest'
import { emptyChartText } from './Overview'

const base = { mode: 'time', had: true, has: false, queued: false, kept: false, live: true }
const NO_CLOCK = 'This run has no training time recorded, so it cannot be drawn by time. Switch the charts to Steps.'

describe('emptyChartText', () => {
  it('points by step but none by time: says there is no training time, for both charts', () => {
    expect(emptyChartText('loss', base)).toBe(NO_CLOCK)
    expect(emptyChartText('likeness', base)).toBe(NO_CLOCK)
  })

  it('by steps, or with no points at all, says what the run\'s state means', () => {
    expect(emptyChartText('loss', { ...base, mode: 'step' })).toBe('The loss chart appears after the first steps.')
    expect(emptyChartText('likeness', { ...base, had: false })).toBe('Likeness appears after the first probe.')
    expect(emptyChartText('loss', { ...base, had: false, queued: true })).toBe('The loss chart appears when the run starts.')
    expect(emptyChartText('likeness', { ...base, had: false, queued: true })).toBe('Likeness is measured once the run has started.')
    expect(emptyChartText('loss', { ...base, had: false, live: false, kept: true })).toBe('The loss chart is not kept once the run\'s folder is gone.')
    expect(emptyChartText('loss', { ...base, had: false, live: false })).toBe('This run did not record a loss.')
    expect(emptyChartText('likeness', { ...base, had: false, live: false })).toBe('This run did not measure likeness.')
  })
})
