import { describe, expect, it } from 'vitest'
import type { DestroyAsk, RentalsState, RentalView } from '@shared/rentals'
import {
  acceptState,
  ACCOUNT_LINE,
  appName,
  askExpired,
  canDestroy,
  costText,
  countText,
  destroyTexts,
  dollars,
  duration,
  gpuLabel,
  headerText,
  idleText,
  idleWarningHint,
  idleWarningOn,
  labelText,
  listTimeText,
  outcomeInfo,
  pageMode,
  rate,
  runningFor,
  sortRentals,
  statusInfo,
  stoppedText,
  totals,
  utilText
} from '../src/renderer/src/lib/rentals'

// Pure functions only: nothing here reaches a file, a host or a clock.

function rental(over: Partial<RentalView> = {}): RentalView {
  return {
    id: 1,
    machineId: 10,
    label: 'rulz-trainer-0123abcd',
    app: 'rulz-trainer',
    status: 'running',
    billing: true,
    gpuName: 'RTX 4090',
    numGpus: 1,
    dollarsPerHour: 0.5,
    storagePerHour: 0.02,
    startedAt: 0,
    costUpTo: 1.234,
    gpuUtil: 80,
    idleSince: null,
    mark: null,
    ...over
  }
}

function state(over: Partial<RentalsState> = {}): RentalsState {
  return { seq: 1, rentals: null, at: null, loading: false, problem: null, message: null, listError: null, ...over }
}

describe('texts and numbers', () => {
  it('formats money', () => {
    expect(dollars(1.234)).toBe('$1.23')
    expect(dollars(0)).toBe('$0.00')
    expect(dollars(Number.NaN)).toBe('$0.00')
    expect(rate(0.0125)).toBe('$0.013')
    expect(rate(2.5)).toBe('$2.50')
  })

  it('formats durations', () => {
    expect(duration(10_000)).toBe('less than a minute')
    expect(duration(5 * 60_000)).toBe('5 min')
    expect(duration(60 * 60_000)).toBe('1 h')
    expect(duration((2 * 60 + 10) * 60_000)).toBe('2 h 10 min')
    expect(duration((3 * 24 + 4) * 3_600_000)).toBe('3 d 4 h')
    expect(duration(48 * 3_600_000)).toBe('2 d')
    expect(duration(-5000)).toBe('less than a minute')
  })

  it('says how long it has run, or nothing when the start is not known', () => {
    expect(runningFor(null, 1000)).toBeNull()
    expect(runningFor(0, 90 * 60_000)).toBe('1 h 30 min')
  })

  it('names the GPU', () => {
    expect(gpuLabel({ gpuName: 'RTX 4090', numGpus: 2 })).toBe('2x RTX 4090')
    expect(gpuLabel({ gpuName: 'RTX 4090', numGpus: 1 })).toBe('RTX 4090')
    expect(gpuLabel({ gpuName: '  ', numGpus: 1 })).toBe('GPU not reported')
  })

  it('names the app from the catalog and says when there is none', () => {
    expect(appName('rulz-trainer')).toBe('RulZ AI Trainer')
    expect(labelText({ app: 'rulz-trainer' })).toBe('Labelled by RulZ AI Trainer')
    expect(labelText({ app: null })).toBe('Not labelled by a RulZ app')
    for (const a of ['rulz-trainer', 'music-trainer', 'training-captioner', 'llm-suite', 'model-merger'] as const) {
      expect(appName(a)).not.toBe(a)
    }
  })

  it('gives each status a word and a tone', () => {
    expect(statusInfo('running')).toEqual({ word: 'Running', tone: 'ok' })
    expect(statusInfo('exited')).toEqual({ word: 'Stopped', tone: 'neutral' })
    expect(statusInfo('loading').word).toBe('Starting')
    expect(statusInfo('offline').tone).toBe('warn')
    expect(statusInfo('unknown').word).toBe('Status unknown')
    expect(statusInfo('weird').word).toBe('Weird')
    expect(statusInfo('x'.repeat(60)).word.length).toBe(24)
  })

  it('writes the cost as an upper bound, and GPU use', () => {
    expect(costText({ costUpTo: 1.234 })).toBe('up to about $1.23')
    expect(costText({ costUpTo: null })).toBeNull()
    expect(utilText({ gpuUtil: 41.6 })).toBe('42%')
    expect(utilText({ gpuUtil: 0 })).toBe('0%')
    expect(utilText({ gpuUtil: null })).toBe('not reported')
  })

  it('says a stopped instance still bills its disk', () => {
    expect(stoppedText({ storagePerHour: 0.012 })).toBe('Not running. Its disk still bills: $0.012 per hour.')
    expect(stoppedText({ storagePerHour: null })).toContain('did not say')
  })

  it('writes the idle warning', () => {
    expect(idleText(0, 42 * 60_000)).toBe('GPU under 5% for 42 min. It may be idle, or downloading or uploading.')
  })

  it('says whose account it is', () => {
    expect(ACCOUNT_LINE).toBe(
      'Instances on the account of the vast.ai key in Settings, Keys. Apps with their own key may use another account.'
    )
  })

  it('counts', () => {
    expect(countText(1)).toBe('1 instance')
    expect(countText(0)).toBe('0 instances')
    expect(countText(3)).toBe('3 instances')
  })

  it('writes the time of the list', () => {
    const clock = (ms: number): string => `T${ms}`
    expect(listTimeText(null, 5, clock)).toBe('not read yet')
    expect(listTimeText(1000, 1000 + 30_000, clock)).toBe('T1000 (just now)')
    expect(listTimeText(1000, 1000 + 5 * 60_000, clock)).toBe('T1000 (5 min ago)')
  })
})

describe('totals and order', () => {
  const list = [
    rental({ id: 1, dollarsPerHour: 0.5 }),
    rental({ id: 2, dollarsPerHour: 1.25 }),
    rental({ id: 3, billing: false, status: 'exited', dollarsPerHour: 0.9, storagePerHour: 0.03 }),
    rental({ id: 4, billing: false, status: 'exited', dollarsPerHour: 2, storagePerHour: null })
  ]

  it('adds the billing ones at the full price and the others at their disk price, apart', () => {
    const t = totals(list)
    expect(t.runningPerHour).toBeCloseTo(1.75)
    expect(t.disksPerHour).toBeCloseTo(0.03)
    expect(t.disksUnknown).toBe(1)
    expect(t.count).toBe(4)
    expect(t.billing).toBe(2)
  })

  it('writes the header', () => {
    const h = headerText(totals(list))
    expect(h.running).toBe('Running: $1.75 per hour')
    expect(h.disks).toBe('Disks of stopped instances: $0.03 per hour (some not reported)')
    expect(headerText(totals([rental()])).disks).toBeNull()
    expect(headerText(totals([])).running).toBe('Running: $0.00 per hour')
    expect(headerText(totals([rental({ billing: false, storagePerHour: null })])).disks).toBe(
      'Disks of stopped instances: price not reported'
    )
  })

  it('puts billing ones first, then the dearest, then the lowest id, without touching the input', () => {
    const copy = [...list]
    const sorted = sortRentals(list)
    expect(sorted.map((r) => r.id)).toEqual([2, 1, 4, 3])
    expect(list).toEqual(copy)
    expect(sortRentals([rental({ id: 9 }), rental({ id: 3 })]).map((r) => r.id)).toEqual([3, 9])
  })
})

describe('which state is shown', () => {
  it('drops a state that is not newer', () => {
    const a = state({ seq: 5 })
    expect(acceptState(null, a)).toBe(a)
    expect(acceptState(a, state({ seq: 4 }))).toBe(a)
    expect(acceptState(a, state({ seq: 5 }))).toBe(a)
    const b = state({ seq: 6 })
    expect(acceptState(a, b)).toBe(b)
  })

  it('picks the page mode', () => {
    expect(pageMode(null).kind).toBe('loading')
    expect(pageMode(state({ loading: true })).kind).toBe('loading')
    expect(pageMode(state({ problem: 'no-key' }))).toEqual({ kind: 'no-key', showList: false, stale: false })
    expect(pageMode(state({ problem: 'auth', rentals: [rental()] }))).toEqual({ kind: 'auth', showList: false, stale: false })
    expect(pageMode(state({ rentals: [] })).kind).toBe('none')
    expect(pageMode(state({ rentals: [rental()] }))).toEqual({ kind: 'list', showList: true, stale: false })
  })

  it('keeps the old list when vast.ai cannot be reached, and marks it', () => {
    expect(pageMode(state({ problem: 'unreachable', rentals: [rental()] }))).toEqual({ kind: 'unreachable', showList: true, stale: true })
    expect(pageMode(state({ problem: 'unreachable', rentals: null }))).toEqual({ kind: 'unreachable', showList: false, stale: false })
  })
})

describe('the Destroy question', () => {
  const ask = (r: RentalView, expiresAt = 10_000): DestroyAsk => ({ confirmId: 'c1', expiresAt, rental: r })

  it('warns, and asks for a tick on an instance no RulZ app labelled', () => {
    const labelled = destroyTexts({ app: 'llm-suite' })
    expect(labelled.needsTick).toBe(false)
    expect(labelled.strong).toBeNull()
    expect(labelled.lead.join(' ')).toContain('cannot be undone')
    expect(labelled.lead.join(' ')).toContain('will see its job fail')
    const other = destroyTexts({ app: null })
    expect(other.needsTick).toBe(true)
    expect(other.strong).toContain('not labelled by a RulZ app')
  })

  it('runs out at the expiry time', () => {
    expect(askExpired({ expiresAt: 100 }, 99)).toBe(false)
    expect(askExpired({ expiresAt: 100 }, 100)).toBe(true)
  })

  it('works only with a live confirm, the tick where needed, and nothing under way', () => {
    const own = ask(rental())
    const foreign = ask(rental({ app: null, label: '' }))
    expect(canDestroy({ ask: null, now: 0, ticked: true, busy: false })).toBe(false)
    expect(canDestroy({ ask: own, now: 0, ticked: false, busy: false })).toBe(true)
    expect(canDestroy({ ask: own, now: 10_000, ticked: false, busy: false })).toBe(false)
    expect(canDestroy({ ask: own, now: 0, ticked: false, busy: true })).toBe(false)
    expect(canDestroy({ ask: foreign, now: 0, ticked: false, busy: false })).toBe(false)
    expect(canDestroy({ ask: foreign, now: 0, ticked: true, busy: false })).toBe(true)
    expect(canDestroy({ ask: foreign, now: 20_000, ticked: true, busy: false })).toBe(false)
  })

  it('names each outcome', () => {
    expect(outcomeInfo('destroyed')).toEqual({ word: 'Destroyed', tone: 'ok' })
    expect(outcomeInfo('refused')).toEqual({ word: 'Not destroyed', tone: 'danger' })
    expect(outcomeInfo('unclear')).toEqual({ word: 'Unclear', tone: 'warn' })
  })
})

describe('the idle switch in Settings', () => {
  it('is on unless turned off', () => {
    expect(idleWarningOn(undefined)).toBe(true)
    expect(idleWarningOn(true)).toBe(true)
    expect(idleWarningOn(false)).toBe(false)
  })

  it('says what it does and that it never destroys', () => {
    expect(idleWarningHint()).toBe(
      'Checks vast.ai every 5 minutes while the launcher runs and warns when a rented GPU was under 5% for 30 minutes. It never destroys anything.'
    )
  })
})
