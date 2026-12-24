import { describe, expect, it } from 'vitest'
import type { JobNewsItem, JobNewsState } from '../src/shared/jobNews'
import { jobAppOn, jobNotificationsOn, cleanOffList } from '../src/shared/jobNews'
import {
  acceptNews,
  badgeText,
  bellLabel,
  detailParts,
  EMPTY_TEXT,
  entryInfo,
  itemTitle,
  mutedAfter,
  ranText,
  resultInfo,
  whenText
} from '../src/renderer/src/lib/jobNews'

// Pure functions only: nothing here reaches a file, a host or a clock.

const item = (over: Partial<JobNewsItem> = {}): JobNewsItem => ({
  id: 'rulz-trainer:x',
  app: 'rulz-trainer',
  key: null,
  result: 'done',
  title: 'my-character-v3',
  where: 'pc',
  at: 1_000_000,
  seconds: null,
  done: null,
  failed: null,
  read: false,
  ...over
})
const state = (seq: number, items: JobNewsItem[] = []): JobNewsState => ({ seq, items, unread: items.length, active: true })

describe('state', () => {
  it('takes only a newer state', () => {
    const a = state(2)
    expect(acceptNews(null, a)).toBe(a)
    expect(acceptNews(a, state(1))).toBe(a)
    expect(acceptNews(a, state(2))).toBe(a)
    const c = state(3)
    expect(acceptNews(a, c)).toBe(c)
  })
  it('writes the badge and the bell label', () => {
    expect([0, 1, 9, 10, 250].map(badgeText)).toEqual(['', '1', '9', '9+', '9+'])
    expect(bellLabel(0)).toBe('Finished jobs')
    expect(bellLabel(3)).toBe('Finished jobs (3 new)')
  })
  it('has the empty text the brief asks for', () => {
    expect(EMPTY_TEXT).toBe('No finished jobs yet. Training runs, captions, renders and merges show here when they end.')
  })
})

describe('texts', () => {
  const now = 10_000_000_000
  it('says when', () => {
    expect(whenText(now, now)).toBe('just now')
    expect(whenText(now + 5000, now)).toBe('just now')
    expect(whenText(now - 12 * 60_000, now)).toBe('12 min ago')
    expect(whenText(now - 3 * 3600_000, now)).toBe('3 h ago')
    expect(whenText(now - 30 * 3600_000, now)).toBe('yesterday')
    expect(whenText(now - 4 * 86_400_000, now)).toBe('4 days ago')
  })
  it('says how long', () => {
    expect(ranText(null)).toBeNull()
    expect(ranText(5400)).toBe('1 h 30 min')
    expect(ranText(120)).toBe('2 min')
  })
  it('gives each result a word and an icon', () => {
    expect(resultInfo('done')).toMatchObject({ word: 'Finished', icon: 'done' })
    expect(resultInfo('failed')).toMatchObject({ word: 'Failed', icon: 'failed' })
    expect(resultInfo('ended')).toMatchObject({ word: 'Ended', icon: 'ended' })
  })
  it('shows a rental that is still billed as that, never as a finished or failed job', () => {
    expect(entryInfo(item({ kind: 'billed', result: 'ended' }))).toEqual({ word: 'Still billed', icon: 'billed', tone: 'warn' })
    expect(entryInfo(item({ result: 'failed' })).word).toBe('Failed')
  })
  it('lists the facts under a title', () => {
    expect(detailParts(item({ where: 'vast', done: 12, failed: 1, seconds: 5400, at: now - 3 * 3600_000 }), now)).toEqual([
      'on vast.ai',
      '12 done, 1 failed',
      'ran 1 h 30 min',
      '3 h ago'
    ])
    expect(detailParts(item({ at: now }), now)).toEqual(['just now'])
  })
  it('uses the app name when a job has no title', () => {
    expect(itemTitle(item(), 'RulZ AI Trainer')).toBe('my-character-v3')
    expect(itemTitle(item({ title: '' }), 'RulZ AI Trainer')).toBe('RulZ AI Trainer job')
  })
})

describe('settings', () => {
  it('is on unless turned off, per app too', () => {
    expect(jobNotificationsOn({})).toBe(true)
    expect(jobNotificationsOn({ jobNotifications: false })).toBe(false)
    expect(jobAppOn({}, 'rulz-trainer')).toBe(true)
    expect(jobAppOn({ jobNotificationsOff: ['rulz-trainer'] }, 'rulz-trainer')).toBe(false)
    expect(jobAppOn({ jobNotificationsOff: ['rulz-trainer'] }, 'rulz-studio')).toBe(true)
    expect(jobAppOn({ jobNotifications: false }, 'rulz-studio')).toBe(false)
  })
  it('works out the muted list from one switch', () => {
    expect(mutedAfter(undefined, 'rulz-studio', false)).toEqual(['rulz-studio'])
    expect(mutedAfter(['rulz-studio'], 'rulz-trainer', false)).toEqual(['rulz-trainer', 'rulz-studio'])
    expect(mutedAfter(['rulz-studio'], 'rulz-studio', true)).toEqual([])
    expect(mutedAfter(['rulz-studio'], 'rulz-studio', false)).toEqual(['rulz-studio'])
  })
  it('cleans a list of ids', () => {
    expect(cleanOffList(['model-merger', 'x', 'model-merger'])).toEqual(['model-merger'])
    expect(cleanOffList([])).toBeUndefined()
    expect(cleanOffList('rulz-trainer')).toBeUndefined()
  })
})
