import { describe, expect, it } from 'vitest'
import { badgeOf, type BadgeKind } from '@shared/badge'
import type { AppView, InstalledInfo } from '@shared/types'

const installed = (over: Partial<InstalledInfo> = {}): InstalledInfo => ({ managed: true, needsSetup: false, ...over }) as InstalledInfo
const view = (over: Partial<AppView> = {}): AppView =>
  ({ installed: installed(), running: false, missing: false, updateAvailable: false, held: false, isNew: false, ...over }) as AppView

/** Everything that could apply at once, so each row shows what wins. */
const all = { missing: true, closedEarly: { code: 1, seconds: 4 }, updateAvailable: true, held: true, installed: installed({ needsSetup: true, managed: false }) }

describe('the status badge', () => {
  const table: [string, AppView, BadgeKind | null][] = [
    ['working', view({ ...all, running: true, work: { state: 'busy', what: 'x' } }), 'working'],
    ['running, no job reported', view({ ...all, running: true, work: { state: 'none' } }), 'running'],
    ['running, unknown', view({ running: true, work: { state: 'unknown' } }), 'running'],
    ['running', view({ ...all, running: true }), 'running'],
    ['new', view({ installed: null, isNew: true }), 'new'],
    ['not installed', view({ installed: null }), null],
    ['missing', view(all), 'missing'],
    ['setup', view({ ...all, missing: false }), 'setup'],
    ['closed early', view({ ...all, missing: false, installed: installed({ managed: false }) }), 'closed'],
    ['update', view({ updateAvailable: true, held: true, installed: installed({ managed: false }) }), 'update'],
    ['held', view({ held: true, installed: installed({ managed: false }) }), 'held'],
    ['found', view({ installed: installed({ managed: false }) }), 'found'],
    ['installed', view(), 'installed']
  ]
  it.each(table)('%s', (_name, v, want) => {
    expect(badgeOf(v, true)).toBe(want)
  })

  it("shows no New on an app's own page", () => {
    expect(badgeOf(view({ installed: null, isNew: true }), false)).toBeNull()
  })
})
