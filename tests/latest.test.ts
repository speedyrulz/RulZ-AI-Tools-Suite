import { describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ shell: {} }))

const { mergeLatest, readLatestCache } = await import('../src/main/apps')

const info = (version: string) => ({ version, label: version, date: null, downloadSize: null, url: null })

describe('mergeLatest', () => {
  it('keeps the known version when a refresh fails, with the error for display', () => {
    const prev = { info: info('v1.2.0'), error: null, release: null, at: 1000 }
    const next = { info: null, error: "GitHub's request limit was reached.", release: null }
    const merged = mergeLatest(prev, next)
    expect(merged.info?.version).toBe('v1.2.0')
    expect(merged.error).toMatch(/request limit/)
    expect(merged.at).toBe(1000)
  })

  it('takes a successful answer as it is', () => {
    const next = { info: info('v1.3.0'), error: null, release: null, at: 2000 }
    expect(mergeLatest({ info: info('v1.2.0'), error: null, release: null, at: 1 }, next)).toBe(next)
  })

  it('has nothing to keep without an earlier answer', () => {
    const next = { info: null, error: 'offline', release: null }
    expect(mergeLatest(undefined, next)).toBe(next)
  })
})

describe('readLatestCache', () => {
  it('reads the per-app format', () => {
    const m = readLatestCache({ v: 3, entries: { a: { info: info('v1'), at: 5 } } })
    expect(m.get('a')).toMatchObject({ info: { version: 'v1' }, at: 5 })
  })

  it("reads the older launcher's format (one time for every app)", () => {
    const m = readLatestCache({ v: 3, at: 7, entries: { a: info('v1'), b: info('v2') } })
    expect(m.get('b')).toMatchObject({ info: { version: 'v2' }, at: 7 })
  })

  it('shows entries saved before release notes were kept, but counts them as old so the next check asks again', () => {
    const m = readLatestCache({ entries: { a: { info: info('v1'), at: 5 } } })
    expect(m.get('a')).toMatchObject({ info: { version: 'v1' }, at: 0 })
    expect(m.get('a')?.info?.notes).toBeUndefined()
    expect(readLatestCache({ at: 7, entries: { b: info('v2') } }).get('b')).toMatchObject({ at: 0 })
    // Format 2 had no notes for source apps.
    expect(readLatestCache({ v: 2, entries: { a: { info: info('v1'), at: 5 } } }).get('a')).toMatchObject({ info: { version: 'v1' }, at: 0 })
  })

  it('keeps saved release notes, and drops malformed ones', () => {
    const good = { ...info('v2'), notes: [{ version: 'v2', line: 'Faster' }, { version: 'v1.9', line: '' }], moreNotes: 3 }
    const m = readLatestCache({ v: 3, entries: { a: { info: good, at: 5 }, b: { info: { ...info('v2'), notes: 'x', moreNotes: -1 } as never, at: 5 } } })
    expect(m.get('a')?.info).toMatchObject({ notes: good.notes, moreNotes: 3 })
    expect(m.get('b')?.info?.notes).toBeUndefined()
    expect(m.get('b')?.info?.moreNotes).toBeUndefined()
  })

  it('keeps and cleans notesFor', () => {
    const base = { ...info('v2'), notes: [{ version: 'v2', line: 'x' }] }
    const m = readLatestCache({ v: 3, entries: { a: { info: { ...base, notesFor: 'v1' }, at: 5 }, b: { info: { ...base, notesFor: 7 } as never, at: 5 } } })
    expect(m.get('a')?.info?.notesFor).toBe('v1')
    expect(m.get('b')?.info?.notesFor).toBeUndefined()
  })

  it('copes with no cache', () => {
    expect(readLatestCache(null).size).toBe(0)
  })
})
