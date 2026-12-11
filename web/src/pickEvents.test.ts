import { afterEach, describe, expect, it } from 'vitest'
import { DraftStore, type Env } from './draftStore'
import { onUserPick } from './pickEvents'
import { draftFixture } from './trainFixtures'

function rig() {
  const d = draftFixture()
  const env: Env = {
    net: { get: async () => d as never, send: async () => d as never },
    setTimer: () => 1,
    clearTimer: () => undefined,
    notify: () => undefined
  }
  const store = new DraftStore(env)
  store.adopt(d)
  const picks: string[] = []
  const off = onUserPick((k) => picks.push(k))
  return { store, picks, off }
}

let stop: (() => void) | null = null
afterEach(() => { stop?.(); stop = null })

describe('user picks', () => {
  it('a select change is a pick at once', () => {
    const r = rig()
    stop = r.off
    r.store.set('model_preset', 'Some-Other-Model')
    expect(r.picks).toEqual(['model_preset'])
  })
  it('other settings and an unchanged value are no pick', () => {
    const r = rig()
    stop = r.off
    r.store.set('dora', true)
    r.store.set('model_preset', r.store.current()?.values.model_preset)
    expect(r.picks).toEqual([])
  })
  it('a typed custom path is a pick only when it is committed (flush: blur or Enter)', async () => {
    const r = rig()
    stop = r.off
    r.store.set('model_path', 'a/b', true)
    r.store.set('model_path', 'a/bc', true)
    expect(r.picks).toEqual([])
    await r.store.flush()
    expect(r.picks).toEqual(['model_path'])
    await r.store.flush()
    expect(r.picks).toEqual(['model_path'])
  })
})
