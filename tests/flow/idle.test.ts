// How the runner waits for a command that runs for days: it looks up twice a second, and leaves nothing behind each time.
import { describe, expect, it } from 'vitest'
import { Engine } from '../../src/runner/engine'

describe('waiting for the end of a command', () => {
  function setup() {
    let now = 0
    let looked = 0
    let nap: 'short' | 'never' = 'short'
    const d = { now: () => now, sleep: (ms: number) => (nap === 'never' ? new Promise<void>(() => undefined) : Promise.resolve().then(() => void (now += ms))) }
    const engine = new Engine('none', { steps: [] } as never, null, d as never) as unknown as {
      poll: () => Promise<boolean>
      idle: (ms: number, early?: () => boolean, until?: Promise<unknown>) => Promise<void>
    }
    engine.poll = () => Promise.resolve((looked++, false))
    let end!: () => void
    const ended = new Promise<void>((resolve) => (end = resolve))
    let listeners = 0
    const then = ended.then.bind(ended)
    ended.then = ((...a: Parameters<typeof then>) => (listeners++, then(...a))) as typeof ended.then
    return { engine, ended, end, sleepsForEver: () => void (nap = 'never'), get listeners() { return listeners }, get looked() { return looked }, get now() { return now } }
  }

  it('listens to it once, however long it runs', async () => {
    const t = setup()
    for (let i = 0; i < 1000; i++) await t.engine.idle(500, undefined, t.ended)
    expect(t.now).toBe(500_000)
    expect(t.looked).toBe(1000)
    expect(t.listeners).toBe(1)
  })
  it('its end wakes the wait at once, and a later wait does not begin', async () => {
    const t = setup()
    await t.engine.idle(500, undefined, t.ended)
    t.sleepsForEver()
    const wait = t.engine.idle(500, undefined, t.ended)
    t.end()
    await wait
    await t.engine.idle(500, undefined, t.ended)
    expect(t.looked).toBe(1)
  })
})
