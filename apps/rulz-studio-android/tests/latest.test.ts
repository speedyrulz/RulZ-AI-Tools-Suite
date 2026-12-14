import { describe, expect, it } from 'vitest'
import { latestOnly } from '../src/lib/latest'

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))

describe('latestOnly', () => {
  it('runs one at a time and drops the lists that were replaced while one ran', async () => {
    const started: number[] = []
    const finished: number[] = []
    const gates: (() => void)[] = []
    const run = latestOnly(async (n: number) => {
      started.push(n)
      await new Promise<void>((r) => gates.push(r))
      finished.push(n)
    })
    run(1)
    run(2)
    run(3)
    await tick()
    expect(started).toEqual([1])
    gates[0]()
    await tick()
    // 2 was superseded by 3.
    expect(started).toEqual([1, 3])
    expect(finished).toEqual([1])
    gates[1]()
    await tick()
    expect(finished).toEqual([1, 3])
  })

  it('never applies an older value after a newer one, however slow the older one is', async () => {
    const applied: number[] = []
    const delays: Record<number, number> = { 1: 30, 2: 0 }
    const run = latestOnly(async (n: number) => {
      await new Promise((r) => setTimeout(r, delays[n]))
      applied.push(n)
    })
    run(1)
    run(2)
    await new Promise((r) => setTimeout(r, 80))
    expect(applied).toEqual([1, 2])
  })

  it('merges a replaced value into the newer one when asked (a flag on the older one must not get lost)', async () => {
    type Snap = { jobs: string; backlog: boolean }
    const handled: Snap[] = []
    let release: () => void = () => undefined
    const run = latestOnly<Snap>(
      async (v) => {
        handled.push(v)
        if (handled.length === 1) await new Promise<void>((r) => (release = r))
      },
      undefined,
      (older, newer) => ({ ...newer, backlog: older.backlog || newer.backlog })
    )
    run({ jobs: 'first', backlog: false })
    run({ jobs: 'older', backlog: true })
    run({ jobs: 'newer', backlog: false })
    release()
    await tick()
    expect(handled.map((h) => h.jobs)).toEqual(['first', 'newer'])
    expect(handled[1].backlog).toBe(true)
  })

  it('goes on after a handler failed', async () => {
    const errors: unknown[] = []
    const seen: number[] = []
    const run = latestOnly(async (n: number) => {
      seen.push(n)
      if (n === 1) throw new Error('boom')
    }, (e) => errors.push(e))
    run(1)
    await tick()
    run(2)
    await tick()
    expect(seen).toEqual([1, 2])
    expect(errors).toHaveLength(1)
  })
})
