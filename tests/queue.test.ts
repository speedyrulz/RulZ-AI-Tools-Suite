import { describe, expect, it } from 'vitest'
import type { JobState } from '../src/shared/types'
import { runQueue } from '../src/renderer/src/lib/queue'

/** A queue of made-up apps: `ends` says how each one's job ends; an Error is thrown when it is started. */
function queue(ends: Record<string, JobState['phase'] | Error>, order = Object.keys(ends)) {
  const log: string[] = []
  const steps = {
    next: (tried: ReadonlySet<string>) => {
      const id = order.find((x) => !tried.has(x))
      return id ? { id, name: id.toUpperCase() } : null
    },
    start: async (id: string) => {
      log.push(`start ${id}`)
      const end = ends[id]
      if (end instanceof Error) throw end
    },
    wait: async (id: string) => {
      await Promise.resolve()
      log.push(`end ${id}`)
      return ends[id] as JobState['phase']
    },
    onResult: (r: { id: string; end: string }) => void log.push(`told ${r.id} ${r.end}`)
  }
  return { log, order, steps }
}

describe('runQueue', () => {
  it('does the apps one after the other and tells each result before the next starts', async () => {
    const { log, steps } = queue({ a: 'done', b: 'done' })
    expect((await runQueue(steps)).map((r) => [r.name, r.end])).toEqual([['A', 'done'], ['B', 'done']])
    expect(log).toEqual(['start a', 'end a', 'told a done', 'start b', 'end b', 'told b done'])
  })
  it('carries on after a failed and a refused one, each tried once', async () => {
    const no = new Error('Close it first')
    const { log, steps } = queue({ a: 'error', b: no, c: 'done' })
    expect(await runQueue(steps)).toEqual([
      { id: 'a', name: 'A', end: 'failed' },
      { id: 'b', name: 'B', end: 'refused', error: no },
      { id: 'c', name: 'C', end: 'done' }
    ])
    expect(log.filter((l) => l.startsWith('start'))).toEqual(['start a', 'start b', 'start c'])
  })
  it('stops at a cancelled one', async () => {
    const { log, steps } = queue({ a: 'done', b: 'cancelled', c: 'done' })
    expect((await runQueue(steps)).map((r) => r.end)).toEqual(['done', 'cancelled'])
    expect(log).not.toContain('start c')
  })
  it('takes an app that became ready meanwhile, also before one that waits', async () => {
    const { log, order, steps } = queue({ a: 'done', b: 'done', late: 'done' }, ['a', 'b'])
    await runQueue({ ...steps, wait: async (id) => (id === 'a' && order.unshift('late'), 'done') })
    expect(log.filter((l) => l.startsWith('start'))).toEqual(['start a', 'start late', 'start b'])
  })
  it('gives nothing for nothing, and ends when the same app is given twice', async () => {
    expect(await runQueue(queue({}).steps)).toEqual([])
    const { log, steps } = queue({ a: 'done' })
    await runQueue({ ...steps, next: () => ({ id: 'a', name: 'A' }) })
    expect(log.filter((l) => l.startsWith('start'))).toEqual(['start a'])
  })
})
