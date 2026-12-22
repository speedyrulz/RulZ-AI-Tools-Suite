// stopPrompt: when a cancel may say that a prompt is gone.
import { describe, expect, it } from 'vitest'
import { stopPrompt, type GridClient, type RenderState } from '../src/main/grid/render'

interface Server {
  del?: boolean
  interrupt?: boolean
  /** Where the prompt is afterwards; 'unknown': the queue cannot be read. */
  queue: 'running' | 'pending' | 'gone' | 'unknown'
}

async function stop(own: boolean, s: Server): Promise<{ error: string | null; calls: string[] }> {
  const calls: string[] = []
  const client = {
    deletePending: async () => {
      calls.push('delete')
      if (s.del === false) throw new Error('delete failed')
    },
    interrupt: async (id?: string) => {
      calls.push(`interrupt ${id}`)
      if (s.interrupt === false) throw new Error('interrupt failed')
    },
    queue: async () => {
      calls.push('queue')
      if (s.queue === 'unknown') throw new Error('no answer')
      return { running: s.queue === 'running' ? ['p1'] : [], pending: s.queue === 'pending' ? ['p1'] : [] }
    }
  } as unknown as GridClient
  const st: RenderState = { client, promptId: 'p1', cancelled: false, cancelRequested: false, cancelling: null, submitting: null, outcomes: new Map(), wake: null }
  const error = await stopPrompt(st, own).then(
    () => null,
    (e: Error) => e.message
  )
  return { error, calls }
}

describe('stopPrompt', () => {
  it('own server: a failed interrupt counts only when the queue shows the prompt is gone', async () => {
    expect((await stop(true, { interrupt: false, queue: 'running' })).error).toBe('interrupt failed')
    expect((await stop(true, { interrupt: false, queue: 'pending' })).error).toBe('interrupt failed')
    expect((await stop(true, { interrupt: false, queue: 'unknown' })).error).toBe('interrupt failed')
    expect((await stop(true, { interrupt: false, queue: 'gone' })).error).toBeNull()
  })

  it('own server: a failed delete is fine with a working interrupt unless the prompt still waits', async () => {
    expect((await stop(true, { del: false, queue: 'running' })).error).toBeNull()
    expect((await stop(true, { del: false, queue: 'pending' })).error).toBe('delete failed')
    expect((await stop(true, { del: false, interrupt: false, queue: 'running' })).error).toBe('delete failed')
    expect((await stop(true, { del: false, interrupt: false, queue: 'gone' })).error).toBeNull()
  })

  it('own server: nothing is looked up when both calls worked', async () => {
    expect(await stop(true, { queue: 'unknown' })).toEqual({ error: null, calls: ['delete', 'interrupt p1'] })
  })

  it('shared server: never interrupted, and a prompt that already runs is left to end', async () => {
    expect(await stop(false, { queue: 'running' })).toEqual({ error: null, calls: ['delete'] })
    expect(await stop(false, { del: false, queue: 'running' })).toEqual({ error: null, calls: ['delete', 'queue'] })
    expect((await stop(false, { del: false, queue: 'pending' })).error).toBe('delete failed')
  })
})
