// Code shared by several stores: the one chat:event listener (lib/chatStream.ts) and the call tracking of the OpenRouter and
// vast.ai stores (lib/stateCalls.ts).
import { expect, it, vi } from 'vitest'
import type { StreamEvent } from '../src/shared/types'

const listeners = vi.hoisted(() => [] as { channel: string; fn: (payload: unknown) => void }[])
vi.mock('../src/renderer/src/lib/api', () => ({
  on: (channel: string, fn: (payload: unknown) => void) => {
    listeners.push({ channel, fn })
    return () => undefined
  }
}))

import { followChat } from '../src/renderer/src/lib/chatStream'
import { callBusy, callKey, channelBusy, newer } from '../src/renderer/src/lib/stateCalls'

it('followed chat requests share one chat:event listener, added with the first one, and get only their own events', () => {
  expect(listeners).toHaveLength(0)
  const got: string[] = []
  const event = (requestId: string, content: string) => listeners[0].fn({ requestId, type: 'delta', content } as StreamEvent)
  const stopA = followChat('a', (e) => got.push(`a:${e.type === 'delta' ? e.content : e.type}`))
  followChat('b', (e) => got.push(`b:${e.type === 'delta' ? e.content : e.type}`))
  expect(listeners.map((l) => l.channel)).toEqual(['chat:event'])
  event('a', '1')
  event('b', '2')
  event('c', '3')
  stopA()
  event('a', '4')
  event('b', '5')
  expect(got).toEqual(['a:1', 'b:2', 'b:5'])
})

it('an older state never replaces a newer one, and an equal one is taken', () => {
  const have = { rev: 5, from: 'have' }
  expect(newer(null, have).state).toBe(have)
  expect(newer(have, { rev: 4, from: 'got' }).state).toBe(have)
  expect(newer(have, { rev: 5, from: 'got' }).state.from).toBe('got')
  expect(newer(have, { rev: 6, from: 'got' }).state.from).toBe('got')
})

it('a call is busy by its channel and arguments, a channel by any of its calls', () => {
  const s = { inflight: { [callKey('remote:stop', [7])]: true as const } }
  expect(callBusy(s, 'remote:stop', 7)).toBe(true)
  expect(callBusy(s, 'remote:stop', 8)).toBe(false)
  expect(channelBusy(s, 'remote:stop')).toBe(true)
  expect(channelBusy(s, 'remote:st')).toBe(false)
})
