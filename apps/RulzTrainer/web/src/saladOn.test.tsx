// @vitest-environment happy-dom
// SaladCloud's switch in the store: a page that asks only for it is not drawn again at every push of the server.
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { startData, useSaladOn } from './store'
import { EMPTY_STATE } from './types'

;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

let socket: { onmessage: ((ev: { data: unknown }) => void) | null }
class FakeSocket {
  onopen = null
  onmessage = null
  onclose = null
  onerror = null
  constructor() { socket = this }
  send() {}
  close() {}
}

it('draws a page again when SaladCloud is switched on, and not at the pushes after it', async () => {
  let answer: (r: Response) => void = () => undefined
  vi.stubGlobal('WebSocket', FakeSocket)
  vi.stubGlobal('fetch', () => new Promise<Response>((done) => { answer = done }))
  const drawn: boolean[] = []
  const Part = () => { drawn.push(useSaladOn()); return null }
  const root = createRoot(document.createElement('div'))
  await act(async () => { root.render(createElement(Part)) })
  await act(async () => { startData() })
  expect(drawn).toEqual([false])
  await act(async () => { answer(new Response(JSON.stringify({ ...EMPTY_STATE, salad: true }))); await new Promise((done) => setTimeout(done, 0)) })
  expect(drawn).toEqual([false, true])
  for (const load of [1, 2, 3]) {
    await act(async () => { socket.onmessage!({ data: JSON.stringify({ type: 'event', topic: 'machine', data: { machine: { gpus: [{ load }] }, credit: null } }) }) })
  }
  expect(drawn).toEqual([false, true])
  await act(async () => { root.unmount() })
  vi.unstubAllGlobals()
})
