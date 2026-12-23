// The stream events of chat requests that are not a chat of the chat page (a benchmark reply, a compare side, a Writing
// generation): one listener for all of them, which gives each event to the handler of its request.
import type { StreamEvent } from '@shared/types'
import { on } from './api'

const handlers = new Map<string, (e: StreamEvent) => void>()
let subscribed = false

/** Gives the events of `requestId` to `handler` until the returned function is called. Call it before chat:start is sent. */
export function followChat(requestId: string, handler: (e: StreamEvent) => void): () => void {
  if (!subscribed) {
    subscribed = true
    on('chat:event', (e) => handlers.get(e.requestId)?.(e))
  }
  handlers.set(requestId, handler)
  return () => void handlers.delete(requestId)
}
