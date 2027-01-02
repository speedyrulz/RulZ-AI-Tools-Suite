import { useEffect, type RefObject } from 'react'
import type { ChatMessage } from '@shared/types'
import { useGrowBack } from '../../hooks/useGrowBack'
import { cn } from '../../lib/format'
import { scrollToPlace } from '../../lib/highlight'
import { canJumpTo } from '../../lib/messageWindow'
import { useFind } from '../../stores/find'
import { MessageItem } from './MessageItem'

/** A chat's messages, newest first on screen (lib/messageWindow.ts). Give it the chat's id as `key`, so each chat starts afresh. */
export function MessageList({
  messages,
  streamingId,
  promptProgress,
  scroller,
  pinned
}: {
  messages: ChatMessage[]
  streamingId: string | null
  promptProgress: number | null
  scroller: RefObject<HTMLDivElement | null>
  /** True while the view follows the newest message. */
  pinned: RefObject<boolean>
}) {
  const start = useGrowBack(messages.length, scroller, pinned)

  // A jump of the search waits until its message is there: the steps above get to it.
  const active = useFind((s) => s.active)
  const jump = useFind((s) => s.jump)
  const target = jump ? messages.findIndex((m) => m.id === jump.messageId) : -1
  const gone = target < 0
  const ready = canJumpTo(target, start)
  useEffect(() => {
    const el = scroller.current
    const { landed, query } = useFind.getState()
    if (!jump || !el) return
    if (gone) return landed(jump)
    if (!ready) return
    return scrollToPlace(
      el,
      jump,
      query,
      () => {
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
      },
      () => landed(jump)
    )
  }, [jump, gone, ready, scroller, pinned])

  // While older messages are added above, everything below them moves at each step. As a box of its own a message moves as one
  // piece; otherwise the browser walks through every element of the chat twice a step. Not once they are all there: a wide
  // formula in the text would no longer give the page its horizontal scroll bar.
  return (
    <div className={cn('mx-auto max-w-3xl space-y-6 px-6 py-6', start > 0 && '[&>div]:[contain:layout_style]')}>
      {messages.slice(start).map((m, i) => (
        // isolate: the browser then keeps what it drew of each message. Without it every part of a streaming reply made it go
        // through the whole chat again, a quarter of the work in a chat of some hundred messages.
        <div key={m.id} data-mid={m.id} className="isolate">
          <MessageItem
            message={m}
            isLast={start + i === messages.length - 1}
            streaming={m.id === streamingId}
            promptProgress={m.id === streamingId ? promptProgress : null}
            reveal={active?.messageId === m.id ? active : null}
          />
        </div>
      ))}
    </div>
  )
}
