import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import type { ChatMessage } from '@shared/types'
import { nextStep, olderFrom, openFrom, shownFrom } from '../../lib/messageWindow'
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
  const [from, setFrom] = useState(() => openFrom(messages.length))
  const start = shownFrom(from, messages.length)
  const last = useRef<{ start: number; height: number } | null>(null)

  const step = useRef(2)
  const began = useRef(0)

  // One short step at a time, so a click or a streamed token in between is handled first. Not a transition: every token
  // would throw away the one being rendered, and after 5 s React would do all the rest in one go.
  useEffect(() => {
    if (began.current) step.current = nextStep(step.current, performance.now() - began.current)
    if (start === 0) return
    const t = setTimeout(() => {
      began.current = performance.now()
      setFrom(olderFrom(start, step.current))
      // The first step waits until the newest messages are on the screen.
    }, began.current ? 0 : 100)
    return () => clearTimeout(t)
  }, [start])

  // Older messages were added above. The browser keeps what is on screen in place, except at the very top. Every render
  // until the whole chat is there: a reply may be growing at the other end meanwhile.
  useLayoutEffect(() => {
    const el = scroller.current
    const before = last.current
    if (!el || before?.start === 0) return
    if (before && before.start !== start) {
      if (pinned.current) el.scrollTop = el.scrollHeight
      else if (el.scrollTop === 0) el.scrollTop = el.scrollHeight - before.height
    }
    last.current = { start, height: el.scrollHeight }
  })

  return (
    <div className="mx-auto max-w-3xl space-y-6 px-6 py-6">
      {messages.slice(start).map((m, i) => (
        <MessageItem
          key={m.id}
          message={m}
          isLast={start + i === messages.length - 1}
          streaming={m.id === streamingId}
          promptProgress={m.id === streamingId ? promptProgress : null}
        />
      ))}
    </div>
  )
}
