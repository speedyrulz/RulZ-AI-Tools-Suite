import { ChevronDown, ChevronUp, X } from 'lucide-react'
import { useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, type RefObject } from 'react'
import { samePlace, SEARCH_MAX_CHARS, searchPattern } from '@shared/chatSearch'
import type { ChatMessage } from '@shared/types'
import { FindHighlighter, makeBarRoom } from '../../lib/highlight'
import { matchingPlaces, useFind } from '../../stores/find'
import { IconButton, Input } from '../ui'

/** Ctrl+F in the open chat. Its own bar and not the browser's search, which misses folded blocks and messages not drawn yet. */
export function FindBar({ messages, scroller, onClose }: { messages: ChatMessage[]; scroller: RefObject<HTMLDivElement | null>; onClose: () => void }) {
  const open = useFind((s) => s.open)
  const query = useFind((s) => s.query)
  const active = useFind((s) => s.active)
  const { openBar, closeBar, setQuery, step } = useFind.getState()
  const input = useRef<HTMLInputElement>(null)
  const highlighter = useRef<FindHighlighter | null>(null)
  // Typing comes first: a long chat is searched right after.
  const words = useDeferredValue(query)
  const places = useMemo(() => (open ? matchingPlaces(messages, words) : []), [open, messages, words])
  const at = places.findIndex((p) => samePlace(p, active))

  // Only while a chat is on screen, so the Writing editor keeps its own Ctrl+F.
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (!e.ctrlKey || e.altKey || e.shiftKey || e.key.toLowerCase() !== 'f' || e.defaultPrevented) return
      if (document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"]')) return
      e.preventDefault()
      openBar()
      // The input is there once React has drawn the bar.
      requestAnimationFrame(() => {
        input.current?.focus()
        input.current?.select()
      })
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [openBar])

  useLayoutEffect(() => (open && scroller.current ? makeBarRoom(scroller.current) : undefined), [open, scroller])
  useEffect(() => {
    if (!open || !scroller.current) return
    const h = new FindHighlighter(scroller.current)
    highlighter.current = h
    return () => {
      highlighter.current = null
      h.dispose()
    }
  }, [open, scroller])
  useEffect(() => highlighter.current?.setQuery(words), [open, words])
  useEffect(() => highlighter.current?.setActive(active), [open, active])

  if (!open) return null
  const close = (): void => {
    closeBar()
    onClose()
  }
  const count = !searchPattern(words) ? '' : !places.length ? 'No matches' : at < 0 ? `${places.length} ${places.length === 1 ? 'match' : 'matches'}` : `${at + 1} of ${places.length}`
  return (
    // Over the messages and not above them, so opening it moves nothing.
    <div className="relative z-10 h-0">
      <div
        role="search"
        aria-label="Find in this chat"
        className="absolute top-2 right-4 flex items-center gap-1 rounded-lg border border-border bg-panel p-1.5 shadow-lg"
        onKeyDown={(e) => {
          if (e.key !== 'Escape') return
          // Handled here: Esc closes the bar, it doesn't stop a reply.
          e.preventDefault()
          e.stopPropagation()
          close()
        }}
      >
        <Input
          ref={input}
          className="h-8 w-56"
          placeholder="Find in this chat"
          aria-label="Find in this chat"
          maxLength={SEARCH_MAX_CHARS}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== 'Enter' || e.nativeEvent.isComposing) return
            e.preventDefault()
            step(e.shiftKey ? -1 : 1)
          }}
        />
        <span role="status" className="min-w-20 px-1.5 text-center text-xs text-muted tabular-nums">
          {count}
        </span>
        <IconButton className="size-8" label="Next match, older (Enter)" disabled={!places.length} onClick={() => step(1)}>
          <ChevronUp size={15} />
        </IconButton>
        <IconButton className="size-8" label="Previous match, newer (Shift+Enter)" disabled={!places.length} onClick={() => step(-1)}>
          <ChevronDown size={15} />
        </IconButton>
        <IconButton className="size-8" label="Close (Esc)" onClick={close}>
          <X size={15} />
        </IconButton>
      </div>
    </div>
  )
}
