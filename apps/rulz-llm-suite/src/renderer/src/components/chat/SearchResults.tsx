import { useEffect, useId, useMemo } from 'react'
import { type SearchField, searchPattern } from '@shared/chatSearch'
import { useChat } from '../../stores/chat'
import { useFind } from '../../stores/find'

/** Said when a match is not in the text that is always in sight. */
const FIELD_LABEL: Record<SearchField, string | null> = { content: null, thinking: 'Thinking', tool: 'Tool', attachment: 'File' }

/** Messages of the saved chats that contain what is typed in the search box, under the chats whose title does. */
export function SearchResults({ query }: { query: string }) {
  const found = useFind((s) => s.found)
  const searching = useFind((s) => s.searching)
  const error = useFind((s) => s.searchError)
  const summaries = useChat((s) => s.summaries)
  const id = useId()
  const { searchChats, openHit } = useFind.getState()

  useEffect(() => searchChats(query), [searchChats, query])
  useEffect(() => () => searchChats(''), [searchChats])

  // A chat deleted since the search is gone here too, and a renamed one shows its new title.
  const titles = useMemo(() => new Map(summaries.map((s) => [s.id, s.title])), [summaries])
  if (!searchPattern(query)) return null
  const chats = found?.result.results.filter((c) => titles.has(c.chatId)) ?? []
  const { truncated = false, unreadable = 0 } = found?.result ?? {}
  const note = error ? `Could not search the messages: ${error}` : searching && !chats.length ? 'Searching messages…' : !chats.length ? 'No matching messages' : ''
  return (
    <section aria-label="In messages">
      {/* A small group heading of the search results: the design guide keeps these in capitals. */}
      <div className="px-2 pb-1 text-[11px] font-medium tracking-wide text-faint uppercase">In messages</div>
      <div role="status" className={note ? 'px-2 py-1 text-xs text-faint' : undefined}>
        {note}
      </div>
      <div className="space-y-2">
        {found &&
          chats.map((c) => (
            <div key={c.chatId} role="group" aria-labelledby={`${id}${c.chatId}`}>
              <div id={`${id}${c.chatId}`} className="truncate px-2 text-xs font-medium text-muted">{titles.get(c.chatId)}</div>
              {c.hits.map((h) => (
                <button
                  key={`${h.messageId} ${h.field} ${h.block ?? ''}`}
                  className="block w-full rounded-md px-2 py-1 text-left text-xs text-text/85 hover:bg-hover/60"
                  onClick={() => void openHit(c.chatId, h, found.query)}
                >
                  <span className="line-clamp-2 break-words">
                    {FIELD_LABEL[h.field] && <span className="mr-1 rounded bg-panel-2 px-1 text-[11px] text-muted">{FIELD_LABEL[h.field]}</span>}
                    {h.before}
                    <mark className="rounded-sm bg-accent-soft font-medium text-accent-text">{h.match}</mark>
                    {h.after}
                  </span>
                </button>
              ))}
              {c.total > c.hits.length && <div className="px-2 text-[11px] text-faint">{(c.total - c.hits.length).toLocaleString()} more in this chat</div>}
            </div>
          ))}
      </div>
      {truncated && <div className="px-2 pt-2 text-[11px] text-faint">Only the newest {chats.length} chats with a match are listed.</div>}
      {unreadable > 0 && (
        <div className="px-2 pt-2 text-[11px] text-faint">
          {unreadable} {unreadable === 1 ? 'chat' : 'chats'} could not be read.
        </div>
      )}
    </section>
  )
}
