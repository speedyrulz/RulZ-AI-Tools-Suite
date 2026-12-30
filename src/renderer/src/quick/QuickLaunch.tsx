import { Search } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { moveHighlight, quickResults } from '@shared/quickLaunch'
import { enterAction } from '@shared/search'
import type { AppView } from '@shared/types'
import { invoke, on } from '../lib/api'
import { cn } from '../lib/format'
import { applyThemeClass } from '../lib/theme'

// The quick-launch box: the global shortcut's search box. Its own small page in its own window (main/quickBox.ts): it
// needs only the app list, never the main window's start-up calls (no update check, no jump-list refusals).

export function QuickLaunch() {
  const [views, setViews] = useState<AppView[]>([])
  const [order, setOrder] = useState<string[] | undefined>(undefined)
  const [query, setQuery] = useState('')
  const [at, setAt] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  const box = useRef<HTMLDivElement>(null)
  /** Set while a start or open is on its way, so a second Enter does nothing. */
  const busy = useRef(false)
  /**
   * Where the pointer last was. The box opens under the pointer, and the list changing under a pointer that has not
   * moved still sends mousemove: only a real move may take the highlight off the top row, or Enter would start the
   * app under the pointer instead of the top result.
   */
  const pointer = useRef<{ x: number; y: number } | null>(null)

  useEffect(() => {
    // The window is transparent around the box.
    document.documentElement.style.background = 'transparent'
    document.body.style.background = 'transparent'
    const loadOrder = (): void => void invoke('settings:get').then((s) => setOrder(s.installedOrder), () => undefined)
    const offApps = on('apps:changed', setViews)
    // Each time it is shown: an empty search, the top row, the cursor in the field, the theme of now.
    const offShown = on('quick:shown', ({ theme }) => {
      applyThemeClass(theme)
      setQuery('')
      setAt(0)
      busy.current = false
      pointer.current = null
      loadOrder()
      input.current?.focus()
    })
    // Emptied as it is hidden, so the next show starts at the right height instead of flashing the last search.
    const onHidden = (): void => {
      if (document.visibilityState !== 'hidden') return
      setQuery('')
      setAt(0)
    }
    document.addEventListener('visibilitychange', onHidden)
    void invoke('apps:list').then(setViews, () => undefined)
    loadOrder()
    return () => {
      offApps()
      offShown()
      document.removeEventListener('visibilitychange', onHidden)
    }
  }, [])

  const results = useMemo(() => quickResults(views, query, order), [views, query, order])
  const highlight = results.length ? Math.min(at, results.length - 1) : -1

  // The window follows the box's height.
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    const report = (): void => void invoke('quick:resize', Math.ceil(el.getBoundingClientRect().height)).catch(() => undefined)
    report()
    const observer = new ResizeObserver(report)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const run = (view: AppView): void => {
    if (busy.current) return
    busy.current = true
    const channel = enterAction(view) === 'launch' ? 'quick:launch' : 'quick:open'
    void invoke(channel, view.app.id)
      .catch(() => undefined)
      .finally(() => {
        busy.current = false
      })
  }

  const onKey = (e: KeyboardEvent<HTMLInputElement>): void => {
    if (e.nativeEvent.isComposing) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      setAt(moveHighlight(Math.max(0, highlight), results.length, e.key === 'ArrowDown' ? 1 : -1))
    } else if (e.key === 'Enter' && !e.repeat) {
      e.preventDefault()
      const view = results[highlight]
      if (view) run(view)
    } else if (e.key === 'Escape') {
      e.preventDefault()
      void invoke('quick:hide').catch(() => undefined)
    }
  }

  const searching = !!query.trim()

  return (
    <div className="p-6">
      <div ref={box} className="overflow-hidden rounded-xl border border-border bg-panel shadow-[0_30px_80px_-20px_var(--shadow)]">
        <div className="relative p-2">
          <Search className="pointer-events-none absolute top-1/2 left-5 size-[18px] -translate-y-1/2 text-faint" />
          <input
            ref={input}
            autoFocus
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setAt(0)
            }}
            onKeyDown={onKey}
            placeholder="Search apps"
            aria-label="Search apps"
            role="combobox"
            aria-expanded={results.length > 0}
            aria-autocomplete="list"
            aria-controls="quick-results"
            aria-activedescendant={highlight >= 0 ? `quick-${results[highlight].app.id}` : undefined}
            spellCheck={false}
            className="h-11 w-full rounded-lg border border-border bg-panel-2 pr-3 pl-10 text-[15px] outline-none placeholder:text-faint focus:border-accent"
          />
        </div>
        {results.length > 0 && (
          <div id="quick-results" role="listbox" aria-label="Apps" className="border-t border-border p-2">
            {results.map((view, i) => (
              <div
                key={view.app.id}
                id={`quick-${view.app.id}`}
                role="option"
                aria-selected={i === highlight}
                // The cursor stays in the field: a click acts at once, as Enter on the row would.
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => run(view)}
                onMouseMove={(e) => {
                  const last = pointer.current
                  pointer.current = { x: e.screenX, y: e.screenY }
                  if (!last || (last.x === e.screenX && last.y === e.screenY)) return
                  if (i !== highlight) setAt(i)
                }}
                className={cn('flex h-[60px] cursor-pointer items-center gap-4 rounded-xl px-3.5', i === highlight ? 'search-ring bg-panel-2' : 'hover:bg-panel-2')}
              >
                <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
                <div className="min-w-0 flex-1">
                  <div className="truncate font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">{view.app.name}</div>
                  <div className="mt-0.5 truncate text-[13px] text-muted">{view.app.tagline}</div>
                </div>
              </div>
            ))}
          </div>
        )}
        {searching && results.length === 0 && <div className="border-t border-border px-4 py-3 text-[13px] text-faint">No apps match your search.</div>}
      </div>
    </div>
  )
}
