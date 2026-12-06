import { Loader2 } from 'lucide-react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { Toaster } from 'sonner'
import { arrangeHome, homeOrder, neighbors } from '@shared/arrange'
import { enterAction } from '@shared/search'
import { invoke } from './lib/api'
import { InstallDialog } from './components/InstallDialog'
import { RequirementGuide } from './components/RequirementGuide'
import { SelfUpdateDialog } from './components/SelfUpdateDialog'
import { ThemeChooser } from './components/ThemeChooser'
import { SettingsDialog } from './components/SettingsDialog'
import { TopBar } from './components/TopBar'
import { AppPage } from './pages/AppPage'
import { HomePage } from './pages/HomePage'
import { act, useApps } from './stores/apps'

/** True while a dialog or menu is open: its own keys (Esc closes it) come first. */
function overlayOpen(): boolean {
  return !!document.querySelector('[role="dialog"], [role="menu"]')
}

function typingIn(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))
}

export function App() {
  // One selector per field: the whole store changes with every batch of log lines.
  const apps = useApps((s) => s.apps)
  const loaded = useApps((s) => s.loaded)
  const selectedId = useApps((s) => s.selectedId)
  const select = useApps((s) => s.select)
  const setHomeFilter = useApps((s) => s.setHomeFilter)
  const init = useApps((s) => s.init)
  const theme = useApps((s) => s.theme)
  const needsTheme = useApps((s) => !!s.settings && !s.settings.theme)
  const [query, setQuery] = useState('')
  const [installId, setInstallId] = useState<string | null>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  /** Whether the search box has the keyboard focus, and which result Up / Down last moved to (by app id). */
  const [searchFocused, setSearchFocused] = useState(false)
  const [picked, setPicked] = useState<{ id: string; query: string } | null>(null)
  /** Set while a launch started by Enter has not returned yet, so a second Enter does nothing. */
  const launching = useRef(false)
  const scroller = useRef<HTMLDivElement>(null)
  const search = useRef<HTMLInputElement>(null)
  /** Where the home page was scrolled to when an app's page was opened, to come back to the same place. */
  const homeScroll = useRef(0)
  /** The search text, for the handlers that are bound once. */
  const queryNow = useRef(query)
  queryNow.current = query
  /** The app whose page was opened from the home page: its card gets the keyboard focus back afterwards. */
  const opened = useRef<string | null>(null)
  /** Set by Previous / Next, so the same arrow has the keyboard focus on the page it leads to. */
  const arrow = useRef<'previous' | 'next' | null>(null)

  useEffect(() => void init(), [init])

  const selected = apps.find((a) => a.app.id === selectedId) ?? null
  const installing = apps.find((a) => a.app.id === installId) ?? null

  const open = useCallback(
    (id: string): void => {
      if (!useApps.getState().selectedId) homeScroll.current = scroller.current?.scrollTop ?? 0
      opened.current = id
      arrow.current = null
      select(id)
    },
    [select]
  )
  const back = useCallback((): void => select(null), [select])
  const onQuery = useCallback(
    (q: string): void => {
      const starting = !queryNow.current.trim() && !!q.trim()
      setQuery(q)
      // Any change of the text forgets the result Up / Down moved to, also when the same text is typed again later.
      setPicked(null)
      if (!q.trim()) return
      // A new search looks through every app; a filter picked after that narrows its results and stays.
      if (starting) setHomeFilter('all')
      // The results change with every letter: show them from the top, on the home page.
      homeScroll.current = 0
      opened.current = null
      select(null)
      scroller.current?.scrollTo({ top: 0 })
    },
    [select, setHomeFilter]
  )

  // An app's page opens at its top; the home page comes back where it was left, with the keyboard focus on the
  // card that was opened. Before paint, so nothing jumps.
  // (Newer Chromium returns a promise from scrollTo; an effect must return nothing.)
  const showing = selected?.app.id ?? null
  useLayoutEffect(() => {
    const el = scroller.current
    if (!el) return
    el.scrollTo({ top: showing ? 0 : homeScroll.current })
    if (showing || !opened.current) return
    el.querySelector<HTMLElement>(`[data-app-id="${CSS.escape(opened.current)}"]`)?.focus({ preventScroll: true })
    opened.current = null
  }, [showing])

  // Previous / Next on an app's page follow the order of the home page.
  const installedOrder = useApps((s) => s.settings?.installedOrder)
  const order = useMemo(() => homeOrder(apps, installedOrder), [apps, installedOrder])

  // The home page's sections, worked out once here: the page draws them and the search box's keys walk through them.
  const homeFilter = useApps((s) => s.homeFilter)
  const sections = useMemo(() => arrangeHome(apps, homeFilter, query, installedOrder), [apps, homeFilter, query, installedOrder])
  const searching = !!query.trim()
  const results = useMemo(() => (searching ? sections.flatMap((s) => s.views) : []), [sections, searching])
  const resultsNow = useRef(results)
  resultsNow.current = results
  // The highlight: only while the search box has the focus, there is text, the home page shows and something matched.
  // A pick only counts for the search text it was made for: new text starts at the top result again.
  const pickedId = picked && picked.query === query ? picked.id : null
  const highlighted =
    searchFocused && searching && !selected && results.length ? (results.find((v) => v.app.id === pickedId) ?? results[0]) : null
  const highlightedId = highlighted?.app.id ?? null
  const highlightedJob = useApps((s) => (highlightedId ? s.jobs[highlightedId] : undefined))
  const enterHint = highlighted ? enterAction(highlighted, highlightedJob) : null

  const onSearchKey = (e: ReactKeyboardEvent<HTMLInputElement>): void => {
    if (!queryNow.current.trim() || useApps.getState().selectedId) return
    if (e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || e.nativeEvent.isComposing) return
    const list = resultsNow.current
    if (!list.length) return
    const at = Math.max(0, list.findIndex((v) => v.app.id === (pickedId ?? list[0].app.id)))
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const next = list[Math.max(0, Math.min(list.length - 1, at + (e.key === 'ArrowDown' ? 1 : -1)))]
      setPicked({ id: next.app.id, query: queryNow.current })
      scroller.current?.querySelector(`[data-app-id="${CSS.escape(next.app.id)}"]`)?.scrollIntoView({ block: 'nearest' })
    } else if (e.key === 'Enter' && !e.repeat) {
      e.preventDefault()
      // While a launch started by Enter has not returned, Enter does nothing at all.
      if (launching.current) return
      const view = list[at]
      const id = view.app.id
      if (enterAction(view, useApps.getState().jobs[id]) === 'open') return open(id)
      launching.current = true
      void act(() => invoke('apps:launch', id)).finally(() => {
        launching.current = false
      })
    }
  }
  const near = showing ? neighbors(order, showing) : null
  const neighbor = (which: 'previous' | 'next'): { name: string; go: () => void } | null => {
    const view = near && apps.find((a) => a.app.id === near[which])
    if (!view) return null
    return {
      name: view.app.name,
      go: () => {
        arrow.current = which
        // Going back from here leads to this app's card, not the one the browsing started from.
        opened.current = view.app.id
        select(view.app.id)
      }
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.defaultPrevented || overlayOpen()) return
      const key = e.key.toLowerCase()
      const focusSearch = (): void => {
        e.preventDefault()
        search.current?.focus()
        search.current?.select()
      }
      if ((e.ctrlKey && !e.altKey && (key === 'k' || key === 'f')) || (key === '/' && !e.ctrlKey && !e.altKey && !typingIn(e.target))) {
        focusSearch()
      } else if (
        !useApps.getState().selectedId &&
        !e.ctrlKey &&
        !e.altKey &&
        !e.metaKey &&
        !e.isComposing &&
        e.key.length === 1 &&
        /[\p{L}\p{N}]/u.test(e.key) &&
        !typingIn(e.target)
      ) {
        // Type anywhere on the home page: the cursor goes to the search box and the browser puts this character
        // into it (no preventDefault).
        const input = search.current
        if (input) {
          input.focus()
          input.setSelectionRange(input.value.length, input.value.length)
        }
      } else if (e.key === 'Escape') {
        // On an app's page: back to the list, search results included. On the list: clear the search, wherever
        // the cursor is; with nothing to clear, leave the search box.
        if (useApps.getState().selectedId) {
          e.preventDefault()
          back()
        } else if (queryNow.current) {
          setQuery('')
          setPicked(null)
        } else if (e.target === search.current) {
          search.current?.blur()
        }
      } else if (e.altKey && e.key === 'ArrowLeft' && useApps.getState().selectedId) {
        e.preventDefault()
        back()
      }
    }
    // The mouse's Back button (button 3) leaves an app's page.
    const onMouse = (e: MouseEvent): void => {
      if (e.button !== 3 || overlayOpen() || !useApps.getState().selectedId) return
      e.preventDefault()
      back()
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('mouseup', onMouse)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('mouseup', onMouse)
    }
  }, [back])

  return (
    <div className="flex h-full flex-col">
      <TopBar
        query={query}
        onQuery={onQuery}
        onHome={back}
        onSettings={() => setSettingsOpen(true)}
        searchRef={search}
        onSearchKeyDown={onSearchKey}
        onSearchFocus={() => setSearchFocused(true)}
        onSearchBlur={() => setSearchFocused(false)}
      />
      <div className="sr-only" aria-live="polite">
        {highlighted && enterHint ? (enterHint === 'launch' ? `Enter launches ${highlighted.app.name}` : `Enter opens the page of ${highlighted.app.name}`) : ''}
      </div>
      <div ref={scroller} data-scroller className="min-h-0 flex-1 overflow-y-auto [scrollbar-gutter:stable]">
        {!loaded ? (
          <div className="flex h-full items-center justify-center text-faint">
            <Loader2 className="size-6 animate-spin" />
          </div>
        ) : selected ? (
          <AppPage
            // A new page per app: its dialogs, switches in progress and reading position don't carry over.
            key={selected.app.id}
            view={selected}
            onBack={back}
            onInstall={() => setInstallId(selected.app.id)}
            previous={neighbor('previous')}
            next={neighbor('next')}
            focusArrow={arrow.current}
          />
        ) : (
          <HomePage
            apps={apps}
            sections={sections}
            query={query}
            onQuery={onQuery}
            onOpen={open}
            onInstall={setInstallId}
            highlightId={highlightedId}
            enterHint={enterHint}
          />
        )}
      </div>

      <InstallDialog view={installing} onClose={() => setInstallId(null)} />
      {settingsOpen && <SettingsDialog onClose={() => setSettingsOpen(false)} />}
      <RequirementGuide />
      <SelfUpdateDialog />
      {needsTheme && <ThemeChooser />}
      <Toaster
        theme={theme}
        position="bottom-right"
        toastOptions={{ style: { background: 'var(--panel)', border: '1px solid var(--border)', color: 'var(--text)' } }}
      />
    </div>
  )
}
