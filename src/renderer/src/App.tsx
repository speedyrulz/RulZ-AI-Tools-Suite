import { Loader2 } from 'lucide-react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { toast, Toaster } from 'sonner'
import { arrangeHome, cleanSort, homeOrder, neighbors, type HomeSort } from '@shared/arrange'
import type { OpenAppRequest } from '@shared/launchRequest'
import { enterAction } from '@shared/search'
import { holdRecent } from '@shared/usage'
import { invoke, on } from './lib/api'
import { InstallDialog } from './components/InstallDialog'
import { RequirementGuide } from './components/RequirementGuide'
import { SelfUpdateDialog } from './components/SelfUpdateDialog'
import { ThemeChooser } from './components/ThemeChooser'
import { GpuPanel } from './components/GpuPanel'
import { JobNewsPanel, useJobNews } from './components/JobNewsPanel'
import { SettingsDialog } from './components/SettingsDialog'
import { TopBar } from './components/TopBar'
import { UpdateAllDialog } from './components/UpdateAllDialog'
import { AppPage } from './pages/AppPage'
import { HomePage } from './pages/HomePage'
import { MaintenancePage } from './pages/MaintenancePage'
import { RentalsPage } from './pages/RentalsPage'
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
  const [gpuOpen, setGpuOpen] = useState(false)
  /** The list of finished jobs (the top bar's bell) is open. */
  const [newsOpen, setNewsOpen] = useState(false)
  /** The Maintenance page is showing (reached from the top bar; Back and Esc return to the home page). */
  const [maintenanceOpen, setMaintenanceOpen] = useState(false)
  const maintenanceNow = useRef(false)
  maintenanceNow.current = maintenanceOpen
  /** The Rentals page is showing (reached from the top bar; Back and Esc return to the home page). */
  const [rentalsOpen, setRentalsOpen] = useState(false)
  const rentalsNow = useRef(false)
  rentalsNow.current = rentalsOpen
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
  /** That page was opened from a step of the Start here panel: the step gets the focus back, not the card far below. */
  const openedFromStep = useRef(false)
  /** Set by Previous / Next, so the same arrow has the keyboard focus on the page it leads to. */
  const arrow = useRef<'previous' | 'next' | null>(null)

  useEffect(() => void init(), [init])

  // The news list of finished jobs: read once, and a notification about several jobs opens it. Listening first; a click
  // that came before this page had loaded is asked for once (and the flag is cleared by asking).
  const initNews = useJobNews((s) => s.init)
  useEffect(() => {
    initNews()
    const show = (): void => {
      setSettingsOpen(false)
      setGpuOpen(false)
      setInstallId(null)
      useApps.setState({ updateAllPlan: null })
      setNewsOpen(true)
    }
    const off = on('jobnews:openPanel', () => {
      void invoke('jobnews:takeOpenPanel').catch(() => undefined)
      show()
    })
    void invoke('jobnews:takeOpenPanel').then((wanted) => wanted && show(), () => undefined)
    return off
  }, [initNews])

  const selected = apps.find((a) => a.app.id === selectedId) ?? null
  const installing = apps.find((a) => a.app.id === installId) ?? null

  // Other windows cover the launcher, or none does any more: the main process looks for running programs only while somebody
  // can see them. (Windows tells the page; the main process has no way to ask.)
  useEffect(() => {
    const tell = (): void => void invoke('window:covered', document.visibilityState === 'hidden').catch(() => undefined)
    tell()
    document.addEventListener('visibilitychange', tell)
    return () => document.removeEventListener('visibilitychange', tell)
  }, [])

  /** Remembers where the home page is scrolled to, when the home page is what is showing. */
  const rememberHomeScroll = useCallback((): void => {
    if (!useApps.getState().selectedId && !maintenanceNow.current && !rentalsNow.current) homeScroll.current = scroller.current?.scrollTop ?? 0
  }, [])

  const open = useCallback(
    (id: string, fromStep = false): void => {
      rememberHomeScroll()
      opened.current = id
      openedFromStep.current = fromStep
      arrow.current = null
      setMaintenanceOpen(false)
      setRentalsOpen(false)
      select(id)
    },
    [select, rememberHomeScroll]
  )
  const back = useCallback((): void => {
    setMaintenanceOpen(false)
    setRentalsOpen(false)
    select(null)
  }, [select])
  const openMaintenance = useCallback((): void => {
    rememberHomeScroll()
    opened.current = null
    openedFromStep.current = false
    select(null)
    setRentalsOpen(false)
    setMaintenanceOpen(true)
  }, [select, rememberHomeScroll])
  const openRentals = useCallback((): void => {
    rememberHomeScroll()
    opened.current = null
    openedFromStep.current = false
    select(null)
    setMaintenanceOpen(false)
    setRentalsOpen(true)
  }, [select, rememberHomeScroll])

  // A click on a rentals notification: the same as the Rentals button, with the dialogs and panels closed so the page is
  // seen. Listening first; a click from before this page had loaded is asked for once.
  useEffect(() => {
    const show = (): void => {
      setSettingsOpen(false)
      setGpuOpen(false)
      setInstallId(null)
      setNewsOpen(false)
      useApps.setState({ updateAllPlan: null })
      openRentals()
    }
    const off = on('rentals:open', () => {
      void invoke('rentals:takeOpen').catch(() => undefined)
      show()
    })
    void invoke('rentals:takeOpen').then((wanted) => wanted && show(), () => undefined)
    return off
  }, [openRentals])

  // A start from the taskbar's jump list that the launcher refused: that app's page, with the same toast as a failed
  // Launch button. Those refused before this page loaded are pulled once (a toast each, the last one's page); later
  // ones are sent. Listening first, so none falls between the two. The open dialogs and panels close, so the page
  // and the toast are seen.
  useEffect(() => {
    if (!loaded) return
    const show = (list: OpenAppRequest[]): void => {
      const last = list.at(-1)
      if (!last) return
      setSettingsOpen(false)
      setInstallId(null)
      setNewsOpen(false)
      setGpuOpen(false)
      useApps.setState({ updateAllPlan: null })
      open(last.appId)
      // An empty message only opens the page (the quick-launch box sends one for an app that needs its page).
      for (const r of list) if (r.message) toast.error(r.message)
    }
    const off = on('launcher:openApp', (r) => show([r]))
    void invoke('startup:pending').then(show, () => undefined)
    return off
  }, [loaded, open])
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
      openedFromStep.current = false
      setMaintenanceOpen(false)
      setRentalsOpen(false)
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
    el.scrollTo({ top: showing || maintenanceOpen || rentalsOpen ? 0 : homeScroll.current })
    if (showing || maintenanceOpen || rentalsOpen || !opened.current) return
    // A step of the Start here panel first (the panel may be gone by now: then the card).
    const id = CSS.escape(opened.current)
    const target =
      (openedFromStep.current ? el.querySelector<HTMLElement>(`[data-start-step="${id}"]`) : null) ??
      el.querySelector<HTMLElement>(`[data-app-id="${id}"]`)
    target?.focus({ preventScroll: true })
    opened.current = null
    openedFromStep.current = false
  }, [showing, maintenanceOpen, rentalsOpen])
  // The button that was pressed (a card, All apps) went with its page and took the keyboard focus along: the page that
  // came has it then, so that Page Down scrolls it and Tab starts in it, not at the top bar.
  useLayoutEffect(() => {
    if (document.activeElement === document.body) scroller.current?.focus({ preventScroll: true })
  }, [loaded, showing, maintenanceOpen, rentalsOpen])

  // The recent order is held still: a launch sends the app list again with a new time, and if the tiles followed it at
  // once, the app just started would jump to first place between the two clicks of a double-click and the second click
  // would start another app. It is refreshed only when the list is redrawn anyway, or when nobody is about to click in
  // it (see the effects below).
  const appsNow = useRef(apps)
  appsNow.current = apps
  const [recentHeld, setRecentHeld] = useState<string[]>([])
  const refreshRecent = useCallback((): void => setRecentHeld((held) => holdRecent(held, appsNow.current)), [])

  // Previous / Next on an app's page follow the order of the home page.
  const installedOrder = useApps((s) => s.settings?.installedOrder)
  const installedSort = useApps((s) => cleanSort(s.settings?.installedSort))
  const sort = useMemo<HomeSort>(() => ({ by: installedSort, recent: recentHeld }), [installedSort, recentHeld])
  const order = useMemo(() => homeOrder(apps, installedOrder, sort), [apps, installedOrder, sort])

  // The home page's sections, worked out once here: the page draws them and the search box's keys walk through them.
  const homeFilter = useApps((s) => s.homeFilter)
  const sections = useMemo(() => arrangeHome(apps, homeFilter, query, installedOrder, sort), [apps, homeFilter, query, installedOrder, sort])
  const searching = !!query.trim()

  // The moments the held order catches up: the list loads, the home page comes back after an app's page, the sort is
  // picked, the filter chip changes, a search starts or is cleared (the list is redrawn then anyway) and the Settings
  // dialog closes (the launch history may have been cleared).
  // Before paint, so the page that comes back is not drawn in the old order first.
  useLayoutEffect(() => {
    if (loaded && !showing && !settingsOpen) refreshRecent()
  }, [loaded, showing, settingsOpen, installedSort, homeFilter, searching, refreshRecent])
  // Or the window has been away for a second and still is: a launched app that grabs the focus between two clicks
  // must not re-sort the list before the second click.
  useEffect(() => {
    let timer: number | undefined
    const onBlur = (): void => {
      window.clearTimeout(timer)
      timer = window.setTimeout(() => {
        if (!document.hasFocus()) refreshRecent()
      }, 1000)
    }
    const onFocus = (): void => window.clearTimeout(timer)
    window.addEventListener('blur', onBlur)
    window.addEventListener('focus', onFocus)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('blur', onBlur)
      window.removeEventListener('focus', onFocus)
    }
  }, [refreshRecent])
  const results = useMemo(() => (searching ? sections.flatMap((s) => s.views) : []), [sections, searching])
  const resultsNow = useRef(results)
  resultsNow.current = results
  // The highlight: only while the search box has the focus, there is text, the home page shows and something matched.
  // A pick only counts for the search text it was made for: new text starts at the top result again.
  const pickedId = picked && picked.query === query ? picked.id : null
  const highlighted =
    searchFocused && searching && !selected && !maintenanceOpen && !rentalsOpen && results.length ? (results.find((v) => v.app.id === pickedId) ?? results[0]) : null
  const highlightedId = highlighted?.app.id ?? null
  const highlightedJob = useApps((s) => (highlightedId ? s.jobs[highlightedId] : undefined))
  const enterHint = highlighted ? enterAction(highlighted, highlightedJob) : null

  const onSearchKey = (e: ReactKeyboardEvent<HTMLInputElement>): void => {
    if (!queryNow.current.trim() || useApps.getState().selectedId || maintenanceNow.current || rentalsNow.current) return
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
        openedFromStep.current = false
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
        !maintenanceNow.current &&
        !rentalsNow.current &&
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
      } else if (e.key === 'Escape' && !e.isComposing) {
        // On an app's page: back to the list, search results included. On the list: clear the search, wherever
        // the cursor is; with nothing to clear, leave the search box.
        if (useApps.getState().selectedId || maintenanceNow.current || rentalsNow.current) {
          e.preventDefault()
          back()
        } else if (queryNow.current) {
          setQuery('')
          setPicked(null)
        } else if (e.target === search.current) {
          search.current?.blur()
        }
      } else if (e.altKey && e.key === 'ArrowLeft' && (useApps.getState().selectedId || maintenanceNow.current || rentalsNow.current)) {
        e.preventDefault()
        back()
      }
    }
    // The mouse's Back button (button 3) leaves an app's page.
    const onMouse = (e: MouseEvent): void => {
      if (e.button !== 3 || overlayOpen() || !(useApps.getState().selectedId || maintenanceNow.current || rentalsNow.current)) return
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
        onGpu={() => setGpuOpen(true)}
        onMaintenance={openMaintenance}
        onRentals={openRentals}
        onNews={() => setNewsOpen(true)}
        searchRef={search}
        onSearchKeyDown={onSearchKey}
        onSearchFocus={() => setSearchFocused(true)}
        onSearchBlur={() => setSearchFocused(false)}
      />
      <div className="sr-only" aria-live="polite">
        {highlighted && enterHint ? (enterHint === 'launch' ? `Enter launches ${highlighted.app.name}` : `Enter opens the page of ${highlighted.app.name}`) : ''}
      </div>
      <main ref={scroller} data-scroller tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto outline-none [scrollbar-gutter:stable]">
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
            onOpenApp={open}
            previous={neighbor('previous')}
            next={neighbor('next')}
            focusArrow={arrow.current}
          />
        ) : maintenanceOpen ? (
          <MaintenancePage onBack={back} onOpenApp={open} />
        ) : rentalsOpen ? (
          <RentalsPage onBack={back} onOpenSettings={() => setSettingsOpen(true)} />
        ) : (
          <HomePage
            apps={apps}
            sections={sections}
            query={query}
            onQuery={onQuery}
            onOpen={open}
            onOpenStep={(id) => open(id, true)}
            onInstall={setInstallId}
            highlightId={highlightedId}
            enterHint={enterHint}
          />
        )}
      </main>

      <InstallDialog
        view={installing}
        onClose={() => setInstallId(null)}
        onOpenApp={(id) => {
          setInstallId(null)
          open(id)
        }}
      />
      {settingsOpen && <SettingsDialog onClose={() => setSettingsOpen(false)} />}
      {gpuOpen && <GpuPanel onClose={() => setGpuOpen(false)} />}
      {newsOpen && (
        <JobNewsPanel
          onClose={() => setNewsOpen(false)}
          onOpenRentals={() => {
            setNewsOpen(false)
            openRentals()
          }}
          onOpenApp={(id) => {
            setNewsOpen(false)
            open(id)
          }}
        />
      )}
      <RequirementGuide />
      <SelfUpdateDialog />
      <UpdateAllDialog />
      {needsTheme && <ThemeChooser />}
      <Toaster
        theme={theme}
        position="bottom-right"
        toastOptions={{ style: { background: 'var(--panel)', border: '1px solid var(--border)', color: 'var(--text)' } }}
      />
    </div>
  )
}
