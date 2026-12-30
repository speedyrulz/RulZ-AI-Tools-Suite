// The window: Explorer's layout in the RulZ look. State and file work live in store.ts; this file lays the parts out
// and passes keys and mouse buttons on to the store.
import { useEffect, useMemo, useSyncExternalStore } from 'react'
import { ArrowLeft, RefreshCw, TriangleAlert } from 'lucide-react'
import { contextItems, Rail, Sidebar, StatusBar, Toolbar } from './Chrome'
import { QuestionDialog, SettingsDialog, Toasts } from './Dialogs'
import { FileList, ListNote } from './FileList'
import { baseName, samePath } from './breadcrumbs'
import { useDrop } from './drop'
import { shouldIgnoreKey } from './keys'
import type { FileManagerStore } from './store'
import { viewOf } from '@shared/types'
import type { ThumbLoader } from './thumbs'
import { Menu } from './ui/Menu'

const zoomOf = (z: number): number => z / 100

/** The list, or while a message covers it, the message's first button. */
const listOrError = (error: unknown): HTMLElement | null => (error ? document.querySelector<HTMLElement>('.fm-error [data-autofocus]') : document.getElementById('fm-list'))

export function App(props: { store: FileManagerStore; thumbs: ThumbLoader }): React.JSX.Element {
  const { store, thumbs } = props
  const s = useSyncExternalStore(store.subscribe, store.getState)
  const { settings } = s

  // theme and page size
  useEffect(() => {
    const root = document.documentElement
    root.dataset.theme = settings.theme
    root.style.setProperty('--fm-zoom', String(zoomOf(settings.zoom)))
  }, [settings.theme, settings.zoom])

  const view = viewOf(settings, s.folder)
  const ctx = useMemo(
    () => store.actionContext(),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [store, s.sel, s.rows, s.history, s.folder, s.parent, s.search, s.git, s.pulling, s.places, s.drives, settings.pinned, view, settings.sortKey, settings.sortDescending]
  )

  const selectedBytes = useMemo(() => {
    const items = ctx.selection
    if (items.length === 0 || items.some((e) => e.isFolder)) return null
    let sum = 0
    for (const e of items) sum += e.size ?? 0
    return sum
  }, [ctx])

  // keys
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.defaultPrevented) return
      const st = store.getState()
      if (shouldIgnoreKey(e.target as HTMLElement | null, e.key, { dialogOpen: st.dialog !== null || st.settingsOpen, menuOpen: st.menu !== null })) return
      if (e.key === 'Escape') {
        if (store.handleEscape()) e.preventDefault()
        return
      }
      if (store.handleKey(e)) e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [store])

  useDrop(store)

  // the mouse's back and forward buttons
  useEffect(() => {
    const onMouse = (e: MouseEvent): void => {
      if (e.button !== 3 && e.button !== 4) return
      e.preventDefault()
      if (store.getState().dialog || store.getState().settingsOpen) return
      if (e.button === 3) store.back()
      else store.forward()
    }
    window.addEventListener('mouseup', onMouse)
    return () => window.removeEventListener('mouseup', onMouse)
  }, [store])

  // free space of the drives changes while the window is away
  useEffect(() => {
    const onFocus = (): void => void store.refreshDrives(true)
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [store])

  // moves the focus when the store asks
  useEffect(() => {
    if (s.focusRequest.nonce === 0) return
    // a name field or a box that has just opened keeps the focus
    if (s.focusRequest.target === 'list' && (store.getState().renaming || store.getState().dialog || store.getState().settingsOpen)) return
    const el = s.focusRequest.target === 'list' ? listOrError(store.getState().error) : document.getElementById(s.focusRequest.target === 'search' ? 'fm-search' : 'fm-address-input')
    el?.focus({ preventScroll: true })
    if (s.focusRequest.target === 'search') (el as HTMLInputElement | null)?.select()
  }, [s.focusRequest, store])

  // What had the focus went away (with the old folder, a dismissed message, a finished job's Cancel): the keys go to
  // the list, or to the error's first button. The error also takes them from the list and its column headings, which it covers.
  useEffect(() => {
    const at = document.activeElement
    if (!s.ready || (at !== null && at !== document.body && !(s.error && at.closest('#fm-list')))) return
    listOrError(s.error)?.focus({ preventScroll: true })
  }, [s.ready, s.folder, s.error, view, s.toasts.length, s.progress === null])

  // the window title follows the folder
  useEffect(() => {
    document.title = s.folder ? `${baseName(s.folder)} - RulZ File Manager` : 'RulZ File Manager'
  }, [s.folder])

  if (!s.ready) return <div />

  const menuKind = s.menu?.kind
  const err = s.error
  return (
    <>
      <a className="rz-skip" href="#fm-main" onClick={(e) => { e.preventDefault(); document.getElementById('fm-main')?.focus() }}>Skip to the page</a>
      <Rail
        theme={settings.theme}
        onHelp={() => void window.files.openHelp()}
        onTheme={() => void store.setSettings({ theme: settings.theme === 'dark' ? 'light' : 'dark' })}
        onSettings={() => store.openSettings(true)}
      />
      <main className="fm-page" id="fm-main" tabIndex={-1}>
        <h1 className="fm-sr">{s.folder ? baseName(s.folder) : 'RulZ File Manager'}</h1>
        <Toolbar s={s} store={store} ctx={ctx} />
        <div className="fm-body">
          <Sidebar s={s} store={store} />
          <section className="fm-content" aria-label="Folder contents">
            {s.search && (
              <div className="fm-banner" role="status">
                Results for “{s.search.query}” in {baseName(s.search.folder)}
              </div>
            )}
            <div className={`fm-listarea${s.dropOn !== null && s.dropOn === s.folder ? ' is-drop' : ''}`}>
              {s.loading && <div className="fm-loading" role="status"><div className="rz-progress"><div className="rz-progress__fill rz-progress__fill--busy" /></div><span>Loading…</span></div>}
              <FileList s={s} store={store} thumbs={thumbs} />
              <ListNote s={s} />
              {err && (
                <div className="fm-error" role="alert">
                  <TriangleAlert className="rz-icon fm-error__icon" aria-hidden />
                  <h2 className="fm-error__title">We could not open that folder</h2>
                  <p className="fm-error__path">{err.path}</p>
                  <p className="fm-error__msg">{err.message}</p>
                  <div className="fm-error__actions">
                    <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => store.dismissError()}>
                      <ArrowLeft className="rz-icon" aria-hidden />
                      {!s.folder || (samePath(err.path, s.folder) && s.parent === null) ? 'Go to your home folder' : samePath(err.path, s.folder) ? 'Go to the folder above' : `Back to ${baseName(s.folder)}`}
                    </button>
                    <button type="button" className="rz-btn rz-btn--ghost" onClick={() => store.retryError()}>
                      <RefreshCw className="rz-icon" aria-hidden />
                      Try again
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>
        <StatusBar s={s} store={store} selectedBytes={selectedBytes} />
      </main>
      <div className="fm-sr" aria-live="polite" role="status">{s.announce}</div>
      <Toasts s={s} store={store} />
      {s.menu && menuKind && (
        <Menu
          items={contextItems(menuKind, ctx)}
          x={s.menu.x}
          y={s.menu.y}
          zoom={zoomOf(settings.zoom)}
          label={menuKind === 'item' ? 'Item' : 'Folder'}
          onClose={() => { store.closeMenu(); store.requestFocus('list') }}
        />
      )}
      <QuestionDialog s={s} store={store} />
      <SettingsDialog s={s} store={store} />
    </>
  )
}
