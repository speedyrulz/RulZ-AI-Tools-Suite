// The frame around the list: the rail, the two toolbar rows with the address bar and search, the folder sidebar and
// the status bar.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ChevronRight, CircleHelp, Disc, FileText, Film, Folder, FolderOpen, PinOff, SquareArrowOutUpRight, HardDrive, House, Image as ImageIcon, Monitor, Moon, Music, Network, Search, Settings as SettingsIcon, Sun, Download, X, Usb, ArrowUpDown } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { ICON_SIZES, ICON_STEP, viewOf, type Drive, type PlaceId } from '@shared/types'
import { actionsFor, isEnabled, keyText, type Action, type ActionContext, type Surface } from './actions'
import { baseName, breadcrumbs, samePath } from './breadcrumbs'
import { formatCount, formatPercent, formatSize } from './format'
import type { FileManagerStore, FMState } from './store'
import { Menu, type MenuItem } from './ui/Menu'
import markDark from './assets/mark.png'
import markLight from './assets/mark-light.png'

export function actionToItem(a: Action, c: ActionContext): MenuItem {
  return {
    id: a.id, label: a.label, icon: a.icon, keyText: keyText(a) || undefined, danger: a.danger, disabled: !isEnabled(a, c),
    note: a.note?.(c), checked: a.checked ? a.checked(c) : undefined, onSelect: () => a.run(c)
  }
}

/** Items for a menu surface, with a rule between the groups. */
export function menuItems(surface: Surface, c: ActionContext): MenuItem[] {
  const out: MenuItem[] = []
  let lastGroup: string | null = null
  for (const a of actionsFor(surface, c)) {
    const item = actionToItem(a, c)
    if (lastGroup !== null && a.group !== lastGroup) item.separatorBefore = true
    lastGroup = a.group
    out.push(item)
  }
  return out
}

const ITEM_ORDER = ['open', 'open-containing', '|', 'cut', 'copy', '|', 'rename', 'delete', '|', 'pin', 'unpin', 'git-pull', '|', 'copy-path', 'show-in-explorer']
const FOLDER_ORDER = ['new-folder', 'paste', '|', 'refresh', '@sort', '|', 'pin', 'unpin', 'git-pull', '|', 'show-in-explorer', 'copy-path']

/** The right-click menu: the actions that name this menu, in a fixed order; "@sort" is the Sort by submenu. */
export function contextItems(kind: 'item' | 'folder', c: ActionContext): MenuItem[] {
  const surface: Surface = kind === 'item' ? 'item-menu' : 'folder-menu'
  const have = new Map(actionsFor(surface, c).map((a) => [a.id, a]))
  const out: MenuItem[] = []
  let sep = false
  for (const id of kind === 'item' ? ITEM_ORDER : FOLDER_ORDER) {
    if (id === '|') {
      sep = out.length > 0
      continue
    }
    let item: MenuItem | null = null
    if (id === '@sort') item = { id: 'sort-by', label: 'Sort by', icon: ArrowUpDown, submenu: menuItems('sort', c) }
    else {
      const a = have.get(id)
      if (a) item = actionToItem(a, c)
    }
    if (!item) continue
    if (sep) item.separatorBefore = true
    sep = false
    out.push(item)
  }
  return out
}

// ---------- the rail ----------

export function Rail(props: { theme: 'dark' | 'light'; onHelp(): void; onTheme(): void; onSettings(): void }): React.JSX.Element {
  const { theme } = props
  return (
    <header className="fm-rail">
      <div className="rz-rail rz-rail--icons">
        <div className="rz-brand">
          <img src={theme === 'light' ? markLight : markDark} alt="RulZ File Manager" />
        </div>
        <div className="fm-grow" />
        <div className="rz-rail__foot">
          <button type="button" className="rz-iconbtn" data-tip="Help" aria-label="Help" onClick={props.onHelp}><CircleHelp className="rz-icon" aria-hidden /></button>
          <button type="button" className="rz-iconbtn" data-tip={theme === 'dark' ? 'Light theme' : 'Dark theme'} aria-label={theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} onClick={props.onTheme}>
            {theme === 'dark' ? <Sun className="rz-icon" aria-hidden /> : <Moon className="rz-icon" aria-hidden />}
          </button>
          <button type="button" className="rz-iconbtn" data-tip="Settings" aria-label="Settings" aria-haspopup="dialog" onClick={props.onSettings}><SettingsIcon className="rz-icon" aria-hidden /></button>
        </div>
      </div>
    </header>
  )
}

// ---------- toolbar ----------

function ActionButton(props: { a: Action; c: ActionContext; label?: boolean }): React.JSX.Element {
  const { a, c } = props
  const Icon = a.icon
  const enabled = isEnabled(a, c)
  const tip = keyText(a) ? `${a.label} (${keyText(a)})` : a.label
  return (
    <button
      type="button"
      className={`rz-btn rz-btn--ghost fm-tool${props.label ? ' fm-tool--label' : ''}${a.danger ? ' fm-tool--danger' : ''}`}
      aria-label={a.label}
      title={tip}
      disabled={!enabled}
      onClick={() => a.run(c)}
    >
      <Icon className="rz-icon" aria-hidden />
      {props.label && <span className="fm-tool__text">{a.short ?? a.label}</span>}
    </button>
  )
}

function SearchBox(props: { s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { s, store } = props
  const label = s.folder ? `Search ${baseName(s.folder)}` : 'Search'
  return (
    <div className="rz-search fm-search" role="search">
      <Search className="rz-icon" aria-hidden />
      <input
        id="fm-search"
        type="text"
        value={s.queryText}
        placeholder={label}
        aria-label={`${label} (Ctrl+F)`}
        disabled={s.folder === null}
        spellCheck={false}
        autoComplete="off"
        onChange={(e) => store.setQueryText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            store.submitSearch()
          } else if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            if (s.queryText !== '' || s.search) store.endSearch(true)
            else store.requestFocus('list')
          }
        }}
      />
      {s.queryText !== '' && (
        <button type="button" className="rz-iconbtn rz-iconbtn--sm fm-search__clear" aria-label="End the search" title="End the search (Esc)" onClick={() => store.endSearch(true)}>
          <X className="rz-icon" aria-hidden />
        </button>
      )}
    </div>
  )
}

/** The address as text. It starts with the folder's path, all of it selected, so that typing replaces it at once. */
function AddressField(props: { s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { s, store } = props
  const [text, setText] = useState(s.folder ?? '')

  const go = (): void => {
    const target = text.trim()
    store.setAddressEditing(false)
    if (target !== '' && !samePath(target, s.folder)) void store.navigate(target)
    else store.requestFocus('list')
  }

  return (
    <div className="fm-address is-editing">
      <input
        autoFocus
        onFocus={(e) => e.target.select()}
        id="fm-address-input"
        className="fm-address__input"
        value={text}
        spellCheck={false}
        aria-label="Address"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault()
            go()
          } else if (e.key === 'Escape') {
            e.preventDefault()
            e.stopPropagation()
            store.setAddressEditing(false)
            store.requestFocus('list')
          }
        }}
        onBlur={() => store.setAddressEditing(false)}
      />
    </div>
  )
}

function AddressBar(props: { s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { s, store } = props
  const strip = useRef<HTMLDivElement>(null)
  const crumbs = s.folder ? breadcrumbs(s.folder) : []
  // a path too long for the bar: a button lists the folders above, as those on the left are out of sight
  const [long, setLong] = useState(false)
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null)
  const more = useRef<HTMLButtonElement>(null)

  useLayoutEffect(() => {
    const el = strip.current
    if (!el) return
    const fit = (): void => {
      // the button takes room itself: without that the bar would flip between with and without it
      setLong(el.scrollWidth > el.clientWidth + (more.current?.offsetWidth || 0))
      el.scrollLeft = el.scrollWidth
    }
    fit()
    const seen = new ResizeObserver(fit)
    seen.observe(el)
    return () => seen.disconnect()
  }, [s.folder, s.addressEditing])
  // the strip got narrower by the button: its end stays in sight
  useEffect(() => {
    const el = strip.current
    if (el) el.scrollLeft = el.scrollWidth
  }, [long])

  if (s.addressEditing) return <AddressField s={s} store={store} />
  return (
    <nav className="fm-address" aria-label="Address" onMouseDown={(e) => { if (e.target === e.currentTarget || (e.target as HTMLElement).classList.contains('fm-address__strip') || (e.target as HTMLElement).classList.contains('fm-address__fill')) { e.preventDefault(); store.setAddressEditing(true) } }}>
      {long && crumbs.length > 1 && (
        <button type="button" ref={more} className="fm-crumb__btn fm-address__more" aria-label="Folders above" title="Folders above" aria-haspopup="menu" aria-expanded={menu !== null}
          onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); setMenu({ x: r.left, y: r.bottom + 4 }) }}>…</button>
      )}
      {menu && (
        <Menu
          items={crumbs.slice(0, -1).map((c) => ({ id: c.path, label: c.label, icon: Folder, onSelect: () => { void store.navigate(c.path); store.requestFocus('list') } }))}
          x={menu.x}
          y={menu.y}
          zoom={s.settings.zoom / 100}
          label="Folders above"
          onClose={() => { setMenu(null); more.current?.focus() }}
        />
      )}
      <div className="fm-address__strip" ref={strip}>
        {crumbs.map((c, i) => (
          <span className="fm-crumb" key={c.path}>
            {i > 0 && <ChevronRight className="rz-icon fm-crumb__sep" aria-hidden />}
            <button type="button" className="fm-crumb__btn" aria-current={i === crumbs.length - 1 ? 'location' : undefined} onClick={() => { void store.navigate(c.path); store.requestFocus('list') }} title={c.path}>
              {c.label}
            </button>
          </span>
        ))}
        <span className="fm-address__fill" />
      </div>
    </nav>
  )
}

export function Toolbar(props: { s: FMState; store: FileManagerStore; ctx: ActionContext }): React.JSX.Element {
  const { s, store, ctx } = props
  const [open, setOpen] = useState<null | { x: number; y: number }>(null)
  const sortBtn = useRef<HTMLButtonElement>(null)
  const nav = actionsFor('nav', ctx)
  const main = actionsFor('main', ctx)
  const view = actionsFor('view', ctx)
  const sortItems = menuItems('sort', ctx)
  const zoom = s.settings.zoom / 100
  return (
    <>
      <div className="fm-bar fm-bar--nav" role="toolbar" aria-label="Navigation">
        <div className="fm-bar__group">{nav.map((a) => <ActionButton key={a.id} a={a} c={ctx} />)}</div>
        <AddressBar s={s} store={store} />
        <SearchBox s={s} store={store} />
      </div>
      <div className="fm-bar fm-bar--main" role="toolbar" aria-label="Commands">
        <div className="fm-bar__group">
          {main.map((a) => <ActionButton key={a.id} a={a} c={ctx} label={a.id === 'new-folder'} />)}
        </div>
        <span className="fm-grow" />
        {viewOf(s.settings, s.folder) === 'icons' && (
          <label className="fm-size" title="Picture size">
            <ImageIcon className="rz-icon fm-size__s" aria-hidden />
            <input
              type="range"
              min={ICON_SIZES[0]}
              max={ICON_SIZES[ICON_SIZES.length - 1]}
              step={ICON_STEP}
              value={s.settings.iconSize}
              aria-label="Picture size"
              aria-valuetext={`${s.settings.iconSize} pixels`}
              onChange={(e) => void store.setSettings({ iconSize: Number(e.target.value) })}
            />
            <ImageIcon className="rz-icon" aria-hidden />
          </label>
        )}
        <button
          type="button"
          ref={sortBtn}
          className="rz-btn rz-btn--ghost fm-tool fm-tool--label"
          aria-haspopup="menu"
          aria-label="Sort by"
          title="Sort by"
          aria-expanded={open !== null}
          onClick={() => {
            const r = sortBtn.current?.getBoundingClientRect()
            setOpen(r ? { x: r.left, y: r.bottom + 4 } : { x: 0, y: 0 })
          }}
        >
          <ArrowUpDown className="rz-icon" aria-hidden />
          <span className="fm-tool__text">Sort</span>
        </button>
        <div className="rz-seg fm-seg" role="group" aria-label="View">
          {view.map((a) => {
            const Icon = a.icon
            return (
              <button key={a.id} type="button" className="rz-seg__b" aria-pressed={a.checked?.(ctx)} title={`${a.label} view`} onClick={() => a.run(ctx)}>
                <Icon className="rz-icon" aria-hidden />
                <span className="fm-seg__text">{a.label}</span>
              </button>
            )
          })}
        </div>
      </div>
      {open && <Menu items={sortItems} x={open.x} y={open.y} zoom={zoom} label="Sort by" onClose={() => { setOpen(null); sortBtn.current?.focus() }} />}
    </>
  )
}

// ---------- the folder sidebar ----------

const PLACE_ICONS: Record<PlaceId, LucideIcon> = { home: House, desktop: Monitor, downloads: Download, documents: FileText, pictures: ImageIcon, music: Music, videos: Film }
const DRIVE_ICONS: Record<Drive['kind'], LucideIcon> = { fixed: HardDrive, removable: Usb, network: Network, cd: Disc, other: HardDrive }

export function Sidebar(props: { s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { s, store } = props
  const placeMatch = s.places.find((p) => samePath(p.path, s.folder))
  const pinMatch = placeMatch ? undefined : s.settings.pinned.find((p) => samePath(p, s.folder))
  const [menu, setMenu] = useState<{ x: number; y: number; path: string; from: HTMLElement } | null>(null)
  return (
    <nav className="fm-side" aria-label="Folders">
      <ul className="fm-side__list">
        {s.places.map((p) => {
          const Icon = PLACE_ICONS[p.id] ?? FolderOpen
          return (
            <li key={p.id}>
              <button type="button" data-drop={p.path} className={`rz-tab fm-nav${s.dropOn === p.path ? ' is-drop' : ''}`} aria-current={placeMatch === p ? 'page' : undefined} title={p.path} onClick={() => void store.navigate(p.path)}>
                <Icon className="rz-icon" aria-hidden />
                <span className="rz-tab__label">{p.label}</span>
              </button>
            </li>
          )
        })}
      </ul>
      {s.settings.pinned.length > 0 && (
        <>
          <h2 className="fm-side__head">Pinned</h2>
          <ul className="fm-side__list">
            {s.settings.pinned.map((path) => (
              <li key={path}>
                <button
                  type="button"
                  data-drop={path}
                  className={`rz-tab fm-nav${s.dropOn === path ? ' is-drop' : ''}`}
                  aria-current={pinMatch === path ? 'page' : undefined}
                  title={path}
                  onClick={() => void store.navigate(path)}
                  onContextMenu={(e) => {
                    e.preventDefault()
                    const r = e.currentTarget.getBoundingClientRect()
                    // the Menu key gives no mouse place: the menu opens at the button then
                    const mouse = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom
                    setMenu({ x: mouse ? e.clientX : r.left + 32, y: mouse ? e.clientY : r.top + r.height / 2, path, from: e.currentTarget })
                  }}
                >
                  <Folder className="rz-icon" aria-hidden />
                  <span className="rz-tab__label">{baseName(path) || path}</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
      {menu && (
        <Menu
          items={[
            { id: 'open', label: 'Open', icon: FolderOpen, onSelect: () => void store.navigate(menu.path) },
            { id: 'open-window', label: 'Open in new window', icon: SquareArrowOutUpRight, onSelect: () => void store.openWindow(menu.path) },
            { id: 'unpin', label: 'Unpin from sidebar', icon: PinOff, separatorBefore: true, onSelect: () => void store.pin(menu.path, false) }
          ]}
          x={menu.x}
          y={menu.y}
          zoom={s.settings.zoom / 100}
          label="Pinned folder"
          onClose={() => { setMenu(null); menu.from.focus() }}
        />
      )}
      <h2 className="fm-side__head">This PC</h2>
      <ul className="fm-side__list">
        {s.drives.map((d) => {
          const Icon = DRIVE_ICONS[d.kind]
          const used = d.total !== null && d.free !== null && d.total > 0 ? 1 - d.free / d.total : null
          const current = !placeMatch && !pinMatch && samePath(d.path, s.folder)
          return (
            <li key={d.path}>
              <button type="button" data-drop={d.path} className={`rz-tab fm-nav fm-drive${s.dropOn === d.path ? ' is-drop' : ''}`} aria-current={current ? 'page' : undefined} title={d.path} onClick={() => void store.navigate(d.path)}>
                <span className="fm-drive__top">
                  <Icon className="rz-icon" aria-hidden />
                  <span className="rz-tab__label">{d.label} ({d.path.replace(/\\$/, '')})</span>
                </span>
                {used !== null && d.free !== null && d.total !== null && (
                  <>
                    <span className={`rz-meter__bar fm-drive__bar${used > 0.9 ? ' is-low' : ''}`} aria-hidden><i style={{ width: `${Math.round(used * 100)}%` }} /></span>
                    <span className="fm-drive__free">{formatSize(d.free)} free of {formatSize(d.total)}</span>
                  </>
                )}
              </button>
            </li>
          )
        })}
      </ul>
    </nav>
  )
}

// ---------- the status bar ----------

export function StatusBar(props: { s: FMState; store: FileManagerStore; selectedBytes: number | null }): React.JSX.Element {
  const { s, store } = props
  const total = s.rows.length
  const picked = s.sel.selected.size
  const p = s.progress
  const pct = p ? formatPercent(p.doneBytes, p.totalBytes) ?? formatPercent(p.doneFiles, p.totalFiles) : null
  const verb = p ? (p.kind === 'copy' ? 'Copying' : p.kind === 'move' ? 'Moving' : 'Moving to the Recycle Bin') : ''
  let left = s.search ? `${total.toLocaleString()} ${total === 1 ? 'result' : 'results'}` : formatCount(total)
  if (s.search && !s.search.finished) left += ', still searching'
  const sel = picked > 0 ? `${formatCount(picked)} selected${props.selectedBytes !== null ? `, ${formatSize(props.selectedBytes)}` : ''}` : ''
  const notes: string[] = []
  if (s.search?.limited) notes.push('Showing the first 5,000 results. Type more of the name to narrow it down.')
  if (s.search && s.search.skipped > 0) notes.push(`${s.search.skipped.toLocaleString()} ${s.search.skipped === 1 ? 'folder' : 'folders'} could not be read.`)
  return (
    <footer className="fm-status">
      <span className="fm-status__text">{left}</span>
      {sel && <span className="fm-status__text">{sel}</span>}
      {notes.map((n) => <span key={n} className="fm-status__text fm-status__note">{n}</span>)}
      {s.pulling.length > 0 && <span className="fm-status__text" role="status">Git pull: {s.pulling.map((f) => baseName(f) || f).join(', ')}…</span>}
      <span className="fm-grow" />
      {p && (
        <div className="fm-job" role="group" aria-label="Progress">
          <div className="fm-job__text">
            <span>{verb} {pct !== null ? `${pct}%` : ''}</span>
            <span className="fm-job__file" title={p.current}>{p.current}</span>
          </div>
          <div className="rz-progress fm-job__bar" role="progressbar" aria-label={verb} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined}>
            <div className={`rz-progress__fill${pct === null ? ' rz-progress__fill--busy' : ''}`} style={pct === null ? undefined : { width: `${pct}%` }} />
          </div>
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => store.cancelOperation()}>Cancel</button>
        </div>
      )}
    </footer>
  )
}
