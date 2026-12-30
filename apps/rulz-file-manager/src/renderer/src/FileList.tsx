// The file list: a details table and an icon grid. Both draw only the rows or tiles in view, so a folder of 20,000
// files scrolls as easily as one of twenty.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react'
import { ArrowDown, ArrowUp } from 'lucide-react'
import { viewOf, type Entry, type SortKey } from '@shared/types'
import { FileIcon } from './FileIcon'
import { RenameField } from './RenameField'
import { fileKind, hasThumbnail } from './filekind'
import { displayName, formatDate, formatSizeColumn, typeName } from './format'
import { NAV_KEYS, type NavKey } from './selection'
import type { FileManagerStore, FMState } from './store'
import { fitted, thumbEdge, type ThumbLoader } from './thumbs'
import { ROW_HEIGHT, COLUMN_WIDTHS, gridMetrics, gridWindow, rowWindow, scrollIntoView, visibleColumns, type ColumnId, type GridMetrics } from './virtual'

export interface ListProps {
  s: FMState
  store: FileManagerStore
  thumbs: ThumbLoader
}

const HEAD_HEIGHT = ROW_HEIGHT
const COLUMN_LABEL: Record<ColumnId, string> = { name: 'Name', folder: 'Folder', modified: 'Date modified', type: 'Type', size: 'Size' }
const SORTABLE: Partial<Record<ColumnId, SortKey>> = { name: 'name', modified: 'modified', type: 'type', size: 'size' }

/** The size of the scroll area and where it is scrolled to. */
function useScroller(store: FileManagerStore): {
  ref: React.RefObject<HTMLDivElement | null>
  width: number
  height: number
  top: number
  onScroll: () => void
} {
  const ref = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [top, setTop] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = (): void => setSize((p) => (p.width === el.clientWidth && p.height === el.clientHeight ? p : { width: el.clientWidth, height: el.clientHeight }))
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const onScroll = useCallback(() => {
    const el = ref.current
    if (!el) return
    setTop(el.scrollTop)
    store.reportScroll(el.scrollTop)
  }, [store])
  return { ref, width: size.width, height: size.height, top, onScroll }
}

/** Applies a scroll position the store asked for (a new folder, or Back). */
function useScrollRequest(ref: React.RefObject<HTMLDivElement | null>, request: { top: number; nonce: number }, setTop: (n: number) => void): void {
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    el.scrollTop = request.top
    setTop(el.scrollTop)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request.nonce])
}

/** Keeps the item the keyboard is on in view, when it changes. */
function useEnsureVisible(
  ref: React.RefObject<HTMLDivElement | null>,
  focus: string | null,
  index: number,
  place: (index: number) => { top: number; height: number; viewport: number }
): void {
  const last = useRef<string | null>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (focus === null) last.current = null
    if (!el || focus === null || index < 0 || last.current === focus) return
    last.current = focus
    const p = place(index)
    const next = scrollIntoView(el.scrollTop, p.viewport, p.top, p.height)
    if (next !== el.scrollTop) el.scrollTop = next
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus, index])
}

function modsOf(e: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }): { ctrl: boolean; shift: boolean } {
  return { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey }
}

/** A press on the list's own scrollbar: it must not touch the selection. */
function onScrollbar(e: MouseEvent): boolean {
  const el = e.currentTarget as HTMLElement
  if (e.target !== el) return false
  const r = el.getBoundingClientRect()
  const scale = r.width / el.offsetWidth || 1 // the page size
  return (e.clientX - r.left) / scale >= el.clientLeft + el.clientWidth || (e.clientY - r.top) / scale >= el.clientTop + el.clientHeight
}

/**
 * Clicks and drags on the items. A press on an item that is already selected may be the start of a drag of the whole
 * selection, so it changes the selection only when the button is let go without one, as in File Explorer.
 */
function useItemMouse(store: FileManagerStore): Pick<React.HTMLAttributes<HTMLDivElement>, 'onMouseDown' | 'onClick' | 'onDragStart'> {
  const later = useRef<{ path: string; mods: { ctrl: boolean; shift: boolean } } | null>(null)
  const pathOf = (e: MouseEvent): string | undefined => (e.target as HTMLElement).closest<HTMLElement>('[data-path]')?.dataset.path
  return {
    onMouseDown: (e) => {
      later.current = null
      if (e.button !== 0 || onScrollbar(e)) return
      const path = pathOf(e)
      if (!path) {
        if ((e.target as HTMLElement).closest('.fm-head') === null) store.clearSelection()
      } else if (!e.shiftKey && store.getState().sel.selected.has(path)) later.current = { path, mods: modsOf(e) }
      else store.clickItem(path, modsOf(e))
    },
    onClick: (e) => {
      const press = later.current
      later.current = null
      if (press && press.path === pathOf(e)) store.clickItem(press.path, press.mods)
    },
    onDragStart: (e) => {
      e.preventDefault() // the page's own drag carries no files: Windows gets one from the main process
      later.current = null
      if (!(e.target instanceof Element) || e.target.closest('input')) return // selected text of the name field
      const path = pathOf(e)
      if (!path) return
      // let go before Windows has taken over: no drag may start any more
      const letGo = (): void => store.dragCancel()
      window.addEventListener('mouseup', letGo, { once: true, capture: true })
      void store.dragOut(path).finally(() => window.removeEventListener('mouseup', letGo, { capture: true }))
    }
  }
}

/** The items to draw: those in view, and the one being renamed, whose field must not go away when it is scrolled out. */
function drawn(win: { start: number; end: number }, s: FMState): number[] {
  const out: number[] = []
  for (let i = win.start; i < win.end; i++) out.push(i)
  const at = s.renaming ? s.keys.indexOf(s.renaming.path) : -1
  if (at >= 0 && at < win.start) out.unshift(at)
  else if (at >= win.end) out.push(at)
  return out
}

/** The keys that belong to the list itself: moving, selecting, typing a name's first letters, the menu key. */
function useListKeys(store: FileManagerStore, cols: number, pageItems: number): (e: KeyboardEvent<HTMLDivElement>) => void {
  return (e) => {
    // with Alt the arrows are Back, Forward and Up: the window's keys
    if (e.target !== e.currentTarget || e.altKey) return
    if (NAV_KEYS.includes(e.key)) {
      e.preventDefault()
      store.moveFocus(e.key as NavKey, { cols, page: pageItems, ...modsOf(e) })
      return
    }
    if (e.key === ' ') {
      e.preventDefault()
      if (e.ctrlKey) store.toggleFocused()
      else {
        const f = store.getState().sel.focus
        if (f !== null) store.clickItem(f, { ctrl: false, shift: false })
      }
      return
    }
    if (e.key === 'ContextMenu' || (e.key === 'F10' && e.shiftKey)) {
      e.preventDefault()
      const s = store.getState()
      const idx = s.sel.focus !== null ? s.keys.indexOf(s.sel.focus) : -1
      const row = idx >= 0 ? document.getElementById(`fm-item-${idx}`) : null
      const r = (row ?? e.currentTarget).getBoundingClientRect()
      store.contextFromKeyboard(r.left + 32, r.top + Math.min(r.height, 40) / 2 + 8)
      return
    }
    if (e.key.length === 1 && !e.ctrlKey && !e.altKey && !e.metaKey) {
      e.preventDefault()
      store.typeAhead(e.key)
    }
  }
}

/** Empty-folder, no-results and searching notes drawn over the list area. */
export function ListNote(props: { s: FMState }): React.JSX.Element | null {
  const { s } = props
  if (s.error || s.rows.length > 0 || s.folder === null) return null
  if (s.search) {
    if (!s.search.finished) return <p className="fm-note" role="status">Searching for “{s.search.query}”…</p>
    if (s.search.entries.length > 0) return <p className="fm-note" role="status">Only hidden items match “{s.search.query}”. You can show them in Settings.</p>
    return <p className="fm-note" role="status">No results for “{s.search.query}” in this folder or the ones inside it.</p>
  }
  if (s.loading) return null
  return <p className="fm-note" role="status">{s.entries.length > 0 && !s.settings.showHidden ? 'This folder has only hidden items. You can show them in Settings.' : 'This folder is empty.'}</p>
}

function RowName(props: { entry: Entry; s: FMState; store: FileManagerStore }): React.JSX.Element {
  const { entry, s, store } = props
  if (s.renaming && s.renaming.path === entry.path) {
    return (
      <RenameField entry={entry} state={s.renaming} showExtensions={s.settings.showExtensions} onSave={(n) => void store.commitRename(n)} onCancel={() => store.cancelRename()} />
    )
  }
  return <span className="fm-name">{displayName(entry, s.settings.showExtensions)}</span>
}

function rowClass(s: FMState, e: Entry): string {
  return [
    'fm-row',
    s.sel.selected.has(e.path) ? 'is-selected' : '',
    s.sel.focus === e.path ? 'is-focus' : '',
    s.cut.has(e.path) ? 'is-cut' : '',
    s.dropOn === e.path ? 'is-drop' : '',
    e.hidden ? 'is-hidden' : ''
  ].filter(Boolean).join(' ')
}

export function DetailsView({ s, store }: ListProps): React.JSX.Element {
  const sc = useScroller(store)
  const [, forceTop] = useState(0)
  useScrollRequest(sc.ref, s.scrollRequest, () => forceTop((n) => n + 1))
  const count = s.rows.length
  const columns = visibleColumns(sc.width, s.search !== null)
  const template = columns.map((c) => (c === 'name' ? 'minmax(0, 1fr)' : `${COLUMN_WIDTHS[c]}px`)).join(' ')
  const bodyHeight = Math.max(0, sc.height - HEAD_HEIGHT)
  const win = rowWindow(sc.top, bodyHeight, ROW_HEIGHT, count)
  const focusIndex = s.sel.focus !== null ? s.keys.indexOf(s.sel.focus) : -1
  useEnsureVisible(sc.ref, s.sel.focus, focusIndex, (i) => ({ top: i * ROW_HEIGHT, height: ROW_HEIGHT, viewport: bodyHeight }))
  const onKeyDown = useListKeys(store, 1, Math.max(1, Math.floor(bodyHeight / ROW_HEIGHT) - 1))
  const { sortKey, sortDescending } = s.settings

  const onContext = (e: MouseEvent): void => {
    e.preventDefault()
    const row = (e.target as HTMLElement).closest<HTMLElement>('[data-path]')
    if (row?.dataset.path) store.contextOnItem(row.dataset.path, e.clientX, e.clientY)
    else store.contextOnEmpty(e.clientX, e.clientY)
  }
  const mouse = useItemMouse(store)

  const rows: React.JSX.Element[] = []
  for (const i of drawn(win, s)) {
    const e = s.rows[i] as Entry
    const kind = fileKind(e.name, e.isFolder)
    rows.push(
      <div key={e.path} role="row" id={`fm-item-${i}`} aria-rowindex={i + 2} aria-selected={s.sel.selected.has(e.path)} draggable={s.renaming?.path !== e.path} data-path={e.path} className={rowClass(s, e)} style={{ gridTemplateColumns: template, top: i * ROW_HEIGHT, height: ROW_HEIGHT }}
        onDoubleClick={(ev) => { if ((ev.target as HTMLElement).closest('input')) return; void store.openSelected() }}>
        {columns.map((c) => {
          if (c === 'name') {
            return (
              <div role="gridcell" className="fm-cell fm-cell--name" key={c}>
                <FileIcon kind={kind} />
                <RowName entry={e} s={s} store={store} />
              </div>
            )
          }
          const text = c === 'folder' ? store.folderOf(e) : c === 'modified' ? formatDate(e.modified) : c === 'type' ? typeName(e) : e.isFolder ? '' : formatSizeColumn(e.size)
          return (
            <div role="gridcell" className={`fm-cell fm-cell--${c}`} key={c} title={c === 'folder' || c === 'type' ? text : undefined}><span className="fm-name">{text}</span></div>
          )
        })}
      </div>
    )
  }

  return (
    <div
      id="fm-list"
      inert={s.error !== null}
      ref={sc.ref}
      className="fm-scroll"
      role="grid"
      tabIndex={0}
      aria-label={s.search ? 'Search results' : 'Files and folders'}
      aria-multiselectable
      aria-rowcount={count + 1}
      aria-colcount={columns.length}
      aria-busy={s.loading || undefined}
      aria-activedescendant={focusIndex >= win.start && focusIndex < win.end ? `fm-item-${focusIndex}` : undefined}
      onScroll={sc.onScroll}
      onKeyDown={onKeyDown}
      {...mouse}
      onContextMenu={onContext}
    >
      <div role="row" aria-rowindex={1} className="fm-head" style={{ gridTemplateColumns: template, height: HEAD_HEIGHT }}>
        {columns.map((c) => {
          const key = SORTABLE[c]
          const active = key !== undefined && key === sortKey
          return (
            <div role="columnheader" key={c} className={`fm-th fm-th--${c}`} aria-sort={active ? (sortDescending ? 'descending' : 'ascending') : key ? 'none' : undefined}>
              {key ? (
                <button type="button" className="fm-th__btn" onClick={() => store.commands.sortBy(key)} title={`Sort by ${COLUMN_LABEL[c].toLowerCase()}`}>
                  <span>{COLUMN_LABEL[c]}</span>
                  {active && (sortDescending ? <ArrowDown className="rz-icon fm-th__arrow" aria-hidden /> : <ArrowUp className="rz-icon fm-th__arrow" aria-hidden />)}
                </button>
              ) : (
                <span className="fm-th__plain">{COLUMN_LABEL[c]}</span>
              )}
            </div>
          )
        })}
      </div>
      <div className="fm-spacer" style={{ height: count * ROW_HEIGHT }}>
        {rows}
      </div>
    </div>
  )
}

const TILE_PAD = 8
const TILE_GAP = 8
const TILE_LABEL = 52

function Tile(props: { entry: Entry; index: number; left: number; top: number; width: number; height: number; edge: number } & ListProps): React.JSX.Element {
  const { entry: e, s, store, thumbs, edge } = props
  const kind = fileKind(e.name, e.isFolder)
  const wants = hasThumbnail(kind)
  const asked = thumbEdge(edge * (s.settings.zoom / 100) * window.devicePixelRatio)
  const req = useMemo(() => ({ path: e.path, edge: asked, modified: e.modified, bytes: e.size }), [e.path, e.modified, e.size, asked])
  const [shape, setShape] = useState<{ width: number; height: number } | null>(null)
  const [url, setUrl] = useState<string | null>(() => (wants ? thumbs.peek(req) ?? null : null))
  const version = `${e.modified}|${e.size}`
  const shown = useRef(version)
  useEffect(() => {
    if (!wants) return
    if (shown.current !== version) {
      // the file was changed: its old picture must not stand for it
      shown.current = version
      setUrl(null)
      setShape(null)
    }
    // no picture in the new size: the one of the old size is better than none
    const show = (got: string | null): void => setUrl((now) => got ?? now)
    const hit = thumbs.peek(req)
    if (hit !== undefined) {
      show(hit)
      return
    }
    // The picture of another size stays until the new one is there. A tile that scrolls out of view unmounts, which cancels its request.
    return thumbs.request(req, show)
  }, [wants, req, version, thumbs])
  const iconSize = Math.round(edge * 0.4)
  return (
    <div
      role="option"
      id={`fm-item-${props.index}`}
      aria-selected={s.sel.selected.has(e.path)}
      draggable={s.renaming?.path !== e.path}
      data-path={e.path}
      className={`fm-tile ${rowClass(s, e).replace('fm-row', '')}`}
      style={{ left: props.left, top: props.top, width: props.width, height: props.height }}
      onDoubleClick={(ev) => { if ((ev.target as HTMLElement).closest('input')) return; void store.openSelected() }}
    >
      <div className={`fm-tile__pic${url ? ' has-image' : ''}`} style={{ width: edge, height: edge }}>
        {url ? <img src={url} alt="" draggable={false} style={shape ? fitted(shape.width, shape.height, edge) : undefined} onLoad={(ev) => setShape({ width: ev.currentTarget.naturalWidth, height: ev.currentTarget.naturalHeight })} /> : <FileIcon kind={kind} size={iconSize} />}
      </div>
      <div className="fm-tile__name" title={e.name}>
        <RowName entry={e} s={s} store={store} />
      </div>
    </div>
  )
}

/** Keeps the same files in view while the size slider moves: the first one on the screen stays at the top. */
function useSizeAnchor(ref: React.RefObject<HTMLDivElement | null>, edge: number, m: GridMetrics, rows: readonly Entry[]): void {
  const count = rows.length
  const before = useRef({ edge, m })
  const held = useRef<{ index: number; top: number; cols: number; rows: readonly Entry[] } | null>(null)
  useLayoutEffect(() => {
    const el = ref.current
    const old = before.current
    before.current = { edge, m }
    if (!el || old.edge === edge || count === 0) return
    // not scrolled since the last step: the same file again, or every step would move a little further up
    const h = held.current
    const same = h !== null && h.rows === rows && h.cols === old.m.cols && Math.abs(h.top - el.scrollTop) < 1
    const index = same ? h.index : Math.min(count - 1, Math.round(Math.max(0, el.scrollTop - TILE_PAD) / old.m.cellHeight) * old.m.cols)
    if (index >= m.cols) el.scrollTop = TILE_PAD + Math.floor(index / m.cols) * m.cellHeight
    else el.scrollTop = 0
    held.current = { index, top: el.scrollTop, cols: m.cols, rows }
  })
}

export function IconView({ s, store, thumbs }: ListProps): React.JSX.Element {
  const sc = useScroller(store)
  const [, forceTop] = useState(0)
  useScrollRequest(sc.ref, s.scrollRequest, () => forceTop((n) => n + 1))
  const edge = s.settings.iconSize
  const tileW = edge + 24
  const tileH = edge + 24 + TILE_LABEL
  const count = s.rows.length
  const m = gridMetrics(Math.max(0, sc.width - TILE_PAD * 2), tileW, tileH, TILE_GAP, count)
  const win = gridWindow(sc.top - TILE_PAD, sc.height, m, count)
  useSizeAnchor(sc.ref, edge, m, s.rows)
  const focusIndex = s.sel.focus !== null ? s.keys.indexOf(s.sel.focus) : -1
  useEnsureVisible(sc.ref, s.sel.focus, focusIndex, (i) => ({
    top: TILE_PAD + Math.floor(i / m.cols) * m.cellHeight, height: tileH, viewport: sc.height
  }))
  const pageRows = Math.max(1, Math.floor(sc.height / m.cellHeight))
  const onKeyDown = useListKeys(store, m.cols, pageRows * m.cols)

  const onContext = (e: MouseEvent): void => {
    e.preventDefault()
    const item = (e.target as HTMLElement).closest<HTMLElement>('[data-path]')
    if (item?.dataset.path) store.contextOnItem(item.dataset.path, e.clientX, e.clientY)
    else store.contextOnEmpty(e.clientX, e.clientY)
  }
  const mouse = useItemMouse(store)

  const tiles: React.JSX.Element[] = []
  for (const i of drawn(win, s)) {
    const e = s.rows[i] as Entry
    const col = i % m.cols
    const row = Math.floor(i / m.cols)
    tiles.push(
      <Tile key={e.path} entry={e} index={i} left={TILE_PAD + col * m.cellWidth} top={TILE_PAD + row * m.cellHeight} width={tileW} height={tileH} edge={edge} s={s} store={store} thumbs={thumbs} />
    )
  }

  return (
    <div
      id="fm-list"
      inert={s.error !== null}
      ref={sc.ref}
      className="fm-scroll fm-scroll--icons"
      role="listbox"
      tabIndex={0}
      aria-label={s.search ? 'Search results' : 'Files and folders'}
      aria-multiselectable
      aria-busy={s.loading || undefined}
      aria-activedescendant={focusIndex >= win.start && focusIndex < win.end ? `fm-item-${focusIndex}` : undefined}
      onScroll={sc.onScroll}
      onKeyDown={onKeyDown}
      {...mouse}
      onContextMenu={onContext}
    >
      <div className="fm-spacer" style={{ height: m.total + TILE_PAD * 2 }}>{tiles}</div>
    </div>
  )
}

export function FileList(props: ListProps): React.JSX.Element {
  return viewOf(props.s.settings, props.s.folder) === 'icons' ? <IconView {...props} /> : <DetailsView {...props} />
}
