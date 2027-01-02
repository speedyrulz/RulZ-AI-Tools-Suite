import { ArrowUpDown, ChevronDown, GripVertical, Grid3x3, LayoutGrid, List, SearchX, X } from 'lucide-react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { cleanSort, homeCounts, moveInOrder, type HomeCounts, type HomeFilter, type HomeSection } from '@shared/arrange'
import { layoutChipRow } from '@shared/chipRow'
import { showStartHere, startPathRows } from '@shared/startPaths'
import type { AppView, InstalledSort } from '@shared/types'
import { AppCard, AppRow } from '../components/AppCard'
import { AppTile } from '../components/AppTile'
import { PhoneAppButton } from '../components/PhoneAppQr'
import { StartHere } from '../components/StartHere'
import { UpdateRow } from '../components/UpdateRow'
import { Button, Menu, MenuContent, MenuRadioGroup, MenuRadioItem, MenuTrigger } from '../components/ui'
import { cn } from '../lib/format'
import { LOGOS } from '../lib/theme'
import { act, useApps } from '../stores/apps'

export function HomePage({
  apps,
  sections,
  query,
  onQuery,
  onOpen,
  onOpenStep,
  onInstall,
  highlightId,
  enterHint
}: {
  apps: AppView[]
  /** What to show, arranged once by the app (the search box's keys walk through the same list). */
  sections: HomeSection[]
  query: string
  onQuery: (q: string) => void
  onOpen: (id: string) => void
  /** A step of the Start here panel: like onOpen, but Back leads to that step rather than to the app's card. */
  onOpenStep: (id: string) => void
  onInstall: (id: string) => void
  /** The search result Enter would act on, and what it would do. */
  highlightId: string | null
  enterHint: 'launch' | 'open' | null
}) {
  const theme = useApps((s) => s.theme)
  const filter = useApps((s) => s.homeFilter)
  const setFilter = useApps((s) => s.setHomeFilter)
  // settings.json can be edited by hand: anything but 'list' and 'tiles' is the cards.
  const view = useApps((s) => (s.settings?.homeView === 'list' ? 'list' : s.settings?.homeView === 'tiles' ? 'tiles' : 'grid'))
  const updateSettings = useApps((s) => s.updateSettings)
  const sort = useApps((s) => cleanSort(s.settings?.installedSort))

  const counts = useMemo(() => homeCounts(apps), [apps])
  const startRows = useMemo(() => startPathRows(apps), [apps])
  const installedOrder = useApps((s) => s.settings?.installedOrder)
  const shown = sections.reduce((n, s) => n + s.views.length, 0)
  const searching = !!query.trim()
  // The Updates filter lists the apps as rows with their release notes, whatever view is chosen.
  const updatesList = filter === 'updates'
  const Item = updatesList ? UpdateRow : view === 'list' ? AppRow : view === 'tiles' ? AppTile : AppCard
  // Dragging, and so "Reset order", belong to the saved order only.
  const canMove = sort === 'order'

  // Re-arranging the installed tiles: the one being dragged and the gap (0..n) it would drop into.
  const [dragId, setDragId] = useState<string | null>(null)
  const [gap, setGap] = useState<number | null>(null)
  const refocus = useRef<string | null>(null)

  const saveMove = (shownIds: string[], id: string, toIndex: number): void => {
    if (shownIds.indexOf(id) === toIndex) return
    void act(() => updateSettings({ installedOrder: moveInOrder(installedOrder, shownIds, id, toIndex) }))
  }
  // An empty list clears it (the main process drops an empty installedOrder; undefined would not survive IPC).
  const resetOrder = (): void => void act(() => updateSettings({ installedOrder: [] }))
  const pickSort = (installedSort: InstalledSort): void => void act(() => updateSettings({ installedSort }))
  // Moving a tile re-inserts its element, which drops the focus: put it back once the new order is drawn.
  useEffect(() => {
    const id = refocus.current
    if (!id) return
    refocus.current = null
    document.querySelector<HTMLElement>(`[data-app-id="${CSS.escape(id)}"]`)?.focus()
  }, [sections])

  return (
    <div className="mx-auto max-w-[1280px] px-8 pt-5 pb-16">
      <section className="relative mb-5 overflow-hidden rounded-2xl border border-border">
        <div className="hero absolute inset-0" />
        <div className="hero-slashes absolute inset-0" />
        <div className="relative flex items-center justify-between gap-6 px-7 py-5">
          <div className="flex min-w-0 flex-1 items-center gap-6">
            <img src={LOGOS[theme].logo} alt="RulZ" className="h-11 shrink-0 drop-shadow-[0_8px_30px_rgb(237_0_13/0.35)]" draggable={false} />
            <div className="min-w-0">
              <h1 className="font-[family-name:var(--font-display)] text-[12px] font-semibold tracking-[0.42em] text-accent-text uppercase">
                AI Tools Suite
              </h1>
              <p className="mt-1 text-[14px] leading-snug text-muted">
                Local AI and media tools for Windows. Install, update and launch every app from one place.
              </p>
            </div>
          </div>
          {/* Two by two: four in a row left the text beside them a few letters wide. */}
          <div className="grid shrink-0 grid-cols-2 gap-2.5">
            <PhoneAppButton appId="coding-agent-android" />
            <PhoneAppButton appId="writer-android" />
            <PhoneAppButton appId="studio-android" />
            <PhoneAppButton appId="comfyui-android-remote" />
          </div>
        </div>
      </section>

      {showStartHere(apps, filter, query) && startRows.length > 0 && <StartHere rows={startRows} onOpen={onOpenStep} />}

      <ChipRow counts={counts} filter={filter} setFilter={setFilter}>
        <ViewButton label="Cards" active={view === 'grid'} onClick={() => void act(() => updateSettings({ homeView: 'grid' }))}>
          <LayoutGrid className="size-4" />
        </ViewButton>
        <ViewButton label="Tiles" active={view === 'tiles'} onClick={() => void act(() => updateSettings({ homeView: 'tiles' }))}>
          <Grid3x3 className="size-4" />
        </ViewButton>
        <ViewButton label="List" active={view === 'list'} onClick={() => void act(() => updateSettings({ homeView: 'list' }))}>
          <List className="size-4" />
        </ViewButton>
      </ChipRow>

      {searching && shown > 0 && (
        <div className="mb-4 flex items-center gap-3 text-[13px] text-muted">
          <span>
            {shown} {shown === 1 ? 'app matches' : 'apps match'} <span className="text-text">“{query.trim()}”</span>
          </span>
          <button
            className="inline-flex cursor-pointer items-center gap-1 text-link hover:underline"
            onClick={() => onQuery('')}
          >
            <X className="size-3.5" /> Clear search
          </button>
        </div>
      )}

      {sections.length ? (
        <div className="space-y-8">
          {sections.map((s) => (
            <section key={s.id} aria-label={s.title ?? undefined}>
              {s.title && (
                <div className="mb-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
                  <h2 className="flex items-center gap-2 font-[family-name:var(--font-display)] text-[13px] font-semibold text-text">
                    <span className="h-3 w-1 -skew-x-[20deg] bg-accent" /> {s.title}
                  </h2>
                  <span className="text-[13px] text-faint">{s.blurb ?? `${s.views.length} ${s.views.length === 1 ? 'app' : 'apps'}`}</span>
                  {s.id === 'installed' && <SortMenu sort={sort} onSort={pickSort} />}
                  {s.id === 'installed' && canMove && !!installedOrder?.length && <ResetOrder onClick={resetOrder} />}
                </div>
              )}
              {!s.title && s.id === 'installed' && !searching && (
                <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1">
                  <SortMenu sort={sort} onSort={pickSort} />
                  {canMove && !!installedOrder?.length && <ResetOrder onClick={resetOrder} />}
                </div>
              )}
              <div
                className={
                  updatesList || view === 'list'
                    ? 'flex flex-col gap-2'
                    : view === 'tiles'
                      ? 'grid grid-cols-[repeat(auto-fill,minmax(162px,1fr))] gap-3'
                      : 'grid grid-cols-[repeat(auto-fill,minmax(264px,1fr))] gap-4'
                }
              >
                {s.views.map((v, i) => {
                  const id = v.app.id
                  const item = (
                    <Item
                      key={id}
                      view={v}
                      // A category heading already names it.
                      showCategory={!s.id.startsWith('cat:')}
                      onOpen={() => onOpen(id)}
                      onInstall={() => onInstall(id)}
                      enterHint={id === highlightId ? (enterHint ?? undefined) : undefined}
                    />
                  )
                  // Only the installed tiles, and not in search results, can be moved.
                  if (s.id !== 'installed' || searching || !canMove || s.views.length < 2) return item
                  const ids = s.views.map((x) => x.app.id)
                  const stop = (): void => {
                    setDragId(null)
                    setGap(null)
                  }
                  return (
                    <Movable
                      key={id}
                      kind={view}
                      dragging={dragId === id}
                      bar={dragId && dragId !== id ? (gap === i ? 'before' : gap === i + 1 ? 'after' : null) : null}
                      onDragStart={() => setDragId(id)}
                      onGap={(g) => setGap(g === null ? null : i + g)}
                      onDrop={() => {
                        // The gap counts the dragged tile; the move wants the place it ends up in.
                        const from = dragId ? ids.indexOf(dragId) : -1
                        if (dragId && gap !== null && from >= 0) saveMove(ids, dragId, gap > from ? gap - 1 : gap)
                        stop()
                      }}
                      onDragEnd={stop}
                      onMove={(by) => {
                        const to = i + by
                        if (to < 0 || to >= ids.length) return
                        refocus.current = id
                        saveMove(ids, id, to)
                      }}
                    >
                      {item}
                    </Movable>
                  )
                })}
              </div>
            </section>
          ))}
        </div>
      ) : (
        <div className="flex flex-col items-center gap-3 py-20 text-faint">
          <SearchX className="size-8" />
          <p className="text-sm">{emptyText(filter, searching, apps.some((a) => a.held && a.newerAvailable))}</p>
          {(searching || filter !== 'all') && (
            <button
              className="cursor-pointer text-[13px] text-link hover:underline"
              onClick={() => {
                onQuery('')
                setFilter('all')
              }}
            >
              Show all apps
            </button>
          )}
        </div>
      )}
    </div>
  )
}

const SORTS: { value: InstalledSort; label: string }[] = [
  { value: 'order', label: 'My order' },
  { value: 'recent', label: 'Recently used' },
  { value: 'name', label: 'Name' }
]

/** How the installed apps are ordered. Shown wherever the installed block is, not in search results. */
function SortMenu({ sort, onSort }: { sort: InstalledSort; onSort: (sort: InstalledSort) => void }) {
  return (
    <Menu>
      <MenuTrigger asChild>
        <Button variant="ghost" size="sm" className="-my-1.5 self-center" aria-label={`Order of the installed apps: ${SORTS.find((x) => x.value === sort)?.label}`}>
          <ArrowUpDown className="size-4" />
          {SORTS.find((x) => x.value === sort)?.label}
          <ChevronDown className="size-4" aria-hidden />
        </Button>
      </MenuTrigger>
      <MenuContent align="start">
        <MenuRadioGroup value={sort} onValueChange={(v) => onSort(cleanSort(v))}>
          {SORTS.map((x) => (
            <MenuRadioItem key={x.value} value={x.value}>
              {x.label}
            </MenuRadioItem>
          ))}
        </MenuRadioGroup>
      </MenuContent>
    </Menu>
  )
}

function ResetOrder({ onClick }: { onClick: () => void }) {
  return (
    <button className="cursor-pointer text-[13px] text-link hover:underline" onClick={onClick}>
      Reset order
    </button>
  )
}

/**
 * Wraps an installed tile so it can be re-arranged. The whole tile is the drag source: a native HTML5 drag starts
 * only once the pointer has moved a few pixels, so a plain click still opens the app and a finished drag fires no
 * click; buttons inside the tile keep working. The grip is a hint shown on hover and focus, not a separate target,
 * so there is no small handle to miss. Alt + arrow keys move the focused tile, for people who don't drag.
 */
function Movable({
  kind,
  dragging,
  bar,
  onDragStart,
  onGap,
  onDrop,
  onDragEnd,
  onMove,
  children
}: {
  kind: 'grid' | 'tiles' | 'list'
  dragging: boolean
  bar: 'before' | 'after' | null
  onDragStart: () => void
  /** The gap the pointer is over: 0 before this tile, 1 after it; null when it left. */
  onGap: (gap: 0 | 1 | null) => void
  onDrop: () => void
  onDragEnd: () => void
  onMove: (by: -1 | 1) => void
  children: ReactNode
}) {
  const over = (e: DragEvent<HTMLDivElement>): void => {
    e.preventDefault()
    e.dataTransfer.dropEffect = 'move'
    const r = e.currentTarget.getBoundingClientRect()
    const after = kind === 'list' ? e.clientY > r.top + r.height / 2 : e.clientX > r.left + r.width / 2
    onGap(after ? 1 : 0)
  }
  const key = (e: KeyboardEvent<HTMLDivElement>): void => {
    if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
    const by = e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : 0
    if (!by) return
    e.preventDefault()
    onMove(by)
  }
  return (
    <div
      draggable
      aria-keyshortcuts="Alt+ArrowLeft Alt+ArrowRight"
      onDragStart={(e) => {
        e.dataTransfer.effectAllowed = 'move'
        e.dataTransfer.setData('text/plain', '')
        onDragStart()
      }}
      onDragOver={over}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) onGap(null)
      }}
      onDrop={(e) => {
        e.preventDefault()
        onDrop()
      }}
      onDragEnd={onDragEnd}
      onKeyDown={key}
      className={cn('group/move relative flex flex-col [&>[data-card]]:flex-1 [&>[data-tile]]:flex-1', dragging && 'opacity-50')}
    >
      {children}
      <span
        role="img"
        title="Drag to re-arrange (Alt+arrow keys)"
        aria-label="Drag to re-arrange (Alt+arrow keys)"
        className={cn(
          'absolute z-10 flex size-6 items-center justify-center rounded-md text-faint opacity-0 group-focus-within/move:opacity-100 group-hover/move:opacity-100 hover:text-text',
          kind === 'list' ? 'top-1/2 -left-6 -translate-y-1/2' : 'top-2 left-1/2 -translate-x-1/2'
        )}
      >
        <GripVertical className="size-4" />
      </span>
      {bar && (
        <span
          aria-hidden
          className={cn(
            'pointer-events-none absolute z-20 rounded-full bg-accent',
            kind === 'list' ? 'right-0 left-0 h-0.5' : 'top-0 bottom-0 w-0.5',
            // Half the gap between the items (4 px in the list, 12 in the tiles, 16 between cards) and the bar's own width.
            kind === 'list'
              ? bar === 'before'
                ? '-top-[5px]'
                : '-bottom-[5px]'
              : kind === 'tiles'
                ? bar === 'before'
                  ? '-left-[7px]'
                  : '-right-[7px]'
                : bar === 'before'
                  ? '-left-[9px]'
                  : '-right-[9px]'
          )}
        />
      )}
    </div>
  )
}

/** `heldBack`: a held app has a newer version, which the list leaves out. */
export function emptyText(filter: HomeFilter, searching: boolean, heldBack: boolean): string {
  if (searching) return filter === 'all' ? 'No apps match your search.' : 'No apps match your search in this group.'
  if (filter === 'installed') return 'Nothing is installed yet. Pick an app and press Install.'
  if (filter === 'updates') return heldBack ? 'No updates to install. Held apps with a newer version are left out.' : 'Every installed app is up to date.'
  return 'No apps here.'
}

const chipClass = (active: boolean, highlight?: boolean): string =>
  cn(
    'inline-flex h-8 shrink-0 cursor-pointer items-center gap-2 rounded-full border pr-2.5 pl-3.5 text-[13px] whitespace-nowrap transition-colors',
    active
      ? 'border-accent bg-accent text-white'
      : highlight
        ? 'border-accent/50 bg-accent-soft text-accent-text hover:border-accent'
        : 'border-border bg-panel text-muted hover:border-border-strong hover:text-text'
  )

function Count({ active, count }: { active: boolean; count: number }) {
  return (
    <span
      className={cn(
        'min-w-5 rounded-full px-1.5 text-center text-[11.5px] leading-5 tabular-nums',
        active ? 'bg-black/20' : 'bg-subtle'
      )}
    >
      {count}
    </span>
  )
}

function Chip({
  active,
  count,
  highlight,
  fixed,
  onClick,
  children
}: {
  active: boolean
  count: number
  /** Drawn in the accent color while it isn't the picked one (the Updates chip). */
  highlight?: boolean
  /** Always in the row, never moved into More: the row measures it. */
  fixed?: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button onClick={onClick} aria-pressed={active} className={chipClass(active, highlight)} data-fixed={fixed ? '' : undefined}>
      {children}
      <Count active={active} count={count} />
    </button>
  )
}

/**
 * What is inside the More chip. Nothing picked inside it: "More" and a chevron. A category inside it is the picked
 * filter: the picked look, with that category's name and count, then the chevron.
 */
function MoreFace({ picked }: { picked: { name: string; count: number } | null }) {
  return (
    <>
      {picked ? picked.name : 'More'}
      {picked && <Count active count={picked.count} />}
      <ChevronDown className="size-4" aria-hidden />
    </>
  )
}

/**
 * The row of filter chips: All, the categories, a divider, Installed and Updates, and the view switch (the children)
 * at the end. It is always one line: the categories that do not fit move, from the last one back, into a More chip
 * that opens a menu. How many fit is worked out (visibleCategoryCount) from the widths of the real chips, which are
 * measured on an invisible copy of them; it is re-measured when the row changes width, a count changes, the Updates
 * chip comes or goes, and when the fonts have loaded. The More chip is counted at its widest, so picking from its menu
 * moves no category in or out of the row; the chip is drawn at its natural width, so Installed and Updates shift by
 * the difference between "More" and the picked name.
 */
function ChipRow({
  counts,
  filter,
  setFilter,
  children
}: {
  counts: HomeCounts
  filter: HomeFilter
  setFilter: (f: HomeFilter) => void
  children: ReactNode
}) {
  const rowRef = useRef<HTMLDivElement>(null)
  const probeRef = useRef<HTMLDivElement>(null)
  /** How many categories stay in the row, and whether the row has to wrap; null until the first measure (before the first paint). */
  const [fit, setFit] = useState<{ visible: number; wrap: boolean } | null>(null)
  const showUpdates = counts.updates > 0 || filter === 'updates'
  // Anything that changes the width of a chip.
  const signature = `${counts.all}|${counts.installed}|${counts.updates}|${showUpdates}|${counts.categories.map((c) => `${c.name}:${c.count}`).join(',')}`

  const measure = useCallback((): void => {
    const row = rowRef.current
    const probe = probeRef.current
    if (!row || !probe) return
    const widthOf = (el: Element): number => el.getBoundingClientRect().width
    let fixedWidth = 0
    const fixed = row.querySelectorAll<HTMLElement>('[data-fixed]')
    fixed.forEach((el) => {
      // The spacer grows to fill the row: it counts as an item with a gap beside it, but takes no width.
      if (el.dataset.fixed === 'spacer') return
      const s = getComputedStyle(el)
      fixedWidth += widthOf(el) + (parseFloat(s.marginLeft) || 0) + (parseFloat(s.marginRight) || 0)
    })
    const widths = (kind: string): number[] => [...probe.querySelectorAll(`[data-probe="${kind}"]`)].map(widthOf)
    const next = layoutChipRow({
        // The exact width: clientWidth is rounded to a whole pixel.
        available: row.getBoundingClientRect().width,
        gap: parseFloat(getComputedStyle(row).columnGap) || 8,
        fixedWidth,
        fixedCount: fixed.length,
        categoryWidths: widths('cat'),
        morePlainWidth: widths('more')[0] ?? 0,
        moreWithWidths: widths('more-with')
      })
    setFit((prev) => (prev && prev.visible === next.visible && prev.wrap === next.wrap ? prev : next))
  }, [])

  // Before paint, so no frame is drawn with a wrapped or overflowing row.
  useLayoutEffect(measure, [measure, signature])
  useEffect(() => {
    const row = rowRef.current
    if (!row) return
    // flushSync: the row changes in the same frame as the window, not one frame later.
    const observer = new ResizeObserver(() => flushSync(measure))
    observer.observe(row)
    let live = true
    // The chips are wider or narrower once the fonts are in.
    void document.fonts.ready.then(() => {
      if (live) measure()
    })
    return () => {
      live = false
      observer.disconnect()
    }
  }, [measure])

  const cats = counts.categories
  const shown = Math.min(fit?.visible ?? cats.length, cats.length)
  // Not even All, More, Installed and the view switch fit (a zoomed page in a small window): wrap, as before the More chip.
  const wrap = !!fit?.wrap
  const visible = cats.slice(0, shown)
  const hidden = cats.slice(shown)
  const picked = hidden.find((c) => filter === `cat:${c.name}`) ?? null

  return (
    <div className="relative mb-6">
      <div ref={rowRef} className={cn('flex items-center gap-2', wrap ? 'flex-wrap' : 'flex-nowrap')}>
        <Chip fixed active={filter === 'all'} count={counts.all} onClick={() => setFilter('all')}>
          All
        </Chip>
        {visible.map((c) => (
          <Chip key={c.name} active={filter === `cat:${c.name}`} count={c.count} onClick={() => setFilter(`cat:${c.name}`)}>
            {c.name}
          </Chip>
        ))}
        {hidden.length > 0 && (
          <Menu>
            <MenuTrigger asChild>
              <button
                className={chipClass(!!picked)}
                aria-label={picked ? `More categories, ${picked.name} picked` : 'More categories'}
              >
                <MoreFace picked={picked} />
              </button>
            </MenuTrigger>
            <MenuContent>
              <MenuRadioGroup value={picked?.name ?? ''} onValueChange={(name) => setFilter(`cat:${name}`)}>
                {hidden.map((c) => (
                  <MenuRadioItem key={c.name} value={c.name} hint={c.count}>
                    {c.name}
                  </MenuRadioItem>
                ))}
              </MenuRadioGroup>
            </MenuContent>
          </Menu>
        )}
        <span data-fixed="" className="mx-1.5 h-5 w-px shrink-0 bg-border-strong" aria-hidden />
        <Chip fixed active={filter === 'installed'} count={counts.installed} onClick={() => setFilter('installed')}>
          Installed
        </Chip>
        {/* Stays while it is the picked filter, so the last update finishing doesn't leave no chip selected. */}
        {showUpdates && (
          <Chip fixed active={filter === 'updates'} count={counts.updates} highlight onClick={() => setFilter('updates')}>
            Updates
          </Chip>
        )}

        <div data-fixed="spacer" className="flex-1" />

        <div data-fixed="" className="flex shrink-0 rounded-lg border border-border bg-panel p-0.5" role="group" aria-label="How the apps are listed">
          {children}
        </div>
      </div>

      {/* An invisible copy of the chips that may move into More, to know their widths while they are not in the row. */}
      <div
        ref={probeRef}
        aria-hidden
        inert
        className="pointer-events-none invisible absolute top-0 left-0 flex h-0 w-max gap-2 overflow-hidden"
      >
        {cats.map((c) => (
          <span key={c.name} data-probe="cat" className={chipClass(false)}>
            {c.name}
            <Count active={false} count={c.count} />
          </span>
        ))}
        <span data-probe="more" className={chipClass(false)}>
          <MoreFace picked={null} />
        </span>
        {cats.map((c) => (
          <span key={c.name} data-probe="more-with" className={chipClass(true)}>
            <MoreFace picked={c} />
          </span>
        ))}
      </div>
    </div>
  )
}

function ViewButton({ label, active, onClick, children }: { label: string; active: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button
      title={`${label} view`}
      aria-label={`${label} view`}
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        'flex h-7 w-8 cursor-pointer items-center justify-center rounded-md transition-colors',
        active ? 'bg-hover text-text' : 'text-faint hover:text-text'
      )}
    >
      {children}
    </button>
  )
}
