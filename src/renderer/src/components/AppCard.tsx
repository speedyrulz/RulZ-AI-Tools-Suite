import { AlertTriangle, ArrowUpCircle, CheckCircle2, FolderSearch, Pin, Sparkles, Wrench } from 'lucide-react'
import { badgeOf } from '@shared/badge'
import { workText } from '@shared/running'
import type { AppView } from '@shared/types'
import { cn, formatVersion } from '../lib/format'
import { AppActions } from './AppActions'
import { Badge } from './ui'

/** `showNew` is off on an app's own page, which marks the app seen: the badge must not flash there first. */
/** `cap` limits how wide the badge that names an app's work may get. */
export function StatusBadge({ view, showNew = true, cap = 'max-w-[260px]' }: { view: AppView; showNew?: boolean; cap?: string }) {
  switch (badgeOf(view, showNew)) {
    case 'working': {
      const what = view.work?.state === 'busy' ? view.work.what : ''
      return (
        <Badge tone="ok" className={cn('min-w-0', cap)}>
          <span className="size-1.5 shrink-0 rounded-full bg-ok" />
          <span className="truncate" title={`Working: ${what}`}>
            Working: {workText(what)}
          </span>
        </Badge>
      )
    }
    case 'running':
      return (
        <Badge tone="ok">
          {/* No pulse: an endless animation draws the page (and the blur behind the badge) at the full screen rate. */}
          <span className="size-1.5 rounded-full bg-ok" /> Running
        </Badge>
      )
    case 'new':
      return (
        <Badge tone="accent">
          <Sparkles className="size-3" /> New
        </Badge>
      )
    case 'missing':
      return (
        <Badge tone="warn">
          <AlertTriangle className="size-3" /> Files missing
        </Badge>
      )
    case 'setup':
      return (
        <Badge tone="warn">
          <Wrench className="size-3" /> Setup incomplete
        </Badge>
      )
    case 'closed':
      return (
        <Badge tone="warn">
          <AlertTriangle className="size-3" /> Closed early
        </Badge>
      )
    case 'update':
      return (
        <Badge tone="accent">
          <ArrowUpCircle className="size-3" /> Update {view.latest ? formatVersion(view.latest.version) : ''}
        </Badge>
      )
    case 'held':
      return (
        <Badge>
          <Pin className="size-3" /> Held
        </Badge>
      )
    case 'found':
      return (
        <Badge>
          <FolderSearch className="size-3" /> Found on this PC
        </Badge>
      )
    case 'installed':
      return (
        <Badge tone="ok">
          <CheckCircle2 className="size-3" /> Installed
        </Badge>
      )
    case null:
      return null
  }
}

/** Cover image for a card or header: the first screenshot, or the icon on a red-tinted backdrop. */
export function Cover({ view, className }: { view: AppView; className?: string }) {
  const shot = view.screenshots[0]
  // Full-size screenshots: decoded off the main thread, and only once the card is near the screen.
  if (shot) return <img src={shot} alt="" draggable={false} loading="lazy" decoding="async" className={className} />
  return (
    <div className={`${className} hero flex items-center justify-center`}>
      <img src={view.icon} alt="" draggable={false} className="size-20 opacity-90 drop-shadow-[0_10px_30px_rgb(237_0_13/0.4)]" />
    </div>
  )
}

/** The installed version, or the newest release of an app that isn't installed. */
export function versionText(view: AppView): string {
  if (!view.installed) return view.latest?.label ?? ''
  if (!view.installed.version) return 'Installed'
  return view.installed.versionLabel ?? formatVersion(view.installed.version)
}

/** The installed version as text, or null when the install has none recorded (versionText says "Installed" then). */
export function knownVersionText(view: AppView): string | null {
  return view.installed?.version ? versionText(view) : null
}

/** Shown in place of the version on the search result Enter would act on. */
export function EnterHint({ action }: { action: 'launch' | 'open' }) {
  return (
    // Too narrow: the word wraps to a second line that is clipped, and the key cap stays whole.
    <span className="flex h-[22px] min-w-0 flex-wrap content-start gap-x-1.5 overflow-hidden text-xs leading-4 whitespace-nowrap text-muted">
      <kbd className="shrink-0 rounded border border-border bg-panel-2 px-1.5 font-sans text-[11px] leading-5 text-faint">Enter</kbd>
      <span className="leading-[22px]">{action === 'launch' ? 'Launch' : 'Open'}</span>
    </span>
  )
}

export interface ItemProps {
  view: AppView
  onOpen: () => void
  onInstall: () => void
  /** Hides the category label where a section heading already names it. */
  showCategory?: boolean
  /** Set on the search result Enter would act on: draws the focus ring and the key hint. */
  enterHint?: 'launch' | 'open'
}

/** The grid view's card: a screenshot, the name and tagline, the version and the main button. */
export function AppCard({ view, onOpen, onInstall, showCategory = true, enterHint }: ItemProps) {
  const { app } = view
  return (
    <div
      data-card=""
      data-enter-hint={enterHint}
      onClick={onOpen}
      className={cn(
        'card-glow group relative flex cursor-pointer flex-col overflow-hidden rounded-xl border border-border bg-panel transition-[box-shadow,transform,border-color] duration-200 hover:-translate-y-0.5 hover:border-transparent',
        enterHint && 'search-ring'
      )}
    >
      {/* The keyboard's way in, as large as the card. The mouse clicks the card itself: what is in it keeps its tooltips. */}
      <button type="button" data-app-id={app.id} aria-label={`Open ${app.name}`} aria-describedby={`about-${app.id}`} className="pointer-events-none absolute inset-0 scroll-my-2 outline-none" />
      <div className="relative aspect-[16/9] overflow-hidden bg-media">
        <Cover
          view={view}
          className="h-full w-full object-cover object-top transition-transform duration-500 group-hover:scale-[1.03]"
        />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-panel via-panel/10 to-transparent" />
        {showCategory && (
          <div className="absolute top-2.5 left-2.5">
            <Badge className="border-white/10 bg-black/60 text-white/85 backdrop-blur">{app.category}</Badge>
          </div>
        )}
        {/* A solid backing: the badge's own tint is see-through, and the screenshot behind it is busy. */}
        <div id={`about-${app.id}`} className="absolute top-2.5 right-2.5 rounded-full bg-panel/90 backdrop-blur">
          {/* Narrower here: the category sits in the other corner of the picture. */}
          <StatusBadge view={view} cap="max-w-[170px]" />
        </div>
      </div>

      <div className="relative flex flex-1 flex-col px-3.5 pb-3.5">
        <img
          src={view.icon}
          alt=""
          draggable={false}
          className="-mt-6 mb-2 size-11 rounded-xl border border-border bg-panel-2 shadow-[0_8px_20px_-6px_var(--shadow)]"
        />
        <h3 className="line-clamp-2 font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">
          {app.name}
        </h3>
        <p className="mt-1 line-clamp-2 text-[13px] leading-[1.5] text-muted" title={app.tagline}>
          {app.tagline}
        </p>
        <div className="mt-auto flex items-center justify-between gap-3 pt-3.5">
          {enterHint ? <EnterHint action={enterHint} /> : <span className="truncate text-xs text-faint">{versionText(view)}</span>}
          <AppActions view={view} onInstall={onInstall} compact />
        </div>
      </div>
    </div>
  )
}

/** The list view's row: the same facts on one line, so every app fits on one screen. */
export function AppRow({ view, onOpen, onInstall, showCategory = true, enterHint }: ItemProps) {
  const { app } = view
  return (
    <div
      data-card=""
      data-enter-hint={enterHint}
      onClick={onOpen}
      className={cn(
        'group relative flex cursor-pointer items-center gap-4 rounded-xl border border-border bg-panel px-3.5 py-2.5 transition-colors hover:border-accent/60 hover:bg-panel-2',
        enterHint && 'search-ring'
      )}
    >
      {/* The keyboard's way in, as large as the card. The mouse clicks the card itself: what is in it keeps its tooltips. */}
      <button type="button" data-app-id={app.id} aria-label={`Open ${app.name}`} aria-describedby={`about-${app.id}`} className="pointer-events-none absolute inset-0 scroll-my-2 outline-none" />
      <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2.5">
          <h3 className="truncate font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">
            {app.name}
          </h3>
          <span id={`about-${app.id}`} className="flex min-w-0">
            <StatusBadge view={view} />
          </span>
        </div>
        <p className="mt-0.5 truncate text-[13px] text-muted" title={app.tagline}>
          {app.tagline}
        </p>
      </div>
      {showCategory && <Badge className="max-[1100px]:hidden">{app.category}</Badge>}
      {enterHint ? (
        <span className="flex w-[128px] shrink-0 justify-end">
          <EnterHint action={enterHint} />
        </span>
      ) : (
        <span className="w-[128px] shrink-0 truncate text-right text-xs text-faint">{versionText(view)}</span>
      )}
      <div className="flex min-w-[232px] shrink-0 justify-end">
        <AppActions view={view} onInstall={onInstall} compact />
      </div>
    </div>
  )
}
