import { ArrowUpCircle, ArrowUpRight, CircleDashed, Download, FolderOpen, FolderSearch, Globe, MoreHorizontal, Square, Trash2, Wrench, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { badgeOf } from '@shared/badge'
import { enterAction } from '@shared/search'
import { tileMenu, type TileMenuItem } from '@shared/tileMenu'
import type { AppView } from '@shared/types'
import { invoke } from '../lib/api'
import { cn } from '../lib/format'
import { act, isActive } from '../stores/apps'
import { canInstall, jobDetail, useJob } from './AppActions'
import { EnterHint, StatusBadge, type ItemProps } from './AppCard'
import { RemoveDialog } from './RemoveDialog'
import { StopDialog } from './StopDialog'
import { UpdateReopenDialog } from './UpdateReopenDialog'
import { Badge, IconButton, Menu, MenuContent, MenuItem, MenuSeparator, MenuTrigger, ProgressBar } from './ui'

/**
 * What the tile says about the app under its name: nothing for an app that is simply installed (the line takes no
 * room then), a badge only when there is something to say.
 */
function tileBadge(view: AppView): ReactNode {
  const i = view.installed
  if (!i) {
    // An app that is not installed must not look like one that launches.
    if (view.isNew) return <StatusBadge view={view} />
    return (
      <Badge>
        <CircleDashed className="size-3" /> Not installed
      </Badge>
    )
  }
  const kind = badgeOf(view, true)
  if (kind === null || kind === 'installed' || kind === 'found') return null
  return <StatusBadge view={view} cap="max-w-full" />
}

/**
 * The grid view's tile: the icon, the name under it and, when there is something to say, a status line. No screenshot,
 * tagline or button. A click launches an installed app that is ready and opens the page of any other; everything
 * else is behind the "..." button. The launch / open action and the "..." button are two separate controls: the
 * action is a real button laid over the whole tile (so Tab, Enter and Space work on it), the menu button sits on top
 * of it.
 */
export function AppTile({ view, onOpen, onInstall, enterHint }: ItemProps) {
  const { app } = view
  const id = app.id
  const job = useJob(view)
  const live = isActive(job) ? job : null
  const [confirmRemove, setConfirmRemove] = useState(false)
  const [confirmStop, setConfirmStop] = useState(false)
  const [confirmReopen, setConfirmReopen] = useState(false)
  const action = enterAction(view, job)

  const badge = live ? null : enterHint ? null : tileBadge(view)
  const hasStatus = !!live || !!enterHint || !!badge
  const statusId = `tile-status-${id}`

  const items = tileMenu(view, live, canInstall(view))
  const installed = view.installed
  const itemFor = (kind: TileMenuItem): ReactNode => {
    switch (kind) {
      case 'open':
        return (
          <MenuItem key={kind} icon={<ArrowUpRight />} onSelect={onOpen}>
            Open page
          </MenuItem>
        )
      case 'browser':
        return (
          <MenuItem key={kind} icon={<Globe />} onSelect={() => void act(() => invoke('apps:openBrowser', id))}>
            Open in browser
          </MenuItem>
        )
      case 'stop':
        return (
          <MenuItem key={kind} icon={<Square />} onSelect={() => setConfirmStop(true)}>
            Stop…
          </MenuItem>
        )
      case 'update':
        return (
          <MenuItem
            key={kind}
            icon={<ArrowUpCircle />}
            // An app that runs is closed first, updated and opened again: that is asked.
            onSelect={() => (view.running ? setConfirmReopen(true) : void act(() => invoke('apps:update', id)))}
          >
            {view.running ? 'Update…' : 'Update'}
          </MenuItem>
        )
      case 'finish':
        return (
          <MenuItem key={kind} icon={<Wrench />} onSelect={() => void act(() => invoke('apps:repair', id))}>
            Finish setup
          </MenuItem>
        )
      case 'locate':
        return (
          <MenuItem key={kind} icon={<FolderSearch />} onSelect={() => void act(() => invoke('apps:locate', id))}>
            Locate…
          </MenuItem>
        )
      case 'folder':
        return (
          <MenuItem key={kind} icon={<FolderOpen />} onSelect={() => void act(() => invoke('apps:openFolder', id))}>
            Open install folder
          </MenuItem>
        )
      case 'separator':
        return <MenuSeparator key={kind} />
      case 'remove':
        return (
          <MenuItem key={kind} icon={<Trash2 />} danger onSelect={() => setConfirmRemove(true)}>
            {installed?.managed ? 'Uninstall…' : 'Remove from launcher…'}
          </MenuItem>
        )
      case 'cancel':
        return (
          <MenuItem key={kind} icon={<X />} onSelect={() => void act(() => invoke('apps:cancel', id))}>
            Cancel
          </MenuItem>
        )
      case 'install':
        return (
          <MenuItem key={kind} icon={<Download />} onSelect={onInstall}>
            Install
          </MenuItem>
        )
    }
  }

  return (
    <div
      data-tile=""
      className={cn(
        'card-glow group/tile relative flex flex-col items-start gap-2 rounded-xl border border-border bg-panel p-3.5 transition-[box-shadow,transform,border-color] duration-200 hover:-translate-y-0.5 hover:border-transparent',
        enterHint && 'search-ring'
      )}
    >
      {/* The action: it covers the tile, and what is drawn in the tile is under it. Its name says what a click does. */}
      <button
        type="button"
        data-app-id={id}
        data-enter-hint={enterHint}
        aria-label={`${action === 'launch' ? 'Launch' : 'Open'} ${app.name}`}
        aria-describedby={hasStatus ? statusId : undefined}
        onClick={() => {
          if (action === 'launch') void act(() => invoke('apps:launch', id))
          else onOpen()
        }}
        className="absolute inset-0 scroll-my-2 cursor-pointer rounded-xl"
      />
      <img
        src={view.icon}
        alt=""
        draggable={false}
        className="size-11 shrink-0 rounded-xl border border-border bg-panel-2 shadow-[0_8px_20px_-6px_var(--shadow)]"
      />
      <h3 className="line-clamp-2 max-w-full font-[family-name:var(--font-display)] text-[15px] leading-snug font-semibold text-text">
        {app.name}
      </h3>
      {hasStatus && (
        <div id={statusId} className="flex min-h-6 w-full min-w-0 max-w-full">
          {live ? (
            <div className="flex w-full min-w-24 flex-col gap-1">
              <ProgressBar value={live.progress} label={live.label} />
              <span className="truncate text-xs text-muted tabular-nums" title={live.label}>
                {live.label}
                {jobDetail(live) ? ` ${jobDetail(live)}` : ''}
              </span>
            </div>
          ) : enterHint ? (
            <EnterHint action={enterHint} />
          ) : (
            badge
          )}
        </div>
      )}
      <Menu>
        <MenuTrigger asChild>
          <IconButton
            label={`More actions for ${app.name}`}
            className="absolute top-1.5 right-1.5 z-10 opacity-0 group-focus-within/tile:opacity-100 group-hover/tile:opacity-100 data-[state=open]:opacity-100"
          >
            <MoreHorizontal className="size-4" />
          </IconButton>
        </MenuTrigger>
        <MenuContent>{items.map(itemFor)}</MenuContent>
      </Menu>
      {confirmRemove && <RemoveDialog view={view} onClose={() => setConfirmRemove(false)} />}
      {confirmStop && <StopDialog view={view} onClose={() => setConfirmStop(false)} />}
      {confirmReopen && <UpdateReopenDialog view={view} onClose={() => setConfirmReopen(false)} />}
    </div>
  )
}
