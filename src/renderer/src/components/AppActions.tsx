import { ArrowUpCircle, Download, FolderSearch, Globe, Loader2, Play, Square, Wrench, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { AppView, JobState } from '@shared/types'
import { invoke } from '../lib/api'
import { cn, formatBytes } from '../lib/format'
import { act, isActive, useApps } from '../stores/apps'
import { StopDialog } from './StopDialog'
import { UpdateReopenDialog } from './UpdateReopenDialog'
import { Button, ProgressBar } from './ui'

/** The job to show for an app: the live one from events, else the one in the last app list. */
export function useJob(view: AppView): JobState | null {
  const job = useApps((s) => s.jobs[view.app.id])
  return job ?? view.job
}

export function canInstall(view: AppView): boolean {
  return !!view.app.repo && !/isn't published/.test(view.latestError ?? '')
}

export function jobDetail(job: JobState): string {
  if (job.phase === 'downloading' && job.bytes !== undefined) {
    const total = job.total ? ` of ${formatBytes(job.total)}` : ''
    const speed = job.speed ? ` · ${formatBytes(job.speed)}/s` : ''
    return `${formatBytes(job.bytes)}${total}${speed}`
  }
  if (job.progress !== null && job.phase !== 'done') return `${Math.round(job.progress * 100)}%`
  return ''
}

/**
 * The main buttons for an app: Install, or Launch (plus Update / Finish setup), or the progress of a job.
 * `compact` is the card version.
 */
export function AppActions({
  view,
  onInstall,
  compact
}: {
  view: AppView
  onInstall: () => void
  compact?: boolean
}) {
  const job = useJob(view)
  const id = view.app.id
  const size = compact ? 'sm' : 'lg'
  const [stopOpen, setStopOpen] = useState(false)
  const [reopenOpen, setReopenOpen] = useState(false)
  const busy = isActive(job)
  // A job takes the place of the buttons and of an open question. The question is over then: it must not come back by itself
  // when the job has ended.
  useEffect(() => {
    if (!busy) return
    setStopOpen(false)
    setReopenOpen(false)
  }, [busy])

  if (isActive(job)) {
    return (
      <div className={cn('flex min-w-0 items-center gap-2', compact ? 'w-full' : 'w-[300px]')}>
        <div className="min-w-0 flex-1">
          <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
            <span className="flex min-w-0 items-center gap-1.5 truncate text-text">
              <Loader2 className="size-3.5 shrink-0 animate-spin text-accent" />
              <span className="truncate">{job.label}</span>
            </span>
            <span className="shrink-0 text-faint tabular-nums">{jobDetail(job)}</span>
          </div>
          <ProgressBar value={job.progress} label={job.label} />
        </div>
        {job.action !== 'uninstall' && (
          <Button
            variant="ghost"
            size="sm"
            className="px-2"
            title="Cancel"
            aria-label={`Cancel: ${view.app.name}`}
            onClick={(e) => {
              e.stopPropagation()
              void act(() => invoke('apps:cancel', id))
            }}
          >
            <X className="size-4" />
          </Button>
        )}
      </div>
    )
  }

  const installed = view.installed
  if (!installed) {
    const available = canInstall(view)
    return (
      <Button
        variant="primary"
        size={size}
        disabled={!available}
        title={available ? undefined : (view.latestError ?? undefined)}
        // In the list there is one of these per app: the name tells them apart.
        aria-label={compact && available ? `Install ${view.app.name}` : undefined}
        onClick={(e) => {
          e.stopPropagation()
          onInstall()
        }}
      >
        <Download className={compact ? 'size-3.5' : 'size-4.5'} />
        {available ? 'Install' : 'Coming soon'}
      </Button>
    )
  }

  if (view.missing && !installed.managed) {
    // The record is kept (a drive may just be disconnected): point it at the program again, or remove it from the
    // menu. A launcher-made install keeps its buttons; Launch explains what's missing, and Uninstall cleans up.
    return (
      <Button
        variant="outline"
        size={size}
        title={`${installed.launchPath} isn't there`}
        onClick={(e) => {
          e.stopPropagation()
          void act(() => invoke('apps:locate', id))
        }}
      >
        <FolderSearch className={compact ? 'size-3.5' : 'size-4.5'} />
        Locate…
      </Button>
    )
  }

  if (installed.needsSetup) {
    return (
      <Button
        variant="primary"
        size={size}
        aria-label={compact ? `Finish setup of ${view.app.name}` : undefined}
        onClick={(e) => {
          e.stopPropagation()
          void act(() => invoke('apps:repair', id))
        }}
      >
        <Wrench className={compact ? 'size-3.5' : 'size-4.5'} />
        Finish setup
      </Button>
    )
  }

  const icon = compact ? 'size-3.5' : 'size-4.5'
  return (
    <div className="flex items-center gap-2">
      {view.running && view.browserUrl && (
        <Button
          variant="secondary"
          size={size}
          className={compact ? 'px-2' : undefined}
          title="Open in browser"
          aria-label={compact ? `Open ${view.app.name} in browser` : undefined}
          onClick={(e) => {
            e.stopPropagation()
            void act(() => invoke('apps:openBrowser', id))
          }}
        >
          <Globe className={icon} />
          {!compact && 'Open in browser'}
        </Button>
      )}
      {view.running && (
        <Button
          variant="secondary"
          size={size}
          className={compact ? 'px-2' : undefined}
          title="Stop"
          aria-label={`Stop ${view.app.name}`}
          onClick={(e) => {
            e.stopPropagation()
            setStopOpen(true)
          }}
        >
          <Square className={cn('fill-current', compact ? 'size-3' : 'size-3.5')} />
          {!compact && 'Stop'}
        </Button>
      )}
      {view.updateAvailable && (
        <Button
          variant="outline"
          size={size}
          aria-label={compact ? `Update ${view.app.name}` : undefined}
          onClick={(e) => {
            e.stopPropagation()
            // An app that runs is closed first, updated and opened again: that is asked.
            if (view.running) setReopenOpen(true)
            else void act(() => invoke('apps:update', id))
          }}
        >
          <ArrowUpCircle className={compact ? 'size-3.5' : 'size-4.5'} />
          Update
        </Button>
      )}
      <Button
        variant="primary"
        size={size}
        aria-label={compact ? `Launch ${view.app.name}` : undefined}
        onClick={(e) => {
          e.stopPropagation()
          void act(() => invoke('apps:launch', id))
        }}
      >
        <Play className={cn('fill-current', compact ? 'size-3' : 'size-4')} />
        Launch
      </Button>
      {stopOpen && (
        <span onClick={(e) => e.stopPropagation()}>
          <StopDialog view={view} onClose={() => setStopOpen(false)} />
        </span>
      )}
      {reopenOpen && (
        <span onClick={(e) => e.stopPropagation()}>
          <UpdateReopenDialog view={view} onClose={() => setReopenOpen(false)} />
        </span>
      )}
    </div>
  )
}
