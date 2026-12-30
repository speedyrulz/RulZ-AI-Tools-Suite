import { AlertTriangle, CheckCircle2, CircleDashed, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { create } from 'zustand'
import type { JobNewsState } from '@shared/jobNews'
import { invoke, on } from '../lib/api'
import { acceptNews, detailParts, EMPTY_TEXT, entryInfo, itemTitle } from '../lib/jobNews'
import { cn } from '../lib/format'
import { useApps } from '../stores/apps'
import { Badge, Button, Dialog } from './ui'

interface NewsStore {
  state: JobNewsState | null
  /** Listens and reads the list once. */
  init: () => void
}

let initialized = false

/** The news list of finished jobs, as the main process keeps it. The top bar's bell and the panel both read it. */
export const useJobNews = create<NewsStore>((set) => ({
  state: null,
  init: () => {
    if (initialized) return
    initialized = true
    // Listening first, so a change that comes while the first read is on its way is not lost (the higher seq wins).
    on('jobnews:changed', (s) => set((cur) => ({ state: acceptNews(cur.state, s) })))
    invoke('jobnews:state').then(
      (s) => set((cur) => ({ state: acceptNews(cur.state, s) })),
      () => undefined
    )
  }
}))

const RESULT_ICON = { done: CheckCircle2, failed: AlertTriangle, ended: CircleDashed, billed: AlertTriangle } as const
const TONE: Record<ReturnType<typeof entryInfo>['tone'], string> = {
  ok: 'text-ok-text',
  danger: 'text-danger-text',
  muted: 'text-muted',
  warn: 'text-warn-text'
}

/**
 * The finished jobs of the last 7 days, newest first. Opening it marks everything read; the items that were new when it
 * opened (or arrived while it is open) keep their "New" word until it closes.
 */
export function JobNewsPanel({
  onClose,
  onOpenApp,
  onOpenRentals
}: {
  onClose: () => void
  onOpenApp: (appId: string) => void
  onOpenRentals: () => void
}) {
  const state = useJobNews((s) => s.state)
  const apps = useApps((s) => s.apps)
  const [now, setNow] = useState(() => Date.now())
  const fresh = useRef(new Set<string>())
  const items = state?.items ?? []
  for (const i of items) if (!i.read) fresh.current.add(i.id)
  const unread = state?.unread ?? 0

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 60_000)
    return () => clearInterval(timer)
  }, [])
  // On opening, and for every item that arrives meanwhile.
  useEffect(() => {
    if (unread > 0) void invoke('jobnews:markRead').catch(() => undefined)
  }, [unread])

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title="Finished jobs"
      description="Jobs that ended in your apps in the last 7 days. Click one to open its app, or Rentals for one that is still billed."
      className="w-[600px]"
      footer={
        <>
          <Button disabled={!items.length} onClick={() => void invoke('jobnews:clear').catch(() => undefined)}>
            <Trash2 className="size-4" /> Clear
          </Button>
          <Button onClick={onClose}>Close</Button>
        </>
      }
    >
      {!state ? (
        <p className="text-[13px] text-muted">Reading the list…</p>
      ) : !items.length ? (
        <p className="text-[13px] text-muted">{EMPTY_TEXT}</p>
      ) : (
        <ul className="space-y-2">
          {items.map((i) => {
            const view = apps.find((a) => a.app.id === i.app)
            const name = view?.app.name ?? i.app
            const result = entryInfo(i)
            const Icon = RESULT_ICON[result.icon]
            return (
              <li key={i.id}>
                <button
                  type="button"
                  onClick={() => (i.kind === 'billed' ? onOpenRentals() : onOpenApp(i.app))}
                  className="flex w-full cursor-pointer items-start gap-3 rounded-lg border border-border bg-panel-2 px-3 py-2.5 text-left transition-colors hover:border-border-strong hover:bg-hover"
                >
                  {view ? (
                    <img src={view.icon} alt="" draggable={false} className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
                  ) : (
                    <span className="size-10 shrink-0 rounded-lg border border-border bg-panel-2" />
                  )}
                  <span className="min-w-0 flex-1">
                    <span className="flex items-center justify-between gap-3">
                      <span className="min-w-0 truncate text-xs text-muted">{name}</span>
                      <span className={cn('flex shrink-0 items-center gap-1 text-xs font-medium', TONE[result.tone])}>
                        <Icon className="size-3.5" />
                        {result.word}
                      </span>
                    </span>
                    <span className="mt-0.5 flex items-center gap-2">
                      <span className="min-w-0 truncate text-[13px] font-medium text-text">{itemTitle(i, name)}</span>
                      {fresh.current.has(i.id) && <Badge tone="accent" className="bg-panel">New</Badge>}
                    </span>
                    <span className="mt-0.5 block text-xs text-faint tabular-nums">{detailParts(i, now).join(' · ')}</span>
                  </span>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </Dialog>
  )
}
