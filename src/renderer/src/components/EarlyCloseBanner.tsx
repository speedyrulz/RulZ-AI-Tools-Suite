import { AlertCircle, Loader2, Stethoscope, Wrench, X } from 'lucide-react'
import { useState } from 'react'
import type { CheckRow } from '@shared/maintenance'
import { earlyCloseText } from '@shared/running'
import type { AppView, ClosedEarly } from '@shared/types'
import { invoke } from '../lib/api'
import { Status } from '../pages/MaintenancePage'
import { act } from '../stores/apps'
import { Button } from './ui'

/**
 * The page's notice that the app closed right after starting, with what may help. The check's result is this banner's
 * own, so it goes away with the notice or the page, and an answer that comes after that is dropped.
 */
export function EarlyCloseBanner({ view, info, busy }: { view: AppView; info: ClosedEarly; busy: boolean }) {
  const { app, installed } = view
  const [checking, setChecking] = useState(false)
  const [row, setRow] = useState<CheckRow | null>(null)
  const source = app.install.kind === 'source'
  // The same action as the page menu's. For the other apps it installs the newest release, which a held app must not get.
  const canRepair = !!installed?.managed && (source || !view.held)

  const check = (): void => {
    setChecking(true)
    setRow(null)
    void act(async () => {
      try {
        setRow(await invoke('maintenance:checkOne', app.id))
      } finally {
        setChecking(false)
      }
    })
  }

  return (
    <div className="relative border-t border-accent/30 bg-banner px-7 py-3 text-[13px]">
      <div className="flex items-center gap-3">
        <AlertCircle className="size-4 shrink-0 text-danger" />
        <span className="min-w-0 flex-1 text-banner-text">{earlyCloseText(app.name, info)}</span>
        <Button size="sm" disabled={checking || busy} onClick={check}>
          {checking ? <Loader2 className="size-3.5 animate-spin" /> : <Stethoscope className="size-3.5" />} Check
        </Button>
        {canRepair && (
          <Button size="sm" disabled={busy} onClick={() => void act(() => invoke('apps:repair', app.id))}>
            <Wrench className="size-3.5" /> {source ? 'Repair' : 'Reinstall latest'}
          </Button>
        )}
        <Button size="sm" variant="ghost" className="px-2" title="Dismiss" onClick={() => void act(() => invoke('apps:dismissClosed', app.id))}>
          <X className="size-4" />
        </Button>
      </div>
      {row && (
        <div className="mt-2 pl-7" aria-live="polite">
          {row.level === 'ok' ? (
            <p className="text-muted">The check found no problem with its files or setup.</p>
          ) : (
            <ul className="space-y-1">
              {row.items.map((i, n) => (
                <li key={n} className="flex items-start gap-2">
                  <Status level={i.level} className="w-[92px] pt-px text-[12px]" />
                  <span className="min-w-0 flex-1 break-words text-muted">{i.text}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
