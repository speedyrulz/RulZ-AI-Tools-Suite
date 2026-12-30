import type { RentalView } from '@shared/rental'
import type { ReactNode } from 'react'
import { AlertTriangle, ExternalLink, FileText, Play, RefreshCw, Square, Trash2 } from 'lucide-react'
import {
  LIVE_PHASES,
  clockTime,
  diskPriceUnknown,
  dollars,
  duration,
  perHour,
  phaseView,
  stepFraction
} from '../../lib/rental'
import { useRental } from '../../stores/rental'
import { Button, Card, ProgressBar, Spinner } from '../ui'
import { ToneBadge } from './PhaseBadge'
import { useNow } from './useNow'

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div>
      <div className="text-xs text-faint">{label}</div>
      <div className="text-[13px] font-medium tabular-nums">{children}</div>
    </div>
  )
}

/** The time left until the rental stops itself, from the clock `now`. */
export function limitLines(r: RentalView, now: number): { left: string; at: string; guard: string | null } | null {
  if (r.stopsAt === null) return null
  const live = LIVE_PHASES.includes(r.phase)
  if (!live) return null
  return {
    left: r.stopsAt <= now ? 'It is being stopped now' : `It stops itself in ${duration(r.stopsAt - now)}`,
    at: `at ${clockTime(r.stopsAt)}`,
    guard: r.selfStopArmed ? 'The rental itself holds this limit, also when RulZ Render is closed.' : 'RulZ Render stops it at the limit, but only while the app runs.'
  }
}

/** What the rental is and costs now, with the buttons its phase allows. `now` is the clock, so the countdown is a plain value. */
export function StatusView({ r, now, busy, actionError, handlers }: {
  r: RentalView
  now: number
  busy: string | null
  actionError: { action: string; text: string } | null
  handlers: StatusHandlers
}) {
  const phase = phaseView(r)
  const frac = stepFraction(r.step)
  const lim = limitLines(r, now)
  const working = busy !== null
  const live = LIVE_PHASES.includes(r.phase)
  const stopped = r.phase === 'stopped'
  const ending = r.phase === 'ending'
  const searching = r.phase === 'settling' || r.phase === 'unresolved'
  const err = (a: string): string | null => (actionError?.action === a ? actionError.text : null)
  return (
    <Card
      title={`Rental ${r.gpuName}`.trim()}
      description={`Machine ${r.machineId > 0 ? r.machineId : 'not reported'}${r.geolocation ? `, ${r.geolocation}` : ''}`}
      actions={<ToneBadge tone={phase.tone} label={phase.label} busy={phase.busy} />}
    >
      <div className="space-y-4">
        {r.step && (
          <div className="space-y-1.5">
            <p className="text-[13px]" aria-live="polite">
              {r.step.text}
            </p>
            {frac !== null && <ProgressBar value={frac} label={r.step.text} />}
          </div>
        )}
        {r.error && (
          <div role="alert" className="flex items-start gap-2 rounded-lg border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" aria-hidden />
            <span>{r.error}</span>
          </div>
        )}

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Fact label="Cost so far (estimate)">{dollars(r.spentDollars)}</Fact>
          <Fact label={stopped ? 'Disk costs per hour' : 'Per hour now'}>{diskPriceUnknown(r) ? 'Unknown' : perHour(r.dollarsPerHour)}</Fact>
          <Fact label="Limits">
            {r.limits.hours} h or {dollars(r.limits.dollars)}
          </Fact>
          <Fact label="Stops itself">{lim ? lim.at : '-'}</Fact>
        </div>
        {lim && (
          <div className="space-y-0.5 text-[13px]">
            <p className="font-medium tabular-nums" aria-live="off">
              {lim.left}
            </p>
            {lim.guard && <p className="text-xs text-muted">{lim.guard}</p>}
          </div>
        )}
        {stopped && !r.gone && (
          <p className="text-[13px] text-muted">
            It is stopped, but its disk {diskPriceUnknown(r) ? 'keeps costing money' : `costs ${perHour(r.dollarsPerHour)} per hour`} until you destroy it. Your prompts and LoRAs are still on it.
          </p>
        )}
        {ending && <p className="text-[13px] text-muted">Waiting for vast.ai to confirm. Until then it may still cost money.</p>}
        {r.phase === 'settling' && <p className="text-[13px] text-muted">The answer of vast.ai was not clear, so RulZ Render looks for the rental on your account. Nothing is rented a second time.</p>}
        {r.phase === 'unresolved' && (
          // the problem box above already says that none was found, and where to look
          <p className="text-[13px] text-muted">
            {r.error ? (
              'If the rental does exist, it is costing money.'
            ) : (
              <>RulZ Render found nothing named {r.label} on your account. Look on vast.ai&apos;s site: if there is such a rental, it is costing money.</>
            )}
          </p>
        )}
        {r.hostKeyChanged && (
          <p className="text-[13px] text-warn-text">The rental answers with a different key than before. If you just restarted it, that is expected: use Forget host key. If not, do not go on.</p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {searching && (
            <Button disabled={working} onClick={handlers.checkAgain}>
              {busy === 'check' ? <Spinner size={14} /> : <RefreshCw size={14} />}
              Check again
            </Button>
          )}
          {r.phase === 'unresolved' && (
            <Button disabled={working} onClick={handlers.dismiss}>
              Dismiss
            </Button>
          )}
          {live && (
            <Button disabled={working} onClick={handlers.stop}>
              {busy === 'stop' ? <Spinner size={14} /> : <Square size={14} />}
              Stop
            </Button>
          )}
          {stopped && !r.gone && (
            <Button disabled={working} onClick={handlers.start}>
              {busy === 'start' ? <Spinner size={14} /> : <Play size={14} />}
              Start
            </Button>
          )}
          {r.canRetry && (
            <Button disabled={working} onClick={handlers.retry}>
              {busy === 'retry' ? <Spinner size={14} /> : <RefreshCw size={14} />}
              Try again
            </Button>
          )}
          {r.hostKeyChanged && (
            <Button disabled={working} onClick={handlers.forget}>
              Forget host key
            </Button>
          )}
          {live && (
            <Button disabled={working} onClick={handlers.limits}>
              Change limits
            </Button>
          )}
          {r.phase === 'ready' && (
            <Button disabled={working} onClick={handlers.models}>
              Add models
            </Button>
          )}
          {!searching && r.phase !== 'renting' && !(ending && r.endAction === 'destroy') && (
            <Button variant="danger" disabled={working} onClick={handlers.destroy}>
              {busy === 'destroy' ? <Spinner size={14} /> : <Trash2 size={14} />}
              Destroy
            </Button>
          )}
        </div>
        {(err('stop') || err('destroy')) && (
          <p role="alert" className="text-xs text-danger-text">
            {err('stop') ?? err('destroy')}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
          {r.machineId > 0 && (
            <Button size="sm" variant="ghost" disabled={working} onClick={handlers.ignore}>
              Ignore this machine
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={handlers.openVast}>
            <ExternalLink size={14} />
            Open vast.ai
          </Button>
          <Button size="sm" variant="ghost" onClick={handlers.log}>
            <FileText size={14} />
            Log
          </Button>
        </div>
      </div>
    </Card>
  )
}

export interface StatusHandlers {
  stop: () => void
  destroy: () => void
  start: () => void
  retry: () => void
  forget: () => void
  limits: () => void
  models: () => void
  ignore: () => void
  openVast: () => void
  log: () => void
  checkAgain: () => void
  dismiss: () => void
}

export function StatusCard({ rental }: { rental: RentalView }) {
  const now = useNow(1000)
  const busy = useRental((s) => s.busy)
  const actionError = useRental((s) => s.actionError)
  const open = useRental((s) => s.openDialog)
  const handlers: StatusHandlers = {
    stop: () => open('stop'),
    destroy: () => open('destroy'),
    start: () => open('start'),
    retry: () => void useRental.getState().retry(),
    forget: () => open('forget'),
    limits: () => open('limits'),
    models: () => {
      void useRental.getState().loadChoices()
      open('models')
    },
    ignore: () => useRental.getState().openIgnore(),
    openVast: () => void useRental.getState().openVast(),
    log: () => void useRental.getState().openLog(),
    checkAgain: () => void useRental.getState().checkAgain(),
    dismiss: () => open('dismiss')
  }
  return <StatusView r={rental} now={now} busy={busy} actionError={actionError} handlers={handlers} />
}
