import { AlertTriangle, ArrowLeft, Ban, CloudCog, ExternalLink, KeyRound, Loader2, RefreshCw, Settings, Star, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { VAST_INSTANCES_URL, type RentalsState, type RentalView } from '@shared/rentals'
import { DestroyRentalDialog, ToneStatus } from '../components/DestroyRentalDialog'
import { Badge, Button } from '../components/ui'
import { errorMessage, invoke, on } from '../lib/api'
import {
  ACCOUNT_LINE,
  acceptState,
  appName,
  costText,
  COST_TOOLTIP,
  countText,
  duration,
  gpuLabel,
  headerText,
  idleText,
  labelText,
  listTimeText,
  pageMode,
  rate,
  runningFor,
  sortRentals,
  statusInfo,
  stoppedText,
  totals,
  utilText
} from '../lib/rentals'

const clock = (ms: number): string => new Date(ms).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })

/** A clock that ticks every 30 seconds, so "running for" and "read 2 min ago" stay current. */
function useNow(): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 30_000)
    return () => window.clearInterval(t)
  }, [])
  return now
}

function Field({ label, children, title }: { label: string; children: ReactNode; title?: string }) {
  return (
    <div className="min-w-0" title={title}>
      <div className="text-[12px] text-faint">{label}</div>
      <div className="text-[13px] text-text tabular-nums">{children}</div>
    </div>
  )
}

function RentalRow({
  r,
  now,
  marksReady,
  pending,
  onIgnore,
  onDestroy
}: {
  r: RentalView
  now: number
  /** The favorite / ignored lists were read, so Ignore can be trusted. */
  marksReady: boolean
  pending: boolean
  onIgnore: (r: RentalView) => void
  onDestroy: (r: RentalView) => void
}) {
  const st = statusInfo(r.status)
  const up = runningFor(r.startedAt, now)
  const cost = costText(r)
  return (
    <li className="rounded-xl border border-border bg-panel px-5 py-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <h3 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{gpuLabel(r)}</h3>
        <ToneStatus tone={st.tone} word={st.word} />
        <span className="text-[12px] text-faint tabular-nums">Instance {r.id}</span>
        {r.mark === 'favorite' && (
          <Badge tone="ok" className="gap-1">
            <Star className="size-3" aria-hidden /> Favorite machine
          </Badge>
        )}
        {r.mark === 'ignored' && (
          <Badge className="gap-1">
            <Ban className="size-3" aria-hidden /> Ignored machine
          </Badge>
        )}
        <div className="flex-1" />
        <div className="flex items-center gap-2">
          {r.machineId !== 0 && (
            <Button
              size="sm"
              disabled={pending || !marksReady}
              title={
                marksReady
                  ? r.mark === 'ignored'
                    ? 'Lets the apps rent this machine again (the shared machine list)'
                    : 'The apps will not rent this machine again (the shared machine list). This instance keeps running.'
                  : 'The machine lists could not be read, so this is off'
              }
              onClick={() => onIgnore(r)}
            >
              {pending ? <Loader2 className="size-3.5 animate-spin" /> : <Ban className="size-3.5" />}
              {r.mark === 'ignored' ? 'Stop ignoring' : 'Ignore machine'}
            </Button>
          )}
          <Button size="sm" variant="danger" onClick={() => onDestroy(r)}>
            <Trash2 className="size-3.5" /> Destroy…
          </Button>
        </div>
      </div>

      <p className="mt-1 text-[13px] text-muted">
        {labelText(r)}
        {r.label && (
          <>
            {' '}
            <span className="font-mono text-[12px] text-faint">{r.label}</span>
          </>
        )}
        {r.app && <span className="sr-only"> ({appName(r.app)})</span>}
      </p>

      <div className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4">
        <Field label="Price">{r.billing ? `${rate(r.dollarsPerHour)} per hour` : r.storagePerHour === null ? 'disk price not reported' : `${rate(r.storagePerHour)} per hour (disk)`}</Field>
        <Field label={r.billing ? 'Running for' : 'Started'}>{up === null ? 'not reported' : r.billing ? up : `${up} ago`}</Field>
        <Field label="Cost" title={COST_TOOLTIP}>
          <span className="cursor-help underline decoration-dotted underline-offset-2">{cost ?? 'not reported'}</span>
        </Field>
        <Field label="GPU use">{utilText(r)}</Field>
      </div>

      {!r.billing && (
        <p className="mt-3 flex items-start gap-2 text-[13px] text-muted">
          <AlertTriangle className="mt-px size-4 shrink-0 text-warn-text" aria-hidden />
          <span>{stoppedText(r)}</span>
        </p>
      )}
      {r.idleSince !== null && (
        <p className="mt-3 flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[13px] text-warn-text" role="status">
          <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
          <span>
            <span className="font-medium">Possibly idle.</span> {idleText(r.idleSince, now)}
          </span>
        </p>
      )}
    </li>
  )
}

function Notice({ icon, children, actions }: { icon: ReactNode; children: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mt-6 flex flex-wrap items-center gap-3 rounded-xl border border-border bg-panel px-5 py-4" aria-live="polite">
      <span className="text-muted [&>svg]:size-5">{icon}</span>
      <div className="min-w-[240px] flex-1 text-[13px] text-muted">{children}</div>
      {actions}
    </div>
  )
}

export function RentalsPage({ onBack, onOpenSettings }: { onBack: () => void; onOpenSettings: () => void }) {
  const [state, setState] = useState<RentalsState | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [destroyId, setDestroyId] = useState<number | null>(null)
  const [pending, setPending] = useState<ReadonlySet<number>>(new Set())
  const [failed, setFailed] = useState<string | null>(null)
  const alive = useRef(true)
  const now = useNow()

  /** A state counts only when it is newer than the one shown, whichever way it came. */
  const apply = (s: RentalsState): void => setState((cur) => acceptState(cur, s))

  useEffect(() => {
    alive.current = true
    const off = on('rentals:changed', (s) => setState((cur) => acceptState(cur, s)))
    invoke('rentals:watch', true).then(
      (s) => {
        if (alive.current) setState((cur) => acceptState(cur, s))
      },
      (e: unknown) => {
        if (alive.current) setFailed(errorMessage(e))
      }
    )
    return () => {
      alive.current = false
      off()
      void invoke('rentals:watch', false).catch(() => undefined)
    }
  }, [])

  const refresh = (): void => {
    if (refreshing) return
    setRefreshing(true)
    invoke('rentals:refresh')
      .then(
        (s) => alive.current && apply(s),
        (e: unknown) => alive.current && toast.error(errorMessage(e))
      )
      .finally(() => alive.current && setRefreshing(false))
  }

  const ignore = (r: RentalView): void => {
    if (pending.has(r.id)) return
    setPending((p) => new Set(p).add(r.id))
    invoke('rentals:setIgnored', r.id, r.mark !== 'ignored')
      .then(
        (a) => {
          if (!alive.current) return
          if (a.ok) apply(a.value)
          else toast.error(a.message)
        },
        (e: unknown) => alive.current && toast.error(errorMessage(e))
      )
      .finally(() => {
        if (!alive.current) return
        setPending((p) => {
          const n = new Set(p)
          n.delete(r.id)
          return n
        })
      })
  }

  const mode = pageMode(state)
  const list = useMemo(() => (mode.showList && state?.rentals ? sortRentals(state.rentals) : []), [mode.showList, state?.rentals])
  const sum = useMemo(() => totals(list), [list])
  const head = headerText(sum)
  const busy = refreshing || !!state?.loading

  return (
    <>
      <div className="sticky top-0 z-20 border-b border-transparent bg-bg/90 backdrop-blur">
        <div className="mx-auto flex h-12 max-w-[1280px] items-center gap-3 px-8">
          <button
            onClick={onBack}
            title="Back to all apps (Esc)"
            className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 text-[13px] text-muted transition-colors hover:text-text"
          >
            <ArrowLeft className="size-4" /> All apps
          </button>
        </div>
      </div>
      <div className="mx-auto max-w-[1280px] px-8 pt-1 pb-16">
        <h1 className="font-[family-name:var(--font-display)] text-[28px] leading-tight font-bold tracking-tight">Rentals</h1>
        <p className="mt-1 text-[15px] text-muted">See what is rented on vast.ai, what it costs, and destroy an instance you no longer need.</p>
        <p className="mt-1 text-[13px] text-faint">{ACCOUNT_LINE}</p>

        <section className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-3 rounded-2xl border border-border bg-panel px-6 py-4">
          <span className="text-muted [&>svg]:size-5">
            <CloudCog />
          </span>
          <div className="min-w-[260px] flex-1">
            <div className="font-[family-name:var(--font-display)] text-lg font-semibold tabular-nums">{head.running}</div>
            {head.disks && <div className="text-[13px] text-muted tabular-nums">{head.disks}</div>}
            <div className="mt-0.5 text-[12px] text-faint tabular-nums">
              {state?.rentals ? `${countText(state.rentals.length)} · ` : ''}Read {listTimeText(state?.at ?? null, now, clock)}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="secondary" disabled={busy || mode.kind === 'no-key'} onClick={refresh}>
              {busy ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
              {busy ? 'Reading…' : 'Refresh'}
            </Button>
            <Button variant="secondary" onClick={() => void invoke('shell:openExternal', VAST_INSTANCES_URL)}>
              <ExternalLink className="size-4" /> Open vast.ai
            </Button>
          </div>
        </section>

        {failed && (
          <Notice icon={<AlertTriangle />}>
            <span className="text-danger-text">The launcher could not start watching the instances: {failed}</span>
          </Notice>
        )}

        {mode.kind === 'loading' && !failed && (
          <Notice icon={<Loader2 className="animate-spin text-accent" />}>Reading the instances from vast.ai…</Notice>
        )}

        {(mode.kind === 'no-key' || mode.kind === 'auth') && (
          <Notice
            icon={<KeyRound />}
            actions={
              <Button variant="primary" onClick={onOpenSettings}>
                <Settings className="size-4" /> Open Settings
              </Button>
            }
          >
            <p className="font-medium text-text">{mode.kind === 'no-key' ? 'No vast.ai key is saved on this PC' : 'vast.ai did not accept the key'}</p>
            <p className="mt-0.5">{state?.message ?? (mode.kind === 'no-key' ? 'Add one in Settings, Keys, to see your instances here.' : 'Check the key in Settings, Keys.')}</p>
          </Notice>
        )}

        {mode.kind === 'unreachable' && (
          <Notice icon={<AlertTriangle />}>
            <p className="font-medium text-warn-text">vast.ai could not be reached</p>
            <p className="mt-0.5">{state?.message ?? 'The list could not be read.'}</p>
            {mode.stale && state?.at != null ? (
              <p className="mt-0.5">
                The list below is the last one that was read, at {clock(state.at)} ({duration(now - state.at)} ago). It may be out of date.
              </p>
            ) : (
              <p className="mt-0.5">No list has been read yet, so nothing is shown.</p>
            )}
          </Notice>
        )}

        {state?.listError && (
          <Notice icon={<AlertTriangle />}>
            <span className="text-warn-text">
              The favorite and ignored machine lists could not be read: {state.listError} Marks are not shown, and Ignore machine is off.
            </span>
          </Notice>
        )}

        {mode.kind === 'none' && (
          <Notice icon={<CloudCog />}>
            <p className="font-medium text-text">No instances were found on this account</p>
            <p className="mt-0.5">Apps with their own vast.ai key may still have instances on another account.</p>
          </Notice>
        )}

        {mode.showList && (
          <ul className={mode.stale ? 'mt-4 space-y-3 opacity-70' : 'mt-4 space-y-3'} aria-label="Instances">
            {list.map((r) => (
              <RentalRow
                key={r.id}
                r={r}
                now={now}
                marksReady={!state?.listError}
                pending={pending.has(r.id)}
                onIgnore={ignore}
                onDestroy={(x) => setDestroyId(x.id)}
              />
            ))}
          </ul>
        )}
      </div>

      {destroyId !== null && (
        <DestroyRentalDialog
          id={destroyId}
          onClose={(shown) => {
            setDestroyId(null)
            // Whatever the answer, the list is read again so the page shows what is true now.
            if (shown) refresh()
          }}
        />
      )}
    </>
  )
}
