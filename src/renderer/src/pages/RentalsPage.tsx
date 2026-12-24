import { AlertTriangle, ArrowLeft, Ban, CloudCog, ExternalLink, KeyRound, Loader2, RefreshCw, Settings, Star, Trash2, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import {
  creditLeft,
  LOW_CREDIT_ADVICE,
  lowCreditLine,
  VAST_INSTANCES_URL,
  type DestroyOutcome,
  type RentalsState,
  type RentalView
} from '@shared/rentals'
import { DestroyRentalDialog, ToneStatus } from '../components/DestroyRentalDialog'
import { Badge, Button } from '../components/ui'
import { errorMessage, invoke, on } from '../lib/api'
import { openLink } from '../stores/apps'
import {
  ACCOUNT_LINE,
  acceptState,
  appName,
  costText,
  COST_TOOLTIP,
  countText,
  creditText,
  destroyNotice,
  duration,
  gpuLabel,
  headerText,
  idleText,
  isDestroying,
  labelText,
  listTimeText,
  outcomeInfo,
  outcomeKey,
  pageMode,
  priceText,
  runningFor,
  sortRentals,
  statusInfo,
  stoppedText,
  totals,
  utilText
} from '../lib/rentals'

const clock = (ms: number): string => new Date(ms).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })

/** The outcome notice the user closed. Outside the page, so that it stays closed when the page is left and opened again. */
let dismissedOutcome: string | null = null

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
  list,
  destroying,
  marksReady,
  pending,
  onIgnore,
  onDestroy
}: {
  r: RentalView
  now: number
  /** The list this row is from: its time, and whether it is an old one. */
  list: { at: number | null; stale: boolean }
  /** A Destroy is under way for it. */
  destroying: boolean
  /** The favorite / ignored lists were read, so Ignore can be trusted. */
  marksReady: boolean
  pending: boolean
  onIgnore: (r: RentalView) => void
  onDestroy: (r: RentalView) => void
}) {
  const st = statusInfo(r.status)
  const up = runningFor(r.startedAt, now)
  const cost = costText(r)
  const idle = idleText(r, list)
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
          {/* Not red: the one red button is in the dialog, where the Destroy is confirmed. */}
          <Button size="sm" variant="secondary" disabled={destroying} onClick={() => onDestroy(r)}>
            {destroying ? <Loader2 className="size-3.5 animate-spin" /> : <Trash2 className="size-3.5" />}
            {destroying ? 'Destroying…' : 'Destroy…'}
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
        <Field label="Price">{priceText(r)}</Field>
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
      {idle && (
        <p className="mt-3 flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/10 px-3 py-2 text-[13px] text-warn-text" role="status">
          <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
          <span>
            <span className="font-medium">Possibly idle.</span> {idle}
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

/** How the last Destroy ended, until it is dismissed: the dialog that asked for it may be gone (a reload, say). */
function OutcomeNotice({ o, onDismiss }: { o: DestroyOutcome; onDismiss: () => void }) {
  const info = outcomeInfo(o.result.outcome)
  return (
    <section
      className="mt-6 flex items-start gap-3 rounded-xl border border-border bg-panel px-5 py-4 text-[13px] text-muted"
      aria-label="Result of the last Destroy"
      aria-live="polite"
    >
      <div className="min-w-0 flex-1 space-y-1">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <ToneStatus tone={info.tone} word={info.word} />
          <span className="text-text tabular-nums">Instance {o.id}</span>
          {o.label && <span className="font-mono text-[12px] break-all text-faint">{o.label}</span>}
          <span className="text-[12px] text-faint tabular-nums">{clock(o.at)}</span>
        </p>
        <p>{o.result.message}</p>
      </div>
      <Button size="sm" variant="secondary" onClick={onDismiss}>
        <X className="size-3.5" /> Dismiss
      </Button>
    </section>
  )
}

export function RentalsPage({ onBack, onOpenSettings }: { onBack: () => void; onOpenSettings: () => void }) {
  const [state, setState] = useState<RentalsState | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [destroyId, setDestroyId] = useState<number | null>(null)
  /** The open dialog has sent its Destroy, so it shows the outcome. */
  const [dialogSent, setDialogSent] = useState(false)
  const [dismissed, setDismissed] = useState(dismissedOutcome)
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
  const head = useMemo(() => headerText(state?.rentals ? totals(state.rentals) : null), [state?.rentals])
  const outcome = destroyNotice(state, dismissed, dialogSent ? destroyId : null)
  const busy = refreshing || !!state?.loading
  const left = state?.rentals && state.credit !== null ? creditLeft(state.credit, state.rentals) : null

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
            {state?.rentals && <div className="text-[13px] text-muted tabular-nums">{creditText(state.credit, state.rentals)}</div>}
            <div className="mt-0.5 text-[12px] text-faint tabular-nums">
              {state?.rentals ? `${countText(state.rentals.length)} · Read ${listTimeText(state.at, now, clock)}` : 'Not read yet'}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="secondary" disabled={busy || mode.kind === 'no-key'} onClick={refresh}>
              {busy ? <Loader2 className="size-4 animate-spin" /> : <RefreshCw className="size-4" />}
              {busy ? 'Reading…' : 'Refresh'}
            </Button>
            <Button variant="secondary" onClick={() => openLink(VAST_INSTANCES_URL)}>
              <ExternalLink className="size-4" /> Open vast.ai
            </Button>
          </div>
        </section>

        {left?.low && !mode.stale && (
          <Notice icon={<AlertTriangle />}>
            <p className="font-medium text-warn-text">{lowCreditLine(left)}</p>
            <p className="mt-0.5">{LOW_CREDIT_ADVICE}</p>
          </Notice>
        )}

        {outcome && (
          <OutcomeNotice
            o={outcome}
            onDismiss={() => {
              dismissedOutcome = outcomeKey(outcome)
              setDismissed(dismissedOutcome)
            }}
          />
        )}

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
                {mode.none ? 'What is below' : 'The list below'} is from the last time it was read, at {clock(state.at)} ({duration(now - state.at)} ago). It
                may be out of date.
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

        {mode.none && (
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
                list={{ at: state?.at ?? null, stale: mode.stale }}
                destroying={isDestroying(state, r.id)}
                marksReady={!state?.listError}
                pending={pending.has(r.id)}
                onIgnore={ignore}
                onDestroy={(x) => {
                  setDialogSent(false)
                  setDestroyId(x.id)
                }}
              />
            ))}
          </ul>
        )}
      </div>

      {destroyId !== null && (
        <DestroyRentalDialog
          id={destroyId}
          onSend={() => setDialogSent(true)}
          onClose={(shown) => {
            // The dialog showed it already. An unclear one stays on the page: it still has to be checked on vast.ai.
            const last = state?.lastDestroy
            if (shown && last?.id === destroyId && last.result.outcome !== 'unclear') {
              dismissedOutcome = outcomeKey(last)
              setDismissed(dismissedOutcome)
            }
            setDestroyId(null)
            setDialogSent(false)
            // Whatever the answer, the list is read again so the page shows what is true now.
            if (shown) refresh()
          }}
        />
      )}
    </>
  )
}
