import { RENTAL_ASK_MINUTES, type RentalAsk, type RentalChoice, type RentalChoiceInfo, type RentalLimits, type RentalView } from '@shared/rental'
import { Copy } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { notifyError, notifyInfo } from '../../lib/notify'
import {
  LIMITS_HINT,
  choiceBlock,
  choiceKey,
  clockTime,
  dollars,
  duration,
  gbText,
  hoursText,
  minutesText,
  perHour,
  pickTotals
} from '../../lib/rental'
import { useRental, type RentDialogData, type RentalDialog } from '../../stores/rental'
import { Button, Checkbox, Dialog, Field, Input, Spinner } from '../ui'
import { LimitsFields } from './RentForm'
import { useNow } from './useNow'

const Lines = ({ children }: { children: ReactNode }) => <div className="space-y-2.5 text-[13px] text-body">{children}</div>

function Item({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[9.5rem_1fr] gap-3">
      <div className="text-faint">{label}</div>
      <div className="min-w-0 tabular-nums">{children}</div>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// Rent
// ---------------------------------------------------------------------------------------------
/** What the user is told before anything is rented. Every number comes from the offer and the estimate that are in the dialog. */
export function RentConfirmBody({ data }: { data: RentDialogData }) {
  const { offer, estimate, limits } = data
  return (
    <Lines>
      <Item label="Card">
        {offer.gpuName}, machine {offer.machineId > 0 ? offer.machineId : 'not reported'}
        {offer.geolocation ? `, ${offer.geolocation}` : ''}
      </Item>
      <Item label="Price">{perHour(offer.dollarsPerHour)} per hour while it runs, its disk included.</Item>
      <Item label="Downloads">
        {data.labels.join(', ')}
        {estimate ? (
          <>
            : {gbText(estimate.downloadBytes)}
            {estimate.downloadDollars === null ? ". The offer does not say what a download costs." : `, a download fee of about ${dollars(estimate.downloadDollars)}.`}
          </>
        ) : null}
      </Item>
      {estimate ? (
        <>
          <Item label="Set-up">{minutesText(estimate.setupMinutes)} before it can render.</Item>
          <Item label="First hour">About {dollars(estimate.firstHourDollars)}, set-up and downloads included.</Item>
          <Item label="Stops itself">
            After {limits.hours} {limits.hours === 1 ? 'hour' : 'hours'} or about {dollars(limits.dollars)}, whichever comes first: in {hoursText(estimate.stopsAfterHours)}.
          </Item>
        </>
      ) : data.estimateError ? (
        <p className="text-danger-text" role="alert">
          {data.estimateError}
        </p>
      ) : (
        <p className="flex items-center gap-2 text-muted">
          <Spinner size={14} /> Working out the set-up time and the cost
        </p>
      )}
      <p>The dollar limit is an estimate, not a guarantee. vast.ai&apos;s invoice counts.</p>
      <p>
        {offer.storageDollarsPerHour !== null
          ? `When it is stopped, its disk goes on costing ${perHour(offer.storageDollarsPerHour)} per hour until you destroy it.`
          : 'When it is stopped, its disk goes on costing money until you destroy it. The offer does not say how much.'}
      </p>
      <p className="rounded-lg border border-border bg-panel-2 p-3">
        Your prompts, the pictures you edit and the LoRAs you use are sent to that computer. It belongs to a stranger, not to you.
      </p>
    </Lines>
  )
}

function RentDialog({ data }: { data: RentDialogData }) {
  const close = useRental((s) => s.closeDialog)
  const confirm = useRental((s) => s.confirmRent)
  const busy = useRental((s) => s.busy)
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title="Rent this card?"
      footer={
        <>
          <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
          <Button variant="primary" disabled={!data.estimate || busy !== null} onClick={() => void confirm()}>
            Rent for {perHour(data.offer.dollarsPerHour)} per hour
          </Button>
        </>
      }
    >
      <RentConfirmBody data={data} />
    </Dialog>
  )
}

// ---------------------------------------------------------------------------------------------
// Stop, destroy, and the question that follows them
// ---------------------------------------------------------------------------------------------
export function StopBody({ rental }: { rental: RentalView | null }) {
  const disk = rental?.storageDollarsPerHour
  return (
    <Lines>
      <p>Stopping ends the hourly price of the card. You can start it again later.</p>
      <p>
        {disk != null ? `Its disk keeps costing ${perHour(disk)} per hour` : 'Its disk keeps costing money'} until you destroy the rental, and your prompts and LoRAs stay on it until then.
      </p>
    </Lines>
  )
}

export function DestroyBody({ rental }: { rental: RentalView | null }) {
  return (
    <Lines>
      {rental && (
        <p className="font-medium">
          Rental {rental.gpuName}, machine {rental.machineId > 0 ? rental.machineId : 'not reported'}
        </p>
      )}
      <p>This deletes the disk of the rental: the models, your LoRAs on it and anything that was not downloaded to this PC. Pictures already in your gallery stay.</p>
      <p className="font-medium">It cannot be undone.</p>
    </Lines>
  )
}

// ---------------------------------------------------------------------------------------------
// Limits (Start and Change limits)
// ---------------------------------------------------------------------------------------------
function LimitsDialog({ title, note, confirmLabel, initial, onConfirm, onClose }: {
  title: string
  note: string
  confirmLabel: string
  initial: RentalLimits
  onConfirm: (limits: RentalLimits) => void
  onClose: () => void
}) {
  const [limits, setLimits] = useState<RentalLimits>({ ...initial })
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={title}
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="secondary" onClick={() => onConfirm(limits)}>
            {confirmLabel}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <p className="text-[13px] text-body">{note}</p>
        <LimitsFields autoFocus limits={limits} onChange={(p) => setLimits((l) => ({ ...l, ...p }))} />
      </div>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------------------------
// Add models
// ---------------------------------------------------------------------------------------------
export function AddModelsBody({ infos, have, picked, hfTokenSet, onToggle }: {
  infos: RentalChoiceInfo[]
  have: RentalChoice[]
  picked: RentalChoice[]
  hfTokenSet: boolean
  onToggle: (c: RentalChoice) => void
}) {
  const haveKeys = new Set(have.map(choiceKey))
  const more = infos.filter((i) => !haveKeys.has(choiceKey(i)))
  const on = new Set(picked.map(choiceKey))
  const totals = pickTotals(infos, picked)
  if (more.length === 0) return <p className="text-[13px] text-muted">The rental already has every model.</p>
  return (
    <div className="space-y-3">
      <ul className="space-y-2">
        {more.map((i) => {
          const block = choiceBlock(i, hfTokenSet)
          return (
            <li key={choiceKey(i)} className="flex items-start justify-between gap-2 rounded-lg border border-border bg-panel-2 px-3 py-2">
              <div>
                <Checkbox checked={on.has(choiceKey(i)) && !block} disabled={block !== null} onChange={() => onToggle({ recipeId: i.recipeId, variantId: i.variantId })}>
                  {i.label}
                </Checkbox>
                {block && <p className="mt-1 pl-[26px] text-xs text-warn-text">{block}</p>}
              </div>
              <span className="text-[13px] text-muted tabular-nums">{gbText(i.bytes)}</span>
            </li>
          )
        })}
      </ul>
      <p className="text-[13px] font-medium tabular-nums">{picked.length === 0 ? 'Nothing chosen yet.' : `Up to ${gbText(totals.bytes)} to download`}</p>
      <p className="text-xs text-faint">Files the rental already has are not downloaded again. The download counts against the limit in dollars.</p>
    </div>
  )
}

function AddModelsDialog() {
  const infos = useRental((s) => s.choices)
  const loaded = useRental((s) => s.choicesLoaded)
  const rental = useRental((s) => s.state?.rental ?? null)
  const hf = useRental((s) => s.state?.keys.hfTokenSet ?? false)
  const close = useRental((s) => s.closeDialog)
  const confirm = useRental((s) => s.confirmAddModels)
  const [picked, setPicked] = useState<RentalChoice[]>([])
  const toggle = (c: RentalChoice): void =>
    setPicked((p) => (p.some((x) => choiceKey(x) === choiceKey(c)) ? p.filter((x) => choiceKey(x) !== choiceKey(c)) : [...p, c]))
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title="Add models"
      footer={
        <>
          <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
          <Button disabled={picked.length === 0} onClick={() => void confirm(picked)}>
            Add models
          </Button>
        </>
      }
    >
      {loaded ? (
        <AddModelsBody infos={infos} have={rental?.choices ?? []} picked={picked} hfTokenSet={hf} onToggle={toggle} />
      ) : (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Spinner size={14} /> Reading the list of models
        </p>
      )}
    </Dialog>
  )
}

// ---------------------------------------------------------------------------------------------
// The rest
// ---------------------------------------------------------------------------------------------
function IgnoreDialog({ machineId, gpu }: { machineId: number; gpu: string }) {
  const close = useRental((s) => s.closeDialog)
  const confirm = useRental((s) => s.confirmIgnore)
  const [note, setNote] = useState('')
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title="Ignore this machine?"
      footer={
        <>
          <Button onClick={close}>Cancel</Button>
          <Button variant="danger" onClick={() => void confirm(note)}>
            Ignore this machine
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <p className="text-[13px] text-body">
          Machine {machineId} ({gpu}) is not offered again, in any RulZ app, until you take it off the ignored list. This does <span className="font-medium">not</span> stop the rental: it goes
          on running and costing money until you stop or destroy it.
        </p>
        <Field label="Why? (for your own list)" hint="Slow downloads, a bad connection ...">
          <Input autoFocus aria-label="Note about this machine" maxLength={200} value={note} onChange={(e) => setNote(e.target.value)} />
        </Field>
      </div>
    </Dialog>
  )
}

export function LogBody({ lines }: { lines: string[] | null }) {
  if (lines === null) {
    return (
      <p className="flex items-center gap-2 text-[13px] text-muted">
        <Spinner size={14} /> Reading the log
      </p>
    )
  }
  if (lines.length === 0) return <p className="text-[13px] text-muted">The log is empty.</p>
  return <pre className="max-h-[50vh] overflow-auto rounded-lg border border-border bg-code-bg p-3 font-mono text-xs leading-5 whitespace-pre-wrap text-body">{lines.join('\n')}</pre>
}

function LogDialog({ lines }: { lines: string[] | null }) {
  const close = useRental((s) => s.closeDialog)
  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText((lines ?? []).join('\n'))
      notifyInfo('Copied the log')
    } catch {
      notifyError(new Error('The log could not be copied.'))
    }
  }
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title="Rental log"
      size="xl"
      footer={
        <>
          <Button disabled={!lines?.length} onClick={() => void copy()}>
            <Copy size={14} />
            Copy
          </Button>
          <Button onClick={close}>Close</Button>
        </>
      }
    >
      <LogBody lines={lines} />
    </Dialog>
  )
}

// ---------------------------------------------------------------------------------------------
// The ask: "The work on your rental is done"
// ---------------------------------------------------------------------------------------------
/** What happens when nobody answers, in words. */
export function askOutcome(ask: RentalAsk, storage: number | null, now: number): string {
  const when = `${clockTime(ask.actsAt)}, in ${duration(ask.actsAt - now)}`
  if (ask.action === 'destroy') return `Without an answer it is destroyed at ${when}. Every result is on this PC and checked.`
  const disk = storage != null ? `its disk keeps costing ${perHour(storage)} per hour` : 'its disk keeps costing money'
  const missing = ask.missing === 1 ? '1 result is' : `${ask.missing} results are`
  return `Without an answer it is stopped at ${when}, not destroyed, because ${missing} not safely on this PC yet. Then ${disk} until you destroy it.`
}

export function AskBody({ ask, storage, now }: { ask: RentalAsk; storage: number | null; now: number }) {
  return (
    <Lines>
      <p>Nothing is running on it and the jobs are done. It still costs money while it runs.</p>
      <p className="font-medium tabular-nums">{askOutcome(ask, storage, now)}</p>
      <p className="text-xs text-faint">RulZ Render asks for {RENTAL_ASK_MINUTES} minutes. You can close this window: the question stays on the Rental page.</p>
    </Lines>
  )
}

function AskDialog({ rental }: { rental: RentalView }) {
  const now = useNow(1000)
  const close = useRental((s) => s.closeAsk)
  const keep = useRental((s) => s.askKeep)
  const stop = useRental((s) => s.askStop)
  const destroy = useRental((s) => s.askDestroy)
  const busy = useRental((s) => s.busy)
  if (!rental.ask) return null
  return (
    <Dialog
      open
      onOpenChange={(o) => !o && close()}
      title="The work on your rental is done"
      footer={
        <>
          <Button disabled={busy !== null} onClick={() => void keep()}>
            Keep 1 more hour
          </Button>
          <Button disabled={busy !== null} onClick={() => void stop()}>
            Stop it
          </Button>
          <Button variant="danger" disabled={busy !== null} onClick={destroy}>
            Destroy it
          </Button>
        </>
      }
    >
      <AskBody ask={rental.ask} storage={rental.storageDollarsPerHour} now={now} />
    </Dialog>
  )
}

// ---------------------------------------------------------------------------------------------
// The host: mounted once in the App, so an ask or a question opens on any page
// ---------------------------------------------------------------------------------------------
function LimitsHost({ kind, rental }: { kind: 'start' | 'limits'; rental: RentalView | null }) {
  const close = useRental((s) => s.closeDialog)
  const start = useRental((s) => s.confirmStart)
  const set = useRental((s) => s.confirmLimits)
  const initial = rental?.limits ?? { hours: 4, dollars: 5 }
  if (kind === 'start') {
    return (
      <LimitsDialog
        title="Start the rental again"
        note={`It costs ${perHour(rental?.runningDollarsPerHour ?? 0)} per hour again once it runs. The limits count from now.`}
        confirmLabel="Start"
        initial={initial}
        onConfirm={(l) => void start(l)}
        onClose={close}
      />
    )
  }
  return (
    <LimitsDialog
      title="Change the limits"
      note={`The new limits count from now, not from when it was rented. ${LIMITS_HINT}`}
      confirmLabel="Change limits"
      initial={initial}
      onConfirm={(l) => void set(l)}
      onClose={close}
    />
  )
}

function SimpleDialog({ d, rental }: { d: Exclude<RentalDialog, RentDialogData | { kind: 'start' } | { kind: 'limits' } | { kind: 'models' } | { kind: 'ignore' } | { kind: 'log' }>; rental: RentalView | null }) {
  const close = useRental((s) => s.closeDialog)
  const stop = useRental((s) => s.confirmStop)
  const destroy = useRental((s) => s.confirmDestroy)
  const force = useRental((s) => s.confirmForce)
  const forget = useRental((s) => s.confirmForget)
  const dismiss = useRental((s) => s.confirmDismiss)
  const openVast = useRental((s) => s.openVast)
  switch (d.kind) {
    case 'stop':
      return (
        <Dialog
          open
          onOpenChange={(o) => !o && close()}
          title="Stop the rental?"
          footer={
            <>
              <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
              <Button onClick={() => void stop()}>Stop it</Button>
            </>
          }
        >
          <StopBody rental={rental} />
        </Dialog>
      )
    case 'destroy': {
      // The question was opened for one rental (d.label), and only that one is ever destroyed by it.
      const same = rental?.label === d.label
      return (
        <Dialog
          open
          onOpenChange={(o) => !o && close()}
          title="Destroy the rental?"
          footer={
            <>
              <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
              <Button variant="danger" disabled={!same} onClick={() => void destroy()}>
                Destroy it
              </Button>
            </>
          }
        >
          {same ? <DestroyBody rental={rental} /> : <p className="text-[13px] text-body">The rental this question was about is not there any more. Close this and look at the page.</p>}
        </Dialog>
      )
    }
    case 'force':
      return (
        <Dialog
          open
          onOpenChange={(o) => !o && close()}
          title={d.action === 'stop' ? 'Stop it anyway?' : 'Destroy it anyway?'}
          footer={
            <>
              <Button autoFocus data-autofocus onClick={close}>{d.action === 'stop' ? 'Keep it running' : 'Keep it'}</Button>
              <Button variant="danger" onClick={() => void force()}>
                {d.action === 'stop' ? 'Stop anyway' : 'Destroy anyway'}
              </Button>
            </>
          }
        >
          <Lines>
            <p>{d.message}</p>
          </Lines>
        </Dialog>
      )
    case 'forget':
      return (
        <Dialog
          open
          onOpenChange={(o) => !o && close()}
          title="Forget the host key?"
          footer={
            <>
              <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
              <Button variant="danger" onClick={() => void forget()}>
                Forget host key
              </Button>
            </>
          }
        >
          <Lines>
            <p>The rental answers with a different key than before. That happens after you restart it. Otherwise someone else may be answering.</p>
            <p className="font-medium">Only go on if you just restarted it.</p>
          </Lines>
        </Dialog>
      )
    case 'dismiss':
      return (
        <Dialog
          open
          onOpenChange={(o) => !o && close()}
          title="Dismiss this rent?"
          footer={
            <>
              <Button autoFocus data-autofocus onClick={close}>Cancel</Button>
              <Button variant="danger" onClick={() => void dismiss()}>
                Dismiss
              </Button>
            </>
          }
        >
          <Lines>
            <p>Dismiss it only when vast.ai&apos;s site shows no such rental. If there is one and you dismiss it here, it goes on costing money and RulZ Render no longer watches it.</p>
            <Button size="sm" onClick={() => void openVast()}>
              Open vast.ai
            </Button>
          </Lines>
        </Dialog>
      )
  }
}

export function RentalDialogs() {
  const dialog = useRental((s) => s.dialog)
  const rental = useRental((s) => s.state?.rental ?? null)
  const askOpen = useRental((s) => s.askOpen)
  return (
    <>
      {askOpen && rental?.ask && <AskDialog rental={rental} />}
      {dialog?.kind === 'rent' && <RentDialog data={dialog} />}
      {dialog && (dialog.kind === 'start' || dialog.kind === 'limits') && <LimitsHost kind={dialog.kind} rental={rental} />}
      {dialog?.kind === 'models' && <AddModelsDialog />}
      {dialog?.kind === 'ignore' && <IgnoreDialog machineId={dialog.machineId} gpu={dialog.gpu} />}
      {dialog?.kind === 'log' && <LogDialog lines={dialog.lines} />}
      {dialog && (dialog.kind === 'stop' || dialog.kind === 'destroy' || dialog.kind === 'force' || dialog.kind === 'forget' || dialog.kind === 'dismiss') && (
        <SimpleDialog d={dialog} rental={rental} />
      )}
    </>
  )
}
