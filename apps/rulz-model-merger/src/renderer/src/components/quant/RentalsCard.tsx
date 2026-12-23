import { AlertTriangle, Loader2, RefreshCw, Trash2 } from 'lucide-react'
import { useState } from 'react'
import type { QuantOpenRental, QuantRentals, QuantRentalInstance } from '@shared/quant'
import { cn } from '../../lib/format'
import { destroyConfirmText, dismissConfirmText, formatUsd, machineText, rentalsHaveNews, rentalStateLabel, rentalStateTone, VAST_CONSOLE_URL } from '../../lib/quantVast'
import { machineKey, useRentals } from '../../stores/quantRentals'
import { Badge, Button, Card, Dialog, StatusChip } from '../ui'

/** Said while a machine is being destroyed: vast.ai can take a while to confirm it. */
export const DESTROYING_TEXT = 'Destroying the machine. This can take up to ten minutes.'
/** Said above the machines of other copies of the app. */
export const STRANGERS_TEXT = 'These machines carry a label of this app, but this copy of the app has no record of them. Another copy of the app may own them, so this copy does not offer to destroy them.'

function ConsoleLink() {
  return (
    <a className="text-[13px] text-accent-text underline" href={VAST_CONSOLE_URL} target="_blank" rel="noreferrer">
      Open the vast.ai console
    </a>
  )
}

/** The question before a machine is destroyed. */
export function DestroyDialog({ open, onOpenChange, machineId, label, onConfirm }: { open: boolean; onOpenChange: (open: boolean) => void; machineId: number; label: string; onConfirm: () => void }) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={`Destroy machine ${machineId}?`}
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Keep it</Button>
          <Button variant="danger" onClick={onConfirm}>
            <Trash2 size={14} />
            Destroy it now
          </Button>
        </>
      }
    >
      <p className="text-[13px] text-muted">{destroyConfirmText(machineId, label)}</p>
    </Dialog>
  )
}

/** The question before the app stops watching a rental. */
export function DismissDialog({ open, onOpenChange, label, onConfirm }: { open: boolean; onOpenChange: (open: boolean) => void; label: string; onConfirm: () => void }) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Stop watching this rental?"
      footer={
        <>
          <Button onClick={() => onOpenChange(false)}>Cancel</Button>
          <Button variant="primary" onClick={onConfirm}>
            I checked the vast.ai console
          </Button>
        </>
      }
    >
      <p className="text-[13px] text-muted">{dismissConfirmText(label)}</p>
    </Dialog>
  )
}

interface RowProps {
  rental: QuantOpenRental
  /** Machines (machineKey) being destroyed from this window. */
  destroying: string[]
  dismissing: boolean
  asking: boolean
  onCheck: () => void
  onDestroy: (instanceId: number) => void
  onDismiss: () => void
}

/** One open rental. Everything it says comes from the main process; the buttons are there only when it allows them. */
export function RentalRow({ rental: r, destroying, dismissing, asking, onCheck, onDestroy, onDismiss }: RowProps) {
  const [askDestroy, setAskDestroy] = useState<QuantRentalInstance | null>(null)
  const [askDismiss, setAskDismiss] = useState(false)
  const tone = rentalStateTone(r.state)
  const alive = r.state === 'alive'
  const working = r.machines.filter((m) => destroying.includes(machineKey(r.id, m.id)))
  return (
    <li className={cn('space-y-2 rounded-lg border p-3', alive ? 'border-danger-border bg-danger-bg' : 'border-border bg-panel-2')}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span className="text-[13px] font-medium break-all">{r.name}</span>
        <StatusChip tone={tone} label={rentalStateLabel(r.state)} />
      </div>
      <div className="flex flex-wrap gap-2">
        {r.gpuName && <Badge>{r.gpuName}</Badge>}
        {r.dph !== null && (
          <Badge>
            <span className="tabular-nums">${formatUsd(r.dph)} per hour</span>
          </Badge>
        )}
      </div>
      <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted tabular-nums">
        <span>Since {new Date(r.startedAt).toLocaleString()}</span>
        <span>Spend cap ${formatUsd(r.capUsd)}</span>
        <span>Time limit {r.maxHours} h</span>
        <span className="break-all">Label {r.label}</span>
      </p>
      {r.machines.length > 0 && (
        <ul className="space-y-0.5 text-xs text-muted tabular-nums">
          {r.machines.map((m) => (
            <li key={m.id}>{machineText(m)}</li>
          ))}
        </ul>
      )}
      <p className={cn('text-[13px] break-words', alive ? 'text-danger-text' : 'text-body')}>
        {alive && <AlertTriangle size={14} className="mr-1.5 mb-0.5 inline shrink-0" />}
        {r.text}
      </p>
      {working.length > 0 && (
        <p className="inline-flex items-center gap-2 text-[13px] text-muted">
          <Loader2 size={14} className="animate-spin" />
          {DESTROYING_TEXT}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button size="sm" disabled={asking} onClick={onCheck}>
          {asking ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
          Check again
        </Button>
        {r.canDestroy &&
          r.machines.map((m) => (
            <Button key={m.id} size="sm" variant="danger" disabled={working.some((w) => w.id === m.id)} onClick={() => setAskDestroy(m)}>
              <Trash2 size={14} />
              {r.machines.length > 1 ? `Destroy machine ${m.id} now` : 'Destroy it now'}
            </Button>
          ))}
        {r.canDismiss && (
          <Button size="sm" variant="ghost" disabled={dismissing} onClick={() => setAskDismiss(true)}>
            I checked the vast.ai console
          </Button>
        )}
      </div>
      {askDestroy && (
        <DestroyDialog
          open
          onOpenChange={(o) => !o && setAskDestroy(null)}
          machineId={askDestroy.id}
          label={r.label}
          onConfirm={() => {
            const id = askDestroy.id
            setAskDestroy(null)
            onDestroy(id)
          }}
        />
      )}
      <DismissDialog
        open={askDismiss}
        onOpenChange={setAskDismiss}
        label={r.label}
        onConfirm={() => {
          setAskDismiss(false)
          onDismiss()
        }}
      />
    </li>
  )
}

/** The card, from what the main process said. Null while there is nothing to show. */
export function RentalsCardView({ rentals, asking, destroying, dismissing, onCheck, onDestroy, onDismiss }: {
  rentals: QuantRentals | null
  asking: boolean
  destroying: string[]
  dismissing: string[]
  onCheck: () => void
  onDestroy: (rentalId: string, instanceId: number) => void
  onDismiss: (rentalId: string) => void
}) {
  if (!rentals || !rentalsHaveNews(rentals)) return null
  const busy = asking || rentals.checking
  return (
    <Card
      title="Rented machines"
      description="Machines this app rented from vast.ai that are not known to be gone. They cost money while they run."
      actions={
        rentals.open.length === 0 ? (
          <Button size="sm" disabled={busy} onClick={onCheck}>
            {busy ? <Loader2 size={14} className="animate-spin" /> : <RefreshCw size={14} />}
            Check again
          </Button>
        ) : undefined
      }
    >
      <div className="space-y-4">
        {rentals.problems.map((p, i) => (
          <p key={i} className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {p}
          </p>
        ))}
        {rentals.open.length > 0 && (
          <ul className="space-y-3">
            {rentals.open.map((r) => (
              <RentalRow
                key={r.id}
                rental={r}
                destroying={destroying}
                dismissing={dismissing.includes(r.id)}
                asking={busy}
                onCheck={onCheck}
                onDestroy={(instanceId) => onDestroy(r.id, instanceId)}
                onDismiss={() => onDismiss(r.id)}
              />
            ))}
          </ul>
        )}
        {rentals.strangers.length > 0 && (
          <div className="space-y-2">
            <div className="text-[13px] font-medium">Machines of another copy of the app?</div>
            <p className="text-xs text-faint">{STRANGERS_TEXT}</p>
            <ul className="space-y-1 text-xs text-muted tabular-nums">
              {rentals.strangers.map((s) => (
                <li key={s.id} className="break-all">
                  {machineText(s)}, label {s.label}
                </li>
              ))}
            </ul>
          </div>
        )}
        <ConsoleLink />
        <p className="text-xs text-faint">
          {rentals.checkedAt === null ? 'vast.ai has not been asked yet in this session.' : `vast.ai was last asked at ${new Date(rentals.checkedAt).toLocaleTimeString()}.`}
        </p>
      </div>
    </Card>
  )
}

/** Rented machines that are not known to be gone, on every tab of the Quantize page. Shown only when there is something to show. */
export function RentalsCard() {
  const rentals = useRentals((s) => s.rentals)
  const asking = useRentals((s) => s.asking)
  const destroying = useRentals((s) => s.destroying)
  const dismissing = useRentals((s) => s.dismissing)
  const check = useRentals((s) => s.check)
  const destroy = useRentals((s) => s.destroy)
  const dismiss = useRentals((s) => s.dismiss)
  return (
    <RentalsCardView
      rentals={rentals}
      asking={asking}
      destroying={destroying}
      dismissing={dismissing}
      onCheck={() => void check()}
      onDestroy={(rentalId, instanceId) => void destroy(rentalId, instanceId)}
      onDismiss={(rentalId) => void dismiss(rentalId)}
    />
  )
}
