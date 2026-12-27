import { Check } from 'lucide-react'
import { APPROVAL_LEVELS } from '@shared/defaults'
import { CLOUD_BATCH_NOTE, CLOUD_NEVER_AUTO, CLOUD_NOTE, cloudText, RENTAL_NOTE, shortModelName as modelLabel } from '@shared/modes'
import type { ApprovalLevel, ModelInfo } from '@shared/types'
import { cn, formatTokens } from '../lib/format'
import { Badge, Select, Switch } from './ui'

export { modelLabel }

/** "on a rental", with its name and whether it is reconnecting, for a model that runs on a rented computer. */
export function rentalText(m: Pick<ModelInfo, 'rental'>): string {
  if (!m.rental) return ''
  return `on a rental${m.rental.label ? `: ${m.rental.label}` : ''}${m.rental.reconnecting ? ', reconnecting' : ''}`
}

export function ModelSelect({ label, models, value, onChange }: { label: string; models: ModelInfo[]; value: string; onChange: (id: string) => void }) {
  const sorted = [...models].sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.id.localeCompare(b.id))
  return (
    <Select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} className="h-10 text-sm">
      {!models.some((m) => m.id === value) && <option value={value}>{value ? modelLabel(value) : 'Choose a model'}</option>}
      {sorted.map((m) => (
        <option key={m.id} value={m.id}>
          {modelLabel(m.id)}
          {m.cloud ? `  (${cloudText(m)})` : m.rental
            ? `  (${rentalText(m)}${m.loadedContext ? `, ${formatTokens(m.loadedContext)} context` : ''})`
            : m.loaded
              ? `  (ready${m.loadedContext ? `, ${formatTokens(m.loadedContext)} context` : ''})`
              : ''}
        </option>
      ))}
    </Select>
  )
}

/** The warning under a rental's or an OpenRouter model: what leaves this computer. */
export function RentalNote({ model }: { model: Pick<ModelInfo, 'rental' | 'cloud'> | undefined }) {
  if (model?.cloud) {
    return (
      <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">
        <div className="mb-1 flex items-center gap-2">
          <Badge tone="warn">{cloudText(model)}</Badge>
        </div>
        {CLOUD_NOTE} {CLOUD_NEVER_AUTO}
      </div>
    )
  }
  if (!model?.rental) return null
  return (
    <div className="rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">
      <div className="mb-1 flex items-center gap-2">
        <Badge tone="warn">{rentalText(model)}</Badge>
      </div>
      {RENTAL_NOTE} It is never picked for you: only when you choose it.
    </div>
  )
}

/** The yes an unattended run needs when its model does not run on this computer: what leaves it, and the switch. */
export function OffMachineConsent({
  modelId,
  rental,
  cloud,
  what,
  checked,
  onChange
}: Pick<ModelInfo, 'rental' | 'cloud'> & { modelId: string; what: 'practice' | 'batch'; checked: boolean; onChange: (v: boolean) => void }) {
  const yes = cloud ? `Yes, run this ${what} on OpenRouter` : `Yes, run this ${what} on the rented computer`
  return (
    <div className="space-y-1.5 rounded-lg border border-warn/40 bg-warn/10 p-3 text-[13px]">
      <div>
        {cloud ? (
          <>
            <Badge tone="warn">{cloudText({ cloud })}</Badge> {modelLabel(modelId)} runs on OpenRouter. {CLOUD_BATCH_NOTE}
          </>
        ) : (
          <>
            <Badge tone="warn">{rentalText({ rental })}</Badge> {modelLabel(modelId)} runs on a rented computer. {RENTAL_NOTE.replace('This model runs on a rented computer. ', '')}
          </>
        )}
      </div>
      <label className="flex items-center gap-2">
        <Switch checked={checked} onCheckedChange={onChange} label={yes} /> {yes}
      </label>
    </div>
  )
}

export function ApprovalChooser({ value, onChange }: { value: ApprovalLevel; onChange: (v: ApprovalLevel) => void }) {
  return (
    <div className="grid gap-2">
      {APPROVAL_LEVELS.map((l) => (
        <button
          key={l.value}
          aria-pressed={value === l.value}
          onClick={() => onChange(l.value)}
          className={cn(
            'flex items-start gap-3 rounded-lg border px-3.5 py-3 text-left transition-colors',
            value === l.value ? 'border-accent bg-accent-soft/50' : 'border-border bg-panel-2 hover:border-accent/50'
          )}
        >
          <span
            className={cn(
              'mt-0.5 flex size-4.5 shrink-0 items-center justify-center rounded-full border',
              value === l.value ? 'border-accent bg-accent text-accent-fg' : 'border-border'
            )}
          >
            {value === l.value && <Check size={12} strokeWidth={3} />}
          </span>
          <span>
            <span className="block text-sm font-medium">
              {l.label}
              {l.value === 'balanced' && <span className="ml-1.5 text-xs font-normal text-faint">(recommended)</span>}
            </span>
            <span className="block text-[13px] text-muted">{l.hint}</span>
          </span>
        </button>
      ))}
    </div>
  )
}
