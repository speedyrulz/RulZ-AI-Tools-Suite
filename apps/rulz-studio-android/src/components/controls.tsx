import { Star } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { cn } from '../lib/format'
import { Input } from './ui'

// Small controls the screens share (the phone's versions of Studio's Card, Chip, Segmented, NumberInput).

export function Card({ title, actions, children, className }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn('rounded-2xl border border-border bg-panel p-4', className)}>
      {(title || actions) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h2 className="font-[family-name:var(--font-display)] text-[15px] font-semibold">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

/** One of a single choice, or with `toggle` a switch of its own. */
export function Chip({ active, onClick, children, title, disabled, toggle }: { active?: boolean; onClick?: () => void; children: ReactNode; title?: string; disabled?: boolean; toggle?: boolean }) {
  return (
    <button
      type="button"
      {...(toggle ? { 'aria-pressed': !!active } : { role: 'radio', 'aria-checked': !!active })}
      title={title}
      disabled={disabled}
      onClick={onClick}
      className={cn(
        'inline-flex h-9 items-center rounded-full border px-3.5 text-[13px] whitespace-nowrap transition-colors disabled:opacity-45',
        active ? 'border-accent/60 bg-panel bg-[linear-gradient(var(--accent-soft),var(--accent-soft))] text-accent-text' : 'border-border bg-panel-2 text-muted active:bg-hover'
      )}
    >
      {children}
    </button>
  )
}

export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div role="radiogroup" aria-label={label} className="flex flex-wrap gap-1.5">
      {options.map((o) => (
        <Chip key={o.value} active={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </Chip>
      ))}
    </div>
  )
}

/** A number box that applies its value when you leave it (or press Enter), so typing "12" never passes through "1". */
export function NumberInput({
  value,
  onCommit,
  min,
  max,
  step,
  ariaLabel,
  className
}: {
  value: number
  onCommit: (v: number) => void
  min?: number
  max?: number
  step?: number
  ariaLabel: string
  className?: string
}) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => setDraft(String(value)), [value])
  const commit = (): void => {
    const n = Number(draft.replace(',', '.'))
    if (draft.trim() === '' || !Number.isFinite(n)) return setDraft(String(value))
    const v = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n))
    onCommit(v)
    setDraft(String(v))
  }
  return (
    <Input
      aria-label={ariaLabel}
      inputMode={step !== undefined && !Number.isInteger(step) ? 'decimal' : 'numeric'}
      className={cn('tabular-nums', className)}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
    />
  )
}

/** The percent of running work: rounded down and at most 99, so 100% is never read early (the small addend keeps
 *  0.29 from reading 28). */
export const runningPercent = (value: number): number => Math.min(99, Math.floor(Math.max(0, value) * 100 + 1e-9))

/** Drawn only while the work runs; `label` says which work. */
export function ProgressBar({ value, label, className }: { value: number; label: string; className?: string }) {
  const pct = runningPercent(value)
  return (
    <div className={cn('h-1.5 w-full overflow-hidden rounded-full bg-track', className)} role="progressbar" aria-label={label} aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
    </div>
  )
}

export function EmptyState({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 px-6 py-12 text-center text-muted">
      {icon && <div className="text-faint">{icon}</div>}
      <p className="text-[16px] font-medium text-text">{title}</p>
      {children && <p className="max-w-xs text-[14px]">{children}</p>}
    </div>
  )
}

/** Five stars; tapping the current rating clears it. */
export function Stars({ value, onChange, size = 26, disabled }: { value: number; onChange?: (v: number) => void; size?: number; disabled?: boolean }) {
  return (
    <div role="radiogroup" aria-label="Rating" className="flex items-center">
      {[1, 2, 3, 4, 5].map((n) => (
        <button
          key={n}
          type="button"
          role="radio"
          aria-checked={value === n}
          aria-label={`${n} star${n === 1 ? '' : 's'}`}
          disabled={disabled || !onChange}
          onClick={() => onChange?.(value === n ? 0 : n)}
          className="inline-flex size-11 items-center justify-center rounded-full active:bg-hover disabled:pointer-events-none"
        >
          <Star size={size} className={n <= value ? 'fill-warn text-warn' : 'text-faint'} />
        </button>
      ))}
    </div>
  )
}
