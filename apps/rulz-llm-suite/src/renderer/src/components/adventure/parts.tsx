import type { AdventureState } from '@shared/adventure'
import { cn } from '../../lib/format'
import { rovingKeys } from '../ui'
import { stateIsEmpty, statText } from '../../lib/adventure'

/** A row of buttons where one is chosen (passage length, number of choices, tabs). */
export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  label,
  disabled
}: {
  value: T
  options: { value: T; label: string }[]
  onChange: (v: T) => void
  label: string
  disabled?: boolean
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      onKeyDown={(e) => !disabled && rovingKeys(e, options.map((o) => o.value), value, onChange)}
      className="inline-flex rounded-lg border border-border bg-panel p-0.5"
    >
      {options.map((o) => (
        <button
          key={String(o.value)}
          role="radio"
          aria-checked={o.value === value}
          tabIndex={o.value === value ? 0 : -1}
          disabled={disabled}
          onClick={() => onChange(o.value)}
          className={cn(
            'h-7 rounded-md px-3 text-[13px] transition-colors disabled:opacity-45',
            o.value === value ? 'bg-hover font-medium text-text' : 'text-muted hover:text-text'
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** The tracked state of a passage, read only. */
export function StateView({ state }: { state: AdventureState }) {
  if (stateIsEmpty(state)) return <p className="text-[13px] text-faint">Nothing is tracked yet.</p>
  const stats = Object.entries(state.stats)
  return (
    <div className="space-y-4 text-[13px]">
      {state.inventory.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-semibold text-faint">Inventory</div>
          <ul className="space-y-0.5 text-body">
            {state.inventory.map((i) => (
              <li key={i}>{i}</li>
            ))}
          </ul>
        </div>
      )}
      {stats.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-semibold text-faint">Stats</div>
          <dl className="space-y-0.5">
            {stats.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3">
                <dt className="text-muted">{k}</dt>
                <dd className="text-body tabular-nums">{statText(v)}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      {state.flags.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-semibold text-faint">Flags</div>
          <ul className="space-y-0.5 text-body">
            {state.flags.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/**
 * Keyboard focus as the design guide draws it: the app-wide 2px accent outline, offset 2px (styles.css). Kept as a
 * name so the controls that use it say so.
 */
export const FOCUS = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'
