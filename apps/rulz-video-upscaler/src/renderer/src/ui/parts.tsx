// Small parts that more than one page uses, in the guide's look.
import { useId, useRef, type CSSProperties, type KeyboardEvent, type ReactNode } from 'react'
import { Check, CircleAlert, CircleCheck, CircleX, LoaderCircle, type LucideIcon } from 'lucide-react'
import type { Tone } from '../lib/enginetext'

export interface Option<T extends string> {
  value: T
  title: string
  text?: ReactNode
  icon?: LucideIcon
  badge?: string
  /** Why it cannot be chosen now. Shown in place of the text. */
  off?: string | null
}

const STEP: Record<string, number> = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }

/** One choice out of a few. Tab reaches the chosen one, the arrow keys choose another. `looks`: they only go there, and Space or Enter chooses,
 *  for a choice that changes much. */
export function Options<T extends string>(props: { label: string; labelledBy?: string; value: T | null; options: Option<T>[]; row?: boolean; looks?: boolean; onPick(value: T): void }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  const can = props.options.filter((o) => !o.off)
  const tabStop = can.some((o) => o.value === props.value) ? props.value : (can[0]?.value ?? null)
  const onKey = (e: KeyboardEvent): void => {
    const by = STEP[e.key]
    if (!by || can.length === 0) return
    e.preventDefault()
    e.stopPropagation()
    const at = can.findIndex((o) => o.value === (e.target as HTMLElement).dataset.value)
    const next = can[(at + by + can.length) % can.length] as Option<T>
    if (!props.looks) props.onPick(next.value)
    box.current?.querySelector<HTMLElement>(`[data-value="${next.value}"]`)?.focus()
  }
  return (
    <div className={`vu-options${props.row ? ' vu-options--row' : ''}`} role="radiogroup" aria-label={props.labelledBy ? undefined : props.label} aria-labelledby={props.labelledBy} ref={box} onKeyDown={onKey}>
      {props.options.map((o) => {
        const Icon = o.icon
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            className="vu-option"
            data-value={o.value}
            aria-checked={o.value === props.value}
            aria-disabled={o.off ? true : undefined}
            tabIndex={o.value === tabStop ? 0 : -1}
            onClick={() => { if (!o.off) props.onPick(o.value) }}
          >
            {Icon && <Icon className="rz-icon vu-option__icon" aria-hidden />}
            <span className="vu-option__body">
              <span className="vu-option__title">{o.title}{o.badge && <span className="rz-badge rz-badge--warn">{o.badge}</span>}</span>
              {(o.off || o.text) && <span className="vu-option__text">{o.off ?? o.text}</span>}
            </span>
            {props.looks && o.value === props.value && <span className="vu-option__on"><Check className="rz-icon" aria-hidden /></span>}
          </button>
        )
      })}
    </div>
  )
}

/** A few short words side by side, one of them on. */
export function Segments<T extends string | number>(props: { label: string; value: T; options: readonly { value: T; label: string; icon?: LucideIcon }[]; onPick(value: T): void }): React.JSX.Element {
  return (
    <div className="rz-seg vu-seg" role="group" aria-label={props.label}>
      {props.options.map((o) => {
        const Icon = o.icon
        return (
          <button key={String(o.value)} type="button" className="rz-seg__b" aria-pressed={o.value === props.value} onClick={() => props.onPick(o.value)}>
            {Icon && <Icon className="rz-icon" aria-hidden />}
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

export function Slider(props: {
  label: string
  value: number
  min: number
  max: number
  step: number
  /** The value in words, beside the name. */
  text: string
  /** What the two ends stand for. */
  ends?: [string, string]
  hint?: string
  onChange(value: number): void
}): React.JSX.Element {
  const id = useId()
  const fill = props.max > props.min ? (props.value - props.min) / (props.max - props.min) : 0
  return (
    <div className="vu-field">
      <div className="vu-field__top">
        <label htmlFor={id}>{props.label}</label>
        <span className="vu-field__value">{props.text}</span>
      </div>
      <input
        id={id}
        type="range"
        className="vu-range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        aria-valuetext={props.text}
        aria-describedby={props.hint ? `${id}-h` : undefined}
        style={{ '--fill': `${fill * 100}%` } as CSSProperties}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
      {props.ends && <div className="vu-field__ends" aria-hidden><span>{props.ends[0]}</span><span>{props.ends[1]}</span></div>}
      {props.hint && <p className="vu-hint" id={`${id}-h`}>{props.hint}</p>}
    </div>
  )
}

export function Switch(props: { label: string; hint?: string; on: boolean; onChange(on: boolean): void }): React.JSX.Element {
  const id = useId()
  return (
    <div className="vu-switch">
      <span className="vu-grow">
        <label className="vu-switch__label" id={`${id}-l`} htmlFor={id}>{props.label}</label>
        {props.hint && <span className="vu-hint" id={`${id}-h`}>{props.hint}</span>}
      </span>
      <button type="button" id={id} role="switch" className="rz-switch" aria-checked={props.on} aria-labelledby={`${id}-l`} aria-describedby={props.hint ? `${id}-h` : undefined} onClick={() => props.onChange(!props.on)} />
    </div>
  )
}

const TONES: Record<Tone, { cls: string; icon: LucideIcon }> = {
  ok: { cls: 'ok', icon: CircleCheck },
  warn: { cls: 'warn', icon: CircleAlert },
  error: { cls: 'error', icon: CircleX },
  wait: { cls: 'wait', icon: LoaderCircle }
}

export function Status(props: { tone: Tone; busy?: boolean; children: ReactNode; role?: 'status' | 'alert' }): React.JSX.Element {
  const { cls, icon: Icon } = TONES[props.tone]
  return (
    <div className={`rz-status rz-status--${cls}`} role={props.role}>
      {(props.tone !== 'wait' || props.busy) && <Icon className={`rz-icon${props.busy ? ' vu-spin' : ''}`} aria-hidden />}
      <div className="vu-grow">{props.children}</div>
    </div>
  )
}

/** share: 0 to 1, or null while nobody knows how much there is to do. */
export function Progress(props: { label: string; share: number | null }): React.JSX.Element {
  const pct = props.share === null ? null : Math.min(100, Math.max(0, props.share * 100))
  return (
    <div className="rz-progress" role="progressbar" aria-label={props.label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct === null ? undefined : Math.floor(pct)}>
      <div className={`rz-progress__fill${pct === null ? ' rz-progress__fill--busy' : ''}`} style={pct === null ? undefined : { width: `${pct}%` }} />
    </div>
  )
}
