// What every control of the Train page reads: the draft, the settings list, what this machine offers. And the two
// small switches (on/off, tick) the controls and the composites share.
import { createContext, useContext, useEffect, useState } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import type { Layout } from './trainModel'
import type { Draft, Schema, TrainOptions } from './trainTypes'
import type { Mark } from './draftStore'

export interface TrainCtx {
  schema: Schema | null
  layout: Layout
  draft: Draft
  shown: Record<string, unknown>
  marks: Record<string, Mark[]>
  options: TrainOptions | null
  /** Keys the summary lists as the owner's changes. */
  changed: Set<string>
}

export const Ctx = createContext<TrainCtx | null>(null)

export function useTrain(): TrainCtx {
  const c = useContext(Ctx)
  if (!c) throw new Error('no Train context')
  return c
}

/** What a control shows: a change that waits or is on its way, else the draft's value. */
export const valueOf = (ctx: TrainCtx, k: string): unknown => (k in ctx.shown ? ctx.shown[k] : ctx.draft.values[k])

export function Switch({ on, onChange, label, disabled }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" className="rz-switch tf-switch" aria-checked={on} aria-label={label} disabled={disabled} onClick={() => onChange(!on)} />
  )
}

export function TickBox({ on, onChange, label, disabled }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" role="checkbox" className="rz-check__box tf-tick" aria-checked={on} aria-label={label} disabled={disabled} onClick={() => onChange(!on)}>
      {on && <I.Check className="rz-icon" aria-hidden />}
    </button>
  )
}

/**
 * A text, number or textarea box that keeps what is typed while it has the focus (a server answer never overwrites
 * it), tells the caller on every key, and asks the store to send what waits when it loses the focus.
 */
export function BufferedBox(props: {
  value: string
  onText: (text: string, badInput: boolean) => void
  label: string
  type?: 'text' | 'number'
  area?: boolean
  rows?: number
  disabled?: boolean
  placeholder?: string
  min?: number
  max?: number
  step?: number | 'any'
  mono?: boolean
  invalid?: boolean
  className?: string
}) {
  const [text, setText] = useState(props.value)
  const [focus, setFocus] = useState(false)
  useEffect(() => {
    if (!focus) setText(props.value)
  }, [props.value, focus])
  const common = {
    'aria-label': props.label,
    'aria-invalid': props.invalid || undefined,
    disabled: props.disabled,
    placeholder: props.placeholder,
    value: text,
    onFocus: () => setFocus(true),
    onBlur: () => {
      setFocus(false)
      void draftStore.flush()
    }
  }
  const cls = `rz-input ${props.area ? 'tf-area' : 'tf-in'}${props.mono ? ' tf-mono' : ''}${props.invalid ? ' tf-in--bad' : ''}${props.className ? ` ${props.className}` : ''}`
  if (props.area) {
    return <textarea className={cls} rows={props.rows ?? 3} {...common} onChange={(e) => { setText(e.target.value); props.onText(e.target.value, false) }} />
  }
  return (
    <input
      className={cls}
      type={props.type ?? 'text'}
      inputMode={props.type === 'number' ? 'decimal' : undefined}
      spellCheck={false}
      min={props.min}
      max={props.max}
      step={props.step}
      {...common}
      onChange={(e) => { setText(e.target.value); props.onText(e.target.value, e.target.validity.badInput) }}
    />
  )
}
