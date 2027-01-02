// What every control of the Train page reads: the draft, the settings list, what this machine offers. And the two
// small switches (on/off, tick) the controls and the composites share.
import { createContext, useContext, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { draftStore, type EstimatesState } from './trainData'
import { itemLabel, numText, readNumber, type Layout } from './trainModel'
import type { Draft, Schema, TrainOptions } from './trainTypes'
import type { Mark } from './draftStore'
import type { Conflicts } from './conflictsModel'

export interface TrainCtx {
  schema: Schema | null
  layout: Layout
  draft: Draft
  shown: Record<string, unknown>
  marks: Record<string, Mark[]>
  options: TrainOptions | null
  /** Keys the summary lists as the owner's changes. */
  changed: Set<string>
  /** Editors that hold text which was never sent: key to the setting's label (the store's `unsent`). */
  unsent: Record<string, string>
  /** How many times each key was reset (the store's `epochs`). */
  epochs: Record<string, number>
  /** Keys whose reset waits or is out (the store's `resetting`): their editors are switched off meanwhile. */
  resetting: Record<string, true>
  /** The summary panel's VRAM / Time / Disk lines (release 3b); a page that does not fetch them leaves it out. */
  estimates?: EstimatesState
  /** The settings that cannot be picked now (GET /train/conflicts, for this draft's rev only); a page that does not ask leaves it out: nothing is blocked. */
  conflicts?: Conflicts | null
  /** Changes and issues per section (the page counts them once); a page that does not count leaves it out. */
  counts?: Record<string, { changed: number; issues: number }>
}

export const Ctx = createContext<TrainCtx | null>(null)

export function useTrain(): TrainCtx {
  const c = useContext(Ctx)
  if (!c) throw new Error('no Train context')
  return c
}

/** What a control shows: a change that waits or is on its way, else the draft's value. */
export const valueOf = (ctx: TrainCtx, k: string): unknown => (k in ctx.shown ? ctx.shown[k] : ctx.draft.values[k])

/** A setting's key, in code style: what a control shows while the server gives it no label. */
export function KeyText({ k }: { k: string }) {
  return <code className="tf-key">{k}</code>
}

/**
 * An editor that keeps rows or text of its own says here that it holds something that was never sent (not valid yet):
 * Start and Add to queue then wait, with the setting's name in their reason. Off when it stops holding and when it goes.
 */
export function useHold(key: string, on: boolean): void {
  const ctx = useTrain()
  const owner = useRef({}).current
  const item = ctx.layout.byControl.get(key)
  const label = (item && itemLabel(item, ctx.schema, ctx.draft)) || key
  useEffect(() => {
    if (!on) return
    draftStore.hold(key, owner, true, label)
    return () => draftStore.hold(key, owner, false, label)
  }, [key, on, label, owner])
}

/** The setting's label for the "Fix <label> first" text. */
function useHeldLabel(key: string): string {
  const ctx = useTrain()
  const item = ctx.layout.byControl.get(key)
  return (item && itemLabel(item, ctx.schema, ctx.draft)) || key
}

/**
 * An editor with rows of its own: while they are not valid (`unsent`) they live in the store beside the hold, so they
 * outlast the editor (a closed card, a left section). The next editor of the key starts from `draftStore.keptRows(key)`.
 * They leave the store when they are valid again, on a reset, or when the setting is greyed out; unmounting does not.
 */
export function useKeepRows(key: string, unsent: boolean, rows: unknown): void {
  const label = useHeldLabel(key)
  // the entry carries this editor's token: another editor of the key clearing its own (valid) rows leaves it alone, and an
  // editor that starts from the kept rows takes the entry over with its first write
  const owner = useRef({}).current
  useEffect(() => {
    draftStore.keepRows(key, label, unsent ? rows : null, owner)
  }, [key, label, unsent, rows, owner])
}

/** Runs `retake` when the setting was reset (its "yours" mark, the summary's reset): the editor takes the server's rows. */
export function useReset(key: string, retake: () => void): void {
  const epoch = useTrain().epochs[key] ?? 0
  const seen = useRef(epoch)
  const fn = useRef(retake)
  fn.current = retake
  useEffect(() => {
    if (seen.current === epoch) return
    seen.current = epoch
    fn.current()
  }, [epoch])
}

export function Switch({ on, onChange, label, disabled, describedBy }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean; describedBy?: string }) {
  return (
    <button type="button" role="switch" className="rz-switch tf-switch" aria-checked={on} aria-label={label} aria-describedby={describedBy} aria-disabled={disabled || undefined} disabled={disabled} onClick={() => onChange(!on)} />
  )
}

export function TickBox({ on, onChange, label, disabled, describedBy }: { on: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean; describedBy?: string }) {
  return (
    <button type="button" role="checkbox" className="rz-check__box tf-tick" aria-checked={on} aria-label={label} aria-describedby={describedBy} aria-disabled={disabled || undefined} disabled={disabled} onClick={() => onChange(!on)}>
      {on && <I.Check className="rz-icon" aria-hidden />}
    </button>
  )
}

/**
 * A text, number or textarea box that keeps what is typed while it has the focus (a server answer never overwrites
 * it), tells the caller on every key, and asks the store to send what waits when it loses the focus. A number box is a
 * text box with the number keyboard: the browser's own number box drops a comma without a word ("2,5" became 25). The
 * up and down arrows still step it.
 */
export function BufferedBox(props: {
  value: string
  onText: (text: string) => void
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
  /** The ids of the texts that describe this box (its hint, note, or the reason it is invalid). */
  describedBy?: string
  /** The box showed the saved value again (it lost the focus, or the value changed): what it held was given up. */
  onRevert?: () => void
  /** Enter was pressed in a one-line box. */
  onEnter?: () => void
}) {
  const [text, setText] = useState(props.value)
  const [focus, setFocus] = useState(false)
  const revert = useRef(props.onRevert)
  revert.current = props.onRevert
  // a box that is switched off loses the focus (the browser takes it away): what it holds is the saved value again
  useEffect(() => {
    if (props.disabled) setFocus(false)
  }, [props.disabled])
  useEffect(() => {
    if (focus) return
    setText(props.value)
    revert.current?.()
  }, [props.value, focus])
  const common = {
    'aria-label': props.label,
    'aria-describedby': props.describedBy,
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
  const type = (t: string) => {
    setText(t)
    props.onText(t)
  }
  const arrow = (dir: 1 | -1) => {
    const step = typeof props.step === 'number' ? props.step : 1
    const now = readNumber(text)
    const from = 'value' in now ? now.value ?? (Number(props.placeholder) || 0) : null
    if (from != null) type(numText(Number(Math.min(props.max ?? Infinity, Math.max(props.min ?? -Infinity, from + dir * step)).toPrecision(12))))
  }
  const cls = `rz-input ${props.area ? 'tf-area' : 'tf-in'}${props.mono ? ' tf-mono' : ''}${props.invalid ? ' tf-in--bad' : ''}${props.className ? ` ${props.className}` : ''}`
  if (props.area) {
    return <textarea className={cls} rows={props.rows ?? 3} {...common} onChange={(e) => type(e.target.value)} />
  }
  return (
    <input
      className={cls}
      type="text"
      inputMode={props.type === 'number' ? 'decimal' : undefined}
      spellCheck={false}
      min={props.min}
      max={props.max}
      step={props.step}
      {...common}
      onKeyDown={(e) => {
        if (e.key === 'Enter' && props.onEnter) {
          e.preventDefault()
          props.onEnter()
        } else if (props.type === 'number' && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
          e.preventDefault()
          arrow(e.key === 'ArrowUp' ? 1 : -1)
        }
      }}
      onChange={(e) => type(e.target.value)}
    />
  )
}
