// One component per control kind of the Train page, and the setting (an item of the settings model) that holds them:
// label, hint, the engine's note, the "yours" mark, and the reasons an answer gave.
import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import { PICK_KEYS } from './pickEvents'
import {
  controlKind, controlLabel, followsText, gpuLabel, emptyUses, isStepper, itemLabel, itemState, numText, numberRule, numberWhy, readNumber, sameValue, shortLabel, stepFloor, stepValue,
  toggleDevice,
  type Item
} from './trainModel'
import type { ControlSpec, OptionPair } from './trainTypes'
import { BufferedBox, KeyText, Switch, TickBox, useHold, useTrain, valueOf, type TrainCtx } from './trainCtx'
import {
  MAX_LINES, NOT_AVAILABLE, bareName, blockedOptions, conflictOf, splitReason, switchConflict,
  type Conflict, type OptionConflict
} from './conflictsModel'
import { findSetting, performJump } from './settingJump'
import { LinkBox } from './TrainLink'
import { BrowseButton } from './PathBrowse'
import { DriveLoraBox } from './DriveLibraryLora'
import { BlockPicker } from './BlockPicker'
import { InfoButton } from './InfoButton'
import { DatasetsBody, MergeBody, RaceBody, TargetsBody } from './TrainComposite'
import { REFS_KEYS, RefsFromDataset } from './RefsFromDataset'
import { RampArt, SCHEDULE_ART, ScheduleArt, canDrawSchedule, rampShare } from './SettingArt'

const GPU_KEYS = new Set(['device', 'text_encoder_device'])

// ---------------------------------------------------------------- the small parts

/**
 * A number setting: its box (with the stepper or the warm-up ramp where the page draws one) and, under it, what the box
 * will not take and why, or what an emptied box stands for. A text that is not taken is not sent; when the box loses the
 * focus it shows the saved value again, and the line says that the text was not used.
 */
function NumberControl({ k, value, spec, disabled, label, describedBy, drawn }: { k: string; value: unknown; spec?: ControlSpec; disabled: boolean; label: string; describedBy?: string; drawn?: boolean }) {
  const ctx = useTrain()
  const id = useId()
  const setting = ctx.layout.byControl.get(k)?.setting
  const rule = numberRule(k, setting, spec)
  /** What is wrong with the text in the box now. */
  const [bad, setBad] = useState<string | null>(null)
  /** The text the box gave up when it lost the focus, and why. */
  const [left, setLeft] = useState<string | null>(null)
  const typed = useRef<string | null>(null)
  /** The value when the box took the focus: the start of a refused text ("12" of "12.5") may have been sent already. */
  const before = useRef(value)
  const sent = useRef(false)
  useHold(k, bad != null)
  const uses = emptyUses(k, ctx.schema)
  // a loaded file can hold what the box would not take (never the app's own value: "0 = off" can sit under the lowest)
  const held = typeof value === 'number' && value !== uses
    ? numberWhy(value, rule) ?? ctx.draft.issues.find((i) => i.message.startsWith(`${k} `))?.message.replace(k, label) ?? null
    : null
  const why = bad ?? (disabled ? null : held)
  const line = why ?? left ?? (value == null && uses != null && !disabled ? `Empty: uses ${numText(uses)}.` : null)
  const box = (
    <BufferedBox
      type="number"
      label={label}
      describedBy={ids(describedBy, line != null && `${id}-e`)}
      value={numText(value)}
      disabled={disabled}
      invalid={why != null}
      min={spec?.min}
      max={spec?.max}
      step={spec?.step ?? 'any'}
      placeholder={spec?.placeholder ?? (uses == null ? undefined : numText(uses))}
      onRevert={() => {
        setBad(null)
        setLeft(typed.current)
        typed.current = null
      }}
      onText={(t) => {
        const r = readNumber(t, rule)
        setLeft(null)
        setBad('why' in r ? r.why : null)
        typed.current = 'why' in r ? `${t.trim() || 'That'} was not used. ${r.why}` : null
        if ('value' in r) draftStore.set(k, r.value, true)
        else if (sent.current) draftStore.set(k, before.current, true)
        sent.current = 'value' in r
      }}
    />
  )
  return (
    <div className="tf-num" onFocus={() => { before.current = value; sent.current = false }}>
      {drawn && k === 'warmup_steps' ? <div className="tf-warm">{box}<RampArt share={rampShare(value, valueOf(ctx, 'steps'))} /></div>
        : drawn && isStepper(setting, spec) ? <Stepper k={k} value={value} spec={spec} floor={stepFloor(setting, spec)} disabled={disabled} label={label}>{box}</Stepper>
          : box}
      {line != null && <p id={`${id}-e`} className={`tf-num__e${why != null || left != null ? ' tf-num__e--bad' : ''}`} role={left != null ? 'status' : undefined}>{line}</p>}
    </div>
  )
}

/**
 * A small whole number (trainModel's isStepper): the same box with one step down and one step up beside it. A step is
 * sent at once, like a switch; typing in the box works as in any number box.
 */
function Stepper({ k, value, spec, floor, disabled, label, children }: { k: string; value: unknown; spec?: ControlSpec; floor: number; disabled: boolean; label: string; children: ReactNode }) {
  const n = typeof value === 'number' ? value : null
  const down = stepValue(value, -1, spec, floor)
  const up = stepValue(value, 1, spec, floor)
  return (
    <div className="tf-step">
      <button type="button" className="tf-step__b" aria-label={`One less: ${label}`} disabled={disabled || (n != null && down === n)} onClick={() => draftStore.set(k, down)}><I.Minus className="rz-icon" aria-hidden /></button>
      {children}
      <button type="button" className="tf-step__b" aria-label={`One more: ${label}`} disabled={disabled || (n != null && up === n)} onClick={() => draftStore.set(k, up)}><I.Plus className="rz-icon" aria-hidden /></button>
    </div>
  )
}

function TextBox({ k, value, spec, disabled, label, mono, area, describedBy }: { k: string; value: unknown; spec?: ControlSpec; disabled: boolean; label: string; mono?: boolean; area?: boolean; describedBy?: string }) {
  return (
    <BufferedBox
      label={label}
      describedBy={describedBy}
      value={typeof value === 'string' ? value : value == null ? '' : String(value)}
      disabled={disabled}
      placeholder={spec?.placeholder}
      area={area}
      rows={spec?.rows}
      mono={mono}
      onEnter={PICK_KEYS.includes(k) ? () => { void draftStore.flush() } : undefined}
      onText={(t) => draftStore.set(k, t, true)}
    />
  )
}

/** The choices of a select or radio: the draft's own list (the model's refused choices already taken out), else none. */
function optionsOf(ctx: TrainCtx, k: string): OptionPair[] {
  const o = ctx.draft.fields[k]?.options ?? []
  if (GPU_KEYS.has(k) && ctx.options?.gpus.length) {
    const names = new Map(ctx.options.gpus.map((g) => [g.id, gpuLabel(g)]))
    return o.map(([v, l]) => [v, names.get(String(v)) ?? l] as OptionPair)
  }
  return o
}

function SelectBox({ k, value, options, disabled, label, describedBy, blocked }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string; describedBy?: string; blocked: OptionConflict[] }) {
  const at = options.findIndex((o) => sameValue(o[0], value))
  return (
    <select className="rz-select tf-in" aria-label={label} aria-describedby={describedBy} disabled={disabled} value={at < 0 ? -1 : at} onChange={(e) => { const o = options[Number(e.target.value)]; if (o && !conflictOf(blocked, o[0])) draftStore.set(k, o[0]) }}>
      {at < 0 && <option value={-1}>{value == null || value === '' ? 'Choose' : String(value)}</option>}
      {options.map((o, i) => {
        // a choice that cannot be picked now stays in the list, greyed out; the line under the select says why
        const no = !!conflictOf(blocked, o[0])
        return <option key={i} value={i} disabled={no}>{o[1]}{no ? NOT_AVAILABLE : ''}</option>
      })}
    </select>
  )
}

function MultiSelect({ k, value, options, disabled, label, describedBy }: { k: string; value: unknown[]; options: OptionPair[]; disabled: boolean; label: string; describedBy?: string }) {
  return (
    <div className="tf-multi" role="group" aria-label={label} aria-describedby={describedBy}>
      {options.map((o, i) => {
        const on = value.some((v) => sameValue(v, o[0]))
        const next = (add: boolean) => options.filter((x) => (sameValue(x[0], o[0]) ? add : value.some((v) => sameValue(v, x[0])))).map((x) => x[0])
        return (
          <label key={i} className={`tf-multi__row${disabled ? ' tf-multi__row--off' : ''}`}>
            <TickBox on={on} disabled={disabled} label={o[1]} onChange={(v) => draftStore.set(k, next(v))} />
            <span>{o[1]}</span>
          </label>
        )
      })}
    </div>
  )
}

/** One tab stop (the chosen option, else the first); the arrows move to the next option and choose it. */
function RadioBox({ k, value, options, disabled, label, describedBy, blocked, curves }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string; describedBy?: string; blocked: OptionConflict[]; /** the choices are learning-rate schedules, each drawn as its curve */ curves?: boolean }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const at = options.findIndex((o) => sameValue(o[0], value))
  // a choice that cannot be picked now is skipped by the arrows and never the tab stop
  const no = (i: number) => !!options[i] && !!conflictOf(blocked, options[i][0])
  const firstFree = options.findIndex((_, i) => !no(i))
  const stop = at >= 0 ? at : Math.max(0, firstFree)
  const go = (to: number) => {
    if (disabled || !options[to] || no(to)) return
    refs.current[to]?.focus()
    draftStore.set(k, options[to][0])
  }
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const from = refs.current.findIndex((b) => b === e.target)
    const n = options.length
    if (from < 0 || !n) return
    const walk = (dir: 1 | -1, start: number): number => {
      for (let s = 1; s <= n; s++) {
        const i = (((start + dir * s) % n) + n) % n
        if (!no(i)) return i
      }
      return -1
    }
    let to = -1
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') to = walk(1, from)
    else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') to = walk(-1, from)
    else if (e.key === 'Home') to = walk(1, -1)
    else if (e.key === 'End') to = walk(-1, n)
    else return
    e.preventDefault()
    if (to >= 0) go(to)
  }
  return (
    <div className={curves ? 'tf-radio tf-curves' : 'tf-radio'} role="radiogroup" aria-label={label} aria-describedby={describedBy} onKeyDown={onKeyDown}>
      {options.map((o, i) => {
        const on = i === at
        return (
          <button key={i} ref={(el) => { refs.current[i] = el }} type="button" role="radio" aria-checked={on} tabIndex={i === stop ? 0 : -1} className="tf-radio__opt" disabled={disabled || no(i)} onClick={() => draftStore.set(k, o[0])}>
            {curves ? <ScheduleArt value={String(o[0])} /> : <span className="tf-radio__dot" aria-hidden />}
            <span>{curves ? SCHEDULE_ART[String(o[0])]?.name ?? o[1] : o[1]}{no(i) ? NOT_AVAILABLE : ''}</span>
          </button>
        )
      })}
    </div>
  )
}

/** The GPUs as a list to tick; the first one ticked is the main one. */
function GpuList({ k, value, disabled, gpus, describedBy }: { k: string; value: unknown; disabled: boolean; gpus: NonNullable<TrainCtx['options']>['gpus']; describedBy?: string }) {
  const text = typeof value === 'string' ? value : ''
  const ids = text.split(',').map((s) => s.trim()).filter(Boolean)
  return (
    <div className="tf-multi" role="group" aria-label="GPUs" aria-describedby={describedBy}>
      {gpus.map((g) => (
        <label key={g.id} className={`tf-multi__row${disabled ? ' tf-multi__row--off' : ''}`}>
          <TickBox on={ids.includes(g.id)} disabled={disabled} label={gpuLabel(g)} onChange={(v) => draftStore.set(k, toggleDevice(text, g.id, v))} />
          <span>{gpuLabel(g)}{ids[0] === g.id && ids.length > 1 ? <span className="rz-faint"> (main)</span> : null}</span>
        </label>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- what cannot be picked now

/** What the server says cannot be picked for one control now: a switch (`sw`), or choices of a select or radio (`opts`). */
function blocksOf(ctx: TrainCtx, k: string): { sw: Conflict | null; opts: OptionConflict[] } {
  const none = { sw: null, opts: [] }
  if (!ctx.conflicts) return none
  const kind = controlKind(k, ctx.schema)
  const value = valueOf(ctx, k)
  if (kind === 'switch' || kind === 'checkbox') return { sw: switchConflict(ctx.conflicts, k, value), opts: [] }
  const multi = ctx.schema?.controls?.[k]?.multiple || Array.isArray(value)
  if (kind === 'radio' || (kind === 'select' && !multi)) return { sw: null, opts: blockedOptions(ctx.conflicts, k, optionsOf(ctx, k), value) }
  return none
}

/** The setting that blocks, as a way to it: its name in the reason is a button that opens that setting (a folded group too). */
function Reason({ c }: { c: Conflict }) {
  const ctx = useTrain()
  if (!c.by || !findSetting(ctx.layout, c.by)) return <>{c.text}</>
  const [before, name, after] = splitReason(c)
  const shown = name || bareName(c.by_label || c.by)
  const jump = (
    <button type="button" className="tf__jump" aria-label={`Go to ${shown}`} title="Go to that setting" onClick={() => void performJump(ctx.layout, ctx.schema, ctx.draft, c.by)}>{shown}</button>
  )
  return name ? <>{before}{jump}{after}</> : <>{c.text} {jump}</>
}

export interface ConflictEntry {
  k: string
  /** The control's own name, when the setting has several controls. */
  prefix: string | null
  sw: Conflict | null
  opts: { c: OptionConflict; label: string }[]
}

/** The blocked controls among `keys`, with what to say about each. Empty while nothing is named (the usual case). */
export function conflictEntries(ctx: TrainCtx, keys: string[], multi: boolean): ConflictEntry[] {
  if (!ctx.conflicts) return []
  return keys.flatMap((k) => {
    const b = blocksOf(ctx, k)
    if (!b.sw && !b.opts.length) return []
    const list = optionsOf(ctx, k)
    return [{
      k,
      prefix: multi ? subLabel(k, ctx) ?? k : null,
      sw: b.sw,
      opts: b.opts.map((c) => ({ c, label: list.find((o) => sameValue(o[0], c.value))?.[1] ?? String(c.value) }))
    }]
  })
}

/**
 * The reasons, always printed (a phone has no hover): one line under a blocked switch; for a select one line per choice
 * that cannot be picked ("Not available now: <choice> - <reason>"), three at most and then "and N more". The trainer's own
 * message is the line's tooltip.
 */
export function ConflictLines({ id, entries }: { id: string; entries: ConflictEntry[] }) {
  if (!entries.length) return null
  const line = (key: string, c: Conflict | null, body: ReactNode) => (
    <p key={key} className="tf__note tf__why" title={c?.why}>
      <I.Info className="rz-icon" aria-hidden />
      <span>{body}</span>
    </p>
  )
  return (
    <div className="tf__whys" id={id} data-why>
      {entries.flatMap((e) => {
        const head = e.prefix ? `${e.prefix}: ` : ''
        const out: ReactNode[] = []
        if (e.sw) out.push(line(`${e.k}-sw`, e.sw, <>{head}<Reason c={e.sw} /></>))
        e.opts.slice(0, MAX_LINES).forEach((o, i) => out.push(line(`${e.k}-o${i}`, o.c, <>{head}Not available now: {o.label} {'\u2014'} <Reason c={o.c} /></>)))
        if (e.opts.length > MAX_LINES) out.push(line(`${e.k}-more`, null, <>{head}and {e.opts.length - MAX_LINES} more</>))
        return out
      })}
    </div>
  )
}

/** A control drawn on its own (Guided's extras): its reason under it. */
export function ControlConflicts({ k }: { k: string }) {
  const ctx = useTrain()
  const id = useId()
  return <ConflictLines id={id} entries={conflictEntries(ctx, [k], false)} />
}

// ---------------------------------------------------------------- one control

/** The schedule's choices are drawn as curves: every choice has one, and the value now is one of them. */
function drawsSchedule(ctx: TrainCtx, k: string): boolean {
  if (k !== 'lr_scheduler') return false
  const options = optionsOf(ctx, k)
  return canDrawSchedule(options.map((o) => o[0])) && options.some((o) => sameValue(o[0], valueOf(ctx, k)))
}

/** `drawn`: a tile of All settings, where a small whole number has its stepper and the schedules their curves. */
export function ControlView({ k, label, describedBy, drawn }: { k: string; label: string; describedBy?: string; drawn?: boolean }) {
  const ctx = useTrain()
  const spec = ctx.schema?.controls?.[k]
  const kind = controlKind(k, ctx.schema)
  const value = valueOf(ctx, k)
  const field = ctx.draft.fields[k]
  const disabled = field?.enabled === false
  const options = optionsOf(ctx, k)
  // what the server says cannot be picked now (never what is on or chosen): a switch is greyed out, a choice is left out of the picks
  const block = blocksOf(ctx, k)
  switch (kind) {
    case 'switch':
      return <Switch on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} describedBy={describedBy} disabled={disabled || !!block.sw} />
    case 'checkbox':
      return <TickBox on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} describedBy={describedBy} disabled={disabled || !!block.sw} />
    case 'number':
      return <NumberControl k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} drawn={drawn} />
    case 'textarea':
      // the reference boxes have "Add a training dataset" and Browse under them (the classic page's two buttons)
      if (REFS_KEYS.includes(k)) {
        return (
          <div className="tf-refsbox">
            <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} area />
            <RefsFromDataset k={k} disabled={disabled} />
          </div>
        )
      }
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} area />
    case 'file':
    case 'folder': {
      // a path box with the classic page's Browse button: the native dialog on this PC, the in-page browser elsewhere
      const text = typeof value === 'string' ? value : value == null ? '' : String(value)
      const box = (
        <div className="pb">
          <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} mono />
          <BrowseButton kind={kind === 'folder' ? 'dir' : 'file'} label={label} value={text} disabled={disabled} onPick={(v) => draftStore.set(k, v)} />
        </div>
      )
      // continuing from a LoRA: it may also be one that is in Google Drive
      if (k === 'resume_from') return <DriveLoraBox value={text} disabled={disabled} label={label} describedBy={describedBy} onPick={(v) => draftStore.set(k, v)}>{box}</DriveLoraBox>
      return box
    }
    case 'radio':
      return <RadioBox k={k} value={value} options={options} disabled={disabled} label={label} describedBy={describedBy} blocked={block.opts} />
    case 'select':
      if (spec?.multiple || Array.isArray(value)) return <MultiSelect k={k} value={Array.isArray(value) ? value : []} options={options} disabled={disabled} label={label} describedBy={describedBy} />
      if (drawn && drawsSchedule(ctx, k)) {
        return <RadioBox k={k} value={value} options={options} disabled={disabled} label={label} describedBy={describedBy} blocked={block.opts} curves />
      }
      return <SelectBox k={k} value={value} options={options} disabled={disabled} label={label} describedBy={describedBy} blocked={block.opts} />
    default:
      if (k === 'transformer_link') return <LinkBox k={k} label={label} disabled={disabled} describedBy={describedBy} />
      if (k === 'devices' && ctx.options?.gpus.length) return <GpuList k={k} value={value} disabled={disabled} gpus={ctx.options.gpus} describedBy={describedBy} />
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} />
  }
}

// ---------------------------------------------------------------- steps or epochs

/**
 * The steps-or-epochs choice of an "every N" setting (trainModel's EVERY_UNIT), beside its box: two buttons, the one in
 * use pressed. A press is sent at once, like a switch.
 */
export function UnitToggle({ k, of, disabled }: { k: string; of: string; disabled?: boolean }) {
  const ctx = useTrain()
  const value = valueOf(ctx, k) === 'epochs' ? 'epochs' : 'steps'
  const off = disabled || ctx.draft.fields[k]?.enabled === false || !!ctx.resetting[k]
  return (
    <div className="gv-seg tf-unit" role="group" aria-label={`${of}: counted in`} data-key={k}>
      {(['steps', 'epochs'] as const).map((u) => (
        <button key={u} type="button" className="gv-seg__b" aria-pressed={value === u} disabled={off} onClick={() => value !== u && draftStore.set(k, u)}>
          {u === 'steps' ? 'Steps' : 'Epochs'}
        </button>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- the "yours" mark

/**
 * The mark of a setting: "yours" when any of its controls is the owner's, with a reset that puts every such control
 * back in one request. A setting with one control that follows another says so (and offers to follow again).
 */
export function YoursMark({ keys, label }: { keys: string[]; label: string }) {
  const ctx = useTrain()
  const first = keys[0]
  const f = ctx.draft.fields[first]
  if (keys.length === 1 && f?.follows) {
    const fl = followsText(first, ctx.draft, ctx.layout) ?? 'follows another setting'
    const target = fl.replace(/^follows /, '')
    return f.yours ? (
      <button type="button" className="tf-reset" onClick={() => draftStore.reset(first)} title={`Put ${label} back to following ${target}`}>
        <I.RotateCcw className="rz-icon" aria-hidden />Follow {target} again
      </button>
    ) : (
      <span className="tf-follows">{fl.replace(/^./, (c) => c.toUpperCase())}</span>
    )
  }
  // the summary's list can be a second old: a key is also the owner's by the draft, or has a change of its own waiting
  const yours = (k: string) => ctx.changed.has(k) || ctx.draft.fields[k]?.yours === true || k in ctx.shown
  if (!keys.some(yours)) return null
  const owned = keys // the server leaves a key that is not the owner's as it is, and skips one that is greyed out
  return (
    <span className="tf-yours">
      <span className="tf-yours__dot" aria-hidden />yours
      <button type="button" className="tf-reset tf-reset--icon" aria-label={`Reset ${label} to the app's value`} title="Reset to the app's value" onClick={() => draftStore.reset(...owned)}>
        <I.RotateCcw className="rz-icon" aria-hidden />
      </button>
    </span>
  )
}

// ---------------------------------------------------------------- a setting

/** The label of one control of a setting that has several: the control's own (schema `controls`), never the setting's. */
/** The hint of a control that shows alone where its setting's hint describes the hidden one. */
const LONE_HINT: Record<string, string> = {
  model_preset: 'The model this run trains on. The last choice in the list takes a Hugging Face repo id or a local folder, for a model that is not in it.'
}

function subLabel(k: string, ctx: TrainCtx): string | null {
  const l = controlLabel(k, ctx.draft, ctx.schema)
  return l ? shortLabel(l) : null
}

/**
 * A setting's hint: two lines on a desktop. When the text is really cut, a quiet "More" shows the rest ("Less" folds it
 * again). The button sits beside the last line, so a closed hint is as high as before.
 */
function Hint({ id, text, top }: { id: string; text: string; top?: boolean }) {
  const el = useRef<HTMLParagraphElement>(null)
  const [cut, setCut] = useState(false)
  const [open, setOpen] = useState(false)
  useLayoutEffect(() => {
    const p = el.current
    if (!p || open) return
    const measure = () => setCut(p.scrollHeight > p.clientHeight + 1)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(measure)
    ro.observe(p)
    return () => ro.disconnect()
  }, [text, open])
  return (
    <div className={`tf__hintrow${top ? ' tf__hintrow--top' : ''}`}>
      <p id={id} ref={el} className={`tf__hint${open ? ' tf__hint--open' : ''}`}>{text}</p>
      {(cut || open) && (
        <button type="button" className="tf__more" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>{open ? 'Less' : 'More'}</button>
      )}
    </div>
  )
}

export function Notes({ id, notes, marks }: { id: string; notes: string[]; marks: { kind: string; text: string }[] }) {
  return (
    <>
      {notes.map((n, i) => <p key={n} id={`${id}-n${i}`} className="tf__note"><I.Info className="rz-icon" aria-hidden />{n}</p>)}
      {marks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
    </>
  )
}

const ids = (...list: (string | false | undefined)[]): string | undefined => list.filter(Boolean).join(' ') || undefined

const EXP_SUFFIX = /\s*\(experimental\)\s*$/i

/** The name to show: on the folding cards without a closing "(experimental)", which the Experimental badge says. */
export const bareLabel = (label: string, rows?: boolean): string => (rows ? label.replace(EXP_SUFFIX, '') : label)

function CompositeItem({ item, keys, enabled, rows }: { item: Item; keys: string[]; enabled: boolean; rows?: boolean }) {
  const ctx = useTrain()
  const id = useId()
  const first = keys[0]
  const label = itemLabel(item, ctx.schema, ctx.draft)
  const marks = keys.flatMap((k) => ctx.marks[k] ?? [])
  const notes = keys.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  // while a reset of the setting waits or is out, its editor is switched off: nothing typed meanwhile can undo the reset
  const on = enabled && !keys.some((k) => ctx.resetting[k])
  const body = item.composite === 'datasets' ? <DatasetsBody enabled={on} /> : item.composite === 'race' ? <RaceBody enabled={on} /> : item.composite === 'merge' ? <MergeBody enabled={on} /> : <TargetsBody keys={keys} enabled={on} />
  const hint = item.setting.hint
  const shownLabel = label == null ? null : bareLabel(label, rows)
  const badge = item.experimental || (rows && label != null && shownLabel !== label)
  return (
    <div className={`tf tf--wide${rows ? ' tf--row' : ''}${enabled ? '' : ' tf--off'}`} data-key={first} id={`set-${first}`} role="group" aria-labelledby={`${id}-l`} aria-describedby={ids(!!hint && `${id}-h`, ...notes.map((_, i) => `${id}-n${i}`))}>
      <div className="tf__head">
        <span className="tf__label" id={`${id}-l`}>{shownLabel ?? <KeyText k={first} />}</span>
        {badge && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <InfoButton settingKey={item.setting.key} label={shownLabel ?? first} hint={rows ? hint : undefined} />
        <YoursMark keys={keys} label={shownLabel ?? first} />
      </div>
      {hint && <Hint id={`${id}-h`} text={hint} top />}
      <div className="tf__ctl">{body}</div>
      <Notes id={id} notes={notes} marks={marks} />
    </div>
  )
}

/** `rows`: a tile of All settings (the name without "(experimental)", which a badge says; drawn controls). Guided's cards pass nothing. */
export function ItemView({ item, rows }: { item: Item; rows?: boolean }) {
  const ctx = useTrain()
  const id = useId()
  const st = itemState(item, ctx.draft, ctx.layout)
  if (!st.shown) return null
  // (an "every N" box's own steps-or-epochs choice is one of the item's controls, but drawn beside the box, not as a box)
  const parts = item.unit ? item.controls.filter((k) => k !== item.unit) : item.controls
  const keys = parts.filter((k) => ctx.draft.fields[k]?.visible !== false && k in ctx.draft.values)
  const single = keys.length === 1
  // its mark, notes and reset are the setting's
  const unit = single && item.unit && item.unit in ctx.draft.values ? item.unit : null
  const own = unit ? [...keys, unit] : keys
  if (item.composite) return <CompositeItem item={item} keys={keys} enabled={st.enabled} rows={rows} />
  const first = keys[0]
  // one control of several shows and it is not the setting's own (the Model list while the custom path is hidden, a
  // file's mode while its file box is): the row takes that control's name, not the hidden one's ("Custom path or HF repo id")
  const lone = single && parts.length > 1 && item.setting.form_key != null && first !== item.setting.form_key ? subLabel(first, ctx) : null
  const label = lone ?? itemLabel(item, ctx.schema, ctx.draft)
  const kind = controlKind(first, ctx.schema)
  const inline = single && (kind === 'switch' || kind === 'checkbox')
  // the model link takes the whole row: a long address, its Check button and the token box with Save and Remove
  // (the Blocks setting takes the whole row too: its tick boxes follow the text box)
  const curves = !!rows && single && drawsSchedule(ctx, first)
  const wide = (kind === 'textarea' && single) || item.setting.type === 'list[dict]' || first === 'transformer_link' || (single && first === 'lora_blocks') || curves
  const head = label ?? <KeyText k={first} />
  const plain = typeof head === 'string' ? head : first
  const bare = bareLabel(plain, rows)
  const badge = item.experimental || (rows && bare !== plain)
  const marks = own.flatMap((k) => ctx.marks[k] ?? [])
  const notes = own.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  // (the Model list alone: the setting's hint is the hidden box's, "A custom Hugging Face repo id or local folder...")
  const hint = lone != null && first in LONE_HINT ? LONE_HINT[first] : item.setting.hint
  // what cannot be picked now (the server's answer): a switch of its own greys the row out, the reasons print under the controls
  const blocked = conflictEntries(ctx, keys, !single)
  const dim = single && blocked.some((e) => e.sw)
  // what describes the control: the hint and the notes (a note says why the setting is greyed out), and the reasons
  const described = ids(!!hint && `${id}-h`, ...notes.map((_, i) => `${id}-n${i}`), blocked.length > 0 && `${id}-cx`)
  return (
    <div className={`tf${wide ? ' tf--wide' : ''}${rows ? ' tf--row' : ''}${st.enabled && !dim ? '' : ' tf--off'}${inline ? ' tf--inline' : ''}`} data-key={first} id={`set-${first}`} {...(single ? {} : { role: 'group', 'aria-labelledby': `${id}-l`, 'aria-describedby': described })}>
      <div className="tf__head">
        <span className="tf__label" id={`${id}-l`}>{typeof head === 'string' ? bareLabel(head, rows) : head}</span>
        {badge && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <InfoButton settingKey={item.setting.key} label={bare} hint={rows ? hint : undefined} />
        <YoursMark keys={own} label={bare} />
        {inline && !rows && <span className="tf__inline"><ControlView k={first} label={plain} describedBy={described} /></span>}
      </div>
      {inline && rows && <div className="tf__ctl tf__ctl--inline"><ControlView k={first} label={bare} describedBy={described} /></div>}
      {!inline && (
        <div className={`tf__ctl${single ? '' : ' tf__ctl--multi'}`}>
          {keys.map((k) => (
            <div key={k} className="tf__sub">
              {!single && (
                <span className="tf__subhead">
                  <span className="tf__sublabel">{subLabel(k, ctx) ?? <KeyText k={k} />}</span>
                  <InfoButton settingKey={ctx.schema?.settings.find((s) => s.key === k || s.form_key === k)?.key ?? item.setting.key} label={subLabel(k, ctx) ?? k} />
                </span>
              )}
              {unit ? (
                <div className="tf-every">
                  <ControlView k={k} label={bare} describedBy={described} drawn={rows} />
                  <UnitToggle k={unit} of={bare} disabled={!st.enabled} />
                </div>
              ) : (
                <ControlView k={k} label={single ? bare : subLabel(k, ctx) ?? k} describedBy={single ? described : undefined} drawn={rows} />
              )}
            </div>
          ))}
          {single && first === 'lora_blocks' && <BlockPicker k={first} disabled={!st.enabled || ctx.draft.fields[first]?.enabled === false || !!ctx.resetting[first]} />}
        </div>
      )}
      {hint && <Hint id={`${id}-h`} text={hint} />}
      <Notes id={id} notes={notes} marks={marks} />
      <ConflictLines id={`${id}-cx`} entries={blocked} />
    </div>
  )
}
