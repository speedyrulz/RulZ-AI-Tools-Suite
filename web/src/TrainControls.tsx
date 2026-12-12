// One component per control kind of the Train page, and the setting (an item of the settings model) that holds them:
// label, hint, the engine's note, the "yours" mark, and the reasons an answer gave.
import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import { PICK_KEYS } from './pickEvents'
import {
  controlKind, controlLabel, followsText, gpuLabel, itemLabel, itemState, numText, parseNumberText, sameValue, shortLabel, toggleDevice,
  type Item
} from './trainModel'
import type { ControlSpec, OptionPair } from './trainTypes'
import { BufferedBox, KeyText, Switch, TickBox, useTrain, valueOf, type TrainCtx } from './trainCtx'
import { LinkBox } from './TrainLink'
import { BrowseButton } from './PathBrowse'
import { BlockPicker } from './BlockPicker'
import { InfoButton } from './InfoButton'
import { DatasetsBody, MergeBody, RaceBody, TargetsBody } from './TrainComposite'

const GPU_KEYS = new Set(['device', 'text_encoder_device'])

// ---------------------------------------------------------------- the small parts

function NumberBox({ k, value, spec, disabled, label, describedBy }: { k: string; value: unknown; spec?: ControlSpec; disabled: boolean; label: string; describedBy?: string }) {
  const [bad, setBad] = useState(false)
  const box = (
    <BufferedBox
      type="number"
      label={label}
      describedBy={describedBy}
      value={numText(value)}
      disabled={disabled}
      invalid={bad}
      min={spec?.min}
      max={spec?.max}
      step={spec?.step ?? 'any'}
      placeholder={spec?.placeholder}
      onRevert={() => setBad(false)}
      onText={(t, badInput) => {
        const p = badInput ? 'bad' : parseNumberText(t)
        setBad(p === 'bad')
        if (p !== 'bad') draftStore.set(k, p, true)
      }}
    />
  )
  return box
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

function SelectBox({ k, value, options, disabled, label, describedBy }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string; describedBy?: string }) {
  const at = options.findIndex((o) => sameValue(o[0], value))
  return (
    <select className="rz-select tf-in" aria-label={label} aria-describedby={describedBy} disabled={disabled} value={at < 0 ? -1 : at} onChange={(e) => { const o = options[Number(e.target.value)]; if (o) draftStore.set(k, o[0]) }}>
      {at < 0 && <option value={-1}>{value == null || value === '' ? 'Choose' : String(value)}</option>}
      {options.map((o, i) => <option key={i} value={i}>{o[1]}</option>)}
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
function RadioBox({ k, value, options, disabled, label, describedBy }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string; describedBy?: string }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const at = options.findIndex((o) => sameValue(o[0], value))
  const stop = at >= 0 ? at : 0
  const go = (to: number) => {
    if (disabled || !options[to]) return
    refs.current[to]?.focus()
    draftStore.set(k, options[to][0])
  }
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const from = refs.current.findIndex((b) => b === e.target)
    const n = options.length
    if (from < 0 || !n) return
    let to = -1
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') to = (from + 1) % n
    else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') to = (from - 1 + n) % n
    else if (e.key === 'Home') to = 0
    else if (e.key === 'End') to = n - 1
    if (to < 0) return
    e.preventDefault()
    go(to)
  }
  return (
    <div className="tf-radio" role="radiogroup" aria-label={label} aria-describedby={describedBy} onKeyDown={onKeyDown}>
      {options.map((o, i) => {
        const on = i === at
        return (
          <button key={i} ref={(el) => { refs.current[i] = el }} type="button" role="radio" aria-checked={on} tabIndex={i === stop ? 0 : -1} className="tf-radio__opt" disabled={disabled} onClick={() => draftStore.set(k, o[0])}>
            <span className="tf-radio__dot" aria-hidden />
            <span>{o[1]}</span>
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

// ---------------------------------------------------------------- one control

export function ControlView({ k, label, describedBy }: { k: string; label: string; describedBy?: string }) {
  const ctx = useTrain()
  const spec = ctx.schema?.controls?.[k]
  const kind = controlKind(k, ctx.schema)
  const value = valueOf(ctx, k)
  const field = ctx.draft.fields[k]
  const disabled = field?.enabled === false
  const options = optionsOf(ctx, k)
  switch (kind) {
    case 'switch':
      return <Switch on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} describedBy={describedBy} disabled={disabled} />
    case 'checkbox':
      return <TickBox on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} describedBy={describedBy} disabled={disabled} />
    case 'number':
      return <NumberBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} />
    case 'textarea':
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} area />
    case 'file':
    case 'folder': {
      // a path box with the classic page's Browse button: the native dialog on this PC, the in-page browser elsewhere
      const text = typeof value === 'string' ? value : value == null ? '' : String(value)
      return (
        <div className="pb">
          <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} mono />
          <BrowseButton kind={kind === 'folder' ? 'dir' : 'file'} label={label} value={text} disabled={disabled} onPick={(v) => draftStore.set(k, v)} />
        </div>
      )
    }
    case 'radio':
      return <RadioBox k={k} value={value} options={options} disabled={disabled} label={label} describedBy={describedBy} />
    case 'select':
      if (spec?.multiple || Array.isArray(value)) return <MultiSelect k={k} value={Array.isArray(value) ? value : []} options={options} disabled={disabled} label={label} describedBy={describedBy} />
      return <SelectBox k={k} value={value} options={options} disabled={disabled} label={label} describedBy={describedBy} />
    default:
      if (k === 'transformer_link') return <LinkBox k={k} label={label} disabled={disabled} describedBy={describedBy} />
      if (k === 'devices' && ctx.options?.gpus.length) return <GpuList k={k} value={value} disabled={disabled} gpus={ctx.options.gpus} describedBy={describedBy} />
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} describedBy={describedBy} />
  }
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

function Notes({ id, notes, marks }: { id: string; notes: string[]; marks: { kind: string; text: string }[] }) {
  return (
    <>
      {notes.map((n, i) => <p key={n} id={`${id}-n${i}`} className="tf__note"><I.Info className="rz-icon" aria-hidden />{n}</p>)}
      {marks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
    </>
  )
}

const ids = (...list: (string | false | undefined)[]): string | undefined => list.filter(Boolean).join(' ') || undefined

function CompositeItem({ item, keys, enabled }: { item: Item; keys: string[]; enabled: boolean }) {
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
  return (
    <div className={`tf tf--wide${enabled ? '' : ' tf--off'}`} data-key={first} id={`set-${first}`} role="group" aria-labelledby={`${id}-l`} aria-describedby={ids(!!hint && `${id}-h`, ...notes.map((_, i) => `${id}-n${i}`))}>
      <div className="tf__head">
        <span className="tf__label" id={`${id}-l`}>{label ?? <KeyText k={first} />}</span>
        {item.experimental && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <InfoButton settingKey={item.setting.key} label={label ?? first} />
        <YoursMark keys={keys} label={label ?? first} />
      </div>
      {hint && <Hint id={`${id}-h`} text={hint} top />}
      <div className="tf__ctl">{body}</div>
      <Notes id={id} notes={notes} marks={marks} />
    </div>
  )
}

export function ItemView({ item }: { item: Item }) {
  const ctx = useTrain()
  const id = useId()
  const st = itemState(item, ctx.draft, ctx.layout)
  if (!st.shown) return null
  const keys = item.controls.filter((k) => ctx.draft.fields[k]?.visible !== false && k in ctx.draft.values)
  const single = keys.length === 1
  if (item.composite) return <CompositeItem item={item} keys={keys} enabled={st.enabled} />
  const label = itemLabel(item, ctx.schema, ctx.draft)
  const first = keys[0]
  const kind = controlKind(first, ctx.schema)
  const inline = single && (kind === 'switch' || kind === 'checkbox')
  // the model link takes the whole row: a long address, its Check button and the token box with Save and Remove
  // (the Blocks setting takes the whole row too: its tick boxes follow the text box)
  const wide = (kind === 'textarea' && single) || item.setting.type === 'list[dict]' || first === 'transformer_link' || (single && first === 'lora_blocks')
  const head = label ?? <KeyText k={first} />
  const plain = typeof head === 'string' ? head : first
  const marks = keys.flatMap((k) => ctx.marks[k] ?? [])
  const notes = keys.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  const hint = item.setting.hint
  // what describes the control: the hint and the notes (a note says why the setting is greyed out)
  const described = ids(!!hint && `${id}-h`, ...notes.map((_, i) => `${id}-n${i}`))
  return (
    <div className={`tf${wide ? ' tf--wide' : ''}${st.enabled ? '' : ' tf--off'}${inline ? ' tf--inline' : ''}`} data-key={first} id={`set-${first}`} {...(single ? {} : { role: 'group', 'aria-labelledby': `${id}-l`, 'aria-describedby': described })}>
      <div className="tf__head">
        <span className="tf__label" id={`${id}-l`}>{head}</span>
        {item.experimental && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <InfoButton settingKey={item.setting.key} label={plain} />
        <YoursMark keys={keys} label={plain} />
        {inline && <span className="tf__inline"><ControlView k={first} label={plain} describedBy={described} /></span>}
      </div>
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
              <ControlView k={k} label={single ? plain : subLabel(k, ctx) ?? k} describedBy={single ? described : undefined} />
            </div>
          ))}
          {single && first === 'lora_blocks' && <BlockPicker k={first} disabled={!st.enabled || ctx.draft.fields[first]?.enabled === false || !!ctx.resetting[first]} />}
        </div>
      )}
      {hint && <Hint id={`${id}-h`} text={hint} />}
      <Notes id={id} notes={notes} marks={marks} />
    </div>
  )
}
