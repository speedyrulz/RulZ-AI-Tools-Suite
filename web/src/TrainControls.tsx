// One component per control kind of the Train page, and the setting (an item of the settings model) that holds them:
// label, hint, the engine's note, the "yours" mark, and the reasons an answer gave.
import { useId, useState } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import {
  controlKind, followsText, gpuLabel, itemLabel, itemState, numText, parseNumberText, sameValue, shortLabel, toggleDevice,
  type Item
} from './trainModel'
import type { ControlSpec, OptionPair } from './trainTypes'
import { BufferedBox, Switch, TickBox, useTrain, valueOf, type TrainCtx } from './trainCtx'
import { DatasetsBody, MergeBody, RaceBody, TargetsBody } from './TrainComposite'

const GPU_KEYS = new Set(['device', 'text_encoder_device'])

// ---------------------------------------------------------------- the small parts

function NumberBox({ k, value, spec, disabled, label }: { k: string; value: unknown; spec?: ControlSpec; disabled: boolean; label: string }) {
  const [bad, setBad] = useState(false)
  const box = (
    <BufferedBox
      type="number"
      label={label}
      value={numText(value)}
      disabled={disabled}
      invalid={bad}
      min={spec?.min}
      max={spec?.max}
      step={spec?.step ?? 'any'}
      placeholder={spec?.placeholder}
      onText={(t, badInput) => {
        const p = badInput ? 'bad' : parseNumberText(t)
        setBad(p === 'bad')
        if (p !== 'bad') draftStore.set(k, p, true)
      }}
    />
  )
  if (!spec?.suffix) return box
  return <div className="tf-unit">{box}<span className="tf-unit__s">{spec.suffix}</span></div>
}

function TextBox({ k, value, spec, disabled, label, mono, area }: { k: string; value: unknown; spec?: ControlSpec; disabled: boolean; label: string; mono?: boolean; area?: boolean }) {
  return (
    <BufferedBox
      label={label}
      value={typeof value === 'string' ? value : value == null ? '' : String(value)}
      disabled={disabled}
      placeholder={spec?.placeholder}
      area={area}
      rows={spec?.rows}
      mono={mono}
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

function SelectBox({ k, value, options, disabled, label }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string }) {
  const at = options.findIndex((o) => sameValue(o[0], value))
  return (
    <select className="rz-select tf-in" aria-label={label} disabled={disabled} value={at < 0 ? -1 : at} onChange={(e) => { const o = options[Number(e.target.value)]; if (o) draftStore.set(k, o[0]) }}>
      {at < 0 && <option value={-1}>{value == null || value === '' ? 'Choose' : String(value)}</option>}
      {options.map((o, i) => <option key={i} value={i}>{o[1]}</option>)}
    </select>
  )
}

function MultiSelect({ k, value, options, disabled, label }: { k: string; value: unknown[]; options: OptionPair[]; disabled: boolean; label: string }) {
  return (
    <div className="tf-multi" role="group" aria-label={label}>
      {options.map((o, i) => {
        const on = value.some((v) => sameValue(v, o[0]))
        const next = (add: boolean) => options.filter((x) => (sameValue(x[0], o[0]) ? add : value.some((v) => sameValue(v, x[0])))).map((x) => x[0])
        return (
          <label key={i} className="tf-multi__row">
            <TickBox on={on} disabled={disabled} label={o[1]} onChange={(v) => draftStore.set(k, next(v))} />
            <span>{o[1]}</span>
          </label>
        )
      })}
    </div>
  )
}

function RadioBox({ k, value, options, disabled, label }: { k: string; value: unknown; options: OptionPair[]; disabled: boolean; label: string }) {
  return (
    <div className="tf-radio" role="radiogroup" aria-label={label}>
      {options.map((o, i) => {
        const on = sameValue(o[0], value)
        return (
          <button key={i} type="button" role="radio" aria-checked={on} className="tf-radio__opt" disabled={disabled} onClick={() => draftStore.set(k, o[0])}>
            <span className="tf-radio__dot" aria-hidden />
            <span>{o[1]}</span>
          </button>
        )
      })}
    </div>
  )
}

/** The GPUs as a list to tick; the first one ticked is the main one. */
function GpuList({ k, value, disabled, gpus }: { k: string; value: unknown; disabled: boolean; gpus: { id: string; name: string; vram_gb?: number }[] }) {
  const text = typeof value === 'string' ? value : ''
  const ids = text.split(',').map((s) => s.trim()).filter(Boolean)
  return (
    <div className="tf-multi" role="group" aria-label="GPUs">
      {gpus.map((g) => (
        <label key={g.id} className="tf-multi__row">
          <TickBox on={ids.includes(g.id)} disabled={disabled} label={gpuLabel(g)} onChange={(v) => draftStore.set(k, toggleDevice(text, g.id, v))} />
          <span>{gpuLabel(g)}{ids[0] === g.id && ids.length > 1 ? <span className="rz-faint"> (main)</span> : null}</span>
        </label>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- one control

export function ControlView({ k, label }: { k: string; label: string }) {
  const ctx = useTrain()
  const spec = ctx.schema?.controls?.[k]
  const kind = controlKind(k, ctx.schema, ctx.draft)
  const value = valueOf(ctx, k)
  const field = ctx.draft.fields[k]
  const disabled = field?.enabled === false
  const options = optionsOf(ctx, k)
  switch (kind) {
    case 'switch':
      return <Switch on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} disabled={disabled} />
    case 'checkbox':
      return <TickBox on={value === true} onChange={(v) => draftStore.set(k, v)} label={label} disabled={disabled} />
    case 'number':
      return <NumberBox k={k} value={value} spec={spec} disabled={disabled} label={label} />
    case 'textarea':
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} area />
    case 'path':
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} mono />
    case 'radio':
      return <RadioBox k={k} value={value} options={options} disabled={disabled} label={label} />
    case 'select':
      if (Array.isArray(value)) return <MultiSelect k={k} value={value} options={options} disabled={disabled} label={label} />
      return <SelectBox k={k} value={value} options={options} disabled={disabled} label={label} />
    default:
      if (k === 'devices' && ctx.options?.gpus.length) return <GpuList k={k} value={value} disabled={disabled} gpus={ctx.options.gpus} />
      return <TextBox k={k} value={value} spec={spec} disabled={disabled} label={label} />
  }
}

// ---------------------------------------------------------------- the "yours" mark

export function YoursMark({ k, label }: { k: string; label: string }) {
  const ctx = useTrain()
  const f = ctx.draft.fields[k]
  if (f?.follows) {
    const fl = followsText(k, ctx.draft, ctx.layout) ?? 'follows another setting'
    const target = fl.replace(/^follows /, '')
    return f.yours ? (
      <button type="button" className="tf-reset" onClick={() => draftStore.reset(k)} title={`Put ${label} back to following ${target}`}>
        <I.RotateCcw className="rz-icon" aria-hidden />Follow {target} again
      </button>
    ) : (
      <span className="tf-follows">{fl.replace(/^./, (c) => c.toUpperCase())}</span>
    )
  }
  if (!ctx.changed.has(k)) return null
  return (
    <span className="tf-yours">
      <span className="tf-yours__dot" aria-hidden />yours
      <button type="button" className="tf-reset tf-reset--icon" aria-label={`Reset ${label} to the app's value`} title="Reset to the app's value" onClick={() => draftStore.reset(k)}>
        <I.RotateCcw className="rz-icon" aria-hidden />
      </button>
    </span>
  )
}

// ---------------------------------------------------------------- a setting

/** The label of one control of a setting that has several: the control's own (schema `controls`), never the setting's. */
function subLabel(k: string, ctx: TrainCtx): string | null {
  const l = ctx.schema?.controls?.[k]?.label
  return l ? shortLabel(l) : null
}

function KeyText({ k }: { k: string }) {
  return <code className="tf-key">{k}</code>
}

function CompositeItem({ item, keys, enabled }: { item: Item; keys: string[]; enabled: boolean }) {
  const ctx = useTrain()
  const first = keys[0]
  const label = itemLabel(item, ctx.schema)
  const marks = keys.flatMap((k) => ctx.marks[k] ?? [])
  const notes = keys.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  const body = item.composite === 'datasets' ? <DatasetsBody enabled={enabled} /> : item.composite === 'race' ? <RaceBody enabled={enabled} /> : item.composite === 'merge' ? <MergeBody enabled={enabled} /> : <TargetsBody keys={keys} enabled={enabled} />
  return (
    <div className={`tf tf--wide${enabled ? '' : ' tf--off'}`} data-key={first} id={`set-${first}`}>
      <div className="tf__head">
        <span className="tf__label">{label ?? <KeyText k={first} />}</span>
        {item.experimental && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <YoursMark k={first} label={label ?? first} />
      </div>
      {item.setting.hint && <p className="tf__hint tf__hint--top">{item.setting.hint}</p>}
      {body}
      {notes.map((n) => <p key={n} className="tf__note"><I.Info className="rz-icon" aria-hidden />{n}</p>)}
      {marks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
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
  const label = itemLabel(item, ctx.schema)
  const first = keys[0]
  const kind = controlKind(first, ctx.schema, ctx.draft)
  const inline = single && (kind === 'switch' || kind === 'checkbox')
  const wide = (kind === 'textarea' && single) || item.setting.type === 'list[dict]'
  const head = label ?? <KeyText k={first} />
  const plain = typeof head === 'string' ? head : first
  const marks = keys.flatMap((k) => ctx.marks[k] ?? [])
  const notes = keys.map((k) => ctx.draft.fields[k]?.note).filter((n, i, a): n is string => !!n && a.indexOf(n) === i)
  return (
    <div className={`tf${wide ? ' tf--wide' : ''}${st.enabled ? '' : ' tf--off'}${inline ? ' tf--inline' : ''}`} data-key={first} id={`set-${first}`} aria-labelledby={`${id}-l`}>
      <div className="tf__head">
        <span className="tf__label" id={`${id}-l`}>{head}</span>
        {item.experimental && <span className="rz-badge rz-badge--sm tf__exp">Experimental</span>}
        <YoursMark k={first} label={plain} />
        {inline && <span className="tf__inline"><ControlView k={first} label={plain} /></span>}
      </div>
      {!inline && (
        <div className={`tf__ctl${single ? '' : ' tf__ctl--multi'}`}>
          {keys.map((k) => (
            <div key={k} className="tf__sub">
              {!single && <span className="tf__sublabel">{subLabel(k, ctx) ?? <KeyText k={k} />}</span>}
              <ControlView k={k} label={single ? plain : subLabel(k, ctx) ?? k} />
            </div>
          ))}
        </div>
      )}
      {item.setting.hint && <p className="tf__hint">{item.setting.hint}</p>}
      {notes.map((n) => <p key={n} className="tf__note"><I.Info className="rz-icon" aria-hidden />{n}</p>)}
      {marks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
    </div>
  )
}
