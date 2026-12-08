// The composite controls of the Train page: the datasets picker, the race configurations, the Merge LoRAs rows and
// the layer boxes. Each is the body of a setting; TrainControls draws the label, hint and marks around it.
import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { draftStore, useDatasets } from './trainData'
import {
  editorShouldTake, expertOptions, hasExperts, moveRow, normPath, numText, parseNumberText, raceRowsFromValue, raceValueFromRows, setRowMember,
  tickDataset, untickDataset, type RaceDraftRow
} from './trainModel'
import { BufferedBox, TickBox, useTrain, valueOf } from './trainCtx'
import type { DatasetInfo, MergeRow } from './trainTypes'

const FALLBACK_MP = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
const FALLBACK_KINDS = ['auto', 'person', 'thing', 'style']

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

// ---------------------------------------------------------------- datasets

type Row = Record<string, unknown>

function RowNumber({ path, member, label, min, step, value, integer, off }: { path: string; member: string; label: string; min?: number; step?: number; value: unknown; integer?: boolean; off?: boolean }) {
  const ctx = useTrain()
  const [bad, setBad] = useState(false)
  return (
    <label className="tf-ds__f">
      <span>{label}</span>
      <BufferedBox
        type="number"
        label={label}
        value={numText(value)}
        min={min}
        step={step ?? (integer ? 1 : 'any')}
        invalid={bad}
        disabled={off}
        onText={(t, badInput) => {
          const p = badInput ? 'bad' : parseNumberText(t)
          setBad(p === 'bad')
          if (p === 'bad' || (p == null && member === 'repeats')) return
          draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, member, p), true)
        }}
      />
    </label>
  )
}

function RowText({ path, member, label, value, area, mono, wide, off }: { path: string; member: string; label: string; value: unknown; area?: boolean; mono?: boolean; wide?: boolean; off?: boolean }) {
  const ctx = useTrain()
  return (
    <label className={`tf-ds__f${wide ? ' tf-ds__f--wide' : ''}`}>
      <span>{label}</span>
      <BufferedBox
        label={label}
        value={typeof value === 'string' ? value : ''}
        area={area}
        rows={2}
        mono={mono}
        disabled={off}
        onText={(t) => draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, member, t), true)}
      />
    </label>
  )
}

function DatasetFields({ row, enabled }: { row: Row; enabled: boolean }) {
  const ctx = useTrain()
  const path = String(row.path ?? '')
  const mp = ctx.options?.megapixels?.length ? ctx.options.megapixels : FALLBACK_MP
  const sizes = Array.isArray(row.resolutions) ? (row.resolutions as number[]) : []
  const kinds = ctx.options?.dataset_kinds?.length ? ctx.options.dataset_kinds : FALLBACK_KINDS
  const kind = typeof row.kind === 'string' && row.kind ? row.kind : 'auto'
  const setSizes = (v: number, on: boolean) => {
    const next = mp.filter((m) => (m === v ? on : sizes.includes(m)))
    if (!next.length) return
    draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, 'resolutions', next))
  }
  return (
    <div className="tf-ds__fields">
      <div className="tf-ds__f tf-ds__f--wide">
        <span>Picture sizes (megapixels)</span>
        <div className="tf-chips" role="group" aria-label="Picture sizes in megapixels">
          {mp.map((m) => (
            <button key={m} type="button" className="rz-chip tf-chip" disabled={!enabled} aria-pressed={sizes.includes(m)} onClick={() => setSizes(m, !sizes.includes(m))}>{m} MP</button>
          ))}
        </div>
      </div>
      <RowNumber path={path} member="repeats" label="Repeats" min={1} integer value={row.repeats} off={!enabled} />
      <RowNumber path={path} member="weight" label="Weight" min={0} step={0.1} value={row.weight} off={!enabled} />
      <RowText path={path} member="trigger" label="Trigger word" value={row.trigger} off={!enabled} />
      <RowText path={path} member="class" label="Class" value={row.class} off={!enabled} />
      <label className="tf-ds__f">
        <span>Kind</span>
        <select className="rz-select tf-in" aria-label="Kind" disabled={!enabled} value={kinds.includes(kind) ? kind : ''} onChange={(e) => draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, 'kind', e.target.value === 'auto' ? '' : e.target.value))}>
          {!kinds.includes(kind) && <option value="">{kind}</option>}
          {kinds.map((k) => <option key={k} value={k}>{k === 'auto' ? 'Automatic' : k.replace(/^./, (c) => c.toUpperCase())}</option>)}
        </select>
      </label>
      <RowNumber path={path} member="samples" label="Samples" min={0} integer value={row.samples} off={!enabled} />
      <RowText path={path} member="control_dir" label="Control folder" value={row.control_dir} mono wide off={!enabled} />
      <RowText path={path} member="probe_face_prompt" label="Face probe prompt" value={row.probe_face_prompt} area wide off={!enabled} />
      <RowText path={path} member="probe_body_prompt" label="Body probe prompt" value={row.probe_body_prompt} area wide off={!enabled} />
    </div>
  )
}

function CheckBadge({ d }: { d: DatasetInfo }) {
  const c = d.check
  if (!c) return null
  if (c.warnings > 0) return <span className="rz-badge rz-badge--sm rz-badge--warn"><I.Warn className="rz-icon" aria-hidden />{plural(c.warnings, 'warning')}{c.stale ? ', old check' : ''}</span>
  return <span className="rz-badge rz-badge--sm rz-badge--ok"><I.Check className="rz-icon" aria-hidden />Checked{c.stale ? ', old check' : ''}</span>
}

export function DatasetsBody({ enabled }: { enabled: boolean }) {
  const ctx = useTrain()
  const ds = useDatasets()
  const [path, setPath] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const rows = (Array.isArray(valueOf(ctx, 'datasets')) ? (valueOf(ctx, 'datasets') as Row[]) : []).filter((r) => r && typeof r === 'object')
  const known = ds.list ?? []
  const knownPaths = new Set(known.map((d) => normPath(d.path)))
  const extra: DatasetInfo[] = rows.filter((r) => !knownPaths.has(normPath(String(r.path ?? '')))).map((r) => {
    const p = String(r.path ?? '')
    return { path: p, name: p.replace(/\\/g, '/').split('/').filter(Boolean).pop() ?? p, images: 0, captioned: 0 }
  })
  const all = [...known, ...extra]
  const add = async () => {
    const p = path.trim()
    if (!p) return
    setBusy(true)
    const e = await ds.add(p)
    setBusy(false)
    setErr(e)
    if (!e) setPath('')
  }
  return (
    <div className="tf-ds">
      {ds.loading && !ds.list && <p className="tf__hint">Looking at your datasets...</p>}
      {ds.unavailable && <p className="tf__note"><I.Info className="rz-icon" aria-hidden />The list of known datasets is not available from this server; the ticked ones are shown.</p>}
      {!ds.loading && all.length === 0 && <p className="tf__hint">No datasets yet. Add a folder below.</p>}
      <ul className="tf-ds__list">
        {all.map((d) => {
          const row = rows.find((r) => normPath(String(r.path ?? '')) === normPath(d.path))
          const on = !!row
          const hasCounts = d.images > 0 || d.captioned > 0
          return (
            <li key={d.path} className={`tf-ds__item${on ? ' tf-ds__item--on' : ''}`}>
              <div className="tf-ds__row">
                <TickBox on={on} disabled={!enabled} label={`Train on ${d.name}`} onChange={(v) => draftStore.set('datasets', v ? tickDataset(valueOf(ctx, 'datasets'), d.path, ctx.draft.values.resolutions) : untickDataset(valueOf(ctx, 'datasets'), d.path))} />
                <div className="tf-ds__name">
                  <b>{d.name}</b>
                  <small title={d.path}>{d.path}</small>
                </div>
                <div className="tf-ds__meta">
                  {hasCounts && <span>{plural(d.images, 'picture')}, {d.captioned.toLocaleString('en-US')} captioned</span>}
                  {d.mark && <span className="rz-badge rz-badge--sm">{d.mark}</span>}
                  <CheckBadge d={d} />
                </div>
              </div>
              {row && <DatasetFields row={row} enabled={enabled} />}
            </li>
          )
        })}
      </ul>
      <div className="tf-ds__add">
        <BufferedBox label="Folder that holds a dataset" placeholder="Add a folder that already holds pictures: D:/datasets/my_set" mono value={path} disabled={!enabled} onText={(t) => { setPath(t); setErr(null) }} />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={!enabled || busy || !path.trim()} onClick={() => void add()}><I.Plus className="rz-icon" aria-hidden />Add folder</button>
      </div>
      {err && <p className="tf__mark tf__mark--skipped"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
    </div>
  )
}

// ---------------------------------------------------------------- race configurations

export function RaceBody({ enabled }: { enabled: boolean }) {
  const ctx = useTrain()
  const value = valueOf(ctx, 'race_configs')
  const groups = ctx.options?.race?.groups ?? []
  const allowed = groups.length ? new Set(groups.flatMap((g) => g.keys)) : null
  const [rows, setRows] = useState<RaceDraftRow[]>(() => raceRowsFromValue(value))
  const last = useRef<unknown>(value)
  const [focused, setFocused] = useState(false)
  const waiting = 'race_configs' in ctx.shown
  /** The rows hold text that was never sent (not valid): the draft's rows do not replace it. */
  const unsent = useRef(false)
  useEffect(() => {
    if (editorShouldTake(value, last.current, focused, waiting, unsent.current)) {
      setRows(raceRowsFromValue(value))
      last.current = value
    }
  }, [value, focused, waiting])
  const parsed = raceValueFromRows(rows, allowed)
  const commit = (next: RaceDraftRow[], typed: boolean) => {
    setRows(next)
    const p = raceValueFromRows(next, allowed)
    unsent.current = !p.errors.every((e) => !e)
    if (!unsent.current) {
      last.current = p.value
      draftStore.set('race_configs', p.value, typed)
    }
  }
  const edit = (i: number, patch: Partial<RaceDraftRow>) => commit(rows.map((r, n) => (n === i ? { ...r, ...patch } : r)), true)
  return (
    <div className="tf-race" onFocusCapture={() => setFocused(true)} onBlurCapture={() => setFocused(false)}>
      {rows.length === 0 && <p className="tf__hint">No configurations yet. A race needs at least two.</p>}
      {rows.map((r, i) => {
        const over = parsed.errors[i] ? '' : Object.keys(parsed.value[i] ?? {}).filter((k) => k !== 'name').join(', ')
        const info = parsed.errors[i] || (parsed.shared[i] ? `A race shares these, so a configuration cannot change them: ${parsed.shared[i]}` : over ? `Changes ${over}` : "The page's own settings")
        const bad = !!parsed.errors[i] || !!parsed.shared[i]
        return (
          <div key={i} className="tf-race__row">
            <div className="tf-race__line">
              <BufferedBox label={`Name of configuration ${i + 1}`} placeholder={`c${i + 1}`} value={r.name} disabled={!enabled} className="tf-race__name" onText={(t) => edit(i, { name: t })} />
              <BufferedBox label={`Settings that differ in configuration ${i + 1}`} placeholder="setting=value, ..." mono value={r.text} disabled={!enabled} invalid={!!parsed.errors[i]} onText={(t) => edit(i, { text: t })} />
              <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove configuration ${i + 1}`} title="Remove this configuration" disabled={!enabled} onClick={() => commit(rows.filter((_, n) => n !== i), false)}><I.X className="rz-icon" aria-hidden /></button>
            </div>
            <p className={`tf__hint${bad ? ' tf__hint--bad' : ''}`}>{info}</p>
          </div>
        )
      })}
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!enabled} onClick={() => commit([...rows, { name: `c${rows.length + 1}`, text: '' }], false)}><I.Plus className="rz-icon" aria-hidden />Add configuration</button>
      {groups.length > 0 && (
        <details className="tf-race__may">
          <summary>What a configuration may change</summary>
          <dl>
            {groups.map((g) => (
              <div key={g.name}>
                <dt>{g.name}</dt>
                <dd>{g.keys.map((k) => <code key={k} className="tf-key">{k}</code>)}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- Merge LoRAs

interface LocalMerge {
  path: string
  strength: string
  expert: string
}

const toLocal = (v: unknown): LocalMerge[] =>
  (Array.isArray(v) ? (v as Partial<MergeRow>[]) : []).map((r) => ({ path: String(r?.path ?? ''), strength: numText(r?.strength ?? 1), expert: String(r?.expert ?? 'both') }))

export function MergeBody({ enabled }: { enabled: boolean }) {
  const ctx = useTrain()
  const value = valueOf(ctx, 'merge_loras')
  const [rows, setRows] = useState<LocalMerge[]>(() => toLocal(value))
  const last = useRef<unknown>(value)
  const [focused, setFocused] = useState(false)
  const waiting = 'merge_loras' in ctx.shown
  const unsent = useRef(false)
  const experts = hasExperts(valueOf(ctx, 'model_preset'))
  const expertOpts = expertOptions(ctx.options?.merge_experts)
  useEffect(() => {
    if (editorShouldTake(value, last.current, focused, waiting, unsent.current)) {
      setRows(toLocal(value))
      last.current = value
    }
  }, [value, focused, waiting])
  const commit = (next: LocalMerge[], typed: boolean) => {
    setRows(next)
    const out: MergeRow[] = []
    for (const r of next) {
      const s = parseNumberText(r.strength)
      if (s === 'bad' || s == null) {
        unsent.current = true
        return
      }
      out.push({ path: r.path, strength: s, expert: r.expert })
    }
    unsent.current = false
    last.current = out
    draftStore.set('merge_loras', out, typed)
  }
  const edit = (i: number, patch: Partial<LocalMerge>, typed = true) => commit(rows.map((r, n) => (n === i ? { ...r, ...patch } : r)), typed)
  return (
    <div className="tf-merge" onFocusCapture={() => setFocused(true)} onBlurCapture={() => setFocused(false)}>
      {rows.length === 0 && <p className="tf__hint">No LoRAs to merge.</p>}
      {rows.map((r, i) => (
        <div key={i} className="tf-merge__row">
          <BufferedBox label={`LoRA file ${i + 1}`} placeholder="Path of a LoRA file" mono value={r.path} disabled={!enabled} className="tf-merge__path" onText={(t) => edit(i, { path: t })} />
          <BufferedBox type="number" label={`Strength of LoRA ${i + 1}`} min={-10} max={10} step={0.05} value={r.strength} disabled={!enabled} invalid={parseNumberText(r.strength) === 'bad'} className="tf-merge__str" onText={(t, badInput) => (badInput ? (unsent.current = true, setRows(rows.map((x, n) => (n === i ? { ...x, strength: t } : x)))) : edit(i, { strength: t }))} />
          {experts && (
            <select className="rz-select tf-in tf-merge__exp" aria-label={`Expert of LoRA ${i + 1}`} disabled={!enabled} value={r.expert} onChange={(e) => edit(i, { expert: e.target.value }, false)}>
              {expertOpts.map((o) => <option key={String(o[0])} value={String(o[0])}>{o[1]}</option>)}
            </select>
          )}
          <span className="tf-merge__btns">
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Merge LoRA ${i + 1} earlier`} title="Merge it earlier" disabled={!enabled || i === 0} onClick={() => commit(moveRow(rows, i, -1), false)}><I.ArrowUp className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Merge LoRA ${i + 1} later`} title="Merge it later" disabled={!enabled || i === rows.length - 1} onClick={() => commit(moveRow(rows, i, 1), false)}><I.ArrowDown className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove LoRA ${i + 1}`} title="Remove this LoRA" disabled={!enabled} onClick={() => commit(rows.filter((_, n) => n !== i), false)}><I.X className="rz-icon" aria-hidden /></button>
          </span>
        </div>
      ))}
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!enabled} onClick={() => commit([...rows, { path: '', strength: '1', expert: 'both' }], false)}><I.Plus className="rz-icon" aria-hidden />Add a LoRA</button>
    </div>
  )
}

// ---------------------------------------------------------------- the layer boxes

/** `target_ffn_up_gate` -> "ffn up gate": used while a control has no label of its own. */
export function targetName(key: string): string {
  return key.replace(/^target_/, '').replace(/_/g, ' ')
}

export function TargetsBody({ keys, enabled }: { keys: string[]; enabled: boolean }) {
  const ctx = useTrain()
  return (
    <div className="tf-targets" role="group" aria-label="Layers to train">
      {keys.map((k) => {
        const spec = ctx.schema?.controls?.[k]
        const label = spec?.label || targetName(k)
        const off = !enabled || ctx.draft.fields[k]?.enabled === false
        return (
          <label key={k} className={`tf-multi__row${off ? ' tf-multi__row--off' : ''}`} title={ctx.draft.fields[k]?.note}>
            <TickBox on={valueOf(ctx, k) === true} disabled={off} label={label} onChange={(v) => draftStore.set(k, v)} />
            <span>{label}</span>
          </label>
        )
      })}
    </div>
  )
}
