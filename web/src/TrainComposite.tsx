// The composite controls of the Train page: the datasets picker, the race configurations, the Merge LoRAs rows and
// the layer boxes. Each is the body of a setting; TrainControls draws the label, hint and marks around it.
import { useEffect, useId, useMemo, useRef, useState, type FocusEvent, type RefObject } from 'react'
import * as I from './icons'
import { draftStore, useDatasets } from './trainData'
import {
  editorShouldTake, expertOptions, moveRow, newPair, normPath, numText, pairValue, raceOffer, readNumber, raceRowsFromValue, raceSpecs, raceValueFromRows,
  sameValue, setRowMember, tickDataset, untickDataset, type PairSpec, type RacePair
} from './trainModel'
import { BufferedBox, KeyText, Switch, TickBox, useHold, useKeepRows, useReset, useTrain, valueOf } from './trainCtx'
import type { DatasetInfo, MergeRow } from './trainTypes'
import { DatasetSidePanel } from './DatasetPage'
import { BrowseButton } from './PathBrowse'
import { AppLink } from './components'
import { DATASETS_HREF } from './route'
import { HfDialog, type HfAnswer } from './HfDialog'
import { useLocalViewer } from './useDatasets'
import { RaceGrid, RaceLength, type GridMode } from './RaceGrid'
import { buildGrid, summaryBody } from './raceGridModel'

const FALLBACK_MP = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
const FALLBACK_KINDS = ['auto', 'person', 'thing', 'style']

/**
 * After a list changed (a row removed or moved), put the focus where the person was: the first of `acts` that is on and
 * on for the row with this id, or the "Add" button when there is no row (id null). Ask before the change; it is done once
 * the list has been drawn.
 */
function useFocusAfter(box: RefObject<HTMLElement | null>, dep: unknown): (id: number | null, acts: string[]) => void {
  const want = useRef<{ id: number | null; acts: string[] } | null>(null)
  useEffect(() => {
    const w = want.current
    want.current = null
    const root = box.current
    if (!w || !root) return
    let el: HTMLElement | null = null
    if (w.id == null) el = root.querySelector<HTMLElement>('[data-act="add"]')
    else for (const a of w.acts) el ??= root.querySelector<HTMLElement>(`[data-row="${w.id}"] [data-act="${a}"]:not(:disabled)`)
    el?.focus()
  }, [dep, box])
  return (id, acts) => { want.current = { id, acts } }
}

/** A blur that only moves the focus inside the same list does not end the editing. */
const leaves = (e: FocusEvent<HTMLElement>): boolean => !(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

// ---------------------------------------------------------------- datasets

type Row = Record<string, unknown>

function RowNumber({ path, member, label, min, step, value, integer, off }: { path: string; member: string; label: string; min?: number; step?: number; value: unknown; integer?: boolean; off?: boolean }) {
  const ctx = useTrain()
  const id = useId()
  /** What is wrong with the text in the box, or null. The box holds it until it loses the focus; Start waits meanwhile. */
  const [bad, setBad] = useState<string | null>(null)
  /** The text the box gave up when it lost the focus, and why (as a single setting's box does: TrainControls' NumberControl). */
  const [left, setLeft] = useState<string | null>(null)
  const typed = useRef<string | null>(null)
  /** The value when the box took the focus: the start of a refused text ("12" of "12.5") may have been sent already. */
  const before = useRef(value)
  const sent = useRef(false)
  useHold('datasets', bad != null)
  useReset('datasets', () => {
    setBad(null)
    setLeft(null)
  })
  const line = bad ?? left
  const put = (v: unknown) => draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, member, v), true)
  return (
    <label className="tf-ds__f" onFocus={() => { before.current = value; sent.current = false }}>
      <span>{label}</span>
      <BufferedBox
        type="number"
        label={label}
        describedBy={line ? `${id}-e` : undefined}
        value={numText(value)}
        min={min}
        step={step ?? (integer ? 1 : 'any')}
        invalid={bad != null}
        disabled={off}
        onRevert={() => {
          setBad(null)
          setLeft(typed.current)
          typed.current = null
        }}
        onText={(t) => {
          const r = readNumber(t, { integer, min })
          const why = 'why' in r ? r.why : r.value == null && member === 'repeats' ? 'Repeats needs a number: 1 or more.' : null
          setLeft(null)
          setBad(why)
          typed.current = why && `${t.trim() || 'That'} was not used. ${why}`
          if (!why && 'value' in r) put(r.value)
          else if (sent.current) put(before.current)
          sent.current = !why
        }}
      />
      {line && <small id={`${id}-e`} className="tf-ds__err" role={left != null ? 'status' : undefined}>{line}</small>}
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

function DatasetFields({ row, name, enabled }: { row: Row; name: string; enabled: boolean }) {
  const ctx = useTrain()
  const path = String(row.path ?? '')
  const mp = ctx.options?.megapixels?.length ? ctx.options.megapixels : FALLBACK_MP
  const sizes = Array.isArray(row.resolutions) ? (row.resolutions as number[]) : []
  const kinds = ctx.options?.dataset_kinds?.length ? ctx.options.dataset_kinds : FALLBACK_KINDS
  const kind = typeof row.kind === 'string' && row.kind ? row.kind : 'auto'
  // which of a row's own fields the classic picker shows: the control folder (edit models), the probe prompts (LoRA Isolation)
  const shows = ctx.draft.fields.datasets?.shows ?? {}
  const setSizes = (v: number, on: boolean) => {
    const next = mp.filter((m) => (m === v ? on : sizes.includes(m)))
    if (!next.length) return
    draftStore.set('datasets', setRowMember(valueOf(ctx, 'datasets'), path, 'resolutions', next))
  }
  return (
    <div className="tf-ds__fields" role="group" aria-label={`Settings of ${name}`}>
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
      {shows.edit && <RowText path={path} member="control_dir" label="Control folder" value={row.control_dir} mono wide off={!enabled} />}
      {shows.probe && <RowText path={path} member="probe_face_prompt" label="Face probe prompt" value={row.probe_face_prompt} area wide off={!enabled} />}
      {shows.probe && <RowText path={path} member="probe_body_prompt" label="Body probe prompt" value={row.probe_body_prompt} area wide off={!enabled} />}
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
  const id = useId()
  const [path, setPath] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [hf, setHf] = useState(false)
  const local = useLocalViewer()
  /** The dataset whose page is open as a side panel (phase 5). */
  const [opened, setOpened] = useState<string | null>(null)
  const list = useRef<HTMLUListElement>(null)
  const addBox = useRef<HTMLDivElement>(null)
  /** The place in the list of an extra dataset that was just unticked: its row leaves, the next tick box gets the focus. */
  const left = useRef<number | null>(null)
  const wasBusy = useRef(false)
  const rows = (Array.isArray(valueOf(ctx, 'datasets')) ? (valueOf(ctx, 'datasets') as Row[]) : []).filter((r) => r && typeof r === 'object')
  const known = ds.list ?? []
  const knownPaths = new Set(known.map((d) => normPath(d.path)))
  const extra: DatasetInfo[] = rows.filter((r) => !knownPaths.has(normPath(String(r.path ?? '')))).map((r) => {
    const p = String(r.path ?? '')
    return { path: p, name: p.replace(/\\/g, '/').split('/').filter(Boolean).pop() ?? p, images: 0, captioned: 0 }
  })
  const all = [...known, ...extra]
  useEffect(() => {
    const at = left.current
    left.current = null
    if (at == null) return
    const ticks = list.current?.querySelectorAll<HTMLElement>('.tf-ds__row [role="checkbox"]')
    const to = ticks && ticks.length ? ticks[Math.min(at, ticks.length - 1)] : addBox.current?.querySelector<HTMLElement>('input')
    to?.focus()
  }, [all.length])
  useEffect(() => {
    // the box was disabled while the folder was added: the focus comes back to it
    if (wasBusy.current && !busy) addBox.current?.querySelector<HTMLElement>('input')?.focus()
    wasBusy.current = busy
  }, [busy])
  const add = async (picked?: string) => {
    const p = (picked ?? path).trim()
    if (!p || busy) return
    setBusy(true)
    const e = await ds.add(p)
    setBusy(false)
    setErr(e)
    if (!e) setPath('')
  }
  /** Zips were added from Hugging Face (also when some rows failed): the list is read again and the new datasets are ticked, as the classic page does. */
  const hfAdded = (a: HfAnswer) => {
    ds.reload()
    const ids = new Set((a.added ?? []).map((x) => x.id).filter((x): x is string => !!x))
    const paths = (a.datasets ?? []).filter((d) => ids.has(d.id) && d.path).map((d) => d.path)
    if (paths.length) draftStore.set('datasets', paths.reduce((r, p) => tickDataset(r, p, ctx.draft.values.resolutions), valueOf(ctx, 'datasets') as unknown))
  }
  return (
    <div className="tf-ds">
      {ds.loading && !ds.list && <p className="tf__hint">Looking at your datasets...</p>}
      {ds.unavailable && <p className="tf__note"><I.Info className="rz-icon" aria-hidden />The list of known datasets is not available from this server; the ticked ones are shown.</p>}
      {!ds.loading && all.length === 0 && <p className="tf__hint">No datasets yet. Add a folder that already holds pictures below, or make one on the <AppLink href={DATASETS_HREF} className="rz-link">Datasets page</AppLink> and add pictures to it there.</p>}
      <ul className="tf-ds__list" ref={list}>
        {all.map((d, at) => {
          const row = rows.find((r) => normPath(String(r.path ?? '')) === normPath(d.path))
          const on = !!row
          const hasCounts = d.images > 0 || d.captioned > 0
          const isExtra = !knownPaths.has(normPath(d.path))
          return (
            <li key={d.path} className={`tf-ds__item${on ? ' tf-ds__item--on' : ''}`}>
              <div className="tf-ds__row">
                <TickBox on={on} disabled={!enabled} label={`Train on ${d.name}`} onChange={(v) => {
                  if (!v && isExtra) left.current = at
                  draftStore.set('datasets', v ? tickDataset(valueOf(ctx, 'datasets'), d.path, ctx.draft.values.resolutions) : untickDataset(valueOf(ctx, 'datasets'), d.path))
                }} />
                <div className="tf-ds__name">
                  <b>{d.name}</b>
                  <small title={d.path}>{d.path}</small>
                </div>
                <div className="tf-ds__meta">
                  {hasCounts && <span>{plural(d.images, 'picture')}, {d.captioned.toLocaleString('en-US')} captioned</span>}
                  {d.mark && <span className="rz-badge rz-badge--sm">{d.mark}</span>}
                  <CheckBadge d={d} />
                  <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Open ${d.name}`} onClick={() => setOpened(d.path)}><I.FolderOpen className="rz-icon" aria-hidden />Open</button>
                </div>
              </div>
              {row && <DatasetFields row={row} name={d.name} enabled={enabled} />}
            </li>
          )
        })}
      </ul>
      <div className="tf-ds__add" ref={addBox}>
        <BufferedBox label="Folder that holds a dataset" describedBy={err ? `${id}-e` : undefined} placeholder="Add a folder that already holds pictures: D:/datasets/my_set" mono value={path} disabled={!enabled || busy} onEnter={() => void add()} onText={(t) => { setPath(t); setErr(null) }} />
        <BrowseButton kind="dir" label="Folder that holds a dataset" value={path} disabled={!enabled || busy} onPick={(v) => { setPath(v); void add(v) }} />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={!enabled || busy || !path.trim()} onClick={() => void add()}><I.Plus className="rz-icon" aria-hidden />Add folder</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={!enabled || busy} onClick={() => setHf(true)}><I.Cloud className="rz-icon" aria-hidden />Add from Hugging Face zip</button>
      </div>
      {err && <p id={`${id}-e`} className="tf__mark tf__mark--skipped"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
      {hf && <HfDialog local={local.local} onClose={() => setHf(false)} onAdded={hfAdded} onChanged={ds.reload} onDone={() => { setHf(false); ds.reload() }} />}
      {opened && <DatasetSidePanel key={opened} path={opened} onClose={() => setOpened(null)} />}
    </div>
  )
}

// ---------------------------------------------------------------- race configurations

/** A pair with an id of its own, so a box keeps its own text with its own pair through removing. */
interface LocalPair extends RacePair {
  id: number
}

interface LocalRace {
  /** Stays with the row through removing, so a box keeps its own text with its own row. */
  id: number
  name: string
  pairs: LocalPair[]
}

function PairControl({ spec, pair, row, enabled, error, onChange }: { spec: PairSpec; pair: LocalPair; row: number; enabled: boolean; error: boolean; onChange: (patch: Partial<RacePair>, typed: boolean) => void }) {
  const label = `${spec.label} of configuration ${row + 1}`
  switch (spec.kind) {
    case 'switch':
      return <Switch on={pair.value === true} onChange={(v) => onChange({ value: v }, false)} label={label} disabled={!enabled} />
    case 'select': {
      const at = spec.choices.findIndex((c) => sameValue(c[0], pair.value))
      return (
        <select className="rz-select tf-in" aria-label={label} disabled={!enabled} value={at} onChange={(e) => { const c = spec.choices[Number(e.target.value)]; if (c) onChange({ value: c[0] }, false) }}>
          {at < 0 && <option value={-1}>Choose</option>}
          {spec.choices.map((c, i) => <option key={i} value={i}>{c[1]}</option>)}
        </select>
      )
    }
    case 'names': {
      const on = Array.isArray(pair.value) ? (pair.value as string[]) : []
      return (
        <div className="tf-multi" role="group" aria-label={label}>
          {spec.choices.map((c) => {
            const name = String(c[0])
            return (
              <label key={name} className="tf-multi__row">
                <TickBox on={on.includes(name)} disabled={!enabled} label={`${c[1]} (${label})`} onChange={(v) => onChange({ value: spec.choices.map((x) => String(x[0])).filter((x) => (x === name ? v : on.includes(x))) }, false)} />
                <span>{c[1]}</span>
              </label>
            )
          })}
        </div>
      )
    }
    default:
      return (
        <BufferedBox
          label={label}
          type={spec.kind === 'number' ? 'number' : 'text'}
          step={spec.kind === 'number' ? 'any' : undefined}
          min={spec.rule?.min}
          mono={spec.kind !== 'number'}
          placeholder={spec.kind === 'numbers' ? '0.9, 0.99' : undefined}
          value={pair.text}
          disabled={!enabled}
          invalid={error}
          onText={(t) => onChange({ text: t }, true)}
        />
      )
  }
}

export function RaceBody({ enabled }: { enabled: boolean }) {
  const ctx = useTrain()
  const uid = useId()
  const value = valueOf(ctx, 'race_configs')
  const specs = useMemo(() => raceSpecs(ctx.schema, ctx.draft), [ctx.schema, ctx.draft])
  const offer = useMemo(() => raceOffer(specs, ctx.options?.race), [specs, ctx.options?.race])
  const checks = ctx.draft.fields.race_configs?.checks ?? []
  const nid = useRef(0)
  const fresh = (v: unknown): LocalRace[] =>
    raceRowsFromValue(v, specs).map((r) => ({ id: ++nid.current, name: r.name, pairs: r.pairs.map((p) => ({ ...p, id: ++nid.current })) }))
  // an editor that comes back finds the rows that were never sent (not valid yet) and starts from them
  const [rows, setRows] = useState<LocalRace[]>(() => {
    const kept = draftStore.keptRows('race_configs') as LocalRace[] | undefined
    if (!kept) return fresh(value)
    nid.current = Math.max(0, ...kept.flatMap((r) => [r.id, ...r.pairs.map((p) => p.id)]))
    return kept
  })
  const last = useRef<unknown>(value)
  const [focused, setFocused] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const waiting = 'race_configs' in ctx.shown
  const parsed = raceValueFromRows(rows, specs)
  /** A pair holds text that cannot be read, so it was never sent: the draft's rows do not replace it, and Start waits. */
  const unsent = parsed.errors.some((e) => !!e)
  useKeepRows('race_configs', unsent, rows)
  const focusAfter = useFocusAfter(box, rows)
  useEffect(() => {
    if (editorShouldTake(value, last.current, focused, waiting, unsent)) {
      setRows(fresh(value))
      last.current = value
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, focused, waiting])
  useReset('race_configs', () => {
    setRows(fresh(value))
    last.current = value
  })
  const commit = (next: LocalRace[], typed: boolean) => {
    setRows(next)
    const p = raceValueFromRows(next, specs)
    if (p.errors.every((e) => !e)) {
      last.current = p.value
      draftStore.set('race_configs', p.value, typed)
    }
  }
  const editRow = (i: number, patch: Partial<LocalRace>, typed: boolean) => commit(rows.map((r, n) => (n === i ? { ...r, ...patch } : r)), typed)
  const editPair = (i: number, id: number, patch: Partial<RacePair>, typed: boolean) =>
    editRow(i, { pairs: rows[i].pairs.map((p) => (p.id === id ? { ...p, ...patch } : p)) }, typed)
  const addPair = (i: number, key: string) => {
    const spec = specs.get(key)
    if (!spec) return
    editRow(i, { pairs: [...rows[i].pairs, { ...newPair(spec, ctx.draft.values[key]), id: ++nid.current }] }, false)
  }
  /** The new row's name: c<n> for the n-th row, or the next number no row has (the server refuses a race with a name twice). */
  const freeName = (): string => {
    const taken = new Set(rows.map((r, i) => r.name.trim() || `c${i + 1}`))
    let n = rows.length + 1
    while (taken.has(`c${n}`)) n++
    return `c${n}`
  }
  /** "Fill a grid": the new racers hold the base values; the rows already made stay unless the person chose to replace them. */
  const fillGrid = (count: number, keys: string[], mode: GridMode) => {
    const kept = mode === 'add' ? rows : []
    const made = buildGrid(count, keys, specs, ctx.draft.values, kept.map((r) => r.name)).map((r) => ({ id: ++nid.current, name: r.name, pairs: r.pairs.map((p) => ({ ...p, id: ++nid.current })) }))
    commit([...kept, ...made], false)
  }
  const lengthBody = summaryBody(rows.length, (k) => valueOf(ctx, k))
  return (
    <div className="tf-race" ref={box} data-editing={focused || undefined} onFocusCapture={() => setFocused(true)} onBlurCapture={(e) => { if (leaves(e)) setFocused(false) }}>
      {rows.length === 0 && <p className="tf__hint">No configurations yet. A race needs at least two.</p>}
      {rows.map((r, i) => {
        const err = parsed.errors[i]
        const check = checks[i] ?? ''
        const used = new Set(r.pairs.map((p) => p.key))
        return (
          <div key={r.id} className="tf-race__row" data-row={r.id}>
            <div className="tf-race__line">
              <BufferedBox label={`Name of configuration ${i + 1}`} placeholder={`c${i + 1}`} value={r.name} disabled={!enabled} className="tf-race__name" onText={(t) => editRow(i, { name: t }, true)} />
              <span className="tf-race__n rz-faint">{r.pairs.length ? plural(r.pairs.length, 'setting') + ' differ' : "Uses the page's own settings"}</span>
              <button type="button" className="rz-iconbtn rz-iconbtn--sm" data-act="remove" aria-label={`Remove configuration ${i + 1}`} title="Remove this configuration" disabled={!enabled} onClick={() => { focusAfter(rows[i + 1]?.id ?? rows[i - 1]?.id ?? null, ['remove']); commit(rows.filter((_, n) => n !== i), false) }}><I.X className="rz-icon" aria-hidden /></button>
            </div>
            {r.pairs.length > 0 && (
              <ul className="tf-race__pairs">
                {r.pairs.map((p) => {
                  const spec = specs.get(p.key)
                  const bad = !p.odd && spec ? !pairValue(spec, p).ok : false
                  return (
                    <li key={p.id} className={`tf-race__pair${p.odd ? ' tf-race__pair--odd' : ''}`} data-pair={p.key}>
                      {p.odd || !spec ? (
                        <>
                          <code className="tf-key tf-race__k">{p.key}</code>
                          <span className="tf-race__v tf-race__v--odd" title="The editor cannot change this one. It is kept as it is.">{p.text}</span>
                        </>
                      ) : (
                        <>
                          <span className="tf-race__k">{spec.label}</span>
                          <span className="tf-race__v"><PairControl spec={spec} pair={p} row={i} enabled={enabled} error={bad} onChange={(patch, typed) => editPair(i, p.id, patch, typed)} /></span>
                        </>
                      )}
                      <button type="button" className="rz-iconbtn rz-iconbtn--sm" data-act="remove-pair" aria-label={`Remove ${spec?.label ?? p.key} from configuration ${i + 1}`} title="Remove this setting" disabled={!enabled} onClick={() => editRow(i, { pairs: r.pairs.filter((x) => x.id !== p.id) }, false)}><I.X className="rz-icon" aria-hidden /></button>
                    </li>
                  )
                })}
              </ul>
            )}
            {offer.length > 0 && (
              <select className="rz-select tf-in tf-race__add" aria-label={`Add a setting to configuration ${i + 1}`} disabled={!enabled} value="" onChange={(e) => { if (e.target.value) addPair(i, e.target.value) }}>
                <option value="">Add a setting that differs...</option>
                {offer.map((g) => {
                  const keys = g.keys.filter((k) => !used.has(k))
                  return keys.length ? <optgroup key={g.name} label={g.name}>{keys.map((k) => <option key={k} value={k}>{specs.get(k)?.label ?? k}</option>)}</optgroup> : null
                })}
              </select>
            )}
            {err && <p id={`${uid}-r${r.id}`} className="tf__hint tf__hint--bad">{err} The list is not sent until every value can be read.</p>}
            {!err && check && <p id={`${uid}-r${r.id}`} className="tf__hint tf__hint--bad">{check}</p>}
          </div>
        )
      })}
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-act="add" disabled={!enabled} onClick={() => commit([...rows, { id: ++nid.current, name: freeName(), pairs: [] }], false)}><I.Plus className="rz-icon" aria-hidden />Add configuration</button>
      <RaceGrid enabled={enabled} offer={offer} specs={specs} existing={rows.length} onCreate={fillGrid} />
      <RaceLength body={lengthBody} />
    </div>
  )
}

// ---------------------------------------------------------------- Merge LoRAs

interface LocalMerge {
  /** Stays with the row through removing and moving. */
  id: number
  path: string
  strength: string
  expert: string
}

/** What is wrong with a strength text, or null. An emptied box is a strength of none (null), which the server's checks name. */
function strengthError(text: string): string | null {
  return 'why' in readNumber(text) ? 'The strength is not a number.' : null
}

export function MergeBody({ enabled }: { enabled: boolean }) {
  const ctx = useTrain()
  const uid = useId()
  const value = valueOf(ctx, 'merge_loras')
  const nid = useRef(0)
  const fresh = (v: unknown): LocalMerge[] =>
    (Array.isArray(v) ? (v as Partial<MergeRow>[]) : []).map((r) => ({ id: ++nid.current, path: String(r?.path ?? ''), strength: numText(r?.strength), expert: String(r?.expert ?? 'both') }))
  const [rows, setRows] = useState<LocalMerge[]>(() => {
    const kept = draftStore.keptRows('merge_loras') as LocalMerge[] | undefined
    if (!kept) return fresh(value)
    nid.current = Math.max(0, ...kept.map((r) => r.id))
    return kept
  })
  const last = useRef<unknown>(value)
  const [focused, setFocused] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const waiting = 'merge_loras' in ctx.shown
  const unsent = rows.some((r) => strengthError(r.strength) != null)
  useKeepRows('merge_loras', unsent, rows)
  const focusAfter = useFocusAfter(box, rows)
  // the Expert choice is for the models that have two experts (Wan 2.2 A14B): the draft says so
  const experts = ctx.draft.fields.merge_loras?.shows?.expert === true
  const expertOpts = expertOptions(ctx.options?.merge_experts, ctx.schema?.controls?.merge_loras?.rows_of?.expert?.option_pairs)
  useEffect(() => {
    if (editorShouldTake(value, last.current, focused, waiting, unsent)) {
      setRows(fresh(value))
      last.current = value
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, focused, waiting])
  useReset('merge_loras', () => {
    setRows(fresh(value))
    last.current = value
  })
  const commit = (next: LocalMerge[], typed: boolean) => {
    setRows(next)
    const out: MergeRow[] = []
    for (const r of next) {
      const s = readNumber(r.strength)
      if ('why' in s) return
      out.push({ path: r.path, strength: s.value, expert: r.expert })
    }
    last.current = out
    draftStore.set('merge_loras', out, typed)
  }
  const edit = (i: number, patch: Partial<LocalMerge>, typed = true) => commit(rows.map((r, n) => (n === i ? { ...r, ...patch } : r)), typed)
  const move = (i: number, step: number) => {
    focusAfter(rows[i].id, step < 0 ? ['earlier', 'later'] : ['later', 'earlier'])
    commit(moveRow(rows, i, step), false)
  }
  return (
    <div className="tf-merge" ref={box} data-editing={focused || undefined} onFocusCapture={() => setFocused(true)} onBlurCapture={(e) => { if (leaves(e)) setFocused(false) }}>
      {rows.length === 0 && <p className="tf__hint">No LoRAs to merge.</p>}
      {rows.map((r, i) => {
        const why = strengthError(r.strength)
        return (
          <div key={r.id} className="tf-merge__item" data-row={r.id}>
            <div className="tf-merge__row">
              <BufferedBox label={`LoRA file ${i + 1}`} placeholder="Path of a LoRA file" mono value={r.path} disabled={!enabled} className="tf-merge__path" onText={(t) => edit(i, { path: t })} />
              <BrowseButton kind="file" label={`LoRA file ${i + 1}`} value={r.path} disabled={!enabled} onPick={(v) => edit(i, { path: v }, false)} />
              <BufferedBox type="number" label={`Strength of LoRA ${i + 1}`} describedBy={why ? `${uid}-s${r.id}` : undefined} min={-10} max={10} step={0.05} value={r.strength} disabled={!enabled} invalid={why != null} className="tf-merge__str" onText={(t) => edit(i, { strength: t })} />
              {experts && (
                <select className="rz-select tf-in tf-merge__exp" aria-label={`Expert of LoRA ${i + 1}`} disabled={!enabled} value={r.expert} onChange={(e) => edit(i, { expert: e.target.value }, false)}>
                  {expertOpts.map((o) => <option key={String(o[0])} value={String(o[0])}>{o[1]}</option>)}
                </select>
              )}
              <span className="tf-merge__btns">
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" data-act="earlier" aria-label={`Merge LoRA ${i + 1} earlier`} title="Merge it earlier" disabled={!enabled || i === 0} onClick={() => move(i, -1)}><I.ArrowUp className="rz-icon" aria-hidden /></button>
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" data-act="later" aria-label={`Merge LoRA ${i + 1} later`} title="Merge it later" disabled={!enabled || i === rows.length - 1} onClick={() => move(i, 1)}><I.ArrowDown className="rz-icon" aria-hidden /></button>
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" data-act="remove" aria-label={`Remove LoRA ${i + 1}`} title="Remove this LoRA" disabled={!enabled} onClick={() => { focusAfter(rows[i + 1]?.id ?? rows[i - 1]?.id ?? null, ['remove']); commit(rows.filter((_, n) => n !== i), false) }}><I.X className="rz-icon" aria-hidden /></button>
              </span>
            </div>
            {why && <p id={`${uid}-s${r.id}`} className="tf__hint tf__hint--bad">{why} The list is not sent until every strength is a number.</p>}
          </div>
        )
      })}
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-act="add" disabled={!enabled} onClick={() => commit([...rows, { id: ++nid.current, path: '', strength: '1', expert: 'both' }], false)}><I.Plus className="rz-icon" aria-hidden />Add a LoRA</button>
    </div>
  )
}

// ---------------------------------------------------------------- the layer boxes

export function TargetsBody({ keys, enabled }: { keys: string[]; enabled: boolean }) {
  const ctx = useTrain()
  const uid = useId()
  return (
    <div className="tf-targets" role="group" aria-label="Layers to train">
      {keys.map((k) => {
        const spec = ctx.schema?.controls?.[k]
        const off = !enabled || ctx.draft.fields[k]?.enabled === false
        const note = ctx.draft.fields[k]?.note
        return (
          <label key={k} className={`tf-multi__row${off ? ' tf-multi__row--off' : ''}`} title={note}>
            <TickBox on={valueOf(ctx, k) === true} disabled={off} label={spec?.label || k} describedBy={note ? `${uid}-${k}` : undefined} onChange={(v) => draftStore.set(k, v)} />
            <span>{spec?.label ? spec.label : <KeyText k={k} />}</span>
            {note && <span id={`${uid}-${k}`} className="rz-sr">{note}</span>}
          </label>
        )
      })}
    </div>
  )
}
