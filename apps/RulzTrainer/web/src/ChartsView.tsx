import { useMemo, useState } from 'react'
import { Chart } from './Chart'
import { useKept } from './kept'
import { buildOption } from './chartOptions'
import {
  bleedRows, Column, configLabel, gradSpecs, gradSummary, identityChips, identitySpecs, Left, likenessSpecs, LOSS_WATCH_COLUMNS, lossSpecs, lossWatchLine, Metric,
  pageOf, peopleRows, placeSpecs, probeChips, raceGapSpecs, raceHeldSpecs, raceKindOf, rateSpecs, REGION_LABEL, REGION_WATCH_COLUMNS, sortRows, Spec, sweepConfigs, sweepGapSpecs,
  SweepRegion, sweepRegionSpecs, SweepSource, SWEEP_REGIONS, TableRow, timeNotes
} from './chartsModel'
import * as I from './icons'
import { ClarityPanel, NotComparable, Softer } from './ClarityParts'
import { raceClarityCell } from './clarityModel'
import { runPath } from './api'
import { ScrollBox, XSwitch } from './ui'
import { basisText, useXMode, XMode } from './xaxis'
import type { StatusAnswer } from './runTypes'
import { FoldCard, foldSlug } from './FoldCard'

const SMOOTH_KEY = 'rulz.smoothing'

interface Placed {
  specs: Spec[]
  left: Left
}

function mergeLeft(list: Left[]): Left {
  const out: Left = {}
  for (const l of list) {
    for (const k of Object.keys(l) as (keyof Left)[]) {
      const cur = (out[k] ??= [])
      for (const v of l[k] ?? []) if (!cur.includes(v)) cur.push(v)
    }
  }
  return out
}

/** The loss and gradient smoothing the run page uses (Compare draws its loss line with the same value). */
export function readSmooth(): number {
  try {
    const v = Number(localStorage.getItem(SMOOTH_KEY))
    return localStorage.getItem(SMOOTH_KEY) != null && v >= 0 && v <= 0.98 ? v : 0.8
  } catch {
    return 0.8
  }
}

function SeriesChart(props: { label: string; specs: Spec[]; mode: XMode; y?: { min?: number; max?: number; decimals?: number; suffix?: string; sci?: boolean }; xFromZero?: boolean; empty: string }) {
  const has = props.specs.some((s) => s.data.length > 0)
  if (!has) return <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{props.empty}</span></div>
  return <Chart className="cv-chart" label={props.label} deps={[props.specs, props.mode]} make={(c) => buildOption({ specs: props.specs, mode: props.mode, y: props.y, xFromZero: props.xFromZero }, c)} />
}

function Chips({ list }: { list: { label: string; value: string; warn?: boolean }[] }) {
  if (!list.length) return null
  return (
    <div className="cv-chips">
      {list.map((c) => (
        <span key={c.label} className={`cv-chip${c.warn ? ' cv-chip--warn' : ''}`}>
          {c.warn && <I.Warn className="rz-icon" aria-hidden />}
          <span className="rz-faint">{c.label}</span> <b className="rz-tnum">{c.value}</b>
        </span>
      ))}
    </div>
  )
}

function Section(props: { title: string; sub?: string; right?: React.ReactNode; children: React.ReactNode; id?: string }) {
  return (
    <FoldCard fold={`charts:${foldSlug(props.title)}`} title={props.title} className="cv-sec" id={props.id} head={props.right}>
      {props.sub && <p className="cv-hint">{props.sub}</p>}
      {props.children}
    </FoldCard>
  )
}

export function DataTable(props: { label: string; columns: Column[]; rows: TableRow[]; pageSize?: boolean; /** Where the sort and page are kept for the next visit (a run's id and the table). */ keep?: string }) {
  const kk = props.keep ?? `table:${props.label}`
  const [sort, setSort] = useKept<{ key: string; desc: boolean } | null>(`${kk}:sort`, null)
  const [page, setPage] = useKept(`${kk}:page`, 0)
  const sorted = useMemo(() => sortRows(props.rows, sort?.key ?? null, sort?.desc ?? false), [props.rows, sort])
  const p = props.pageSize === false ? { rows: sorted, pages: 1, page: 0 } : pageOf(sorted, page)
  return (
    <ScrollBox className="cv-tablewrap" label={`${props.label}, table`}>
      <table className="cv-table" aria-label={props.label}>
        <thead>
          <tr>
            {props.columns.map((c) => (
              <th key={c.key} className={c.align === 'left' ? 'cv-left' : undefined} aria-sort={sort?.key === c.key ? (sort.desc ? 'descending' : 'ascending') : undefined}>
                {c.sortable ? (
                  <button type="button" className="cv-sort" onClick={() => { setSort(sort?.key === c.key ? { key: c.key, desc: !sort.desc } : { key: c.key, desc: false }); setPage(0) }}>
                    {c.label}{sort?.key === c.key && (sort.desc ? <I.ArrowDown className="rz-icon" aria-hidden /> : <I.ArrowUp className="rz-icon" aria-hidden />)}
                  </button>
                ) : c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {p.rows.map((r, i) => (
            <tr key={String(r.path ?? r.image ?? r.name ?? i)}>
              {props.columns.map((c) => (
                <td key={c.key} className={c.align === 'left' ? 'cv-left' : 'rz-tnum'}>
                  {r[c.key] == null || r[c.key] === '' ? '-' : String(r[c.key])}
                  {typeof r[`${c.key}__softer`] === 'number' && <> <Softer pct={r[`${c.key}__softer`] as number} where={`${String(r.name ?? '')} ${c.label}`} /></>}
                  {r[`${c.key}__mixed`] === true && <> <NotComparable text="Not comparable (different picture size)" /></>}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {p.pages > 1 && (
        <div className="cv-pager">
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Previous page" title="Previous page" disabled={p.page <= 0} onClick={() => setPage(p.page - 1)}><I.ChevronLeft className="rz-icon" aria-hidden /></button>
          <span className="rz-muted rp-small">Page {p.page + 1} of {p.pages} ({props.rows.length} rows)</span>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Next page" title="Next page" disabled={p.page >= p.pages - 1} onClick={() => setPage(p.page + 1)}><I.ChevronRight className="rz-icon" aria-hidden /></button>
        </div>
      )}
    </ScrollBox>
  )
}

const RACE_COLUMNS: Column[] = [
  { key: 'name', label: 'Configuration', align: 'left' }, { key: 'state', label: 'Status', align: 'left' }, { key: 'at', label: 'At step' },
  { key: 'score', label: 'Score now' }, { key: 'face', label: 'Face now' }, { key: 'body', label: 'Body now' }, { key: 'drift', label: 'Off-prompt now' },
  { key: 'clarityFace', label: 'Clarity face' }, { key: 'clarityBody', label: 'Clarity body' },
  { key: 'rounds', label: 'Score after each round', align: 'left' }, { key: 'settings', label: 'Settings', align: 'left' }
]

function raceRows(st: NonNullable<StatusAnswer['status']>): TableRow[] {
  const rc = st.race
  if (!rc) return []
  const f1 = (x: unknown): string => (typeof x === 'number' ? `${x.toFixed(1)}%` : 'n/a')
  const part = (kind: 'face' | 'body', n: string): string => f1((rc[kind]?.[n] ?? [null])[0])
  return (rc.names ?? []).map((n) => {
    const dropped = rc.dropped ?? {}
    const manual = (rc.manual ?? []).includes(n)
    const relayDone = rc.follow && (rc.finished ?? []).includes(n)
    let state = rc.winner === n ? 'winner'
      : relayDone ? 'finished (lost the last round)'
        : n in dropped && manual ? `dropped by you in round ${dropped[n]}`
          : n in dropped && (rc.drifted ?? []).includes(n) ? `out after round ${dropped[n]} (its probes left their prompts' frame)`
            : n in dropped ? `out after round ${dropped[n]}`
              : (rc.lanes ?? []).includes(n) || (rc.active === n && !rc.parallel) ? 'training' : 'waiting its turn'
    if (rc.awaiting && (rc.alive ?? []).includes(n)) state = `waiting for your pick${rc.awaiting === n ? ' (highest score)' : ''}`
    else if (rc.follow && rc.leader === n && !rc.winner) state += ' (led the last round)'
    const hist = rc.history ?? []
    const spared = (hist[hist.length - 1]?.spared ?? {})[n]
    if (spared && !(n in dropped)) state += ` (kept after ${spared} probes without improvement: rising again)`
    const rounds = hist.filter((h) => n in h.scores).map((h) => `${f1(h.scores[n])}${(h as { steps?: Record<string, number> }).steps?.[n] != null ? ` @${(h as { steps?: Record<string, number> }).steps![n]}` : ''}`).join(' / ')
    const at = rc.score_steps?.[n]
    const drift = rc.prompt_drift?.[n]
    const cl = raceClarityCell(rc.clarity, n)
    return {
      name: n, state, at: at == null ? '-' : `step ${at}`, score: f1(rc.scores?.[n]), face: part('face', n), body: part('body', n),
      drift: drift == null ? '-' : `${Math.round(100 * drift)}%`, rounds: rounds || '-', settings: rc.settings?.[n] || 'the page\'s own settings',
      clarityFace: cl.face, clarityBody: cl.body,
      clarityFace__softer: cl.softer.face, clarityBody__softer: cl.softer.body, clarityFace__mixed: cl.mixed.face, clarityBody__mixed: cl.mixed.body
    }
  })
}

const ALL_METRICS: Set<Metric> = new Set<Metric>(['combined', 'face', 'body'])

export function ChartsView({ answer, job, state = null, reload }: { answer: StatusAnswer; job: string; /** The run's state and a refresh of its answer (Measure clarity). */ state?: string | null; reload?: () => void }) {
  const st = answer.status
  const record = answer.record
  const mode = useXMode()
  const [smooth, setSmooth] = useState(readSmooth)
  const kept = `run:${answer.canonical}:charts`
  const [metrics, setMetrics] = useKept<Set<Metric>>(`${kept}:metrics`, ALL_METRICS)
  const [cfg, setCfg] = useKept(`${kept}:cfg`, 0)
  const src = (st ?? record ?? {}) as Record<string, unknown>
  const kind = raceKindOf(st, record)
  const raceNames = (st?.race?.names ?? []).join(', ')

  const setSmoothKept = (v: number) => {
    setSmooth(v)
    try {
      localStorage.setItem(SMOOTH_KEY, String(v))
    } catch {
      /* blocked storage */
    }
  }
  // the clock changes at every step: only a chart drawn by time is built again for it
  const clock = mode === 'time' ? st?.clock : null
  const racerClocks = mode === 'time' ? st?.clock_racers : null
  const place = (specs: Spec[]): Placed => {
    const l: Left = {}
    return { specs: placeSpecs(specs, mode, src, l), left: l }
  }
  const lossP = useMemo(() => place(lossSpecs(st, smooth, mode)), [st?.losses, st?.id_losses, st?.step, st?.race_step, clock, racerClocks, smooth, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const gradP = useMemo(() => place(gradSpecs(st, smooth, mode)), [st?.grad_norms, st?.grad_clip, st?.step, st?.race_step, clock, racerClocks, smooth, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const rateP = useMemo(() => place(rateSpecs(st)), [st?.lr_pools, clock, racerClocks, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const likeP = useMemo(() => place(likenessSpecs(st, record, metrics, true)), [st?.probes, st?.likeness, st?.race?.names, clock, racerClocks, record, metrics, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const identP = useMemo((): Placed => {
    if (mode === 'time' && st?.clock_racers && Object.keys(st.clock_racers as object).length) {
      return { specs: [], left: identitySpecs(st).length ? { race_identity: ['this run'] } : {} }
    }
    return place(identitySpecs(st))
  }, [st?.face_scores, st?.face_ref_similarity, clock, racerClocks, mode]) // eslint-disable-line react-hooks/exhaustive-deps

  const configs = sweepConfigs(st)
  const chosen: SweepSource | null = configs.length ? configs[Math.min(cfg, configs.length - 1)] : ((st?.region_sweep as SweepSource | null) ?? null)
  const history = chosen?.history ?? []
  const racedClocks = !!(st?.clock_racers && Object.keys(st.clock_racers as object).length)
  const sweepP = useMemo((): Placed => {
    if (mode === 'time' && racedClocks && !configs.length) return { specs: [], left: history.length ? { race_sweeps: ['this run'] } : {} }
    return place(configs.length ? raceGapSpecs(configs) : sweepGapSpecs(history))
  }, [st?.region_sweep, st?.region_sweep_race, clock, racerClocks, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const raceHeldP = useMemo(() => place(raceHeldSpecs(configs)), [st?.region_sweep_race, clock, racerClocks, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const regionCharts = useMemo(() => SWEEP_REGIONS.map((r) => {
    const group = configs.length ? (chosen?.config ?? null) : null
    const raw = sweepRegionSpecs(history, r, chosen?.best, group)
    const p = mode === 'time' && racedClocks && !configs.length ? { specs: [], left: {} as Left } : place(raw)
    return { region: r as SweepRegion, specs: p.specs, left: p.left, needed: configs.length ? 1 : 2 }
  }), [st?.region_sweep, st?.region_sweep_race, clock, racerClocks, cfg, mode]) // eslint-disable-line react-hooks/exhaustive-deps
  const regionShown = regionCharts.filter((r) => r.specs.some((s) => s.data.length >= r.needed))

  const probes = st?.probes ?? []
  const chips = probeChips(st)
  const people = peopleRows(st, job)
  const bleed = bleedRows([...probes].reverse().find((p) => p.bleed))
  const gs = gradSummary(st)
  const rateCount = rateSpecs(st).length
  const lw = st?.loss_watch as { rows?: TableRow[]; epoch?: number } | null | undefined
  const rw = st?.region_watch as { rows?: TableRow[]; epoch?: number; step?: number } | null | undefined
  const ba = st?.block_audit as { step?: number; line?: string } | null | undefined
  const idChips = identityChips(st)
  const loss = lossP.specs
  const grad = gradP.specs
  const like = likeP.specs
  const ident = identP.specs
  const sweepGap = sweepP.specs
  const left = mergeLeft([lossP.left, gradP.left, rateP.left, likeP.left, identP.left, sweepP.left, raceHeldP.left, ...regionCharts.map((r) => r.left)])
  const hasLoss = loss.some((s) => s.data.length)
  const hasAny = !!(st?.losses?.length || probes.length || record?.probes || st?.face_scores || gs || lw || rw || chosen)
  const racers = st?.race?.names ?? []
  const toggle = (m: Metric) => setMetrics((s) => {
    const n = new Set(s)
    if (n.has(m)) n.delete(m)
    else n.add(m)
    return n
  })
  const notes = timeNotes(mode === 'time' ? left : {}, mode === 'time' ? kind : '', raceNames)
  const noClockText = (had: boolean): string => (mode === 'time' && had ? 'This run has no training time recorded, so it cannot be drawn by time. Switch the charts to Steps.' : '')

  if (!st && !record) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>This run has no charts to show: nothing was kept.</span></div>
  return (
    <div className="cv">
      <div className="cv-bar">
        <XSwitch />
        <label className="cv-smooth rp-small" title="How much the loss and gradient lines are smoothed. It is the classic Smoothing slider.">
          <span className="rz-faint">Smoothing</span>
          <input type="range" min={0} max={0.98} step={0.02} value={smooth} aria-label="Smoothing" onChange={(e) => setSmoothKept(Number(e.target.value))} />
          <b className="rz-tnum">{smooth.toFixed(2)}</b>
        </label>
        {!st && <span className="rz-muted rp-small"><I.Info className="rz-icon" aria-hidden /> The run's folder is gone: the loss, gradient and sample charts were not kept. The likeness comes from the record.</span>}
      </div>

      {st && (
        <Section title="Loss" sub={`Loss by ${basisText(mode)}; the id loss, when the run records it, is on the second axis.`}>
          <SeriesChart label="Loss" specs={loss} mode={mode} empty={noClockText(!!st.losses?.length) || (st.losses?.length ? 'The loss chart is empty.' : 'The loss chart appears after the first steps.')} />
        </Section>
      )}

      {(probes.length > 0 || like.length > 0) && (
        <Section
          title="Likeness probes and controller"
          sub={`Likeness by ${basisText(mode)}. It is on a 0 to 100 scale: 0 is a stranger, 100 is your references. The thick line is the combined score; dots are single probes.`}
          right={<><span className="grow" />{answer.canonical && <a className="rz-btn rz-btn--secondary rz-btn--sm" href={runPath(answer.canonical, '/likeness.xlsx')}><I.FileSpreadsheet className="rz-icon" aria-hidden />Likeness spreadsheet (.xlsx)</a>}</>}
        >
          <Chips list={chips} />
          {racers.length > 0 && (
            <div className="cv-metrics" role="group" aria-label="Lines per configuration">
              {(['combined', 'face', 'body'] as Metric[]).map((m) => (
                <button key={m} type="button" className="rz-chip" aria-pressed={metrics.has(m)} title={`Show or hide every configuration's ${m} line`} onClick={() => toggle(m)}>{m[0].toUpperCase() + m.slice(1)}</button>
              ))}
            </div>
          )}
          <SeriesChart label="Likeness" specs={like} mode={mode} y={{ min: 0, max: 100, decimals: 0 }} xFromZero empty={noClockText(true) || 'Likeness appears after the first probe.'} />
          {people.length > 0 && (
            <DataTable label="Likeness per person" pageSize={false} columns={[
              { key: 'name', label: 'Person', align: 'left' }, { key: 'combined', label: 'Combined now' }, { key: 'face', label: 'Face now' }, { key: 'body', label: 'Body now' },
              { key: 'clarityFace', label: 'Clarity face' }, { key: 'clarityBody', label: 'Clarity body' },
              { key: 'best', label: 'Best' }, { key: 'bestStep', label: 'Best at step' }, { key: 'file', label: 'Best file', align: 'left' }
            ]} rows={people.map((p) => ({ ...p, name: p.name + (p.weakest ? ' (weakest)' : '') }))} />
          )}
          {people.length > 0 && bleed.length > 0 && (
            <>
              <p className="cv-hint">Bleed: how much one person's face renders look like another person's references. Shown only, it decides nothing.</p>
              <DataTable label="Bleed" pageSize={false} columns={[{ key: 'pair', label: 'Renders of > references of', align: 'left' }, { key: 'raw', label: 'Face match now' }, { key: 'change', label: 'Change since step 0' }]} rows={bleed as unknown as TableRow[]} />
            </>
          )}
        </Section>
      )}

      {(probes.length > 0 || like.length > 0) && (
        <Section title="Clarity" sub="How crisp the probe pictures are (a measure of sharpness, not of likeness). Logged only: nothing is dropped or chosen by it.">
          <ClarityPanel answer={answer} state={state} mode={mode} reload={reload} />
        </Section>
      )}

      {st && st.race && racers.length > 0 && (
        <Section title="Configuration race" sub="Every configuration with its state and latest scores. Drop and Continue from are on the Overview.">
          <DataTable label="Configuration race" columns={RACE_COLUMNS} rows={raceRows(st)} pageSize={false} />
        </Section>
      )}

      {raceHeldP.specs.length > 0 && (
        <Section title="Held-out subject scores" sub="The race's configurations compared on the held-out photos only: how much of the subject's starting error (face, hair and skin together) each one has removed. 0% is its first sweep; higher is better.">
          <SeriesChart label="Held-out subject scores" specs={raceHeldP.specs} mode={mode} y={{ min: undefined, decimals: 1, suffix: '%' }} xFromZero empty="" />
        </Section>
      )}

      {st && idChips.length > 0 && (
        <Section title="Identity similarity" sub="Likeness per sample prompt: the mean over the prompts, and each prompt's combined score.">
          <Chips list={idChips} />
          <SeriesChart label="Identity similarity" specs={ident} mode={mode} y={{ min: 0, max: 100, decimals: 0 }} xFromZero empty={mode === 'time' && racedClocks ? 'Identity similarity of a race is left out in Time mode.' : noClockText(true) || 'No identity scores yet.'} />
        </Section>
      )}

      {st && rateCount > 0 && (
        <Section
          title="Learning rate"
          sub={rateCount > 1 ? 'Each line is one of the rates the optimizer adapts on its own, read every 20 steps. The Overview shows their average, weighted by size.' : 'The rate the optimizer adapts on its own, read every 20 steps.'}
        >
          <SeriesChart label="Learning rate" specs={rateP.specs} mode={mode} y={{ sci: true }} empty={noClockText(true) || 'No learning rates yet.'} />
        </Section>
      )}

      {st && gs && (
        <Section title="Gradient norm" sub="Gradient norm before clipping. Persistent spikes, or sitting at the clip limit, can mean the learning rate is too high.">
          <p className="cv-sum rz-tnum">{[gs.now, gs.clipped, gs.nonFinite ? `${gs.nonFinite} not finite` : ''].filter(Boolean).join(' \u00b7 ')}</p>
          <SeriesChart label="Gradient norm" specs={grad} mode={mode} empty={noClockText(true) || 'No gradient norms yet.'} />
        </Section>
      )}

      {st && lw && (
        <Section title="Per-image loss watch" sub="Verdict per training image">
          <p className="cv-sum rz-tnum">{lossWatchLine(lw as Parameters<typeof lossWatchLine>[0])}</p>
          {(lw.rows ?? []).length > 0 && <DataTable keep={`run:${answer.canonical}:loss`} label="Per-image loss watch" columns={LOSS_WATCH_COLUMNS} rows={lw.rows ?? []} />}
        </Section>
      )}

      {st && (rw || ba || chosen) && (
        <Section title="Region watch" sub="How far each part of the pictures has been learned">
          {rw && <p className="cv-sum">{answer.notes.region_watch || `Epoch ${rw.epoch} (step ${rw.step})`}</p>}
          {ba && <p className="cv-sum">Block audit at step {ba.step}: {ba.line ?? ''}</p>}
          {chosen && (
            <>
              {configs.length > 0 && (
                <label className="cv-cfg rp-small"><span className="rz-faint">Configuration</span>
                  <select className="rz-select" value={Math.min(cfg, configs.length - 1)} onChange={(e) => setCfg(Number(e.target.value))}>
                    {configs.map((c, i) => <option key={c.index ?? i} value={i}>{configLabel(c)}</option>)}
                  </select>
                </label>
              )}
              <p className="cv-sum cv-pre">{configs.length ? configs.map((c) => `${configLabel(c)}: step ${c.step} ${c.line ?? ''}`).join('\n') : `Sweep at step ${chosen.step}: ${chosen.line ?? ''}`}</p>
              {sweepGap.some((s) => s.data.length >= (configs.length ? 1 : 2)) && (
                <>
                  <p className="cv-hint">Gap between the training pictures and the held-out photos, sweep by sweep: how many points further each region has been learned on the pictures the model trains on than on the photos kept out. A line that keeps rising means the model is memorizing the training pictures. Subject means face, hair and skin together.</p>
                  <SeriesChart label="Training minus held-out (points)" specs={sweepGap} mode={mode} xFromZero empty="" />
                </>
              )}
              {regionShown.length > 0 && (
                <>
                  <p className="cv-hint">Share of the first sweep's error that is gone ("% gone"): zero is where the first sweep started. Training in colour, held-out dashed.</p>
                  <div className="cv-regions">
                    {regionShown.map((r) => (
                      <div key={r.region} className="cv-region">
                        <h3>{REGION_LABEL[r.region]}</h3>
                        <SeriesChart label={`${REGION_LABEL[r.region]}: % gone`} specs={r.specs} mode={mode} y={{ min: undefined, decimals: 0, suffix: '%' }} xFromZero empty="" />
                      </div>
                    ))}
                  </div>
                </>
              )}
            </>
          )}
          {rw && (rw.rows ?? []).length > 0 && <DataTable keep={`run:${answer.canonical}:region`} label="Region watch" columns={REGION_WATCH_COLUMNS} rows={rw.rows ?? []} />}
        </Section>
      )}

      {notes.length > 0 && (
        <div className="cv-notes" role="note">
          {notes.map((n) => <p key={n}><I.Info className="rz-icon" aria-hidden />{n}</p>)}
        </div>
      )}

      {!hasAny && (
        <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>{hasLoss ? '' : 'Identity similarity, gradient norm, loss watch and region watch appear here when they are switched on for the run and its first numbers are in.'}</span></div>
      )}
    </div>
  )
}
