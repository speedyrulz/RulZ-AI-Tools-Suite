// The Compare page (phase 4, release 4a): runs ticked on the Runs list side by side. Run chips (each with its colour and
// dash), a step slider, charts above the pictures, and Pick this file on every run's column.
import { useEffect, useMemo, useState } from 'react'
import { Chart } from './Chart'
import { compareOption, tableData } from './compareChart'
import { ChartKind, KINDS, KindInfo, LineInput, RunLine, chartLines } from './compareLines'
import {
  addEntry, compareAddress, defaultStep, DASH_SVG, DASH_WORDS, Entry, isRaceAnswer, lastStep, MAX_RUNS, neighbourStep, parseRuns, probeSteps,
  REFUSE_RACE, removeEntry, sliderMax, slotLook, StepRun
} from './compareModel'
import { BlindChooser, BlindView, Started } from './BlindCompare'
import { PickPanel } from './ComparePick'
import { YourVotes } from './YourVotes'
import { PanelRun, TestLorasPanel } from './TestLoras'
import { AveragePanel } from './CompareAverage'
import { ExperimentSection } from './CompareExperiment'
import { ScorePanel } from './CompareScore'
import { SettingsSection } from './CompareSettings'
import { PictureGrid, PicRun } from './ComparePictures'
import { readSmooth } from './ChartsView'
import { groupInt } from './format'
import * as I from './icons'
import { replaceAddress, useSearch } from './nav'
import { liveSignature, useCompareRuns, useScale } from './useCompare'
import { useMedia } from './useMedia'
import { useRunsList } from './useRuns'

const PHONE = '(max-width: 767.98px)'

function Swatch({ slot }: { slot: number }) {
  const look = slotLook(slot)
  return (
    <svg className="cp-line" width="28" height="8" role="img" aria-label={`${DASH_WORDS[look.index]} line`}>
      <line x1="0" y1="4" x2="28" y2="4" stroke={look.token} strokeWidth="2" strokeDasharray={DASH_SVG[look.index]} />
    </svg>
  )
}

function ChartCard({ kind, lines, step, maxStep }: { kind: KindInfo; lines: RunLine[]; step: number; maxStep: number }) {
  const [table, setTable] = useState(false)
  const drawn = lines.filter((l) => l.data.length)
  const missing = lines.filter((l) => !l.data.length && l.missing)
  const td = useMemo(() => (table ? tableData(lines, step, kind.y.decimals ?? 3) : null), [table, lines, step, kind])
  const unit = kind.y.suffix ?? ''
  return (
    <section className="rp-card cp-chart" aria-label={kind.title}>
      <div className="rp-card__h">
        <h2>{kind.title}</h2>
        <span className="grow" />
        <button type="button" className="rz-chip" aria-pressed={table} onClick={() => setTable(!table)}>Table</button>
      </div>
      <p className="cp-hint">{kind.hint}</p>
      {drawn.length > 0 && !table && (
        <Chart label={`${kind.title} of the compared runs by step`} className="cp-plot" make={(c) => compareOption({ kind, lines, step, maxStep }, c)} deps={[lines, step, maxStep, kind]} />
      )}
      {drawn.length > 0 && table && td && (
        <div className="cp-tablewrap">
          <table className="cv-table cp-table" aria-label={`${kind.title} values`}>
            <thead><tr><th className="cv-left">Step</th>{td.names.map((n, i) => <th key={i}>{n}</th>)}</tr></thead>
            <tbody>
              {td.rows.map((r) => (
                <tr key={r.step} data-current={r.current || undefined}>
                  <th className="cv-left rz-tnum" scope="row">{groupInt(r.step)}</th>
                  {r.cells.map((c, i) => <td key={i} className="rz-tnum">{c === '-' ? c : `${c}${unit}`}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {drawn.length === 0 && <p className="cp-empty">{missing[0]?.missing ?? 'Nothing to draw yet.'}</p>}
      {missing.length > 0 && drawn.length > 0 && (
        <ul className="cp-misses">{missing.map((m) => <li key={m.id}>{m.name}: {m.missing}</li>)}</ul>
      )}
    </section>
  )
}

export function ComparePage() {
  const search = useSearch()
  const parsed = useMemo(() => parseRuns(search), [search])
  const entries = parsed.entries
  const list = useRunsList()
  const rows = useMemo(() => new Map((list.data?.runs ?? []).map((r) => [r.id, r])), [list.data])
  const phone = useMedia(PHONE)
  const smoothing = useMemo(() => readSmooth(), [])

  const nameOf = (id: string): string => {
    const r = rows.get(id)
    return r?.label || r?.name || r?.job || id
  }
  // Race runs are refused before anything is asked or drawn: nothing is fetched until the Runs list (which flags a race
  // run) has arrived, and if it cannot be read nothing is accepted (the page says so and offers Try again). A run's own
  // answer that says it is a race (its kept settings) is refused too, as a second check.
  const listReady = list.loaded && !!list.data
  const listFailed = list.loaded && !list.data
  const rowRace = (id: string): boolean => !!rows.get(id)?.race
  const candidates = listReady ? entries.filter((e) => !rowRace(e.id)) : []
  const slices = useCompareRuns(candidates.map((e) => e.id))
  const isRace = (id: string): boolean => rowRace(id) || isRaceAnswer(slices[id]?.answer ?? null)
  const active = candidates.filter((e) => !isRace(e.id))
  const [scaleOn, setScaleOn] = useState(false)
  const scale = useScale(active.map((e) => e.id), scaleOn, liveSignature(slices, active.map((e) => e.id)))
  const [userStep, setUserStep] = useState<number | null>(null)
  const [pick, setPick] = useState<string | null>(null)
  // Blind compare: the chooser, then the blind view; Your votes is read again when a session closes
  const [blind, setBlind] = useState<'choose' | Started | null>(null)
  const [tests, setTests] = useState(false)
  // the extras (release 4d): Average, Score sample folders, a file Average just made (picked or tested by name)
  const [average, setAverage] = useState(false)
  const [scoring, setScoring] = useState(false)
  const [pickExact, setPickExact] = useState<{ id: string; file: string } | null>(null)
  const [testOnly, setTestOnly] = useState<string | null>(null)
  const [votesOpen, setVotesOpen] = useState(true)
  const [votesVersion, setVotesVersion] = useState(0)

  const runs = useMemo(() => active.map((e) => {
    const s = slices[e.id]
    const steps: StepRun = { last: lastStep(s?.answer ?? null, s?.pictures ?? null), probes: probeSteps(s?.answer ?? null, s?.pictures ?? null) }
    return { entry: e, name: nameOf(e.id), slice: s, steps }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [active.map((e) => `${e.id}:${e.slot}`).join(','), slices, rows])

  const allLoaded = runs.length > 0 && runs.every((r) => r.slice?.loaded)
  const stepRuns = runs.map((r) => r.steps)
  const max = sliderMax(stepRuns)
  const dflt = allLoaded ? defaultStep(stepRuns) : 0
  const step = Math.min(userStep ?? dflt, Math.max(max, 0))

  const write = (next: Entry[]) => replaceAddress(compareAddress(next))
  const add = (id: string) => write(addEntry(entries, id))
  const remove = (id: string) => write(removeEntry(entries, id))
  useEffect(() => { if (userStep != null && userStep > max && max > 0) setUserStep(null) }, [max, userStep])

  const inputs: LineInput[] = useMemo(() => runs.map((r) => ({
    id: r.entry.id, name: r.name, slot: r.entry.slot, answer: r.slice?.answer ?? null,
    rescored: scaleOn ? scale.data?.runs[r.entry.id]?.probes ?? null : null
  })), [runs, scaleOn, scale.data])

  const lineSets = useMemo(() => {
    const out: Record<string, RunLine[]>[] = [{}, {}]
    for (const row of [0, 1] as const) {
      const part = inputs.filter((i) => slotLook(i.slot).row === row)
      for (const k of KINDS) out[row][k.id] = chartLines(k.id as ChartKind, part, smoothing)
    }
    return out
  }, [inputs, smoothing])

  const picRuns: PicRun[] = runs.map((r) => ({
    id: r.entry.id, name: r.name, slot: r.entry.slot, answer: r.slice?.answer ?? null, pictures: r.slice?.pictures ?? null, steps: r.steps, loaded: !!r.slice?.loaded
  }))
  const pickRun = picRuns.find((r) => r.id === pick) ?? null
  const panelKey = active.map((e) => `${e.id}:${e.slot}`).join(',')
  const panelRuns: PanelRun[] = useMemo(() => active.map((e) => ({ id: e.id, name: nameOf(e.id), slot: e.slot })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [panelKey, rows])
  const exactEntry = pickExact ? entries.find((e) => e.id === pickExact.id) ?? null : null
  const exactRun = pickExact ? picRuns.find((r) => r.id === pickExact.id) ?? null : null
  useEffect(() => { if (pickExact && !exactEntry) setPickExact(null) }, [pickExact, exactEntry]) // its run was removed from the page
  useEffect(() => { if (testOnly && !entries.some((e) => e.id === testOnly)) setTestOnly(null) }, [testOnly, entries])

  const addable = (list.data?.runs ?? []).filter((r) => !entries.some((e) => e.id === r.id))
  const full = entries.length >= MAX_RUNS
  const rowHasRuns = [0, 1].map((n) => inputs.some((i) => slotLook(i.slot).row === n))
  const ownNotes = scaleOn && scale.data ? scale.data.own.map((o) => `${nameOf(o.id) || o.label} has no raw scores and stays on its own scale`) : []

  return (
    <div className="cp">
      <div className="rn-bar cp-bar">
        <h1 className="rn-h1">Compare</h1>
        <ul className="cp-chips" aria-label="Runs on this page">
          {entries.map((e) => {
            const race = isRace(e.id)
            const s = slices[e.id]
            return (
              <li key={e.id} className="cp-chip" data-refused={race || undefined}>
                {!race && <Swatch slot={e.slot} />}
                <span className="cp-chip__name" title={nameOf(e.id)}>{nameOf(e.id)}</span>
                {race && <small className="rz-faint">{REFUSE_RACE}</small>}
                {!race && s?.loaded && s.error && !s.answer && <small className="rz-faint">{s.notFound ? 'Not found' : 'Could not load'}</small>}
                {!race && s?.answer?.state === 'running' && <small className="rz-faint">running</small>}
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${nameOf(e.id)} from the comparison`} title="Remove" onClick={() => remove(e.id)}><I.X className="rz-icon" aria-hidden /></button>
              </li>
            )
          })}
        </ul>
        <select className="rz-select cp-add" aria-label="Add run" value="" disabled={full || !addable.length} onChange={(e) => { if (e.target.value) add(e.target.value) }}>
          <option value="">{full ? `At most ${MAX_RUNS} runs` : 'Add run'}</option>
          {addable.map((r) => <option key={r.id} value={r.id} disabled={!!r.race}>{(r.label || r.name || r.job)}{r.race ? ` (${REFUSE_RACE})` : ''}</option>)}
        </select>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!active.length} title="Vote on two sides' probe pictures with the names hidden" onClick={() => setBlind('choose')}>
          <I.EyeOff className="rz-icon" aria-hidden />Blind compare
        </button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" title="Render the same prompts with each run's file at several strengths, and score them" onClick={() => setTests(true)}>
          <I.FlaskConical className="rz-icon" aria-hidden />Test LoRAs
        </button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!active.length} title="Mix files of these runs into a new file (seed soup, probe-selected soup run, post-hoc EMA)" onClick={() => setAverage(true)}>
          <I.Layers className="rz-icon" aria-hidden />Average
        </button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" title="Score the pictures of runs and folders against the references" onClick={() => setScoring(true)}>
          <I.ListChecks className="rz-icon" aria-hidden />Score folders
        </button>
      </div>
      {listFailed && (
        <p className="cp-banner" role="alert">
          The runs list could not be read ({list.error}), so Compare cannot tell race runs apart and shows nothing yet.{' '}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={list.reload}>Try again</button>
        </p>
      )}
      {parsed.over > 0 && <p className="cp-banner" role="note">Compare takes at most {MAX_RUNS} runs: {parsed.over} more in the address {parsed.over === 1 ? 'was' : 'were'} left out.</p>}

      {entries.length === 0 && (
        <div className="cp-body">
          <div className="rp-empty rp-empty--page"><I.GitCompare className="rz-icon" aria-hidden /><span>Tick two or more runs on Runs, or add runs here.</span></div>
          <YourVotes runs={[]} version={votesVersion} onChanged={() => setVotesVersion((n) => n + 1)} open={votesOpen} onOpen={setVotesOpen} />
        </div>
      )}

      {entries.length > 0 && !listFailed && (
        <div className="cp-body">
          <section className="cp-controls" aria-label="Step">
            <label className="cp-slider">
              <span className="cp-slider__t"><b>Step {groupInt(step)}</b> <span className="rz-faint">of {groupInt(max)}</span></span>
              <span className="cp-slider__row">
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Previous probe step" disabled={neighbourStep(stepRuns, step, -1) === step} onClick={() => setUserStep(neighbourStep(stepRuns, step, -1))}><I.ChevronLeft className="rz-icon" aria-hidden /></button>
                <input type="range" min={0} max={Math.max(max, 1)} step={1} value={step} aria-label="Step to compare at" disabled={!allLoaded} onChange={(e) => setUserStep(Number(e.target.value))} />
                <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Next probe step" disabled={neighbourStep(stepRuns, step, 1) === step} onClick={() => setUserStep(neighbourStep(stepRuns, step, 1))}><I.ChevronRight className="rz-icon" aria-hidden /></button>
              </span>
            </label>
            <button type="button" className="rz-chip" aria-pressed={scaleOn} title="Rescore every run's likeness probes on one common scale (the classic Compare on one scale)" onClick={() => setScaleOn(!scaleOn)}>On one scale</button>
            {scaleOn && scale.loading && <span className="rz-faint rp-small">Rescoring.</span>}
            {scaleOn && scale.error && <span className="cp-err" role="alert">{scale.error}</span>}
          </section>
          {ownNotes.length > 0 && <ul className="cp-notes" role="note">{ownNotes.map((n) => <li key={n}>{n}</li>)}</ul>}
          {scaleOn && scale.data && scale.data.unknown.length > 0 && <p className="cp-banner" role="note">Not found: {scale.data.unknown.join(', ')}</p>}

          {[0, 1].map((n) => rowHasRuns[n] && (
            <div key={n} className="cp-chartrow">
              {rowHasRuns[1] && <h2 className="cp-rowtitle">{n === 0 ? 'Runs 1-6' : 'Runs 7-12'}</h2>}
              <div className="cp-charts">
                {KINDS.map((k) => <ChartCard key={k.id} kind={k} lines={lineSets[n][k.id]} step={step} maxStep={max} />)}
              </div>
            </div>
          ))}

          {active.length >= 2 && <SettingsSection runs={panelRuns} />}
          {active.length >= 1 && <ExperimentSection ids={active.map((e) => e.id)} />}

          <PictureGrid runs={picRuns} step={step} phone={phone} onPick={setPick} />
          <YourVotes runs={active.map((e) => ({ id: e.id, slot: e.slot, recordId: typeof slices[e.id]?.answer?.record?.id === 'string' ? (slices[e.id]!.answer!.record!.id as string) : null }))}
            version={votesVersion} onChanged={() => setVotesVersion((n) => n + 1)} open={votesOpen} onOpen={setVotesOpen} />
        </div>
      )}
      {blind === 'choose' && (
        <BlindChooser runs={active.map((e) => ({ id: e.id, name: nameOf(e.id) }))} step={step} onClose={() => setBlind(null)} onStart={(a) => setBlind(a)} />
      )}
      {blind && blind !== 'choose' && (
        <BlindView key={blind.session} start={blind}
          onClose={() => { setBlind(null); setVotesVersion((n) => n + 1) }}
          onAgain={() => { setBlind('choose'); setVotesVersion((n) => n + 1) }}
          onShowVotes={() => {
            setBlind(null); setVotesOpen(true); setVotesVersion((n) => n + 1)
            window.setTimeout(() => document.getElementById('cp-votes')?.scrollIntoView({ block: 'start' }), 50)
          }} />
      )}
      {tests && <TestLorasPanel key={testOnly ?? 'all'} runs={testOnly ? panelRuns.filter((r) => r.id === testOnly) : panelRuns} step={step} search={search} onClose={() => { setTests(false); setTestOnly(null) }} />}
      {average && (
        <AveragePanel runs={panelRuns} onClose={() => setAverage(false)}
          onPick={(id, file) => { setAverage(false); setPickExact({ id, file }) }}
          onTest={(id) => { setAverage(false); setTestOnly(id); setTests(true) }} />
      )}
      {scoring && <ScorePanel runs={panelRuns} onClose={() => setScoring(false)} />}
      {pickRun && <PickPanel id={pickRun.id} name={pickRun.name} look={slotLook(pickRun.slot)} answer={pickRun.answer} step={step} onClose={() => setPick(null)} />}
      {pickExact && exactEntry && (
        <PickPanel id={pickExact.id} name={nameOf(pickExact.id)} look={slotLook(exactEntry.slot)} answer={exactRun?.answer ?? null} step={step} exact={{ file: pickExact.file, note: 'This is the file you just averaged' }} onClose={() => setPickExact(null)} />
      )}
    </div>
  )
}
