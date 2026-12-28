// Average on the Compare page (phase 4, release 4d, slice 1): a side panel with three tools. Seed soup (Average now) mixes
// the ticked files into one new file on the CPU; the probe-selected soup starts a training-style run of its own; post-hoc
// EMA averages one run's checkpoints. Each asks for a confirm, nothing is ever replaced, and a job is followed to its end.
import { useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, sendJson } from './api'
import {
  AvgFile, AvgJob, AvgJobs, AvgOptions, AvgRun, BUSY_TEXT, EmaInput, SoupCheck, SoupInput, SoupRunAnswer, SoupRunBody, SoupRunOutcome, averageable, avgUrl, bodySig, canQueue, canStartNow,
  defaultPicks, emaBody, emaProblems, emaTag, errMsg, fileOfKey, interpretSoupRun, interpretSoupRunError, isRunning, jobLine, orderedPicks, reportLines,
  SoupDest, settleKind, soupDestination, soupProblems, soupRunBody, soupRunProblems
} from './extrasModel'
import { followJob, followedJob, soupRunAttempt } from './extrasStore'
import * as I from './icons'
import { navigate } from './nav'
import { RUNS_HREF, runHref } from './route'
import { PanelRun, Swatch } from './TestLoras'
import { Dialog, useModal } from './ui'
import { useJson, usePoll, usePostCheck } from './useExtras'
import { sizeText } from './FilesView'

type Tab = 'soup' | 'run' | 'ema'
const TABS: { id: Tab; label: string }[] = [
  { id: 'soup', label: 'Seed soup' },
  { id: 'run', label: 'Soup run' },
  { id: 'ema', label: 'Post-hoc EMA' }
]

/** Where the seed soup goes, in the server's own rule: a configuration's own soup is in its column, a mixed one in the race's own files. */
export function destText(d: SoupDest): string {
  if (d.column) return `It goes in the folder of ${d.label} as ${d.file}, shown in that configuration's column.`
  if (d.race) return `${d.note ?? ''} It goes in the race's folder (${d.label}) as ${d.file}.`.trim()
  return `It goes in the folder of ${d.label} as ${d.file}.`
}

function fileLine(f: AvgFile): string {
  const kind = f.kind === 'step' && f.step != null ? `step ${f.step.toLocaleString('en-US')}` : f.kind
  return `${f.name} (${kind}, ${sizeText(f.size)})`
}

function FilePicker({ opts, ticked, slots, onToggle }: { opts: AvgOptions; ticked: Set<string>; slots: Map<string, number>; onToggle: (key: string) => void }) {
  return (
    <div className="ex-files" aria-label="Files to average">
      {opts.runs.map((r) => (
        <div key={r.id} className="tl-group" data-off={!r.ok || r.live || undefined}>
          <div className="tl-group__h"><Swatch slot={slots.get(r.id) ?? null} /><b title={r.label}>{r.label}</b></div>
          {(!r.ok || r.live) && <p className="tl-reason">{r.live ? 'This run is running now: its folder is still being written.' : r.reason ?? 'Nothing to average here.'}</p>}
          {r.ok && !r.live && r.files.length === 0 && <p className="tl-reason">No LoRA file is saved for this run.</p>}
          {r.ok && !r.live && r.files.map((f) => (
            <label key={f.key} className="tl-gpu" data-off={!averageable(f) || undefined}>
              <input type="checkbox" checked={ticked.has(f.key)} disabled={!averageable(f)} aria-label={`Average ${f.name} of ${r.label}`} onChange={() => onToggle(f.key)} />
              <span>{fileLine(f)}{!averageable(f) ? ' (an expert file: not averaged)' : ''}</span>
            </label>
          ))}
        </div>
      ))}
    </div>
  )
}

function JobBox({ job, error, here, onPick, onTest, onAgain }: { job: AvgJob | null; error: string | null; here: boolean; onPick: (run: string, file: string) => void; onTest: (run: string) => void; onAgain: () => void }) {
  if (!job) return error ? <p className="cp-err" role="alert">{error}</p> : null
  return (
    <section className="tl-check ex-job" aria-label="Averaging job">
      <span className="rz-sr" role="status">{job.state === 'running' ? 'Averaging' : job.state === 'done' ? 'The averaging is done' : 'The averaging failed'}</span>
      <p className="tl-count"><b>{jobLine(job)}</b></p>
      {job.state === 'running' && (
        <div className="rz-progress" role="progressbar" aria-label="Averaging">
          <div className="rz-progress__fill rz-progress__fill--busy" style={{ width: '100%' }} />
        </div>
      )}
      {error && <p className="cp-err" role="alert">{error}</p>}
      {job.state === 'failed' && job.error && <p className="cp-err" role="alert">{job.error}</p>}
      {job.state === 'done' && job.result && (
        <>
          <p className="tl-driver"><b>{job.result.file}</b></p>
          {job.result.text && <p className="cp-hint tl-driver">{job.result.text}</p>}
          {reportLines(job.result.report).length > 0 && <p className="cp-hint tl-driver">{reportLines(job.result.report).join(' · ')}</p>}
          {here ? (
            <div className="cp-actions">
              <button type="button" className="rz-btn rz-btn--primary" onClick={() => onPick(job.run, job.result!.file)}><I.Check className="rz-icon" aria-hidden />Pick this file</button>
              <button type="button" className="rz-btn rz-btn--secondary" onClick={() => onTest(job.run)}><I.FlaskConical className="rz-icon" aria-hidden />Test LoRAs</button>
            </div>
          ) : <p className="cp-hint tl-driver">From another comparison: its run is not among the compared runs, so it cannot be picked or tested here.</p>}
        </>
      )}
      {job.state !== 'running' && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm ex-again" onClick={onAgain}>Average something else</button>}
    </section>
  )
}

export function AveragePanel({ runs, onClose, onPick, onTest }: { runs: PanelRun[]; onClose: () => void; onPick: (run: string, file: string) => void; onTest: (run: string) => void }) {
  const box = useRef<HTMLElement>(null)
  const [dialogOpen, setDialogOpen] = useState(false)
  const [working, setWorking] = useState(false)
  const closeGuard = () => { if (!working) onClose() }
  useModal(box, closeGuard)

  const ids = useMemo(() => runs.map((r) => r.id), [runs])
  const slots = useMemo(() => new Map(runs.map((r) => [r.id, r.slot])), [runs])
  const optsGot = useJson<AvgOptions>(avgUrl(ids))
  const opts = optsGot.data
  const [tab, setTab] = useState<Tab>('soup')
  const [ticked, setTicked] = useState<Set<string>>(new Set())
  const [rank, setRank] = useState('32')
  const [strengths, setStrengths] = useState('1.0, 1.15, 1.3')
  const [jobName, setJobName] = useState('')
  const seeded = useRef<string>('')
  const [ema, setEma] = useState<EmaInput & { run: string }>({ run: '', files: 'checkpoints', keys: [], mode: 'power', sigma: '0.15', decay: '0.5', endDecay: '', rank: '' })

  useEffect(() => {
    if (!opts || seeded.current === ids.join(',')) return
    seeded.current = ids.join(',')
    setTicked(new Set(defaultPicks(opts)))
    setRank(String(opts.defaults.rank))
    setStrengths(opts.defaults.strengths)
    const d = opts.defaults.ema
    const first = opts.runs.find((r) => r.ok && !r.live && r.checkpoints.length >= 2) ?? opts.runs.find((r) => r.ok && !r.live)
    setEma({ run: first?.id ?? '', files: 'checkpoints', keys: [], mode: d.mode, sigma: String(d.sigma), decay: String(d.decay), endDecay: d.end_decay == null ? '' : String(d.end_decay), rank: d.rank == null ? '' : String(d.rank) })
  }, [opts, ids])

  // the job being followed: one this panel started, one it was following when it was closed, or one running now
  const jobsGot = useJson<AvgJobs>('/api/v1/compare/average/jobs')
  const [follow, setFollow] = useState<string | null>(() => followedJob())
  // a running job from the list is followed once per mount (or again after a reply was lost): a finished one never is
  const mayAttach = useRef(true)
  // after a lost reply the running job is followed also in place of an earlier one that is still on the panel
  const lostReply = useRef(false)
  useEffect(() => {
    if (!mayAttach.current || (follow && !lostReply.current)) return
    const running = jobsGot.data?.jobs.find((j) => j.state === 'running')
    if (running) { mayAttach.current = false; lostReply.current = false; setFollow(running.id); followJob(running.id) }
  }, [jobsGot.data, follow])
  const polled = usePoll<{ job: AvgJob }>(follow ? `/api/v1/compare/average/jobs/${encodeURIComponent(follow)}` : null, (d) => d.job.state !== 'running', 1000)
  const job = polled.data?.job ?? null
  const reloadOpts = optsGot.reload
  const reloadJobs = jobsGot.reload
  const ended = useRef<string>('')
  useEffect(() => {
    if (!job || job.state === 'running') return
    const key = `${job.id}:${job.state}`
    if (ended.current === key) return
    ended.current = key
    reloadOpts() // the new file is a file now, and the busy flag is over
    reloadJobs()
  }, [job, reloadOpts, reloadJobs])
  const jobHere = !!job && ids.includes(job.run)
  const busy = !!opts?.busy || isRunning(job)
  const [actionError, setActionError] = useState<string | null>(null)

  const toggle = (key: string) => setTicked((s) => { const n = new Set(s); if (n.has(key)) n.delete(key); else n.add(key); return n })
  const keys = opts ? orderedPicks(opts, ticked) : []
  const dest = opts ? soupDestination(opts, keys) : null

  const startedJob = (id: string) => { lostReply.current = false; setFollow(id); followJob(id); setActionError(null); setDialogOpen(false) }
  const fail = (e: unknown) => {
    setDialogOpen(false)
    const lost = !(e instanceof ApiError) || (e.status >= 500 && /^\d+$/.test(e.code))
    if (lost) {
      // the job may have started: look at the list and follow a running one
      setActionError('The Trainer did not get an answer. The averaging may have started: see the job below if one appears, before you try again.')
      mayAttach.current = true
      lostReply.current = true
      reloadJobs()
    } else setActionError(e instanceof ApiError && e.status === 409 && e.code === 'busy' ? BUSY_TEXT : errMsg(e))
    reloadOpts()
  }

  // ----- Seed soup
  const soupErr = soupProblems(keys, rank)
  const doSoup = async () => {
    setWorking(true)
    try {
      const a = await sendJson<{ job: string }>('POST', '/api/v1/compare/soup', { files: keys, rank: Number(rank), confirm: true })
      startedJob(a.job)
    } catch (e) { fail(e) } finally { setWorking(false) }
  }

  // ----- Probe-selected soup run
  const runInput: SoupInput = { keys, rank, strengths, name: jobName }
  const runBody = soupRunBody(runInput)
  const runErr = soupRunProblems(runInput)
  const check = usePostCheck<SoupRunBody, SoupCheck>('/api/v1/compare/soup-run/check', tab === 'run' ? runBody : null)
  const checkOk = check.answer && check.sig === (runBody ? JSON.stringify(runBody) : null) ? check.answer : null
  const [runMode, setRunMode] = useState<'now' | 'queue' | null>(null)
  const [runNote, setRunNote] = useState<{ sig: string; outcome: SoupRunOutcome } | null>(null)
  const pressRun = async (mode: 'now' | 'queue') => {
    if (!runBody || working) return
    setWorking(true)
    const sig = bodySig({ ...runBody, start: mode })
    const key = soupRunAttempt.begin(sig)
    let outcome: SoupRunOutcome
    try {
      outcome = interpretSoupRun(await sendJson<SoupRunAnswer>('POST', '/api/v1/compare/soup-run', { ...runBody, start: mode, start_key: key, confirm: true }))
    } catch (e) {
      outcome = interpretSoupRunError(e)
    }
    soupRunAttempt.settle(settleKind(outcome.kind))
    setRunNote({ sig, outcome })
    setRunMode(null)
    setWorking(false)
  }
  const runSigs = runBody ? [bodySig({ ...runBody, start: 'now' }), bodySig({ ...runBody, start: 'queue' })] : []
  const noteHere = runNote && runSigs.includes(runNote.sig) ? runNote : null
  const keyKept = runSigs.some((s) => soupRunAttempt.holds(s))

  // ----- Post-hoc EMA
  const emaRun: AvgRun | null = opts?.runs.find((r) => r.id === ema.run) ?? null
  const emaChoices = (emaRun?.checkpoints ?? []).map((k) => ({ key: k, file: emaRun?.files.find((f) => f.key === k) ?? null }))
  const emaInput: EmaInput = { files: ema.files, keys: (emaRun?.checkpoints ?? []).filter((k) => ema.keys.includes(k)), mode: ema.mode, sigma: ema.sigma, decay: ema.decay, endDecay: ema.endDecay, rank: ema.rank }
  const emaErr = emaRun ? emaProblems(emaInput) : ['Pick a run.']
  const emaNeeds = emaRun && ema.files === 'checkpoints' && emaRun.checkpoints.length < 2 ? ['This run has fewer than 2 checkpoints saved.'] : []
  const doEma = async () => {
    const body = emaBody(emaInput)
    if (!body || !emaRun) return
    setWorking(true)
    try {
      const a = await sendJson<{ job: string }>('POST', `/api/v1/runs/${encodeURIComponent(emaRun.id)}/ema`, body)
      startedJob(a.job)
    } catch (e) { fail(e) } finally { setWorking(false) }
  }

  const confirmSoup = () => {
    const names = keys.map((k) => fileOfKey(opts!, k)?.name ?? k)
    return (
      <Dialog title="Average these files?" desc={`${names.length} files become one new file in the folder of ${dest?.label ?? 'the first run'}${dest?.race ? ', in no column' : ''}. Nothing is replaced.`}
        onClose={() => { if (!working) setDialogOpen(false) }}
        foot={<>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={working} onClick={() => setDialogOpen(false)}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={working} onClick={() => { void doSoup() }}>{working ? 'Starting...' : 'Average now'}</button>
        </>}>
        <ul className="cp-notes">{names.map((n) => <li key={n}>{n}</li>)}</ul>
        <p className="cp-hint">Rank {rank === '0' ? '0 (exact)' : rank}. The new file is called {dest?.file} (or the same with -2, -3 ... when that name is taken). It is made on the CPU.</p>
      </Dialog>
    )
  }

  const confirmRun = () => {
    const c = checkOk
    return (
      <Dialog title={runMode === 'now' ? 'Start the soup run now?' : 'Add the soup run to the queue?'}
        desc={`A new run${c?.job ? ` called ${c.job}` : ''} picks the best soup with the probes${c?.source ? `, using the model, probes and references of ${c.source.label}` : ''}.`}
        onClose={() => { if (!working) setRunMode(null) }}
        foot={<>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={working} onClick={() => setRunMode(null)}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={working} onClick={() => { if (runMode) void pressRun(runMode) }}>{working ? 'Sending...' : runMode === 'now' ? 'Start now' : 'Add to queue'}</button>
        </>}>
        <ul className="cp-notes">{(c?.files ?? []).map((f) => <li key={f.key}>{f.name}</li>)}</ul>
        <p className="cp-hint">Rank {c?.rank ?? rank}, strengths {c?.strengths ?? strengths}. The run's own settings are not changed and the Train page's draft is left as it is.</p>
        {keyKept && <p className="cp-hint">An earlier press of this is waiting for its answer. Pressing again repeats it safely: nothing starts twice.</p>}
      </Dialog>
    )
  }

  const confirmEma = () => {
    const names = ema.files === 'checkpoints' ? [`${emaRun?.checkpoints.length ?? 0} checkpoints of this run`] : emaInput.keys.map((k) => fileOfKey(opts!, k)?.name ?? k)
    return (
      <Dialog title="Make the EMA file?" desc={`One new file in the folder of ${emaRun?.label ?? 'this run'}. Nothing is replaced.`} onClose={() => { if (!working) setDialogOpen(false) }}
        foot={<>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={working} onClick={() => setDialogOpen(false)}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--primary" disabled={working} onClick={() => { void doEma() }}>{working ? 'Starting...' : 'Make EMA'}</button>
        </>}>
        <ul className="cp-notes">{names.map((n) => <li key={n}>{n}</li>)}</ul>
        <p className="cp-hint">{ema.mode === 'power' ? `Power, sigma ${ema.sigma}` : `Decay ${ema.decay}${ema.endDecay.trim() ? ` to ${ema.endDecay}` : ''}`}, rank {ema.rank.trim() === '' ? 'of the inputs' : ema.rank === '0' ? '0 (exact)' : ema.rank}. The new file is called {emaRun?.job}_posthoc_ema_{emaTag(emaInput)}.safetensors (or with -2, -3 ... when that name is taken).</p>
      </Dialog>
    )
  }

  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) closeGuard() }}>
      <section className="cp-panel tl-panel ex-panel" role="dialog" aria-modal="true" aria-label="Average" ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Average</h2>
            <p className="cp-panel__sub">Mix files of the compared runs into new ones. Nothing is replaced.</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" disabled={working} onClick={closeGuard}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="cp-panel__body tl-body">
          <div className="ex-tabs" role="tablist" aria-label="What to average" onKeyDown={(e) => {
            const i = TABS.findIndex((t) => t.id === tab)
            const to = e.key === 'ArrowRight' ? (i + 1) % TABS.length : e.key === 'ArrowLeft' ? (i + TABS.length - 1) % TABS.length : e.key === 'Home' ? 0 : e.key === 'End' ? TABS.length - 1 : -1
            if (to < 0) return
            e.preventDefault()
            setTab(TABS[to].id)
            e.currentTarget.querySelectorAll<HTMLElement>('[role=tab]')[to]?.focus()
          }}>
            {TABS.map((t) => (
              <button key={t.id} type="button" role="tab" id={`ex-tab-${t.id}`} aria-controls={`ex-tabpanel-${t.id}`} aria-selected={tab === t.id} tabIndex={tab === t.id ? 0 : -1} className="rz-chip" data-on={tab === t.id || undefined} onClick={() => setTab(t.id)}>{t.label}</button>
            ))}
          </div>

          {optsGot.loading && !opts && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Looking at the files.</p>}
          {optsGot.error && !opts && <p className="cp-err" role="alert">The files could not be read: {optsGot.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={optsGot.reload}>Try again</button></p>}

          {busy && !job && <p className="cp-note" role="status"><I.Info className="rz-icon" aria-hidden />{BUSY_TEXT}</p>}
          <JobBox job={job} error={polled.error} here={jobHere} onPick={onPick} onTest={onTest} onAgain={() => { mayAttach.current = false; lostReply.current = false; setFollow(null); followJob(null); setActionError(null) }} />
          {busy && job && isRunning(job) && <p className="cp-hint">Another averaging job cannot start until this one ends.</p>}
          {actionError && <p className="cp-err" role="alert">{actionError}</p>}

          {opts && tab !== 'ema' && (
            <section className="tl-sec" aria-label="Files">
              <h3 className="tl-h">Files</h3>
              <p className="cp-hint">Each run's final file is ticked. The first ticked file's run gets the new file.</p>
              <FilePicker opts={opts} ticked={ticked} slots={slots} onToggle={toggle} />
              <label className="bc-field">
                <span>Rank (0 = exact, LoRA files only)</span>
                <input className="rz-input" inputMode="numeric" aria-label="Rank" value={rank} onChange={(e) => setRank(e.target.value)} />
              </label>
            </section>
          )}

          {opts && tab === 'soup' && (
            <section className="tl-sec" aria-label="Seed soup" role="tabpanel" id="ex-tabpanel-soup" aria-labelledby="ex-tab-soup">
              <p className="cp-hint">A plain soup: every ticked file at strength 1, no probes. {dest ? destText(dest) : ''}</p>
              {soupErr.map((p) => <p key={p} className="cp-err" role="alert">{p}</p>)}
              <button type="button" className="rz-btn rz-btn--primary ex-go" disabled={soupErr.length > 0 || busy || working} onClick={() => setDialogOpen(true)}>
                <I.Layers className="rz-icon" aria-hidden />Average now
              </button>
            </section>
          )}

          {opts && tab === 'run' && (
            <section className="tl-sec" aria-label="Probe-selected soup run" role="tabpanel" id="ex-tabpanel-run" aria-labelledby="ex-tab-run">
              <p className="cp-hint">Starts a run that renders the probes with each soup strength and keeps the best. Its model, probes and references come from the first ticked file's run.</p>
              <label className="bc-field">
                <span>Strengths</span>
                <input className="rz-input" aria-label="Strengths" value={strengths} onChange={(e) => setStrengths(e.target.value)} />
              </label>
              <label className="bc-field">
                <span>Job name (blank: made from the run's)</span>
                <input className="rz-input" aria-label="Job name" value={jobName} onChange={(e) => setJobName(e.target.value)} />
              </label>
              {runErr.map((p) => <p key={p} className="cp-err" role="alert">{p}</p>)}
              <section className="tl-check" aria-label="Check" aria-live="polite">
                {runBody && check.busy && !checkOk && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Checking.</p>}
                {check.error && <p className="cp-err" role="alert">The check failed: {check.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={check.retry}>Try again</button></p>}
                {checkOk && (
                  <>
                    {checkOk.source && <p className="tl-driver">Model, probes and references come from <b>{checkOk.source.label}</b> ({checkOk.source.job}).</p>}
                    {checkOk.job && <p className="cp-hint tl-driver">The new run is called {checkOk.job}.</p>}
                    {checkOk.refusal && <p className="cp-err" role="alert">{checkOk.refusal}</p>}
                    {checkOk.start.map((s) => <p key={s} className="cp-hint tl-driver">Start now: {s}</p>)}
                    {checkOk.queue.map((s) => <p key={s} className="cp-hint tl-driver">Add to queue: {s}</p>)}
                    {checkOk.warnings.map((s) => <p key={s} className="tr-warn">{s}</p>)}
                    {checkOk.notes.map((s) => <p key={s} className="cp-hint tl-driver">{s}</p>)}
                  </>
                )}
              </section>
              {noteHere && (
                <p className={noteHere.outcome.kind === 'started' ? 'bc-note' : noteHere.outcome.kind === 'unknown' || noteHere.outcome.kind === 'lost' || noteHere.outcome.kind === 'busy' ? 'bc-note' : 'cp-err'} role="alert">
                  {noteHere.outcome.message}
                  {noteHere.outcome.kind === 'started' && noteHere.outcome.run && <> <a href={runHref(noteHere.outcome.run)} onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); navigate(runHref(noteHere.outcome.run!)); onClose() } }}>Look at the run</a></>}
                  {(noteHere.outcome.kind === 'unknown' || noteHere.outcome.kind === 'lost' || (noteHere.outcome.kind === 'started' && !noteHere.outcome.run)) && <> <a href={RUNS_HREF} onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); navigate(RUNS_HREF); onClose() } }}>Look at Runs</a></>}
                </p>
              )}
              <div className="cp-actions">
                <button type="button" className="rz-btn rz-btn--primary" disabled={!canStartNow(checkOk) || !!runErr.length || working} onClick={() => setRunMode('now')}><I.Play className="rz-icon" aria-hidden />Start now</button>
                <button type="button" className="rz-btn rz-btn--secondary" disabled={!canQueue(checkOk) || !!runErr.length || working} onClick={() => setRunMode('queue')}><I.ListPlus className="rz-icon" aria-hidden />Add to queue</button>
              </div>
            </section>
          )}

          {opts && tab === 'ema' && (
            <section className="tl-sec" aria-label="Post-hoc EMA" role="tabpanel" id="ex-tabpanel-ema" aria-labelledby="ex-tab-ema">
              <p className="cp-hint">Averages one run's checkpoints with weights that follow the training steps, into one new file.</p>
              <label className="bc-field">
                <span>Run</span>
                <select className="rz-select" aria-label="Run to average" value={ema.run} onChange={(e) => setEma({ ...ema, run: e.target.value, keys: [] })}>
                  {opts.runs.map((r) => <option key={r.id} value={r.id} disabled={!r.ok || r.live}>{r.label}{!r.ok ? ` (${r.reason ?? 'not usable'})` : r.live ? ' (running now)' : ''}</option>)}
                </select>
              </label>
              <fieldset className="tl-sec ex-fs">
                <legend className="tl-h">Checkpoints</legend>
                <label className="tl-gpu"><input type="radio" name="ema-files" checked={ema.files === 'checkpoints'} onChange={() => setEma({ ...ema, files: 'checkpoints' })} /><span>This run's checkpoints{emaRun ? ` (${emaRun.checkpoints.length})` : ''}</span></label>
                <label className="tl-gpu"><input type="radio" name="ema-files" checked={ema.files === 'picked'} onChange={() => setEma({ ...ema, files: 'picked' })} /><span>Pick checkpoints</span></label>
                {ema.files === 'picked' && emaChoices.map((c) => (
                  <label key={c.key} className="tl-gpu ex-indent">
                    <input type="checkbox" checked={ema.keys.includes(c.key)} aria-label={`Checkpoint ${c.file?.name ?? c.key}`} onChange={() => setEma({ ...ema, keys: ema.keys.includes(c.key) ? ema.keys.filter((k) => k !== c.key) : [...ema.keys, c.key] })} />
                    <span>{c.file ? fileLine(c.file) : c.key}</span>
                  </label>
                ))}
              </fieldset>
              <fieldset className="tl-sec ex-fs">
                <legend className="tl-h">Mode</legend>
                <label className="tl-gpu"><input type="radio" name="ema-mode" checked={ema.mode === 'power'} onChange={() => setEma({ ...ema, mode: 'power' })} /><span>Power</span></label>
                <label className="tl-gpu"><input type="radio" name="ema-mode" checked={ema.mode === 'decay'} onChange={() => setEma({ ...ema, mode: 'decay' })} /><span>Decay</span></label>
                {ema.mode === 'power' ? (
                  <label className="bc-field"><span>Sigma (0.01 to 0.28)</span><input className="rz-input" aria-label="Sigma" inputMode="decimal" value={ema.sigma} onChange={(e) => setEma({ ...ema, sigma: e.target.value })} /></label>
                ) : (
                  <div className="tl-two">
                    <label className="bc-field"><span>Decay (0 to 0.999)</span><input className="rz-input" aria-label="Decay" inputMode="decimal" value={ema.decay} onChange={(e) => setEma({ ...ema, decay: e.target.value })} /></label>
                    <label className="bc-field"><span>End decay (blank: none)</span><input className="rz-input" aria-label="End decay" inputMode="decimal" value={ema.endDecay} onChange={(e) => setEma({ ...ema, endDecay: e.target.value })} /></label>
                  </div>
                )}
              </fieldset>
              <label className="bc-field">
                <span>Rank (blank: the inputs' rank, 0: exact)</span>
                <input className="rz-input" inputMode="numeric" aria-label="EMA rank" value={ema.rank} onChange={(e) => setEma({ ...ema, rank: e.target.value })} />
              </label>
              {[...emaNeeds, ...emaErr].map((p) => <p key={p} className="cp-err" role="alert">{p}</p>)}
              <button type="button" className="rz-btn rz-btn--primary ex-go" disabled={emaErr.length > 0 || emaNeeds.length > 0 || busy || working} onClick={() => setDialogOpen(true)}>
                <I.Layers className="rz-icon" aria-hidden />Make EMA
              </button>
            </section>
          )}
        </div>
      </section>
      {dialogOpen && opts && tab === 'soup' && confirmSoup()}
      {dialogOpen && opts && tab === 'ema' && confirmEma()}
      {runMode && opts && confirmRun()}
    </div>
  )
}
