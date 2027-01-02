// The Check panel and the Look panel of the dataset page (phase 5, slice 2 of the server).
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, getJson, sendJson } from './api'
import { toast } from './toast'
import { draftStore } from './trainData'
import { JobBar, PlanDialog } from './DatasetParts'
import { useJobStore } from './useDatasets'
import type { JobStore } from './datasetStore'
import { FINDING_LABEL, countOf, dsPath, errText, moveErrors, picturesPath, plural, thumbUrl, worstFirst, type CaptionFindings, type CheckReport, type LookData, type LookMode, type MoveAnswer, type NearDupGroup, type PicturesAnswer, type Plan } from './datasetModel'

function entriesOf(v: unknown): [string, string][] {
  if (!v) return []
  if (Array.isArray(v)) return v.map((x, i) => (Array.isArray(x) ? [String(x[0]), String(x[1])] : [String(i + 1), String(x)]) as [string, string])
  if (typeof v === 'object') return Object.entries(v as Record<string, unknown>).map(([k, x]) => [k, typeof x === 'object' ? JSON.stringify(x) : String(x)] as [string, string])
  return []
}

// ---------------------------------------------------------------- check

/** How many pictures have no caption (the pictures route counts them): null while it reads, or 'failed'. */
type Missing = number | null | 'failed'

/** The caption findings: worked out at every read, so there with or without a saved check. */
function CaptionsBlock({ found, missing, onShow, onNoCaption }: { found: CaptionFindings; missing: Missing; onShow: (names: string[]) => void; onNoCaption: () => void }) {
  const rows: { key: string; title: string; text: string; pictures: string[] }[] = [
    ...found.repeated.map((r, i) => ({ key: `r${i}`, title: `Same caption on ${plural(r.pictures.length, 'picture')}`, text: r.text, pictures: r.pictures })),
    ...(found.too_long.length ? [{ key: 'long', title: 'Probably too long', text: `${plural(found.too_long.length, 'caption')} may be cut off: the model reads about ${found.limit} tokens.`, pictures: found.too_long.map((t) => t.name) }] : []),
    ...found.common.map((c) => ({ key: `w${c.word}`, title: 'In nearly every caption', text: `"${c.word}" is in ${c.count} of ${c.of} captions, so the LoRA may tie it to the subject.`, pictures: c.pictures }))
  ]
  return (
    <div className="ds-caps">
      <h2 className="ds-h3">Captions</h2>
      <p className="rz-muted">Read from the caption files now; no model is needed. Token counts are estimates.</p>
      {missing === 'failed' && <p className="ds-note"><I.Warn className="rz-icon" aria-hidden />The pictures without a caption could not be counted.</p>}
      {rows.length === 0 && missing === 0 && <p className="ds-ok"><I.Check className="rz-icon" aria-hidden />No caption problems found.</p>}
      <ul className="ds-find">
        {typeof missing === 'number' && missing > 0 && (
          <li className="ds-find__item">
            <span className="ds-find__text"><I.Warn className="rz-icon" aria-hidden /><span><b>No caption: </b>{plural(missing, 'picture')}.</span></span>
            <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={onNoCaption}>Show {plural(missing, 'picture')}</button>
          </li>
        )}
        {rows.map((r) => (
          <li key={r.key} className="ds-find__item">
            <span className="ds-find__text"><I.Warn className="rz-icon" aria-hidden /><span><b>{r.title}: </b>{r.text}</span></span>
            <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => onShow(r.pictures)}>Show {plural(r.pictures.length, 'picture')}</button>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function CheckPanel({ id, store, inUse, onShow, onNoCaption, onChanged }: { id: string; store: JobStore; inUse: string | null; onShow: (names: string[]) => void; /** Show the pictures with no caption on the Pictures tab. */ onNoCaption: () => void; onChanged: () => void }) {
  const [report, setReport] = useState<CheckReport | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [missing, setMissing] = useState<Missing>(null)
  const [tick, setTick] = useState(0)
  const [keep, setKeep] = useState<Record<number, string>>({})
  const [plan, setPlan] = useState<Plan | null>(null)
  const [busy, setBusy] = useState(false)
  const job = useJobStore(store, () => { setTick((t) => t + 1); onChanged() })
  useEffect(() => {
    let dead = false
    getJson<CheckReport>(dsPath(id, '/check'))
      .then((r) => { if (!dead) { setReport(r); setKeep({}); setError(null) } })
      .catch((e: unknown) => { if (!dead) setError(errText(e, 'The check could not be read')) })
    getJson<PicturesAnswer>(picturesPath(id, 0, 1, '', 'no_caption'))
      .then((r) => { if (!dead) setMissing(r.matching ?? 'failed') }, () => { if (!dead) setMissing('failed') })
    return () => { dead = true }
  }, [id, tick])
  const run = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ job: JobRef | string }>('POST', dsPath(id, '/check'))
      job.track(typeof r.job === 'string' ? r.job : r.job.id)
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const groups: NearDupGroup[] = report?.near_dups ?? []
  const keepOf = (g: NearDupGroup, i: number) => keep[i] ?? g.pictures[0]
  const movement = (apply: boolean, token?: string) => ({
    groups: groups.map((g, i) => ({ keep: keepOf(g, i), others: g.pictures.filter((p) => p !== keepOf(g, i)) })).filter((g) => g.others.length > 0),
    apply, ...(token ? { token } : {})
  })
  const ask = async () => {
    setBusy(true)
    setError(null)
    try {
      setPlan(await sendJson<Plan>('POST', dsPath(id, '/near-dups/move'), movement(false)))
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const moveCount = groups.reduce((n, g) => n + g.pictures.length - 1, 0)
  return (
    <section className="ds-chk" aria-label="Check this dataset">
      <div className="ds-bar">
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || job.job?.state === 'running' || (!!inUse && !job.job)} title={inUse && !job.job ? inUse : undefined} onClick={() => { void run() }}><I.ListChecks className="rz-icon" aria-hidden />Run the check</button>
        {inUse && !job.job && <span className="rz-muted">{inUse}</span>}
        <span className="rz-muted">Looks for faces that are missing, too small or cut off, pictures that would be upscaled a lot, and near-duplicates. It runs on the CPU.</span>
      </div>
      {job.job && <JobBar job={job.job} label="Check" onCancel={() => { void job.cancel().then((e) => { if (e) setError(e) }) }} onClear={job.clear} />}
      {error && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {report && !report.report && <p className="rz-muted">This dataset has not been checked yet.</p>}
      {report?.report != null && (
        <>
          {report.stale && <p className="ds-note"><I.Warn className="rz-icon" aria-hidden />This check is old: the dataset changed since. Run it again.</p>}
          {report.findings.length === 0 && !report.stale && <p className="ds-ok"><I.Check className="rz-icon" aria-hidden />The check found nothing to fix.</p>}
          <ul className="ds-find">
            {report.findings.map((f, i) => (
              <li key={i} className="ds-find__item">
                <span className="ds-find__text"><I.Warn className="rz-icon" aria-hidden /><span>{FINDING_LABEL[f.kind] ? <b>{FINDING_LABEL[f.kind]}: </b> : f.kind in FINDING_LABEL ? null : <b>{f.kind}: </b>}{f.text}</span></span>
                {f.pictures.length > 0 && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => onShow(f.pictures)}>Show {plural(f.pictures.length, 'picture')}</button>}
              </li>
            ))}
          </ul>
          {report.resolutions && (
            <div className="ds-res">
              <h2 className="ds-h3">Picture sizes</h2>
              {typeof report.resolutions.buckets === 'number' && <p className="rz-muted">{plural(report.resolutions.buckets, 'aspect bucket')}{typeof report.resolutions.target_mp === 'number' ? ` at ${report.resolutions.target_mp} MP` : ''}.</p>}
              {entriesOf(report.resolutions.sizes).length > 0 && <p className="rz-muted">Sizes: {entriesOf(report.resolutions.sizes).map(([k, v]) => `${k} (${v})`).join(', ')}</p>}
              {countOf(report.resolutions.upscaled) > 0 && (
                <p className="rz-muted">{plural(countOf(report.resolutions.upscaled), 'picture')} would be made larger to fit.{' '}
                  {Array.isArray(report.resolutions.upscaled) && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => onShow((report.resolutions!.upscaled as [string, number][]).map((x) => String(x[0])))}>Show {plural(countOf(report.resolutions.upscaled), 'picture')}</button>}
                </p>
              )}
            </div>
          )}
          {groups.length > 0 && (
            <div className="ds-dups">
              <h2 className="ds-h3">Near-duplicates</h2>
              <p className="rz-muted">Keep one picture of each group. The others go to the excluded_by_look folder inside the dataset, and leave the reference lists.</p>
              {groups.map((g, i) => (
                <fieldset key={i} className="ds-dup">
                  <legend>Group {i + 1}<span className="rz-faint rz-tnum"> (similarity {g.score.toFixed(2)})</span></legend>
                  <div className="ds-dup__pics">
                    {g.pictures.map((p) => (
                      <label key={p} className="ds-dup__pic">
                        <img src={thumbUrl(id, p)} alt="" loading="lazy" />
                        <span><input type="radio" name={`keep-${i}`} checked={keepOf(g, i) === p} onChange={() => setKeep({ ...keep, [i]: p })} aria-label={`Keep ${p}`} /> Keep</span>
                        <small title={p}>{p}</small>
                      </label>
                    ))}
                  </div>
                </fieldset>
              ))}
              <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { void ask() }}><I.Archive className="rz-icon" aria-hidden />Move the others out</button>
            </div>
          )}
        </>
      )}
      {report?.captions && <CaptionsBlock found={report.captions} missing={missing} onShow={onShow} onNoCaption={onNoCaption} />}
      {plan && (
        <PlanDialog title={`Move ${plural(plan.count ?? moveCount, 'picture')} out?`} plan={plan} what="pictures" names={plan.names}
          lead={plan.text ? [] : ['These pictures are moved into the excluded_by_look folder inside the dataset. Nothing is deleted, and they are removed from the face and body reference lists. "Move all back" in the Look panel returns them.']}
          confirm="Move them out" onConfirm={async (p) => {
            let r: MoveAnswer
            try {
              r = await sendJson<MoveAnswer>('POST', dsPath(id, '/near-dups/move'), movement(true, p.token))
            } catch (e) {
              if (e instanceof ApiError && e.code === 'changed') throw new ApiError(e.status, e.code, 'The dataset changed since the plan. Close this and press Move the others out again.')
              throw e
            }
            const bad = moveErrors(r.errors)
            toast(`Moved ${plural((r.moved ?? []).length, 'picture')} out.${bad ? ` Not moved: ${bad}` : ''}`, bad ? 'error' : 'ok')
            setPlan(null)
            setTick((t) => t + 1)
            onChanged()
            void draftStore.load()
          }} onClose={() => setPlan(null)} />
      )}
    </section>
  )
}

type JobRef = { id: string }

// ---------------------------------------------------------------- look filter

/** One scored picture. A dataset has thousands, and one click changes one of them. */
const LookRow = memo(function LookRow({ id, name, score, on, off, onToggle }: { id: string; name: string; score: number | null; on: boolean; off: boolean; onToggle: (n: string) => void }) {
  return (
    <li className={`ds-lk__row${on ? ' ds-lk__row--on' : ''}`}>
      <img src={thumbUrl(id, name)} alt="" loading="lazy" />
      <span className="ds-lk__name" title={name}>{name}</span>
      <span className="rz-tnum">{typeof score === 'number' ? score.toFixed(2) : 'no score'}</span>
      <button type="button" className="rz-chip" aria-pressed={on} aria-label={`Mark ${name}`} disabled={off} onClick={() => onToggle(name)}>{on ? 'Marked' : 'Mark'}</button>
    </li>
  )
})

export function LookPanel({ id, store, inUse, look, mode: asked, onMode, readError, reload, baselines, onChanged }: { id: string; store: JobStore; inUse: string | null; look: LookData | null; mode: LookMode | null; onMode: (m: LookMode) => void; readError: string | null; reload: () => void; baselines: Set<string>; onChanged: () => void }) {
  // the kind shown: the one chosen here, else the one the server names (the last scanned or marked)
  const mode: LookMode = asked ?? look?.mode ?? 'face'
  const [note, setNote] = useState<string | null>(null)
  const [marks, setMarks] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [plan, setPlan] = useState<Plan | null>(null)
  const [back, setBack] = useState(false)
  const job = useJobStore(store, () => { reload(); onChanged() })
  // the marks wanted (one PUT at a time, the latest set queued), the ones the server last confirmed, and the one in flight
  const shown = useRef<string[]>([])
  const wanted = useRef<{ marks: string[]; mode: LookMode } | null>(null)
  const confirmed = useRef<string[]>([])
  const sending = useRef(false)
  const setBoth = (next: string[]) => { shown.current = next; setMarks(next) }
  useEffect(() => {
    // what was read for this kind; nothing while another kind loads
    if (sending.current) return
    confirmed.current = look?.marks ?? []
    setBoth(look?.marks ?? [])
  }, [look])
  const scores = look?.scores ?? {}
  const names = useMemo(() => { const s = look?.scores ?? {}; return worstFirst(s, Object.keys(s)) }, [look?.scores])
  const marked = useMemo(() => new Set(marks), [marks])
  const scan = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ job: JobRef | string }>('POST', dsPath(id, '/look/scan'), { mode, baselines: [...baselines] })
      job.track(typeof r.job === 'string' ? r.job : r.job.id)
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const pump = async () => {
    if (sending.current) return
    sending.current = true
    try {
      while (wanted.current) {
        const w = wanted.current
        wanted.current = null
        try {
          const r = await sendJson<{ marks?: string[] }>('PUT', dsPath(id, '/look/marks'), { marked: w.marks, mode: w.mode })
          confirmed.current = r.marks ?? w.marks
          // an answer only shows when nothing newer is waiting: answers apply in order
          if (!wanted.current) setBoth(confirmed.current)
        } catch (e) {
          wanted.current = null
          setBoth(confirmed.current)
          setError(errText(e))
        }
      }
    } finally {
      sending.current = false
    }
    reload()
    onChanged()
  }
  const toggle = (n: string) => {
    const cur = shown.current
    const next = cur.includes(n) ? cur.filter((m) => m !== n) : [...cur, n]
    setBoth(next)
    wanted.current = { marks: next, mode }
    void pump()
  }
  // (the same function at every drawing, so the rows that did not change are not drawn again)
  const toggleNow = useRef(toggle)
  toggleNow.current = toggle
  const onToggle = useCallback((n: string) => toggleNow.current(n), [])
  const suggest = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await sendJson<{ marks?: string[]; cutoff?: number | null; note?: string }>('POST', dsPath(id, '/look/suggest'), { mode })
      if (r.marks) { confirmed.current = r.marks; setBoth(r.marks) }
      setNote(r.note ?? (typeof r.cutoff === 'number' ? `Marked ${plural((r.marks ?? []).length, 'picture')} scoring under ${r.cutoff.toFixed(2)}.` : null))
      reload()
      onChanged()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const askOut = async () => {
    setBusy(true)
    setError(null)
    try {
      setPlan(await sendJson<Plan>('POST', dsPath(id, '/look/move-out'), { apply: false, mode }))
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const running = job.job?.state === 'running'
  return (
    <section className="ds-look" aria-label="Look filter">
      <p className="rz-muted ds-lede">Scores every picture against your reference pictures, so you can move out the ones that do not look like the person. Pick baseline pictures with the Baseline button on the Pictures tab.</p>
      <div className="ds-bar">
        <div className="rp-seg" role="group" aria-label="Look scan">
          {(['face', 'body'] as const).map((m) => <button key={m} type="button" className="rz-chip" aria-pressed={mode === m} onClick={() => { setNote(null); onMode(m) }}>{m === 'face' ? 'Face' : 'Body'}</button>)}
        </div>
        <span className="rz-muted ds-device">{mode === 'face' ? 'The face scan runs on the CPU.' : <>The body scan runs on <b>{look?.device || 'the device of the Train settings'}</b> (the SAM 3 / NLF device in Train).</>}</span>
        <span className="grow" />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || running || (!!inUse && !job.job)} title={inUse && !job.job ? inUse : undefined} onClick={() => { void scan() }}><I.ScanFace className="rz-icon" aria-hidden />Scan</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || running || names.length < 4} title={names.length < 4 ? 'Needs at least 4 scores' : undefined} onClick={() => { void suggest() }}><I.Sparkles className="rz-icon" aria-hidden />Auto-suggest</button>
      </div>
      {job.job && <JobBar job={job.job} label="Look scan" onCancel={() => { void job.cancel().then((e) => { if (e) setError(e) }) }} onClear={job.clear} />}
      {(error || readError) && <p className="ds-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error ?? readError}</p>}
      {note && <p className="ds-note" role="status"><I.Info className="rz-icon" aria-hidden />{note}</p>}
      {names.length === 0 && !running && <p className="rz-muted">No {mode} scores yet. Press Scan.</p>}
      {names.length > 0 && (
        <>
          <p className="rz-muted">{plural(marks.length, 'picture')} marked, worst scores first.{typeof look?.median === 'number' ? ` Median ${look.median.toFixed(2)}.` : ''}{typeof look?.cutoff === 'number' ? ` Cutoff ${look.cutoff.toFixed(2)}.` : ''}</p>
          <ul className="ds-lk">
            {names.map((n) => (
              <LookRow key={n} id={id} name={n} score={scores[n]} on={marked.has(n)} off={!look} onToggle={onToggle} />
            ))}
          </ul>
        </>
      )}
      <div className="ds-bar">
        <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || running || marks.length === 0} onClick={() => { void askOut() }}><I.Archive className="rz-icon" aria-hidden />Move marked out</button>
        <button type="button" className="rz-btn rz-btn--ghost" disabled={busy || running || countOf(look?.excluded) === 0} onClick={() => setBack(true)}><I.RotateCcw className="rz-icon" aria-hidden />Move all back{countOf(look?.excluded) > 0 ? ` (${countOf(look?.excluded)})` : ''}</button>
      </div>
      {plan && (
        <PlanDialog title={`Move ${plural(plan.count ?? marks.length, 'picture')} out?`} plan={plan} names={plan.names}
          lead={['The marked pictures are moved into the excluded_by_look folder inside the dataset and removed from the face and body reference lists. Nothing is deleted.']}
          confirm="Move them out" onConfirm={async (p) => {
            const r = await sendJson<MoveAnswer>('POST', dsPath(id, '/look/move-out'), { apply: true, token: p.token, mode })
            const bad = moveErrors(r.errors)
            toast(`Moved ${plural((r.moved ?? []).length, 'picture')} out.${bad ? ` Not moved: ${bad}` : ''}`, bad ? 'error' : 'ok')
            setPlan(null)
            reload()
            onChanged()
            void draftStore.load()
          }} onClose={() => setPlan(null)} />
      )}
      {back && (
        <PlanDialog title="Move all pictures back?" plan={{ token: '' }}
          lead={['Every picture in the excluded_by_look folder goes back into the dataset, with its caption. A name that was taken since gets a numbered name beside it (for example blue_2.png).']}
          confirm="Move them all back" onConfirm={async () => {
            const r = await sendJson<{ moved?: string[]; kept?: string[]; errors?: unknown }>('POST', dsPath(id, '/look/move-back'), {})
            const bad = moveErrors(r.errors)
            toast(`Moved ${plural((r.moved ?? []).length, 'picture')} back.${(r.kept ?? []).length ? ` ${plural((r.kept ?? []).length, 'picture')} stayed in excluded_by_look.` : ''}${bad ? ` Not moved: ${bad}` : ''}`, bad || (r.kept ?? []).length ? 'info' : 'ok')
            setBack(false)
            reload()
            onChanged()
          }} onClose={() => setBack(false)} />
      )}
    </section>
  )
}
