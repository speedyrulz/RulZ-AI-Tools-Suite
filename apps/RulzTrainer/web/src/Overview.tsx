import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { Chart } from './Chart'
import { buildOption } from './chartOptions'
import { Left, lossSpecs, likenessSpecs, Metric, placeSpecs } from './chartsModel'
import { useXMode } from './xaxis'
import * as I from './icons'
import { AppLink } from './components'
import { Dialog, XSwitch } from './ui'
import { Viewer, ViewerItem } from './Viewer'
import { ApiError, runPath, sendJson } from './api'
import { runHref } from './route'
import { toast } from './toast'
import { groupInt, oneDecimal } from './format'
import {
  Banner, banners, keyNumbers, likenessNow, racerRows, raceNote, workingRate
} from './statusModel'
import type { GpusData, PictureImage, PictureStep, Pictures, RunActivity, StatusAnswer } from './runTypes'
import type { Machine, Run } from './types'
import type { Loaded } from './useRuns'
import { RunTile } from './TileImg'
import { ClarityCard } from './ClarityParts'
import { HeldOutCard } from './HeldOutCard'
import { RunBand } from './RunBand'
import type { BandModel } from './runBandModel'
import { hasClarity, pictureClarityText } from './clarityModel'
import { FoldCard } from './FoldCard'

const SMOOTHING = 0.8

export interface OverviewProps {
  answer: StatusAnswer
  /** The `current` topic's run when it is this run (its numbers are newer than the answer's). */
  live: Run | null
  isLive: boolean
  job: string
  state: string
  rowError: string | null
  placeholderWhen: string
  machine: Machine | null
  gpus: GpusData | null
  pictures: Loaded<Pictures>
  activity: RunActivity | null
  /** How far the run is (runBandModel.ts), the model line and a waiting run's "Starts when" line: the band's left half. */
  band: BandModel
  meta: string
  queuedText: string
}

function Banners({ list }: { list: Banner[] }) {
  const [open, setOpen] = useState<string | null>(null)
  if (!list.length) return null
  const shown = list.slice(0, 2)
  const more = list.slice(2)
  return (
    <div className="rp-banners" role="region" aria-label="Notices">
      {shown.map((b) => (
        <div key={b.id} className={`rp-bwrap${b.id === 'error' ? ' rp-bwrap--tall' : ''}`}>
          <button type="button" className={`rp-banner rp-banner--${b.tone}`} data-open={open === b.id || undefined} title={b.text} aria-expanded={open === b.id} onClick={() => setOpen(open === b.id ? null : b.id)}>
            {b.tone === 'info' ? <I.Info className="rz-icon" aria-hidden /> : <I.Warn className="rz-icon" aria-hidden />}
            <span className="rp-banner__t">{b.text}</span>
          </button>
        </div>
      ))}
      {more.length > 0 && (
        <div className="rp-bwrap">
          <button type="button" className="rp-banner rp-banner--info" data-open={open === 'more' || undefined} aria-expanded={open === 'more'} onClick={() => setOpen(open === 'more' ? null : 'more')}>
            <I.Info className="rz-icon" aria-hidden />
            <span className="rp-banner__t">{open === 'more' ? more.map((b) => b.text).join('\n') : `${more.length} more ${more.length === 1 ? 'notice' : 'notices'}`}</span>
          </button>
        </div>
      )}
    </div>
  )
}

function RaceStrip({ answer, job, running }: { answer: StatusAnswer; job: string; running: boolean }) {
  const race = answer.status?.race
  const rows = useMemo(() => racerRows(race, running), [race, running])
  const [drop, setDrop] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [all, setAll] = useState(false)
  const [cut, setCut] = useState(false)
  const noteEl = useRef<HTMLParagraphElement>(null)
  const note = race ? raceNote(race, running) : ''
  const whole = all || !!race?.awaiting
  // Never cut a line: the clamp is whole lines (the box is as tall as they are); "Show all" appears only when text is hidden.
  useEffect(() => {
    const el = noteEl.current
    if (!el || whole) return
    const measure = () => setCut(el.scrollHeight > el.clientHeight + 1)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [note, whole, rows.length])
  if (!race || !rows.length) return null
  const call = async (what: 'drop' | 'pick', name: string) => {
    setBusy(true)
    try {
      await sendJson('POST', runPath(answer.canonical, `/race/${what}`), { name })
      toast(what === 'drop' ? `Asked to drop ${name} after the current step.` : `Everyone continues from ${name}.`)
    } catch (e) {
      toast(e instanceof ApiError ? e.message : 'The request failed', 'error')
    } finally {
      setBusy(false)
      setDrop(null)
    }
  }
  return (
    <section className="rp-race" aria-label="Configuration race">
      <div className="rp-race__notebox">
        <p ref={noteEl} className={`rp-race__note${whole ? ' rp-race__note--all' : ''}`}>{note}</p>
        {!race.awaiting && (cut || all) && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-expanded={all} onClick={() => setAll(!all)}>{all ? 'Show less' : 'Show all'}</button>}
      </div>
      <div className="rp-race__rows">
        {rows.map((r) => (
          <div key={r.name} className={`rp-racer rp-racer--${r.tone}`} title={r.settings ? `${r.name}: ${r.settings}` : r.name}>
            <div className="rp-racer__top">
              <b className="rp-racer__name">{r.name}</b>
              <span className="rp-racer__score rz-tnum">{oneDecimal(r.score, r.score == null ? '' : '%')}</span>
            </div>
            <div className="rp-racer__state">
              {r.tone === 'win' ? <I.Trophy className="rz-icon" aria-hidden /> : r.tone === 'out' ? <I.Stop className="rz-icon" aria-hidden /> : r.tone === 'live' ? <I.Play className="rz-icon" aria-hidden /> : <I.Clock className="rz-icon" aria-hidden />}
              <span>{r.state}</span>
              {r.canPick && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => call('pick', r.name)}>Continue from</button>}
              {r.canDrop && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => setDrop(r.name)}>Drop</button>}
            </div>
          </div>
        ))}
      </div>
      {drop && (
        <Dialog
          title={`Drop ${drop} from the race?`}
          desc={`It stops training now and its LoRA is saved as ${job}_${drop}_dropped; the race goes on without it. This cannot be undone.`}
          onClose={() => setDrop(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setDrop(null)}>Keep it</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => call('drop', drop)}>Drop it</button>
          </>}
        />
      )}
    </section>
  )
}

/** The run's own GPU note (its second GPU's job). The GPUs and memory themselves are in the left rail on every page (Rail.tsx; a bar under the top bar on a phone). */
function GpuStrip({ answer, isLive }: { answer: StatusAnswer; isLive: boolean }) {
  const note = answer.notes?.second_gpu
  if (!isLive || !note) return null
  return (
    <section className="rp-gpus" aria-label="GPUs">
      {note && (
        <span className="rp-gpu" title={[note.title, note.value, note.detail, note.sub].filter(Boolean).join(' · ')}>
          <span className={`rz-dot ${note.dot}`.trim()} aria-hidden />
          <b>{note.title}</b>
          <span className="rz-muted">{[note.value, note.detail].filter(Boolean).join(' · ')}</span>
        </span>
      )}
    </section>
  )
}

function pictureCaption(i: PictureImage, n: number, kind: 'sample' | 'probe'): string {
  if (kind === 'sample') return i.prompt ? i.prompt : `Sample ${n + 1}`
  return [i.person, i.racer, i.kind ?? 'probe', i.seed != null ? `#${i.seed}` : ''].filter(Boolean).join(' ')
}

function scoreOf(i: PictureImage): number | null {
  const v = i.combined ?? i.score ?? null
  return v != null && Number.isFinite(v) ? v : null
}

/** What an empty Samples or Probes card of the Overview says. */
export function emptyPicturesText(kind: 'sample' | 'probe', w: { queued: boolean; loaded: boolean; error: string; source: string | null; live: boolean; failed: boolean }): string {
  const what = kind === 'sample' ? 'Samples' : 'Probes'
  if (w.queued) return `${what} appear when the run starts.`
  if (!w.loaded) return `Loading the ${what.toLowerCase()}.`
  if (w.error) return `The ${what.toLowerCase()} could not be read: ${w.error}`
  if (w.source === 'none' && !w.live) return `This run kept no ${what.toLowerCase()}.`
  if (!w.live && w.failed) return `This run ended before its first ${what.toLowerCase()}.`
  if (!w.live) return `This run made no ${what.toLowerCase()}.`
  return kind === 'sample' ? 'Samples appear after the first sample step.' : 'Probes appear after the first probe.'
}

/** The newest samples and the newest probes, each in a card of its own that folds on its own. */
function Newest({ pictures, answer, job, isLive, state }: { pictures: Loaded<Pictures>; answer: StatusAnswer; job: string; isLive: boolean; state: string }) {
  const d = pictures.data
  const sample: PictureStep | undefined = d?.samples[d.samples.length - 1]
  const probe: PictureStep | undefined = d?.probes[d.probes.length - 1]
  const w = { queued: state === 'queued', loaded: pictures.loaded, error: pictures.error ?? '', source: d?.source ?? null, live: isLive, failed: state === 'failed' }
  const all = runHref(answer.canonical, 'pictures')
  return (
    <div className="rp-newest">
      <NewestSamples step={sample} empty={emptyPicturesText('sample', w)} all={all} job={job} />
      <NewestProbes step={probe} empty={emptyPicturesText('probe', w)} all={all} job={job} />
    </div>
  )
}

function NewestHead({ step, all }: { step: PictureStep | undefined; all: string }) {
  return <>
    {step && <span className="rz-faint rz-tnum rp-small">Step {groupInt(step.step)}</span>}
    <span className="grow" />
    <AppLink href={all} className="rz-btn rz-btn--ghost rz-btn--sm">All pictures<I.ChevronRight className="rz-icon" aria-hidden /></AppLink>
  </>
}

/** The picture that is open and the step's set it was opened from: a newer step that arrives meanwhile does not change it. */
type OpenPicture = { items: ViewerItem[]; at: number } | null

function NewestSamples({ step, empty, all, job }: { step: PictureStep | undefined; empty: string; all: string; job: string }) {
  const [open, setOpen] = useState<OpenPicture>(null)
  const items = useMemo<ViewerItem[]>(() => (step?.images ?? []).map((i, n) => ({ url: i.url, media: i.media, caption: `Sample ${n + 1}, step ${groupInt(step!.step)}${i.prompt ? `: ${i.prompt}` : ''}` })), [step])
  return (
    <FoldCard as="aside" fold="overview:newest-samples" title={step ? `Samples (${step.images.length})` : 'Samples'} label="Newest samples" className="rp-newest__card" head={<NewestHead step={step} all={all} />}>
      {!step ? (
        <div className="rp-empty"><I.Image className="rz-icon" aria-hidden /><span>{empty}</span></div>
      ) : (
        <div className="rp-pics rp-samples">
          {step.images.map((i, n) => (
            <button key={i.url} type="button" className="rp-pic" aria-label={`Sample ${n + 1}${i.media === 'video' || i.media === 'clip' ? ` (${i.media})` : ''}, step ${step.step}`} onClick={() => setOpen({ items, at: n })}>
              <RunTile url={i.poster ?? i.url} />
              {(i.media === 'video' || i.media === 'clip') && <span className="rp-pic__cap">{i.media}</span>}
            </button>
          ))}
        </div>
      )}
      {open && <Viewer items={open.items} index={open.at} onIndex={(at) => setOpen({ ...open, at })} onClose={() => setOpen(null)} />}
      <span className="rz-sr">{job}</span>
    </FoldCard>
  )
}

function NewestProbes({ step, empty, all, job }: { step: PictureStep | undefined; empty: string; all: string; job: string }) {
  const [open, setOpen] = useState<OpenPicture>(null)
  const items = useMemo<ViewerItem[]>(() => (step?.images ?? []).map((i, n) => {
    const s = scoreOf(i)
    return { url: i.url, caption: `${pictureCaption(i, n, 'probe')}, step ${groupInt(step!.step)}`, score: [s != null ? `likeness ${s.toFixed(1)}` : '', pictureClarityText(i)].filter(Boolean).join(' | ') || undefined }
  }), [step])
  return (
    <FoldCard as="aside" fold="overview:newest-probes" title={step ? `Probes (${step.images.length})` : 'Probes'} label="Newest probes" className="rp-newest__card" head={<NewestHead step={step} all={all} />}>
      {!step ? (
        <div className="rp-empty"><I.Target className="rz-icon" aria-hidden /><span>{empty}</span></div>
      ) : (
        <div className="rp-pics rp-probes">
          {step.images.map((i, n) => {
            const s = scoreOf(i)
            return (
              <button key={i.url} type="button" className="rp-pic" aria-label={`${pictureCaption(i, n, 'probe')}, step ${step.step}${s != null ? `, likeness ${s.toFixed(1)}` : ''}`} title={pictureClarityText(i) || undefined} onClick={() => setOpen({ items, at: n })}>
                <RunTile url={i.url} />
                {s != null && <span className="rp-pic__score">{s.toFixed(1)}</span>}
              </button>
            )
          })}
        </div>
      )}
      {open && <Viewer items={open.items} index={open.at} onIndex={(at) => setOpen({ ...open, at })} onClose={() => setOpen(null)} />}
      <span className="rz-sr">{job}</span>
    </FoldCard>
  )
}

/** What an empty Loss or Likeness chart of the Overview says. A run with points by step but none by time (no clock) says
 *  so in Time mode, whatever its state: before 4.151.0 that case read "appears when the run starts". */
export function emptyChartText(chart: 'loss' | 'likeness', w: { mode: string; had: boolean; has: boolean; queued: boolean; kept: boolean; live: boolean }): string {
  if (w.had && !w.has && w.mode === 'time') return 'This run has no training time recorded, so it cannot be drawn by time. Switch the charts to Steps.'
  if (chart === 'loss') return w.queued ? 'The loss chart appears when the run starts.' : w.kept ? 'The loss chart is not kept once the run\'s folder is gone.' : w.live ? 'The loss chart appears after the first steps.' : 'This run did not record a loss.'
  return w.queued ? 'Likeness is measured once the run has started.' : w.live ? 'Likeness appears after the first probe.' : 'This run did not measure likeness.'
}

export function Overview(p: OverviewProps) {
  const st = p.answer.status
  const record = p.answer.record
  // The live job's numbers (the `current` topic, every second) are newer than the answer's diffs only for step and total.
  const mode = useXMode()
  const src = (st ?? record ?? {}) as Record<string, unknown>
  // the clock changes at every step: only a chart drawn by time is built again for it
  const clock = mode === 'time' ? st?.clock : null
  const racerClocks = mode === 'time' ? st?.clock_racers : null
  const lossP = useMemo(() => {
    const raw = lossSpecs(st, SMOOTHING, 'step')
    return { had: raw[0].data.length > 0, specs: placeSpecs(lossSpecs(st, SMOOTHING, mode), mode, src, {} as Left) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [st?.losses, st?.id_losses, st?.step, st?.race_step, clock, racerClocks, mode])
  const likeP = useMemo(() => {
    const all = new Set<Metric>(['combined', 'face', 'body'])
    const raw = likenessSpecs(st, record, all, true)
    return { had: raw.some((s) => s.data.length > 0), specs: placeSpecs(raw, mode, src, {} as Left) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [st?.probes, st?.likeness, st?.race?.names, clock, racerClocks, record, mode])
  const now = likenessNow(st, record)
  const nums = keyNumbers(st, p.activity, workingRate(st, p.answer.notes?.working_rate ?? ''))
  const bannerList = banners({ status: st, rowError: p.rowError, notes: p.answer.notes, machine: p.machine, bucket: p.gpus?.bucket_download ?? null, live: p.isLive })
  const hasLoss = lossP.specs.some((s) => s.data.length > 0)
  const hasLike = likeP.specs.some((s) => s.data.length > 0)
  const queued = p.state === 'queued'
  const kept = !st && !!record
  const why = { mode, queued, kept, live: p.isLive }
  const lossWhy = emptyChartText('loss', { ...why, had: lossP.had, has: hasLoss })
  const likeWhy = emptyChartText('likeness', { ...why, had: likeP.had, has: hasLike })
  // the stage line of the band: the stage and what the status says about it, less the count the headline already shows
  const stageMore = nums.stageSub.split(' · ').filter((t) => t && t !== p.band.headline).join(' · ')
  const stage = st && p.state !== 'queued' && nums.stage !== '-' ? `Stage: ${[nums.stage, stageMore].filter(Boolean).join(' · ')}` : ''
  return (
    <div className="rp-ov">
      <RunBand m={p.band} meta={p.meta} queuedText={p.queuedText} state={p.state} stage={stage}>
        <dl className="rp-nums">
          <div className="rp-num rp-num--like">
            <dt><span className="rz-tint rz-tint--teal" aria-hidden><I.Target className="rz-icon" /></span>Likeness</dt>
            {now.has ? (
              <>
                <dd>{oneDecimal(now.combined)}</dd>
                {now.best != null && <dd className="rp-plain rp-plain--ok">Best <b>{oneDecimal(now.best)}</b>{now.bestStep != null && <> at step <b>{groupInt(now.bestStep)}</b></>}</dd>}
                {now.normalized && <dd className="rp-plain">0 = a stranger, 100 = your references</dd>}
              </>
            ) : (
              <>
                <dd>-</dd>
                <dd className="rp-plain">{likeWhy}</dd>
              </>
            )}
          </div>
          <div className="rp-num rp-num--parts">
            <dt><span className="rz-tint rz-tint--blue" aria-hidden><I.ScanFace className="rz-icon" /></span>Face and body</dt>
            <dd className="rp-pair"><span><small>Face</small> {now.has ? oneDecimal(now.face) : '-'}</span><span><small>Body</small> {now.has ? oneDecimal(now.body) : '-'}</span></dd>
          </div>
          <div className="rp-num">
            <dt><span className="rz-tint rz-tint--violet" aria-hidden><I.Activity className="rz-icon" /></span>Loss</dt>
            <dd>{nums.loss}</dd>
            {nums.lossSub ? <dd className="rp-plain">{nums.lossSub}</dd> : kept ? <dd className="rp-plain">Not kept</dd> : null}
          </div>
          <div className="rp-num">
            <dt><span className="rz-tint rz-tint--orange" aria-hidden><I.Zap className="rz-icon" /></span>Learning rate</dt>
            <dd>{nums.lr}</dd>
            {nums.lrSub && <dd className="rp-plain">{nums.lrSub.split(' \u00b7 ').map((t, i) => <Fragment key={i}>{i > 0 && ' \u00b7 '}<span className="rp-keep">{t}</span></Fragment>)}</dd>}
          </div>
          {(now.has || hasClarity(st, record)) && <ClarityCard answer={p.answer} />}
          <HeldOutCard answer={p.answer} />
        </dl>
      </RunBand>
      <Banners list={bannerList} />
      <RaceStrip answer={p.answer} job={p.job} running={p.isLive} />
      <GpuStrip answer={p.answer} isLive={p.isLive} />
      <Newest pictures={p.pictures} answer={p.answer} job={p.job} isLive={p.isLive} state={p.state} />
      <div className="rp-charts">
        <FoldCard fold="overview:likeness" title="Likeness">
          {hasLike
            ? <Chart label={`Likeness by ${mode === 'time' ? 'training time' : 'step'}`} deps={[likeP]} make={(c) => buildOption({ specs: likeP.specs, mode, y: { min: 0, max: 100, decimals: 0 }, xFromZero: true }, c)} />
            : <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{likeWhy}</span></div>}
        </FoldCard>
        <FoldCard fold="overview:loss" title="Loss" head={<><span className="grow" /><XSwitch /></>}>
          {hasLoss
            ? <Chart label={`Loss by ${mode === 'time' ? 'training time' : 'step'}`} deps={[lossP]} make={(c) => buildOption({ specs: lossP.specs, mode }, c)} />
            : <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{lossWhy}</span></div>}
        </FoldCard>
      </div>
    </div>
  )
}
