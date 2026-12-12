import { useEffect, useMemo, useState } from 'react'
import { AppLink } from './components'
import { Overview } from './Overview'
import { ChartsView } from './ChartsView'
import { PicturesView } from './PicturesView'
import { MapsView } from './MapsView'
import { LogView } from './LogView'
import { FilesView, NO_FILES_REASON } from './FilesView'
import { RunSettingsView } from './RunSettingsView'
import { QueueAgainDialog, RemoveDialog, RenameDialog } from './RunDialogs'
import { openRunInTrain } from './trainActions'
import type { MapsAnswer } from './mapsModel'
import { Dialog, MenuItem, PopMenu, StateBadge } from './ui'
import * as I from './icons'
import { ApiError, runPath, sendJson } from './api'
import { COMPARE_READY, compareHref, replaceRunAddress, RUNS_HREF, runHref, View, VIEWS, VIEW_LABEL } from './route'
import { navigate } from './nav'
import { isRaceAnswer } from './compareModel'
import { useSnapshot } from './store'
import { useGpus, useRunPictures, useRunRoute, useRunsList, useRunStatus } from './useRuns'
import { toast } from './toast'
import { etaText, groupInt, percentOf, whenText } from './format'
import { startsText, StateLook, stateLook, Item } from './runsModel'
import type { RunRow, RowState, SavedAnswer, StatusAnswer } from './runTypes'
import type { Run } from './types'

type Shown = RowState | 'queued'

function look(state: Shown, interrupted: boolean): StateLook {
  if (state === 'queued') return { label: 'Queued', icon: 'clock', cls: '' }
  const it = { group: state === 'running' ? 'running' : state === 'finished' ? 'finished' : 'problem', row: { state, interrupted } } as unknown as Item
  return stateLook(it)
}

function whereText(w: StatusAnswer['where'], row: RunRow | undefined): { cloud: boolean; text: string } {
  const plain = typeof w === 'string' ? w : [w?.place, w?.detail].filter(Boolean).join(' · ')
  const r = row?.where
  const text = r ? [/vast/i.test(r.place) ? 'vast.ai' : 'This PC', r.detail].filter(Boolean).join(' · ') : plain
  return { cloud: /vast/i.test(text), text: text || 'This PC' }
}

function Progress(props: { state: Shown; interrupted: boolean; step: number | null; total: number | null; live: Run | null; meta: string; queuedText: string }) {
  const { state, step, total, live } = props
  if (state === 'queued') {
    return (
      <div className="rp-row rp-prog">
        <span className="rp-note"><I.Clock className="rz-icon" aria-hidden /><b>Queued.</b> {props.queuedText}</span>
        <span className="rp-meta">{props.meta}</span>
      </div>
    )
  }
  const setup = !!live && state === 'running' && live.setup
  const frac = live && state === 'running' && live.frac != null ? live.frac : null
  const pct = setup ? (live?.setup_frac != null ? Math.round(live.setup_frac * 100) : null) : frac != null ? Math.round(frac * 100) : percentOf(step, total)
  const left = state === 'running' ? etaText(live?.eta_seconds) : ''
  const ended = state === 'finished' ? 'Finished' : state === 'stopped' ? (props.interrupted ? 'Interrupted: the WebUI or the PC stopped under it' : 'Stopped') : state === 'failed' ? 'Ended by an error' : ''
  return (
    <div className="rp-row rp-prog">
      <b>{setup ? (live?.stage || 'Setting up') : `Step ${groupInt(step ?? 0)}${total ? ` of ${groupInt(total)}` : ''}`}</b>
      <div className="rz-progress" role="progressbar" aria-label={setup ? 'Setup progress' : 'Progress'} aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
        {setup && live?.setup_frac == null
          ? <div className="rz-progress__fill rz-progress__fill--busy" />
          : <div className="rz-progress__fill" style={{ width: `${Math.max(2, pct ?? 0)}%` }} />}
      </div>
      {pct != null && !setup && <span><b>{pct}%</b></span>}
      {state === 'running' && <span>{left ? <><b>{left}</b> left</> : 'Time left unknown'}</span>}
      {ended && <span>{ended}</span>}
      <span className="rp-meta">{props.meta}</span>
    </div>
  )
}

export function RunPage({ id, view }: { id: string; view: View }) {
  const q = useRunStatus(id)
  const list = useRunsList()
  const snap = useSnapshot()
  const answer = q.data
  const canonical = answer?.canonical ?? null
  const current = snap.state?.run ?? null
  const liveRun: Run | null = canonical && current && current.id === canonical && current.state !== 'idle' ? current : null
  const state: Shown | null = answer ? (liveRun ? (liveRun.state as Shown) : (answer.state === 'idle' ? 'stopped' : answer.state)) : null
  const isLive = state === 'running'
  const row = list.data?.runs.find((r) => r.id === canonical || r.id === id)
  const queueRow = list.data?.queue.waiting.find((w) => w.id === canonical || w.id === id)
  // a race: the list's flag, its live race state, or its kept settings
  const isRace = !!row?.race || !!answer?.status?.race || isRaceAnswer(answer ?? null)
  const pictures = useRunPictures(canonical ?? id, (view === 'overview' || view === 'pictures') && !!answer && state !== 'queued')
  const maps = useRunRoute<MapsAnswer>(canonical ?? id, '/maps', view === 'maps' && !!answer && state !== 'queued')
  const savedForMenu = useRunRoute<SavedAnswer>(canonical ?? id, '/saved', !!answer?.files && state !== 'queued', false)
  const reloadSaved = savedForMenu.reload
  useEffect(() => {
    if (answer?.files) reloadSaved()
  }, [state, answer?.files, reloadSaved])
  const [dialog, setDialog] = useState<'rename' | 'remove' | 'again' | null>(null)
  const gpus = useGpus(isLive && view === 'overview')
  const [kill, setKill] = useState(false)
  const [busy, setBusy] = useState<'stop' | 'kill' | null>(null)

  useEffect(() => {
    if (canonical && canonical !== id) replaceRunAddress(canonical, view)
  }, [canonical, id, view])
  useEffect(() => {
    document.title = `${row?.name ?? queueRow?.label ?? queueRow?.job ?? 'Run'} - RulZ AI Trainer`
  }, [row, queueRow])
  useEffect(() => {
    if (!isLive) setBusy(null)
  }, [isLive])

  const name = row?.name || queueRow?.label || queueRow?.job || row?.job || (answer ? 'Run' : 'Loading the run')
  const step = liveRun?.step ?? answer?.status?.step ?? row?.step ?? answer?.record?.step ?? null
  const total = liveRun?.total ?? answer?.status?.total ?? row?.total ?? answer?.record?.total ?? queueRow?.steps ?? null
  const model = row?.model ?? queueRow?.model ?? ''
  const adapter = row?.adapter ?? queueRow?.adapter ?? ''
  const started = row?.started ? `started ${whenText(row.started)}` : ''
  const meta = [model, adapter].filter(Boolean).join(' · ') + (started ? `${model || adapter ? ' · ' : ''}${started}` : '')
  const where = answer ? whereText(answer.where, row) : { cloud: false, text: '' }
  const activity = liveRun?.activity ?? answer?.activity ?? null
  const startsLine = queueRow && list.data ? startsText(queueRow, list.data.queue, current) : 'Starts when the GPU is free'

  const call = async (what: 'stop' | 'kill') => {
    if (!canonical) return
    setBusy(what)
    try {
      const r = await sendJson<{ message?: string } | null>('POST', runPath(canonical, `/${what}`))
      toast(r?.message ?? (what === 'stop' ? 'Stop requested. The LoRA is saved after the current step.' : 'The process was killed (no final save).'))
    } catch (e) {
      setBusy(null)
      toast(e instanceof ApiError ? e.message : 'The request failed', 'error')
    }
  }

  const queueCall = (fn: () => Promise<unknown>, done: string, leave = false) => {
    fn().then(() => {
      toast(done)
      if (leave) navigate(RUNS_HREF)
    }, (e: unknown) => toast(e instanceof ApiError ? e.message : 'The request failed', 'error'))
  }
  const moreItems = useMemo(() => {
    const items: MenuItem[] = []
    if (!answer) return items
    const hasLikeness = !!(answer.status?.probes?.length || answer.record?.probes?.combined?.length)
    const files = savedForMenu.data?.groups.flatMap((g) => g.files) ?? []
    const newest = [...files].sort((a, b) => (b.modified ?? 0) - (a.modified ?? 0))[0]
    const best = files.find((f) => f.best)
    const noFiles = !answer.files
    const why = noFiles && answer.kind !== 'queue' ? NO_FILES_REASON : undefined
    if (answer.kind === 'queue') {
      const q = queueRow
      const entry = q?.entry ?? answer.canonical.replace(/^queue:/, '')
      const count = list.data?.queue.waiting.length ?? 0
      items.push(
        { label: 'Move up in the queue', icon: 'ArrowUp', disabled: !q || q.position <= 0, onClick: () => queueCall(() => sendJson('POST', `/api/v1/queue/${encodeURIComponent(entry)}/move`, { to: (q?.position ?? 1) - 1 }), 'Moved up in the queue.') },
        { label: 'Move down in the queue', icon: 'ArrowDown', disabled: !q || q.position >= count - 1, onClick: () => queueCall(() => sendJson('POST', `/api/v1/queue/${encodeURIComponent(entry)}/move`, { to: (q?.position ?? 0) + 1 }), 'Moved down in the queue.') },
        { label: 'Remove from the queue', icon: 'Trash', danger: true, onClick: () => queueCall(() => sendJson('DELETE', `/api/v1/queue/${encodeURIComponent(entry)}`), 'Removed from the queue.', true) }
      )
      return items
    }
    const act = row?.actions
    if (act && (act.again || act.continue || act.queue_again)) {
      const open = (mode: 'again' | 'continue') => { openRunInTrain(answer.canonical, mode).then((why) => { if (why) toast(why, 'error') }) }
      if (act.again) items.push({ label: 'Run again', icon: 'Play', onClick: () => open('again') })
      if (act.continue) items.push({ label: 'Continue', icon: 'RotateCcw', onClick: () => open('continue') })
      if (act.queue_again) items.push({ label: 'Queue again', icon: 'ListPlus', onClick: () => setDialog('again') })
      items.push({ sep: true, label: '' })
    }
    if (answer.kind === 'history' && row) items.push({ label: 'Rename', icon: 'Pencil', onClick: () => setDialog('rename') })
    items.push({ label: 'Download newest LoRA', icon: 'Download', href: newest?.url, download: true, disabled: !newest, note: noFiles ? why : !newest ? 'No LoRA saved yet' : newest.name })
    items.push({ label: 'Download best LoRA', icon: 'Trophy', href: best?.url, download: true, disabled: !best, note: noFiles ? why : !best ? 'No best file marked yet' : best.name })
    if (hasLikeness) items.push({ label: 'Download likeness spreadsheet', icon: 'FileSpreadsheet', href: runPath(answer.canonical, '/likeness.xlsx'), download: true })
    items.push({
      label: 'Make report', icon: 'FileText', disabled: noFiles || isLive, note: noFiles ? why : isLive ? 'Not while it is running' : undefined, onClick: () => {
        sendJson('POST', runPath(answer.canonical, '/report'))
          .then(() => toast('The run report was made in the run folder.'))
          .catch((e: unknown) => toast(e instanceof ApiError ? e.message : 'The request failed', 'error'))
      }
    })
    if (COMPARE_READY) items.push({ label: 'Compare with other runs', icon: 'GitCompare', href: compareHref([answer.canonical]) })
    if (answer.kind === 'history' && row && !isLive) items.push({ sep: true, label: '' }, { label: 'Remove from the list', icon: 'Trash', danger: true, onClick: () => setDialog('remove') })
    return items
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [answer, savedForMenu.data, queueRow, list.data?.queue.waiting.length, row, isLive])

  if (q.notFound) {
    return (
      <div className="rp rp-missing">
        <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>This run is not in the list any more. It may have been removed.</span></div>
        <AppLink href={RUNS_HREF} className="rz-btn rz-btn--secondary"><I.ArrowLeft className="rz-icon" aria-hidden />Back to Runs</AppLink>
      </div>
    )
  }

  return (
    <div className="rp">
      <div className="rp-head">
        <div className="rp-row">
          <AppLink href={RUNS_HREF} className="rp-back"><I.ArrowLeft className="rz-icon" aria-hidden />Runs</AppLink>
        </div>
        <div className="rp-row rp-titlerow">
          <h1 className="rp-title">{name}</h1>
          {state && <StateBadge look={look(state, answer?.interrupted ?? false)} />}
          {where.text && <span className="rp-place">{where.cloud ? <I.Cloud className="rz-icon" aria-hidden /> : <I.Pc className="rz-icon" aria-hidden />}{where.text}</span>}
          {row?.experiment && <span className="rz-badge rz-badge--sm"><I.Layers className="rz-icon" aria-hidden />{row.experiment.arm ? `${row.experiment.name}, ${row.experiment.arm}` : row.experiment.name}</span>}
          <span className="grow" />
          <div className="rp-actions">
            {isLive && where.cloud && <span className="rp-cloudnote" role="note"><I.Info className="rz-icon" aria-hidden />Runs on vast.ai: stop it on the classic Fleet tab for now. <a href="/">Open the classic UI</a></span>}
            {isLive && !where.cloud && (
              <>
                <button type="button" className="rz-btn rz-btn--secondary" disabled={busy != null} title="Stop after the current step and save the LoRA" onClick={() => call('stop')}>
                  <I.Stop className="rz-icon" aria-hidden />{busy === 'stop' ? 'Stopping' : 'Stop'}
                </button>
                <button type="button" className="rz-btn rz-btn--danger" disabled={busy === 'kill'} title="End the process now, without a final save" onClick={() => setKill(true)}>
                  <I.X className="rz-icon" aria-hidden />Kill
                </button>
              </>
            )}
            {isRace && COMPARE_READY && answer && (
              <button type="button" className="rz-btn rz-btn--secondary" title="Put every configuration of this race side by side in Compare" onClick={() => navigate(compareHref([answer.canonical]))}>
                <I.GitCompare className="rz-icon" aria-hidden />Compare configurations
              </button>
            )}
            {moreItems.length > 0 && <PopMenu label="More actions" icon="More" items={moreItems} />}
          </div>
        </div>
        {state ? (
          <Progress state={state} interrupted={answer?.interrupted ?? false} step={step} total={total} live={isLive ? liveRun : null} meta={meta} queuedText={startsLine} />
        ) : (
          <div className="rp-row rp-prog"><span className="rp-note">{q.error ? `The run could not be read: ${q.error}` : 'Loading the run.'}</span></div>
        )}
        {isLive && activity?.text && (
          <div className={`rp-activity${activity.stale ? ' rp-activity--stale' : ''}`} role="status" title={[activity.text, activity.line].filter(Boolean).join('\n')}>
            {activity.stale ? <I.Warn className="rz-icon" aria-hidden /> : <I.Play className="rz-icon" aria-hidden />}
            <span className="rp-activity__t">{activity.text}{activity.line ? ` · ${activity.line}` : ''}</span>
          </div>
        )}
        <nav className="rp-tabs" aria-label="Run views">
          {VIEWS.map((v) => (
            <AppLink key={v} href={runHref(canonical ?? id, v)} className="rp-tab" current={v === view}>{VIEW_LABEL[v]}</AppLink>
          ))}
        </nav>
      </div>
      <div className={`rp-body${view === 'overview' ? ' rp-body--ov' : ''}`} aria-label={VIEW_LABEL[view]}>
        {!answer && <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>{q.error ? `The run could not be read: ${q.error}` : 'Loading the run.'}</span></div>}
        {answer && view === 'overview' && state && (
          <Overview
            answer={answer} live={liveRun} isLive={isLive} job={row?.job ?? queueRow?.job ?? ''} state={state}
            rowError={row?.error ?? null} placeholderWhen="" machine={snap.state?.machine ?? null} gpus={gpus} pictures={pictures} activity={activity}
          />
        )}
        {answer && view === 'pictures' && state && <PicturesView pictures={pictures} state={state} sampleEvery={Number(answer.status?.sample_every ?? 0) || null} />}
        {answer && view === 'charts' && state !== 'queued' && <ChartsView answer={answer} job={row?.job ?? queueRow?.job ?? ''} />}
        {answer && view === 'charts' && state === 'queued' && <div className="rp-empty rp-empty--page"><I.Clock className="rz-icon" aria-hidden /><span>Charts appear when the run starts.</span></div>}
        {answer && view === 'maps' && state && <MapsView maps={maps} state={state} />}
        {answer && view === 'log' && state && <LogView id={answer.canonical} live={isLive} state={state} />}
        {answer && view === 'files' && <FilesView answer={answer} isLive={isLive} job={row?.job ?? queueRow?.job ?? ''} />}
        {answer && view === 'settings' && state && <RunSettingsView id={answer.canonical} state={state} />}
      </div>
      {dialog === 'rename' && answer && <RenameDialog id={answer.canonical} current={row?.label ?? ''} onClose={() => setDialog(null)} onDone={list.reload} />}
      {dialog === 'again' && answer && <QueueAgainDialog ids={[answer.canonical]} names={{ [answer.canonical]: row?.name ?? name }} onClose={() => setDialog(null)} onDone={list.reload} />}
      {dialog === 'remove' && answer && <RemoveDialog ids={[answer.canonical]} hasVast={/vast/i.test(row?.where.place ?? '')} onClose={() => setDialog(null)} onDone={() => navigate(RUNS_HREF)} />}
      {kill && (
        <Dialog
          title="Kill this run?"
          desc="This ends the process now, without a final save. If runs are waiting, the queue is paused so none starts by itself; stopping the instance when the runs are done is switched off."
          onClose={() => setKill(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setKill(false)}>Keep running</button>
            <button type="button" className="rz-btn rz-btn--danger" onClick={() => { setKill(false); call('kill') }}>Kill it</button>
          </>}
        />
      )}
    </div>
  )
}
