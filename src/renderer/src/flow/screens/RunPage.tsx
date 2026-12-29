// Screens 4, 8 and 11 to 14: one run while it works, and what is left of it. The buttons are the ones `offersOf` gives, never worked out here.
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { settled } from '@shared/flow/rentals'
import { offersOf, unsureStep } from '@shared/flow/view'
import { nextStep, type FlowRequest, type JobStep } from '@shared/flow/run'
import type { Result, RunId, RunView, StepReport } from '@shared/flow/window'
import { useData, useRun, type SetDraft } from '../data'
import { go } from '../nav'
import {
  answerRoute, clock, closeRows, currentStep, duration, elapsedMs, fracOf, rentedBand, rentedTiles, reportText, restsRented, runBadge, savedText, stepBadgeIn, stepLook, stepMeta, stepName, stepValue, waitedMs
} from '../model'
import { askedOf, foundNone, leftLine, leftMachines, machineLine, rentedNow, rowMachine, settledSince, unreadText } from '../rent'
import { stepIcon } from '../icons'
import { appName, hoursText } from '../workflow'
import { badgeIcon } from '../badges'
import { Badge, PanelCard, PageHead, StatusLine, Stats, TintTile } from '../ui/parts'
import { StepPath } from '../ui/StepPath'
import { RunBand } from '../ui/RunBand'
import { Dialog } from '../ui/modal'
import * as I from '../ui/icons'
import { Loading } from './Loading'
import { Machines, VAST_INSTANCES } from './Machines'

const num = (n: number): string => n.toLocaleString('en-US')

/** The question before a plain Close: it ends the run for good, which the word alone does not say. */
function CloseRun({ view, onClose }: { view: RunView; onClose: () => void }): React.JSX.Element {
  const { flow, fail } = useData()
  const [busy, setBusy] = useState(false)
  const rented = leftMachines(view.money).length > 0 || (view.money?.unread.length ?? 0) > 0
  const close = async (): Promise<void> => {
    setBusy(true)
    const no = await flow.send(view.id, { request: 'close' })
    setBusy(false)
    if (no) fail(no)
    else onClose()
  }
  return (
    <Dialog
      id="close-run"
      title={`Close ${view.name} for good?`}
      desc="It cannot be started or resumed again."
      onClose={onClose}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={onClose}>Keep it open</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => void close()}>Close the run</button>
        </>
      }
    >
      <p className="fl-p">Its programs that still run are ended. Its files stay in their folder.</p>
      {rented && <StatusLine tone="warn">What it rented on vast.ai is ended too, as far as that is possible. A machine that is stopped already, or has files that are not on this PC, is not deleted: it costs money each day until you delete it.</StatusLine>}
    </Dialog>
  )
}

function CloseAnyway({ view, onClose }: { view: RunView; onClose: () => void }): React.JSX.Element {
  const { flow, fail } = useData()
  const rows = closeRows(view)
  const machines = leftMachines(view.money)
  const unread = view.money ? unreadText(view.money) : null
  const gpus = rows.length > 0 ? Object.values(view.gpus).find((g) => g) ?? null : null
  const [busy, setBusy] = useState(false)
  const close = async (): Promise<void> => {
    setBusy(true)
    const no = await flow.send(view.id, { request: 'close', anyway: true })
    setBusy(false)
    if (no) fail(no)
    else onClose()
  }
  return (
    <Dialog
      id="close-anyway"
      title={`Close ${view.name} anyway?`}
      desc="Some of what it started could not be ended for certain."
      onClose={onClose}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={onClose}>Keep it open</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => void close()}>Close anyway</button>
        </>
      }
    >
      <p className="fl-p">{machines.length && !rows.length ? 'This is left on vast.ai:' : 'These may still be running:'}</p>
      <ul className="fl-closelist">
        {machines.map((r) => (
          <li key={r.key} className="fl-closerow">
            <TintTile><I.Server className="rz-icon" aria-hidden /></TintTile>
            <span className="fl-closerow__t">
              <span className="rz-row__name">{r.title}</span>
              <span className="rz-row__meta">{r.detail}</span>
            </span>
          </li>
        ))}
        {rows.map((r) => (
          <li key={r.key} className="fl-closerow">
            <TintTile><I.Cpu className="rz-icon" aria-hidden /></TintTile>
            <span className="fl-closerow__t">
              <span className="rz-row__name">{r.title}</span>
              <span className="rz-row__meta">{r.detail}</span>
            </span>
          </li>
        ))}
      </ul>
      {machines.length > 0 && <StatusLine tone="warn">The app tries once more to end what still runs. Whatever is left after that costs money until you delete it, on the Rentals page or on vast.ai.</StatusLine>}
      {unread && <StatusLine tone="warn">{unread}</StatusLine>}
      {(rows.length > 0 || (!machines.length && !unread)) && (
        <StatusLine tone="warn">
          Closing anyway ends nothing more. {rows.length > 0 ? `${machines.length > 0 ? 'The programs' : 'These'} keep running${gpus ? ` and keep using GPU ${gpus.index}` : ''} until they finish, or until you end them in Task Manager by their process numbers.` : 'What happened below says what is left.'}
        </StatusLine>
      )}
      <p className="fl-p fl-p--muted">The run is marked closed{view.money?.rentals.some((r) => !settled(r)) ? '. As long as its machine is not ended, no other workflow can rent one' : ', so another workflow can start'}. Its files stay in its folder.</p>
    </Dialog>
  )
}

/** A box of monospace lines that can be reached with the keyboard and starts at its end. */
function LogBox({ label, lines }: { label: string; lines: string[] }): React.JSX.Element {
  const box = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight
  }, [lines])
  return (
    <div ref={box} className="fl-logbox" tabIndex={0} role="region" aria-label={label}>
      <pre>{lines.join('\n')}</pre>
    </div>
  )
}

/** `error`: the sentence to show here, when the band does not already say it. */
function WhyStopped({ view, step, error }: { view: RunView; step: JobStep; error: string | null }): React.JSX.Element {
  const { flow, fail, say } = useData()
  const { attempt, endedAt } = view.state.steps[step.id]
  // (a step that is resumed keeps its attempt and may stop again for another reason)
  const key = `${view.id} ${step.id} ${attempt} ${endedAt} ${view.state.steps[step.id].error?.message}`
  const [answer, setAnswer] = useState<{ key: string; result: Result<StepReport> } | null>(null)
  // Asked once for a run, step, attempt and end, not at every change of the view; a late answer for another one is dropped.
  useEffect(() => {
    let wanted = true
    const done = (result: Result<StepReport>): void => {
      if (wanted) setAnswer({ key, result })
    }
    flow.stepReport(view.id, step.id).then(done, () => done({ error: 'The launcher did not answer.' }))
    return () => {
      wanted = false
    }
  }, [flow, view.id, step.id, key])
  const result = answer?.key === key ? answer.result : null
  const report = result && 'ok' in result ? result.ok : null
  const w = view.workflow
  const copy = async (r: StepReport): Promise<void> => {
    const number = w.steps.findIndex((s) => s.id === step.id) + 1
    try {
      await navigator.clipboard.writeText(reportText({ name: w.name, number, step: stepName(w, step, true), app: appName(step.app) }, r))
      say('Report copied. Look it over before you share it.')
    } catch {
      fail('The report could not be copied. Try again.')
    }
  }
  const said = report?.error ?? error
  return (
    <PanelCard title="Why it stopped" id="why-stopped">
      {error !== null && <p className="fl-p fl-why">{said}</p>}
      {!result && <p className="fl-hint" role="status">Reading the log…</p>}
      {result && 'error' in result && <StatusLine tone="warn">The log cannot be shown. {result.error}</StatusLine>}
      {report && (
        <>
          {report.logState === 'unreadable' ? <StatusLine tone="warn">The log of this step cannot be read.</StatusLine> : report.log.length === 0 ? <p className="fl-hint">No log for this step.</p> : (
            <>
              <h3 className="fl-lab">The step's log</h3>
              {report.logCut && <p className="fl-hint">Only the end of the log is shown.</p>}
              <LogBox label="The step's log" lines={report.log} />
            </>
          )}
          {report.runner.length > 0 && (
            <>
              <h3 className="fl-lab">The runner's own lines</h3>
              <LogBox label="The runner's own lines" lines={report.runner} />
            </>
          )}
        </>
      )}
      <div className="fl-row">
        {report && (
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => void copy(report)}>
            <I.Copy className="rz-icon" aria-hidden />Copy report
          </button>
        )}
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => void flow.openFolder(view.id, step.id).then((no) => no && fail(no))}>
          <I.FolderOpen className="rz-icon" aria-hidden />Open folder<span className="fl-sr">, {stepName(w, step)}</span>
        </button>
      </div>
      <p className="fl-hint">Your user folder, logins and anything that looks like a key are hidden. Other folders, web addresses and captions are not: look it over before you share it.</p>
    </PanelCard>
  )
}

export function RunPage({ id, onDraft }: { id: RunId; onDraft: SetDraft }): React.JSX.Element {
  const { load } = useRun(id)
  if (load.state !== 'ready') return <Loading load={load} what="this run" back />
  return <Run view={load.data} onDraft={onDraft} />
}

export function Run({ view, onDraft }: { view: RunView; onDraft: SetDraft }): React.JSX.Element {
  const { flow, fail, overview, answered } = useData()
  const [boxOpen, setBoxOpen] = useState(false)
  const [closing, setClosing] = useState(false)
  const [busy, setBusy] = useState(false)
  const w = view.workflow
  const offers = offersOf(w, view.state, view.alive, view.lost)
  const rented = rentedNow(view)
  const noneFound = foundNone(view, rented) !== null
  const asked = askedOf(view.money)
  const here = currentStep(view)
  const hereState = view.state.steps[here.id]
  const unsure = unsureStep(w, view.state)
  const now = Date.now()
  const badge = rented.phase === 'ending' && view.state.after === 'stopped' ? { tone: 'neutral' as const, label: 'Stopping', icon: 'stop' as const } : runBadge(view.shown, offers.start, offers.closeAnyway && !!unsure, view.lost ? undefined : rowMachine(rented))
  const done = w.steps.filter((s) => view.state.steps[s.id].state === 'done').length
  const finished = view.shown === 'done'
  // (its machine may still be left, or be ended just now: the result is there all the same)
  const allDone = !view.lost && nextStep(w, view.state) === null
  const row = overview.state === 'ready' ? overview.data.runs.find((r) => r.id === view.id) : undefined
  const frac = fracOf(hereState.progress)
  const stepsFrac = w.steps.length ? done / (w.steps.length + 1) : 0
  const ringKind = view.shown === 'failed' || view.shown === 'interrupted' || offers.closeAnyway ? 'failed' : finished ? 'finished' : view.shown === 'working' || view.shown === 'checking' ? 'running' : 'neutral'
  const ringBar = rented.phase === 'ending' ? 'busy' : allDone ? 1 : frac ?? (offers.closeAnyway || ringKind === 'failed' ? stepsFrac : finished ? 1 : 'busy')

  const send = async (r: FlowRequest): Promise<void> => {
    setBusy(true)
    const no = await flow.send(view.id, r)
    setBusy(false)
    if (no) fail(no)
  }
  const answerAt = offers.answer ? here : null

  const why = view.shown === 'failed' && !allDone && here.type === 'job' && hereState.attempt > 0 && (!offers.closeAnyway || !!hereState.error) &&
    // (the panel of the machine, or what can be done, already says why)
    !['no-offer', 'rental-unclear', 'rental-left', 'files-missing'].includes(hereState.error?.code ?? '') ? here : null

  // the words of the band
  const name = stepName(w, here, true)
  const n = w.steps.findIndex((s) => s.id === here.id) + 1
  let heading: string
  let text: string
  let bandSaysError = false
  const band = unsure ? null : rentedBand(view, rented, now)
  if (view.lost) {
    heading = 'This workflow cannot go on'
    text = view.money?.error ?? hereState.error?.message ?? 'Its files are damaged. Stop or Close ends what is still known of it.'
    bandSaysError = true
  } else if (band) {
    heading = band.heading
    text = band.text
    bandSaysError = band.error === true
  } else if (offers.closeAnyway && unsure?.unsure) {
    heading = 'Closing did not end everything'
    text = `You closed this run at ${clock(unsure.unsure.at)}. Step ${n}, ${name.toLowerCase()}, may still have programs running.`
  } else if (offers.closeAnyway) {
    heading = 'Closing did not end everything'
    text = view.money?.error ?? 'Something of this run may still be going on.'
  } else if (view.shown === 'working' || view.shown === 'checking') {
    heading = hereState.progress?.text ?? name
    const left = hereState.progress?.secondsLeft
    text = `Step ${n} of ${w.steps.length}${here.type === 'job' && here.where.place === 'vast' ? ', on vast.ai' : ''}${left ? `. About ${duration(left * 1000)} left in this step.` : '.'}`
  } else if (offers.answer) {
    heading = 'Waiting for you'
    text = `Step ${n}, ${name.toLowerCase()}, needs your answer before it goes on.`
  } else if (finished) {
    heading = 'All steps are done'
    text = 'The LoRA and its test are ready on the result page.'
  } else if (allDone && view.shown !== 'closed') {
    heading = 'All steps are done'
    // (a workflow of this PC has no machine, and one whose machine is gone needs nothing more of it)
    text = view.money?.error ?? (rented.phase === 'left' ? 'Its machine may still be there. Resume or Stop looks again.' : 'Resume finishes the workflow.')
  } else if (view.shown === 'interrupted') {
    heading = 'Not working right now'
    text = `Nothing was working on it. Resume it to carry on at step ${n}, ${name.toLowerCase()}.`
  } else if (offers.start) {
    heading = 'Not started yet'
    text = 'It was set up and approved, but it never began. Start it to begin.'
  } else if (view.shown === 'failed') {
    heading = `Step ${n} did not finish`
    const since = settledSince(view, here)
    text = since ? `${since.text}${offers.resume ? ' Resume goes on with this step.' : ''}` : hereState.error?.message ?? 'Read what happened below.'
    bandSaysError = !!hereState.error
  } else if (view.shown === 'paused') {
    heading = 'Paused'
    text = `Resume it to carry on at step ${n}, ${name.toLowerCase()}.`
  } else if (view.shown === 'stopped') {
    heading = 'Stopped'
    text = `It was stopped at step ${n}, ${name.toLowerCase()}.`
  } else {
    heading = 'Closed'
    text = 'This run is over. Its files stay in its folder.'
  }

  const pictures = (() => {
    const last = [...w.steps].reverse().find((s) => s.type === 'job' && view.results[s.id] && s.kind !== 'train' && s.kind !== 'lora-test')
    const found = view.results.collect?.done
    const kept = last ? view.results[last.id]?.done : undefined
    return { kept, found }
  })()
  const time = elapsedMs(view, now)
  const waited = waitedMs(view, now)
  const onVast = rentedTiles(view, rented)
  const tiles = [
    onVast?.first ? { icon: onVast.first.what === 'price' ? <I.Server className="rz-icon" aria-hidden /> : <I.Dumbbell className="rz-icon" aria-hidden />, tint: onVast.first.what === 'price' ? 'neutral' as const : 'orange' as const, label: onVast.first.label, value: onVast.first.value, sub: onVast.first.sub } :
    { icon: <I.Images className="rz-icon" aria-hidden />, tint: 'blue' as const, label: 'Pictures kept', value: pictures.kept !== undefined ? num(pictures.kept) : '–', sub: pictures.found !== undefined ? `of ${num(pictures.found)} found` : undefined },
    { icon: <I.Timer className="rz-icon" aria-hidden />, tint: 'violet' as const, label: 'Time so far', value: time !== null ? duration(time) : '–', sub: view.money && waited > 0 ? `${duration(waited)} waiting for you` : undefined },
    onVast ? { icon: <I.DollarSign className="rz-icon" aria-hidden />, tint: 'teal' as const, ...onVast.money } :
    { icon: <I.ListChecks className="rz-icon" aria-hidden />, tint: 'teal' as const, label: 'Steps done', value: `${done} of ${w.steps.length}` }
  ]

  const nodes = [
    ...w.steps.map((s, i) => {
      const st = view.state.steps[s.id]
      const look = stepLook(s)
      const state = st.unsure || st.state === 'failed' ? ('warn' as const) : st.state === 'done' ? ('done' as const) : s.id === here.id && !allDone ? ('now' as const) : ('wait' as const)
      return {
        id: s.id, name: `${i + 1} ${stepName(w, s)}`, value: stepValue(view, s, i), icon: stepIcon(look.icon), tint: look.tint, state,
        current: s.id === here.id && !allDone, onClick: () => document.getElementById(`step-${s.id}`)?.scrollIntoView({ block: 'center' })
      }
    }),
    { id: 'finish', name: `${w.steps.length + 1} Finish`, value: allDone ? 'Done' : restsRented(view) ? 'Not started' : 'Waiting', icon: stepIcon('flag'), tint: 'neutral' as const, state: allDone ? ('done' as const) : ('wait' as const), current: false, onClick: () => document.getElementById('step-finish')?.scrollIntoView({ block: 'center' }) }
  ]

  const line = view.lost ? null : machineLine(view, rented, now)
  // (a run at rest that rented: whether anything of it is left. Not where the line already says what is.)
  const left = view.money && !view.alive && (!line || (rented.phase === 'before' && view.money.rentals.length > 0)) && (view.lost || view.money.rentals.length > 0 || view.money.look || view.money.unread.length > 0) ? leftLine(view.money, now) : null
  const unread = view.money && rented.phase !== 'unread' ? unreadText(view.money) : null
  const known = view.lost ? leftMachines(view.money) : []
  const openVast = <a className="rz-btn rz-btn--secondary rz-btn--sm" href={VAST_INSTANCES} target="_blank" rel="noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open vast.ai</a>
  const openRentals = <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => void flow.openRentals().then((no) => no && fail(no))}><I.Server className="rz-icon" aria-hidden />Open Rentals</button>
  const again = async (): Promise<void> => {
    const r = await flow.draftFrom(view.id)
    if ('error' in r) fail(r.error)
    else onDraft(r.ok.workflow)
  }

  const saved = view.savedSoFar
  const log = view.log
  const [all, setAll] = useState(false)
  const shown = all ? log : log.slice(0, 12)

  return (
    <>
      <PageHead
        title={view.name}
        back={{ label: 'Back to Runs', onClick: () => go({ page: 'runs' }) }}
        badge={<Badge tone={badge.tone} dot={badge.dot} icon={badgeIcon(badge.icon)}>{badge.label}</Badge>}
        actions={
          <>
            {answerAt && <button type="button" className="rz-btn rz-btn--primary" onClick={() => go({ page: answerRoute(w, answerAt.id), id: view.id, step: answerAt.id })}><I.Eye className="rz-icon" aria-hidden />{answerAt.type === 'review' ? 'Review' : 'Look at the check'}</button>}
            {allDone && <button type="button" className={`rz-btn ${asked.length > 0 ? 'rz-btn--secondary' : 'rz-btn--primary'}`} onClick={() => go({ page: 'result', id: view.id })}><I.Trophy className="rz-icon" aria-hidden />See the result</button>}
            {offers.start && <button type="button" className="rz-btn rz-btn--primary" disabled={busy} onClick={() => void send({ request: 'start' })}><I.Play className="rz-icon" aria-hidden />Start</button>}
            {noneFound && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void again()}><I.SlidersHorizontal className="rz-icon" aria-hidden />Use these settings again</button>}
            {offers.resume && <button type="button" className={`rz-btn ${answerAt || allDone || asked.length > 0 ? 'rz-btn--secondary' : 'rz-btn--primary'}`} disabled={busy || answered(view)} onClick={() => void send({ request: 'resume' })}>{noneFound ? <I.Search className="rz-icon" aria-hidden /> : <I.Play className="rz-icon" aria-hidden />}{noneFound ? 'Look again' : 'Resume'}</button>}
            {offers.pause && <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void send({ request: 'pause' })}><I.Pause className="rz-icon" aria-hidden />Pause</button>}
            {offers.stop && <button type="button" className="rz-btn rz-btn--secondary" disabled={busy || offers.busy} onClick={() => void send({ request: 'stop' })}><I.Stop className="rz-icon" aria-hidden />Stop</button>}
            {offers.closeAnyway ? (
              <>
                <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => void send({ request: 'close' })}><I.RotateCcw className="rz-icon" aria-hidden />Close again</button>
                <button type="button" className="rz-btn rz-btn--secondary" aria-haspopup="dialog" onClick={() => setBoxOpen(true)}><I.OctagonX className="rz-icon" aria-hidden />Close anyway</button>
              </>
            ) : offers.close && !finished ? (
              <button type="button" className="rz-btn rz-btn--secondary" aria-haspopup="dialog" disabled={busy} onClick={() => setClosing(true)}><I.X className="rz-icon" aria-hidden />Close</button>
            ) : null}
          </>
        }
      />
      {offers.busy && (rented.phase !== 'ending' || view.state.wanted !== null) && <StatusLine tone="wait">{view.state.wanted === 'pause' ? 'Pausing: it carries on until the picture it is on is done. Training, the LoRA test and captioning on a rented machine run to the end of their step first.' : view.state.wanted === 'close' ? 'Closing: its programs are being ended.' : 'Stopping: its programs are being ended.'}</StatusLine>}
      <StepPath nodes={nodes} label="Steps of this run" run />
      <PanelCard>
        <RunBand ring={{ bar: ringBar, kind: ringKind, label: `${name}${row?.progress ? ` ${row.progress.text}` : ''}` }} heading={heading} text={text}>
          <Stats items={tiles} />
        </RunBand>
        {line && <StatusLine tone={line.tone} icon={line.icon} button={rented.phase === 'unread' || (rented.phase === 'left' && asked.length === 0) ? openRentals : rented.phase === 'unclear' && asked.length === 0 ? openVast : undefined}>{line.text}</StatusLine>}
        {known.map((x, i) => <StatusLine key={x.key} tone="warn" icon="server" button={i === 0 && !unread ? openRentals : undefined}>{x.title}. {x.detail}</StatusLine>)}
        {left && !known.length && <StatusLine tone={left.tone} button={left.rentals ? openRentals : undefined}>{left.text}</StatusLine>}
        {unread && <StatusLine tone="warn" button={left?.rentals && !known.length ? undefined : openRentals}>{unread}</StatusLine>}
        {view.money?.limitError && <StatusLine tone="warn">{view.money.limitError}</StatusLine>}
        {saved && (
          <StatusLine tone="ok" button={
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => void flow.openFolder(view.id, saved.step).then((no) => no && fail(no))}>
              <I.FolderOpen className="rz-icon" aria-hidden />Open folder<span className="fl-sr"> of the saved LoRA</span>
            </button>
          }>{savedText(saved.files)}</StatusLine>
        )}
        {offers.closeAnyway && unsure?.unsure && (
          <StatusLine tone="warn">
            {unsure.unsure.programs.length} program{unsure.unsure.programs.length === 1 ? '' : 's'} of step {n} may still be running. No other workflow can start until this run is closed.
          </StatusLine>
        )}
        {view.shown === 'failed' && !offers.closeAnyway && !why && !band && !bandSaysError && hereState.error && <StatusLine tone="warn">{hereState.error.message}</StatusLine>}
        {hereState.state === 'waiting-for-you' && here.type === 'job' && hereState.verdict && <StatusLine tone="warn">{hereState.verdict.reasons[0] ?? 'The check wants you to look at the dataset.'}</StatusLine>}
      </PanelCard>
      {noneFound && (
        <PanelCard title="What you can do" id="what-now">
          <dl className="fl-facts">
            <dt>Look again</dt>
            <dd>{rented.ask && rented.ask.lookHours > 0 ? `Looks for another ${hoursText(rented.ask.lookHours)}` : 'Looks once more'}, with the same price and the same limit.</dd>
            <dt>Use these settings again</dt>
            <dd>Opens a new workflow with these settings, so that you can approve a higher price or another GPU. It starts from the first step.</dd>
          </dl>
        </PanelCard>
      )}
      <Machines view={view} resume={offers.resume} primary={!answerAt} />
      {why && <WhyStopped view={view} step={why} error={bandSaysError ? null : hereState.error?.message ?? hereState.verdict?.reasons.join(' ') ?? null} />}
      <section className="rz-steps fl-steps" aria-label="Steps">
        {w.steps.map((s, i) => {
          const st = view.state.steps[s.id]
          const look = stepLook(s)
          const b = stepBadgeIn(view, s)
          const nowStep = s.id === here.id && !allDone
          const reviewDone = s.type === 'review' && st.state === 'done'
          const waiting = st.state === 'waiting-for-you' || (s.type === 'job' && st.state === 'failed' && st.verdict?.verdict === 'stop' && offers.answer && s.id === here.id)
          return (
            <div key={s.id} id={`step-${s.id}`} className={`rz-step${nowStep ? ' rz-step--now' : ''}`}>
              <TintTile tint={look.tint}>{stepIcon(look.icon)}</TintTile>
              <div>
                <div className="rz-row__name">{stepName(w, s)}</div>
                <div className="rz-row__meta">{stepMeta(view, s)}</div>
              </div>
              <div><Badge tone={b.tone} dot={b.dot} icon={badgeIcon(b.icon)}>{b.label}</Badge></div>
              <div className="rz-step__act">
                {s.type === 'job' && st.attempt > 0 && (
                  <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => void flow.openFolder(view.id, s.id).then((no) => no && fail(no))}>
                    <I.FolderOpen className="rz-icon" aria-hidden />Open folder<span className="fl-sr">, {stepName(w, s)}</span>
                  </button>
                )}
                {(reviewDone || (waiting && offers.answer)) && (
                  <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => go({ page: answerRoute(w, s.id), id: view.id, step: s.id })}>
                    <I.Eye className="rz-icon" aria-hidden />{reviewDone ? 'See them' : 'Answer'}<span className="fl-sr">, step {i + 1}</span>
                  </button>
                )}
              </div>
            </div>
          )
        })}
        <div className="rz-step" id="step-finish">
          <TintTile>{stepIcon('flag')}</TintTile>
          <div>
            <div className="rz-row__name">Finish</div>
            <div className="rz-row__meta">{view.money ? 'The LoRA, the test pictures, the scores and the cost' : 'The LoRA, the test pictures and the scores'}</div>
          </div>
          <div><Badge tone={allDone ? 'ok' : 'neutral'} icon={badgeIcon(allDone ? 'check' : 'clock')}>{allDone ? 'Done' : restsRented(view) ? 'Not started' : 'Waiting'}</Badge></div>
          <div className="rz-step__act">
            {allDone && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => go({ page: 'result', id: view.id })}><I.Trophy className="rz-icon" aria-hidden />See the result</button>}
          </div>
        </div>
      </section>
      <PanelCard title="What happened" id="what-happened">
        {log.length === 0 ? <p className="fl-hint">Nothing yet.</p> : (
          <ul className="fl-log">
            {shown.map((l, i) => (
              <li key={`${l.at}-${i}`} data-level={l.level}>
                <time dateTime={new Date(l.at).toISOString()}>{clock(l.at)}</time>
                <span>{l.level !== 'info' && <b className="fl-sr">{l.level === 'error' ? 'Error: ' : 'Warning: '}</b>}{l.text}</span>
              </li>
            ))}
          </ul>
        )}
        {log.length > shown.length && <div><button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setAll(true)}>Show all {log.length}</button></div>}
      </PanelCard>
      {closing && offers.close && !offers.closeAnyway && !finished && <CloseRun view={view} onClose={() => setClosing(false)} />}
      {boxOpen && offers.closeAnyway && <CloseAnyway view={view} onClose={() => setBoxOpen(false)} />}
    </>
  )
}
