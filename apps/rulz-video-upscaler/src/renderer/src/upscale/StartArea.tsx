// The foot of the right column. Before a render: what Start will do. During one: how far it is, and Stop. After one: how it ended.
import { useEffect, useState } from 'react'
import { Columns2, Play, X } from 'lucide-react'
import type { AppState, Job, OpenSource, Project } from '@shared/types'
import { bytesOf, countText, speedText, stem, tookText } from '../lib/format'
import { downloadNote, END_AFTER, endText, isActive, jobLeft, jobPlace, jobTitle, percent, sentence, startCheck, summary } from '../lib/jobtext'
import type { State, Store } from '../store'
import { Progress, Status } from '../ui/parts'

/** True once the app has been stopping for a while and nothing happened. */
function useTakesLong(s: State, job: Job): boolean {
  const asked = s.stopAsked?.job === job.id ? s.stopAsked.at : null
  const [late, setLate] = useState(false)
  useEffect(() => {
    if (asked === null) return setLate(false)
    const timer = setTimeout(() => setLate(true), Math.max(0, asked + END_AFTER * 1000 - Date.now()))
    return () => clearTimeout(timer)
  }, [asked])
  return late && asked !== null
}

export function RunningJob(props: { store: Store; s: State; job: Job; otherSource: boolean }): React.JSX.Element {
  const { store, s, job, otherSource } = props
  const late = useTakesLong(s, job)
  const stopping = job.state === 'stopping' || s.stopAsked?.job === job.id
  const d = job.download
  const place = jobPlace(job)
  const left = jobLeft(job)
  return (
    <div className="vu-job" role="group" aria-label="Running render">
      {otherSource && <p className="vu-hint vu-cut" title={job.sourceName}>{job.sourceName}</p>}
      <div className="vu-job__top">
        <h2 className="vu-job__title">{jobTitle(job)}</h2>
        <b className="vu-job__pct">{percent(job.progress)}%</b>
      </div>
      <Progress label="Progress of the render" share={job.state === 'starting' && job.progress === 0 ? null : job.progress} />
      <p className="vu-job__line"><span>{job.detail}</span></p>
      {d && (
        <div className="vu-job__download">
          <p className="vu-job__line"><span>Downloading</span><span>{speedText(d.speed)}</span></p>
          <Progress label="Progress of the download" share={d.total ? d.done / d.total : null} />
          <p className="vu-job__line"><span className="vu-cut" title={d.name}>{d.name}</span><span className="vu-job__size">{bytesOf(d.done, d.total)}</span></p>
        </div>
      )}
      {(place || left) && <p className="vu-job__line"><span>{place || sentence(left)}</span>{place && <span>{left}</span>}</p>}
      {job.kept > 0 && <p className="vu-job__line">{countText(job.kept, 'part')} kept from before</p>}
      {late ? (
        <>
          <p className="vu-hint">The engine does not answer yet. You can wait, or end it now. Finished parts are kept either way.</p>
          <button type="button" className="rz-btn rz-btn--danger vu-wide" onClick={() => void store.stop(true)}>End it now</button>
        </>
      ) : (
        <button type="button" className="rz-btn rz-btn--secondary vu-wide" disabled={stopping} onClick={() => void store.stop(false)}>{stopping ? 'Stopping' : 'Stop'}</button>
      )}
    </div>
  )
}

function EndedJob(props: { store: Store; job: Job; otherSource: boolean }): React.JSX.Element {
  const { store, job, otherSource } = props
  const close = <button type="button" className="rz-iconbtn rz-iconbtn--sm vu-job__close" aria-label="Close this message" title="Close" onClick={() => store.closeJob()}><X className="rz-icon" aria-hidden /></button>
  if (job.state === 'done') {
    const id = job.resultId
    return (
      <div className="vu-ended">
        <Status tone="ok" role="status">
          <span>{stem(job.sourceName)} is finished. It took {tookText(job.elapsed)}.</span>
          {job.note && <p className="vu-ended__note">{job.note}</p>}
        </Status>
        {close}
        {id && <button type="button" className="rz-btn rz-btn--secondary vu-wide" onClick={() => store.compare(id)}><Columns2 className="rz-icon" aria-hidden />Compare before and after</button>}
      </div>
    )
  }
  return (
    <div className="vu-ended">
      <Status tone={job.state === 'error' ? 'error' : 'warn'} role={job.state === 'error' ? 'alert' : 'status'}>
        <b>{jobTitle(job)}.</b> {otherSource && `This was ${job.sourceName}. `}{endText(job)}
        {job.state === 'error' && <button type="button" className="rz-status__go" onClick={() => store.showLog()}>Show the log</button>}
      </Status>
      {close}
    </div>
  )
}

export function StartArea(props: { store: Store; s: State; app: AppState; source: OpenSource; project: Project }): React.JSX.Element {
  const { store, s, app, source, project } = props
  const { job } = app
  const otherSource = job !== null && job.sourceStamp !== source.info.stamp
  if (job && isActive(job)) {
    return <div className="vu-panel__foot"><RunningJob store={store} s={s} job={job} otherSource={otherSource} /></div>
  }
  const check = startCheck(app, project)
  const note = check.ok ? downloadNote(app.engine, project.mode) : null
  return (
    <div className="vu-panel__foot">
      {job && s.closedJob !== job.id && !(otherSource && job.state === 'stopped') && <EndedJob store={store} job={job} otherSource={otherSource} />}
      <p className="vu-sum">{summary(source.info, project)}</p>
      {check.ok ? note && <p className="vu-hint">{note}</p> : (
        <Status tone="warn">
          {check.reason}
          {check.fix === 'engine' && <button type="button" className="rz-status__go" onClick={() => store.go('engine')}>Go to the Engine page</button>}
          {check.fix === 'box' && <button type="button" className="rz-status__go" onClick={(e) => store.pressAdd(e.detail === 0)}>Add a box</button>}
        </Status>
      )}
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg vu-wide" disabled={!check.ok || s.starting} title="Start (Ctrl+Enter)" onClick={() => void store.start()}>
        <Play className="rz-icon" aria-hidden />{s.starting ? 'Starting' : 'Start'}
      </button>
    </div>
  )
}
