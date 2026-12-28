// One upload to or download from Google Drive: its progress, Cancel, and what went wrong. It asks for itself every
// second while the job runs, and says once when a job that it saw running has ended.
import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, getJson, sendJson } from './api'
import { errorText } from './gpusModel'
import { wholePercent } from './format'
import { DRIVE_JOBS, type DriveJob } from './driveLibraryModel'
import './driveLibrary.css'

export const JOB_EVERY = 1000
export const JOB_GONE = 'This job is gone: the app may have been restarted. Look at the list, then try again.'

export function DriveJobLine({ job, onEnd, onHide }: { job: DriveJob; onEnd: (job: DriveJob) => void; onHide?: () => void }) {
  const [now, setNow] = useState(job)
  const [again, setAgain] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const running = now.state === 'running'
  const sawRunning = useRef(job.state === 'running')
  const stopping = useRef(false)
  const end = useRef(onEnd)
  end.current = onEnd

  useEffect(() => {
    if (!running) return
    let dead = false
    const t = setTimeout(() => {
      getJson<{ job: DriveJob }>(`${DRIVE_JOBS}/${encodeURIComponent(now.id)}`)
        .then((r) => { if (!dead) setNow((was) => (was.state === 'running' ? r.job : was)) })
        .catch((e: unknown) => {
          if (dead) return
          if (e instanceof ApiError && e.status === 404) setNow((was) => ({ ...was, state: 'failed', error: JOB_GONE }))
          else setAgain((n) => n + 1) // no answer this time: asked again
        })
    }, JOB_EVERY)
    return () => { dead = true; clearTimeout(t) }
  }, [now, again, running])

  useEffect(() => {
    if (running || !sawRunning.current) return
    sawRunning.current = false
    end.current(now)
  }, [now, running])

  const cancel = async () => {
    if (stopping.current) return
    stopping.current = true
    setBusy(true)
    setError('')
    try {
      const r = await sendJson<{ job: DriveJob }>('POST', `${DRIVE_JOBS}/${encodeURIComponent(now.id)}/cancel`, {})
      setNow((was) => (was.state === 'running' ? r.job : was)) // it may have ended while this answer was on its way
    } catch (e) {
      setError(errorText(e))
    }
    stopping.current = false
    setBusy(false)
  }

  const what = `${now.kind === 'upload' ? 'Upload' : 'Download'} of ${now.name}`
  const pct = wholePercent(now.progress)
  return (
    <div className={`drl-job${now.state === 'failed' ? ' drl-job--failed' : ''}`} role="group" aria-label={what}>
      <div className="drl-job__line">
        {running ? <I.Clock className="rz-icon" aria-hidden /> : now.state === 'done' ? <I.Check className="rz-icon" aria-hidden /> : now.state === 'failed' ? <I.Error className="rz-icon" aria-hidden /> : <I.Stop className="rz-icon" aria-hidden />}
        <span className="drl-job__text" role="status">
          {running ? `${now.text} ${pct}%` : now.state === 'done' ? `${what} is done.` : now.state === 'cancelled' ? `${what} was cancelled.` : `${what} failed.`}
        </span>
        {running && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" aria-label={`Cancel the ${now.kind} of ${now.name}`} disabled={busy} onClick={() => void cancel()}>Cancel</button>}
        {!running && onHide && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Hide: ${what}`} title={`Hide: ${what}`} onClick={onHide}><I.X className="rz-icon" aria-hidden /></button>}
      </div>
      {running && (
        <div className="rz-progress" role="progressbar" aria-label={what} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
          <div className="rz-progress__fill" style={{ width: `${pct}%` }} />
        </div>
      )}
      {now.state === 'failed' && now.error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{now.error}</p>}
      {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
    </div>
  )
}
