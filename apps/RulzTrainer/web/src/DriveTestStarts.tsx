// The starts of the Test LoRAs panel that fetch from Google Drive first: progress, Cancel, and how each ended
// (driveTestStore.ts follows them).
import * as I from './icons'
import { navigate } from './nav'
import { cancelDriveStart, dismissDriveStart, FollowedStart, startRunning } from './driveTestStore'
import { bytesText, DriveStartJob, testHref, whereLabel } from './testsModel'

function title(j: DriveStartJob): string {
  if (j.cancelling) return 'Cancelling the start'
  switch (j.state) {
    case 'fetching': return `The instance is fetching ${j.files === 1 ? 'a LoRA' : 'the LoRAs'} from Google Drive`
    case 'starting': return 'Starting the test'
    case 'started': return 'The test has started'
    case 'unknown': return 'The test may have started'
    case 'failed': return 'The test was not started'
    default: return 'Cancelled'
  }
}

/** Why Cancel is off ('' when it can be pressed). */
function cancelWhy(j: DriveStartJob): string {
  if (j.can_cancel) return ''
  if (j.cancelling) return 'It is being cancelled.'
  return 'The test is being sent to the instance: it cannot be cancelled any more.'
}

function StartCard({ s, search, onGo }: { s: FollowedStart; search: string; onGo: () => void }) {
  const j = s.job
  const running = startRunning(j) && !s.gone
  const pct = j.frac != null ? Math.floor(Math.max(0, Math.min(1, j.frac)) * 100) : null
  const why = cancelWhy(j)
  const head = s.gone ? 'This start is not known any more' : title(j)
  const href = j.url && j.test_id ? testHref(j.instance, j.test_id, search) : null
  return (
    <div className="tl-group" data-start={j.state}>
      <div className="tl-group__h">
        <b title={head}>{head}</b>
      </div>
      <span className="rz-faint rp-small">{whereLabel(j.instance)}{j.name ? ` · ${j.name}` : ''}</span>
      {running && j.state === 'fetching' && (
        <div className="tl-dl" role="status">
          <div className="rz-progress" role="progressbar" aria-label="Google Drive download progress" aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
            <div className={`rz-progress__fill${pct == null ? ' rz-progress__fill--busy' : ''}`} style={{ width: `${pct ?? 100}%` }} />
          </div>
          <span className="rz-faint rp-small rz-tnum">{bytesText(j.bytes)} of {bytesText(j.size)} · file {j.file_number} of {j.files}: {j.file}</span>
        </div>
      )}
      {running && j.note && <p className="tr-warn" role="status">{j.note}</p>}
      {j.state === 'failed' && <p className="cp-err" role="alert">{j.error ?? 'The test could not be started.'}</p>}
      {j.state === 'cancelled' && <p className="bc-note" role="status">Cancelled: the test was not started.</p>}
      {(j.state === 'unknown' || j.state === 'started') && j.message && <p className="bc-note" role="alert">{j.message}</p>}
      {s.problem && <p className="cp-err" role="alert">{s.problem}</p>}
      {href && <p className="bc-note"><a href={href} onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); navigate(href); onGo() } }}>Look at the test</a></p>}
      {running && why && <p className="tl-reason">{why}</p>}
      {running
        ? <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!j.can_cancel || s.cancelBusy} title={why || undefined} onClick={() => { void cancelDriveStart(j.id) }}><I.X className="rz-icon" aria-hidden />Cancel</button>
        : <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => dismissDriveStart(j.id)}>Dismiss</button>}
    </div>
  )
}

export function DriveStartCards({ starts, search, onGo }: { starts: FollowedStart[]; search: string; onGo: () => void }) {
  return <>{starts.map((s) => <StartCard key={s.job.id} s={s} search={search} onGo={onGo} />)}</>
}
