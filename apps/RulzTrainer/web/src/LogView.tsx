import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { toast } from './toast'
import { LOG_KEEP, useRunLog } from './useRuns'
import { connectionLine, saladRun, worded } from './remoteModel'
import type { RemoteBlock } from './runTypes'

export const CONSOLE_MARK = '--- console.log ---'

/** The older way to copy: select the text in a field nobody sees. False when the browser refuses. */
function copyBySelection(text: string): boolean {
  const from = document.activeElement
  const field = document.createElement('textarea')
  field.value = text
  field.readOnly = true
  field.style.position = 'fixed'
  field.style.opacity = '0'
  document.body.appendChild(field)
  try {
    field.select()
    return document.execCommand('copy')
  } catch {
    return false
  } finally {
    field.remove()
    if (from instanceof HTMLElement) from.focus({ preventScroll: true })
  }
}

export function LogView({ id, live, state, remote }: { id: string; live: boolean; state: string; remote?: RemoteBlock | null }) {
  const log = useRunLog(id, state !== 'queued', live)
  const box = useRef<HTMLPreElement>(null)
  const [follow, setFollow] = useState(true)
  const lines = log.lines
  const tail = log.data?.console ?? []
  useEffect(() => {
    const el = box.current
    if (el && follow) el.scrollTop = el.scrollHeight
  }, [lines, tail.length, follow])
  const copy = () => {
    const text = [...lines, ...(tail.length ? [CONSOLE_MARK, ...tail] : [])].join('\n')
    const done = (ok: boolean) => ok ? toast('The log is copied.') : toast('The browser would not copy the log.', 'error')
    // plain http from another device has no navigator.clipboard
    if (!navigator.clipboard) return done(copyBySelection(text))
    navigator.clipboard.writeText(text).then(() => done(true), () => done(false))
  }
  if (state === 'queued') return <div className="rp-empty rp-empty--page"><I.Clock className="rz-icon" aria-hidden /><span>The log appears when the run starts.</span></div>
  if (!log.loaded) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>Loading the log.</span></div>
  if (log.error && !log.data && !lines.length && !tail.length) return <div className="rp-empty rp-empty--page"><I.Error className="rz-icon" aria-hidden /><span>The log could not be read: {log.error}</span></div>
  const none = !lines.length && !tail.length
  const logError = log.data?.remote?.log_error || null
  const readError = log.error && !log.data ? log.error : null
  // a run on an instance: the log is the relay's copy, so say how fresh it is, or why there is none
  const from = log.data?.remote ?? (remote ? { connection: remote.connection, stale_since: remote.stale_since, note: remote.note } : null)
  const salad = saladRun(id)
  const fromText = worded(from ? (none ? from.note || (from.connection === 'live' ? 'The log fills as the instance writes it.' : `No log copy yet. ${connectionLine(from, Date.now() / 1000)}.`) : from.connection === 'live' ? '' : connectionLine(from, Date.now() / 1000)) : '', salad)
  return (
    <div className="lg">
      <div className="lg-bar">
        <span className="rz-muted rp-small">{live ? `Following train.log, the last ${LOG_KEEP} lines.` : `The last ${LOG_KEEP} lines of train.log.`}{from && fromText && !none ? ` ${fromText}` : ''}</span>
        <span className="grow" />
        <button type="button" className="rz-chip" aria-pressed={follow} title="Keep the newest line in view; scrolling up stops it" onClick={() => setFollow(!follow)}>Follow the end</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={none} onClick={copy}><I.Copy className="rz-icon" aria-hidden />Copy</button>
        {log.data?.url
          ? <a className="rz-btn rz-btn--secondary rz-btn--sm" href={log.data.url} download><I.Download className="rz-icon" aria-hidden />Download train.log</a>
          : <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled title="This run has no train.log here"><I.Download className="rz-icon" aria-hidden />Download train.log</button>}
      </div>
      {readError && <p className="rp-note rp-note--warn" role="alert" data-testid="log-read-error"><I.Warn className="rz-icon" aria-hidden />The log could not be read: {readError}. Lines that came live are shown.</p>}
      {logError && <p className="rp-note rp-note--warn" role="alert" data-testid="log-error"><I.Warn className="rz-icon" aria-hidden />The log could not be read from the {salad ? 'machine' : 'instance'}: {logError}</p>}
      {none && logError ? null : none ? (
        <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{from ? fromText : live ? 'The log fills as the run writes it.' : 'This run has no train.log here. Its folder may be gone.'}</span></div>
      ) : (
        <pre
          ref={box}
          className="lg-text"
          tabIndex={0}
          aria-label="train.log"
          onScroll={(e) => {
            const el = e.currentTarget
            const atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < 8
            if (atEnd !== follow) setFollow(atEnd)
          }}
        >{[...lines, ...(tail.length ? [CONSOLE_MARK, ...tail] : [])].join('\n')}</pre>
      )}
    </div>
  )
}
