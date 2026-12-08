import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { toast } from './toast'
import { LOG_KEEP, useRunLog } from './useRuns'

export const CONSOLE_MARK = '--- console.log ---'

export function LogView({ id, live, state }: { id: string; live: boolean; state: string }) {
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
    navigator.clipboard.writeText(text).then(() => toast('The log is copied.'), () => toast('The browser would not copy the log.', 'error'))
  }
  if (state === 'queued') return <div className="rp-empty rp-empty--page"><I.Clock className="rz-icon" aria-hidden /><span>The log appears when the run starts.</span></div>
  if (!log.loaded) return <div className="rp-empty rp-empty--page"><I.Info className="rz-icon" aria-hidden /><span>Loading the log.</span></div>
  if (log.error && !log.data) return <div className="rp-empty rp-empty--page"><I.Error className="rz-icon" aria-hidden /><span>The log could not be read: {log.error}</span></div>
  const none = !lines.length && !tail.length
  return (
    <div className="lg">
      <div className="lg-bar">
        <span className="rz-muted rp-small">{live ? `Following train.log, the last ${LOG_KEEP} lines.` : `The last ${LOG_KEEP} lines of train.log.`}</span>
        <span className="grow" />
        <button type="button" className="rz-chip" aria-pressed={follow} title="Keep the newest line in view; scrolling up stops it" onClick={() => setFollow(!follow)}>Follow the end</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={none} onClick={copy}><I.Copy className="rz-icon" aria-hidden />Copy</button>
        {log.data?.url
          ? <a className="rz-btn rz-btn--secondary rz-btn--sm" href={log.data.url} download><I.Download className="rz-icon" aria-hidden />Download train.log</a>
          : <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled title="This run has no train.log here"><I.Download className="rz-icon" aria-hidden />Download train.log</button>}
      </div>
      {none ? (
        <div className="rp-empty"><I.Info className="rz-icon" aria-hidden /><span>{live ? 'The log fills as the run writes it.' : 'This run has no train.log here. Its folder may be gone.'}</span></div>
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
