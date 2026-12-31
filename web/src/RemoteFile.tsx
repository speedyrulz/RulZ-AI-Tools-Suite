// Pictures and LoRA files of a run on a vast.ai instance. The relay answers 202 "pending" while it fetches a file from
// the instance (docs/new-ui-contract-p6-relay.md): these ask again after Retry-After, show the wait, and show a 503 failure
// with a Try again button. A file on this PC (or a local run's url) is drawn as it always was.
import { useCallback, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { awaitFile, isFleetFileUrl, pendingText, saladRun, worded, type FileOutcome, type PendingInfo } from './remoteModel'
import { toast } from './toast'

type Phase = { s: 'asking'; info: PendingInfo | null } | { s: 'ready' } | { s: 'bad'; text: string; retry: boolean }

function phaseOf(o: FileOutcome): Phase {
  if (o.state === 'ready') return { s: 'ready' }
  if (o.state === 'failed') return { s: 'bad', text: o.message, retry: true }
  if (o.state === 'refused') return { s: 'bad', text: o.message, retry: false }
  if (o.state === 'timeout') return { s: 'bad', text: 'The instance has not sent this file yet.', retry: true }
  return { s: 'asking', info: null }
}

/** Ask for a fleet file until it is kept here. `go` asks again (Try again). */
export function useRemoteFile(url: string, enabled = true): { phase: Phase; go: () => void } {
  const [phase, setPhase] = useState<Phase>({ s: enabled ? 'asking' : 'ready', info: null } as Phase)
  const [n, setN] = useState(0)
  useEffect(() => {
    if (!enabled) {
      setPhase({ s: 'ready' })
      return
    }
    const ctl = new AbortController()
    setPhase({ s: 'asking', info: null })
    awaitFile(url, { signal: ctl.signal, onPending: (info) => { if (!ctl.signal.aborted) setPhase({ s: 'asking', info }) } }).then((o) => {
      if (!ctl.signal.aborted) setPhase(phaseOf(o))
    })
    return () => ctl.abort()
  }, [url, enabled, n])
  return { phase, go: useCallback(() => setN((v) => v + 1), []) }
}

/** Shows `children` once a fleet file is kept here (waiting, or the error with Try again, before); a local url shows them at once. */
export function RemoteWait({ url, children }: { url: string; children: React.ReactNode }) {
  const remote = isFleetFileUrl(url)
  const { phase, go } = useRemoteFile(url, remote)
  if (!remote || phase.s === 'ready') return <>{children}</>
  if (phase.s === 'bad') {
    return (
      <span className="rf-wait rf-wait--bad" role="alert">
        <I.Error className="rz-icon" aria-hidden /><span>{worded(phase.text, saladRun(url))}</span>
        {phase.retry && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={go}>Try again</button>}
      </span>
    )
  }
  return <span className="rf-wait" role="status" aria-label="Fetching the file"><I.Download className="rz-icon" aria-hidden /><span>{worded(pendingText(phase.info), saladRun(url))}</span></span>
}

/** An <img> for a run's picture. */
export function RemoteImg({ url, alt = '', className }: { url: string; alt?: string; className?: string }) {
  const remote = isFleetFileUrl(url)
  const { phase, go } = useRemoteFile(url, remote)
  if (!remote || phase.s === 'ready') return <img src={url} alt={alt} loading="lazy" className={className} />
  if (phase.s === 'bad') {
    return (
      <span className="rf-wait rf-wait--bad" role="alert">
        <I.Error className="rz-icon" aria-hidden /><span>{worded(phase.text, saladRun(url))}</span>
        {phase.retry && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={go}>Try again</button>}
      </span>
    )
  }
  return (
    <span className="rf-wait" role="status" aria-label="Fetching the picture">
      <I.Download className="rz-icon" aria-hidden /><span>{worded(pendingText(phase.info), saladRun(url))}</span>
    </span>
  )
}

/** A download button for a LoRA of a run on an instance: the file is fetched into this PC first, then the browser saves it. */
export function RemoteDownload({ url, name, label = 'Download', small = true }: { url: string; name: string; label?: string; small?: boolean }) {
  const [info, setInfo] = useState<PendingInfo | null>(null)
  const [busy, setBusy] = useState(false)
  const ctl = useRef<AbortController | null>(null)
  useEffect(() => () => ctl.current?.abort(), [])
  const press = async () => {
    ctl.current?.abort()
    const c = (ctl.current = new AbortController())
    setBusy(true)
    setInfo(null)
    const o = await awaitFile(url, { signal: c.signal, onPending: (i) => { if (!c.signal.aborted) setInfo(i) } })
    if (c.signal.aborted) return
    setBusy(false)
    if (o.state === 'ready') {
      const a = document.createElement('a')
      a.href = url
      a.download = name
      document.body.appendChild(a)
      a.click()
      a.remove()
    } else if (o.state === 'failed' || o.state === 'refused') toast(worded(o.message, saladRun(url)), 'error')
    else if (o.state === 'timeout') toast(worded('The instance has not sent this file yet. Try again in a moment.', saladRun(url)), 'error')
  }
  return (
    <span className="rf-dl">
      <button type="button" className={`rz-btn rz-btn--secondary${small ? ' rz-btn--sm' : ''}`} disabled={busy} onClick={press}>
        <I.Download className="rz-icon" aria-hidden />{busy ? 'Fetching' : label}
      </button>
      {busy && <span className="rz-faint rf-dl__t" role="status">{worded(pendingText(info), saladRun(url))}</span>}
    </span>
  )
}
