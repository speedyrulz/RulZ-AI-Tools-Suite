// The sends list, polled every 2 s while a send is active and the page is shown (there is no live topic for sends).
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'
import { pollDelay, POLL_RETRY_MS, sendCalls, type Send, type SendsAnswer } from './sendModel'

export interface SendsState {
  data: SendsAnswer | null
  error: string | null
  loaded: boolean
  available: boolean
}

/** `active`: only the sends not ended (GET /sends?active=1). Polling restarts with `reload()` and when the page is shown again. */
export function useSends(enabled = true, active = true): SendsState & { reload: () => void; put: (s: Send) => void } {
  const [st, setSt] = useState<SendsState>({ data: null, error: null, loaded: false, available: true })
  const seq = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const loadRef = useRef<() => void>(() => undefined)
  /** The sends of the last answer: a read that fails goes on asking while one of them was active. */
  const last = useRef<Send[] | null>(null)
  const load = useCallback(() => {
    const n = ++seq.current
    if (timer.current) clearTimeout(timer.current)
    sendCalls.list(active).then(
      (d) => {
        if (n !== seq.current) return
        setSt({ data: d, error: null, loaded: true, available: d.available !== false })
        last.current = d.sends
        const wait = pollDelay(d.sends, typeof document !== 'undefined' && document.hidden)
        if (wait != null) timer.current = setTimeout(() => loadRef.current(), wait)
      },
      (e: unknown) => {
        if (n !== seq.current) return
        const gone = e instanceof ApiError && (e.status === 404 || e.status === 503)
        setSt((s) => ({ ...s, error: gone ? null : e instanceof Error ? e.message : 'The request failed', loaded: true, available: !gone }))
        if (!gone && pollDelay(last.current, typeof document !== 'undefined' && document.hidden) != null) timer.current = setTimeout(() => loadRef.current(), POLL_RETRY_MS)
      }
    )
  }, [active])
  loadRef.current = load
  useEffect(() => {
    if (!enabled) return
    load()
    const vis = () => { if (!document.hidden) load() }
    document.addEventListener('visibilitychange', vis)
    return () => {
      seq.current += 1
      if (timer.current) clearTimeout(timer.current)
      document.removeEventListener('visibilitychange', vis)
    }
  }, [enabled, load])
  const put = useCallback((s: Send) => {
    setSt((cur) => (cur.data ? { ...cur, data: { ...cur.data, sends: cur.data.sends.map((x) => (x.id === s.id ? s : x)) } } : cur))
    loadRef.current()
  }, [])
  return { ...st, reload: load, put }
}
