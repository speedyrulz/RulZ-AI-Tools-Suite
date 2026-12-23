// The Fleet queue as the Runs page keeps it: read when shown, again every few seconds and after each action.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'
import { fleetCalls, type FleetQueue } from './fleetQueueModel'
import { KeptCache } from './kept'

/** The last Fleet queue read: the Runs page drawn again (back from another tab) shows it at once, then reads it again. */
const queueKeep = new KeptCache<FleetQueue>()
/** Tests: forget the kept queue. */
export function forgetFleetQueue(): void {
  queueKeep.clear()
}

export const QUEUE_POLL_MS = 5000
/** While there is no Fleet here (it answered 404 or 503) it is asked this seldom: it may come up, but not within a few seconds. */
export const QUEUE_GONE_POLL_MS = 30_000

export interface FleetQueueState {
  data: FleetQueue | null
  error: string | null
  loaded: boolean
  /** There is a Fleet here (a vast.ai instance, or a PC whose Fleet cannot be read, answers no). */
  available: boolean
}

export function useFleetQueue(enabled: boolean): FleetQueueState & { reload: () => void; apply: (q: FleetQueue) => void } {
  const [st, setSt] = useState<FleetQueueState>(() => {
    const k = enabled ? queueKeep.get('q') : undefined
    return { data: k ?? null, error: null, loaded: k != null, available: true }
  })
  const seq = useRef(0)
  /** The state as last drawn: an answer equal to it sets nothing (a setState with an equal value still draws the part once). */
  const held = useRef(st)
  held.current = st
  /** Poll beats since the last read. */
  const beats = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    beats.current = 0
    const g = queueKeep.begin('q')
    fleetCalls.queue().then(
      (d) => {
        queueKeep.put('q', g, d)
        if (n !== seq.current) return
        const s = held.current
        if (s.available && s.loaded && s.error == null && s.data != null && JSON.stringify(s.data) === JSON.stringify(d)) return
        setSt({ data: d, error: null, loaded: true, available: true })
      },
      (e: unknown) => {
        const gone = e instanceof ApiError && (e.status === 404 || e.status === 503)
        if (gone) queueKeep.dropIf('q', g)
        if (n !== seq.current) return
        const error = gone ? null : e instanceof Error ? e.message : 'The request failed'
        const s = held.current
        if (s.error === error && s.loaded && s.available === !gone) return
        setSt((o) => ({ ...o, error, loaded: true, available: !gone }))
      }
    )
  }, [])
  const apply = useCallback((q: FleetQueue) => {
    seq.current += 1 // a GET still in flight is older than this answer
    queueKeep.set('q', q)
    setSt({ data: q, error: null, loaded: true, available: true })
  }, [])
  useEffect(() => {
    if (!enabled) return
    load()
    const t = setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return
      beats.current += 1
      if (!held.current.available && beats.current < QUEUE_GONE_POLL_MS / QUEUE_POLL_MS) return
      load()
    }, QUEUE_POLL_MS)
    return () => clearInterval(t)
  }, [enabled, load])
  return { ...st, reload: load, apply }
}
