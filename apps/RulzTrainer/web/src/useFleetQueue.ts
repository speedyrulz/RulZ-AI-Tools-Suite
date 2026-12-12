// The Fleet queue as the Runs page keeps it: read when shown, again every few seconds and after each action.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'
import { fleetCalls, type FleetQueue } from './fleetQueueModel'

export const QUEUE_POLL_MS = 5000

export interface FleetQueueState {
  data: FleetQueue | null
  error: string | null
  loaded: boolean
  /** There is a Fleet here (a vast.ai instance, or a PC whose Fleet cannot be read, answers no). */
  available: boolean
}

export function useFleetQueue(enabled: boolean): FleetQueueState & { reload: () => void; apply: (q: FleetQueue) => void } {
  const [st, setSt] = useState<FleetQueueState>({ data: null, error: null, loaded: false, available: true })
  const seq = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    fleetCalls.queue().then(
      (d) => {
        if (n === seq.current) setSt({ data: d, error: null, loaded: true, available: true })
      },
      (e: unknown) => {
        if (n !== seq.current) return
        const gone = e instanceof ApiError && (e.status === 404 || e.status === 503)
        setSt((s) => ({ ...s, error: gone ? null : e instanceof Error ? e.message : 'The request failed', loaded: true, available: !gone }))
      }
    )
  }, [])
  const apply = useCallback((q: FleetQueue) => {
    seq.current += 1 // a GET still in flight is older than this answer
    setSt({ data: q, error: null, loaded: true, available: true })
  }, [])
  useEffect(() => {
    if (!enabled) return
    load()
    const t = setInterval(() => {
      if (typeof document === 'undefined' || !document.hidden) load()
    }, QUEUE_POLL_MS)
    return () => clearInterval(t)
  }, [enabled, load])
  return { ...st, reload: load, apply }
}
