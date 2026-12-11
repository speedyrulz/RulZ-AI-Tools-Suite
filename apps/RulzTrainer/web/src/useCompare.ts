// The data of the Compare page: each run's own /status and /pictures answers (the same routes the run page reads), kept
// current every 15 seconds for runs that are still running while the page is visible (there is no multi-run live socket
// in release 4a), and the common-scale series.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, runPath } from './api'
import type { Pictures, StatusAnswer } from './runTypes'

export const REFRESH_MS = 15000

export interface RunSlice {
  answer: StatusAnswer | null
  pictures: Pictures | null
  error: string | null
  /** The status route said 404: the run is not there (any other failure may pass, and is tried again). */
  notFound: boolean
  loaded: boolean
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** Does this run's slice still need reading again on the next tick? A run that runs, one never read, and one whose last read failed (except a real 404). */
export function stillChanging(s: RunSlice | undefined): boolean {
  if (!s || !s.loaded) return true
  if (s.notFound) return false
  if (s.error && !s.answer) return true
  return s.answer?.state === 'running'
}

/** The slices kept after the ids change: a run taken off the page loses its slice, so adding it again reads it afresh. */
export function keepSlices<T>(cur: Record<string, T>, ids: string[]): Record<string, T> {
  const keep = new Set(ids)
  const out: Record<string, T> = {}
  for (const [k, v] of Object.entries(cur)) if (keep.has(k)) out[k] = v
  return Object.keys(out).length === Object.keys(cur).length ? cur : out
}

export function useCompareRuns(ids: string[]): Record<string, RunSlice> {
  const [slices, setSlices] = useState<Record<string, RunSlice>>({})
  const seq = useRef<Record<string, number>>({})
  const now = useRef(slices)
  now.current = slices
  const live = useRef(ids)
  live.current = ids
  const key = ids.join('\n')

  const load = useCallback((id: string) => {
    const n = (seq.current[id] = (seq.current[id] ?? 0) + 1)
    const stale = () => seq.current[id] !== n
    Promise.allSettled([getJson<StatusAnswer>(runPath(id, '/status')), getJson<Pictures>(runPath(id, '/pictures'))]).then(([st, pics]) => {
      if (stale()) return
      setSlices((cur) => {
        if (!live.current.includes(id)) return cur
        const old = cur[id]
        return {
          ...cur,
          [id]: {
            answer: st.status === 'fulfilled' ? st.value : old?.answer ?? null,
            pictures: pics.status === 'fulfilled' ? pics.value : old?.pictures ?? null,
            error: st.status === 'rejected' ? msg(st.reason) : null,
            notFound: st.status === 'rejected' && st.reason instanceof ApiError && st.reason.status === 404,
            loaded: true
          }
        }
      })
    })
  }, [])

  useEffect(() => {
    // a run taken off the page: its slice goes, and an answer still on its way is dropped
    for (const id of Object.keys(now.current)) if (!ids.includes(id)) seq.current[id] = (seq.current[id] ?? 0) + 1
    setSlices((cur) => keepSlices(cur, ids))
    ids.forEach((id) => {
      if (!now.current[id]) load(id)
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, load])

  useEffect(() => {
    const again = () => {
      if (document.visibilityState === 'hidden') return
      ids.forEach((id) => {
        if (stillChanging(now.current[id])) load(id)
      })
    }
    const timer = setInterval(again, REFRESH_MS)
    document.addEventListener('visibilitychange', again)
    return () => {
      clearInterval(timer)
      document.removeEventListener('visibilitychange', again)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, load])

  return slices
}

export interface ScaleAnswer {
  scale: Record<string, number>
  runs: Record<string, { probes: { combined?: [number, number][] } }>
  own: { id: string; label: string }[]
  unknown: string[]
}

/** What changes when a run's answer brings something new (its step or state): the scale is read again then. */
export function liveSignature(slices: Record<string, RunSlice>, ids: string[]): string {
  return ids.map((id) => {
    const a = slices[id]?.answer
    return `${id}:${a?.state ?? ''}:${a?.status?.step ?? a?.record?.step ?? ''}:${a?.status?.probes?.length ?? ''}`
  }).join('|')
}

/** The likeness of the runs on one common scale, read when the switch is on, when the runs change, and again whenever a run's answer changes (`sig`, so a live run's rescored line keeps up). The last answer stays on screen while the next is read. */
export function useScale(ids: string[], on: boolean, sig = ''): { data: ScaleAnswer | null; error: string | null; loading: boolean } {
  const [st, setSt] = useState<{ key: string; data: ScaleAnswer | null; error: string | null }>({ key: '', data: null, error: null })
  const key = ids.join(',')
  useEffect(() => {
    if (!on || !ids.length) return
    let dead = false
    getJson<ScaleAnswer>(`/api/v1/compare/scale?runs=${ids.map(encodeURIComponent).join(',')}`)
      .then((d) => { if (!dead) setSt({ key, data: d, error: null }) })
      .catch((e: unknown) => { if (!dead) setSt((o) => ({ key, data: o.key === key ? o.data : null, error: msg(e) })) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [on, key, sig])
  const mine = on && st.key === key
  return { data: mine ? st.data : null, error: mine ? st.error : null, loading: on && ids.length > 0 && !mine }
}
