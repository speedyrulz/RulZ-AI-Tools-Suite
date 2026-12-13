// The data of the Compare page: each run's own /status and /pictures answers (the same routes the run page reads), kept
// current every 15 seconds for runs that are still running while the page is visible (there is no multi-run live socket
// in release 4a), and the common-scale series.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, runPath } from './api'
import type { RaceConfigs } from './compareModel'
import { hasClarity } from './clarityModel'
import type { ClarityCompare, Pictures, StatusAnswer } from './runTypes'
import { KeptCache } from './kept'

export const REFRESH_MS = 15000

export interface RunSlice {
  answer: StatusAnswer | null
  pictures: Pictures | null
  error: string | null
  /** The status route said 404: the run is not there (any other failure may pass, and is tried again). */
  notFound: boolean
  /** A route answered 409 `race_config` (not for a race configuration yet): the server's own words. */
  refused?: string | null
  loaded: boolean
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** The server's words when a route answered 409 `race_config` (a tool that does not take a race configuration yet), else null. */
export function raceRefusal(e: unknown): string | null {
  return e instanceof ApiError && e.status === 409 && e.code === 'race_config' ? e.message : null
}

/** Does this run's slice still need reading again on the next tick? A run that runs, one never read, and one whose last read failed (except a real 404). */
export function stillChanging(s: RunSlice | undefined): boolean {
  if (!s || !s.loaded) return true
  if (s.notFound || s.refused) return false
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

/** The last answer of each run Compare read, by run id: back on the page (from another tab) the columns are drawn at once and read again. */
const sliceKeep = new KeptCache<RunSlice>()
const raceKeep = new KeptCache<RaceSlice>()
const scaleKeep = new KeptCache<ScaleAnswer>()

/** Tests: forget what Compare keeps for its next visit. */
export function forgetCompareKeep(): void {
  sliceKeep.clear()
  raceKeep.clear()
  scaleKeep.clear()
}

function seedFrom<T>(cache: KeptCache<T>, ids: string[]): Record<string, T> {
  const out: Record<string, T> = {}
  for (const id of ids) {
    const k = cache.get(id)
    if (k !== undefined) out[id] = k
  }
  return out
}

const loaders = new Set<(id: string) => void>()

/** Read one compared run's answers again now (after Measure clarity wrote its numbers). */
export function reloadCompareRun(id: string): void {
  loaders.forEach((l) => l(id))
}

export function useCompareRuns(ids: string[]): Record<string, RunSlice> {
  const [slices, setSlices] = useState<Record<string, RunSlice>>(() => seedFrom(sliceKeep, ids))
  const seq = useRef<Record<string, number>>({})
  const now = useRef(slices)
  now.current = slices
  const live = useRef(ids)
  live.current = ids
  /** The runs this page has asked for itself: a kept slice is drawn at once, and still asked for once. */
  const asked = useRef(new Set<string>())
  const key = ids.join('\n')

  const load = useCallback((id: string) => {
    const n = (seq.current[id] = (seq.current[id] ?? 0) + 1)
    const g = sliceKeep.begin(id)
    const stale = () => seq.current[id] !== n
    Promise.allSettled([getJson<StatusAnswer>(runPath(id, '/status')), getJson<Pictures>(runPath(id, '/pictures'))]).then(([st, pics]) => {
      const gone = st.status === 'rejected' && st.reason instanceof ApiError && st.reason.status === 404
      // the kept answer follows the newest fetch of the run, also when the page that asked has left (a late answer never replaces a newer one)
      const old0 = now.current[id] ?? sliceKeep.get(id)
      const kept: RunSlice = {
        answer: st.status === 'fulfilled' ? st.value : old0?.answer ?? null,
        pictures: pics.status === 'fulfilled' ? pics.value : old0?.pictures ?? null,
        error: st.status === 'rejected' ? msg(st.reason) : null,
        notFound: gone,
        refused: [st, pics].map((r) => (r.status === 'rejected' ? raceRefusal(r.reason) : null)).find((m) => m != null) ?? null,
        loaded: true
      }
      if (gone) sliceKeep.dropIf(id, g)
      else if (kept.answer) sliceKeep.put(id, g, kept)
      if (stale()) return
      setSlices((cur) => {
        if (!live.current.includes(id)) return cur
        const old = cur[id]
        return {
          ...cur,
          [id]: {
            ...kept,
            answer: st.status === 'fulfilled' ? st.value : old?.answer ?? null,
            pictures: pics.status === 'fulfilled' ? pics.value : old?.pictures ?? null
          }
        }
      })
    })
  }, [])

  useEffect(() => {
    loaders.add(load)
    return () => { loaders.delete(load) }
  }, [load])

  useEffect(() => {
    // a run taken off the page: its slice goes, and an answer still on its way is dropped
    for (const id of Object.keys(now.current)) if (!ids.includes(id)) { seq.current[id] = (seq.current[id] ?? 0) + 1; asked.current.delete(id) }
    setSlices((cur) => keepSlices(cur, ids))
    ids.forEach((id) => {
      if (!now.current[id] || !asked.current.has(id)) {
        asked.current.add(id)
        load(id)
      }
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

export interface RaceSlice {
  data: RaceConfigs | null
  error: string | null
  /** 404 `not_race`: that id is not a race (or not there). */
  notRace: boolean
  loaded: boolean
}

const hasAlive = (s: RaceSlice | undefined): boolean => !!s?.data?.configs.some((c) => c.state === 'alive')

/** The configurations of each race id (GET /runs/{id}/race-configs), read once, and again every 15 seconds while one of them is still racing. */
export function useRaceConfigs(ids: string[]): Record<string, RaceSlice> {
  const [slices, setSlices] = useState<Record<string, RaceSlice>>(() => seedFrom(raceKeep, ids))
  const now = useRef(slices)
  now.current = slices
  const wanted = useRef(ids)
  wanted.current = ids
  const seq = useRef<Record<string, number>>({})
  const asked = useRef(new Set<string>())
  const key = ids.join('\n')

  // an older overlapping answer is ignored (sequence numbers), as is one for a race that left the page
  const load = useCallback((id: string) => {
    const n = (seq.current[id] = (seq.current[id] ?? 0) + 1)
    const g = raceKeep.begin(id)
    const stale = () => seq.current[id] !== n || !wanted.current.includes(id)
    getJson<RaceConfigs>(runPath(id, '/race-configs')).then(
      (d) => {
        raceKeep.put(id, g, { data: d, error: null, notRace: false, loaded: true })
        if (!stale()) setSlices((cur) => ({ ...cur, [id]: { data: d, error: null, notRace: false, loaded: true } }))
      },
      (e: unknown) => {
        if (e instanceof ApiError && e.status === 404) raceKeep.dropIf(id, g)
        if (stale()) return
        setSlices((cur) => {
          const notRace = e instanceof ApiError && e.status === 404
          const old = cur[id]
          return { ...cur, [id]: { data: notRace ? null : old?.data ?? null, error: msg(e), notRace, loaded: true } }
        })
      }
    )
  }, [])

  useEffect(() => {
    // a race with no column on the page loses its slice (and any answer on its way), so adding it again reads it afresh
    for (const id of [...asked.current]) {
      if (ids.includes(id)) continue
      asked.current.delete(id)
      seq.current[id] = (seq.current[id] ?? 0) + 1
    }
    setSlices((cur) => keepSlices(cur, ids))
    for (const id of ids) {
      if (asked.current.has(id)) continue
      asked.current.add(id)
      load(id)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, load])

  useEffect(() => {
    const again = () => {
      if (document.visibilityState === 'hidden') return
      ids.forEach((id) => {
        const s = now.current[id]
        // a failed read (not a real 404) is tried again, and a race still racing is read for its new states
        if (hasAlive(s) || (s?.error && !s.notRace)) load(id)
      })
    }
    const timer = setInterval(again, REFRESH_MS)
    return () => clearInterval(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, load])

  return slices
}

export interface RaceParts {
  group: string
  /** The split's own id (the group name can be reused). */
  split?: string
  ids: string[]
  missing: { part: string; why: string }[]
}

/** The parts of a Fleet split race (GET /compare/race-parts?run=): what Compare all parts opened the page for, so its missing parts can be listed. */
export function useRaceParts(run: string | null): { data: RaceParts | null; error: string | null } {
  const [st, setSt] = useState<{ run: string | null; data: RaceParts | null; error: string | null }>({ run: null, data: null, error: null })
  const [again, setAgain] = useState(0)
  const showing = st.run === run && !!st.data?.missing.length
  useEffect(() => {
    if (!run) return
    let dead = false
    getJson<RaceParts>(`/api/v1/compare/race-parts?run=${encodeURIComponent(run)}`)
      .then((d) => { if (!dead) setSt({ run, data: d, error: null }) })
      .catch((e: unknown) => { if (!dead) setSt((o) => ({ run, data: o.run === run ? o.data : null, error: msg(e) })) })
    return () => { dead = true }
  }, [run, again])
  // while the note shows, a part downloaded meanwhile drops out of it: read again every 15 seconds and when the window is back
  useEffect(() => {
    if (!showing) return
    const go = () => { if (document.visibilityState !== 'hidden') setAgain((n) => n + 1) }
    const timer = setInterval(go, REFRESH_MS)
    window.addEventListener('focus', go)
    return () => { clearInterval(timer); window.removeEventListener('focus', go) }
  }, [showing])
  return st.run === run && run ? { data: st.data, error: st.error } : { data: null, error: null }
}

export interface ScaleAnswer {
  scale: Record<string, number>
  runs: Record<string, { probes: { combined?: [number, number][] } }>
  own: { id: string; label: string }[]
  unknown: string[]
  /** Clarity of the compared runs: series, softer marks and not-comparable steps (4.106.0). */
  clarity?: ClarityCompare
}

/** What changes when a run's answer brings something new (its step or state): the scale is read again then. */
export function liveSignature(slices: Record<string, RunSlice>, ids: string[]): string {
  return ids.map((id) => {
    const a = slices[id]?.answer
    return `${id}:${a?.state ?? ''}:${a?.status?.step ?? a?.record?.step ?? ''}:${a?.status?.probes?.length ?? ''}${hasClarity(a?.status ?? null, a?.record ?? null) ? ':c' : ''}`
  }).join('|')
}

/** The likeness of the runs on one common scale, read when the switch is on, when the runs change, and again whenever a run's answer changes (`sig`, so a live run's rescored line keeps up). The last answer stays on screen while the next is read. */
export function useScale(ids: string[], on: boolean, sig = ''): { data: ScaleAnswer | null; error: string | null; loading: boolean } {
  const key = ids.join(',')
  const [st, setSt] = useState<{ key: string; data: ScaleAnswer | null; error: string | null }>(() => {
    const k = on && ids.length ? scaleKeep.get(key) : undefined
    return { key: k ? key : '', data: k ?? null, error: null }
  })
  useEffect(() => {
    if (!on || !ids.length) return
    let dead = false
    const g = scaleKeep.begin(key)
    getJson<ScaleAnswer>(`/api/v1/compare/scale?runs=${ids.map(encodeURIComponent).join(',')}`)
      .then((d) => { scaleKeep.put(key, g, d); if (!dead) setSt({ key, data: d, error: null }) })
      .catch((e: unknown) => { if (!dead) setSt((o) => ({ key, data: o.key === key ? o.data : null, error: msg(e) })) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [on, key, sig])
  const mine = on && st.key === key
  return { data: mine ? st.data : null, error: mine ? st.error : null, loading: on && ids.length > 0 && !mine }
}
