// Data hooks of the Runs pages: fetch a route, then keep it current from the live topics. Each page subscribes only
// to what it shows (useLiveTopics), so a hidden view costs nothing.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, runPath } from './api'
import { onTopic } from './liveBus'
import { useLiveTopics, useSnapshot } from './store'
import { applyStatusEvent } from './statusModel'
import { applyLogEvent, LOG_KEEP } from './logModel'
import type { GpusData, LogAnswer, Pictures, QueueInfo, RunsList, StatusAnswer } from './runTypes'
import type { FleetTopic } from './remoteModel'

export interface Loaded<T> {
  data: T | null
  /** The last fetch failed: the old data (if any) stays on screen. */
  error: string | null
  loaded: boolean
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

export function useRunsList(): Loaded<RunsList> & { reload: () => void } {
  const [st, setSt] = useState<Loaded<RunsList>>({ data: null, error: null, loaded: false })
  const rev = useRef<string | null>(null)
  const seq = useRef(0)
  useLiveTopics(['runs', 'queue'])
  const load = useCallback(() => {
    const n = ++seq.current
    getJson<RunsList>('/api/v1/runs')
      .then((d) => {
        if (n !== seq.current) return
        rev.current = d.rev
        setSt({ data: d, error: null, loaded: true })
      })
      .catch((e: unknown) => {
        if (n === seq.current) setSt((s) => ({ ...s, error: msg(e), loaded: true }))
      })
  }, [])
  useEffect(() => {
    load()
    const offRuns = onTopic('runs', (d) => {
      const r = (d as { rev?: string } | null)?.rev
      if (r != null && r !== rev.current) load()
    })
    const offQueue = onTopic('queue', (d) => {
      if (!d || typeof d !== 'object') return
      setSt((s) => (s.data ? { ...s, data: { ...s.data, queue: d as QueueInfo } } : s))
    })
    return () => {
      offRuns()
      offQueue()
    }
  }, [load])
  return { ...st, reload: load }
}

export function useRunStatus(id: string): Loaded<StatusAnswer> & { notFound: boolean; reload: () => void } {
  const [st, setSt] = useState<Loaded<StatusAnswer> & { notFound: boolean }>({ data: null, error: null, loaded: false, notFound: false })
  const ref = useRef<StatusAnswer | null>(null)
  const seq = useRef(0)
  const snap = useSnapshot()
  useLiveTopics(['run.status'], id)
  const load = useCallback(() => {
    const n = ++seq.current
    getJson<StatusAnswer>(runPath(id, '/status'))
      .then((d) => {
        if (n !== seq.current) return
        ref.current = d
        setSt({ data: d, error: null, loaded: true, notFound: false })
      })
      .catch((e: unknown) => {
        if (n !== seq.current) return
        setSt((s) => ({ ...s, error: msg(e), loaded: true, notFound: e instanceof ApiError && e.status === 404 }))
      })
  }, [id])
  useEffect(() => {
    // The page's address may just have been replaced by the canonical id: the answer in hand is still this run's.
    if (ref.current && (ref.current.canonical === id || ref.current.id === id)) return
    ref.current = null
    setSt({ data: null, error: null, loaded: false, notFound: false })
    load()
  }, [id, load])
  useEffect(() => {
    return onTopic('run.status', (d) => {
      const cur = ref.current
      const ids = new Set([id, ...(cur ? [cur.id, cur.canonical] : [])])
      const next = applyStatusEvent(cur, d, ids)
      if (next !== cur) {
        seq.current += 1 // a GET still in flight is older than this live state
        ref.current = next
        setSt((s) => ({ ...s, data: next, error: null, loaded: true, notFound: false }))
      }
    })
  }, [id])
  // The live job's state moved (running -> finished): the diffs carry status.json only, so read the answer again.
  const cur = snap.state?.run
  const seen = useRef<string>('')
  useEffect(() => {
    const a = ref.current
    if (!a || !cur || cur.id !== a.canonical) return
    const key = `${cur.id}:${cur.state}`
    if (seen.current && seen.current !== key && a.state !== cur.state) load()
    seen.current = key
  }, [cur, load])
  return { ...st, reload: load }
}

export function useRunPictures(id: string, enabled: boolean): Loaded<Pictures> {
  useLiveTopics(enabled ? ['run.images'] : [], enabled ? id : undefined)
  const [st, setSt] = useState<Loaded<Pictures>>({ data: null, error: null, loaded: false })
  const rev = useRef<string | null>(null)
  const seq = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    getJson<Pictures>(runPath(id, '/pictures'))
      .then((d) => {
        if (n !== seq.current) return
        rev.current = d.rev
        setSt({ data: d, error: null, loaded: true })
      })
      .catch((e: unknown) => {
        if (n === seq.current) setSt((s) => ({ ...s, error: msg(e), loaded: true }))
      })
  }, [id])
  useEffect(() => {
    rev.current = null
    setSt({ data: null, error: null, loaded: false })
    if (!enabled) return
    load()
    return onTopic('run.images', (d) => {
      const r = (d as { rev?: string } | null)?.rev
      if (r != null && r !== rev.current) load()
    })
  }, [id, enabled, load])
  return st
}

/** This PC's GPUs and memory (the `gpus` topic), only while the page shows the live job. */
export function useGpus(enabled: boolean): GpusData | null {
  const [g, setG] = useState<GpusData | null>(null)
  useLiveTopics(enabled ? ['gpus'] : [])
  useEffect(() => {
    if (!enabled) {
      setG(null)
      return
    }
    return onTopic('gpus', (d) => {
      if (d && typeof d === 'object') setG(d as GpusData)
    })
  }, [enabled])
  return g
}

/** A run route that changes with the run's files (maps, saved files): read when shown, again when `run.images` says so. */
export function useRunRoute<T>(id: string, rest: string, enabled: boolean, follow = true): Loaded<T> & { reload: () => void } {
  useLiveTopics(enabled && follow ? ['run.images'] : [], enabled && follow ? id : undefined)
  const [st, setSt] = useState<Loaded<T>>({ data: null, error: null, loaded: false })
  const rev = useRef<string | null>(null)
  const seq = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    getJson<T>(runPath(id, rest))
      .then((d) => {
        if (n === seq.current) setSt({ data: d, error: null, loaded: true })
      })
      .catch((e: unknown) => {
        if (n === seq.current) setSt((s) => ({ ...s, error: msg(e), loaded: true }))
      })
  }, [id, rest])
  useEffect(() => {
    rev.current = null
    setSt({ data: null, error: null, loaded: false })
    if (!enabled) return
    load()
    if (!follow) return
    return onTopic('run.images', (d) => {
      const r = (d as { rev?: string } | null)?.rev
      if (r == null) return
      if (rev.current != null && r !== rev.current) load()
      rev.current = r
    })
  }, [id, enabled, follow, load])
  return { ...st, reload: load }
}

export { LOG_KEEP }

/** train.log: the last lines, then the run.log topic appends (a reset replaces them). */
export function useRunLog(id: string, enabled: boolean, live: boolean): Loaded<LogAnswer> & { lines: string[]; reload: () => void } {
  useLiveTopics(enabled && live ? ['run.log'] : [], enabled && live ? id : undefined)
  const [st, setSt] = useState<Loaded<LogAnswer>>({ data: null, error: null, loaded: false })
  const [lines, setLines] = useState<string[]>([])
  const seq = useRef(0)
  const asked = useRef(0) // the last GET: an older one (another run, an earlier reload) is dropped whole
  const load = useCallback(() => {
    const n = ++seq.current
    const a = ++asked.current
    getJson<LogAnswer>(runPath(id, `/log?lines=${LOG_KEEP}`))
      .then((d) => {
        if (a !== asked.current) return
        // live lines that came meanwhile are newer than this answer's: keep them, but the answer still ends the loading
        setSt({ data: d, error: null, loaded: true })
        if (n === seq.current) setLines(d.lines)
      })
      .catch((e: unknown) => {
        if (a === asked.current) setSt((s) => ({ ...s, error: msg(e), loaded: true }))
      })
  }, [id])
  useEffect(() => {
    asked.current += 1 // a GET for the run before this one is never shown
    setSt({ data: null, error: null, loaded: false })
    setLines([])
    if (!enabled) return
    load()
    if (!live) return
    return onTopic('run.log', (d) => {
      const o = d as { id?: string; reset?: boolean; lines?: string[]; append?: string[] } | null
      if (!o || o.id !== id) return
      seq.current += 1 // a GET still in flight is older than these live lines
      setLines((l) => applyLogEvent(l, o, id) ?? l)
    })
  }, [id, enabled, live, load])
  return { ...st, lines, reload: load }
}

/** The Fleet's instances and running runs (the `fleet` topic, every 2 s): the progress of the list's vast.ai rows. */
export function useFleetTopic(enabled = true): FleetTopic | null {
  const [f, setF] = useState<FleetTopic | null>(null)
  useLiveTopics(enabled ? ['fleet'] : [])
  useEffect(() => {
    if (!enabled) return
    return onTopic('fleet', (d) => {
      if (d && typeof d === 'object') setF(d as FleetTopic)
    })
  }, [enabled])
  return enabled ? f : null
}
