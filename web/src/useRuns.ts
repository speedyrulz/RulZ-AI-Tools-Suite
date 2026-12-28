// Data hooks of the Runs pages: fetch a route, then keep it current from the live topics. Each page subscribes only
// to what it shows (useLiveTopics), so a hidden view costs nothing.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, runPath } from './api'
import { onTopic } from './liveBus'
import { useLiveTopics, useSnapshot } from './store'
import { KeptCache } from './kept'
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

/** A read still out after this long (a connection that went silent) no longer holds back the next one. */
const READ_OUT_MS = 10000

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/**
 * The last runs list this page session fetched: a page that shows the list again (back from another tab) draws it at
 * once and refreshes it behind the scenes, instead of "Loading the runs." each time.
 */
let lastList: RunsList | null = null
/** Each fetch's number across every mount: only the newest one may write the kept list, so a page left behind whose
 * answer comes late never replaces a newer list. */
let listGen = 0

/** The last answer of each run's routes (status, pictures, log, maps, files ...), by run id (and route): back on a run page, it is drawn at once. */
const statusKeep = new KeptCache<StatusAnswer>()
const picturesKeep = new KeptCache<Pictures>()
const routeKeep = new KeptCache<unknown>()
/** `data` is null when only live lines came before the first read answered. */
const logKeep = new KeptCache<{ data: LogAnswer | null; lines: string[] }>()
/** The newest queue event (the `queue` topic) and its number: a runs read that started before it is older than it. */
let queueEvt: { n: number; q: QueueInfo | null } = { n: 0, q: null }

/** Tests: forget the kept list and the kept answers of every run. */
export function forgetRunsList(): void {
  lastList = null
  listGen = 0
  queueEvt = { n: 0, q: null }
  forgetFleetTopic()
  statusKeep.clear()
  picturesKeep.clear()
  routeKeep.clear()
  logKeep.clear()
}

export function useRunsList(): Loaded<RunsList> & { reload: () => void } {
  const [st, setSt] = useState<Loaded<RunsList>>(() => ({ data: lastList, error: null, loaded: lastList != null }))
  const rev = useRef<string | null>(lastList?.rev ?? null)
  const seq = useRef(0)
  /** When the newest read went out (0: none is), and the rev the topic said meanwhile: compared with the answer when it is here. */
  const out = useRef(0)
  const told = useRef<string | null>(null)
  useLiveTopics(['runs', 'queue'])
  const load = useCallback(() => {
    const n = ++seq.current
    out.current = Date.now()
    told.current = null
    const settled = () => {
      const r = told.current
      out.current = 0
      told.current = null
      if (r != null && r !== rev.current) load()
    }
    const g = ++listGen
    const qn = queueEvt.n
    getJson<RunsList>('/api/v1/runs')
      .then((d0) => {
        // a queue event that came while this read was out is newer than the queue it carries
        const d = queueEvt.n !== qn && queueEvt.q ? { ...d0, queue: queueEvt.q } : d0
        if (g === listGen) lastList = d
        if (n !== seq.current) return
        rev.current = d.rev
        setSt({ data: d, error: null, loaded: true })
        settled()
      })
      .catch((e: unknown) => {
        if (n !== seq.current) return
        setSt((s) => ({ ...s, error: msg(e), loaded: true }))
        settled()
      })
  }, [])
  useEffect(() => {
    load()
    const offRuns = onTopic('runs', (d) => {
      const r = (d as { rev?: string } | null)?.rev
      if (r == null) return
      if (Date.now() - out.current < READ_OUT_MS) told.current = r
      else if (r !== rev.current) load()
    })
    const offQueue = onTopic('queue', (d) => {
      if (!d || typeof d !== 'object') return
      queueEvt = { n: queueEvt.n + 1, q: d as QueueInfo }
      setSt((s) => {
        if (!s.data) return s
        const data = { ...s.data, queue: d as QueueInfo }
        lastList = data
        return { ...s, data }
      })
    })
    return () => {
      offRuns()
      offQueue()
    }
  }, [load])
  return { ...st, reload: load }
}

export function useRunStatus(id: string): Loaded<StatusAnswer> & { notFound: boolean; reload: () => void } {
  const [st, setSt] = useState<Loaded<StatusAnswer> & { notFound: boolean }>(() => {
    const k = statusKeep.get(id)
    return { data: k ?? null, error: null, loaded: k != null, notFound: false }
  })
  const ref = useRef<StatusAnswer | null>(st.data)
  /** The run this page drew from the kept answer: it is read again at once (not drawn as loading). */
  const seeded = useRef<string | null>(st.data ? id : null)
  const seq = useRef(0)
  const snap = useSnapshot()
  useLiveTopics(['run.status'], id)
  const load = useCallback(() => {
    const n = ++seq.current
    const g = statusKeep.begin(id)
    getJson<StatusAnswer>(runPath(id, '/status'))
      .then((d) => {
        statusKeep.put(id, g, d)
        if (n !== seq.current) return
        ref.current = d
        setSt({ data: d, error: null, loaded: true, notFound: false })
      })
      .catch((e: unknown) => {
        const gone = e instanceof ApiError && e.status === 404
        if (gone) statusKeep.dropIf(id, g)
        if (n !== seq.current) return
        setSt((s) => ({ ...s, error: msg(e), loaded: true, notFound: gone }))
      })
  }, [id])
  useEffect(() => {
    // Drawn from the kept answer (back from another tab): read it again, the answer in hand stays on screen meanwhile.
    if (ref.current && seeded.current === id) {
      seeded.current = null
      load()
      return
    }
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
        if (next) statusKeep.set(id, next)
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

export function useRunPictures(id: string, enabled: boolean): Loaded<Pictures> & { reload: () => void } {
  useLiveTopics(enabled ? ['run.images'] : [], enabled ? id : undefined)
  const [st, setSt] = useState<Loaded<Pictures>>(() => {
    const k = enabled ? picturesKeep.get(id) : undefined
    return { data: k ?? null, error: null, loaded: k != null }
  })
  const rev = useRef<string | null>(null)
  const seq = useRef(0)
  /** When the newest read went out (0: none is), and the rev the topic said meanwhile: compared with the answer when it is here. */
  const out = useRef(0)
  const told = useRef<string | null>(null)
  const load = useCallback(() => {
    const n = ++seq.current
    out.current = Date.now()
    told.current = null
    const settled = () => {
      const r = told.current
      out.current = 0
      told.current = null
      if (r != null && r !== rev.current) load()
    }
    const g = picturesKeep.begin(id)
    getJson<Pictures>(runPath(id, '/pictures'))
      .then((d) => {
        picturesKeep.put(id, g, d)
        if (n !== seq.current) return
        rev.current = d.images_rev ?? null
        setSt({ data: d, error: null, loaded: true })
        settled()
      })
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) picturesKeep.dropIf(id, g)
        if (n !== seq.current) return
        setSt((s) => ({ ...s, error: msg(e), loaded: true }))
        settled()
      })
  }, [id])
  useEffect(() => {
    rev.current = null
    // the kept answer of this run (back from another tab) is drawn at once and read again; another run's never is
    const k = enabled ? picturesKeep.get(id) : undefined
    setSt(k ? { data: k, error: null, loaded: true } : { data: null, error: null, loaded: false })
    if (!enabled) return
    load()
    return onTopic('run.images', (d) => {
      const r = (d as { rev?: string } | null)?.rev
      if (r == null) return
      if (Date.now() - out.current < READ_OUT_MS) told.current = r
      else if (r !== rev.current) load()
    })
  }, [id, enabled, load])
  return { ...st, reload: load }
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

/** The reads of run routes that went out in this very moment, by address. */
const goingOut = new Map<string, Promise<unknown>>()

/** Read a run route. Whoever asks for the same one in the same moment (the run page's menu and its Files tab, which open
 * together) gets the same answer; a moment later it is a read of its own. */
function readRoute<T>(url: string): Promise<T> {
  let read = goingOut.get(url) as Promise<T> | undefined
  if (!read) {
    read = getJson<T>(url)
    goingOut.set(url, read)
    queueMicrotask(() => goingOut.delete(url))
  }
  return read
}

/** A run route that changes with the run's files (maps, saved files): read when shown, again when `run.images` says so. */
export function useRunRoute<T>(id: string, rest: string, enabled: boolean, follow = true): Loaded<T> & { reload: () => void } {
  useLiveTopics(enabled && follow ? ['run.images'] : [], enabled && follow ? id : undefined)
  const ck = `${id}|${rest}`
  const [st, setSt] = useState<Loaded<T>>(() => {
    const k = enabled ? (routeKeep.get(ck) as T | undefined) : undefined
    return { data: k ?? null, error: null, loaded: k != null }
  })
  const rev = useRef<string | null>(null)
  const seq = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    const g = routeKeep.begin(ck)
    readRoute<T>(runPath(id, rest))
      .then((d) => {
        routeKeep.put(ck, g, d)
        if (n === seq.current) setSt({ data: d, error: null, loaded: true })
      })
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) routeKeep.dropIf(ck, g)
        if (n === seq.current) setSt((s) => ({ ...s, error: msg(e), loaded: true }))
      })
  }, [id, rest, ck])
  useEffect(() => {
    rev.current = null
    const k = enabled ? (routeKeep.get(ck) as T | undefined) : undefined
    setSt(k ? { data: k, error: null, loaded: true } : { data: null, error: null, loaded: false })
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
  const [st, setSt] = useState<Loaded<LogAnswer>>(() => {
    const k = enabled ? logKeep.get(id) : undefined
    return { data: k?.data ?? null, error: null, loaded: k?.data != null }
  })
  const dataRef = useRef(st.data)
  dataRef.current = st.data
  const [lines, setLines] = useState<string[]>(() => (enabled ? logKeep.get(id)?.lines ?? [] : []))
  const linesRef = useRef(lines)
  linesRef.current = lines
  const seq = useRef(0)
  const asked = useRef(0) // the last GET: an older one (another run, an earlier reload) is dropped whole
  const load = useCallback(() => {
    const n = ++seq.current
    const a = ++asked.current
    const g = logKeep.begin(id)
    getJson<LogAnswer>(runPath(id, `/log?lines=${LOG_KEEP}`))
      .then((d) => {
        logKeep.put(id, g, { data: d, lines: d.lines })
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
    const k = enabled ? logKeep.get(id) : undefined
    setSt(k?.data ? { data: k.data, error: null, loaded: true } : { data: null, error: null, loaded: false })
    setLines(k ? k.lines : [])
    if (!enabled) return
    load()
    if (!live) return
    return onTopic('run.log', (d) => {
      const o = d as { id?: string; reset?: boolean; lines?: string[]; append?: string[] } | null
      if (!o || o.id !== id) return
      seq.current += 1 // a GET still in flight is older than these live lines
      const next = applyLogEvent(linesRef.current, o, id)
      if (next) {
        linesRef.current = next
        // kept even when nothing was kept before; a read still on its way is older than these lines
        logKeep.set(id, { data: logKeep.get(id)?.data ?? dataRef.current, lines: next })
        setLines(next)
      }
    })
  }, [id, enabled, live, load])
  return { ...st, lines, reload: load }
}

let lastFleetTopic: object | null = null
/** Tests: forget the kept `fleet` value. */
export function forgetFleetTopic(): void {
  lastFleetTopic = null
}
/** The Fleet's instances and running runs (the `fleet` topic, every 2 s): the progress of the list's vast.ai rows. The last value is kept for the next page.
 * `T` is the shape the caller reads (the Runs list and the GPUs page each have their own). */
export function useFleetTopic<T extends { available: boolean } = FleetTopic>(enabled = true): T | null {
  const [f, setF] = useState<T | null>(lastFleetTopic as T | null)
  useLiveTopics(enabled ? ['fleet'] : [])
  useEffect(() => {
    if (!enabled) return
    return onTopic('fleet', (d) => {
      if (d && typeof d === 'object') {
        lastFleetTopic = d
        setF(d as T)
      }
    })
  }, [enabled])
  return enabled ? f : null
}
