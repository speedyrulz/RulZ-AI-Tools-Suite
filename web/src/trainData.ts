// The Train page's data: the draft store wired to the real network, the settings list, what this machine offers, the
// known datasets, the summary, and Start / Add to queue.
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { askUntilRead } from './askUntilRead'
import { DraftStore } from './draftStore'
import { backoffMs } from './live'
import { onTopic } from './liveBus'
import { currentState, useLiveTopics } from './store'
import { toast } from './toast'
import { parseConflicts, type Conflicts } from './conflictsModel'
import { buildLayout, draftKey, holdText, summaryWait, type Layout } from './trainModel'
import type { DatasetInfo, Draft, Estimates, Notice, Schema, Summary, TrainOptions } from './trainTypes'

export const draftStore = new DraftStore({
  net: { get: (p) => getJson(p), send: (m, p, b) => sendJson(m, p, b) },
  setTimer: (fn, ms) => setTimeout(fn, ms),
  clearTimer: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
  notify: (t, tone) => toast(t, tone)
})

/** The draft, kept current: fetched on first use, again on a live `draft` event whose id and rev are not ours, and when the window gets the focus. */
export function useDraft() {
  useLiveTopics(['draft'])
  useEffect(() => {
    void draftStore.load()
    const off = onTopic('draft', (d) => draftStore.seen(d as { id?: string; rev?: number }))
    const onFocus = () => void draftStore.load()
    window.addEventListener('focus', onFocus)
    return () => {
      off()
      window.removeEventListener('focus', onFocus)
      // leaving the page must not lose a typed change that is still inside its 400 ms
      void draftStore.flush()
    }
  }, [])
  return useSyncExternalStore(draftStore.subscribe, draftStore.getSnapshot)
}

// ---------------------------------------------------------------- the settings list

let schemaPromise: Promise<Schema> | null = null
/** What the once-only reads brought: the page drawn again (back from another tab) has them in its first render, no "Loading". */
let schemaKept: Schema | null = null
let optionsKept: TrainOptions | null | undefined
let datasetsKept: { list: DatasetInfo[]; gen: number } | null = null
let datasetsGen = 0
const layouts = new WeakMap<Schema, Layout>()

/** Forget what was fetched once (the settings list, what this machine offers, the datasets): for tests that serve another one. */
export function forgetFetched(): void {
  schemaPromise = null
  optionsPromise = null
  schemaKept = null
  optionsKept = undefined
  datasetsKept = null
  datasetsGen = 0
}

function readSchema(): Promise<Schema> {
  schemaPromise ??= getJson<Schema>('/api/v1/schema').then(
    (s) => (schemaKept = s),
    (e: unknown) => {
      schemaPromise = null
      throw e
    }
  )
  return schemaPromise
}

export function useSchema(): { schema: Schema | null; layout: Layout | null; error: string | null } {
  const [st, setSt] = useState<{ schema: Schema | null; error: string | null }>({ schema: schemaKept, error: null })
  useEffect(() => askUntilRead(
    readSchema,
    (s) => setSt({ schema: s, error: null }),
    (e) => setSt({ schema: null, error: e instanceof Error ? e.message : 'The settings list could not be read' })
  ), [])
  let layout: Layout | null = null
  if (st.schema) {
    layout = layouts.get(st.schema) ?? null
    if (!layout) {
      layout = buildLayout(st.schema)
      layouts.set(st.schema, layout)
    }
  }
  return { schema: st.schema, layout, error: st.error }
}

// ---------------------------------------------------------------- what this machine offers

let optionsPromise: Promise<TrainOptions | null> | null = null

function readOptions(): Promise<TrainOptions | null> {
  optionsPromise ??= getJson<TrainOptions>('/api/v1/train/options')
    .catch((e: unknown) => {
      if (e instanceof ApiError && e.status === 404) return null
      optionsPromise = null // a read that only failed is asked again, not kept as "nothing offered"
      throw e
    })
    .then((v) => (optionsKept = v))
  return optionsPromise
}

/** GET /api/v1/train/options once; null while loading and on a server that has no such route. */
export function useTrainOptions(): TrainOptions | null {
  const [o, setO] = useState<TrainOptions | null>(optionsKept ?? null)
  useEffect(() => askUntilRead(readOptions, setO), [])
  return o
}

export interface DatasetsState {
  list: DatasetInfo[] | null
  /** The route is missing (404) or the server has none (503): the picker shows the draft's own rows. */
  unavailable: boolean
  loading: boolean
  reload: () => void
  add: (path: string) => Promise<string | null>
}

const DATASETS_CHANGED = 'rulz:datasets-changed'
/** Tell every open dataset list that the server's list changed (Use as dataset added a folder). */
export function datasetsChanged(): void {
  window.dispatchEvent(new Event(DATASETS_CHANGED))
}

export function useDatasets(): DatasetsState {
  // the last list is drawn at once (back from another tab) and read again behind it; a late answer of a page left behind never replaces a newer one
  const [st, setSt] = useState<{ list: DatasetInfo[] | null; unavailable: boolean; loading: boolean }>(() => ({ list: datasetsKept?.list ?? null, unavailable: false, loading: !datasetsKept }))
  const seq = useRef(0)
  const load = useCallback(() => {
    const n = ++seq.current
    const g = ++datasetsGen
    setSt((s) => ({ ...s, loading: true }))
    getJson<{ datasets: DatasetInfo[] }>('/api/v1/train/datasets')
      .then((d) => {
        if (g === datasetsGen) datasetsKept = { list: d.datasets ?? [], gen: g }
        if (n === seq.current) setSt({ list: d.datasets ?? [], unavailable: false, loading: false })
      })
      .catch(() => { if (n === seq.current) setSt((s) => ({ list: s.list, unavailable: true, loading: false })) })
  }, [])
  useEffect(() => load(), [load])
  // a folder was added from elsewhere in the app (a folder another RulZ app sent): the list is read again
  useEffect(() => {
    window.addEventListener(DATASETS_CHANGED, load)
    return () => window.removeEventListener(DATASETS_CHANGED, load)
  }, [load])
  const add = useCallback(async (path: string): Promise<string | null> => {
    try {
      await sendJson('POST', '/api/v1/train/datasets', { path })
      load()
      return null
    } catch (e) {
      return e instanceof Error ? e.message : 'The folder could not be added'
    }
  }, [load])
  return { ...st, reload: load, add }
}

// ---------------------------------------------------------------- the summary

export const SUMMARY_MS = 300

export interface SummaryState {
  summary: Summary | null
  /** The server has no summary route (404): the panel shows the draft's own issues only. */
  unsupported: boolean
  loading: boolean
  /** The 300 ms wait before a request is not over. */
  waiting?: boolean
  /** The draft key (id:rev) of the latest finished request. */
  forKey?: string | null
  /** The latest request failed (text). */
  error?: string | null
  /** Why Start and Add to queue must wait (the summary is not the draft's), or null. */
  wait?: string | null
}

/**
 * What of the live `current` topic can change what blocks Start or the queue: the run's id, whether a run is going, and
 * the queue's entries. (The run's step changes every second and does not.)
 */
export function currentKey(d: unknown): string {
  const o = (d && typeof d === 'object' ? d : {}) as { run?: { id?: string | null; state?: string } | null; queue?: { waiting?: number; paused?: boolean } | null }
  return `${o.run?.id ?? ''}|${o.run?.state === 'running' ? 1 : 0}|${o.queue?.waiting ?? ''}|${o.queue?.paused ? 1 : 0}`
}

/**
 * GET /api/v1/draft/summary 300 ms after the draft last changed and when a live `current` change matters (currentKey). A
 * read that failed is asked again after 1, 2, 4 ... 15 seconds: Start waits for it, and nothing else may ever ask.
 */
export function useSummary(draft: Draft | null, busy = false): SummaryState {
  const [st, setSt] = useState<SummaryState>({ summary: null, unsupported: false, loading: false, waiting: false, forKey: null, error: null })
  const keyRef = useRef('')
  const seq = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const dead = useRef(false)
  const unsupported = useRef(false)
  const quiet = useRef(false)
  const lastCurrent = useRef<string | null>(null)
  const again = useRef<ReturnType<typeof setTimeout> | null>(null)
  const failures = useRef(0)
  const fetchNow = useCallback(() => {
    if (unsupported.current) return
    if (again.current != null) clearTimeout(again.current)
    again.current = null
    const n = ++seq.current
    const asked = keyRef.current
    // a refetch for a change of `current` leaves the buttons alone: the summary held is still for the draft's id and rev
    const q = quiet.current
    quiet.current = false
    if (!q) setSt((s) => ({ ...s, loading: true, waiting: false }))
    getJson<Summary>('/api/v1/draft/summary')
      .then((s) => {
        if (dead.current || n !== seq.current) return
        failures.current = 0
        setSt({ summary: s, unsupported: false, loading: false, waiting: false, forKey: asked, error: null })
      })
      .catch((e: unknown) => {
        if (dead.current || n !== seq.current) return
        if (e instanceof ApiError && e.status === 404) unsupported.current = true
        const old = unsupported.current || (e instanceof ApiError && e.status === 503)
        const text = old ? null : e instanceof Error ? e.message : 'The summary could not be read'
        // (quiet, so the reason stays readable meanwhile; one that waits for its 300 ms asks by itself)
        if (!old) again.current = setTimeout(() => { again.current = null; if (timer.current == null) { quiet.current = true; fetchNow() } }, backoffMs(failures.current++))
        // a route that is gone ends the permissions of an earlier summary: drop it
        setSt((s) => ({ summary: old ? null : s.summary, unsupported: old, loading: false, waiting: false, forKey: asked, error: text }))
      })
  }, [])
  const schedule = useCallback((isQuiet = false) => {
    const q = isQuiet && (timer.current == null || quiet.current)
    if (timer.current != null) clearTimeout(timer.current)
    quiet.current = q
    if (!q) setSt((s) => (s.waiting ? s : { ...s, waiting: true }))
    timer.current = setTimeout(() => { timer.current = null; fetchNow() }, SUMMARY_MS)
  }, [fetchNow])
  useLiveTopics(['current'])
  useEffect(() => {
    dead.current = false
    // the baseline is what the app's store holds for `current` now (what the first summary request sees), else the first event
    const held = currentState()
    if (held && lastCurrent.current === null) lastCurrent.current = currentKey(held)
    const off = onTopic('current', (d) => {
      const k = currentKey(d)
      const before = lastCurrent.current
      lastCurrent.current = k
      // with no baseline from the store the first event is the baseline, and it asks once more: something may have changed since the first request
      if (before === null || before !== k) schedule(true)
    })
    return () => {
      dead.current = true
      off()
      if (timer.current != null) clearTimeout(timer.current)
      if (again.current != null) clearTimeout(again.current)
    }
  }, [schedule])
  const key = draftKey(draft)
  keyRef.current = key
  useEffect(() => {
    if (key) schedule(false)
  }, [key, schedule])
  const wait = st.unsupported ? null : summaryWait({ summary: st.summary, forKey: st.forKey ?? null, waiting: !!st.waiting, loading: st.loading, error: st.error ?? null }, draft, busy)
  return { ...st, wait }
}

// ---------------------------------------------------------------- the estimates

export const ESTIMATES_MS = 600

export interface EstimatesState {
  /** The latest answer that was for the draft it was asked for (kept while the next one loads). */
  data: Estimates | null
  /** The latest request failed (not a 404: a server without the route shows no estimates). */
  failed: boolean
  loading: boolean
}

/**
 * GET /api/v1/draft/estimates when the draft first shows, then 600 ms after its id or rev last changed (the first request
 * waits for nothing; once one has started every later one is debounced). One request is out at a time: a change that comes
 * meanwhile waits for it and then asks for the latest (once). An answer or a failure (a 404 too) counts only for the id:rev it was
 * asked for, and only while that is still the draft's; the lines of the last good answer stay while the next one loads.
 * Nothing here blocks typing or Start.
 */
export function useEstimates(draft: Draft | null): EstimatesState {
  const [st, setSt] = useState<EstimatesState>({ data: null, failed: false, loading: false })
  const key = draftKey(draft)
  const keyRef = useRef(key)
  keyRef.current = key
  const cur = useRef<{ id: string; rev: number } | null>(null)
  cur.current = draft && key ? { id: draft.id, rev: draft.rev } : null
  const run = useRef({ inflight: false, stale: false, started: false, missing: false, alive: true, timer: null as ReturnType<typeof setTimeout> | null, abort: null as AbortController | null })
  const ask = useCallback(() => {
    const r = run.current
    if (!r.alive || r.missing) return
    if (r.inflight) return
    const want = cur.current
    if (!want) return
    const k = `${want.id}:${want.rev}`
    r.inflight = true
    r.started = true
    r.stale = false
    const ac = new AbortController()
    r.abort = ac
    setSt((s) => (s.loading ? s : { ...s, loading: true }))
    const done = () => {
      r.inflight = false
      r.abort = null
      if (!r.alive) return
      // the draft changed while this was out: one request for the latest rev (never a second one for the same id:rev)
      if (r.stale) ask()
      else setSt((s) => (s.loading ? { ...s, loading: false } : s))
    }
    getJson<Estimates>(`/api/v1/draft/estimates?id=${encodeURIComponent(want.id)}&rev=${want.rev}`, ac.signal)
      .then((e) => {
        if (r.alive && k === keyRef.current && `${e.id}:${e.rev}` === k) setSt({ data: e, failed: false, loading: true })
      })
      .catch((err: unknown) => {
        if (!r.alive || k !== keyRef.current) return
        if (err instanceof ApiError && err.status === 404) r.missing = true
        setSt((s) => ({ data: r.missing ? null : s.data, failed: !r.missing, loading: true }))
      })
      .finally(done)
  }, [])
  useEffect(() => {
    run.current.alive = true
    const r = run.current
    return () => {
      r.alive = false
      if (r.timer != null) clearTimeout(r.timer)
      r.abort?.abort()
    }
  }, [])
  useEffect(() => {
    const r = run.current
    if (!key || r.missing) return
    // one timer only: a request that is out is not joined by a second; it asks for the latest rev when it ends
    if (r.inflight) {
      r.stale = true
      return
    }
    r.timer = setTimeout(() => { r.timer = null; ask() }, r.started ? ESTIMATES_MS : 0)
    return () => {
      if (r.timer != null) clearTimeout(r.timer)
      r.timer = null
    }
  }, [key, ask])
  return st
}
// ---------------------------------------------------------------- the settings that do not go together

/**
 * GET /api/v1/train/conflicts?id=&rev= once per rev, after the summary for that rev is in (the summary already waits 300 ms
 * after the last change, which is the debounce; the request itself takes up to a second). One request is out at a time: a
 * change that comes meanwhile asks for the latest rev when it ends. An answer counts only for the id:rev it was asked for
 * and while the next rev's answer loads (same draft id); a setting that is on now is never blocked by it.
 * A 409 (the draft moved on), any other failure and a server without the route (404) drop it and leave everything open. Never blocks
 * typing or Start: the summary's issues and the server's checks stay the authority.
 */
/** Re-asks after a `pending` answer (a model layout still being built): these waits, then every RETRY_EVERY_MS, at most
 * RETRY_MORE more times (about 2 minutes in all). */
export const CONFLICTS_RETRY_MS = [500, 1000, 2000, 4000]
const CONFLICTS_RETRY_EVERY_MS = 5000
const CONFLICTS_RETRY_MORE = 22
const isPending = (raw: unknown): boolean =>
  !!raw && typeof raw === 'object' && (raw as { pending?: unknown }).pending === true

/** How long the last answer keeps blocking after the draft moved on, when no answer for the new rev comes. */
export const CONFLICTS_HOLD_MS = 3000

export function useConflicts(draft: Draft | null, sum: Pick<SummaryState, 'forKey' | 'loading' | 'waiting'>): Conflicts | null {
  // (the last answer stays for the same draft while the next rev's answer loads, so blocked rows do not flash open after
  // every edit; a failed ask for the current rev drops it, so does HOLD_MS without a new answer, and what is on now is
  // never blocked: conflictsModel.ts)
  const [st, setSt] = useState<{ key: string; id: string; data: Conflicts } | null>(null)
  const key = draftKey(draft)
  const keyRef = useRef(key)
  keyRef.current = key
  const cur = useRef<{ id: string; rev: number } | null>(null)
  cur.current = draft && key ? { id: draft.id, rev: draft.rev } : null
  const ready = !!key && sum.forKey === key && !sum.loading && !sum.waiting
  const readyRef = useRef(ready)
  readyRef.current = ready
  const run = useRef({ inflight: false, stale: false, missing: false, alive: true, asked: '', abort: null as AbortController | null,
    tries: 0, timer: null as ReturnType<typeof setTimeout> | null, timerKey: '' })
  const askRef = useRef<() => void>(() => {})
  const ask = useCallback(() => {
    const r = run.current
    if (!r.alive || r.missing || r.inflight) return
    const want = cur.current
    if (!want) return
    const k = `${want.id}:${want.rev}`
    r.inflight = true
    r.stale = false
    r.asked = k
    const ac = new AbortController()
    r.abort = ac
    getJson<unknown>(`/api/v1/train/conflicts?id=${encodeURIComponent(want.id)}&rev=${want.rev}`, ac.signal)
      .then((raw) => {
        if (!r.alive || k !== keyRef.current) return
        if (isPending(raw)) {
          // (a model layout the checks need is still being built: no answer yet, the last one stays; ask again soon)
          if (r.tries >= CONFLICTS_RETRY_MS.length + CONFLICTS_RETRY_MORE) return
          const wait = CONFLICTS_RETRY_MS[r.tries] ?? CONFLICTS_RETRY_EVERY_MS
          r.tries += 1
          r.timerKey = k
          r.timer = setTimeout(() => {
            r.timer = null
            if (!r.alive || keyRef.current !== k) return
            r.asked = ''  // (not ready yet: the ready effect asks then)
            if (!readyRef.current) return
            askRef.current()
          }, wait)
          return
        }
        const data = parseConflicts(raw, want.id, want.rev)
        setSt(data ? { key: k, id: want.id, data } : null)
      })
      .catch((err: unknown) => {
        if (err instanceof ApiError && err.status === 404) r.missing = true
        if (r.alive && k === keyRef.current) setSt(null)
        // (a 409 `rev` and every other failure: nothing is blocked for this rev, the next rev asks again)
      })
      .finally(() => {
        r.inflight = false
        r.abort = null
        if (!r.alive || !r.stale) return
        r.stale = false
        if (readyRef.current && r.asked !== keyRef.current) ask()
      })
  }, [])
  askRef.current = ask
  useEffect(() => {
    const r = run.current
    r.alive = true
    return () => {
      r.alive = false
      r.abort?.abort()
      if (r.timer) clearTimeout(r.timer)
    }
  }, [])
  useEffect(() => {
    const r = run.current
    if (r.timerKey !== key) {  // (another rev: its own re-asks)
      if (r.timer) clearTimeout(r.timer)
      r.timer = null
      r.tries = 0
      r.timerKey = key
    }
    if (!ready || r.missing || r.asked === key) return
    if (r.inflight) {
      r.stale = true
      return
    }
    ask()
  }, [ready, key, ask])
  const heldKey = st && st.key !== key ? st.key : ''
  useEffect(() => {
    if (!heldKey) return
    const t = setTimeout(() => setSt((prev) => (prev && prev.key === heldKey ? null : prev)), CONFLICTS_HOLD_MS)
    return () => clearTimeout(t)
  }, [heldKey])
  return st && (st.key === key || (!!draft && st.id === draft.id)) ? st.data : null
}

// ---------------------------------------------------------------- Start and Add to queue

export interface ActionResult {
  ok: boolean
  message: string
  run?: string
  /** A refusal belongs to the draft it was made for: this rev. */
  rev?: number
  /** What the server said besides (Start's `notices`: the emptied boxes that use their defaults). */
  notices?: Notice[]
}

/**
 * Send what waits, then POST /draft/start or /draft/queue on the draft's id and rev. A refusal's text is the result's
 * message (409 `refused`: "Not started: ..." / "Not queued: ...", 400 `invalid`: "A setting is invalid: ...").
 */
export async function runAction(kind: 'start' | 'queue' | 'noise'): Promise<ActionResult> {
  // an editor still holds text that was never sent: the server's older list would run (a click that got past the buttons)
  const held = () => {
    const hold = holdText(draftStore.getSnapshot().unsent)
    return hold ? { ok: false, message: `${hold}.`, rev: draftStore.current()?.rev } : null
  }
  const before = held()
  if (before) return before
  const settled = await draftStore.settle()
  // a hold can appear while the saves are awaited: look again just before the request
  const after = held()
  if (after) return after
  if (!settled) return { ok: false, message: 'A change of yours could not be sent, so nothing was started. Look at the setting, then press the button again.', rev: draftStore.current()?.rev }
  const d = draftStore.current()
  if (!d) return { ok: false, message: 'The settings are not loaded yet.' }
  const at = draftStore.startTick()
  try {
    // the probe noise check is a Start for this click only: no training, the probes of the listed LoRA files
    const body = kind === 'noise' ? { id: d.id, rev: d.rev, noise_check: true } : { id: d.id, rev: d.rev }
    const r = await sendJson<{ started?: boolean; queued?: boolean; run?: string; message?: string; notices?: Notice[] }>('POST', `/api/v1/draft/${kind === 'queue' ? 'queue' : 'start'}`, body)
    return { ok: true, message: r.message ?? (kind === 'queue' ? 'Added to the queue.' : kind === 'noise' ? 'Started the noise check.' : 'Started.'), run: r.run, notices: r.notices ?? [] }
  } catch (e) {
    if (e instanceof ApiError) {
      if (e.status === 409 && e.code === 'rev') {
        const newer = (e.body as { draft?: Draft } | undefined)?.draft
        if (newer) draftStore.adoptFrom(newer, at)
        else void draftStore.load()
        // the refusal is about the draft the server named, else about the one the request was made on
        return { ok: false, message: 'The settings changed while you clicked. Look at the summary, then press the button again.', rev: newer ? newer.rev : d.rev }
      }
      return { ok: false, message: e.message, rev: d.rev }
    }
    return { ok: false, message: e instanceof Error ? e.message : 'The request failed.', rev: d.rev }
  }
}
