// The data of Test LoRAs (phase 4, release 4c): the options of a target, the debounced check, the list of earlier tests,
// one test read again while it changes, and the Pick download followed to its end.
import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { KeptCache } from './kept'
import {
  CHECK_MS, CheckAnswer, Debounce, Draft, DownloadState, ListedTest, TestOptions, TestView, draftSig, pollDelay, testPath, waitingForCopy
} from './testsModel'

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** The last answer of each test page read, by test (and the list of earlier tests, and the options of a target): back on the page it is drawn at once and read again. */
const viewKeep = new KeptCache<TestView>()
const listKeep = new KeptCache<ListedTest[]>()
const optsKeep = new KeptCache<TestOptions>()

/** Tests: forget what the Test pages keep for their next visit. */
export function forgetTestKeep(): void {
  viewKeep.clear()
  listKeep.clear()
  optsKeep.clear()
}

export function optionsUrl(runs: string[], steps: Record<string, number>, target: string): string {
  const q = [`runs=${runs.map(encodeURIComponent).join(',')}`]
  const st = runs.filter((r) => steps[r] != null).map((r) => `${encodeURIComponent(r)}:${steps[r]}`)
  if (st.length) q.push(`steps=${st.join(',')}`)
  q.push(`target=${encodeURIComponent(target)}`)
  return `/api/v1/tests/options?${q.join('&')}`
}

/** The options of a target (runs, files, presets, GPUs). A new target or run list clears the answer first, so nothing of the old target stays on screen. */
export function useTestOptions(runs: string[], steps: Record<string, number>, target: string): { data: TestOptions | null; error: string | null; loading: boolean; reload: () => void } {
  const ok = optionsUrl(runs, steps, target)
  const [st, setSt] = useState<{ key: string; data: TestOptions | null; error: string | null }>(() => {
    // the kept options of this target and these runs (back from another tab) are drawn at once and read again
    const k = optsKeep.get(ok)
    return { key: k ? `${target}|${runs.join(',')}|0` : '', data: k ?? null, error: null }
  })
  const [again, setAgain] = useState(0)
  const key = `${target}|${runs.join(',')}|${again}`
  const stepsRef = useRef(steps)
  stepsRef.current = steps
  useEffect(() => {
    let dead = false
    const url = optionsUrl(runs, stepsRef.current, target)
    const g = optsKeep.begin(url)
    getJson<TestOptions>(url)
      .then((d) => { optsKeep.put(url, g, d); if (!dead) setSt({ key, data: d, error: null }) })
      .catch((e: unknown) => { if (!dead) setSt({ key, data: null, error: msg(e) }) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const mine = st.key === key
  return { data: mine ? st.data : null, error: mine ? st.error : null, loading: !mine, reload: useCallback(() => setAgain((n) => n + 1), []) }
}

export interface CheckState {
  /** The answer, with the draft it answers (`sig`). */
  answer: CheckAnswer | null
  sig: string | null
  error: string | null
  /** A newer draft waits for its check (debounce or request). */
  busy: boolean
  /** Ask again for the same draft now (after a failed check). */
  retry: () => void
}

/** The check of a draft, asked once the draft has stood still for CHECK_MS. A draft that is null (a problem found locally) is not sent. An answer to an older draft is dropped. A failed check stays until `retry` (or the next edit) asks again. */
export function useCheck(draft: Draft | null): CheckState {
  const [again, setAgain] = useState(0)
  const [st, setSt] = useState<{ answer: CheckAnswer | null; sig: string | null; error: string | null }>({ answer: null, sig: null, error: null })
  const seq = useRef(0)
  const deb = useRef<Debounce<Draft> | null>(null)
  if (!deb.current) {
    deb.current = new Debounce<Draft>(CHECK_MS, (d) => {
      const n = ++seq.current
      const sig = draftSig(d)
      sendJson<CheckAnswer>('POST', '/api/v1/tests/check', { draft: d })
        .then((a) => { if (seq.current === n) setSt({ answer: a, sig, error: null }) })
        .catch((e: unknown) => { if (seq.current === n) setSt({ answer: null, sig, error: msg(e) }) })
    })
  }
  const sig = draft ? draftSig(draft) : null
  useEffect(() => {
    if (!draft) {
      deb.current?.cancel()
      seq.current++
      return
    }
    deb.current?.push(draft)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig, again])
  useEffect(() => () => { deb.current?.cancel(); seq.current++ }, [])
  const retry = useCallback(() => {
    setSt((o) => ({ ...o, sig: null, error: null }))
    setAgain((n) => n + 1)
  }, [])
  return { ...st, busy: sig != null && st.sig !== sig, retry }
}

export function useTestsList(limit = 40): { tests: ListedTest[]; error: string | null; loaded: boolean; reload: () => void } {
  const [st, setSt] = useState<{ tests: ListedTest[]; error: string | null; loaded: boolean }>(() => {
    const k = listKeep.get(String(limit))
    return { tests: k ?? [], error: null, loaded: k != null }
  })
  const [again, setAgain] = useState(0)
  useEffect(() => {
    let dead = false
    const g = listKeep.begin(String(limit))
    getJson<{ tests: ListedTest[] }>(`/api/v1/tests?limit=${limit}`)
      .then((d) => { listKeep.put(String(limit), g, d.tests); if (!dead) setSt({ tests: d.tests, error: null, loaded: true }) })
      .catch((e: unknown) => { if (!dead) setSt((o) => ({ ...o, error: msg(e), loaded: true })) })
    return () => { dead = true }
  }, [limit, again])
  return { ...st, reload: useCallback(() => setAgain((n) => n + 1), []) }
}

export interface TestState {
  view: TestView | null
  /** The test could not be read at all (no view yet). */
  error: string | null
  notFound: boolean
  loaded: boolean
  reload: () => void
  /** After a good read, a later read failed ("Could not refresh (12:03): ..."); the last good view stays. */
  refreshError: string | null
  /** The test was read before and the server now says it is gone. */
  gone: boolean
  /** The page keeps reading this test (a timer is set). */
  polling: boolean
  /** An instance test that ended but whose copy or start confirmation did not arrive in the reads the page allows: it stopped asking. */
  gaveUp: boolean
}

const clockText = (d: Date): string => `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`

/** The wait after the n-th failed read in a row: 5 s, 10 s, 20 s ... up to 60 s. */
export const backoffMs = (fails: number): number => Math.min(60000, 5000 * 2 ** Math.max(0, fails - 1))

/** One test, read again as pollDelay says (2 s while one of This PC runs, 5 s for an instance's, fewer and slower once it ended and only its copy is awaited) while the page is visible. A failed read keeps the last good view, says so, and tries again after a growing wait; a 404 after a good read says the test is gone. */
export function useTestView(where: string, id: string): TestState {
  const [st, setSt] = useState<Omit<TestState, 'reload'>>(() => {
    const k = viewKeep.get(`${where}/${id}`)
    return { view: k ?? null, error: null, notFound: false, loaded: k != null, refreshError: null, gone: false, polling: false, gaveUp: false }
  })
  const viewRef = useRef<TestView | null>(st.view)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const seq = useRef(0)
  const fails = useRef(0)
  const tries = useRef(0)
  const read = useRef<(manual?: boolean) => void>(() => undefined)

  read.current = (manual = false) => {
    if (timer.current) clearTimeout(timer.current)
    timer.current = null
    const n = ++seq.current
    const wait = (ms: number) => { timer.current = setTimeout(() => read.current(), ms) }
    if (manual) tries.current = 0
    if (document.visibilityState === 'hidden') {
      wait(5000)
      return
    }
    const ck = `${where}/${id}`
    const g = viewKeep.begin(ck)
    getJson<TestView>(testPath(where, id))
      .then((v) => {
        viewKeep.put(ck, g, v)
        if (seq.current !== n) return
        viewRef.current = v
        fails.current = 0
        const d = pollDelay(v, tries.current)
        if (waitingForCopy(v)) tries.current++
        else tries.current = 0
        setSt({ view: v, error: null, notFound: false, loaded: true, refreshError: null, gone: false, polling: d != null, gaveUp: d == null && waitingForCopy(v) })
        if (d != null) wait(d)
      })
      .catch((e: unknown) => {
        if (seq.current !== n) return
        const had = viewRef.current
        if (e instanceof ApiError && e.status === 404) {
          viewKeep.dropIf(ck, g)
          setSt((o) => ({ ...o, view: o.view, error: had ? null : msg(e), notFound: !had, gone: !!had, refreshError: null, loaded: true, polling: false, gaveUp: false }))
          return
        }
        fails.current++
        // a settled test is not read again on its own after a failure (only a test that was being followed is)
        const again = !had || pollDelay(had, tries.current) != null
        setSt((o) => ({ ...o, view: o.view, error: had ? null : msg(e), notFound: false, loaded: true, refreshError: had ? `Could not refresh (${clockText(new Date())}): ${msg(e)}` : null, polling: again }))
        if (again) wait(backoffMs(fails.current))
      })
  }

  useEffect(() => {
    // the kept view of this test (back from another tab) is drawn at once and read again; another test's never is
    const k = viewKeep.get(`${where}/${id}`)
    viewRef.current = k ?? null
    fails.current = 0
    tries.current = 0
    setSt({ view: k ?? null, error: null, notFound: false, loaded: k != null, refreshError: null, gone: false, polling: false, gaveUp: false })
    read.current()
    const vis = () => { if (document.visibilityState === 'visible') read.current() }
    document.addEventListener('visibilitychange', vis)
    return () => {
      seq.current++
      if (timer.current) clearTimeout(timer.current)
      document.removeEventListener('visibilitychange', vis)
    }
  }, [where, id])

  return { ...st, reload: useCallback(() => read.current(true), []) }
}

/** The Pick downloads this page started, by the column's key: a Pick panel opened again while a copy runs follows that copy instead of offering a second one. */
const startedDownloads = new Map<string, string>()
export const forgetDownloads = (): void => startedDownloads.clear()

export interface DownloadHook {
  state: DownloadState | null
  /** Why the copy cannot be followed (or failed to start); null while it runs, or when it ended well or badly (`state.error`). */
  error: string | null
  start: () => void
  busy: boolean
}

/** The Pick download of an instance's file: started, then asked every 700 ms until it is done or failed. `key` names the column; a copy started from this page earlier is followed again on open. A lost copy (404, or five failed reads) leaves `error` and no running state: start again. */
export function useDownload(key: string, where: string, id: string, cid: string): DownloadHook {
  const [state, setState] = useState<DownloadState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const dead = useRef(false)
  const follow = useCallback((did: string, fails = 0, resumed = false) => {
    getJson<DownloadState>(`/api/v1/tests/downloads/${encodeURIComponent(did)}`)
      .then((d) => {
        if (dead.current) return
        setState(d)
        if (d.state === 'running') timer.current = setTimeout(() => follow(did, 0, resumed), 700)
        else setBusy(false)
      })
      .catch((e: unknown) => {
        if (dead.current) return
        if (e instanceof ApiError && e.status === 404) {
          startedDownloads.delete(key)
          setState(null)
          setError(resumed ? null : 'The Trainer no longer knows this copy. Start it again.')
          setBusy(false)
          return
        }
        if (fails >= 4) { setState(null); setError(`The copy could not be followed: ${msg(e)}`); setBusy(false); return }
        timer.current = setTimeout(() => follow(did, fails + 1, resumed), 1500)
      })
  }, [key])
  useEffect(() => {
    dead.current = false
    const did = startedDownloads.get(key)
    if (did) { setBusy(true); follow(did, 0, true) }
    return () => { dead.current = true; if (timer.current) clearTimeout(timer.current) }
  }, [key, follow])
  const start = useCallback(() => {
    if (timer.current) clearTimeout(timer.current)
    setBusy(true)
    setError(null)
    setState(null)
    sendJson<DownloadState>('POST', testPath(where, id, `/pick/${encodeURIComponent(cid)}/download`), { confirm: true })
      .then((d) => {
        if (dead.current) return
        startedDownloads.set(key, d.id)
        setState(d)
        if (d.state === 'running') timer.current = setTimeout(() => follow(d.id), 700)
        else setBusy(false)
      })
      .catch((e: unknown) => { if (!dead.current) { setError(msg(e)); setBusy(false) } })
  }, [follow, key, where, id, cid])
  return { state, error, start, busy }
}
