// The Datasets place and the dataset page: reads and the actions that change the list (phase 5).
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { askUntilRead } from './askUntilRead'
import { draftStore } from './trainData'
import { PAGE_SIZE, dsPath, errText, picturesPath, tick, type DatasetItem, type DatasetList, type Job, type LookData, type PicturesAnswer, type ShowFilter } from './datasetModel'
import { JobStore, UploadStore, type AsideState, type AsideStore, type UploadItem } from './datasetStore'
import { KeptCache } from './kept'

// ---------------------------------------------------------------- the list

export interface DatasetListState {
  list: DatasetItem[] | null
  root: string
  error: string | null
  loading: boolean
  reload: () => void
  /** Create under the Datasets folder: the new dataset's id, or an error text. */
  create: (name: string) => Promise<{ id?: string; error?: string }>
  /** Add a folder (or a draft-only row) to the list. */
  add: (path: string) => Promise<{ id?: string; error?: string }>
  /** Take a registry folder out of the list (the folder stays on disk). */
  unlist: (id: string) => Promise<string | null>
}

/** The last list read: back on the page it is drawn at once and read again. A change made here (create, add, unlist) is kept too. */
const listKeep = new KeptCache<{ list: DatasetItem[]; root: string }>()
const LIST_KEY = 'list'
const lookKeep = new KeptCache<LookData>()
const picsKeep = new KeptCache<PicturesAnswer>()

/** Tests: forget what the dataset pages keep. */
export function forgetDatasetKeep(): void {
  listKeep.clear()
  lookKeep.clear()
  picsKeep.clear()
}

export function useDatasetList(): DatasetListState {
  const [st, setSt] = useState<{ list: DatasetItem[] | null; root: string; error: string | null; loading: boolean }>(() => {
    const k = listKeep.get(LIST_KEY)
    return k ? { list: k.list, root: k.root, error: null, loading: false } : { list: null, root: '', error: null, loading: true }
  })
  const seq = useRef(0)
  const alive = useRef(true)
  const take = useCallback((d: DatasetList) => {
    const list = d.datasets ?? []
    // an answer to a change (it carries no root) keeps the root read before
    const root = d.root ?? listKeep.get(LIST_KEY)?.root ?? ''
    listKeep.set(LIST_KEY, { list, root })
    setSt({ list, root: d.root ?? root, error: null, loading: false })
  }, [])
  const load = useCallback(() => {
    const n = ++seq.current
    const g = listKeep.begin(LIST_KEY)
    getJson<DatasetList>('/api/v1/datasets')
      .then((d) => {
        listKeep.put(LIST_KEY, g, { list: d.datasets ?? [], root: d.root ?? '' })
        if (alive.current && n === seq.current) setSt({ list: d.datasets ?? [], root: d.root ?? '', error: null, loading: false })
      })
      .catch((e: unknown) => { if (alive.current && n === seq.current) setSt((s) => ({ ...s, error: errText(e, 'The datasets could not be read'), loading: false })) })
  }, [take])
  useEffect(() => {
    alive.current = true
    load()
    const onFocus = () => load()
    window.addEventListener('focus', onFocus)
    return () => {
      alive.current = false
      window.removeEventListener('focus', onFocus)
    }
  }, [load])
  const change = useCallback(async (path: string, body: unknown): Promise<{ id?: string; error?: string }> => {
    try {
      const r = await sendJson<{ id: string; datasets?: DatasetItem[] }>('POST', path, body)
      seq.current++ // an older GET that is still out must not overwrite this answer
      if (r.datasets) take({ datasets: r.datasets })
      else load()
      return { id: r.id }
    } catch (e) {
      return { error: errText(e) }
    }
  }, [load, take])
  const create = useCallback((name: string) => change('/api/v1/datasets', { name }), [change])
  const add = useCallback((path: string) => change('/api/v1/datasets/add', { path }), [change])
  const unlist = useCallback(async (id: string): Promise<string | null> => {
    try {
      const r = await sendJson<{ datasets?: DatasetItem[] }>('POST', dsPath(id, '/unlist'))
      seq.current++
      if (r.datasets) take({ datasets: r.datasets })
      else load()
      // the server unticked it in the draft: the Train page's draft is read again
      void draftStore.load()
      return null
    } catch (e) {
      return errText(e)
    }
  }, [load, take])
  return { ...st, reload: load, create, add, unlist }
}

// ---------------------------------------------------------------- is this a viewer on the PC itself

interface LocalInfo {
  local: boolean
  native_dialog: boolean
}
let localPromise: Promise<LocalInfo> | null = null

/** Forget what was read (tests). */
export function forgetLocal(): void {
  localPromise = null
}

function readLocal(): Promise<LocalInfo> {
  localPromise ??= getJson<{ local?: boolean; native_dialog?: boolean }>('/api/v1/settings').then(
    (s) => ({ local: !!s.local, native_dialog: !!s.native_dialog }),
    (e: unknown) => {
      localPromise = null
      throw e
    }
  )
  return localPromise
}

/** Whether the native folder dialog is offered: `local` and `native_dialog` of the settings answer (as the Settings page). */
export function useLocalViewer(): LocalInfo {
  const [info, setInfo] = useState<LocalInfo>({ local: false, native_dialog: false })
  useEffect(() => askUntilRead(readLocal, setInfo), [])
  return info
}

/** The native folder dialog (the Settings page's route): the chosen path, '' when none, or an error text. */
export async function pickFolder(initial: string): Promise<{ path?: string; error?: string }> {
  try {
    const r = await sendJson<{ path?: string }>('POST', '/api/v1/settings/pick-folder', { initial })
    return { path: r.path ?? '' }
  } catch (e) {
    return { error: errText(e) }
  }
}

// ---------------------------------------------------------------- the pictures

export interface PicturesState {
  data: PicturesAnswer | null
  /** The clock tick at which the request for `data` was made (a save answered after it is newer than the data). */
  askedAt: number
  error: string | null
  loading: boolean
  reload: () => void
}

/** One page of pictures (24 at a time) of those that pass the filter. A newer request wins; the page shown stays while the next one loads. */
export function usePictures(id: string, offset: number, enabled = true, q = '', show: ShowFilter = 'all'): PicturesState {
  const key = JSON.stringify([id, offset, q, show])
  // The kept page is drawn at once with askedAt 0: a caption box never takes its text (a save is always newer than it), and the
  // fresh read that follows is the one the boxes sync to.
  const [st, setSt] = useState<{ data: PicturesAnswer | null; askedAt: number; error: string | null; loading: boolean }>(() => {
    const k = enabled ? picsKeep.get(key) : undefined
    return { data: k ?? null, askedAt: 0, error: null, loading: true }
  })
  const seq = useRef(0)
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (!enabled) return
    const n = ++seq.current
    const ac = new AbortController()
    const askedAt = tick()
    const g = picsKeep.begin(key)
    setSt((s) => ({ ...s, loading: true }))
    getJson<PicturesAnswer>(picturesPath(id, offset, PAGE_SIZE, q, show), ac.signal)
      .then((d) => { picsKeep.put(key, g, d); if (n === seq.current) setSt({ data: d, askedAt, error: null, loading: false }) })
      .catch((e: unknown) => {
        if (ac.signal.aborted) return
        const gone = e instanceof ApiError && e.status === 404
        if (gone) picsKeep.dropIf(key, g)
        if (n !== seq.current) return
        setSt((s) => ({ ...s, data: gone ? null : s.data, error: errText(e, 'The pictures could not be read'), loading: false }))
      })
    return () => ac.abort()
  }, [id, offset, q, show, key, again, enabled])
  const reload = useCallback(() => setAgain((t) => t + 1), [])
  return { ...st, reload }
}

// ---------------------------------------------------------------- jobs

export interface JobHandle {
  job: Job | null
  /** Follow a job by its id (the answer of the call that started it). */
  track: (id: string) => void
  cancel: () => Promise<string | null>
  clear: () => void
}

/** Follow a JobStore (kept outside the page, or made for this component): the job it holds, and `onFinish` once when one ends. */
export function useJobStore(store: JobStore, onFinish?: (j: Job) => void): JobHandle {
  const job = useSyncExternalStore(store.subscribe, store.getSnapshot)
  const done = useRef(onFinish)
  done.current = onFinish
  useEffect(() => store.onFinish((j) => done.current?.(j)), [store])
  return { job, track: (id) => store.track(id), cancel: () => store.cancel(), clear: () => store.clear() }
}

/** A job of this component only (a copy, a download): polled every second while it runs. */
export function useJob(onFinish?: (j: Job) => void): JobHandle {
  const store = useRef<JobStore | null>(null)
  store.current ??= new JobStore()
  const h = useJobStore(store.current, onFinish)
  useEffect(() => () => store.current?.clear(), [])
  return h
}

// ---------------------------------------------------------------- upload

export interface UploadQueue {
  items: UploadItem[]
  add: (files: { name: string; size: number; slice(a: number, b: number): Blob }[]) => void
  resume: (key: number) => void
  cancel: (key: number) => void
  cancelAll: () => void
  clear: () => void
  busy: boolean
}

/** The upload queue of a dataset (kept outside the page): `onDone` runs when files arrived while this page is open. */
export function useUploads(store: UploadStore, onDone: () => void): UploadQueue {
  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot)
  useEffect(() => {
    store.setOnDone(onDone)
    return () => store.setOnDone(() => undefined)
  })
  // the same functions at every drawing, so a row of the list that did not change is not drawn again
  const calls = useMemo((): Omit<UploadQueue, 'items' | 'busy'> => ({ add: (f) => store.add(f), resume: (k) => store.resume(k), cancel: (k) => store.cancel(k), cancelAll: () => store.cancelAll(), clear: () => store.clear() }), [store])
  return { items: snap.items, busy: snap.busy, ...calls }
}

// ---------------------------------------------------------------- set aside

/** The queue of single-picture moves of a dataset (kept outside the page): `onDone` runs after each while this page is open. */
export function useAside(store: AsideStore, onDone: (refs: boolean) => void, onLeft: (name: string) => void): AsideState {
  const snap = useSyncExternalStore(store.subscribe, store.getSnapshot)
  useEffect(() => {
    store.setOnDone(onDone, onLeft)
    return () => store.setOnDone(() => undefined)
  })
  return snap
}

// ---------------------------------------------------------------- look

export function useLook(id: string, enabled: boolean, mode: 'face' | 'body' | null = null): { look: LookData | null; error: string | null; reload: () => void } {
  const key = `${id}|${mode ?? ''}`
  const [st, setSt] = useState<{ key: string; look: LookData | null; error: string | null }>(() => {
    const k = enabled ? lookKeep.get(key) : undefined
    return { key: k ? key : '', look: k ?? null, error: null }
  })
  const [again, setAgain] = useState(0)
  useEffect(() => {
    if (!enabled) return
    let dead = false
    const g = lookKeep.begin(key)
    getJson<LookData>(dsPath(id, mode ? `/look?mode=${mode}` : '/look'))
      .then((l) => { lookKeep.put(key, g, l); if (!dead) setSt({ key, look: l, error: null }) })
      .catch((e: unknown) => {
        const gone = e instanceof ApiError && e.status === 404
        if (gone) lookKeep.dropIf(key, g)
        if (!dead) setSt((s) => ({ key, look: !gone && s.key === key ? s.look : null, error: errText(e, 'The look scores could not be read') }))
      })
    return () => { dead = true }
  }, [id, enabled, mode, key, again])
  // what was read for another kind (or dataset) is not shown while this one loads
  const mine = st.key === key
  return { look: mine ? st.look : null, error: mine ? st.error : null, reload: useCallback(() => setAgain((t) => t + 1), []) }
}
