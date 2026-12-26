// The window's data: what `window.flow` says, kept up to date by `flow.onChanged` (no polling), and handed to the screens.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Facts, FlowApi, FlowSettings, ItemView, Overview, RentalQuestion, Result, RunId, RunView } from '@shared/flow/window'
import { itemsKey, windowShown } from './model'
import { answerer, answerLocked, type Answered } from './rent'
import { Toasts } from './ui/parts'
import type { Load } from './workflow'

/** Puts a workflow's answers on the set-up screen (Use these settings again). */
export type SetDraft = (w: import('@shared/flow/run').Workflow) => void

type Change = { overview: boolean; run: RunId | null }

interface Data {
  flow: FlowApi
  overview: Load<Overview>
  facts: Facts | null
  settings: FlowSettings | null
  setSettings: (change: Partial<FlowSettings>) => Promise<void>
  reloadFacts: () => void
  subscribe: (l: (c: Change) => void) => () => void
  /**
   * Answers a question about a rented machine, with that question's own values. True when it was taken. It is locked at once,
   * also on another page, until the run shows that its runner took the answer.
   */
  answerRental: (view: RunView, q: RentalQuestion) => Promise<boolean>
  /** A question of this run was answered, and nothing newer is known of it yet. */
  answered: (view: RunView) => boolean
  /** Says that an action failed, in a toast that stays until it is dismissed. */
  fail: (text: string) => void
  /** Says that an action worked, the same way. */
  say: (text: string) => void
}

const Ctx = createContext<Data | null>(null)

export function useData(): Data {
  const d = useContext(Ctx)
  if (!d) throw new Error('useData outside FlowProvider')
  return d
}

const sentence = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'Something went wrong. Try again.')

export function FlowProvider({ flow, children }: { flow: FlowApi; children: ReactNode }): React.JSX.Element {
  const [overview, setOverview] = useState<Load<Overview>>({ state: 'loading' })
  const [facts, setFacts] = useState<Facts | null>(null)
  const [settings, setSettingsState] = useState<FlowSettings | null>(null)
  const [toasts, setToasts] = useState<{ id: number; text: string; ok?: boolean }[]>([])
  const listeners = useRef(new Set<(c: Change) => void>())
  const next = useRef(1)

  // an older answer never replaces a newer one, and nothing arrives after the provider is gone
  const seq = useRef(0)
  const loadOverview = useCallback(() => {
    const mine = ++seq.current
    flow.overview().then(
      (o) => {
        if (mine === seq.current) setOverview({ state: 'ready', data: o })
      },
      (e) => {
        if (mine === seq.current) setOverview((was) => (was.state === 'ready' ? was : { state: 'error', message: sentence(e) }))
      }
    )
  }, [flow])
  const reloadFacts = useCallback(() => {
    flow.facts().then(setFacts, () => undefined)
  }, [flow])

  useEffect(() => {
    loadOverview()
    reloadFacts()
    flow.settings().then(setSettingsState, () => undefined)
    const off = flow.onChanged((c) => {
      if (c.overview) loadOverview()
      // (nvidia-smi is not asked for a window nobody sees: coming back to the front reads the facts, below)
      if (windowShown(document.visibilityState)) reloadFacts()
      listeners.current.forEach((l) => l(c))
    })
    // the cards' free memory moves without a message: read it again when the window comes back to the front
    const back = (): void => {
      if (windowShown(document.visibilityState)) reloadFacts()
    }
    document.addEventListener('visibilitychange', back)
    window.addEventListener('focus', back)
    return () => {
      seq.current++
      off()
      document.removeEventListener('visibilitychange', back)
      window.removeEventListener('focus', back)
    }
  }, [flow, loadOverview, reloadFacts])

  const setSettings = useCallback(
    async (change: Partial<FlowSettings>) => {
      setSettingsState((s) => (s ? { ...s, ...change } : s))
      try {
        setSettingsState(await flow.setSettings(change))
      } catch (e) {
        setSettingsState(await flow.settings())
        setToasts((t) => [...t, { id: next.current++, text: sentence(e) }])
      }
    },
    [flow]
  )
  const subscribe = useCallback((l: (c: Change) => void) => {
    listeners.current.add(l)
    return () => void listeners.current.delete(l)
  }, [])
  const fail = useCallback((text: string) => setToasts((t) => [...t, { id: next.current++, text }]), [])

  const say = useCallback((text: string) => setToasts((t) => [...t, { id: next.current++, text, ok: true }]), [])

  // (kept here and not on the page of the run: a question that was answered stays answered when the user comes back to it)
  const [shownLocks, setShownLocks] = useState<Answered>({})
  const via = useRef({ flow, fail })
  useEffect(() => {
    via.current = { flow, fail }
  }, [flow, fail])
  // (made once: a second one would know nothing of the answers that are on their way)
  const [rentals] = useState(() => answerer((id, r) => via.current.flow.send(id, r), (why) => via.current.fail(typeof why === 'string' ? why : sentence(why)), (a) => setShownLocks(a)))
  const answerRental = rentals.answer
  // A runner that broke off before it took the answer must not leave the question locked. By then the page has read the run again.
  const liveNow = overview.state === 'ready' ? overview.data.live : null
  const worked = useRef<RunId | null>(null)
  useEffect(() => {
    const was = worked.current
    worked.current = liveNow
    const mark = was && rentals.locks()[was]
    if (was && mark && was !== liveNow) setTimeout(() => rentals.release(was, mark), 5000)
  }, [liveNow, rentals])
  const answered = useCallback((view: RunView) => answerLocked(shownLocks, view), [shownLocks])

  const value = useMemo<Data>(() => ({ flow, overview, facts, settings, setSettings, reloadFacts, subscribe, answerRental, answered, fail, say }), [flow, overview, facts, settings, setSettings, reloadFacts, subscribe, answerRental, answered, fail, say])
  return (
    <Ctx.Provider value={value}>
      {children}
      <Toasts list={toasts} onClose={(id) => setToasts((t) => t.filter((x) => x.id !== id))} />
    </Ctx.Provider>
  )
}

function useResult<T>(load: () => Promise<Result<T>>, deps: unknown[], watch: (c: Change) => boolean): { load: Load<T>; reload: () => void } {
  const { subscribe } = useData()
  const [state, setState] = useState<Load<T>>({ state: 'loading' })
  const tick = useRef(0)
  const fn = useRef(load)
  fn.current = load
  const run = useCallback(() => {
    const mine = ++tick.current
    fn.current().then(
      (r) => {
        if (mine !== tick.current) return
        setState('ok' in r ? { state: 'ready', data: r.ok } : { state: 'error', message: r.error })
      },
      (e) => {
        if (mine === tick.current) setState({ state: 'error', message: sentence(e) })
      }
    )
  }, [])
  const watching = useRef(watch)
  watching.current = watch
  useEffect(() => {
    setState({ state: 'loading' })
    run()
    const off = subscribe((c) => {
      if (watching.current(c)) run()
    })
    return () => {
      tick.current++
      off()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return { load: state, reload: run }
}

/** One run, reloaded when it changes. */
export function useRun(id: RunId): { load: Load<RunView>; reload: () => void } {
  const { flow } = useData()
  return useResult(() => flow.run(id), [flow, id], (c) => c.run === id || c.run === null)
}

/** The items of one step of a run. `view` is the run as the page has it: the items of a done step are read again only when it says something new about them. */
export function useItems(id: RunId, step: string | null, view: RunView | null): { load: Load<ItemView[]>; reload: () => void } {
  const { flow } = useData()
  const key = itemsKey(view, step)
  const settled = useRef(false)
  const r = useResult(
    () => (step === null ? Promise.resolve({ error: 'There is nothing to show for that step.' }) : flow.items(id, step)),
    [flow, id, step],
    (c) => c.run === null || (c.run === id && !settled.current)
  )
  // (items that could not be read are asked for again at every change)
  settled.current = key !== null && r.load.state === 'ready'
  const { reload } = r
  const last = useRef({ id, step, key })
  useEffect(() => {
    const was = last.current
    last.current = { id, step, key }
    // Another run or step is loaded by useResult itself. A key that comes for the first time may be newer than the items.
    if (was.id === id && was.step === step && was.key !== key) reload()
  }, [id, step, key, reload])
  return r
}
