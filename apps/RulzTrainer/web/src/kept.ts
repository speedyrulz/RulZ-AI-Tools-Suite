// What a page keeps while another tab is open (the owner's "switching tabs and back shows Loading again and loses what was open").
// Two small tools, both module-level on purpose (they live as long as the browser tab; a reload starts clean):
//  - KeptCache: the last answer per key (a run id, a dataset id, an address), bounded, with a generation per key so an
//    answer that comes late from a page left behind never replaces a newer kept one (the pattern of useRunsList).
//  - useKept: a useState whose value is also kept per key, so what the person chose (a filter, a sub-view, a sort)
//    comes back when the page is shown again. No history entries; nothing is written for a key nobody uses.
// A hidden page is still unmounted (useLiveTopics relies on that): only these two maps remember.
import { useCallback, useState, type Dispatch, type SetStateAction } from 'react'
import { forgetBlocks } from './blockOpen'

export const KEEP_KEYS = 20

export class KeptCache<T> {
  private m = new Map<string, T>()
  private latest = new Map<string, number>()
  private counter = 0
  constructor(private max = KEEP_KEYS) {}

  /** The kept answer of a key (it becomes the newest), or undefined. */
  get(key: string): T | undefined {
    const v = this.m.get(key)
    if (v === undefined) return undefined
    this.m.delete(key)
    this.m.set(key, v)
    return v
  }

  /** A fetch for this key starts: its number. Only the newest number may `put`. */
  begin(key: string): number {
    const n = ++this.counter
    this.latest.delete(key)
    this.latest.set(key, n)
    while (this.latest.size > this.max * 3) this.latest.delete(this.latest.keys().next().value as string)
    return n
  }

  /** Keep an answer when its fetch is still the newest one for the key. */
  put(key: string, n: number, v: T): boolean {
    if (this.latest.get(key) !== n) return false
    this.store(key, v)
    return true
  }

  /** Keep a value now (a live event, an edit saved): it is newer than any fetch still on its way. */
  set(key: string, v: T): void {
    this.begin(key)
    this.store(key, v)
  }

  /** The thing is gone (a 404): nothing is kept, and an answer still on its way is dropped. */
  drop(key: string): void {
    this.begin(key)
    this.m.delete(key)
  }

  /** Is this fetch still the newest one for its key (nothing newer began, was set or dropped)? */
  current(key: string, n: number): boolean {
    return this.latest.get(key) === n
  }

  /** The thing is gone, said by the fetch numbered `n`: dropped only when that fetch is still the newest (a late 404 of a page left behind must not delete a newer answer). */
  dropIf(key: string, n: number): boolean {
    if (this.latest.get(key) !== n) return false
    this.m.delete(key)
    return true
  }

  clear(): void {
    this.m.clear()
    this.latest.clear()
    this.counter = 0
  }

  get size(): number {
    return this.m.size
  }

  private store(key: string, v: T): void {
    this.m.delete(key)
    this.m.set(key, v)
    while (this.m.size > this.max) this.m.delete(this.m.keys().next().value as string)
  }
}

const CHOICE_KEYS = 200
const choices = new Map<string, unknown>()

function readChoice<T>(key: string, init: T): T {
  return choices.has(key) ? (choices.get(key) as T) : init
}

function writeChoice(key: string, v: unknown): void {
  choices.delete(key)
  choices.set(key, v)
  while (choices.size > CHOICE_KEYS) choices.delete(choices.keys().next().value as string)
}

/** Tests: forget every kept choice. */
export function forgetChoices(): void {
  choices.clear()
  forgetBlocks()
}

/** What a page chose, kept per key: `useKept('runs:filter', NO_FILTER)`. Another key shows that key's choice (or `init`). */
export function useKept<T>(key: string, init: T): [T, Dispatch<SetStateAction<T>>] {
  const [st, setSt] = useState<{ key: string; v: T }>(() => ({ key, v: readChoice(key, init) }))
  let cur = st
  if (st.key !== key) {
    cur = { key, v: readChoice(key, init) }
    setSt(cur)
  }
  const set = useCallback<Dispatch<SetStateAction<T>>>((next) => {
    setSt((o) => {
      const v = typeof next === 'function' ? (next as (x: T) => T)(o.v) : next
      writeChoice(o.key, v)
      return { key: o.key, v }
    })
  }, [])
  return [cur.v, set]
}

/** Forget one kept choice (a page that wants a fresh start when something else changed). */
export function forgetChoice(key: string): void {
  choices.delete(key)
}
