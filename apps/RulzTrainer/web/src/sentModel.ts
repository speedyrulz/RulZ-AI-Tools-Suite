// Send to (docs/send-to-contract.md, docs/new-ui-contract.md "Send to"): folders that other RulZ apps handed over through
// the launcher wait in the server's inbox. This is the page's side: read the inbox, take a folder as a dataset (the
// draft's datasets get it ADDED, nothing else changes), or dismiss it. The first answer counts for every tab and both UIs:
// the server takes the entry out of the inbox before it adds anything, so a second click finds it gone.
import { useEffect, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { datasetsChanged, draftStore } from './trainData'
import { normPath, tickDataset } from './trainModel'
import { navigate } from './nav'
import { toast } from './toast'

export interface SentEntry {
  id: string
  sender: string
  /** The sending app's name ("RulZ Training Captioner"). */
  from: string
  /** The folder, or null for a hand-over that failed its check (then `problem` says why). */
  path: string | null
  problem: string | null
}

export interface SentState {
  local: boolean
  receiving: boolean
  inbox: SentEntry[]
  version: number
}

export const POLL_MS = 2000
export const TRAIN_HREF = '/app/train'
const EMPTY: SentState = { local: false, receiving: false, inbox: [], version: 0 }

/** The line a page shows for an entry. */
export function sentText(e: SentEntry): string {
  return e.path ? `Folder sent from ${e.from}: ${e.path}` : (e.problem ?? '')
}

let state: SentState = EMPTY
/** Reads are numbered: an answer that lands after a newer read's answer is older news and is dropped. */
let readsStarted = 0
let readsApplied = 0
/** The server answered (once): `state.receiving` is then what it said, not the empty start. */
let heard = false
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())
const same = (a: SentState, b: SentState) => JSON.stringify(a) === JSON.stringify(b)

/** Read the inbox now. A failed read keeps what the page shows (the server may be restarting). */
export async function readSent(): Promise<SentState> {
  const n = ++readsStarted
  try {
    const next = await getJson<SentState>('/api/v1/sendto')
    if (n < readsApplied) return state // (a newer read was answered first: this one would bring back a line that is gone)
    readsApplied = n
    heard = true
    if (!same(state, next)) {
      state = next
      emit()
    }
  } catch {
    // (kept as it was)
  }
  return state
}

/** For tests: forget what was read. */
export function forgetSent(): void {
  state = EMPTY
  heard = false
  readsApplied = readsStarted
  emit()
}

/** The inbox, read every 2 seconds while the page is in view (and at once when it comes back into view). A server
 * without Send to, a PC without a launcher and a page that is not on this PC all answer an empty inbox: nothing shows.
 * A server that says `receiving: false` (a vast.ai instance, Linux) is not asked again every 2 seconds: only when the
 * page comes back into view. */
export function useSentFolders(): SentEntry[] {
  const [, force] = useState(0)
  useEffect(() => {
    const on = () => force((n) => n + 1)
    listeners.add(on)
    void readSent()
    const tick = () => { if (!document.hidden && !(heard && !state.receiving)) void readSent() }
    const seen = () => { if (!document.hidden) void readSent() }
    const timer = setInterval(tick, POLL_MS)
    document.addEventListener('visibilitychange', seen)
    return () => {
      listeners.delete(on)
      clearInterval(timer)
      document.removeEventListener('visibilitychange', seen)
    }
  }, [])
  return state.local ? state.inbox : []
}

const textOf = (e: unknown, fallback: string): string => (e instanceof ApiError || e instanceof Error ? e.message : fallback)

interface UseAnswer { ok: boolean; added: string; message: string }

/** The words when the folder joined the server's dataset list but the tick in the draft was not saved. */
export function inListText(rel: string): string {
  return `${rel} is in the dataset list, but it could not be ticked for the next run. Tick it on the Train page.`
}

const ticked = (rows: unknown, path: string): boolean =>
  Array.isArray(rows) && rows.some((r) => normPath(String((r as { path?: unknown })?.path ?? '')) === normPath(path))

/**
 * Use as dataset. The draft is loaded first (so the folder can be ticked into it), then the server takes the entry and adds
 * the folder to its list as Add a folder does; the page then ADDS the folder to the datasets ticked in the draft (the other
 * ones and every other setting stay as they are) and shows the Train page. A refusal (the datasets folder itself) is the
 * app's own text and the entry stays, to be dismissed; a folder another window already took is said so. Once the server has
 * added the folder nothing says "could not be added": when the tick was not saved (the draft's change failed) the page says
 * the folder is in the list and to tick it on the Train page, and still shows that page.
 * Returns true when the folder went in.
 */
export async function useAsDataset(entry: SentEntry): Promise<boolean> {
  if (!entry.path) return false
  await draftStore.load()
  const d = draftStore.current()
  if (!d) {
    toast('The settings could not be read, so the folder was not added. Try again in a moment.', 'error')
    return false
  }
  try {
    let r: UseAnswer
    try {
      r = await sendJson<UseAnswer>('POST', `/api/v1/sendto/inbox/${encodeURIComponent(entry.id)}/use`, {})
    } catch (e) {
      if (e instanceof ApiError && e.code === 'gone') toast(e.message, 'info')
      else toast(textOf(e, 'The folder could not be added'), 'error')
      return false
    }
    // the folder is in the server's list from here on
    let saved = false
    try {
      draftStore.set('datasets', tickDataset(draftStore.valueOf('datasets'), r.added, draftStore.current()?.values.resolutions))
      await draftStore.flush() // (resolves also when the draft's change failed: the draft the page holds then lacks the folder)
      saved = ticked(draftStore.current()?.values.datasets, r.added)
    } catch {
      saved = false
    }
    try { datasetsChanged() } catch { /* (a list that cannot redraw reads again by itself) */ }
    navigate(TRAIN_HREF)
    if (saved) toast(r.message)
    else toast(inListText(r.added), 'error')
    return true
  } finally {
    await readSent()
  }
}

/** Dismiss: drop the entry (also when another window already did). */
export async function dismissSent(entry: SentEntry): Promise<void> {
  try {
    await sendJson('POST', `/api/v1/sendto/inbox/${encodeURIComponent(entry.id)}/dismiss`, {})
  } catch (e) {
    toast(textOf(e, 'The line could not be dismissed'), 'error')
  } finally {
    await readSent()
  }
}
