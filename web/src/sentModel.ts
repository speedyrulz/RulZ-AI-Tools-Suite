// Send to (docs/send-to-contract.md, docs/new-ui-contract.md "Send to"): folders that other RulZ apps handed over through
// the launcher wait in the server's inbox. This is the page's side: read the inbox, take a folder as a dataset (the
// draft's datasets get it ADDED, nothing else changes), or dismiss it. The first answer counts for every tab and both UIs:
// the server takes the entry out of the inbox before it adds anything, so a second click finds it gone.
import { useEffect, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { datasetsChanged, draftStore } from './trainData'
import { tickDataset } from './trainModel'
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
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())
const same = (a: SentState, b: SentState) => JSON.stringify(a) === JSON.stringify(b)

/** Read the inbox now. A failed read keeps what the page shows (the server may be restarting). */
export async function readSent(): Promise<SentState> {
  try {
    const next = await getJson<SentState>('/api/v1/sendto')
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
  emit()
}

/** The inbox, read every 2 seconds while the page is in view (and at once when it comes back into view). A server
 * without Send to, a PC without a launcher and a page that is not on this PC all answer an empty inbox: nothing shows. */
export function useSentFolders(): SentEntry[] {
  const [, force] = useState(0)
  useEffect(() => {
    const on = () => force((n) => n + 1)
    listeners.add(on)
    void readSent()
    const tick = () => { if (!document.hidden) void readSent() }
    const timer = setInterval(tick, POLL_MS)
    document.addEventListener('visibilitychange', tick)
    return () => {
      listeners.delete(on)
      clearInterval(timer)
      document.removeEventListener('visibilitychange', tick)
    }
  }, [])
  return state.local ? state.inbox : []
}

const textOf = (e: unknown, fallback: string): string => (e instanceof ApiError || e instanceof Error ? e.message : fallback)

interface UseAnswer { ok: boolean; added: string; message: string }

/**
 * Use as dataset. The draft is loaded first (so the folder can be ticked into it), then the server takes the entry and adds
 * the folder to its list as Add a folder does; the page then ADDS the folder to the datasets ticked in the draft (the other
 * ones and every other setting stay as they are) and shows the Train page. A refusal (the datasets folder itself) is the
 * app's own text and the entry stays, to be dismissed; a folder another window already took is said so.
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
    const r = await sendJson<UseAnswer>('POST', `/api/v1/sendto/inbox/${encodeURIComponent(entry.id)}/use`, {})
    draftStore.set('datasets', tickDataset(draftStore.valueOf('datasets'), r.added, draftStore.current()?.values.resolutions))
    await draftStore.flush()
    datasetsChanged()
    navigate(TRAIN_HREF)
    toast(r.message)
    return true
  } catch (e) {
    if (e instanceof ApiError && e.code === 'gone') toast(e.message, 'info')
    else toast(textOf(e, 'The folder could not be added'), 'error')
    return false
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
