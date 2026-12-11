// The Train page's calls that read or replace the whole draft: the config menu (docs/new-ui-contract.md, "Config files"),
// Run again and Continue ("From an old run"), and the one note the page shows for what such a call answered.
import { useSyncExternalStore } from 'react'
import { ApiError, runPath, sendJson } from './api'
import { isWarning } from './draftStore'
import { navigate } from './nav'
import { draftStore } from './trainData'
import { holdText, TRAIN_BASE } from './trainModel'
import type { Draft, LoadAnswer, Notice, QueueAgainAnswer, ToDraftAnswer } from './trainTypes'

// ---------------------------------------------------------------- one call on the draft

export type Call<T> = { ok: true; data: T } | { ok: false; status: number; code: string; message: string; body?: unknown }

const stop = (message: string): Call<never> => ({ ok: false, status: 0, code: 'local', message })

/**
 * POST a route that carries `{id, rev}` of the draft. What waits is sent first, and nothing is posted while an editor
 * holds text that was never sent. The answer's `draft` is taken. A 409 `rev` takes the draft it brings; with `fresh` the
 * call is made once more on it (a page that does not keep the draft, such as the Runs list, may hold an older rev).
 */
export async function draftCall<T>(path: string, extra: Record<string, unknown> = {}, o: { fresh?: boolean; adopt?: (data: unknown) => boolean; except?: string } = {}): Promise<Call<T>> {
  const held = () => {
    // (except: the control whose own text this call sends does not hold itself back)
    const unsent = { ...draftStore.getSnapshot().unsent }
    if (o.except) delete unsent[o.except]
    const hold = holdText(unsent)
    return hold ? stop(`${hold}.`) : null
  }
  const before = held()
  if (before) return before
  if (!(await draftStore.settle())) return stop('A change of yours could not be sent. Look at the setting, then try again.')
  const after = held()
  if (after) return after
  if (o.fresh) await draftStore.load()
  for (let attempt = 0; ; attempt++) {
    const d = draftStore.current()
    if (!d) return stop('The settings are not loaded yet.')
    const at = draftStore.startTick()
    try {
      const data = await sendJson<T>('POST', path, { id: d.id, rev: d.rev, ...extra })
      const next = (data as { draft?: Draft } | null)?.draft
      if (next && (!o.adopt || o.adopt(data))) draftStore.adoptFrom(next, at)
      return { ok: true, data }
    } catch (e) {
      if (!(e instanceof ApiError)) return stop(e instanceof Error ? e.message : 'The request failed.')
      if (e.status === 409 && e.code === 'rev') {
        const newer = (e.body as { draft?: Draft } | undefined)?.draft
        if (newer) draftStore.adoptFrom(newer, at)
        else await draftStore.load()
        if (o.fresh && attempt === 0) continue
        return { ok: false, status: 409, code: 'rev', message: 'The settings changed while you asked. Look at them, then try again.' }
      }
      return { ok: false, status: e.status, code: e.code, message: e.message, body: e.body }
    }
  }
}

// ---------------------------------------------------------------- the page's note

export interface NoteList {
  label: string
  keys: string[]
}

export interface PageNote {
  id: number
  tone: 'ok' | 'warn' | 'error'
  message: string
  lines: string[]
  lists: NoteList[]
  /** Undo is offered in the note (for 30 s after the replacement). */
  undo: boolean
}

export type NoteInput = Omit<PageNote, 'id' | 'undo'> & { undo?: boolean }

export const UNDO_MS = 30_000

let note: PageNote | null = null
let nextId = 1
let undoTimer: ReturnType<typeof setTimeout> | null = null
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

/** Show what a call answered, above the page, until it is dismissed; its Undo goes after 30 s. */
export function showNote(n: NoteInput): void {
  if (undoTimer != null) clearTimeout(undoTimer)
  undoTimer = null
  const id = nextId++
  note = { ...n, id, undo: !!n.undo }
  if (note.undo) {
    undoTimer = setTimeout(() => {
      undoTimer = null
      if (note && note.id === id && note.undo) {
        note = { ...note, undo: false }
        emit()
      }
    }, UNDO_MS)
  }
  emit()
}

export function dismissNote(): void {
  if (undoTimer != null) clearTimeout(undoTimer)
  undoTimer = null
  if (!note) return
  note = null
  emit()
}

export function currentNote(): PageNote | null {
  return note
}

export function useNote(): PageNote | null {
  return useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l) }, () => note)
}

const lineOf = (n: Notice) => n.message

/** What the answer's notices say: warnings make the note a warning. */
function fromNotices(list: Notice[] | undefined): { lines: string[]; warn: boolean } {
  const ns = list ?? []
  return { lines: ns.map(lineOf), warn: ns.some(isWarning) }
}

/** A Load or an upload: the classic sentence, the note about appended lines, the three key lists, the draft's notices. */
export function loadedNote(a: LoadAnswer, label: (key: string) => string): NoteInput {
  const names = (keys: string[]) => [...new Set(keys.map(label))]
  const lists: NoteList[] = []
  const l = a.loaded
  if (l.appended?.length) lists.push({ label: 'Added to the file', keys: names(l.appended) })
  if (l.defaults?.length) lists.push({ label: "Not in the file, so the app's value is used", keys: names(l.defaults) })
  if (l.ignored?.length) lists.push({ label: 'In the file, but not settings of this version', keys: names(l.ignored) })
  const n = fromNotices(a.draft?.notices)
  return { tone: n.warn ? 'warn' : 'ok', message: l.message, lines: [...(l.note ? [l.note] : []), ...n.lines], lists, undo: true }
}

// ---------------------------------------------------------------- config files

export interface SaveAnswer {
  saved: boolean
  path: string
  message: string
  /** Release 3b: the run-set file was not written or not removed (the config itself is saved either way). */
  notice?: string
}

/**
 * POST /draft/run-as once: one run or several seeds. A 409 ev brings the newer draft and says so (code 'rev'); the caller
 * sends again with the NEWEST text it has (runAsStore), so an older text is never written over a newer one. A 400 says what
 * is wrong with the seeds text.
 */
export function setRunAs(mode: 'one' | 'seeds', seeds: string): Promise<Call<{ draft: Draft }>> {
  return draftCall<{ draft: Draft }>('/api/v1/draft/run-as', { mode, seeds }, { except: 'run_as' })
}

export const configCalls = {
  load: (src: { path: string } | { name: string; text: string }) => draftCall<LoadAnswer>('/api/v1/draft/load', src),
  save: (path: string, replace: boolean) => draftCall<SaveAnswer>('/api/v1/draft/save', replace ? { path, replace: true } : { path }),
  reset: () => draftCall<{ draft: Draft; message: string }>('/api/v1/draft/reset'),
  undo: () => draftCall<{ draft: Draft }>('/api/v1/draft/undo'),
  fromClassic: () => draftCall<{ draft: Draft }>('/api/v1/draft/from-classic'),
  toClassic: () => draftCall<{ message: string }>('/api/v1/draft/to-classic')
}

/** The classic Download's file, after what waits was sent. Null when it can be fetched, else why not. */
export async function readyToDownload(): Promise<string | null> {
  const hold = holdText(draftStore.getSnapshot().unsent)
  if (hold) return `${hold}.`
  return (await draftStore.settle()) ? null : 'A change of yours could not be sent. Look at the setting, then try again.'
}

// ---------------------------------------------------------------- from an old run

/**
 * Run again or Continue: the run's settings in place of the draft, then the Train page with what the server said. Null
 * when it worked, else the text to show.
 */
export async function openRunInTrain(id: string, mode: 'again' | 'continue'): Promise<string | null> {
  const r = await draftCall<ToDraftAnswer>(runPath(id, '/to-draft'), { mode }, { fresh: true })
  if (!r.ok) return r.message
  const warnings = r.data.warnings ?? []
  showNote({ tone: warnings.length ? 'warn' : 'ok', message: r.data.message, lines: warnings.map((w) => w.message), lists: [], undo: true })
  navigate(TRAIN_BASE)
  return null
}

/** POST /runs/queue-again for the runs that can: this PC's queue. Throws the server's refusal of the body. */
export function queueAgain(ids: string[], seeds: string, experiment: string): Promise<QueueAgainAnswer> {
  return sendJson<QueueAgainAnswer>('POST', '/api/v1/runs/queue-again', { ids, seeds, experiment })
}
