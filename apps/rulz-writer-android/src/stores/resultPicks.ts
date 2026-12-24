import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelAction } from '@shared/novel'
import type { WritingJob } from '@shared/phone'
import type { PickState } from '../lib/partial'
import { retryNotes } from '../lib/savedNotes'
import { loadPref, savePref } from '../lib/native'
import { link } from '../lib/remote'
import { useSavedNotes } from './savedNotes'

// What the owner chose from AI results: the parts left out, and text typed over them, per job and alternative. Kept on
// the phone until the result is accepted or rejected. When the computer forgets the job first (it keeps jobs only while
// it runs, at most 50), text typed by hand stays as "Your kept text". Nothing is sent anywhere.

const PREF = 'resultPicks'
const WRITE_PAUSE_MS = 500
const RETRY_MS = 5000

/** The project and scene a result belongs to, by the names they have now. */
export interface PickPlace {
  projectId?: string
  sceneTitle?: string
}

export interface ResultPick extends PickState, PickPlace {
  computerId: string
  folder: string
  jobId: string
  /** Which alternative, from 0. */
  alt: number
  label: string
  action: NovelAction
  sceneId: string | null
  cursor: number
  selection: { from: number; to: number } | null
  /** The scene the result was written from. */
  original: string
  at: number
}

/** Text typed over a result that is gone. Only the owner deletes it. */
export interface KeptText extends PickPlace {
  id: string
  computerId: string
  folder: string
  jobId: string
  alt: number
  label: string
  sceneId: string | null
  text: string
  at: number
}

interface Stored {
  picks: Record<string, ResultPick>
  kept: Record<string, KeptText>
}

interface ResultPicksStore extends Stored {
  /** Resolves once the stored choices have been read, or could not be (they are tried again at the next write). */
  ready: () => Promise<void>
  /** Writes now what is not written yet. */
  flush: () => Promise<void>
  /** Which parts are left out. Does nothing while there is text typed over them. */
  setOff: (job: WritingJob, alt: number, original: string, off: number[], of: number, place: PickPlace) => void
  /** The text typed over the new text; undefined goes back to the parts. */
  setEdit: (job: WritingJob, alt: number, original: string, edit: string | undefined, place: PickPlace) => void
  /** The result was accepted or rejected (or its card closed): its choices go. */
  drop: (jobId: string) => void
  /** One alternative was accepted, with this text typed over it: text typed in the others is kept, the rest goes. */
  accepted: (jobId: string, alt: number, typed?: string) => void
  /** The computer answered which jobs it has in a folder. `has`: the job is listed, or reached the phone since it was asked. */
  listed: (computerId: string, folder: string, has: (jobId: string) => boolean) => Promise<void>
  deleteKept: (id: string) => void
}

/** The computer the jobs on screen come from. */
export const pickComputer = (): string => link.computerId ?? ''
export const pickKey = (computerId: string, jobId: string, alt: number): string => [computerId, jobId, alt].join('\n')

/** Text typed by hand that would be lost with the choice. */
export const typedText = (p: PickState | undefined): string => (p?.edit?.trim() ? p.edit : '')

/** The stored value was read. While it can't be, nothing is written: that would replace choices never seen. */
let known = false
let reading: Promise<void> | null = null
let timer: ReturnType<typeof setTimeout> | null = null
let changed = false
let told = false
let writing: Promise<void> = Promise.resolve()
/**
 * Jobs accepted or rejected while the stored choices could not be read: those must not come back. True: text typed in
 * them was never on screen, so it is kept.
 */
const goneJobs = new Map<string, boolean>()
const jobKey = (computerId: string, jobId: string): string => `${computerId}\n${jobId}`

/** Adds the text typed in a choice to the kept texts (in place), never over another one. */
function keepText(kept: Record<string, KeptText>, p: ResultPick): void {
  const text = typedText(p)
  if (!text) return
  const key = pickKey(p.computerId, p.jobId, p.alt)
  let id = key
  for (let n = 2; id in kept; n++) id = `${key}\n${n}`
  const { computerId, folder, projectId, jobId, alt, label, sceneId, sceneTitle, at } = p
  kept[id] = { id, computerId, folder, ...(projectId !== undefined ? { projectId } : {}), jobId, alt, label, sceneId, ...(sceneTitle !== undefined ? { sceneTitle } : {}), text, at }
}

async function read(): Promise<void> {
  let failed = false
  const onTrouble = (why: string): void => {
    if (why === 'failed') failed = true
    else toast.error('Some of the text you typed for AI results is damaged and could not be read. It was put aside on the phone, not deleted.')
  }
  const stored = await loadPref<Stored | null>(PREF, null, onTrouble, (v) => sanitizePicks(v))
  if (failed) {
    timer ??= setTimeout(() => void useResultPicks.getState().flush(), RETRY_MS)
    return
  }
  known = true
  if (stored) useResultPicks.setState((now) => merged(stored, now))
  goneJobs.clear()
}

/** What was read from the phone joined with what was done before it could be read. No typed text gets lost in it. */
function merged(stored: Stored, now: Stored): Stored {
  const picks: Record<string, ResultPick> = {}
  const kept = { ...stored.kept }
  for (const [key, p] of Object.entries(stored.picks)) {
    const gone = goneJobs.get(jobKey(p.computerId, p.jobId))
    const newer = now.picks[key]
    if (gone === undefined && !newer) picks[key] = p
    else if (gone || (newer && typedText(newer) !== typedText(p))) keepText(kept, p)
  }
  for (const k of Object.values(now.kept)) {
    let id = k.id
    for (let n = 2; id in kept; n++) id = `${k.id}\n${n}`
    kept[id] = { ...k, id }
  }
  if (Object.keys(kept).length > Object.keys(stored.kept).length || goneJobs.size) note()
  return { picks: { ...picks, ...now.picks }, kept }
}

/** Something is to be written. */
function note(pause = WRITE_PAUSE_MS): void {
  changed = true
  timer ??= setTimeout(() => void useResultPicks.getState().flush(), pause)
}

/** It could not be read or written: tried again, and the owner is told once when typed text is at stake. */
function trouble(): void {
  const { picks, kept } = useResultPicks.getState()
  if (!told && (Object.values(picks).some(typedText) || Object.keys(kept).length > 0)) {
    told = true
    toast.error('The phone could not keep the text you changed in an AI result. It is tried again. Until then, keep the app open or copy the text.')
  }
  note(RETRY_MS)
}

export const useResultPicks = create<ResultPicksStore>((set, get) => {
  const change = (job: WritingJob, alt: number, original: string, place: PickPlace, state: (p: ResultPick | undefined) => PickState): void => {
    const computerId = pickComputer()
    const key = pickKey(computerId, job.id, alt)
    const before = get().picks[key]
    const { off, of, edit } = state(before)
    const { [key]: _old, ...others } = get().picks
    if (!off.length && edit === undefined) {
      // As the computer made it: there is nothing to remember.
      if (!before) return
      set({ picks: others })
      return note()
    }
    const { folder, id: jobId, label, request } = job
    const { projectId = before?.projectId, sceneTitle = before?.sceneTitle } = place
    const next: ResultPick = {
      computerId,
      folder,
      ...(projectId !== undefined ? { projectId } : {}),
      jobId,
      alt,
      label,
      action: request.action,
      sceneId: request.sceneId,
      ...(sceneTitle !== undefined ? { sceneTitle } : {}),
      cursor: request.cursor,
      selection: request.selection,
      original,
      off,
      of,
      ...(edit !== undefined ? { edit } : {}),
      at: Date.now()
    }
    set({ picks: { ...others, [key]: next } })
    note()
  }

  /** Takes choices away. Typed text stays as kept text where `keep` says so. */
  const settle = (which: (p: ResultPick) => boolean, keep: (p: ResultPick) => boolean): void => {
    const hit = Object.entries(get().picks).filter(([, p]) => which(p))
    if (!hit.length) return
    const picks = { ...get().picks }
    const kept = { ...get().kept }
    for (const [key, p] of hit) {
      delete picks[key]
      if (keep(p)) keepText(kept, p)
    }
    set({ picks, kept })
    note(0)
  }

  return {
    picks: {},
    kept: {},

    ready: async () => {
      if (!known) await (reading ??= read().finally(() => (reading = null)))
    },

    flush: async () => {
      if (timer) clearTimeout(timer)
      timer = null
      await get().ready()
      if (!known && changed) trouble()
      if (!known || !changed) return writing
      changed = false
      // One write at a time, so an older one never lands after a newer one.
      writing = writing.then(async () => {
        const { picks, kept } = get()
        if ((await savePref(PREF, { picks, kept })) === false) trouble()
        else told = false
      })
      return writing
    },

    setOff: (job, alt, original, off, of, place) =>
      change(job, alt, original, place, (p) => (p?.edit !== undefined ? p : { off: [...off].sort((a, b) => a - b), of })),

    setEdit: (job, alt, original, edit, place) => change(job, alt, original, place, (p) => ({ off: p?.off ?? [], of: p?.of ?? 0, edit })),

    drop: (jobId) => {
      const computerId = pickComputer()
      if (!known && !goneJobs.has(jobKey(computerId, jobId))) goneJobs.set(jobKey(computerId, jobId), false)
      settle((p) => p.computerId === computerId && p.jobId === jobId, () => false)
    },

    accepted: (jobId, alt, typed) => {
      const computerId = pickComputer()
      if (!known) goneJobs.set(jobKey(computerId, jobId), true)
      settle((p) => p.computerId === computerId && p.jobId === jobId, (p) => p.alt !== alt)
      // The computer forgot the job while its text was being saved: that text is in the scene now. (Any other is not.)
      for (const k of Object.values(get().kept)) if (k.computerId === computerId && k.jobId === jobId && k.alt === alt && k.text === typed) get().deleteKept(k.id)
    },

    listed: async (computerId, folder, has) => {
      const at = Date.now()
      // Decided now: the jobs on the phone can be others by the time the stored choices have been read.
      const here = new Set(Object.values(get().picks).filter((p) => has(p.jobId)).map((p) => p.jobId))
      await get().ready()
      settle((p) => p.computerId === computerId && p.folder === folder && p.at <= at && !here.has(p.jobId) && !has(p.jobId), () => true)
      // The notes typed for Retry too: their card is gone.
      await useSavedNotes.getState().ready()
      const notes = retryNotes(useSavedNotes.getState().drafts).filter((n) => n.computerId === computerId && n.folder === folder && !has(n.jobId))
      if (!notes.length) return
      const kept = { ...get().kept }
      for (const { key, computerId, folder, jobId, sceneId, label, text } of notes) {
        // (Kept before, when the app was closed in between.)
        if (text.trim() && kept[key]?.text !== text) kept[key] = { id: key, computerId, folder, jobId, alt: -1, label: `Note for Retry, ${label}`, sceneId, text, at: Date.now() }
      }
      set({ kept })
      note(0)
      await get().flush()
      // Let go only once it is safe under the kept texts; else the next listing tries again.
      if (known && !changed) for (const n of notes) useSavedNotes.getState().setDraft(n.key, undefined)
    },

    deleteKept: (id) => {
      const { [id]: _deleted, ...kept } = get().kept
      set({ kept })
      note(0)
    }
  }
})

/** The kept texts of a project, newest first. A project is told by its id where that is known, else by its folder. */
export function keptFor(kept: Record<string, KeptText>, computerId: string, folder: string | undefined, projectId: string | undefined): KeptText[] {
  if (!folder) return []
  return Object.values(kept)
    .filter((k) => k.computerId === computerId && (k.projectId !== undefined && projectId !== undefined ? k.projectId === projectId : k.folder === folder))
    .sort((a, b) => b.at - a.at)
}

// ---- reading what was stored ---------------------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const isText = (v: unknown): v is string => typeof v === 'string'
const isNumber = (v: unknown): v is number => typeof v === 'number'
const isMaybeText = (v: unknown): boolean => v === undefined || isText(v)
const isPlaced = (v: Record<string, unknown>): boolean =>
  isText(v.computerId) && isText(v.folder) && isText(v.jobId) && isNumber(v.alt) && isText(v.label) && (v.sceneId === null || isText(v.sceneId)) && isMaybeText(v.projectId) && isMaybeText(v.sceneTitle) && isNumber(v.at)
const isPick = (v: unknown): boolean => isObject(v) && isPlaced(v) && isText(v.original) && Array.isArray(v.off) && v.off.every(isNumber) && isNumber(v.of) && isMaybeText(v.edit)
const isKept = (v: unknown): boolean => isObject(v) && isPlaced(v) && isText(v.id) && isText(v.text)

/** The usable part of a stored value, and whether all of it was. */
export function sanitizePicks(value: unknown): { value: Stored; sound: boolean } {
  let sound = isObject(value)
  const part = <T>(map: unknown, ok: (v: unknown) => boolean): Record<string, T> => {
    if (!isObject(map)) {
      sound = false
      return {}
    }
    const good = Object.entries(map).filter(([, v]) => ok(v))
    if (good.length !== Object.keys(map).length) sound = false
    return Object.fromEntries(good) as Record<string, T>
  }
  const v = isObject(value) ? value : {}
  const stored: Stored = { picks: part<ResultPick>(v.picks, isPick), kept: part<KeptText>(v.kept, isKept) }
  return { value: stored, sound }
}
