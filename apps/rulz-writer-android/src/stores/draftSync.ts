import { useMemo } from 'react'
import { toast } from 'sonner'
import { create } from 'zustand'
import type { NovelSaveResult, NovelTextFile } from '@shared/novel'
import { draftKey, isEntryPath, isForeign, isNotSent, isOwnSave, isRefused, OTHER_PROJECT, parseDraftKey, sameText, withUnanswered, type Draft, type DraftNeeds } from '../lib/autosave'
import { isLocked, lockFile, lockKey } from '../lib/fileLock'
import { errorMessage } from '../lib/format'
import { entryPath, flatScenes, scenePath } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { GONE_ENTRY, GONE_SCENE } from '../lib/waiting'
import { allDrafts, draftAt, editorHolds, forgetDraftAt, hasDraftNow, loadDrafts, noteOnDraft, onLetGo, resyncEditors, useDrafts } from './editor'
import { countSave } from './goals'
import { currentComputer, linkedComputerId, useLink } from './link'
import { keepFile } from './offline'
import { useProject } from './project'
import { holdProjects, openProject as openOnComputer } from './projectUse'

// Sends the text that waits on this phone (the drafts, stores/editor.ts) once the computer can be reached: after a
// connection, after a project was opened, when an editor let go of a file, when the drafts could be read after all, and
// when a file that was gone is there again.
//
// The rules that keep a text from being lost, or written over something newer:
// - One draft at a time, and only the files no editor has: an editor sends its own.
// - The file's lock is held from the first read to the last answer. The editors hold it for their saves and wait for
//   it before they read a file, so a file is never sent by two at once.
// - A text is sent only over the text it was based on, or over an earlier text of the owner's whose answer was lost.
//   Anything else needs the owner, and nothing is sent.
// - It goes only to the computer and the project it was written for (the folder may hold another one by now), on the
//   connection the sending started on. After every wait the computer, the connection and the draft are looked at again.
// - A draft is forgotten only when the computer holds its text, and only if it is still the same draft.
// - A project is held open (stores/projectUse.ts) from the first request for it until the sending ends, however it ends.

/** A text that waits on this phone, for the list on the Projects page. */
export interface WaitingDraft {
  key: string
  folder: string
  path: string
  /** Title of the project, and of the scene or entry ('' when it was never known). */
  project: string
  name: string
  text: string
  savedAt: number
  /** waiting: sent at the next connection. sending: now. needs: the owner has to look at it; `reason` says why. */
  state: 'waiting' | 'sending' | 'needs'
  why?: DraftNeeds['why']
  reason: string
  /** Opening the file brings the text back. (Not for one found beside a newer text, or written in a project that is not in
   *  the folder any more: those can only be copied or thrown away.) */
  canOpen: boolean
}

interface DraftSyncStore {
  /** The key of the draft being sent right now. */
  sending: string | null
}
export const useDraftSync = create<DraftSyncStore>(() => ({ sending: null }))

const EARLIER = 'Found on this phone beside a newer text of the same file. Copy what you need from it, then throw it away.'
const OLD_FORMAT = 'Written with an older version of the app. Open it to go on with it.'
const CHANGED = 'It changed on your computer too. Open it to choose which text to keep.'

// ---- the connection --------------------------------------------------------------------------------------------------

/** The computer and the connection a run belongs to. */
interface Lease {
  computerId: string
  gen: number
}
/**
 * Counts changes of the link's state: every connection, and every lost one, is a new number. (Followed from the start,
 * so a listener that calls afterConnect() is always told after this one.)
 */
let linkGen = 0
link.onState(() => {
  linkGen++
})
const valid = (l: Lease): boolean => linkGen === l.gen && link.connected && linkedComputerId() === l.computerId && currentComputer()?.id === l.computerId

/** The connection or the computer is not the one the run started on: it stops, every draft stays. */
class Stopped extends Error {}

/** One request of a run. Throws Stopped when it got no answer, or when anything moved on meanwhile. */
async function ask<T>(l: Lease, fn: () => Promise<T>): Promise<T> {
  try {
    const r = await fn()
    if (!valid(l)) throw new Stopped()
    return r
  } catch (e) {
    if (!valid(l) || !isRefused(e)) throw new Stopped()
    throw e
  }
}

const NOT_OPEN = /not open/i
/**
 * The same for a request about a project's file: opened again, once, when something closed the project meanwhile.
 * `projectId`: what is in the folder then must still be that project; if not, the run stops (the next one tells).
 */
async function askOpen<T>(l: Lease, folder: string, projectId: string | undefined, fn: () => Promise<T>): Promise<T> {
  try {
    return await ask(l, fn)
  } catch (e) {
    if (!isRefused(e) || !NOT_OPEN.test(errorMessage(e))) throw e
  }
  const state = await ask(l, () => openOnComputer(folder))
  if (isForeign({ projectId }, state.project?.id)) throw new Stopped()
  return ask(l, fn)
}

// ---- one draft -------------------------------------------------------------------------------------------------------

const same = (a: Draft | undefined, b: Draft): boolean => !!a && a.text === b.text && a.baseHash === b.baseHash && a.savedAt === b.savedAt

/** How often a file that changes between its read and the save is read again before the owner is asked. */
const MAX_ROUNDS = 3

const refusal = (r: Exclude<NovelSaveResult, { ok: true }>): string => {
  switch (r.reason) {
    case 'journal':
      return 'The file has unsaved changes in the editor on your computer. Save or close it there, then try again.'
    case 'readOnly':
      return 'This file can’t be saved from here (it isn’t plain UTF-8 text).'
    case 'blocked':
      return 'The project is read-only on your computer because a file in it couldn’t be read.'
    case 'error':
      return r.error
    default:
      return 'The file kept changing on your computer. Try again in a moment.'
  }
}

/** Opens a project for this run, once: its id when it is open, or why the computer refused. */
interface Opened {
  id?: string
  refused?: string
}
type Opener = (folder: string) => Promise<Opened>

async function sendDraft(l: Lease, key: string, openProject: Opener): Promise<void> {
  const file = parseDraftKey(key)!
  const { folder, path } = file
  if (editorHolds(folder, path)) return
  const release = await lockFile(lockKey(l.computerId, folder, path))
  try {
    if (!valid(l)) throw new Stopped()
    // Looked at in the same step as the lock: from here on an editor that opens the file waits for this to end.
    if (editorHolds(folder, path)) return
    const found = draftAt(key)
    if (!found) return
    const draft: Draft = found
    const needs = async (why: DraftNeeds['why'], message: string): Promise<void> => {
      if (same(draftAt(key), draft)) await noteOnDraft(key, { needs: { why, message }, unanswered: draftAt(key)!.unanswered })
    }
    // Open from the phone's copy: it is being opened on the computer (a run follows), or the computer refused it.
    const project = useProject.getState()
    if (project.fromCopy && project.state?.folder === folder) {
      if (project.copyRefused) await needs('project', `Your computer couldn’t open the project: ${project.copyRefused}`)
      return
    }
    useDraftSync.setState({ sending: key })
    const { id, refused } = await openProject(folder)
    if (refused !== undefined) return await needs('project', `Your computer couldn’t open the project: ${refused}`)
    if (isForeign(draft, id)) {
      if (same(draftAt(key), draft)) await noteOnDraft(key, { needs: OTHER_PROJECT, unanswered: draftAt(key)!.unanswered })
      return
    }
    for (let round = 0; round < MAX_ROUNDS; round++) {
      if (!same(draftAt(key), draft)) return
      const before = draftAt(key)!.unanswered ?? []
      const disk: NovelTextFile = await askOpen(l, folder, draft.projectId ?? id, () => link.invoke('novel:readFile', folder, path))
      if (!same(draftAt(key), draft)) return
      // Looked at first: a file that is gone reads as empty text with an empty hash, which is nobody's text. (A scene
      // that never had a file is based on that, and may be sent. An entry is never made again by itself.)
      const gone = disk.hash === '' && (draft.baseHash !== '' || isEntryPath(path))
      if (gone) return await needs('gone', isEntryPath(path) ? GONE_ENTRY : GONE_SCENE)
      // Read with replacement characters: its text proves nothing, also when it looks like the draft's.
      if (disk.readOnly) return await needs('refused', refusal({ ok: false, reason: 'readOnly' }))
      if (disk.hash !== '' && sameText(disk.text, draft.text)) {
        forgetDraftAt(key)
        keepFile(l.computerId, folder, { ...disk, path }, draft.projectId ?? id)
        return
      }
      if (disk.hash !== draft.baseHash && !isOwnSave(before, disk.hash, disk.text)) return await needs('changed', CHANGED)
      // On the phone before the request goes out (as in the editor): if its answer is lost, the computer may hold this
      // text while the owner goes on writing.
      await noteOnDraft(key, { unanswered: withUnanswered(before, draft.text), needs: undefined })
      if (!valid(l)) throw new Stopped()
      if (!same(draftAt(key), draft)) return
      /** Nothing was written: the texts without an answer are those from before this save. */
      const takeBack = async (why?: DraftNeeds): Promise<void> => {
        if (same(draftAt(key), draft)) await noteOnDraft(key, { unanswered: before, needs: why })
      }
      let result: NovelSaveResult
      try {
        result = await askOpen(l, folder, draft.projectId ?? id, async () => {
          try {
            return await link.invoke('novel:saveFile', { folder, path, text: draft.text, baseHash: disk.hash, snapshot: true, refuseIfJournal: true })
          } catch (e) {
            if (isNotSent(e)) await takeBack()
            throw e
          }
        })
      } catch (e) {
        if (isRefused(e)) return await takeBack({ why: 'refused', message: errorMessage(e) })
        throw e
      }
      if (result.ok) {
        if (same(draftAt(key), draft)) forgetDraftAt(key)
        keepFile(l.computerId, folder, { path, text: draft.text, hash: result.hash }, draft.projectId ?? id)
        if (!isEntryPath(path)) countSave({ folder, path, text: draft.text, before: disk.text, applying: false })
        return
      }
      // "error" can come after writing: the text stays among those without an answer.
      if (result.reason === 'error') return await needs('refused', refusal(result))
      await takeBack(result.reason === 'conflict' && round < MAX_ROUNDS - 1 ? undefined : { why: 'refused', message: refusal(result) })
      // Changed between the read and the save: read it again.
      if (result.reason !== 'conflict') return
    }
  } catch (e) {
    // The read was refused (or opening the project again): the reason stays with the draft.
    if (!isRefused(e)) throw e
    const now = draftAt(key)
    if (now) await noteOnDraft(key, { unanswered: now.unanswered, needs: { why: 'refused', message: errorMessage(e) } })
  } finally {
    useDraftSync.setState({ sending: null })
    release()
  }
}

// ---- the run ---------------------------------------------------------------------------------------------------------

async function runOnce(hold: (folder: string) => void): Promise<void> {
  const computerId = currentComputer()?.id
  if (!computerId) return
  const l: Lease = { computerId, gen: linkGen }
  if (!valid(l)) return
  // Unreadable drafts are not "no drafts": nothing is known, and the next run reads them again.
  if (!(await loadDrafts())) return
  const opened = new Map<string, Opened>()
  const openProject: Opener = async (folder) => {
    const known = opened.get(folder)
    if (known) return known
    hold(folder)
    let now: Opened
    try {
      now = { id: (await ask(l, () => openOnComputer(folder))).project?.id }
    } catch (e) {
      if (!isRefused(e)) throw e
      now = { refused: errorMessage(e) }
    }
    opened.set(folder, now)
    return now
  }
  for (const [key] of allDrafts()) {
    if (!valid(l)) return
    const file = parseDraftKey(key)
    // Never sent by itself: a text for another computer, one whose computer is not known (the old format: it is offered
    // when its file is opened), and one found beside a newer text of the file.
    if (!file || file.computerId !== computerId || file.earlier) continue
    try {
      await sendDraft(l, key, openProject)
    } catch (e) {
      if (e instanceof Stopped) return
      throw e
    }
  }
}

let running: Promise<void> | null = null
let again = false

/** Sends what waits for the chosen computer. One run at a time; a call during a run makes it go round once more. */
export function sendDrafts(): Promise<void> {
  if (running) {
    again = true
    return running
  }
  running = (async () => {
    const projects = holdProjects()
    try {
      do {
        again = false
        await runOnce(projects.hold)
      } while (again)
    } catch {
      // Nothing is lost: every draft is where it was, and the next connection or opening tries again.
    } finally {
      // In the same step as the last look at `again`: a call after it starts a new run.
      running = null
      projects.release()
    }
  })()
  return running
}

/**
 * After every (re)connection: the computer let go of everything with the old one, so the open project is opened again,
 * then the open editors send what was typed (or pick up what changed), then the other waiting texts go. `between` runs
 * once the project is open again.
 */
export async function afterConnect(between?: () => Promise<void>): Promise<void> {
  const gen = linkGen
  const project = useProject.getState()
  if (project.listFromCopy) void project.loadList()
  await project.reopen(true)
  if (gen !== linkGen) return
  await between?.().catch(() => undefined)
  if (gen !== linkGen) return
  await resyncEditors()
  await sendDrafts()
}

/** Scenes and entries of a project, as paths. */
const pathsOf = (state: NonNullable<ReturnType<typeof useProject.getState>['state']>): Set<string> =>
  new Set([...flatScenes(state.outline).map((s) => scenePath(s.scene)), ...state.bible.map((e) => entryPath(e.id))])

let wired = false
/** Starts following the project (once), and reads the drafts for the screens. */
export function initDraftSync(): void {
  if (wired) return
  wired = true
  useProject.subscribe((s, prev) => {
    // Left before it was open on the computer: its texts waited for that (see sendDraft), and nothing else sends them.
    if (prev.fromCopy && s.state?.folder !== prev.state?.folder) void sendDrafts()
    if (!s.state || s.fromCopy || (s.state === prev.state && !prev.fromCopy)) return
    const opened = s.state.folder !== prev.state?.folder
    if (opened || prev.fromCopy) {
      void (async () => {
        // What the editors have open waited for the project too.
        if (prev.fromCopy) await resyncEditors()
        await sendDrafts()
      })()
      return
    }
    // A file that was gone is there again (restored from the trash): its text can go. (A scene that never had a file is
    // not known as gone: the computer refused its text because the scene was not in the outline.)
    const before = prev.state && pathsOf(prev.state)
    const now = pathsOf(s.state)
    const computerId = currentComputer()?.id
    const back = allDrafts().some(([key, d]) => {
      const f = parseDraftKey(key)
      const gone = d.needs?.why === 'gone' || (d.needs?.why === 'refused' && d.baseHash === '')
      return !!f && gone && f.computerId === computerId && f.folder === s.state!.folder && now.has(f.path) && !before?.has(f.path)
    })
    if (back) void sendDrafts()
  })
  // The same when its scene never left the outline: only the file was gone.
  link.on('novel:changed', (change) => {
    const computerId = currentComputer()?.id
    if (change.kind === 'text' && computerId && draftAt(draftKey(change.folder, change.path, computerId))?.needs?.why === 'gone') void sendDrafts()
  })
  // An editor sends its own text; what is left when it lets go of the file waits for nobody any more. Once per letting
  // go: a text the computer refuses is marked then, and does not start another run by itself. A file that was gone may
  // have been restored while the editor still had it, which nothing tells again.
  onLetGo((folder, path) => {
    const computerId = currentComputer()?.id
    const draft = computerId && draftAt(draftKey(folder, path, computerId))
    if (draft && (!draft.needs || draft.needs.why === 'gone') && link.connected) void sendDrafts()
  })
  // The drafts could be read only now: the run after the connection knew of none.
  useDrafts.subscribe((s, prev) => {
    if (s.loaded && !prev.loaded && link.connected) void sendDrafts()
  })
  void loadDrafts()
}

// ---- for the screens -------------------------------------------------------------------------------------------------

/** The texts that wait for the chosen computer, of all projects, the newest first. */
export function waitingDrafts(): WaitingDraft[] {
  const computerId = currentComputer()?.id
  const { sending } = useDraftSync.getState()
  if (!computerId) return []
  const list: WaitingDraft[] = []
  for (const [key, d] of allDrafts()) {
    const f = parseDraftKey(key)
    if (!f || (f.computerId !== computerId && f.computerId !== '')) continue
    const other = d.needs?.otherProject === true
    const note = f.earlier && !other ? EARLIER : f.computerId === '' ? OLD_FORMAT : d.needs?.message
    list.push({
      key,
      folder: f.folder,
      path: f.path,
      project: d.project ?? '',
      name: d.name ?? '',
      text: d.text,
      savedAt: d.savedAt,
      state: sending === key ? 'sending' : note !== undefined ? 'needs' : 'waiting',
      why: d.needs?.why,
      reason: note ?? '',
      canOpen: !f.earlier && !other
    })
  }
  return list.sort((a, b) => b.savedAt - a.savedAt)
}

/** waitingDrafts(), kept up to date. */
export function useWaitingDrafts(): WaitingDraft[] {
  const version = useDrafts((s) => s.version)
  const sending = useDraftSync((s) => s.sending)
  const currentId = useLink((s) => s.currentId)
  // eslint-disable-next-line react-hooks/exhaustive-deps -- what waitingDrafts() reads
  return useMemo(() => waitingDrafts(), [version, sending, currentId])
}

/** Whether a scene or entry has text on this phone that the chosen computer does not have (also while it is open). */
export const hasUnsent = (folder: string, path: string): boolean => hasDraftNow(folder, path)

/** What this phone keeps of a file that the chosen computer has not confirmed, for screens that only read. */
export interface UnsentText {
  /** False: the stored drafts can't be read now, so there may be text nobody knows of. */
  readable: boolean
  /** The text that waits for the chosen computer and this project. */
  draft: Draft | null
  /** Texts of the file that are not used by themselves: from an older version of the app (no computer known), found beside a
   *  newer text, or written in another project in this folder. */
  leftOut: number
}

/** The unsent text of a file of the project `projectId`. Read-only: no draft is sent, changed or forgotten. */
export async function unsentDraft(folder: string, path: string, projectId: string | undefined): Promise<UnsentText> {
  const readable = await loadDrafts()
  const computerId = currentComputer()?.id
  const own = computerId ? draftAt(draftKey(folder, path, computerId)) : undefined
  const draft = own && !isForeign(own, projectId) ? own : null
  const leftOut = allDrafts().filter(([key, d]) => {
    const f = parseDraftKey(key)
    return !!f && d !== draft && f.folder === folder && f.path === path && (!f.computerId || f.computerId === computerId)
  }).length
  return { readable, draft, leftOut }
}

/** hasUnsent(), kept up to date. */
export function useHasUnsent(folder: string, path: string): boolean {
  useLink((s) => s.currentId)
  return useDrafts(() => hasDraftNow(folder, path))
}

/** How many unsent texts this phone keeps for a computer: forgetting the computer would leave them unsendable. */
export function unsentCount(computerId: string): number {
  return allDrafts().filter(([key]) => parseDraftKey(key)?.computerId === computerId).length
}

/** unsentCount(), kept up to date. */
export function useUnsentCount(computerId: string): number {
  return useDrafts(() => unsentCount(computerId))
}

/** Tries to send a text again (with all others that wait). False, and the owner is told, without the computer. */
export async function retryDraft(key: string): Promise<boolean> {
  if (!draftAt(key)) return true
  if (!link.connected) {
    toast.error('Your computer can’t be reached now. The text is sent when it answers again.')
    return false
  }
  await sendDrafts()
  return !draftAt(key)
}

/**
 * Forgets a waiting text for good (ask the owner first). False, and the owner is told, while it is being sent or is
 * open in an editor.
 */
export function throwAwayDraft(key: string): boolean {
  const f = parseDraftKey(key)
  if (!f || !draftAt(key)) return true
  if (!f.earlier && (useDraftSync.getState().sending === key || editorHolds(f.folder, f.path) || isLocked(lockKey(f.computerId, f.folder, f.path)))) {
    toast.error('This text is being sent or is open right now, so it was not thrown away.')
    return false
  }
  forgetDraftAt(key)
  return true
}
