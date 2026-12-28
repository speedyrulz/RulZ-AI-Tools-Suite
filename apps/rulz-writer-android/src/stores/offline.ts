import { create } from 'zustand'
import type { BibleEntry, NovelProjectState, NovelTextFile } from '@shared/novel'
import { guidedTextHash } from '@shared/guidedScene'
import { wordCount } from '@shared/novelText'
import { isForeign, mustKeep } from '../lib/autosave'
import { loadPref, savePref } from '../lib/native'
import { fileKey, filesPrefix, isCopy, listKey, offlineDb, passKey, projectKey, projectsPrefix, type FileCopy, type ListCopy, type ProjectCopy } from '../lib/offlineDb'
import { entryPath, flatScenes, scenePath } from '../lib/outlineOps'
import { link } from '../lib/remote'
import { useApp } from './app'
import { useEntry, useScene, type EditorStore } from './editor'
import { currentComputer, linkedComputerId, useLink } from './link'
import { useProject } from './project'

// Keeps the phone's copy of the projects opened on it, so they can be read and written without the computer
// (lib/offlineDb.ts, docs/PLAN-offline.md). It only watches: the project store, the editors and the computer's events.
//
// - The text and the hash of a copy always come from one answer of the computer (a read, or a save answered ok).
// - Nothing is written unless the connection belongs to the chosen computer, so no copy lands under another one.
// - A copy that is out of date costs the owner a question later, never text: a save names the text it is based on.

const PREF = 'offlineCopies'
/** All files of a project are read again when that was last done longer ago than this. */
const FULL_PASS_MS = 30 * 60_000
/** A pause before files are read: a change often comes with others, and opening a project reads a scene first. */
const PASS_DELAY_MS = 1000
const AT_ONCE = 2
/** New word counts alone wait this long to be written: they change with every pause in typing, and the state is big. */
const WORDS_DELAY_MS = 30_000

interface OfflineStore {
  loaded: boolean
  /** Copies are kept for every project opened on this phone (this phone's setting). Off: none is written any more. */
  enabled: boolean
  /** The folders of the projects the chosen computer has a copy of on this phone. */
  projects: string[]
  /** About how many bytes the copies take, as last measured; null before that. */
  bytes: number | null
  init: () => Promise<void>
  setEnabled: (enabled: boolean) => Promise<void>
  measure: () => Promise<number>
  /** Writes now what still waits to be written (the app goes to the background). */
  flush: () => Promise<void>
  /** Deletes every copy on this phone, of all computers; throws when that failed. Unsent text is not a copy and stays. */
  deleteCopies: () => Promise<void>
}

/** Counts changes of the connection, so work started on an older one stops. */
let generation = 0
/** Counts "Delete the copies": what was being read then is not written. */
let deletions = 0
/** The copies were deleted: the open project is not copied again until it is opened again, or the next connection. */
let paused = false

/** The computer whose answers may be copied now, or null: connected, and the connection is the chosen computer's. */
function liveId(): string | null {
  const id = currentComputer()?.id
  return id && link.connected && linkedComputerId() === id && useOffline.getState().enabled && !paused ? id : null
}

/** What is known of the open project's copies without reading them. */
interface Known {
  hash: string
  /** Only for a copy without a mark (see pass): counting the words of a whole book takes a phone a second. */
  words?: number
  mark?: string
  /** When a pass of this run read it from the computer. */
  readAt?: number
}
const knownOf = (c: FileCopy, readAt?: number): Known => ({ hash: c.hash, words: c.mark === undefined ? wordCount(c.text) : undefined, mark: c.mark, readAt })
let known: { key: string; files: Map<string, Known> } | null = null
const projectId = (computerId: string, folder: string): string => `${computerId}\n${folder}`
const knownFiles = (computerId: string, folder: string): Map<string, Known> | null => (known?.key === projectId(computerId, folder) ? known.files : null)
/** Counts writes per file, so a read that was under way during a newer one is not written over it. */
const writes = new Map<string, number>()

/** The project's state that is stored or being stored, as far as this run wrote it. */
let stored: { key: string; state: NovelProjectState } | null = null
/** A project's state that waits to be written, since only its word counts are new. */
let waiting: { key: string; timer: ReturnType<typeof setTimeout>; write: () => Promise<void> } | null = null
/** Writes the state that waits, if one does. */
async function writeWaiting(): Promise<void> {
  const write = waiting?.write
  dropWaiting()
  await write?.()
}
function dropWaiting(): void {
  if (waiting) clearTimeout(waiting.timer)
  waiting = null
}
/** The state copies of the computer's projects (or of all) are gone, or are going: none is written later on. */
function forgetStored(computerId = ''): void {
  if (stored?.key.startsWith(computerId)) stored = null
  if (waiting?.key.startsWith(computerId)) dropWaiting()
}
/** Whether two states differ in no part but the word counts. (The project store keeps the object of a part that is the same.) */
function onlyWords(a: NovelProjectState, b: NovelProjectState): boolean {
  const keys = Object.keys(b) as (keyof NovelProjectState)[]
  return keys.length === Object.keys(a).length && keys.every((k) => k === 'words' || a[k] === b[k])
}

function writeFile(computerId: string, folder: string, copy: FileCopy, readAt?: number): void {
  const key = fileKey(computerId, folder, copy.path)
  writes.set(key, (writes.get(key) ?? 0) + 1)
  knownFiles(computerId, folder)?.set(copy.path, knownOf(copy, readAt))
  void offlineDb().put(key, copy)
}
function deleteFile(computerId: string, folder: string, path: string): void {
  const key = fileKey(computerId, folder, path)
  writes.set(key, (writes.get(key) ?? 0) + 1)
  knownFiles(computerId, folder)?.delete(path)
  void offlineDb().delete(key)
}

/**
 * The project the copies of a folder belong to, as found in this run: the folder can hold another project later, and the
 * files of two projects must never be mixed. `ready`: whether the copies of another one before it are gone; false when
 * they could not be deleted (nothing of this one is kept then).
 */
interface Owner {
  id: string | undefined
  ready: Promise<boolean>
  /** `ready` has answered yes. */
  settled: boolean
}
const owners = new Map<string, Owner>()
const storedProjectId = async (computerId: string, folder: string): Promise<string | undefined> =>
  (
    await offlineDb()
      .get<ProjectCopy>(projectKey(computerId, folder))
      .catch(() => null)
  )?.state.project?.id

/** Makes the copies of the project's folder its own: those of another project go first. */
function own(computerId: string, { folder, project }: NovelProjectState): Owner {
  const key = projectId(computerId, folder)
  const before = owners.get(key)
  if (before && !isForeign({ projectId: before.id }, project?.id)) return before
  const owner: Owner = { id: project?.id, ready: Promise.resolve(true), settled: false }
  owners.set(key, owner)
  owner.ready = (async () => {
    const old = before ? before.id : await storedProjectId(computerId, folder)
    if (!isForeign({ projectId: old }, project?.id)) return (owner.settled = true)
    if (known?.key === key) known = null
    if (stored?.key === key) stored = null
    const db = offlineDb()
    const [cleared] = await Promise.all([db.clear(filesPrefix(computerId, folder)), db.delete(passKey(computerId, folder))])
    // (Not before its files are gone: they would belong to nobody then.)
    if (cleared) await db.delete(projectKey(computerId, folder))
    // (Looked at again the next time the project is kept.)
    else if (owners.get(key) === owner) owners.delete(key)
    return (owner.settled = cleared)
  })()
  return owner
}

/**
 * Keeps a text the computer has just confirmed as a file's (its answer to a save or a read). `project`: the id of the
 * project it was a file of, which need not be the one in the folder any more.
 */
export function keepFile(computerId: string, folder: string, file: { path: string; text: string; hash: string; readOnly?: boolean }, project: string | undefined): void {
  if (!isCopy(file) || liveId() !== computerId) return
  const owner = owners.get(projectId(computerId, folder))
  const keep = (id: string | undefined): void => {
    if (isForeign({ projectId: id }, project) || knownFiles(computerId, folder)?.get(file.path)?.hash === file.hash) return
    writeFile(computerId, folder, { path: file.path, text: file.text, hash: file.hash, readOnly: file.readOnly ?? false })
  }
  if (owner?.settled) return keep(owner.id)
  // The copies of another project are still being deleted, or the project was not opened in this run (its waiting text
  // was sent): the stored one tells whose copies these are then.
  const key = fileKey(computerId, folder, file.path)
  const before = writes.get(key)
  void (async () => {
    const id = owner ? owner.id : await storedProjectId(computerId, folder)
    if (owner && !(await owner.ready)) return
    // (Written meanwhile: that one is newer.)
    if (liveId() !== computerId || writes.get(key) !== before) return
    if (owners.get(projectId(computerId, folder)) !== owner) return keepFile(computerId, folder, file, project)
    keep(id)
  })()
}

/** Made once for an entry: the project store keeps the object of one that has not changed. */
const entryMarks = new WeakMap<BibleEntry, string>()
function entryMark(entry: BibleEntry): string {
  let mark = entryMarks.get(entry)
  if (mark === undefined) entryMarks.set(entry, (mark = `e${guidedTextHash(JSON.stringify(entry))}`))
  return mark
}

/**
 * The project's scenes and entries, each with what its state says about it (the word count, or a key made of the whole
 * entry): another value later means the file changed.
 */
function filesOf(state: NovelProjectState): Map<string, { mark: string; words?: number }> {
  const files = new Map<string, { mark: string; words?: number }>()
  for (const { scene } of flatScenes(state.outline)) {
    const path = scenePath(scene)
    const words = state.words?.[path]
    files.set(path, { mark: `w${words ?? ''}`, words })
  }
  for (const entry of state.bible) files.set(entryPath(entry.id), { mark: entryMark(entry) })
  return files
}

/**
 * Files a change event named, with the hash it told and the connection it came over: read at the next pass whatever the
 * state says, unless that very text has been kept by then.
 */
const named = new Map<string, { hash: string; generation: number }>()
let passTimer: ReturnType<typeof setTimeout> | null = null
let passing = false
let passAgain = false

function schedulePass(): void {
  if (passing) {
    passAgain = true
    return
  }
  passTimer ??= setTimeout(() => {
    passTimer = null
    void runPass()
  }, PASS_DELAY_MS)
}

async function runPass(): Promise<void> {
  passing = true
  passAgain = false
  try {
    await pass()
  } catch {
    // No copy, then: the next change, opening or connection tries again.
  } finally {
    passing = false
    if (passAgain) schedulePass()
  }
}

/** The computer has the very text the phone named: there is none in this answer. */
interface SameFile {
  path: string
  hash: string
  same: true
}

/**
 * Reads a file for its copy. The hash of the copy there is (`kept`) goes along as a third argument, and a computer that
 * still has that text answers without it (phone/novelHandlers.ts of RulZ LLM Suite). An older computer does not know the
 * argument and sends the file.
 */
async function readForCopy(folder: string, path: string, kept: FileCopy | null): Promise<FileCopy> {
  const args = kept ? [folder, path, kept.hash] : [folder, path]
  const file = (await link.invoke('novel:readFile', ...(args as [string, string]))) as NovelTextFile | SameFile
  if ('text' in file) return { path, text: file.text, hash: file.hash, readOnly: file.readOnly }
  if (file.hash !== kept?.hash) throw new Error('The computer left out a text that is not on this phone.')
  return { path, text: kept.text, hash: kept.hash, readOnly: kept.readOnly }
}

/** Brings the copies of the open project up to date: reads what is new, changed or named, and drops what is gone. */
async function pass(): Promise<void> {
  const { state, fromCopy } = useProject.getState()
  const computerId = liveId()
  if (!state || fromCopy || !computerId) return
  const folder = state.folder
  const owner = owners.get(projectId(computerId, folder))
  const [gen, del] = [generation, deletions]
  const valid = (): boolean => {
    const p = useProject.getState()
    return generation === gen && deletions === del && liveId() === computerId && p.state?.folder === folder && !p.fromCopy && owners.get(projectId(computerId, folder)) === owner
  }
  if (!owner || !(await owner.ready) || !valid()) return
  const db = offlineDb()
  if (!knownFiles(computerId, folder)) {
    const files = new Map(await db.map(filesPrefix(computerId, folder), (_key, c: FileCopy): [string, Known] => [c.path, knownOf(c)]))
    if (!valid()) return
    // (A file written while these were being read is newer; it is only read once more.)
    known = { key: projectId(computerId, folder), files }
  }
  const last = await db.get<{ at: number }>(passKey(computerId, folder))
  if (!valid()) return
  const started = Date.now()
  const all = !last || started - last.at > FULL_PASS_MS || last.at > started
  const have = knownFiles(computerId, folder)!
  // The state as it is now: it may have changed during the waits above.
  const files = filesOf(useProject.getState().state!)
  for (const path of [...have.keys()]) if (!files.has(path)) deleteFile(computerId, folder, path)
  /** When the oldest of the texts this pass relies on was read. */
  let oldest = started
  const todo = [...files].filter(([path, f]) => {
    const k = have.get(path)
    const key = fileKey(computerId, folder, path)
    const change = named.get(key)
    if (!k) return true
    if (all) {
      // A pass that was cut off, or that one file kept from finishing, goes on where it was: what it read is not read again.
      if (change || k.readAt === undefined || k.readAt > started || started - k.readAt > FULL_PASS_MS || k.mark !== f.mark) return true
      oldest = Math.min(oldest, k.readAt)
      return false
    }
    if (change) {
      // The phone's own save: it is announced before it is answered, and the answer has brought the copy up to date.
      // (Not over another connection: a later change may have been missed since.)
      if (change.generation !== gen || change.hash !== k.hash) return true
      named.delete(key)
      k.mark = f.mark
      return false
    }
    // A text kept from an editor has no mark yet: its own word count tells.
    return k.mark === undefined ? k.words !== f.words : k.mark !== f.mark
  })
  let complete = true
  const worker = async (): Promise<void> => {
    for (let next = todo.shift(); next; next = todo.shift()) {
      const [path, { mark }] = next
      const key = fileKey(computerId, folder, path)
      const before = writes.get(key)
      const change = named.get(key)
      named.delete(key)
      const missed = (): void => {
        complete = false
        // (One that was named again meanwhile is newer.)
        if (change && !named.has(key)) named.set(key, change)
      }
      try {
        const stored = have.has(path) ? await db.get<FileCopy>(key).catch(() => null) : null
        if (!valid()) return missed()
        // Only a text that was read from the computer (it has a mark): one kept from an editor is as it was sent, and the
        // computer may have written it a little differently.
        const file = await readForCopy(folder, path, stored?.hash && stored.mark !== undefined ? stored : null)
        if (!valid()) return missed()
        // Written meanwhile (a save answered during this read): that one is newer.
        if (writes.get(key) !== before) continue
        const copy: FileCopy = { ...file, mark }
        if (isCopy(copy)) writeFile(computerId, folder, copy, Date.now())
        else deleteFile(computerId, folder, path)
      } catch {
        missed()
        if (!valid()) return
      }
    }
  }
  await Promise.all(Array.from({ length: AT_ONCE }, worker))
  if (all && complete && valid()) void db.put(passKey(computerId, folder), { at: oldest })
}

/** Which projects the chosen computer has on this phone. */
async function refreshProjects(): Promise<void> {
  const id = currentComputer()?.id
  const prefix = projectsPrefix(id ?? '')
  const folders = id ? (await offlineDb().keys(prefix)).map((k) => k.slice(prefix.length)) : []
  if (currentComputer()?.id !== id) return
  useOffline.setState({ projects: folders })
  useApp.setState({ hasCopy: folders.length > 0 })
}

async function deleteComputer(id: string): Promise<void> {
  const db = offlineDb()
  forgetStored(`${id}\n`)
  await db.delete(listKey(id))
  await Promise.all([projectsPrefix(id), passKey(id, ''), filesPrefix(id, '').slice(0, -1)].map((prefix) => db.clear(prefix)))
}

/** An editor's file holds nothing the computer has not confirmed: its saved text and hash go in the copy. */
function watchEditor(store: EditorStore): void {
  /** The id of the project the open file was opened in. */
  let project: string | undefined
  store.subscribe((s, prev) => {
    const b = s.buffer
    if (b && !prev.buffer) {
      const open = useProject.getState().state
      project = open?.folder === b.folder ? open.project?.id : undefined
    }
    if (!b || b === prev.buffer || s.offer || b.saving !== null || mustKeep(b)) return
    keepFile(s.computerId, b.folder, { path: b.path, text: b.savedText, hash: b.baseHash, readOnly: b.readOnly }, project)
  })
}

function keepProject(state: NovelProjectState): void {
  const id = liveId()
  if (!id) return
  const owner = own(id, state)
  const del = deletions
  const key = projectId(id, state.folder)
  const write = async (): Promise<void> => {
    const ready = await owner.ready
    if (!ready || deletions !== del || owners.get(key) !== owner || !useOffline.getState().enabled) return
    // (Noted before it is there: a state that comes meanwhile is compared with this one, not with the one it replaces.)
    const now = (stored = { key, state })
    const kept = await offlineDb().put(projectKey(id, state.folder), { state } satisfies ProjectCopy)
    if (!kept && stored === now) stored = null
    if (kept && !useOffline.getState().projects.includes(state.folder)) void refreshProjects()
  }
  if (stored?.key !== key || !onlyWords(stored.state, state)) {
    dropWaiting()
    void write()
  } else if (stored.state.words !== state.words) {
    waiting = { key, write, timer: waiting?.timer ?? setTimeout(() => void writeWaiting(), WORDS_DELAY_MS) }
  }
  schedulePass()
}
/** The project that is open on the computer now, if any: what was missed while nothing was copied. */
function keepOpenProject(): void {
  const { state, fromCopy } = useProject.getState()
  if (state && !fromCopy) keepProject(state)
}

let wired = false
function wire(): void {
  if (wired) return
  wired = true
  link.onState((s) => {
    generation++
    if (s.kind !== 'connected') return
    paused = false
    if (useProject.getState().state) schedulePass()
  })
  useProject.subscribe((s, prev) => {
    if (s.listSeq !== prev.listSeq) {
      const id = liveId()
      if (id) void offlineDb().put(listKey(id), { projects: s.projects } satisfies ListCopy)
    }
    if (s.state?.folder !== prev.state?.folder) {
      void writeWaiting()
      if (s.state) paused = false
    }
    if (s.state && !s.fromCopy && (s.state !== prev.state || prev.fromCopy)) keepProject(s.state)
  })
  watchEditor(useScene)
  watchEditor(useEntry)
  link.on('novel:changed', (change) => {
    const id = liveId()
    // (The state comes through the project store.)
    if (!id || change.kind === 'state') return
    if (change.kind === 'deleted') return deleteFile(id, change.folder, change.path)
    // Always the newest hash, also when the copy has that text: a save whose answer is still under way can change the copy
    // back to the one before. pass reads nothing for a text that is kept.
    named.set(fileKey(id, change.folder, change.path), { hash: change.hash, generation })
    schedulePass()
  })
  useLink.subscribe((s, prev) => {
    if (s.currentId !== prev.currentId) void refreshProjects()
    // A forgotten computer takes its copies along.
    for (const c of prev.computers) if (!s.computers.some((x) => x.id === c.id)) void deleteComputer(c.id)
  })
}

export const useOffline = create<OfflineStore>((set, get) => ({
  loaded: false,
  enabled: true,
  projects: [],
  bytes: null,

  init: async () => {
    const enabled = (await loadPref<unknown>(PREF, true)) !== false
    set({ enabled, loaded: true })
    wire()
    await refreshProjects()
  },

  setEnabled: async (enabled) => {
    set({ enabled })
    if (enabled) {
      paused = false
      // What was missed while it was off: the list and the open project now, any other when it is opened.
      keepOpenProject()
      if (liveId()) void useProject.getState().loadList()
    }
    await savePref(PREF, enabled)
  },

  measure: async () => {
    const bytes = await offlineDb().size()
    set({ bytes })
    return bytes
  },

  flush: writeWaiting,

  deleteCopies: async () => {
    const was = paused
    deletions++
    paused = true
    known = null
    forgetStored()
    named.clear()
    const deleted = await offlineDb()
      .clear('')
      .catch(() => false)
    if (!deleted) {
      // They are still there, so they are kept up to date as before.
      paused &&= was
      keepOpenProject()
      throw new Error('The copies could not be deleted: this phone’s storage refused it. Try again in a moment.')
    }
    await refreshProjects()
    await get().measure()
  }
}))
