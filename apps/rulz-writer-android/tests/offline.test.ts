import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { NovelProjectState, NovelSaveRequest } from '../src/shared/novel'
import { wordCount } from '../src/shared/novelText'

// Reading, writing and sending without the computer (docs/PLAN-offline.md), with the real editor, project, offline,
// draft sending and quick note stores against pretend computers. Requests are answered at once unless a test holds them.

interface PcFile {
  text: string
  hash: string
  /** Not plain UTF-8: read with replacement characters, never saved. */
  readOnly?: boolean
}
interface PcProject {
  title: string
  /** Its folder when not set. */
  id?: string
  files: Map<string, PcFile>
  scenes: { id: string; title: string }[]
  entries: { id: string; name: string }[]
  /** Files with unsaved changes in the desktop's editor. */
  journals: Set<string>
  refuseOpen?: string
  /** How the computer writes its folder, when that is not how the phone asked for it. */
  spelled?: string
  /** What the files held when they were deleted. */
  trash: Map<string, string>
}
interface Held {
  channel: string
  args: unknown[]
  /** The computer does it now; its answer is kept back. */
  land: () => void
  /** The computer does it (if it has not yet) and the answer arrives. */
  answer: () => void
  /** The connection is lost: no answer. */
  lose: () => void
}

const h = vi.hoisted(() => ({
  connected: false,
  /** (A new object for every connection, as RemoteLink has it.) */
  state: { kind: 'idle' },
  linked: 'pc1' as string | null,
  prefs: new Map<string, string>(),
  readFails: new Set<string>(),
  writeFails: new Set<string>(),
  /** The keys written to Preferences, in order. */
  written: [] as string[],
  stateListeners: new Set<(s: { kind: string }) => void>(),
  eventListeners: new Map<string, Set<(p: unknown) => void>>(),
  invoke: (async () => undefined) as (channel: string, args: unknown[]) => Promise<unknown>,
  toasts: [] as string[]
}))

vi.mock('sonner', () => ({ toast: { error: (m: string) => void h.toasts.push(m), success: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  // (As the real one does it; that one has its own tests in app-audit.test.ts.)
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void, check?: (value: unknown) => { value: unknown; sound: boolean }) => {
    if (h.readFails.has(key)) {
      onTrouble?.('failed')
      return fallback
    }
    const raw = h.prefs.get(key)
    if (raw === undefined) return fallback
    const { value, sound } = check ? check(JSON.parse(raw)) : { value: JSON.parse(raw) as unknown, sound: true }
    if (!sound) {
      h.prefs.set(`${key}.corrupt`, raw)
      onTrouble?.('unreadable')
    }
    return value
  },
  savePref: async (key: string, value: unknown) => {
    if (h.writeFails.has(key)) return false
    h.written.push(key)
    h.prefs.set(key, JSON.stringify(value))
    return true
  }
}))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: false })) }
})
vi.mock('../src/stores/link', async () => {
  const { create } = await import('zustand')
  interface L {
    computers: { id: string; name: string }[]
    currentId: string | null
  }
  const useLink = create<L>(() => ({ computers: [], currentId: null }))
  return {
    useLink,
    currentComputer: () => useLink.getState().computers.find((c) => c.id === useLink.getState().currentId),
    linkedComputerId: () => h.linked
  }
})
vi.mock('../src/lib/remote', async (original) => {
  const real = await original<typeof import('../src/lib/remote')>()
  return {
    ...real,
    link: {
      get connected() {
        return h.connected
      },
      get state() {
        return h.state
      },
      get computerId() {
        return h.linked
      },
      invoke: (channel: string, ...args: unknown[]) => (h.connected ? h.invoke(channel, args) : Promise.reject(new real.NotSentError('Not connected to pc.'))),
      on: (channel: string, fn: (p: unknown) => void) => {
        if (!h.eventListeners.has(channel)) h.eventListeners.set(channel, new Set())
        h.eventListeners.get(channel)!.add(fn)
        return () => h.eventListeners.get(channel)!.delete(fn)
      },
      onState: (fn: (s: { kind: string }) => void) => {
        h.stateListeners.add(fn)
        return () => h.stateListeners.delete(fn)
      }
    }
  }
})

const F = 'C:\\Novels\\Ferry'
const G = 'C:\\Novels\\Gull'
const A = 'manuscript/a.md'
const B = 'manuscript/b.md'
const M = 'bible/mara.md'
const MARA = '---\nname: Mara\n---\nShe sails.'

const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}:${text.length}`
}
const fileOf = (text: string): PcFile => ({ text, hash: hashOf(text) })

/** The computers, each with its projects. */
let pcs: Record<string, Map<string, PcProject>>
/** Projects open for the phone on this connection. */
let openOn: Set<string>
/** Every request that reached a computer. */
let log: { pc: string; channel: string; args: unknown[] }[]
/** Texts a computer kept because a save asked for a snapshot. */
let snapshots: string[]
/** The computer is from before it could tell a phone that a file is still the one it has: it always sends the text. */
let olderComputer: boolean
/** The files whose text was sent to the phone. */
let textsSent: string[]
let hold: ((channel: string, args: unknown[]) => boolean) | null
let held: Held[]

const project = (title: string): PcProject => ({
  title,
  files: new Map([
    [A, fileOf('Alpha one.')],
    [B, fileOf('Beta two.')],
    [M, fileOf(MARA)]
  ]),
  scenes: [
    { id: 'a', title: 'Scene A' },
    { id: 'b', title: 'Scene B' }
  ],
  entries: [{ id: 'mara', name: 'Mara' }],
  journals: new Set(),
  trash: new Map()
})

function stateOf(folder: string, p: PcProject): NovelProjectState {
  const words: Record<string, number> = {}
  for (const s of p.scenes) words[`manuscript/${s.id}.md`] = wordCount(p.files.get(`manuscript/${s.id}.md`)?.text ?? '')
  return {
    folder,
    project: { id: p.id ?? folder, title: p.title },
    outline: { version: 1, chapters: [{ id: 'c1', title: 'One', scenes: p.scenes.map((s) => ({ ...s, file: `${s.id}.md` })) }] },
    bible: p.entries.map((e) => ({ id: e.id, name: e.name, kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: p.files.get(`bible/${e.id}.md`)?.text ?? '', problems: [] })),
    words
  } as unknown as NovelProjectState
}

const emit = (change: unknown): void => {
  if (h.connected) for (const fn of h.eventListeners.get('novel:changed') ?? []) fn(change)
}
const changed = (pc: string, folder: string, path: string): void => {
  if (pc !== h.linked || !openOn.has(folder)) return
  const p = pcs[pc].get(folder)!
  const f = p.files.get(path)
  emit(f ? { kind: 'text', folder, path, hash: f.hash } : { kind: 'deleted', folder, path })
  emit({ kind: 'state', folder, state: stateOf(folder, p) })
}

/** The desktop's side: somebody writes there, or deletes a file. */
const desktopWrites = (folder: string, path: string, text: string, pc = 'pc1'): void => {
  pcs[pc].get(folder)!.files.set(path, fileOf(text))
  changed(pc, folder, path)
}
const desktopDeletes = (folder: string, path: string, pc = 'pc1'): void => {
  const p = pcs[pc].get(folder)!
  p.trash.set(path, p.files.get(path)?.text ?? '')
  p.files.delete(path)
  p.scenes = p.scenes.filter((s) => `manuscript/${s.id}.md` !== path)
  p.entries = p.entries.filter((e) => `bible/${e.id}.md` !== path)
  changed(pc, folder, path)
}
/** Restored there from the trash. */
const desktopRestores = (path: string): void => {
  const p = pcs.pc1.get(F)!
  const id = path.slice(path.indexOf('/') + 1, -3)
  if (path === M) p.entries.push({ id, name: 'Mara' })
  else p.scenes.push({ id, title: `Scene ${id.toUpperCase()}` })
  desktopWrites(F, path, p.trash.get(path)!)
}
const trash = (path: string): string | undefined => pcs.pc1.get(F)!.trash.get(path)
const disk = (path: string, folder = F, pc = 'pc1'): string | undefined => pcs[pc].get(folder)?.files.get(path)?.text

class Refused extends Error {}

function run(pc: string, channel: string, args: unknown[]): unknown {
  log.push({ pc, channel, args })
  if (channel === 'novel:listProjects') return [...pcs[pc]].map(([folder, p]) => ({ id: folder, title: p.title, folder, updatedAt: '', words: 0 }))
  if (channel === 'novel:createProject') {
    const made = `C:\\Novels\\${String(args[0])}`
    pcs[pc].set(made, project(String(args[0])))
    openOn.add(made)
    return stateOf(made, pcs[pc].get(made)!)
  }
  const folder = channel === 'novel:saveFile' ? (args[0] as NovelSaveRequest).folder : String(args[0])
  const p = pcs[pc].get(folder)
  if (channel === 'novel:openProject') {
    if (!p) throw new Refused('This folder is not there any more.')
    if (p.refuseOpen) throw new Refused(p.refuseOpen)
    openOn.add(folder)
    return stateOf(p.spelled ?? folder, p)
  }
  if (channel === 'novel:closeProject') {
    // (It compares folders without regard to case and slashes.)
    const plain = (f: string): string => f.replace(/\\/g, '/').toLowerCase()
    for (const f of [...openOn]) if (plain(f) === plain(folder)) openOn.delete(f)
    return undefined
  }
  if (!p || !openOn.has(folder)) throw new Refused('That project is not open on this phone.')
  if (channel === 'novel:readFile') {
    const f = p.files.get(String(args[1]))
    if (!olderComputer && f?.hash && args[2] === f.hash) return { path: args[1], hash: f.hash, same: true }
    textsSent.push(String(args[1]))
    return { path: args[1], text: f?.text ?? '', hash: f?.hash ?? '', meta: { bom: false, eol: 'lf' }, readOnly: f?.readOnly ?? false, journal: null }
  }
  if (channel === 'novel:saveFile') {
    const r = args[0] as NovelSaveRequest
    const f = p.files.get(r.path)
    if (f?.readOnly) return { ok: false, reason: 'readOnly' }
    if (r.refuseIfJournal && p.journals.has(r.path)) return { ok: false, reason: 'journal' }
    if (f && f.text === r.text) return { ok: true, hash: f.hash }
    if ((f?.hash ?? '') !== r.baseHash) return { ok: false, reason: 'conflict', diskHash: f?.hash ?? '', diskText: f?.text ?? '' }
    if (!f && r.path.startsWith('manuscript/') && !p.scenes.some((s) => `manuscript/${s.id}.md` === r.path)) {
      return { ok: false, reason: 'error', error: 'This scene is no longer in the outline, so it was not saved.' }
    }
    if (f && r.snapshot) snapshots.push(f.text)
    p.files.set(r.path, fileOf(r.text))
    if (!f && r.path.startsWith('bible/') && !p.entries.some((e) => `bible/${e.id}.md` === r.path)) p.entries.push({ id: r.path.slice(6, -3), name: 'Made again' })
    queueMicrotask(() => changed(pc, folder, r.path))
    return { ok: true, hash: hashOf(r.text) }
  }
  if (channel === 'novel:deleteScene' || channel === 'novel:deleteEntry') {
    desktopDeletes(folder, channel === 'novel:deleteScene' ? `manuscript/${String(args[1])}.md` : `bible/${String(args[1])}.md`, pc)
    return stateOf(folder, p)
  }
  if (channel === 'novel:deleteChapter') {
    for (const s of [...p.scenes]) desktopDeletes(folder, `manuscript/${s.id}.md`, pc)
    return stateOf(folder, p)
  }
  throw new Error(`No ${channel} in this test`)
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 80; i++) await Promise.resolve()
}
/** Lets timers (autosave, pauses) run too. */
const wait = async (ms: number): Promise<void> => {
  await vi.advanceTimersByTimeAsync(ms)
  await settle()
}

type Running = Awaited<ReturnType<typeof start>>
let app: Running
/** The copies outlive a restart of the app, as Preferences do. */
let db: import('../src/lib/offlineDb').OfflineDb

/** Starts the app (again): every module is new, Preferences and the copies stay. */
async function start() {
  // (Clearing the timers sets the clock back to its start: time goes on.)
  const at = Date.now()
  vi.clearAllTimers()
  vi.setSystemTime(at)
  vi.resetModules()
  h.stateListeners.clear()
  h.eventListeners.clear()
  const real = await import('../src/lib/remote')
  h.invoke = (channel, args) => {
    const pc = h.linked!
    return new Promise((resolve, reject) => {
      let outcome: (() => void) | null = null
      const land = (): void => {
        if (outcome) return
        try {
          const value = structuredClone(run(pc, channel, args))
          outcome = () => resolve(value)
        } catch (e) {
          outcome = () => reject(e instanceof Refused ? new real.RemoteError(e.message) : e)
        }
      }
      const answer = (): void => {
        land()
        outcome!()
      }
      if (hold?.(channel, args)) held.push({ channel, args, land, answer, lose: () => reject(new Error('Lost the connection to pc.')) })
      else answer()
    })
  }
  const offlineDb = await import('../src/lib/offlineDb')
  offlineDb.setOfflineDb(db)
  const editor = await import('../src/stores/editor')
  const projectStore = await import('../src/stores/project')
  const offline = await import('../src/stores/offline')
  const sync = await import('../src/stores/draftSync')
  const { useApp } = await import('../src/stores/app')
  const { useLink } = await import('../src/stores/link')
  // (The stand-ins are not made anew by resetModules.)
  useApp.setState({ offline: false, hasCopy: false, connectedOnce: false })
  useLink.setState({ computers: ['pc1', 'pc2'].map((id) => ({ id, name: id })) as never, currentId: h.linked })
  projectStore.listenForProjectChanges()
  editor.listenForFileChanges()
  await offline.useOffline.getState().init()
  sync.initDraftSync()
  // As App.tsx does it.
  real.link.onState((s) => {
    if (s.kind === 'connected') void sync.afterConnect()
  })
  return { editor, scene: editor.useScene, entry: editor.useEntry, project: projectStore.useProject, offline: offline.useOffline, sync, useApp, useLink }
}

const connect = async (): Promise<void> => {
  openOn = new Set()
  h.connected = true
  h.state = { kind: 'connected' }
  for (const fn of [...h.stateListeners]) fn(h.state)
  await settle()
}
const disconnect = async (): Promise<void> => {
  h.connected = false
  h.state = { kind: 'connecting' }
  for (const r of held.splice(0)) r.lose()
  for (const fn of [...h.stateListeners]) fn(h.state)
  await settle()
}
/** A project was opened once with the computer, so its copy is on the phone; then the connection is gone. */
const usedBefore = async (folder = F): Promise<void> => {
  await connect()
  await app.project.getState().loadList()
  await app.project.getState().open(folder)
  await wait(3000)
  await app.project.getState().close()
  await disconnect()
}
/** As App.tsx does it when another computer is chosen. */
const choose = async (id: string): Promise<void> => {
  h.connected = false
  h.state = { kind: 'connecting' }
  h.linked = id
  app.useLink.setState({ currentId: id })
  app.scene.getState().drop()
  app.entry.getState().drop()
  app.project.getState().reset()
  await settle()
}
const saves = (path?: string): NovelSaveRequest[] =>
  log
    .filter((l) => l.channel === 'novel:saveFile')
    .map((l) => l.args[0] as NovelSaveRequest)
    .filter((r) => !path || r.path === path)
interface Kept {
  text: string
  baseHash: string
  unanswered?: string[]
  needs?: { why: string }
}
const draftsOnPhone = (): Record<string, Kept> => JSON.parse(h.prefs.get('drafts') ?? '{}') as Record<string, Kept>
const draftFor = (path: string, folder = F, pc = 'pc1'): Kept | undefined => draftsOnPhone()[`${pc}\n${folder}\n${path}`]
const open = async (path: string): Promise<void> => {
  expect(await (path.startsWith('bible/') ? app.entry : app.scene).getState().open(F, path)).toBe(true)
}
const write = async (path: string, text: string): Promise<void> => {
  await open(path)
  ;(path.startsWith('bible/') ? app.entry : app.scene).getState().edit(text)
  await settle()
}
/** Text written without the computer in a closed file of a closed project. */
const leftWaiting = async (path: string, text: string): Promise<void> => {
  expect(await app.project.getState().open(F)).toBe(true)
  await write(path, text)
  expect(await (path.startsWith('bible/') ? app.entry : app.scene).getState().leave()).toBe(true)
  await app.project.getState().close()
  await settle()
}

beforeEach(async () => {
  vi.useFakeTimers()
  h.connected = false
  h.state = { kind: 'idle' }
  h.linked = 'pc1'
  h.prefs.clear()
  h.readFails.clear()
  h.writeFails.clear()
  h.written = []
  h.toasts = []
  pcs = {
    pc1: new Map([
      [F, project('The Ferry')],
      [G, project('The Gull')]
    ]),
    pc2: new Map([[F, project('The Ferry')]])
  }
  openOn = new Set()
  log = []
  snapshots = []
  olderComputer = false
  textsSent = []
  hold = null
  held = []
  const { memoryDb } = await import('../src/lib/offlineDb')
  db = memoryDb()
  app = await start()
})
afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
})

describe('the copy, and opening without the computer', () => {
  it('opens the list, the project, scenes and entries from the copy after a restart', async () => {
    await usedBefore()
    expect(app.useApp.getState().hasCopy).toBe(true)
    app = await start()
    await settle()
    expect(app.useApp.getState().hasCopy).toBe(true)
    await app.project.getState().loadList()
    expect(app.project.getState()).toMatchObject({ listFromCopy: true, listError: '' })
    expect(app.project.getState().projects.map((p) => p.title)).toEqual(['The Ferry', 'The Gull'])
    expect(app.offline.getState().projects).toEqual([F])
    expect(await app.project.getState().open(F)).toBe(true)
    expect(app.project.getState().fromCopy).toBe(true)
    for (const [store, path] of [
      [app.scene, A],
      [app.scene, B],
      [app.entry, M]
    ] as const) {
      await open(path)
      expect(store.getState().buffer).toMatchObject({ text: disk(path), savedText: disk(path), waiting: false })
    }
  })

  it('a project never opened on this phone says so and opens nothing', async () => {
    await usedBefore()
    expect(await app.project.getState().open(G)).toBe(false)
    expect(app.project.getState().state).toBeNull()
    expect(h.toasts.join()).toContain('not on this phone yet')
  })

  it('a project the computer refuses to open does not open from the copy', async () => {
    await usedBefore()
    await connect()
    pcs.pc1.get(F)!.refuseOpen = 'project.json is damaged.'
    expect(await app.project.getState().open(F)).toBe(false)
    expect(app.project.getState().state).toBeNull()
  })

  it('a file the computer refuses to give does not open from the copy', async () => {
    await usedBefore()
    await connect()
    await app.project.getState().open(F)
    openOn.clear()
    expect(await app.scene.getState().open(F, A)).toBe(false)
    expect(app.scene.getState().loadError).toContain('not open')
  })

  it('without IndexedDB everything works with the computer, and nothing opens without it', async () => {
    db = { get: async () => null, put: async () => false, delete: async () => undefined, map: async () => [], keys: async () => [], clear: async () => false, size: async () => 0 }
    app = await start()
    await connect()
    expect(await app.project.getState().open(F)).toBe(true)
    await write(A, 'Alpha typed.')
    await wait(3000)
    expect(disk(A)).toBe('Alpha typed.')
    await app.scene.getState().leave()
    await app.project.getState().close()
    await disconnect()
    expect(app.useApp.getState().hasCopy).toBe(false)
    expect(await app.project.getState().open(F)).toBe(false)
  })

  it('the real IndexedDB code gives nothing, and no error, where there is no IndexedDB', async () => {
    const { indexedDb } = await import('../src/lib/offlineDb')
    const real = indexedDb()
    expect(await real.get('x')).toBeNull()
    expect(await real.put('x', 1)).toBe(false)
    expect(await real.keys('')).toEqual([])
    expect(await real.size()).toBe(0)
    expect(await real.clear('')).toBe(false)
    await real.delete('x')
  })

  it('keeps the copy up to date: own saves, changes on the computer, and files that are gone', async () => {
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    const { readFileCopy } = await import('../src/lib/offlineDb')
    await write(A, 'Alpha one, two and three.')
    await wait(3000)
    expect(await readFileCopy('pc1', F, A)).toMatchObject({ text: 'Alpha one, two and three.', hash: hashOf('Alpha one, two and three.') })
    // The same number of words: only the change event names it.
    desktopWrites(F, B, 'Beta six.')
    await wait(3000)
    expect(await readFileCopy('pc1', F, B)).toMatchObject({ text: 'Beta six.', hash: hashOf('Beta six.') })
    desktopDeletes(F, B)
    await wait(3000)
    expect(await readFileCopy('pc1', F, B)).toBeNull()
  })

  it('reads only what changed when the project is opened again, and all files after 30 minutes', async () => {
    await usedBefore()
    const reads = (): string[] => log.filter((l) => l.channel === 'novel:readFile').map((l) => String(l.args[1])).sort()
    expect(reads()).toEqual([M, A, B].sort())
    log = []
    pcs.pc1.get(F)!.files.set(B, fileOf('Beta two and three.'))
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    expect(reads()).toEqual([B])
    await app.project.getState().close()
    log = []
    await wait(31 * 60_000)
    await app.project.getState().open(F)
    await wait(3000)
    expect(reads()).toEqual([M, A, B].sort())
  })

  describe('files that are not read again', () => {
    const reads = (): string[] => log.filter((l) => l.channel === 'novel:readFile').map((l) => String(l.args[1]))
    const opened = async (): Promise<void> => {
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
    }
    const copyOf = async (path: string) => (await import('../src/lib/offlineDb')).readFileCopy('pc1', F, path)

    it('the phone’s own save, though the computer announces it before it answers', async () => {
      await opened()
      for (const [path, text] of [[A, 'Alpha one, two and three.'], [M, `${MARA} And rows.`]]) {
        await open(path)
        log = []
        await write(path, text)
        await wait(5000)
        expect(saves(path)).toHaveLength(1)
        expect(reads()).toEqual([])
        expect(await copyOf(path)).toMatchObject({ text, hash: hashOf(text) })
        // Known for good: another change does not bring it back.
        desktopWrites(F, B, `Beta ${text.length}.`)
        await wait(3000)
        expect(reads()).toEqual([B])
      }
    })

    it('but one changed on the computer right after that save is', async () => {
      await opened()
      await write(A, 'Alpha one, two and three.')
      await wait(1100)
      expect(disk(A)).toBe('Alpha one, two and three.')
      log = []
      // The same number of words, so only the event tells; the editor has let go of it.
      expect(await app.scene.getState().leave()).toBe(true)
      desktopWrites(F, A, 'Alpha six, two and three.')
      await wait(3000)
      expect(reads()).toEqual([A])
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha six, two and three.' })
    })

    it('an announced save is read when the connection was lost before the copies were looked at', async () => {
      await opened()
      await open(A)
      app.scene.getState().edit('Alpha one, two and three.')
      await app.scene.getState().saveNow()
      await disconnect()
      expect(await app.scene.getState().leave()).toBe(true)
      pcs.pc1.get(F)!.files.set(A, fileOf('Alpha six, two and three.'))
      log = []
      await connect()
      await app.project.getState().reopen(true)
      await wait(3000)
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha six, two and three.' })
    })

    it('after a first copy that was cut off: only what is still missing is read', async () => {
      const p = pcs.pc1.get(F)!
      for (let i = 0; i < 20; i++) {
        p.scenes.push({ id: `x${i}`, title: `X ${i}` })
        p.files.set(`manuscript/x${i}.md`, fileOf(`Scene number ${i}.`))
      }
      await connect()
      await app.project.getState().open(F)
      hold = (channel) => channel === 'novel:readFile' && reads().length >= 12
      await wait(3000)
      const first = new Set(reads())
      expect(first.size).toBe(12)
      hold = null
      await disconnect()
      log = []
      await connect()
      await app.project.getState().reopen(true)
      await wait(3000)
      expect(reads().filter((r) => first.has(r))).toEqual([])
      expect(reads()).toHaveLength(23 - 12)
      expect(await copyOf('manuscript/x19.md')).toMatchObject({ text: 'Scene number 19.' })
      // Done now, and 30 minutes after the oldest read every file is read again.
      log = []
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      expect(reads()).toEqual([B])
      log = []
      await wait(31 * 60_000)
      desktopWrites(F, B, 'Beta ten.')
      await wait(3000)
      expect(reads()).toHaveLength(23)
    })

    it('while one file can’t be read: the others are not read again with every change', async () => {
      await connect()
      const invoke = h.invoke
      h.invoke = (channel, args) => (channel === 'novel:readFile' && args[1] === M ? (log.push({ pc: 'pc1', channel, args }), Promise.reject(new Error('Access is denied.'))) : invoke(channel, args))
      await app.project.getState().open(F)
      await wait(3000)
      log = []
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      expect(reads().sort()).toEqual([M, B].sort())
    })
  })

  describe('a text the phone has already (its hash goes along with the read)', () => {
    const reads = (): unknown[][] => log.filter((l) => l.channel === 'novel:readFile').map((l) => l.args)
    const copyOf = async (path: string) => (await import('../src/lib/offlineDb')).readFileCopy('pc1', F, path)
    /** The project is open, every file was read, and that is over 30 minutes ago. */
    const copiedLongAgo = async (): Promise<void> => {
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
      expect(textsSent.sort()).toEqual([M, A, B].sort())
      await wait(31 * 60_000)
      log = []
      textsSent = []
    }
    /** All files are looked at again, set off by a change of B with the same number of words. */
    const lookAgain = async (): Promise<void> => {
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      expect(reads().map((r) => r[1]).sort()).toEqual([M, A, B].sort())
    }

    it('is asked for after 30 minutes, but not sent again; one that changed is', async () => {
      await copiedLongAgo()
      await lookAgain()
      expect(textsSent).toEqual([B])
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one.', hash: hashOf('Alpha one.') })
      expect(await copyOf(M)).toMatchObject({ text: MARA, hash: hashOf(MARA) })
      expect(await copyOf(B)).toMatchObject({ text: 'Beta six.', hash: hashOf('Beta six.') })
      // And they count as read: the next change brings only its own file.
      log = []
      desktopWrites(F, B, 'Beta ten.')
      await wait(3000)
      expect(reads().map((r) => r[1])).toEqual([B])
    })

    it('is not sent after a restart of the app either', async () => {
      await copiedLongAgo()
      await disconnect()
      app = await start()
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
      expect(reads()).toHaveLength(3)
      expect(textsSent).toEqual([])
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one.' })
    })

    it('comes whole from an older computer, which does not know the question', async () => {
      olderComputer = true
      await copiedLongAgo()
      await lookAgain()
      expect(textsSent.sort()).toEqual([M, A, B].sort())
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one.', hash: hashOf('Alpha one.') })
      expect(await copyOf(B)).toMatchObject({ text: 'Beta six.', hash: hashOf('Beta six.') })
    })

    it('is asked for whole when the phone lost its copy, though it was read in this run', async () => {
      await copiedLongAgo()
      const { fileKey } = await import('../src/lib/offlineDb')
      await db.delete(fileKey('pc1', F, A))
      await lookAgain()
      expect(textsSent.sort()).toEqual([A, B].sort())
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one.' })
    })

    it('a scene without a file and one that was emptied are sent as they are', async () => {
      const C = 'manuscript/c.md'
      pcs.pc1.get(F)!.scenes.push({ id: 'c', title: 'Scene C' })
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
      expect(await copyOf(C)).toMatchObject({ text: '', hash: '' })
      await wait(31 * 60_000)
      log = []
      textsSent = []
      desktopWrites(F, A, '')
      await wait(3000)
      expect(textsSent.sort()).toEqual([A, C].sort())
      expect(await copyOf(A)).toMatchObject({ text: '', hash: hashOf('') })
      expect(await copyOf(B)).toMatchObject({ text: 'Beta two.' })
      expect(reads().find((r) => r[1] === C)).toHaveLength(2)
    })

    it('a text kept from the phone’s own save is read whole once, as the computer has it', async () => {
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
      await write(A, 'Alpha one, two and three.')
      await wait(3000)
      expect(await app.scene.getState().leave()).toBe(true)
      await wait(31 * 60_000)
      textsSent = []
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      expect(textsSent.sort()).toEqual([A, B].sort())
      textsSent = []
      await wait(31 * 60_000)
      desktopWrites(F, B, 'Beta ten.')
      await wait(3000)
      expect(textsSent).toEqual([B])
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one, two and three.' })
    })

    it('an answer without a text for another hash than the one sent changes no copy', async () => {
      await copiedLongAgo()
      const invoke = h.invoke
      h.invoke = (channel, args) => (channel === 'novel:readFile' && args[1] === A ? Promise.resolve({ path: A, hash: 'other', same: true }) : invoke(channel, args))
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      expect(await copyOf(A)).toMatchObject({ text: 'Alpha one.', hash: hashOf('Alpha one.') })
    })

    it('another computer chosen while the phone’s copy is looked up: nothing is asked of it or kept', async () => {
      await copiedLongAgo()
      let go = (): void => undefined
      const slow = new Promise<void>((r) => (go = r))
      const get = db.get
      db.get = async <T>(key: string) => {
        if (key.startsWith('file')) await slow
        return get<T>(key)
      }
      desktopWrites(F, B, 'Beta six.')
      await wait(3000)
      await choose('pc2')
      h.connected = true
      go()
      await wait(3000)
      expect(reads()).toEqual([])
      expect((await db.keys('file')).filter((k) => k.includes('pc2'))).toEqual([])
    })
  })

  it('deleting the copies leaves the unsent text; switched off, nothing is copied', async () => {
    await usedBefore()
    await leftWaiting(A, 'Typed offline.')
    expect(await app.offline.getState().measure()).toBeGreaterThan(0)
    await app.offline.getState().deleteCopies()
    expect(await db.keys('')).toEqual([])
    expect(app.useApp.getState().hasCopy).toBe(false)
    expect(draftFor(A)).toMatchObject({ text: 'Typed offline.' })
    await app.offline.getState().setEnabled(false)
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    expect(await db.keys('')).toEqual([])
    expect(disk(A)).toBe('Typed offline.')
  })

  it('forgetting a computer deletes its copies and not the other one’s', async () => {
    await usedBefore()
    await choose('pc2')
    await usedBefore()
    app.useLink.setState((s) => ({ computers: s.computers.filter((c) => c.id !== 'pc1') }))
    await settle()
    const keys = await db.keys('')
    expect(keys.some((k) => k.includes('pc1'))).toBe(false)
    expect(keys.some((k) => k.includes('pc2'))).toBe(true)
  })

  it('a connection made while the copy is being read opens the project on the computer', async () => {
    await usedBefore()
    let go = (): void => undefined
    const slow = new Promise<void>((r) => (go = r))
    const get = db.get
    db.get = async <T>(key: string) => {
      await slow
      return get<T>(key)
    }
    const opening = app.project.getState().open(F)
    await settle()
    await connect()
    expect(app.project.getState().state).toBeNull()
    go()
    expect(await opening).toBe(true)
    await settle()
    expect(app.project.getState().fromCopy).toBe(false)
    await write(A, 'Sent at once.')
    await wait(3000)
    expect(disk(A)).toBe('Sent at once.')
  })

  it('a connection made while a file’s copy is being read brings the file up to date', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    pcs.pc1.get(F)!.files.set(A, fileOf('Newer on the computer.'))
    let go = (): void => undefined
    const slow = new Promise<void>((r) => (go = r))
    const get = db.get
    db.get = async <T>(key: string) => {
      if (key.startsWith('file')) await slow
      return get<T>(key)
    }
    const opening = app.scene.getState().open(F, A)
    await settle()
    await connect()
    go()
    expect(await opening).toBe(true)
    await settle()
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Newer on the computer.', savedText: 'Newer on the computer.' })
  })
})

describe('writing without the computer', () => {
  it('a scene that was planned but never written can be written, and is sent', async () => {
    pcs.pc1.get(F)!.scenes.push({ id: 'c', title: 'Scene C' })
    const C = 'manuscript/c.md'
    await usedBefore()
    await leftWaiting(C, 'The first words.')
    await app.project.getState().open(F)
    await write(C, 'The first words, and more.')
    await app.scene.getState().leave()
    await connect()
    expect(disk(C)).toBe('The first words, and more.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('a planned scene written there as well: the owner is asked', async () => {
    pcs.pc1.get(F)!.scenes.push({ id: 'c', title: 'Scene C' })
    const C = 'manuscript/c.md'
    await usedBefore()
    await leftWaiting(C, 'Mine.')
    pcs.pc1.get(F)!.files.set(C, fileOf('Theirs.'))
    await connect()
    expect(disk(C)).toBe('Theirs.')
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: C, state: 'needs', why: 'changed' }])
  })

  it('offline in the middle of an edit, then reconnected: the text waits and is sent', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Alpha one, and')
    await disconnect()
    app.scene.getState().edit('Alpha one, and more.')
    await wait(60_000)
    expect(app.scene.getState().buffer).toMatchObject({ waiting: true, error: null, unconfirmed: false, saving: null })
    expect(draftFor(A)).toMatchObject({ text: 'Alpha one, and more.' })
    expect(app.project.getState().fromCopy).toBe(false)
    await connect()
    expect(disk(A)).toBe('Alpha one, and more.')
    expect(app.scene.getState().buffer).toMatchObject({ waiting: false, savedText: 'Alpha one, and more.' })
    await wait(1000)
    expect(draftFor(A)).toBeUndefined()
  })

  it('typed back to the saved text while it waits: nothing waits any more', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Other.')
    await wait(3000)
    expect(app.scene.getState().buffer?.waiting).toBe(true)
    app.scene.getState().edit('Alpha one.')
    await settle()
    expect(app.scene.getState().buffer?.waiting).toBe(false)
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('a project from the copy sends nothing until the computer has opened it, then sends the text', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Written offline.')
    await wait(3000)
    hold = (channel) => channel === 'novel:openProject'
    log = []
    await connect()
    await wait(10_000)
    expect(app.project.getState().fromCopy).toBe(true)
    expect(log).toEqual([])
    hold = null
    for (const r of held.splice(0)) r.answer()
    await settle()
    expect(app.project.getState().fromCopy).toBe(false)
    expect(disk(A)).toBe('Written offline.')
    await wait(1000)
    expect(draftFor(A)).toBeUndefined()
  })

  it('goes on with the draft of a closed scene without asking, and keeps it', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'First.')
    await app.scene.getState().leave()
    await open(A)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'First.', savedText: 'Alpha one.', unconfirmed: true, waiting: true } })
    expect(draftFor(A)).toMatchObject({ text: 'First.', baseHash: hashOf('Alpha one.') })
  })

  it('changed on both sides: the owner is asked, and nothing is written over', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(3000)
    pcs.pc1.get(F)!.files.set(A, fileOf('Theirs.'))
    await connect()
    expect(disk(A)).toBe('Theirs.')
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', conflict: { diskText: 'Theirs.' } })
    await wait(1000)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    await app.scene.getState().keepMine()
    expect(disk(A)).toBe('Mine.')
    expect(snapshots).toEqual(['Theirs.'])
  })

  it('a draft that can’t be written is told once, and the text is still sent', async () => {
    await connect()
    await app.project.getState().open(F)
    h.writeFails.add('drafts')
    await write(A, 'Mine.')
    await wait(600)
    const told = (): number => h.toasts.filter((t) => t.includes('could not keep your unsent text')).length
    expect(told()).toBe(1)
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    expect(told()).toBe(1)
  })

  it('a draft the phone’s storage refused is written by itself once the storage works again', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    h.writeFails.add('drafts')
    await write(A, 'Mine, offline.')
    await wait(60_000)
    expect(draftFor(A)).toBeUndefined()
    h.writeFails.clear()
    await wait(6000)
    expect(draftFor(A)).toMatchObject({ text: 'Mine, offline.' })
    expect(h.toasts).toHaveLength(1)
  })

  it('going to the background writes typing at once', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Just typed.')
    expect(draftFor(A)).toBeUndefined()
    await app.editor.keepDraftsNow()
    expect(draftFor(A)).toMatchObject({ text: 'Just typed.' })
  })

  it('drafts that can’t be read are not replaced by what is typed, and nothing is lost once they can', async () => {
    await usedBefore()
    await leftWaiting(A, 'Old text of A.')
    await leftWaiting(B, 'Old text of B.')
    h.readFails.add('drafts')
    app = await start()
    await app.project.getState().open(F)
    await write(A, 'New text of A.')
    await wait(3000)
    expect(h.toasts.join()).toContain('could not read the unsent text')
    expect(draftFor(A)).toMatchObject({ text: 'Old text of A.' })
    expect(draftFor(B)).toMatchObject({ text: 'Old text of B.' })
    h.readFails.clear()
    app.scene.getState().edit('Newer text of A.')
    await wait(3000)
    const texts = Object.values(draftsOnPhone()).map((d) => d.text)
    expect(texts.sort()).toEqual(['Newer text of A.', 'Old text of A.', 'Old text of B.'])
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('Newer text of A.')
    expect(disk(B)).toBe('Old text of B.')
    // The earlier text of A was never shown to the owner: it stays in the list until they decide.
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, text: 'Old text of A.', state: 'needs' }])
  })

  it('deleting a scene or an entry without the computer is refused and changes nothing', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await write(M, 'Mara, mine.')
    expect(await app.project.getState().deleteScene('a')).toBe(false)
    expect(await app.project.getState().deleteChapter('c1')).toBe(false)
    expect(await app.project.getState().deleteEntry('mara')).toBe(false)
    await wait(1000)
    expect(app.scene.getState().buffer?.text).toBe('Mine.')
    expect(app.entry.getState().buffer?.text).toBe('Mara, mine.')
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    expect(draftFor(M)).toMatchObject({ text: 'Mara, mine.' })
  })

  it('a delete whose connection is lost brings the text back; one that worked leaves nothing waiting', async () => {
    await usedBefore()
    await connect()
    await app.project.getState().open(F)
    await write(M, 'Mara, mine.')
    hold = (channel) => channel === 'novel:deleteEntry'
    const deleting = app.project.getState().deleteEntry('mara')
    await settle()
    await disconnect()
    expect(await deleting).toBe(false)
    await settle()
    expect(app.entry.getState().buffer?.text).toBe('Mara, mine.')
    hold = null
    await connect()
    await wait(3000)
    app.entry.getState().edit('Mara, more.')
    expect(await app.project.getState().deleteEntry('mara')).toBe(true)
    await wait(1000)
    expect(app.entry.getState().buffer).toBeNull()
    expect(draftFor(M)).toBeUndefined()
    expect(disk(M)).toBeUndefined()
  })

  it('Accept, Restore and a replacement need the computer: the text goes back as it was', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(3000)
    expect(await app.scene.getState().applyText('From the AI.')).toBe(false)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', waiting: true })
    expect(app.scene.getState().buffer?.error).toContain('needs your computer')
    expect(await app.scene.getState().restoreVersion(A, 'An old version.')).toContain('needs your computer')
    expect(app.scene.getState().buffer?.text).toBe('Mine.')
    await wait(1000)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    expect(draftFor(A)?.unanswered).toBeUndefined()
    await connect()
    await wait(6000)
    expect(disk(A)).toBe('Mine.')
    expect(app.scene.getState().buffer?.error).toBeNull()
    expect(saves().map((s) => s.text)).toEqual(['Mine.'])
  })
})

describe('a save whose answer was lost', () => {
  const lostSave = async (text: string, landed: boolean): Promise<void> => {
    hold = (channel) => channel === 'novel:saveFile'
    app.scene.getState().edit(text)
    await wait(3000)
    expect(held).toHaveLength(1)
    if (landed) held[0].land()
    hold = null
    await disconnect()
  }
  const opened = async (): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
  }

  for (const landed of [true, false]) {
    it(`${landed ? 'landed' : 'not landed'}, then more typing: the newer text is saved without a question`, async () => {
      await opened()
      await lostSave('Alpha, sent.', landed)
      app.scene.getState().edit('Alpha, sent and more.')
      await wait(1000)
      await connect()
      await wait(3000)
      expect(app.scene.getState().buffer).toMatchObject({ conflict: null, savedText: 'Alpha, sent and more.', unanswered: [] })
      expect(disk(A)).toBe('Alpha, sent and more.')
      if (landed) expect(snapshots).toContain('Alpha, sent.')
    })
  }

  it('the text, and that it is being sent, are on the phone before the request goes out', async () => {
    await opened()
    const atSending: (Kept | undefined)[] = []
    hold = (channel) => {
      if (channel === 'novel:saveFile') atSending.push(draftFor(A))
      return false
    }
    app.scene.getState().edit('Alpha, sent at once.')
    await app.scene.getState().saveNow()
    expect(atSending).toMatchObject([{ text: 'Alpha, sent at once.', unanswered: ['Alpha, sent at once.'] }])
    await app.scene.getState().leave()
    await wait(3000)
    await disconnect()
    await leftWaiting(B, 'Beta, waiting.')
    atSending.length = 0
    hold = (channel) => {
      if (channel === 'novel:saveFile') atSending.push(draftFor(B))
      return false
    }
    await connect()
    expect(atSending).toMatchObject([{ text: 'Beta, waiting.', unanswered: ['Beta, waiting.'] }])
  })

  it('landed, then more typing and the app is killed: the draft knows it as the owner’s own', async () => {
    await opened()
    await lostSave('Alpha, sent.', true)
    app.scene.getState().edit('Alpha, sent and more.')
    await wait(1000)
    app = await start()
    await connect()
    await wait(1000)
    expect(disk(A)).toBe('Alpha, sent and more.')
    expect(snapshots).toContain('Alpha, sent.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('two lost saves in a row, only the first one landed', async () => {
    await opened()
    await lostSave('One.', true)
    // Connected again, and the next save is lost too, before the computer had it.
    h.connected = true
    openOn = new Set([F])
    await lostSave('Two.', false)
    app.scene.getState().edit('Three.')
    await wait(1000)
    await connect()
    await wait(3000)
    expect(app.scene.getState().buffer?.conflict).toBeNull()
    expect(disk(A)).toBe('Three.')
  })

  it('landed, then undone back to the old text: the old text is saved again', async () => {
    await opened()
    await lostSave('Changed.', true)
    app.scene.getState().undo()
    expect(app.scene.getState().buffer?.text).toBe('Alpha one.')
    await wait(1000)
    await connect()
    await wait(3000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha one.', conflict: null, unconfirmed: false })
    expect(disk(A)).toBe('Alpha one.')
  })

  it('somebody else’s text on top is still a question', async () => {
    await opened()
    await lostSave('Mine, sent.', true)
    pcs.pc1.get(F)!.files.set(A, fileOf('Theirs, on top.'))
    app.scene.getState().edit('Mine, newer.')
    await wait(1000)
    await connect()
    await wait(3000)
    expect(app.scene.getState().buffer?.conflict).toMatchObject({ diskText: 'Theirs, on top.' })
    expect(disk(A)).toBe('Theirs, on top.')
  })

  it('an Accept that landed, its answer lost: the old text never goes over it without a question', async () => {
    await opened()
    hold = (channel) => channel === 'novel:saveFile'
    const accepted = app.scene.getState().applyText('Accepted.')
    await settle()
    expect(held).toHaveLength(1)
    held[0].land()
    hold = null
    await disconnect()
    expect(await accepted).toBe(false)
    expect(app.scene.getState().buffer?.text).toBe('Alpha one.')
    await connect()
    await wait(6000)
    expect(disk(A)).toBe('Accepted.')
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha one.', conflict: { diskText: 'Accepted.' } })
  })

  it('a kill during an Accept never puts the old text back over the accepted one', async () => {
    await opened()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    hold = (channel) => channel === 'novel:saveFile'
    void app.scene.getState().applyText('From the AI.')
    await settle()
    held[0].land()
    hold = null
    h.connected = false
    held = []
    app = await start()
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('From the AI.')
  })
})

describe('a file that is gone from the computer', () => {
  const goneOnScreen = async (path: string): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
    await write(path, 'Mine.')
    const p = pcs.pc1.get(F)!
    p.files.delete(path)
    p.scenes = p.scenes.filter((s) => `manuscript/${s.id}.md` !== path)
    await wait(3000)
    expect((path === M ? app.entry : app.scene).getState().buffer).toMatchObject({ text: 'Mine.', conflict: { diskHash: '' } })
  }

  it('a scene: "keep mine" and "use the computer’s" do nothing', async () => {
    await goneOnScreen(A)
    log = []
    await app.scene.getState().keepMine()
    app.scene.getState().useDisk()
    await wait(6000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', conflict: { diskHash: '' } })
    expect(saves()).toEqual([])
    expect(disk(A)).toBeUndefined()
  })

  it('a scene kept on the phone waits in the list, and is sent once the scene is restored', async () => {
    await goneOnScreen(A)
    expect(await app.scene.getState().keepOnPhone()).toBe(true)
    expect(app.scene.getState().buffer).toBeNull()
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, project: 'The Ferry', name: 'Scene A', text: 'Mine.', state: 'needs', why: 'gone' }])
    await disconnect()
    await connect()
    expect(disk(A)).toBeUndefined()
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    // Restored from the trash on the computer, with the text it had.
    pcs.pc1.get(F)!.scenes.push({ id: 'a', title: 'Scene A' })
    desktopWrites(F, A, 'Alpha one.')
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('stays on screen when the phone could not keep it', async () => {
    await goneOnScreen(A)
    h.writeFails.add('drafts')
    expect(await app.scene.getState().keepOnPhone()).toBe(false)
    expect(app.scene.getState().buffer?.text).toBe('Mine.')
  })

  it('thrown away: gone at once, so a kill does not bring it back', async () => {
    await goneOnScreen(A)
    app.scene.getState().throwAway()
    await settle()
    expect(app.scene.getState().buffer).toBeNull()
    expect(draftFor(A)).toBeUndefined()
  })

  it('an entry is made again only when the owner says so', async () => {
    await goneOnScreen(M)
    await disconnect()
    await connect()
    await wait(6000)
    expect(disk(M)).toBeUndefined()
    await app.entry.getState().keepMine()
    expect(disk(M)).toBe('Mine.')
    expect(app.entry.getState().buffer).toMatchObject({ conflict: null, savedText: 'Mine.' })
  })

  it('a clean file on screen keeps its text when it is gone after a reconnect', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await disconnect()
    pcs.pc1.get(F)!.files.delete(A)
    await connect()
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha one.', changedOnDisk: 'deleted' })
  })
})

describe('sending what waits', () => {
  it('killed before it was sent: the text goes out at the next connection, with no project open', async () => {
    await usedBefore()
    await leftWaiting(A, 'Written on the train.')
    app = await start()
    expect(await app.editor.loadDrafts()).toBe(true)
    expect(app.sync.waitingDrafts()).toMatchObject([{ project: 'The Ferry', name: 'Scene A', path: A, folder: F, text: 'Written on the train.', state: 'waiting' }])
    expect(app.sync.hasUnsent(F, A)).toBe(true)
    expect(app.sync.unsentCount('pc1')).toBe(1)
    expect(app.sync.unsentCount('pc2')).toBe(0)
    await connect()
    expect(disk(A)).toBe('Written on the train.')
    expect(saves()).toMatchObject([{ baseHash: hashOf('Alpha one.'), snapshot: true, refuseIfJournal: true }])
    expect(app.sync.waitingDrafts()).toEqual([])
    const { readFileCopy } = await import('../src/lib/offlineDb')
    expect(await readFileCopy('pc1', F, A)).toMatchObject({ text: 'Written on the train.', hash: hashOf('Written on the train.') })
  })

  it('counts the words of a scene for the daily goal, not those of an entry', async () => {
    await usedBefore()
    await leftWaiting(A, 'Alpha one, and three more.')
    await leftWaiting(M, `${MARA} Far out at sea.`)
    await connect()
    const { useGoals } = await import('../src/stores/goals')
    expect(Object.values(useGoals.getState().days).map((d) => d.words)).toEqual([3])
  })

  it('changed on the computer too: nothing is sent, the reason is kept, and opening the scene asks', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    pcs.pc1.get(F)!.files.set(A, fileOf('Theirs.'))
    await connect()
    expect(saves()).toEqual([])
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, state: 'needs', why: 'changed' }])
    await app.project.getState().open(F)
    await open(A)
    expect(app.scene.getState().offer).toMatchObject({ draft: { text: 'Mine.' }, fileChanged: true })
    app.scene.getState().restoreDraft()
    await wait(3000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', conflict: { diskText: 'Theirs.' } })
    expect(disk(A)).toBe('Theirs.')
  })

  it('the computer already has the text: the draft is forgotten and nothing is sent', async () => {
    await usedBefore()
    await leftWaiting(A, 'Same.')
    pcs.pc1.get(F)!.files.set(A, fileOf('Same.'))
    await connect()
    expect(saves()).toEqual([])
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('unsaved changes in the computer’s editor: nothing is written; a later try sends it', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    pcs.pc1.get(F)!.journals.add(A)
    await connect()
    expect(disk(A)).toBe('Alpha one.')
    const [item] = app.sync.waitingDrafts()
    expect(item).toMatchObject({ state: 'needs', why: 'refused' })
    expect(draftFor(A)?.unanswered).toBeUndefined()
    pcs.pc1.get(F)!.journals.clear()
    await app.sync.retryDraft(item.key)
    expect(disk(A)).toBe('Mine.')
  })

  it('a scene deleted while offline stays in the list; an entry is never made again by itself', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    await leftWaiting(M, 'Mara, mine.')
    desktopDeletes(F, A)
    desktopDeletes(F, M)
    await connect()
    await disconnect()
    await connect()
    expect(disk(A)).toBeUndefined()
    expect(disk(M)).toBeUndefined()
    expect(app.sync.waitingDrafts().map((d) => [d.path, d.state, d.why])).toEqual(expect.arrayContaining([[A, 'needs', 'gone'], [M, 'needs', 'gone']]))
  })

  it('the owner emptied a scene that is gone: still not taken as sent', async () => {
    await usedBefore()
    await leftWaiting(A, '')
    desktopDeletes(F, A)
    await connect()
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, text: '', state: 'needs', why: 'gone' }])
  })

  it('the project is gone: the copy stays open, the text needs the owner, and they are told once', async () => {
    await usedBefore()
    await leftWaiting(B, 'Mine, B.')
    await app.project.getState().open(F)
    await write(A, 'Mine, A.')
    await wait(1000)
    pcs.pc1.delete(F)
    await connect()
    expect(app.project.getState()).toMatchObject({ fromCopy: true, copyRefused: 'This folder is not there any more.' })
    expect(app.scene.getState().buffer?.text).toBe('Mine, A.')
    expect(app.sync.waitingDrafts().find((d) => d.path === B)).toMatchObject({ state: 'needs', why: 'project' })
    await disconnect()
    await connect()
    expect(h.toasts.filter((t) => t.includes('couldn’t open'))).toHaveLength(1)
    expect(draftFor(A)).toMatchObject({ text: 'Mine, A.' })
    expect(saves()).toEqual([])
  })

  it('a lost answer stops the sending until the next connection; the text arrives once', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine, A.')
    await leftWaiting(B, 'Mine, B.')
    hold = (channel) => channel === 'novel:saveFile'
    await connect()
    expect(held).toHaveLength(1)
    expect(app.sync.waitingDrafts().filter((d) => d.state === 'sending')).toHaveLength(1)
    held[0].land()
    hold = null
    await disconnect()
    expect(app.sync.waitingDrafts()).toHaveLength(2)
    await connect()
    expect(disk(A)).toBe('Mine, A.')
    expect(disk(B)).toBe('Mine, B.')
    expect(saves()).toHaveLength(2)
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('opening a file that is being sent waits for the answer, and one the editor has is left to it', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    await connect()
    await app.project.getState().open(F)
    const opening = app.scene.getState().open(F, A)
    await settle()
    expect(app.scene.getState().loading).toBe(true)
    expect(app.sync.throwAwayDraft(app.sync.waitingDrafts()[0].key)).toBe(false)
    hold = null
    for (const r of held.splice(0)) r.answer()
    expect(await opening).toBe(true)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'Mine.', savedText: 'Mine.' } })
    // Open with unsent text: only the editor sends it.
    await disconnect()
    app.scene.getState().edit('Mine, newer.')
    await wait(3000)
    log = []
    await connect()
    expect(saves()).toHaveLength(1)
    expect(saves()[0].refuseIfJournal).toBeUndefined()
    expect(disk(A)).toBe('Mine, newer.')
  })

  it('a draft that changed while its save was under way is not forgotten', async () => {
    await usedBefore()
    await leftWaiting(A, 'First.')
    hold = (channel) => channel === 'novel:saveFile'
    await connect()
    expect(held).toHaveLength(1)
    // The same place, another text (as the editor stores it).
    const key = `pc1\n${F}\n${A}`
    const { draftAt } = app.editor
    Object.assign(draftAt(key)!, { text: 'Second.', savedAt: Date.now() + 1 })
    hold = null
    for (const r of held.splice(0)) r.answer()
    await settle()
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, text: 'Second.' }])
    await disconnect()
    await connect()
    expect(disk(A)).toBe('Second.')
  })

  it('a save still under way after the editor let go: the sending waits for it', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'One.')
    hold = (channel) => channel === 'novel:saveFile'
    await wait(3000)
    expect(held).toHaveLength(1)
    app.scene.getState().edit('Two.')
    await settle()
    app.scene.getState().drop()
    void app.sync.sendDrafts()
    await wait(3000)
    expect(held).toHaveLength(1)
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    expect(disk(A)).toBe('Two.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('two computers: a text goes only to the one it was written for', async () => {
    await usedBefore()
    await leftWaiting(A, 'For the first one.')
    await choose('pc2')
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    expect(disk(A, F, 'pc2')).toBe('Alpha one.')
    expect(app.sync.waitingDrafts()).toEqual([])
    await choose('pc1')
    await connect()
    expect(disk(A)).toBe('For the first one.')
    expect(disk(A, F, 'pc2')).toBe('Alpha one.')
  })

  it('a switch to another computer in the middle of the sending sends nothing there', async () => {
    await usedBefore()
    await leftWaiting(A, 'For the first one.')
    hold = (channel) => channel === 'novel:readFile'
    await connect()
    expect(held).toHaveLength(1)
    hold = null
    const read = held.splice(0)[0]
    await choose('pc2')
    h.connected = true
    read.answer()
    await wait(3000)
    expect(saves()).toEqual([])
    expect(draftFor(A)).toMatchObject({ text: 'For the first one.' })
  })

  it('unreadable drafts are never taken for "nothing waits"', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    h.readFails.add('drafts')
    app = await start()
    await connect()
    expect(saves()).toEqual([])
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    h.readFails.clear()
    await app.project.getState().open(F)
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
  })

  it('a draft of an older version of the app, and one found beside a newer text, are listed but never sent by themselves', async () => {
    await usedBefore()
    const base = hashOf('Alpha one.')
    h.prefs.set(
      'drafts',
      JSON.stringify({
        [`${F}\n${A}`]: { text: 'Old format.', baseHash: base, savedAt: 1 },
        [`pc1\n${F}\n${A}\n2`]: { text: 'Found beside it.', baseHash: base, savedAt: 2, earlier: true }
      })
    )
    app = await start()
    await connect()
    await app.sync.sendDrafts()
    await wait(3000)
    expect(saves()).toEqual([])
    expect(app.sync.waitingDrafts()).toMatchObject([
      { text: 'Found beside it.', state: 'needs', canOpen: false },
      { text: 'Old format.', state: 'needs', canOpen: true }
    ])
  })

  it('thrown away from the list: forgotten at once', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    const [item] = app.sync.waitingDrafts()
    expect(app.sync.throwAwayDraft(item.key)).toBe(true)
    await settle()
    expect(draftFor(A)).toBeUndefined()
    await connect()
    expect(disk(A)).toBe('Alpha one.')
  })
})

describe('quick notes and waiting text', () => {
  it('a note for an entry with unsent text waits until that text is sent', async () => {
    await usedBefore()
    await leftWaiting(M, `${MARA} Far.`)
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await useCapture.getState().submit({ folder: F, projectTitle: 'The Ferry', entryId: 'mara', entryName: 'Mara', text: 'A note.' })
    // The draft's save is held back, so the note meets the waiting draft.
    hold = (channel, args) => channel === 'novel:saveFile' && (args[0] as NovelSaveRequest).text.endsWith('Far.')
    await connect()
    await wait(1000)
    expect(Object.values(useCapture.getState().holds)[0]?.message).toBe('Waits until your text in “Mara” is sent.')
    expect(disk(M)).toBe(MARA)
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(1000)
    expect(disk(M)).toContain('She sails. Far.')
    expect(disk(M)).toContain('A note.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })
})

describe('a file that can’t be saved from here (read-only)', () => {
  const readOnlyWith = async (text: string, waiting: string): Promise<void> => {
    await usedBefore()
    await leftWaiting(A, waiting)
    pcs.pc1.get(F)!.files.set(A, { text, hash: 'bytes', readOnly: true })
  }

  it('its draft survives a reload, a change and a reconnect, and is offered once the file can be saved again', async () => {
    await readOnlyWith('Alpha ?.', 'Mine.')
    await connect()
    await app.project.getState().open(F)
    await open(A)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { readOnly: true } })
    await app.scene.getState().resync()
    pcs.pc1.get(F)!.files.set(A, { text: 'Alpha ??.', hash: 'bytes2', readOnly: true })
    changed('pc1', F, A)
    await wait(1000)
    await disconnect()
    await connect()
    await app.scene.getState().loadFromDisk()
    await wait(6000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Alpha ??.', readOnly: true })
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    desktopWrites(F, A, 'Alpha one.')
    await wait(1000)
    expect(app.scene.getState()).toMatchObject({ offer: { draft: { text: 'Mine.' }, fileChanged: false }, buffer: { text: 'Alpha one.', readOnly: false } })
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  })

  it('that reads as the very text of the draft is not taken for the computer having it', async () => {
    await readOnlyWith('Mine ?.', 'Mine ?.')
    await connect()
    await wait(1000)
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, state: 'needs', why: 'refused' }])
    expect(draftFor(A)).toMatchObject({ text: 'Mine ?.' })
  })

  it('that turned read-only under unsaved text: the text is sent once the file can be saved again', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    pcs.pc1.get(F)!.files.get(A)!.readOnly = true
    app.scene.getState().edit('Mine.')
    await wait(2000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', readOnly: true })
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    pcs.pc1.get(F)!.files.get(A)!.readOnly = false
    await disconnect()
    await connect()
    await wait(2000)
    expect(disk(A)).toBe('Mine.')
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', savedText: 'Mine.', readOnly: false, error: null })
  })
})

describe('a text gone back to with undo while the newer one is being saved', () => {
  /** "Mine." is on the computer; the save of "Mine, more." is under way when the owner undoes it. */
  const undone = async (): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(2000)
    expect(disk(A)).toBe('Mine.')
    app.scene.getState().edit('Mine, more.')
  }

  it('is kept when the save is refused because the file was replaced by one that can’t be saved', async () => {
    await undone()
    // Other bytes, read as the same text: the owner's file is not there any more.
    Object.assign(pcs.pc1.get(F)!.files.get(A)!, { readOnly: true, hash: 'other bytes' })
    hold = (channel) => channel === 'novel:saveFile'
    await wait(2000)
    app.scene.getState().undo()
    expect(app.scene.getState().buffer?.text).toBe('Mine.')
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(1000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', readOnly: true })
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    await app.scene.getState().leave()
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  })

  it('is kept when the computer answers with an error, which can come after it has written', async () => {
    const { afterSave, loadBuffer, mustKeep, saving, edit } = await import('../src/lib/autosave')
    const opened = loadBuffer(F, { path: A, text: 'Mine.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    const back = edit(saving(edit(opened, 'Mine, more.')), 'Mine.')
    expect(mustKeep(afterSave(back, 'Mine, more.', { ok: false, reason: 'error', error: 'The disk is full.' }))).toBe(true)
    // Nothing was undone: the text is unsaved as before, and a replacement taken back out leaves nothing to keep.
    expect(afterSave(saving(edit(opened, 'Mine, more.')), 'Mine, more.', { ok: false, reason: 'readOnly' }).unconfirmed).toBe(false)
  })
})

describe('drafts that could not be read when a file was opened', () => {
  const openedBlind = async (connected: boolean): Promise<void> => {
    await usedBefore()
    await leftWaiting(A, 'Unsent, from yesterday.')
    h.readFails.add('drafts')
    app = await start()
    if (connected) await connect()
    await app.project.getState().open(F)
    await open(A)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'Alpha one.' } })
  }
  /** The texts put aside beside a newer one. */
  const earlier = (): string[] =>
    Object.entries(draftsOnPhone())
      .filter(([key]) => key.split('\n').length === 4)
      .map(([, d]) => d.text)

  for (const connected of [true, false]) {
    it(`nothing typed: the draft is offered by itself, and typing can’t replace it (${connected ? 'with' : 'without'} the computer)`, async () => {
      await openedBlind(connected)
      h.readFails.clear()
      // Read again by itself, without anybody asking.
      await wait(6000)
      expect(app.scene.getState().offer).toMatchObject({ draft: { text: 'Unsent, from yesterday.' }, fileChanged: false })
      app.scene.getState().edit('Alpha one. x')
      await wait(1000)
      expect(app.scene.getState().buffer?.text).toBe('Alpha one.')
      expect(draftFor(A)).toMatchObject({ text: 'Unsent, from yesterday.' })
      expect(earlier()).toEqual([])
      app.scene.getState().restoreDraft()
      if (!connected) await connect()
      await wait(2000)
      expect(disk(A)).toBe('Unsent, from yesterday.')
      expect(app.sync.waitingDrafts()).toEqual([])
    })
  }

  it('the very keystroke that makes them readable again keeps both texts', async () => {
    await openedBlind(false)
    h.readFails.clear()
    app.scene.getState().edit('New.')
    // Let go of at once, while the drafts are still being read.
    app.scene.getState().drop()
    await wait(6000)
    expect(draftFor(A)).toMatchObject({ text: 'New.' })
    expect(earlier()).toEqual(['Unsent, from yesterday.'])
  })

  it('typed back to the old text before they were read: offered, not put aside', async () => {
    await openedBlind(false)
    app.scene.getState().edit('New.')
    await wait(700)
    app.scene.getState().edit('Alpha one.')
    await wait(700)
    h.readFails.clear()
    await wait(6000)
    expect(app.scene.getState().offer).toMatchObject({ draft: { text: 'Unsent, from yesterday.' } })
    expect(earlier()).toEqual([])
  })

  it('a newer text saved on the computer meanwhile: the old one is put aside, never sent over it', async () => {
    await openedBlind(true)
    app.scene.getState().edit('New.')
    await wait(2000)
    app.scene.getState().edit('Alpha one.')
    await wait(2000)
    expect(disk(A)).toBe('Alpha one.')
    h.readFails.clear()
    await wait(6000)
    expect(app.scene.getState().offer).toBeNull()
    expect(earlier()).toEqual(['Unsent, from yesterday.'])
    await app.scene.getState().leave()
    await wait(3000)
    expect(disk(A)).toBe('Alpha one.')
  })

  it('read while an Accept is being saved: the old draft is not forgotten with it', async () => {
    await openedBlind(true)
    hold = (channel) => channel === 'novel:saveFile'
    const done = app.scene.getState().applyText('From the AI.')
    await settle()
    h.readFails.clear()
    await wait(6000)
    hold = null
    for (const r of held.splice(0)) r.answer()
    expect(await done).toBe(true)
    await wait(1000)
    expect(earlier()).toEqual(['Unsent, from yesterday.'])
  })

  it('a draft that could be read only while the file’s copy was being read is gone on with', async () => {
    await usedBefore()
    await leftWaiting(A, 'Unsent, from yesterday.')
    h.readFails.add('drafts')
    app = await start()
    await app.project.getState().open(F)
    const real = db.get.bind(db)
    let go = (): void => undefined
    db.get = (async (key: string) => {
      if (key.includes(A)) await new Promise<void>((r) => (go = r))
      return real(key)
    }) as typeof db.get
    const opening = app.scene.getState().open(F, A)
    await settle()
    h.readFails.clear()
    expect(await app.editor.loadDrafts()).toBe(true)
    go()
    expect(await opening).toBe(true)
    db.get = real
    expect(app.scene.getState().buffer?.text).toBe('Unsent, from yesterday.')
  })

  it('closed again without typing: the draft is sent once it can be read', async () => {
    await openedBlind(true)
    await app.scene.getState().leave()
    h.readFails.clear()
    await wait(6000)
    expect(disk(A)).toBe('Unsent, from yesterday.')
  })
})

describe('what is written to Preferences, and when', () => {
  it('typing without a pause is kept every two seconds', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await open(A)
    const typed: { text: string; at: number }[] = []
    for (let i = 1; i <= 30; i++) {
      const text = 'x'.repeat(i)
      app.scene.getState().edit(text)
      typed.push({ text, at: Date.now() })
      await wait(300)
      const kept = typed.findIndex((t) => t.text === draftFor(A)?.text)
      const firstLost = typed[kept + 1]
      if (firstLost) expect(Date.now() - firstLost.at).toBeLessThanOrEqual(2000)
    }
    expect(draftFor(A)).toBeDefined()
  })

  it('a text typed back to the saved one is forgotten at once', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(600)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    app.scene.getState().edit('Alpha one.')
    await settle()
    expect(draftFor(A)).toBeUndefined()
  })

  it('an autosave without a connection writes the text once', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await open(A)
    h.written = []
    app.scene.getState().edit('Mine.')
    await wait(10_000)
    expect(app.scene.getState().buffer).toMatchObject({ waiting: true, error: null })
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    expect(h.written.filter((k) => k === 'drafts')).toHaveLength(1)
  })

  it('a save without a connection right after typing writes what the pause had not written yet, once', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await open(A)
    h.written = []
    app.scene.getState().edit('Mine.')
    await app.scene.getState().saveNow()
    await settle()
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    await wait(10_000)
    expect(h.written.filter((k) => k === 'drafts')).toHaveLength(1)
  })
})

describe('other lists that could not be read at the start', () => {
  const to = { folder: F, projectTitle: 'The Ferry', entryId: 'mara', entryName: 'Mara' }

  it('the waiting quick notes are never written over, and are sent once they can be read', async () => {
    await usedBefore()
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await useCapture.getState().submit({ ...to, text: 'First note.' })
    expect(h.prefs.get('captureQueue')).toContain('First note.')
    app = await start()
    h.readFails.add('captureQueue')
    const again = (await import('../src/stores/capture')).useCapture
    await again.getState().init()
    expect(h.toasts.join()).toContain('notes')
    // Refused, with the text still in the box: it could not be kept, and what is stored is not replaced.
    expect(await again.getState().submit({ ...to, text: 'Second note.' })).toMatchObject({ status: 'failed' })
    await again.getState().retry()
    expect(h.prefs.get('captureQueue')).toContain('First note.')
    h.readFails.clear()
    expect(await again.getState().submit({ ...to, text: 'Third note.' })).toMatchObject({ status: 'queued' })
    expect(h.prefs.get('captureQueue')).toContain('First note.')
    expect(h.prefs.get('captureQueue')).toContain('Third note.')
    await connect()
    await wait(1000)
    expect(disk(M)).toMatch(/First note\.[^]*Third note\./)
    expect(disk(M)).not.toContain('Second note.')
  })

  it('the quick notes are read again by themselves', async () => {
    await usedBefore()
    const note = { id: 'n1', computerId: 'pc1', ...to, text: 'Kept.', createdAt: 1, block: '**x**\nKept.' }
    h.prefs.set('captureQueue', JSON.stringify({ pc1: [note] }))
    h.readFails.add('captureQueue')
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await connect()
    h.readFails.clear()
    await wait(6000)
    expect(disk(M)).toContain('Kept.')
  })

  it('the days of the word goal are never written over', async () => {
    const { useGoals, countSave } = await import('../src/stores/goals')
    const { dayKey } = await import('../src/lib/goals')
    h.prefs.set('goals', JSON.stringify({ goal: 500, days: { [dayKey(Date.now())]: { words: 100, goal: 500 } } }))
    h.readFails.add('goals')
    await useGoals.getState().init()
    countSave({ folder: F, path: A, before: 'One.', text: 'One two three.', applying: false })
    await settle()
    expect(JSON.parse(h.prefs.get('goals')!)).toMatchObject({ goal: 500 })
    h.readFails.clear()
    countSave({ folder: F, path: A, before: 'One.', text: 'One two.', applying: false })
    await settle()
    const stored = JSON.parse(h.prefs.get('goals')!) as { goal: number; days: Record<string, { words: number; goal: number }> }
    expect(stored).toEqual({ goal: 500, days: { [dayKey(Date.now())]: { words: 103, goal: 500 } } })
    expect(useGoals.getState().goal).toBe(500)
  })
})

describe('a draft of an older version of the app (no computer in its key)', () => {
  const OLD = `${F}\n${A}`
  const withOld = async (): Promise<void> => {
    await usedBefore()
    h.prefs.set('drafts', JSON.stringify({ [OLD]: { text: 'From long ago.', baseHash: hashOf('Alpha one.'), savedAt: 1 } }))
    app = await start()
    await app.project.getState().open(F)
  }

  it('is offered, not gone on with, when the file opens from the copy; nothing is sent before the answer', async () => {
    await withOld()
    await open(A)
    expect(app.scene.getState()).toMatchObject({ buffer: { text: 'Alpha one.' }, offer: { draft: { text: 'From long ago.' }, fileChanged: false } })
    await connect()
    await wait(6000)
    expect(saves()).toEqual([])
    expect(draftsOnPhone()[OLD]).toBeDefined()
  })

  it('brought back: it moves to the key of this computer in one write, and is not offered again', async () => {
    await withOld()
    await open(A)
    app.scene.getState().restoreDraft()
    await settle()
    expect(Object.keys(draftsOnPhone())).toEqual([`pc1\n${F}\n${A}`])
    expect(draftFor(A)).toMatchObject({ text: 'From long ago.' })
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('From long ago.')
    await app.scene.getState().leave()
    expect(draftsOnPhone()).toEqual({})
    await open(A)
    expect(app.scene.getState().offer).toBeNull()
  })

  it('thrown away: forgotten at once', async () => {
    await withOld()
    await open(A)
    app.scene.getState().discardDraft()
    await settle()
    expect(draftsOnPhone()).toEqual({})
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'Alpha one.' } })
  })

  it('beside a newer text of the file it stays until it was offered too', async () => {
    await withOld()
    const key = `pc1\n${F}\n${A}`
    h.prefs.set('drafts', JSON.stringify({ ...draftsOnPhone(), [key]: { text: 'Newer.', baseHash: hashOf('Alpha one.'), savedAt: 2 } }))
    app = await start()
    await app.project.getState().open(F)
    await open(A)
    expect(app.scene.getState().buffer?.text).toBe('Newer.')
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('Newer.')
    expect(Object.keys(draftsOnPhone())).toEqual([OLD])
    await app.scene.getState().leave()
    await open(A)
    expect(app.scene.getState().offer).toMatchObject({ draft: { text: 'From long ago.' }, fileChanged: true })
  })

  it('without a copy of the file nothing is opened on it', async () => {
    await withOld()
    for (const key of await db.keys('')) if (key.endsWith(A)) await db.delete(key)
    expect(await app.scene.getState().open(F, A)).toBe(false)
    expect(app.scene.getState().loadError).toContain('not on this phone yet')
    expect(draftsOnPhone()[OLD]).toBeDefined()
  })
})

describe('another project in the same folder', () => {
  /** The folder holds another project now, with the same files. */
  const swap = (): void => {
    pcs.pc1.set(F, { ...project('The Other'), id: 'other' })
  }
  const kept = (): string[] => Object.values(draftsOnPhone()).map((d) => d.text)

  it('a waiting text is not sent to it, also when the file there is the same', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    swap()
    await connect()
    await wait(3000)
    expect(saves()).toEqual([])
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, text: 'Mine.', state: 'needs', why: 'project', canOpen: false }])
    expect(app.sync.waitingDrafts()[0].reason).toContain('nother project')
    // The first one is back: the text goes.
    pcs.pc1.set(F, project('The Ferry'))
    await disconnect()
    await connect()
    expect(disk(A)).toBe('Mine.')
  })

  it('its files neither show, replace nor forget the text of the first one', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    swap()
    await connect()
    await app.project.getState().open(F)
    await open(A)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'Alpha one.' } })
    expect(await app.scene.getState().applyText('An AI text.')).toBe(true)
    expect(kept()).toEqual(['Mine.'])
    app.scene.getState().edit('Text of the other project.')
    await wait(3000)
    expect(disk(A)).toBe('Text of the other project.')
    expect(kept()).toEqual(['Mine.'])
    expect(app.sync.waitingDrafts()).toMatchObject([{ text: 'Mine.', state: 'needs', canOpen: false }])
    expect(app.sync.waitingDrafts()[0].reason).toContain('nother project')
    await app.scene.getState().leave()
    await disconnect()
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('Text of the other project.')
    expect(kept()).toEqual(['Mine.'])
  })

  it('without the computer it is not gone on with in a file of the other project', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    swap()
    await usedBefore()
    await app.project.getState().open(F)
    expect(app.project.getState()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Other' } } })
    await open(A)
    expect(app.scene.getState()).toMatchObject({ offer: null, buffer: { text: 'Alpha one.' } })
    expect(kept()).toEqual(['Mine.'])
  })

  it('a project open from the copy is not taken for it: like a refusal', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(2000)
    swap()
    await connect()
    await wait(6000)
    expect(app.project.getState()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Ferry' } } })
    expect(app.project.getState().copyRefused).toContain('nother project')
    await disconnect()
    await connect()
    await wait(6000)
    expect(saves()).toEqual([])
    expect(h.toasts.filter((t) => t.includes('nother project'))).toHaveLength(1)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  })

  it('a project open before the connection was lost: nothing is sent before the folder was looked at again', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await disconnect()
    swap()
    log = []
    hold = (channel) => channel === 'novel:openProject'
    await connect()
    // The computer has opened it, and its answer is still on its way while the owner types and the pause saves.
    for (const r of held) r.land()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    expect(saves()).toEqual([])
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(6000)
    expect(saves()).toEqual([])
    expect(app.project.getState()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Ferry' } } })
    expect(app.project.getState().copyRefused).toContain('nother project')
    expect(app.scene.getState().buffer?.text).toBe('Mine.')
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  })

  it('also when a reload began before the answer came: the first answer alone does not let the editors send', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await disconnect()
    swap()
    log = []
    hold = (channel) => channel === 'novel:openProject'
    await connect()
    const reload = app.project.getState().reopen()
    await wait(10)
    expect(held).toHaveLength(2)
    for (const r of held) r.land()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    held.shift()!.answer()
    await wait(3000)
    expect(saves()).toEqual([])
    hold = null
    for (const r of held.splice(0)) r.answer()
    await reload
    await wait(6000)
    expect(saves()).toEqual([])
    expect(h.toasts.filter((t) => t.includes('nother project'))).toHaveLength(1)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  })

  it('the same project after a reconnect: what waited for the answer is sent', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await disconnect()
    log = []
    hold = (channel) => channel === 'novel:openProject'
    await connect()
    for (const r of held) r.land()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    expect(saves()).toEqual([])
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    expect(app.scene.getState().buffer).toMatchObject({ savedText: 'Mine.', waiting: false, saving: null })
  })

  it('a reload in the middle of a connection never holds back or strands a save', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    hold = (channel) => channel === 'novel:openProject'
    const reload = app.project.getState().reopen()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    hold = null
    for (const r of held.splice(0)) r.answer()
    await reload
    expect(app.scene.getState().buffer).toMatchObject({ savedText: 'Mine.', waiting: false })
  })
})

describe('the connection still belongs to another computer (one is being paired)', () => {
  it('the editors and the project store ask and send nothing', async () => {
    await usedBefore()
    await connect()
    await app.project.getState().open(F)
    await open(A)
    app.scene.getState().edit('Mine, for the first one.')
    // pc2 is chosen; the socket is still that of pc1. (The app drops what is open a moment later.)
    app.useLink.setState({ currentId: 'pc2' })
    log = []
    await app.scene.getState().saveNow()
    await app.scene.getState().resync()
    app.scene.getState().drop()
    app.project.getState().reset()
    await app.project.getState().loadList()
    expect(await app.project.getState().open(F)).toBe(false)
    expect(await app.project.getState().create('New')).toBe(false)
    expect(await app.scene.getState().open(F, A)).toBe(false)
    await wait(3000)
    expect(log).toEqual([])
    expect(draftFor(A)).toMatchObject({ text: 'Mine, for the first one.' })
  })

  it('the other way round: the file’s computer is chosen, the socket is another one’s', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine, for the first one.')
    h.linked = 'pc2'
    await connect()
    await wait(6000)
    expect(log.filter((l) => l.pc === 'pc2')).toEqual([])
    expect(disk(A, F, 'pc2')).toBe('Alpha one.')
  })
})

describe('an entry that is gone', () => {
  it('is made again also when its text is empty', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(M, '')
    const p = pcs.pc1.get(F)!
    p.files.delete(M)
    p.entries = []
    await wait(3000)
    expect(app.entry.getState().buffer).toMatchObject({ text: '', conflict: { diskHash: '' } })
    await app.entry.getState().keepMine()
    expect(disk(M)).toBe('')
    expect(app.entry.getState().buffer).toMatchObject({ conflict: null, unconfirmed: false })
  })
})

describe('a text too large for one message', () => {
  const HUGE = 'x'.repeat(4_300_000)
  /** As RemoteLink.request does it (see tests/offline-link.test.ts). */
  const limit = async (): Promise<void> => {
    const { TooLargeError } = await import('../src/lib/remote')
    const real = h.invoke
    h.invoke = (channel, args) => (JSON.stringify(args).length > 4 * 1024 * 1024 ? Promise.reject(new TooLargeError()) : real(channel, args))
  }

  it('is marked, and the other texts go', async () => {
    await usedBefore()
    await leftWaiting(A, HUGE)
    await leftWaiting(B, 'Beta, mine.')
    await limit()
    await connect()
    await wait(1000)
    expect(disk(B)).toBe('Beta, mine.')
    expect(disk(A)).toBe('Alpha one.')
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, state: 'needs', why: 'refused' }])
    expect(app.sync.waitingDrafts()[0].reason).toContain('too long')
  })

  it('in the editor: the owner is told, and it is not tried again until the text changes', async () => {
    await connect()
    await limit()
    await app.project.getState().open(F)
    await write(A, HUGE)
    await wait(1500)
    expect(app.scene.getState().buffer?.error).toContain('too long')
    h.written = []
    await wait(60_000)
    expect(h.written).toEqual([])
    app.scene.getState().edit('Small again.')
    await wait(2000)
    expect(disk(A)).toBe('Small again.')
    expect(app.scene.getState().buffer).toMatchObject({ error: null, savedText: 'Small again.' })
  })
})

describe('waiting text that can go while the connection is up', () => {
  /** The computer refuses every save (a file of the project can't be read there). */
  const blocked = (): { asked: () => number; undo: () => void } => {
    const real = h.invoke
    let asked = 0
    h.invoke = async (channel, args) => (channel === 'novel:saveFile' ? (asked++, { ok: false, reason: 'blocked' }) : real(channel, args))
    return { asked: () => asked, undo: () => (h.invoke = real) }
  }

  it('goes when the editor lets go of its file', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    const { undo } = blocked()
    app.scene.getState().edit('Mine.')
    await wait(1500)
    undo()
    // (As when another file is opened by a screen that does not wait.)
    app.scene.getState().drop()
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('one the computer refuses is asked for once per closing, not again and again', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    const { asked } = blocked()
    app.scene.getState().edit('Mine.')
    await app.scene.getState().leave()
    await wait(60_000)
    expect(asked()).toBe(2)
    expect(app.sync.waitingDrafts()).toMatchObject([{ text: 'Mine.', state: 'needs', why: 'refused' }])
  })

  it('goes when a file the computer had lost is there again, its scene never having left the outline', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    pcs.pc1.get(F)!.files.delete(A)
    await connect()
    await app.project.getState().open(F)
    await wait(1000)
    expect(app.sync.waitingDrafts()).toMatchObject([{ why: 'gone' }])
    desktopWrites(F, A, 'Alpha one.')
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
  })

  it('is never sent into a file the owner is deleting', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(M)
    const { undo } = blocked()
    app.entry.getState().edit('Mine.')
    await wait(1500)
    hold = (channel) => channel === 'novel:deleteEntry'
    log = []
    // (It is tried once more before the deletion, and refused.)
    const deleting = app.project.getState().deleteEntry('mara')
    await settle()
    expect(held).toHaveLength(1)
    undo()
    await app.sync.sendDrafts()
    await wait(1000)
    expect(saves()).toEqual([])
    hold = null
    for (const r of held.splice(0)) r.answer()
    expect(await deleting).toBe(true)
    await wait(1000)
    expect(saves()).toEqual([])
    expect(disk(M)).toBeUndefined()
    expect(draftFor(M)).toMatchObject({ text: 'Mine.', needs: { why: 'gone' } })
  })

  it('a delete that failed gives the file back to the editor, which asks', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(M)
    app.entry.getState().edit('Mine.')
    await settle()
    const real = h.invoke
    const { RemoteError } = await import('../src/lib/remote')
    h.invoke = async (channel, args) => {
      if (channel === 'novel:deleteEntry') throw new RemoteError('Not now.')
      // (The text could not be saved before the deletion either.)
      return channel === 'novel:saveFile' ? { ok: false, reason: 'blocked' } : real(channel, args)
    }
    expect(await app.project.getState().deleteEntry('mara')).toBe(false)
    await wait(1000)
    expect(app.entry.getState()).toMatchObject({ offer: { draft: { text: 'Mine.' } } })
    expect(draftFor(M)?.needs).toBeUndefined()
    expect(saves()).toEqual([])
  })
})

describe('quick notes held by a text that needs the owner', () => {
  const noteWaits = async () => {
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await useCapture.getState().submit({ folder: F, projectTitle: 'The Ferry', entryId: 'mara', entryName: 'Mara', text: 'A note.' })
    return useCapture
  }
  const message = (c: Awaited<ReturnType<typeof noteWaits>>): string | undefined => Object.values(c.getState().holds)[0]?.message

  it('say so, also when that is found out after the note was held', async () => {
    await usedBefore()
    await leftWaiting(M, 'Mine.')
    const capture = await noteWaits()
    desktopWrites(F, M, 'Somebody else’s.')
    // The note meets the draft before the sending has looked at it.
    hold = (channel) => channel === 'novel:readFile'
    await connect()
    await wait(1000)
    expect(message(capture)).toBe('Waits until your text in “Mara” is sent.')
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(1000)
    expect(message(capture)).toContain('needs you first')
    expect(disk(M)).toBe('Somebody else’s.')
    app.sync.throwAwayDraft(app.sync.waitingDrafts()[0].key)
    await wait(1000)
    expect(disk(M)).toContain('A note.')
  })

  it('a draft of an older version of the app says so too; one found beside a newer text holds nothing', async () => {
    await usedBefore()
    const base = hashOf(MARA)
    h.prefs.set('drafts', JSON.stringify({ [`${F}\n${M}`]: { text: 'Old format.', baseHash: base, savedAt: 1 } }))
    app = await start()
    const capture = await noteWaits()
    await connect()
    await wait(1000)
    expect(message(capture)).toContain('needs you first')
    await disconnect()
    h.prefs.set('drafts', JSON.stringify({ [`pc1\n${F}\n${M}\n2`]: { text: 'Found beside it.', baseHash: base, savedAt: 2, earlier: true } }))
    app = await start()
    const again = await noteWaits()
    await connect()
    await wait(1000)
    expect(again.getState().holds).toEqual({})
    expect(disk(M)).toContain('A note.')
  })
})

describe('deleting a file with unsent text in it', () => {
  const opened = async (): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
  }
  /** Every save is answered with this, until it is undone. */
  const savesAnswer = (answer: () => Promise<unknown>): (() => void) => {
    const real = h.invoke
    h.invoke = (channel, args) => (channel === 'novel:saveFile' ? answer() : real(channel, args))
    return () => void (h.invoke = real)
  }
  const blocked = (): (() => void) => savesAnswer(async () => ({ ok: false, reason: 'blocked' }))

  it('saves the text first, so the trash on the computer holds it, and nothing waits', async () => {
    await opened()
    await write(M, 'Mara, mine.')
    expect(await app.project.getState().deleteEntry('mara')).toBe(true)
    expect(trash(M)).toBe('Mara, mine.')
    await write(A, 'Mine.')
    expect(await app.project.getState().deleteScene('a')).toBe(true)
    expect(trash(A)).toBe('Mine.')
    await wait(1000)
    expect(disk(A)).toBeUndefined()
    expect(app.scene.getState().buffer).toBeNull()
    expect(draftsOnPhone()).toEqual({})
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  const cases: [string, string, () => Promise<() => void>][] = [
    [
      'a save the computer refuses',
      'Mine.',
      async () => {
        await write(A, 'Mine.')
        return blocked()
      }
    ],
    [
      'a save without an answer',
      'Mine.',
      async () => {
        await write(A, 'Mine.')
        return savesAnswer(() => Promise.reject(new Error('No answer.')))
      }
    ],
    [
      'a conflict',
      'Mine.',
      async () => {
        await write(A, 'Mine.')
        pcs.pc1.get(F)!.files.set(A, fileOf('Somebody else’s.'))
        await wait(1500)
        expect(app.scene.getState().buffer?.conflict).toBeTruthy()
        return () => undefined
      }
    ],
    [
      'a file that can’t be saved from here',
      'Mine.',
      async () => {
        await write(A, 'Mine.')
        const f = pcs.pc1.get(F)!.files.get(A)!
        f.readOnly = true
        await wait(1500)
        expect(app.scene.getState().buffer?.readOnly).toBe(true)
        return () => undefined
      }
    ],
    [
      'a draft that is offered',
      'Mine.',
      async () => {
        const undo = blocked()
        await write(A, 'Mine.')
        await app.scene.getState().leave()
        await open(A)
        expect(app.scene.getState().offer).toBeTruthy()
        return undo
      }
    ]
  ]
  for (const [what, text, prepare] of cases) {
    it(`${what}: it is deleted, the text stays on the phone, and is sent once the file is restored`, async () => {
      await opened()
      const undo = await prepare()
      expect(await app.project.getState().deleteScene('a')).toBe(true)
      await wait(1000)
      expect(disk(A)).toBeUndefined()
      expect(app.scene.getState().buffer).toBeNull()
      expect(draftFor(A)).toMatchObject({ text, needs: { why: 'gone' } })
      expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, name: 'Scene A', text, state: 'needs', why: 'gone' }])
      undo()
      // Restored with the text this draft was written over.
      pcs.pc1.get(F)!.trash.set(A, 'Alpha one.')
      desktopRestores(A)
      await wait(1000)
      expect(disk(A)).toBe(text)
      expect(app.sync.waitingDrafts()).toEqual([])
    })
  }

  it('an entry: the same', async () => {
    await opened()
    const undo = blocked()
    await write(M, 'Mara, mine.')
    expect(await app.project.getState().deleteEntry('mara')).toBe(true)
    await wait(1000)
    expect(draftFor(M)).toMatchObject({ text: 'Mara, mine.', needs: { why: 'gone' } })
    undo()
    desktopRestores(M)
    await wait(1000)
    expect(disk(M)).toBe('Mara, mine.')
  })

  it('a chapter: the texts of its closed scenes stay too', async () => {
    await opened()
    const undo = blocked()
    await write(B, 'Beta, mine.')
    await app.scene.getState().leave()
    await wait(1000)
    await write(A, 'Alpha, mine.')
    undo()
    expect(await app.project.getState().deleteChapter('c1')).toBe(true)
    await settle()
    expect(trash(A)).toBe('Alpha, mine.')
    expect(trash(B)).toBe('Beta two.')
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: B, text: 'Beta, mine.', why: 'gone' }])
    // Marked on the phone before anything else is asked: the app may be closed now.
    expect(draftFor(B)).toMatchObject({ text: 'Beta, mine.', needs: { why: 'gone' } })
    desktopRestores(B)
    await wait(1000)
    expect(disk(B)).toBe('Beta, mine.')
  })

  it('the text is in Preferences before the computer is asked to delete', async () => {
    await opened()
    await open(A)
    const undo = blocked()
    app.scene.getState().edit('Mine.')
    hold = (channel) => channel === 'novel:deleteScene'
    const deleting = app.project.getState().deleteScene('a')
    await settle()
    expect(held).toHaveLength(1)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    // Not yet: it may fail.
    expect(draftFor(A)?.needs).toBeUndefined()
    hold = null
    held.splice(0)[0].answer()
    expect(await deleting).toBe(true)
    undo()
  })

  it('kept neither by the computer nor by the phone: nothing is deleted, and the text stays on screen', async () => {
    await opened()
    await open(A)
    blocked()
    h.writeFails.add('drafts')
    app.scene.getState().edit('Mine.')
    expect(await app.project.getState().deleteScene('a')).toBe(false)
    expect(h.toasts.join()).toContain('ot deleted')
    expect(app.scene.getState().buffer).toMatchObject({ path: A, text: 'Mine.' })
    expect(app.scene.getState().leaving).toBe(false)
    expect(disk(A)).toBe('Alpha one.')
  })

  it('the project is left, or another one opened, while the text is being saved: nothing is deleted there', async () => {
    await opened()
    await write(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    const deleting = app.project.getState().deleteScene('a')
    await settle()
    expect(held).toHaveLength(1)
    held[0].land()
    await app.project.getState().open(G)
    hold = null
    held.splice(0)[0].answer()
    expect(await deleting).toBe(false)
    expect(disk(A)).toBe('Mine.')
    expect(disk(A, G)).toBe('Alpha one.')
  })

  it('the connection is lost while the text is being saved: nothing is deleted, the file stays open', async () => {
    await opened()
    await write(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    const deleting = app.project.getState().deleteScene('a')
    await settle()
    hold = null
    await disconnect()
    expect(await deleting).toBe(false)
    expect(app.scene.getState().buffer).toMatchObject({ path: A, text: 'Mine.' })
    await connect()
    await wait(6000)
    expect(disk(A)).toBe('Mine.')
  })

  it('a text of another project that was in the folder is not marked', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    pcs.pc1.set(F, { ...project('The Other'), id: 'other' })
    await opened()
    await wait(1000)
    expect(draftFor(A)).toMatchObject({ needs: { why: 'project' } })
    await open(A)
    expect(await app.project.getState().deleteScene('a')).toBe(true)
    await wait(1000)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.', needs: { why: 'project' } })
  })
})

describe('the computer tells of another project in the folder of the open one', () => {
  const swap = (): void => {
    pcs.pc1.set(F, { ...project('The Other'), id: 'other' })
  }
  const tell = (): void => emit({ kind: 'state', folder: F, state: stateOf(F, pcs.pc1.get(F)!) })
  const refused = (): void => {
    expect(app.project.getState()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Ferry' } } })
    expect(app.project.getState().copyRefused).toContain('nother project')
    expect(h.toasts.filter((t) => t.includes('nother project'))).toHaveLength(1)
    expect(saves()).toEqual([])
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
  }

  it('in the middle of a connection: the first one stays open, and nothing is sent', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    swap()
    tell()
    app.scene.getState().edit('Mine.')
    tell()
    await wait(6000)
    refused()
  })

  it('before the answer to opening it again', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await disconnect()
    swap()
    hold = (channel) => channel === 'novel:openProject'
    await connect()
    for (const r of held) r.land()
    tell()
    app.scene.getState().edit('Mine.')
    await wait(3000)
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(6000)
    refused()
  })

  it('in the answer to a change made from here', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    swap()
    app.project.getState().setState(stateOf(F, pcs.pc1.get(F)!))
    app.scene.getState().edit('Mine.')
    await wait(6000)
    refused()
  })
})

describe('the model of the project is changed', () => {
  it('in a folder that holds another project by now: that one does not take the place of the open one', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    const real = h.invoke
    h.invoke = (channel, args) => (channel === 'novel:projectPatch' ? Promise.resolve({ id: 'other', title: 'The Other' }) : real(channel, args))
    await app.project.getState().setModel('m1')
    expect(app.project.getState()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Ferry' } } })
    app.scene.getState().edit('Mine.')
    await wait(3000)
    expect(saves()).toEqual([])
    h.invoke = (channel, args) => (channel === 'novel:projectPatch' ? Promise.resolve({ id: F, title: 'The Ferry', modelId: 'm1' }) : real(channel, args))
    await app.project.getState().setModel('m1')
    expect(app.project.getState().state?.project.modelId).toBe('m1')
  })
})

describe('the copy of a folder that holds another project now', () => {
  const copied = async (path: string): Promise<string | undefined> => (await (await import('../src/lib/offlineDb')).readFileCopy('pc1', F, path))?.text
  /** The other project has the same scenes, with as many words. */
  const swap = (): void => {
    const other = { ...project('The Other'), id: 'other' }
    other.files.set(A, fileOf('Gamma one.')).set(B, fileOf('Delta two.'))
    pcs.pc1.set(F, other)
  }

  it('holds no file of the first one, and all files are read again', async () => {
    await usedBefore()
    expect(await copied(B)).toBe('Beta two.')
    swap()
    await connect()
    hold = (channel) => channel === 'novel:readFile'
    await app.project.getState().open(F)
    await settle()
    expect((await db.keys(`file\npc1\n${F}\n`)).length).toBe(0)
    expect((await db.keys(`pass\npc1\n${F}`)).length).toBe(0)
    expect(await db.get(`project\npc1\n${F}`)).toMatchObject({ state: { project: { id: 'other' } } })
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    expect(await copied(A)).toBe('Gamma one.')
    expect(await copied(B)).toBe('Delta two.')
  })

  it('also after a restart of the app, and back again', async () => {
    await usedBefore()
    swap()
    app = await start()
    await usedBefore()
    expect(await copied(B)).toBe('Delta two.')
    pcs.pc1.set(F, project('The Ferry'))
    await usedBefore()
    expect(await copied(B)).toBe('Beta two.')
  })

  it('the same project opened again keeps its copies', async () => {
    await usedBefore()
    app = await start()
    log = []
    await usedBefore()
    expect(log.filter((l) => l.channel === 'novel:readFile')).toEqual([])
  })

  it('a pass over the first one that is still reading writes nothing into it', async () => {
    await connect()
    await app.project.getState().open(F)
    hold = (channel) => channel === 'novel:readFile'
    await wait(1500)
    expect(held.length).toBeGreaterThan(0)
    for (const r of held) r.land()
    swap()
    await app.project.getState().close()
    await app.project.getState().open(F)
    await settle()
    for (const r of held.splice(0)) r.answer()
    await settle()
    expect((await db.keys(`file\npc1\n${F}\n`)).length).toBe(0)
    hold = null
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    expect(await copied(B)).toBe('Delta two.')
  })

  it('a save of the first one, answered only now, writes nothing into it', async () => {
    await usedBefore()
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile' || channel === 'novel:readFile'
    await wait(1500)
    const saving = held.find((r) => r.channel === 'novel:saveFile')!
    saving.land()
    swap()
    await app.project.getState().close()
    await app.project.getState().open(F)
    await settle()
    saving.answer()
    await settle()
    expect(app.scene.getState().buffer).toMatchObject({ savedText: 'Mine.' })
    expect(await copied(A)).not.toBe('Mine.')
  })

  it('the same for a waiting text that was being sent', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    await connect()
    await wait(100)
    expect(held).toHaveLength(1)
    const saving = held.splice(0)[0]
    saving.land()
    swap()
    hold = (channel) => channel === 'novel:readFile'
    await app.project.getState().open(F)
    await settle()
    saving.answer()
    await settle()
    expect(draftsOnPhone()).toEqual({})
    expect(await copied(A)).toBeUndefined()
  })

  it('a waiting text of a project that has no copy here is not put among the files of another', async () => {
    await usedBefore()
    swap()
    const id = 'other'
    h.prefs.set('drafts', JSON.stringify({ [`pc1\n${F}\n${A}`]: { text: 'Of the other.', baseHash: hashOf('Gamma one.'), savedAt: 1, projectId: id } }))
    app = await start()
    await connect()
    await wait(1000)
    expect(disk(A)).toBe('Of the other.')
    expect(await copied(A)).toBe('Alpha one.')
  })

  it('the new project could not be stored: nothing is left under the name of the first one', async () => {
    await usedBefore()
    swap()
    const put = db.put
    db.put = async (key, value) => (key.startsWith('project') ? false : put(key, value))
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    expect(await copied(A)).toBe('Gamma one.')
    expect(await db.get(`project\npc1\n${F}`)).toBeNull()
  })

  it('a file opened while the copies of the first one are still being deleted is kept after that', async () => {
    await usedBefore()
    swap()
    let go = (): void => undefined
    const slow = new Promise<void>((r) => (go = r))
    const clear = db.clear
    db.clear = async (prefix) => {
      await slow
      return clear(prefix)
    }
    await connect()
    hold = (channel, args) => channel === 'novel:readFile' && args[1] !== A
    await app.project.getState().open(F)
    await open(A)
    expect(await copied(A)).toBe('Alpha one.')
    go()
    await settle()
    expect(await copied(A)).toBe('Gamma one.')
  })

  it('copies that could not be deleted are not given to the other project', async () => {
    await usedBefore()
    swap()
    const clear = db.clear
    db.clear = async () => false
    await connect()
    await app.project.getState().open(F)
    await open(A)
    await wait(3000)
    expect(await db.get(`project\npc1\n${F}`)).toMatchObject({ state: { project: { title: 'The Ferry' } } })
    expect(await copied(A)).toBe('Alpha one.')
    db.clear = clear
    await disconnect()
    await connect()
    await wait(3000)
    expect(await db.get(`project\npc1\n${F}`)).toMatchObject({ state: { project: { title: 'The Other' } } })
    expect(await copied(A)).toBe('Gamma one.')
  })
})

describe('a switch to another scene that was refused', () => {
  it('twice in a row: the editor knows that the first file is still the open one', async () => {
    await usedBefore()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    h.writeFails.add('drafts')
    const both = [app.scene.getState().open(F, B), app.scene.getState().open(F, 'manuscript/c.md')]
    expect(await Promise.all(both)).toEqual([false, false])
    expect(app.scene.getState().buffer).toMatchObject({ path: A, text: 'Mine.' })
    expect(app.scene.getState().holds(F, A)).toBe(true)
    expect(app.scene.getState().holds(F, B)).toBe(false)
    h.writeFails.clear()
    expect(await app.scene.getState().open(F, B)).toBe(true)
    expect(app.scene.getState().buffer).toMatchObject({ path: B })
  })
})

describe('a text the computer has confirmed is not kept in Preferences any longer', () => {
  it('a save in the editor: gone in the same moment, with no more writes than typing needs', async () => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    h.written = []
    app.scene.getState().edit('Mine.')
    await wait(900)
    hold = (channel) => channel === 'novel:saveFile'
    await wait(200)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    held.splice(0)[0].answer()
    await settle()
    expect(disk(A)).toBe('Mine.')
    expect(draftsOnPhone()).toEqual({})
    await wait(5000)
    // The pause in typing, before the request, and the removal.
    expect(h.written.filter((k) => k === 'drafts')).toHaveLength(3)
  })

  it('killed right after it, and undone on the computer: the text is not sent over that', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
    h.connected = false
    app = await start()
    pcs.pc1.get(F)!.files.set(A, fileOf('Alpha one.'))
    await connect()
    await wait(3000)
    expect(disk(A)).toBe('Alpha one.')
  })

  it('the computer changed the file right after that save', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    await wait(1100)
    const saving = held.splice(0)[0]
    saving.land()
    await settle()
    desktopWrites(F, A, 'Changed there.')
    await settle()
    hold = null
    saving.answer()
    await settle()
    expect(draftsOnPhone()).toEqual({})
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Changed there.' })
  })

  it('a file let go of while it was being saved', async () => {
    await connect()
    await app.project.getState().open(F)
    await write(A, 'Mine.')
    hold = (channel) => channel === 'novel:saveFile'
    await wait(1100)
    app.scene.getState().drop()
    await settle()
    held.splice(0)[0].answer()
    await settle()
    expect(draftsOnPhone()).toEqual({})
  })

  it('found on the computer when the file is opened', async () => {
    h.prefs.set('drafts', JSON.stringify({ [`pc1\n${F}\n${A}`]: { text: 'Mine.', baseHash: hashOf('Alpha one.'), savedAt: 1 } }))
    app = await start()
    h.connected = true
    pcs.pc1.get(F)!.files.set(A, fileOf('Mine.'))
    openOn = new Set([F])
    expect(await app.scene.getState().open(F, A)).toBe(true)
    await settle()
    expect(app.scene.getState()).toMatchObject({ offer: null })
    expect(draftsOnPhone()).toEqual({})
  })
})

describe('stored values that can be read but are not what they should be', () => {
  for (const raw of ['[]', 'null', '"text"', '[{"text":"Mine."}]', '7']) {
    it(`drafts: ${raw} is put aside, the owner is told, and new text is kept`, async () => {
      await usedBefore()
      h.prefs.set('drafts', raw)
      app = await start()
      expect(h.prefs.get('drafts.corrupt')).toBe(raw)
      expect(h.toasts.join()).toContain('damaged')
      expect(await app.project.getState().open(F)).toBe(true)
      await write(A, 'Mine.')
      await wait(3000)
      expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
      app = await start()
      expect(app.sync.waitingDrafts()).toMatchObject([{ text: 'Mine.' }])
    })
  }

  it('drafts: entries that are none are left out, the others stay and are sent', async () => {
    await usedBefore()
    const key = (path: string): string => `pc1\n${F}\n${path}`
    const raw = JSON.stringify({ [key(A)]: { text: 'Mine.', baseHash: hashOf('Alpha one.'), savedAt: 1 }, [key(B)]: null, [key(M)]: { text: 'No base.' }, [key('x')]: 'text' })
    h.prefs.set('drafts', raw)
    app = await start()
    expect(h.prefs.get('drafts.corrupt')).toBe(raw)
    expect(h.toasts.join()).toContain('damaged')
    expect(app.sync.waitingDrafts()).toMatchObject([{ path: A, text: 'Mine.' }])
    await connect()
    await app.project.getState().open(F)
    await open(M)
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    expect(draftsOnPhone()).toEqual({})
  })

  it('drafts: the owner is told once, not at every start', async () => {
    h.prefs.set('drafts', '[]')
    app = await start()
    await settle()
    expect(h.prefs.get('drafts')).toBe('{}')
    h.toasts = []
    app = await start()
    expect(h.toasts).toEqual([])
  })

  it('drafts: a stand-in for loadPref that checks nothing breaks nothing', async () => {
    const { storedDrafts } = await import('../src/lib/autosave')
    expect(storedDrafts(null)).toEqual({ value: {}, sound: false })
    expect(storedDrafts([1])).toEqual({ value: {}, sound: false })
    expect(storedDrafts({})).toEqual({ value: {}, sound: true })
  })

  it('quick notes: put aside, told, and the good ones are kept', async () => {
    const { useCapture } = await import('../src/stores/capture')
    const note = { id: 'n1', computerId: 'pc1', folder: F, projectTitle: 'The Ferry', entryId: 'mara', entryName: 'Mara', text: 'Kept.', createdAt: 1, block: '**x**\nKept.' }
    const raw = JSON.stringify({ pc1: [note, { text: 'No id.' }], pc2: 'text' })
    h.prefs.set('captureQueue', raw)
    await useCapture.getState().init()
    expect(h.prefs.get('captureQueue.corrupt')).toBe(raw)
    expect(h.toasts.join()).toContain('quick notes')
    expect(useCapture.getState().queue).toMatchObject({ pc1: [{ id: 'n1', text: 'Kept.' }] })
  })

  it('quick notes: a list instead of a map', async () => {
    const { useCapture } = await import('../src/stores/capture')
    h.prefs.set('captureQueue', '[{"text":"A note."}]')
    await useCapture.getState().init()
    expect(h.prefs.get('captureQueue.corrupt')).toBe('[{"text":"A note."}]')
    expect(h.toasts.join()).toContain('quick notes')
  })

  it('word goals: put aside', async () => {
    const { useGoals } = await import('../src/stores/goals')
    h.prefs.set('goals', '[500]')
    await useGoals.getState().init()
    expect(h.prefs.get('goals.corrupt')).toBe('[500]')
    expect(useGoals.getState()).toMatchObject({ goal: 0, days: {} })
  })
})

describe('"Keep it on this phone" for a file that is there again by then', () => {
  const gone = async (): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    app.scene.getState().edit('Mine.')
    desktopDeletes(F, A)
    await wait(2000)
    expect(app.scene.getState().buffer?.conflict).toMatchObject({ diskHash: '' })
  }

  it('the text is sent at once', async () => {
    await gone()
    desktopRestores(A)
    await wait(1000)
    expect(await app.scene.getState().keepOnPhone()).toBe(true)
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
    expect(app.sync.waitingDrafts()).toEqual([])
  })

  it('still gone: looked for once, not again and again', async () => {
    await gone()
    log = []
    expect(await app.scene.getState().keepOnPhone()).toBe(true)
    await wait(60_000)
    expect(log.filter((l) => l.channel === 'novel:readFile')).toHaveLength(1)
    expect(app.sync.waitingDrafts()).toMatchObject([{ text: 'Mine.', why: 'gone' }])
  })
})

describe('a file that could not be saved for a while, and is the very same again', () => {
  const refusedOnce = async (): Promise<void> => {
    await connect()
    await app.project.getState().open(F)
    await open(A)
    pcs.pc1.get(F)!.files.set(A, { text: 'Alpha ?.', hash: 'bytes', readOnly: true })
    app.scene.getState().edit('Mine.')
    await wait(2000)
    expect(app.scene.getState().buffer).toMatchObject({ text: 'Mine.', readOnly: true })
  }

  it('"Try now" saves the text', async () => {
    await refusedOnce()
    pcs.pc1.get(F)!.files.set(A, fileOf('Alpha one.'))
    await app.scene.getState().saveNow()
    expect(disk(A)).toBe('Mine.')
    expect(app.scene.getState().buffer).toMatchObject({ savedText: 'Mine.', readOnly: false, error: null })
  })

  it('it is saved by itself when the computer tells of it', async () => {
    await refusedOnce()
    desktopWrites(F, A, 'Alpha one.')
    await wait(1000)
    expect(disk(A)).toBe('Mine.')
  })

  it('nothing to keep: nothing is read', async () => {
    await connect()
    await app.project.getState().open(F)
    pcs.pc1.get(F)!.files.get(A)!.readOnly = true
    await open(A)
    await wait(3000)
    log = []
    await app.scene.getState().saveNow()
    expect(log).toEqual([])
  })
})

describe('the list of projects on this phone', () => {
  it('is kept as well when the copies are turned on in an open project', async () => {
    await app.offline.getState().setEnabled(false)
    await connect()
    await app.project.getState().loadList()
    await app.project.getState().open(F)
    await wait(3000)
    expect(await db.keys('')).toEqual([])
    await app.offline.getState().setEnabled(true)
    await wait(3000)
    expect(await db.get('list\npc1')).toMatchObject({ projects: [{ folder: F }, { folder: G }] })
  })

  it('without a stored list: made of the projects that are there', async () => {
    await usedBefore()
    await db.delete('list\npc1')
    app = await start()
    await app.project.getState().loadList()
    expect(app.project.getState()).toMatchObject({ listFromCopy: true, listError: '', projects: [{ folder: F, title: 'The Ferry', words: 4 }] })
    expect(await app.project.getState().open(F)).toBe(true)
  })

  it('with neither there is no list, and the reason is shown', async () => {
    await app.project.getState().loadList()
    expect(app.project.getState()).toMatchObject({ projects: [], listFromCopy: false })
    expect(app.project.getState().listError).not.toBe('')
  })
})

describe('deleting the copies when the phone’s storage refuses', () => {
  it('is not said to have worked, and copies go on being kept', async () => {
    await usedBefore()
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    const clear = db.clear
    db.clear = async () => false
    await expect(app.offline.getState().deleteCopies()).rejects.toThrow('could not be deleted')
    expect(app.useApp.getState().hasCopy).toBe(true)
    db.clear = clear
    desktopWrites(F, B, 'Beta two and three.')
    await wait(3000)
    const { readFileCopy } = await import('../src/lib/offlineDb')
    expect(await readFileCopy('pc1', F, B)).toMatchObject({ text: 'Beta two and three.' })
  })

  it('a storage that fails altogether is told in the same way', async () => {
    db.clear = () => Promise.reject(new Error('closed'))
    await expect(app.offline.getState().deleteCopies()).rejects.toThrow('could not be deleted')
  })
})

describe('what the phone holds open on the computer', () => {
  const opened = (): string[] => [...openOn].sort()
  const closes = (): string[] => log.filter((l) => l.channel === 'novel:closeProject').map((l) => `${l.pc} ${String(l.args[0])}`)
  const opens = (): string[] => log.filter((l) => l.channel === 'novel:openProject').map((l) => `${l.pc} ${String(l.args[0])}`)
  const holdOpens = (): void => void (hold = (channel) => channel === 'novel:openProject')
  /** Takes the oldest request that is held back (of this folder). */
  const take = (folder?: string): Held => held.splice(Math.max(0, held.findIndex((r) => r.args[0] === folder)), 1)[0]
  const store = () => app.project.getState()
  const note = { folder: F, projectTitle: 'The Ferry', entryId: 'mara', entryName: 'Mara', text: 'A note.' }
  const quickNotes = async () => {
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    return useCapture
  }
  /** Each request that was refused because its project was not open. */
  const refusedNotOpen = async <T>(fn: () => Promise<T>): Promise<string[]> => {
    const bad: string[] = []
    const real = h.invoke
    h.invoke = (channel, args) =>
      real(channel, args).catch((e: Error) => {
        if (/not open/.test(e.message)) bad.push(channel)
        throw e
      })
    await fn()
    return bad
  }

  it('a second project opened before the first one answered: only the second one', async () => {
    for (const order of [
      [F, G],
      [G, F]
    ]) {
      await connect()
      log = []
      holdOpens()
      const first = store().open(F)
      const second = store().open(G)
      for (const folder of order) {
        take(folder).answer()
        await settle()
      }
      hold = null
      expect([await first, await second]).toEqual([false, true])
      expect(store().state?.folder).toBe(G)
      expect(opened()).toEqual([G])
      expect(closes()).toEqual([`pc1 ${F}`])
      await store().close()
      await disconnect()
    }
  })

  it('the first one opened again meanwhile (A, B, A): that one stays open', async () => {
    await connect()
    holdOpens()
    const all = [store().open(F), store().open(G), store().open(F)]
    while (held.length) {
      take().answer()
      await settle()
    }
    expect(await Promise.all(all)).toEqual([false, false, true])
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([`pc1 ${G}`])
  })

  it('the same project opened twice: no close', async () => {
    await connect()
    holdOpens()
    const all = [store().open(F), store().open(F)]
    while (held.length) {
      take().answer()
      await settle()
    }
    expect(await Promise.all(all)).toEqual([false, true])
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([])
  })

  it('a project that is just opening is not closed in the moment it appears, and is when it is left', async () => {
    await connect()
    expect(await store().open(F)).toBe(true)
    expect(await store().open(G)).toBe(true)
    await settle()
    expect(opened()).toEqual([G])
    expect(closes()).toEqual([`pc1 ${F}`])
    // close() waits for its close.
    hold = (channel) => channel === 'novel:closeProject'
    let done = false
    const closing = store()
      .close()
      .then(() => void (done = true))
    await settle()
    expect(done).toBe(false)
    take().answer()
    await closing
    expect(opened()).toEqual([])
  })

  it('a close the computer refuses or never answers is no trouble', async () => {
    await connect()
    await store().open(F)
    hold = (channel) => channel === 'novel:closeProject'
    const closing = store().close()
    take().lose()
    await closing
    expect(h.toasts).toEqual([])
  })

  it('left while a project from the copy is being opened on the computer', async () => {
    await usedBefore()
    expect(await store().open(F)).toBe(true)
    holdOpens()
    await connect()
    expect(held.map((r) => r.args[0])).toEqual([F])
    await store().close()
    take().answer()
    await settle()
    expect(opened()).toEqual([])
  })

  it('left and opened again while it is being opened on the computer: it stays open', async () => {
    await usedBefore()
    expect(await store().open(F)).toBe(true)
    log = []
    holdOpens()
    await connect()
    await store().close()
    const again = store().open(F)
    while (held.length) {
      take().answer()
      await settle()
    }
    expect(await again).toBe(true)
    await settle()
    expect(store()).toMatchObject({ fromCopy: false, state: { folder: F } })
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([])
  })

  it('left while it is being opened again after a reconnect, or by a reload', async () => {
    await connect()
    await store().open(F)
    await disconnect()
    holdOpens()
    await connect()
    await store().close()
    take().answer()
    await settle()
    expect(opened()).toEqual([])
    hold = null
    await store().open(F)
    holdOpens()
    const reload = store().reopen()
    await store().close()
    take().answer()
    await reload
    expect(opened()).toEqual([])
  })

  it('another project opened while one is being opened again', async () => {
    await connect()
    await store().open(F)
    await disconnect()
    holdOpens()
    await connect()
    const other = store().open(G)
    take(G).answer()
    expect(await other).toBe(true)
    take(F).answer()
    await settle()
    expect(opened()).toEqual([G])
  })

  it('a project just made stays open, also while the one before it is being closed, until it is left', async () => {
    await connect()
    await store().open(F)
    log = []
    hold = (channel) => channel === 'novel:closeProject'
    const making = store().create('New')
    await settle()
    expect(closes()).toEqual([])
    expect(held.map((r) => r.args[0])).toEqual([F])
    hold = null
    take().answer()
    expect(await making).toBe(true)
    await settle()
    const made = store().state!.folder
    expect(opened()).toEqual([made])
    await store().close()
    expect(opened()).toEqual([])
    expect(closes()).toEqual([`pc1 ${F}`, `pc1 ${made}`])
  })

  it('a project made in a folder whose open was refused a moment before stays open', async () => {
    await connect()
    const made = 'C:\\Novels\\New'
    hold = (channel) => channel === 'novel:openProject' || channel === 'novel:createProject'
    const opening = store().open(made)
    held[0].land()
    const making = store().create('New')
    held[1].land()
    expect(opened()).toEqual([made])
    // The work that asked for the old project ends before the phone knows that a new one is there.
    held.shift()!.answer()
    expect(await opening).toBe(false)
    await settle()
    expect(closes()).toEqual([])
    held.shift()!.answer()
    expect(await making).toBe(true)
    expect(opened()).toEqual([made])
  })

  it('what is left while a project is being made is closed after that, also when making it failed', async () => {
    await connect()
    await store().open(F)
    hold = (channel) => channel === 'novel:createProject'
    const making = store().create('New')
    await store().close()
    expect(opened()).toEqual([F])
    hold = null
    take().lose()
    expect(await making).toBe(false)
    await settle()
    expect(opened()).not.toContain(F)
  })

  it('a project left while another computer is being paired is closed when the first one is chosen again', async () => {
    await connect()
    await store().open(F)
    app.useLink.setState({ currentId: 'pc2' })
    store().reset()
    await store().close()
    expect(closes()).toEqual([])
    app.useLink.setState({ currentId: 'pc1' })
    expect(await store().open(G)).toBe(true)
    await settle()
    expect(opened()).toEqual([G])
  })

  it('a text waiting in a project that is left before it went live is sent then, not at the next connection', async () => {
    await usedBefore()
    await store().open(F)
    await write(A, 'Mine.')
    await app.scene.getState().leave()
    await store().close()
    holdOpens()
    await connect()
    // No answer to the sending, nor to the owner who opens the project: it opens from the copy, and is asked for again.
    take().lose()
    await settle()
    const opening = store().open(F)
    take().lose()
    expect(await opening).toBe(true)
    expect(store().fromCopy).toBe(true)
    expect(draftFor(A)).toMatchObject({ text: 'Mine.' })
    hold = null
    await store().close()
    for (const r of held.splice(0)) r.answer()
    await wait(3000)
    expect(disk(A)).toBe('Mine.')
    expect(draftFor(A)).toBeUndefined()
    expect(opened()).toEqual([])
  })

  it('an open whose answer is lost: the computer may have opened it, so it is closed', async () => {
    await connect()
    holdOpens()
    const opening = store().open(F)
    held[0].land()
    expect(opened()).toEqual([F])
    hold = null
    take().lose()
    expect(await opening).toBe(false)
    await settle()
    expect(opened()).toEqual([])
  })

  it('a project opened from the copy because its answer was lost takes the place of the one before it', async () => {
    await connect()
    await store().open(G)
    await wait(3000)
    await store().open(F)
    holdOpens()
    const opening = store().open(G)
    await settle()
    hold = null
    take().lose()
    expect(await opening).toBe(true)
    await settle()
    expect(store()).toMatchObject({ fromCopy: false, state: { folder: G } })
    expect(opened()).toEqual([G])
  })

  it('a waiting text of a project that is not on screen: opened for it, and closed when all are sent', async () => {
    await usedBefore()
    await leftWaiting(A, 'One, offline.')
    await leftWaiting(B, 'Two, offline.')
    expect(await store().open(G)).toBe(false)
    log = []
    await connect()
    await store().open(G)
    await wait(1000)
    expect([disk(A), disk(B)]).toEqual(['One, offline.', 'Two, offline.'])
    expect(opened()).toEqual([G])
    expect(closes()).toEqual([`pc1 ${F}`])
  })

  it('also when the computer refuses to open it, or the text needs the owner', async () => {
    await usedBefore()
    await leftWaiting(A, 'Mine.')
    desktopWrites(F, A, 'Theirs.')
    await connect()
    await wait(1000)
    expect(draftFor(A)?.needs?.why).toBe('changed')
    expect(opened()).toEqual([])
    // Asked about at every run still: the file may be as it was again.
    log = []
    await app.sync.sendDrafts()
    expect(opens()).toEqual([`pc1 ${F}`])
    expect(closes()).toEqual([`pc1 ${F}`])
    pcs.pc1.get(F)!.refuseOpen = 'No.'
    await app.sync.sendDrafts()
    expect(draftFor(A)?.needs?.why).toBe('project')
    expect(opened()).toEqual([])
  })

  it('a quick note, and a list of entries, for a project that is not on screen', async () => {
    await connect()
    await store().open(G)
    const capture = await quickNotes()
    expect((await capture.getState().submit(note)).status).toBe('added')
    await settle()
    expect(disk(M)).toContain('A note.')
    expect(opened()).toEqual([G])
    expect(closes()).toEqual([`pc1 ${F}`])
    expect(await capture.getState().loadEntries(F)).toHaveLength(1)
    await settle()
    expect(opened()).toEqual([G])
    expect((await capture.getState().submit({ ...note, folder: G })).status).toBe('added')
    await settle()
    expect(opened()).toEqual([G])
  })

  it('the project on screen stays open after a waiting text and a note were sent to it', async () => {
    await usedBefore()
    await leftWaiting(A, 'Offline.')
    const capture = await quickNotes()
    await capture.getState().submit(note)
    await store().open(F)
    log = []
    await connect()
    await wait(1000)
    expect(disk(A)).toBe('Offline.')
    expect(disk(M)).toContain('A note.')
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([])
  })

  for (const work of ['a waiting text', 'a quick note'] as const) {
    /** Starts the work in F and stops it at its save. */
    const begin = async (): Promise<void> => {
      await usedBefore()
      if (work === 'a waiting text') await leftWaiting(A, 'Offline.')
      else await (await quickNotes()).getState().submit(note)
      log = []
      hold = (channel) => channel === 'novel:saveFile'
      await connect()
      await wait(100)
      expect(held.map((r) => r.channel)).toEqual(['novel:saveFile'])
      hold = null
    }
    const sent = (): boolean => (work === 'a waiting text' ? disk(A) === 'Offline.' : !!disk(M)?.includes('A note.'))

    it(`${work} is being sent while the owner opens its project: it stays open`, async () => {
      await begin()
      expect(await store().open(F)).toBe(true)
      take().answer()
      await wait(1000)
      expect(sent()).toBe(true)
      expect(opened()).toEqual([F])
      expect(closes()).toEqual([])
      await store().close()
      expect(opened()).toEqual([])
    })

    it(`${work} is being sent while the owner opens and leaves its project: closed when it is sent, not before`, async () => {
      const bad = await refusedNotOpen(async () => {
        await begin()
        await store().open(F)
        await store().close()
        expect(closes()).toEqual([])
        take().answer()
        await wait(1000)
      })
      expect(bad).toEqual([])
      expect(sent()).toBe(true)
      expect(opened()).toEqual([])
      expect(closes()).toEqual([`pc1 ${F}`])
    })

    it(`the connection is lost while ${work} is being sent: the work of the new one closes what it opened`, async () => {
      await begin()
      await disconnect()
      log = []
      await connect()
      await wait(1000)
      expect(sent()).toBe(true)
      expect(opened()).toEqual([])
      expect(closes()).toEqual([`pc1 ${F}`])
    })
  }

  it('work of a lost connection closes nothing on the next one, nor on another computer', async () => {
    for (const next of ['pc1', 'pc2']) {
      await choose('pc1')
      await connect()
      // The answer never comes, and the phone is still reading its copy when the connection is another one.
      let go = (): void => undefined
      const slow = new Promise<void>((r) => (go = r))
      const get = db.get
      db.get = async <T>(key: string) => {
        await slow
        return get<T>(key)
      }
      holdOpens()
      const opening = store().open(F)
      held[0].land()
      take().lose()
      await settle()
      hold = null
      await choose(next)
      await connect()
      log = []
      go()
      db.get = get
      expect(await opening).toBe(false)
      await settle()
      expect(closes()).toEqual([])
      await store().open(F)
      expect(opened()).toEqual([F])
      await store().close()
      expect(closes()).toEqual([`${next} ${F}`])
    }
  })

  it('another computer with a project at the same path: it stays open there, whatever ends late', async () => {
    await connect()
    await store().open(F)
    await wait(3000)
    holdOpens()
    const reload = store().reopen()
    await choose('pc2')
    for (const r of held.splice(0)) r.lose()
    hold = null
    await connect()
    log = []
    await store().open(F)
    await reload
    await settle()
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([])
  })

  it('another computer is being paired: nothing is closed on the one before it', async () => {
    await connect()
    await store().open(F)
    log = []
    app.useLink.setState({ currentId: 'pc2' })
    await store().close()
    store().reset()
    await settle()
    expect(log).toEqual([])
  })

  it('another project in the folder: closed at once, or when the work in it has ended', async () => {
    const other = { ...project('Another'), id: 'other' }
    await usedBefore()
    await leftWaiting(A, 'Offline.')
    await connect()
    await wait(1000)
    await store().open(F)
    await settle()
    pcs.pc1.set(F, other)
    emit({ kind: 'state', folder: F, state: stateOf(F, other) })
    await settle()
    expect(store()).toMatchObject({ fromCopy: true, state: { project: { title: 'The Ferry' } } })
    expect(store().copyRefused).not.toBe('')
    expect(opened()).toEqual([])
    // Looked at again by a reload, and closed again.
    await store().reopen()
    await settle()
    expect(store().copyRefused).not.toBe('')
    expect(opened()).toEqual([])
    // A note for that folder is being added while it is found out once more.
    const capture = await quickNotes()
    hold = (channel) => channel === 'novel:saveFile'
    const adding = capture.getState().submit(note)
    await wait(100)
    expect(held).toHaveLength(1)
    await store().reopen()
    expect(opened()).toEqual([F])
    hold = null
    take().answer()
    expect((await adding).status).toBe('added')
    await settle()
    expect(opened()).toEqual([])
  })

  it('the computer spells the folder in its own way: it is the same project', async () => {
    pcs.pc1.get(F)!.spelled = F.toLowerCase().replace(/\\/g, '/')
    await connect()
    expect(await store().open(F)).toBe(true)
    await settle()
    expect(opened()).toEqual([F])
    expect(closes()).toEqual([])
    await store().close()
    expect(opened()).toEqual([])
  })

  it('a listener told of the connection before all others opens a project: it is closed like any other', async () => {
    const all = [...h.stateListeners]
    h.stateListeners.clear()
    h.stateListeners.add((s) => {
      if (s.kind === 'connected') void store().open(F)
    })
    for (const fn of all) h.stateListeners.add(fn)
    await connect()
    await settle()
    expect(opened()).toEqual([F])
    await store().close()
    expect(opened()).toEqual([])
  })
})

describe('a file put back to its old text while the phone\'s save of it is unanswered', () => {
  const copyOf = async (path: string) => (await import('../src/lib/offlineDb')).readFileCopy('pc1', F, path)
  for (const leave of [false, true])
    it(`the copy of a scene ends with the computer's text (${leave ? 'left' : 'open'})`, async () => {
      await connect()
      await app.project.getState().open(F)
      await wait(3000)
      await open(A)
      hold = (c) => c === 'novel:saveFile'
      app.scene.getState().edit('Alpha two.')
      const left = leave ? app.scene.getState().leave() : null
      await (leave ? settle() : wait(1100))
      expect(held.length).toBe(1)
      held[0].land()
      await settle()
      desktopWrites(F, A, 'Alpha one.')
      hold = null
      held.splice(0)[0].answer()
      await settle()
      await left
      await wait(10000)
      expect(disk(A)).toBe('Alpha one.')
      expect((await copyOf(A))?.text).toBe('Alpha one.')
    })
  it("the copy of an entry ends with the computer's text", async () => {
    await connect()
    await app.project.getState().open(F)
    await wait(3000)
    await open(M)
    hold = (c) => c === 'novel:saveFile'
    app.entry.getState().edit(MARA + ' x')
    const left = app.entry.getState().leave()
    await settle()
    held[0].land()
    await settle()
    desktopWrites(F, M, MARA)
    hold = null
    held.splice(0)[0].answer()
    await settle()
    await left
    await wait(10000)
    expect((await copyOf(M))?.text).toBe(MARA)
  })
})
