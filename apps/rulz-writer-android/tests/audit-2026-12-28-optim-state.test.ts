import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BibleEntry, NovelProjectState } from '../src/shared/novel'
import type { OfflineDb, ProjectCopy } from '../src/lib/offlineDb'

// Optimization audit of 2026-12-28: what a project state costs that the computer sends after a save, when nothing or only
// a word count in it is new. The real link, project, offline and search stores, over a pretend socket, against a computer
// that sends word counts alone (as src/main/phone/projectStates.ts of RulZ LLM Suite does; that end has its own tests
// there) and an older one that always sends the whole state.

const h = vi.hoisted(() => ({ prefs: new Map<string, string>(), hashed: [] as string[], toasts: [] as string[] }))

vi.mock('sonner', () => ({ toast: { error: (m: string) => void h.toasts.push(m), success: () => undefined } }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  deviceName: async () => 'Pixel',
  loadPref: async (key: string, fallback: unknown) => (h.prefs.has(key) ? (JSON.parse(h.prefs.get(key)!) as unknown) : fallback),
  savePref: async (key: string, value: unknown) => (h.prefs.set(key, JSON.stringify(value)), true),
  removePref: async (key: string) => (h.prefs.delete(key), true)
}))
vi.mock('../src/stores/app', async () => {
  const { create } = await import('zustand')
  return { useApp: create(() => ({ offline: false, hasCopy: false, connectedOnce: true })) }
})
// What is hashed: the texts of the story bible's entries, for their marks.
vi.mock('@shared/guidedScene', async (original) => {
  const real = await original<typeof import('../src/shared/guidedScene')>()
  return { ...real, guidedTextHash: (text: string) => (h.hashed.push(text), real.guidedTextHash(text)) }
})

const F = 'C:\\Novels\\Ferry'
const G = 'C:\\Novels\\Gull'
const scenePathOf = (i: number): string => `manuscript/${i}.md`

type Msg = { t: string; id?: string; channel?: string; args?: unknown[]; features?: string[]; [key: string]: unknown }

/** The computer: its projects, and what it has sent the phone on this connection. */
class Pc {
  newer = true
  projects = new Map<string, NovelProjectState>()
  requests: string[] = []
  /** Answers these requests when told to. */
  holding: ((channel: string) => boolean) | null = null
  held: (() => void)[] = []
  sent = new Map<string, string>()
  sentKinds: string[] = []
  socket: PretendSocket | null = null
  features: string[] | undefined

  private mark = (s: NovelProjectState): string => JSON.stringify({ ...s, words: null })
  send(m: object): void {
    this.socket?.onmessage?.({ data: JSON.stringify(m) })
  }
  event(channel: string, payload: { kind?: string }): void {
    this.sentKinds.push(payload.kind ?? channel)
    this.send({ t: 'event', channel, payload })
  }
  /** The state after a change, as this computer sends it. */
  tell(folder = F): void {
    const state = this.projects.get(folder)!
    const mark = this.mark(state)
    if (!this.newer) return this.event('novel:changed', { kind: 'state', folder, state } as never)
    if (this.sent.get(folder) === mark) return this.event('novel:words', { folder, mark, words: state.words } as never)
    this.sent.set(folder, mark)
    this.event('novel:changed', { kind: 'state', folder, state: { ...state, mark } } as never)
  }
  change(edit: (s: NovelProjectState) => void, folder = F): void {
    const next = structuredClone(this.projects.get(folder)!)
    edit(next)
    this.projects.set(folder, next)
    this.tell(folder)
  }
  /** A save of a scene: the text, then what follows from it. */
  saved(i: number, words: number): void {
    this.event('novel:changed', { kind: 'text', folder: F, path: scenePathOf(i), hash: `h${i}-${words}` } as never)
    this.change((s) => (s.words[scenePathOf(i)] = words))
  }
  receive(m: Msg): void {
    if (m.t === 'hello') {
      this.features = m.features
      return this.send({ t: 'welcome', protocol: 1, version: '1', name: 'pc' })
    }
    const [channel, args] = [m.channel!, m.args!]
    this.requests.push(channel)
    const answer = (): void => {
      let value: unknown = null
      const folder = String(args[0])
      const state = this.projects.get(folder)
      if (channel === 'novel:openProject' || channel === 'novel:outlinePatch') {
        value = state
        if (this.newer && state) {
          this.sent.set(folder, this.mark(state))
          value = { ...state, mark: this.mark(state) }
        }
      } else if (channel === 'novel:readFile') value = { path: args[1], text: 'Text.', hash: `h:${String(args[1])}`, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null }
      else if (channel === 'novel:projectPatch') {
        // (The change is told before it is answered.)
        this.change((s) => Object.assign(s.project, args[1]))
        value = this.projects.get(folder)!.project
      } else if (channel === 'novel:listProjects') value = []
      this.send({ t: 'result', id: m.id, ok: true, value })
    }
    if (this.holding?.(channel)) this.held.push(answer)
    else queueMicrotask(answer)
  }
}
let pc: Pc

class PretendSocket {
  readyState = 1
  onopen: (() => void) | null = null
  onmessage: ((ev: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  constructor() {
    pc.socket = this
    pc.sent = new Map()
    queueMicrotask(() => this.onopen?.())
  }
  send(text: string): void {
    pc.receive(JSON.parse(text) as Msg)
  }
  close(): void {
    if (pc.socket === this) pc.socket = null
    this.onclose?.()
  }
}

const entry = (id: string): BibleEntry => ({ id, name: id, kind: 'character', aliases: [], triggers: [id], priority: 50, always: false, body: `About ${id}.`, problems: [] })
const projectOf = (folder: string): NovelProjectState =>
  ({
    folder,
    project: { id: `id of ${folder}`, title: folder.slice(10), modelId: null },
    outline: { format: 1, chapters: [{ id: 'c1', title: 'One', scenes: Array.from({ length: 5 }, (_, i) => ({ id: `s${i}`, title: `Scene ${i}`, file: `${i}.md`, beats: '', summary: '', status: 'draft', present: [] })) }] },
    bible: ['mara', 'bo', 'gull', 'tide'].map(entry),
    style: { path: 'style.md', text: 'Short.', hash: 'x', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    words: Object.fromEntries(Array.from({ length: 5 }, (_, i) => [scenePathOf(i), 10])),
    missing: [],
    orphans: [],
    blocked: null,
    state: { facts: [], invalid: [] },
    dismissed: {},
    checksProblem: null
  }) as unknown as NovelProjectState

/** The copies, and each write of a project's state. */
let db: OfflineDb
let puts: { key: string; words: number }[]
const settle = async (): Promise<void> => {
  for (let i = 0; i < 80; i++) await Promise.resolve()
}
const wait = async (ms: number): Promise<void> => {
  await vi.advanceTimersByTimeAsync(ms)
  await settle()
}

async function start() {
  vi.resetModules()
  const offlineDb = await import('../src/lib/offlineDb')
  const memory = offlineDb.memoryDb()
  db = {
    ...memory,
    put: async (key, value) => {
      if (key.startsWith('project\n')) puts.push({ key, words: (value as ProjectCopy).state.words[scenePathOf(1)] })
      return memory.put(key, value)
    }
  }
  offlineDb.setOfflineDb(db)
  const { link } = await import('../src/lib/remote')
  const { useLink } = await import('../src/stores/link')
  const project = await import('../src/stores/project')
  const { useOffline } = await import('../src/stores/offline')
  const { useSearch } = await import('../src/stores/search')
  project.listenForProjectChanges()
  await useOffline.getState().init()
  await useLink.getState().load()
  await settle()
  expect(link.connected).toBe(true)
  await project.useProject.getState().open(F)
  // The first copies are made, and the reads after opening are over.
  await wait(5000)
  Object.assign(h, { hashed: [] })
  puts = []
  pc.requests = []
  pc.sentKinds = []
  return { link, useLink, project, useProject: project.useProject, useOffline, useSearch }
}
let app: Awaited<ReturnType<typeof start>>
const stateNow = () => app.useProject.getState().state!
const stored = async (folder = F): Promise<NovelProjectState> => (await db.get<ProjectCopy>(`project\npc1\n${folder}`))!.state
/** What the phone shows is what the computer has. */
const same = (): void => {
  const { mark, ...state } = stateNow()
  expect(state).toEqual(pc.projects.get(F))
}
/** Without a connection until `connect`. */
const disconnect = async (): Promise<void> => {
  pc.socket!.close()
  await settle()
}
const connect = async (): Promise<void> => {
  app.link.retryNow()
  await settle()
}

beforeEach(async () => {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', PretendSocket)
  h.prefs.clear()
  h.prefs.set('computers', JSON.stringify(['pc1', 'pc2'].map((id, i) => ({ id, name: id, host: `100.64.0.${i + 1}`, port: 7421, token: 't' }))))
  h.prefs.set('currentComputer', JSON.stringify('pc1'))
  h.toasts = []
  puts = []
  pc = new Pc()
  for (const f of [F, G]) pc.projects.set(f, projectOf(f))
})
afterEach(() => {
  app.link.disconnect()
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe.each([
  ['a computer that sends word counts alone', true],
  ['an older computer, which sends the whole state', false]
])('saves of a scene with %s', (_name, newer) => {
  beforeEach(async () => {
    pc.newer = newer
    app = await start()
  })

  it('bring the word counts; the rest is not made anew, hashed or written', async () => {
    const before = stateNow()
    let drawn = 0
    const off = app.useProject.subscribe((s, prev) => void (s.state !== prev.state && drawn++))
    for (let n = 1; n <= 10; n++) {
      pc.saved(1, 10 + n)
      await wait(2000)
      expect(stateNow().words[scenePathOf(1)]).toBe(10 + n)
      same()
    }
    off()
    expect(new Set(pc.sentKinds)).toEqual(new Set(newer ? ['text', 'novel:words'] : ['text', 'state']))
    expect(drawn).toBe(10)
    for (const [key, part] of Object.entries(stateNow())) if (key !== 'words') expect(part, key).toBe(before[key as keyof NovelProjectState])
    expect(h.hashed).toEqual([])
    expect(puts).toEqual([])
    // Nothing was asked for but the files the computer named.
    expect(new Set(pc.requests)).toEqual(new Set(['novel:readFile']))
    // The new counts are written after a while, once, and not again for nothing.
    await wait(11_000)
    expect(puts).toEqual([{ key: `project\npc1\n${F}`, words: 20 }])
    await wait(120_000)
    expect(puts).toHaveLength(1)
    expect((await stored()).words).toEqual(pc.projects.get(F)!.words)
  })

  it('that leave the word count as it was change nothing here at all', async () => {
    let told = 0
    const off = app.useProject.subscribe(() => void told++)
    pc.saved(1, 10)
    pc.saved(1, 10)
    await wait(60_000)
    off()
    expect(told).toBe(0)
    expect(h.hashed).toEqual([])
    expect(puts).toEqual([])
    same()
  })

  it('and a change of anything else is shown and written at once, and only what is new is hashed', async () => {
    const before = stateNow()
    pc.saved(1, 11)
    pc.change((s) => (s.bible[2].body = 'It stole the bread.'))
    await wait(2000)
    same()
    expect(stateNow().bible[2].body).toBe('It stole the bread.')
    for (const i of [0, 1, 3]) expect(stateNow().bible[i]).toBe(before.bible[i])
    expect(stateNow().outline).toBe(before.outline)
    expect(h.hashed).toHaveLength(1)
    expect(puts).toHaveLength(1)
    expect(await stored()).toMatchObject({ words: { [scenePathOf(1)]: 11 }, bible: [{}, {}, { body: 'It stole the bread.' }, {}] })
    pc.change((s) => (s.outline.chapters[0].scenes[3].title = 'The gull'))
    pc.change((s) => s.bible.pop())
    await settle()
    pc.saved(2, 99)
    await settle()
    same()
    expect(puts).toHaveLength(3)
    // The counts written with it are the last thing that waits.
    await wait(60_000)
    expect(puts).toHaveLength(4)
    expect((await stored()).words[scenePathOf(2)]).toBe(99)
  })

  it('and a change that is taken back while it is still being written is not what stays in the copy', async () => {
    const write = db.put
    const waiting: (() => void)[] = []
    db.put = async (key, value) => {
      await new Promise<void>((r) => waiting.push(r))
      return write(key, value)
    }
    pc.change((s) => (s.blocked = 'outline.json could not be read.'))
    await settle()
    // (Nothing differs from the state that was stored before: every part of it is the same object again.)
    pc.change((s) => (s.blocked = null))
    await settle()
    db.put = write
    for (const go of waiting) go()
    await wait(60_000)
    same()
    expect((await stored()).blocked).toBeNull()
  })

  it('and another connection: the state is taken as an answer, and nothing in it is made anew, hashed or written', async () => {
    const before = stateNow()
    await disconnect()
    expect(app.useSearch.getState().usable).toBe(false)
    pc.holding = (channel) => channel === 'novel:openProject'
    await connect()
    const done = app.useProject.getState().reopen(true)
    await settle()
    // News of the project before the computer has opened it again: the state is known, the project is not open yet.
    pc.tell()
    pc.saved(1, 12)
    await settle()
    expect(stateNow().words[scenePathOf(1)]).toBe(12)
    expect(app.useSearch.getState().usable).toBe(false)
    for (const answer of pc.held.splice(0)) answer()
    await done
    expect(app.useSearch.getState().usable).toBe(true)
    same()
    expect(stateNow().bible).toBe(before.bible)
    await wait(5000)
    expect(h.hashed).toEqual([])
    expect(puts).toEqual([])
  })
})

describe('word counts alone', () => {
  beforeEach(async () => {
    app = await start()
  })

  it('are asked for by name', () => {
    expect(pc.features).toEqual(['words'])
  })

  it('that go with a state this phone does not have are not taken: it asks for the whole state, once at a time', async () => {
    // The computer has sent a state that was not taken here (as an answer that came too late is not).
    const next = structuredClone(pc.projects.get(F)!)
    next.outline.chapters[0].scenes[0].title = 'Never seen'
    pc.projects.set(F, next)
    pc.sent.set(F, JSON.stringify({ ...next, words: null }))
    const before = stateNow()
    pc.holding = (channel) => channel === 'novel:openProject'
    pc.saved(1, 21)
    pc.saved(1, 22)
    await settle()
    expect(stateNow()).toBe(before)
    expect(pc.requests.filter((r) => r === 'novel:openProject')).toHaveLength(1)
    pc.holding = null
    for (const answer of pc.held.splice(0)) answer()
    await settle()
    same()
    expect(stateNow().outline.chapters[0].scenes[0].title).toBe('Never seen')
    // From there on they fit again.
    pc.saved(1, 23)
    await settle()
    same()
    expect(pc.requests.filter((r) => r === 'novel:openProject')).toHaveLength(1)
    // The project is still the one on screen, so it was not closed for having been asked for.
    expect(pc.requests).not.toContain('novel:closeProject')
  })

  it('that got no answer are asked for again with the next ones; no other project is touched by them', async () => {
    pc.sent.set(F, 'x')
    pc.holding = (channel) => channel === 'novel:openProject'
    pc.event('novel:words', { folder: F, mark: 'x', words: {} } as never)
    await settle()
    await disconnect()
    await connect()
    pc.holding = null
    await app.useProject.getState().reopen(true)
    same()
    const before = stateNow()
    // Of a project that is not open here.
    pc.event('novel:words', { folder: G, mark: 'x', words: {} } as never)
    await settle()
    expect(stateNow()).toBe(before)
    pc.requests = []
    pc.event('novel:words', { folder: F, mark: 'x', words: {} } as never)
    await settle()
    expect(pc.requests).toEqual(['novel:openProject'])
    same()
  })

  it('do not go with a state that was put together here', async () => {
    await app.useProject.getState().setModel('m1')
    await settle()
    same()
    pc.saved(1, 31)
    await settle()
    same()
    expect(stateNow().project.modelId).toBe('m1')
    expect(pc.requests.filter((r) => r === 'novel:openProject')).toHaveLength(1)
  })

  it('say nothing to a project that is open from the copy', async () => {
    await disconnect()
    await app.useProject.getState().close()
    await app.useProject.getState().open(F)
    expect(app.useProject.getState().fromCopy).toBe(true)
    const before = stateNow()
    pc.holding = () => true
    await connect()
    // (Sent for whatever reason.)
    pc.event('novel:words', { folder: F, mark: stateNow().mark!, words: {} } as never)
    await settle()
    expect(stateNow()).toBe(before)
  })
})

describe('word counts that wait to be written', () => {
  beforeEach(async () => {
    app = await start()
    pc.saved(1, 77)
    await wait(2000)
    expect(puts).toEqual([])
  })

  it('are written when the app is left, and when the project is', async () => {
    await app.useOffline.getState().flush()
    expect((await stored()).words[scenePathOf(1)]).toBe(77)
    pc.saved(1, 78)
    await settle()
    await app.useProject.getState().open(G)
    await settle()
    expect((await stored()).words[scenePathOf(1)]).toBe(78)
    expect((await stored(G)).folder).toBe(G)
    const written = puts.length
    await wait(60_000)
    expect(puts).toHaveLength(written)
  })

  it('are written without the connection too', async () => {
    await disconnect()
    await wait(40_000)
    expect((await stored()).words[scenePathOf(1)]).toBe(77)
  })

  it('are not written after the copies were deleted or turned off, or the computer was forgotten', async () => {
    await app.useOffline.getState().deleteCopies()
    await wait(60_000)
    expect(await db.keys('project\n')).toEqual([])
    expect(puts).toEqual([])
    // The next connection makes the copies again, though nothing in the state is new.
    await disconnect()
    await connect()
    await app.useProject.getState().reopen(true)
    await wait(2000)
    expect((await stored()).words[scenePathOf(1)]).toBe(77)

    puts = []
    pc.saved(1, 79)
    await settle()
    await app.useOffline.getState().setEnabled(false)
    await wait(60_000)
    expect(puts).toEqual([])
    await app.useOffline.getState().setEnabled(true)
    await wait(60_000)
    expect((await stored()).words[scenePathOf(1)]).toBe(79)

    pc.saved(1, 80)
    await settle()
    puts = []
    await app.useLink.getState().remove('pc1')
    app.useProject.getState().reset()
    await wait(60_000)
    expect(puts).toEqual([])
    expect(await db.keys('project\n')).toEqual([])
  })
})
