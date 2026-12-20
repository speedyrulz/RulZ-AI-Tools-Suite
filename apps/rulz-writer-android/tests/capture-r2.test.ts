import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { QueuedNote } from '../src/lib/capture'

// Quick notes, second round: project ownership, whole-block duplicate check, text round trip, queue safety, the right
// computer, deleted entries and the entry open in the phone's Bible editor. The pretend computers keep files in
// memory per computer, keep a set of owners per open project (like the desktop's NovelStore), and normalise text the
// way the desktop does on save (CRLF to LF; a lone surrogate becomes U+FFFD in UTF-8).

interface FakeFile {
  text: string
  hash: string
}
interface Entry {
  id: string
  name: string
  kind: string
}
interface World {
  bible: Entry[]
  files: Map<string, FakeFile>
  /** Open projects: folder -> owners ('phone' is this phone's connection). */
  owners: Map<string, Set<string>>
}
type Hook = (args: unknown[]) => unknown

const h = vi.hoisted(() => {
  class RemoteError extends Error {}
  const state = {
    connected: true,
    computerId: 'pc1',
    worlds: {} as Record<string, World>,
    /** The folder the app itself has open, if any. */
    openApp: null as string | null,
    calls: [] as string[],
    prefs: {} as Record<string, unknown>,
    prefFail: (_key: string): boolean => false,
    listeners: [] as ((s: { kind: string }) => void)[],
    before: {} as Record<string, Hook>,
    after: {} as Record<string, Hook>,
    loseAnswer: false,
    readOnly: false,
    active: 0,
    maxActive: 0,
    stops: 0
  }
  return { RemoteError, state }
})

const hashOf = (text: string): string => {
  let x = 2166136261
  for (let i = 0; i < text.length; i++) x = Math.imul(x ^ text.charCodeAt(i), 16777619) >>> 0
  return `h${x.toString(16)}`
}
/** What the desktop keeps of a saved text: LF line ends, and UTF-8 has no lone surrogates. */
const computerText = (t: string): string => t.replace(/\r\n/g, '\n').replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '\uFFFD')

vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (key in h.state.prefs ? structuredClone(h.state.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    if (h.state.prefFail(key)) return false
    h.state.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/lib/speech', () => ({ stopReading: () => void h.state.stops++ }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: h.state.computerId, name: h.state.computerId }), linkedComputerId: () => h.state.computerId }))
vi.mock('../src/stores/project', () => ({
  useProject: {
    getState: () => ({ state: h.state.openApp ? { folder: h.state.openApp, bible: h.state.worlds[h.state.computerId].bible } : null }),
    subscribe: () => () => undefined
  }
}))
vi.mock('../src/lib/remote', () => ({
  RemoteError: h.RemoteError,
  link: {
    get connected() {
      return h.state.connected
    },
    onState: (fn: (s: { kind: string }) => void) => {
      h.state.listeners.push(fn)
      return () => undefined
    },
    on: () => () => undefined,
    invoke: async (channel: string, ...args: unknown[]) => {
      const s = h.state
      s.calls.push(channel)
      if (!s.connected) throw new Error('Not connected to pc.')
      s.active++
      s.maxActive = Math.max(s.maxActive, s.active)
      try {
        const hooked = await s.before[channel]?.(args)
        if (hooked !== undefined) return hooked
        if (!s.connected) throw new Error('Lost the connection to pc.')
        const w = s.worlds[s.computerId]
        const folder = channel === 'novel:saveFile' ? (args[0] as { folder: string }).folder : String(args[0])
        const guarded = ['novel:readFile', 'novel:saveFile', 'novel:createEntry', 'novel:deleteEntry']
        if (guarded.includes(channel) && !w.owners.get(folder)?.has('phone')) throw new h.RemoteError('That project is not open on this phone.')
        const result = await (async () => {
          switch (channel) {
            case 'novel:openProject': {
              if (!w.owners.has(folder)) w.owners.set(folder, new Set())
              w.owners.get(folder)!.add('phone')
              return { folder, bible: w.bible.map((e) => ({ ...e })) }
            }
            case 'novel:closeProject':
              w.owners.get(folder)?.delete('phone')
              return undefined
            case 'novel:createEntry': {
              const name = String(args[1])
              const entry = { id: name.toLowerCase(), name, kind: String(args[2]) }
              w.bible.push(entry)
              const text = `---\nname: ${name}\n---\n`
              w.files.set(`bible/${entry.id}.md`, { text, hash: hashOf(text) })
              return entry
            }
            case 'novel:readFile': {
              const f = w.files.get(String(args[1])) ?? { text: '', hash: '' }
              return { path: args[1], text: f.text, hash: f.hash, meta: { bom: false, eol: 'lf' }, readOnly: s.readOnly, journal: null }
            }
            case 'novel:saveFile': {
              const req = args[0] as { path: string; text: string; baseHash: string }
              const f = w.files.get(req.path) ?? { text: '', hash: '' }
              if (req.baseHash !== f.hash) return { ok: false, reason: 'conflict', diskHash: f.hash, diskText: f.text }
              const text = computerText(req.text)
              const hash = hashOf(text)
              w.files.set(req.path, { text, hash })
              if (s.loseAnswer) {
                s.loseAnswer = false
                throw new Error('Lost the connection to pc.')
              }
              return { ok: true, hash }
            }
          }
          throw new Error(`unexpected ${channel}`)
        })()
        const after = await s.after[channel]?.(args)
        return after !== undefined ? after : result
      } finally {
        s.active--
      }
    }
  }
}))

const FOLDER = 'C:\\Novels\\Ferry'
const NOON = new Date(2026, 11, 14, 15, 30).getTime()
const BLOCK = (text: string, stamp = '2026-12-14 15:30'): string => `**${stamp}**\n${text}`
const INBOX = 'bible/inbox.md'
const MARA = 'bible/mara.md'

const world = (pc = h.state.computerId): World => h.state.worlds[pc]
const fileOf = (path: string, pc?: string): string => world(pc).files.get(path)?.text ?? ''
/** Whole-paragraph count: notes here never hold a blank line, so a note is exactly one paragraph. */
const blocks = (text: string, block: string): number => text.split(/\n{2,}/).filter((p) => p.replace(/\n+$/, '') === block).length
const queued = (store: Store, pc = 'pc1'): QueuedNote[] => store.getState().queue[pc] ?? []
const saves = (): number => h.state.calls.filter((c) => c === 'novel:saveFile').length
const tick = (): Promise<void> => new Promise((r) => setImmediate(r))

function makeWorld(): World {
  const inbox = '---\nname: Inbox\nkind: other\n---\nOld note.\n'
  const mara = '---\nname: Mara\n---\nShe sails.\n'
  return {
    bible: [
      { id: 'inbox', name: 'Inbox', kind: 'other' },
      { id: 'mara', name: 'Mara', kind: 'character' }
    ],
    files: new Map([
      [INBOX, { text: inbox, hash: hashOf(inbox) }],
      [MARA, { text: mara, hash: hashOf(mara) }]
    ]),
    owners: new Map()
  }
}

async function fresh() {
  vi.resetModules()
  // As the project store does it (it is a stand-in here).
  const { setOnScreen } = await import('../src/stores/projectUse')
  setOnScreen(() => h.state.openApp)
  const { useCapture } = await import('../src/stores/capture')
  await useCapture.getState().init()
  return useCapture
}
type Store = Awaited<ReturnType<typeof fresh>>
type Req = { entryId?: string | null; entryName?: string; inbox?: boolean }
const send = (store: Store, text: string, extra: Req = {}) =>
  store.getState().submit({ folder: FOLDER, projectTitle: 'Ferry', entryId: extra.entryId ?? null, entryName: extra.entryName ?? 'Inbox', text, ...(extra.inbox ? { inbox: true } : {}) } as never)
const connect = async (store: Store): Promise<void> => {
  h.state.connected = true
  for (const l of h.state.listeners) l({ kind: 'connected' })
  await store.getState().flush()
}
const once = (fn: Hook): Hook => {
  let done = false
  return (args) => {
    if (done) return undefined
    done = true
    return fn(args)
  }
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(NOON)
  const s = h.state
  s.connected = true
  s.computerId = 'pc1'
  s.worlds = { pc1: makeWorld(), pc2: makeWorld() }
  s.openApp = null
  s.calls = []
  s.prefs = {}
  s.prefFail = () => false
  s.listeners = []
  s.before = {}
  s.after = {}
  s.loseAnswer = false
  s.readOnly = false
  s.active = 0
  s.maxActive = 0
  s.stops = 0
})
afterEach(() => vi.useRealTimers())

describe('1. project ownership', () => {
  const closes = (): number => h.state.calls.filter((c) => c === 'novel:closeProject').length

  it('closes a project it opened when the notes are added or the list is read, and never the one on screen', async () => {
    const store = await fresh()
    // Two notes for one project: closed once, after the last.
    await Promise.all([send(store, 'Hello'), send(store, 'Hello again')])
    await tick()
    expect(blocks(fileOf(INBOX), BLOCK('Hello again'))).toBe(1)
    expect(closes()).toBe(1)
    expect(world().owners.get(FOLDER)?.has('phone')).toBe(false)
    await store.getState().loadEntries(FOLDER)
    await tick()
    expect(closes()).toBe(2)
    expect(world().owners.get(FOLDER)?.has('phone')).toBe(false)
    h.state.openApp = FOLDER
    expect((await send(store, 'Hello')).status).toBe('added')
    await tick()
    expect(closes()).toBe(2)
    expect(world().owners.get(FOLDER)?.has('phone')).toBe(true)
  })

  it('leaves the app’s project open when the app opens it while a note is being added', async () => {
    // The app's own openProject reaches the computer during the save; its answer is taken after the note is added.
    const store = await fresh()
    const use = await import('../src/stores/projectUse')
    let release = (): void => undefined
    h.state.before['novel:saveFile'] = once(async () => {
      release = use.holdProject(FOLDER)
      await use.openProject(FOLDER)
      return undefined
    })
    expect((await send(store, 'Hello')).status).toBe('added')
    await tick()
    h.state.openApp = FOLDER
    release()
    await tick()
    expect(closes()).toBe(0)
    expect(world().owners.get(FOLDER)?.has('phone')).toBe(true)
  })

  it('still adds the note when the project was closed under it (the app left it), by opening it again', async () => {
    h.state.before['novel:readFile'] = once(() => {
      world().owners.get(FOLDER)!.delete('phone')
      return undefined
    })
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('added')
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('loads the entry list only after the note being added is done: one request at a time', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    h.state.before['novel:saveFile'] = once(async () => {
      await gate
      return undefined
    })
    const store = await fresh()
    const adding = send(store, 'Hello')
    for (let i = 0; i < 5; i++) await tick()
    const loading = store.getState().loadEntries(FOLDER)
    for (let i = 0; i < 5; i++) await tick()
    expect(h.state.maxActive).toBe(1)
    release()
    expect((await adding).status).toBe('added')
    expect((await loading)?.map((e) => e.id)).toEqual(['inbox', 'mara'])
    expect(h.state.maxActive).toBe(1)
  })
})

describe('2. duplicate check: whole blocks, counted before each save', () => {
  it('adds a note whose text is the start of an earlier note written in the same minute', async () => {
    const store = await fresh()
    await send(store, 'Hello world')
    expect((await send(store, 'Hello')).status).toBe('added')
    const text = fileOf(INBOX)
    expect(blocks(text, BLOCK('Hello world'))).toBe(1)
    expect(blocks(text, BLOCK('Hello'))).toBe(1)
  })

  it('adds two identical notes written in the same minute, both', async () => {
    const store = await fresh()
    await send(store, 'Same')
    expect((await send(store, 'Same')).status).toBe('added')
    expect(blocks(fileOf(INBOX), BLOCK('Same'))).toBe(2)
  })

  it('adds an identical note whose save answer was lost once: not merged with the first, not written twice', async () => {
    const store = await fresh()
    await send(store, 'Same')
    h.state.loseAnswer = true
    expect((await send(store, 'Same')).status).toBe('queued')
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Same'))).toBe(2)
    expect(queued(store)).toEqual([])
  })

  it('after a kill, an identical note whose save was written but not answered is not added again', async () => {
    const first = await fresh()
    await send(first, 'Same')
    h.state.loseAnswer = true
    await send(first, 'Same')
    // The app is killed and started again from what Preferences held.
    h.state.listeners = []
    const store = await fresh()
    expect(queued(store)).toHaveLength(1)
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Same'))).toBe(2)
    expect(queued(store)).toEqual([])
  })

  it('writes the time the note was written, also when the phone’s time zone changes before it is sent', async () => {
    const tz = process.env.TZ
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone
    try {
      process.env.TZ = 'UTC'
      vi.setSystemTime(Date.UTC(2026, 11, 14, 15, 30))
      h.state.connected = false
      const store = await fresh()
      await send(store, 'Ferry at dawn')
      process.env.TZ = 'Asia/Tokyo'
      h.state.loseAnswer = true
      await connect(store)
      await connect(store)
      const text = fileOf(INBOX)
      expect(blocks(text, BLOCK('Ferry at dawn', '2026-12-14 15:30'))).toBe(1)
      expect(text).not.toContain('2026-12-15 00:30')
    } finally {
      // Deleting TZ does not bring the old zone back in Node: name it again.
      process.env.TZ = tz ?? zone
    }
  })

  it('sends nothing when the phone could not store the entry’s count before the save', async () => {
    let writes = 0
    h.state.prefFail = (key) => key === 'captureQueue' && ++writes > 1
    const store = await fresh()
    await send(store, 'Hello')
    expect(saves()).toBe(0)
    expect(fileOf(INBOX)).not.toContain('Hello')
    expect(queued(store).map((n) => n.text)).toEqual(['Hello'])
    // No save went out: the note has no stored count (so it can still be sent to another entry).
    expect(queued(store)[0].sentCount).toBeUndefined()
  })
})

describe('3. text round trip', () => {
  it('finds a note with a broken character again after a lost answer (the computer stores U+FFFD)', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    expect((await send(store, 'Smile \uD83D now')).status).toBe('queued')
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Smile \uFFFD now'))).toBe(1)
    expect(fileOf(INBOX).split('Smile').length - 1).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('keeps spaces at the end of the note’s own lines, like the computer does', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Line one  \r\nLine two\t')
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Line one  \nLine two'))).toBe(1)
    expect(fileOf(INBOX).split('Line one').length - 1).toBe(1)
  })
})

describe('4. queue safety', () => {
  it('keeps a note the computer refused at once in the queue, with its error, also in Preferences', async () => {
    h.state.readOnly = true
    const store = await fresh()
    const r = await send(store, 'Hello')
    expect(r.status).not.toBe('added')
    expect(r.status).not.toBe('queued')
    const left = queued(store)
    expect(left.map((n) => n.text)).toEqual(['Hello'])
    expect(left[0].error).toContain('can’t be changed')
    expect((h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1[0].error).toContain('can’t be changed')
  })

  it('says the note could not be kept when the phone can’t store it and it was not added', async () => {
    h.state.prefFail = (key) => key === 'captureQueue'
    h.state.loseAnswer = true
    const store = await fresh()
    const r = await send(store, 'Hello')
    expect(r).toMatchObject({ status: 'failed' })
    expect(r.status === 'failed' && r.error).toMatch(/could not keep/)
    expect(queued(store)).toEqual([])
  })

  it('tells a new note held back behind a refused one for the same entry that it waits for that one', async () => {
    h.state.before['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    const store = await fresh()
    expect((await send(store, 'One')).status).not.toBe('added')
    const r = await send(store, 'Two')
    expect(r).toMatchObject({ status: 'queued', behind: true })
    expect(queued(store).map((n) => [n.text, n.error])).toEqual([
      ['One', 'The disk is full.'],
      ['Two', undefined]
    ])
    expect(fileOf(INBOX)).not.toContain('Two')
  })
})

describe('5. the right computer', () => {
  it('stops when the computer changes during a delivery, and keeps the note for its own computer', async () => {
    h.state.after['novel:readFile'] = once(() => {
      h.state.computerId = 'pc2'
      world('pc2').owners.set(FOLDER, new Set(['phone']))
      for (const l of h.state.listeners) l({ kind: 'connecting' })
      for (const l of h.state.listeners) l({ kind: 'connected' })
      return undefined
    })
    const store = await fresh()
    await send(store, 'For pc1')
    await store.getState().flush()
    expect(fileOf(INBOX, 'pc2')).not.toContain('For pc1')
    expect(queued(store, 'pc1').map((n) => n.text)).toEqual(['For pc1'])
    expect(queued(store, 'pc1')[0].error).toBeUndefined()
    h.state.computerId = 'pc1'
    await connect(store)
    expect(blocks(fileOf(INBOX, 'pc1'), BLOCK('For pc1'))).toBe(1)
    expect(queued(store, 'pc1')).toEqual([])
  })

  it('stops when the connection is replaced during a delivery, and adds the note on the new one', async () => {
    h.state.after['novel:readFile'] = once(() => {
      // The old connection ended: the computer let go of the phone's projects.
      world().owners.clear()
      for (const l of h.state.listeners) l({ kind: 'connecting' })
      for (const l of h.state.listeners) l({ kind: 'connected' })
      return undefined
    })
    const store = await fresh()
    await send(store, 'Hello')
    await store.getState().flush()
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })
})

describe('6. deleted entries', () => {
  it('refuses a note whose entry was deleted after the project was opened, and makes no file for it', async () => {
    h.state.before['novel:readFile'] = once((args) => {
      if (args[1] !== MARA) return undefined
      world().bible = world().bible.filter((e) => e.id !== 'mara')
      world().files.delete(MARA)
      return undefined
    })
    const store = await fresh()
    const r = await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })
    expect(r.status).not.toBe('added')
    expect(world().files.has(MARA)).toBe(false)
    expect(queued(store).map((n) => n.text)).toEqual(['Afraid of water?'])
    expect(queued(store)[0].error).toMatch(/not in the project/)
  })

  it('takes the default Inbox and the Inbox picked by name as one destination', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'One')
    await send(store, 'Two', { entryId: 'inbox', entryName: 'Inbox', inbox: true })
    h.state.before['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    await connect(store)
    expect(queued(store).map((n) => [n.text, n.error])).toEqual([
      ['One', 'The disk is full.'],
      ['Two', undefined]
    ])
    expect(fileOf(INBOX)).not.toContain('Two')
    await store.getState().retry()
    const text = fileOf(INBOX)
    expect(text.indexOf(BLOCK('One'))).toBeLessThan(text.indexOf(BLOCK('Two')))
  })

  it('makes the Inbox again for a note sent to the Inbox by name after the Inbox was deleted, like the default Inbox', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'By name', { entryId: 'inbox', entryName: 'Inbox', inbox: true })
    await send(store, 'By default')
    world().bible = world().bible.filter((e) => e.id !== 'inbox')
    world().files.delete(INBOX)
    await connect(store)
    expect(queued(store)).toEqual([])
    const made = world().bible.find((e) => e.name === 'Inbox')
    expect(made).toBeTruthy()
    const text = world().files.get(`bible/${made!.id}.md`)!.text
    expect(blocks(text, BLOCK('By name'))).toBe(1)
    expect(text.indexOf(BLOCK('By name'))).toBeLessThan(text.indexOf(BLOCK('By default')))
  })

  it('sends a refused note to another entry when asked', async () => {
    world().bible = world().bible.filter((e) => e.id !== 'mara')
    world().files.delete(MARA)
    const store = await fresh()
    await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })
    const [n] = queued(store)
    expect(n.error).toMatch(/not in the project/)
    const api = store.getState() as unknown as { retarget: (id: string, to: { folder: string; projectTitle: string; entryId: string | null; entryName: string; inbox?: boolean }) => Promise<void> }
    await api.retarget(n.id, { folder: FOLDER, projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', inbox: true })
    expect(blocks(fileOf(INBOX), BLOCK('Afraid of water?'))).toBe(1)
    expect(queued(store)).toEqual([])
  })
})

describe('7. the entry open in the phone’s Bible editor', () => {
  async function openEntry() {
    world().owners.set(FOLDER, new Set(['phone']))
    h.state.openApp = FOLDER
    const store = await fresh()
    const { useEntry, resetDraftCache } = await import('../src/stores/editor')
    resetDraftCache()
    expect(await useEntry.getState().open(FOLDER, INBOX)).toBe(true)
    return { store, useEntry }
  }
  const changed = (useEntry: Awaited<ReturnType<typeof openEntry>>['useEntry']): void =>
    useEntry.getState().onChange({ kind: 'text', folder: FOLDER, path: INBOX, hash: world().files.get(INBOX)!.hash })

  it('saves the unsaved typing first, so a later Keep mine does not take the note out again', async () => {
    const { store, useEntry } = await openEntry()
    useEntry.getState().edit(`${useEntry.getState().buffer!.text}Typed on the phone.\n`)
    await send(store, 'Quick one')
    changed(useEntry)
    for (let i = 0; i < 5; i++) await tick()
    // The owner goes on and the editor saves; a conflict, if any, is answered with Keep mine.
    await useEntry.getState().saveNow()
    if (useEntry.getState().buffer?.conflict) await useEntry.getState().keepMine()
    const text = fileOf(INBOX)
    expect(text).toContain('Typed on the phone.')
    expect(blocks(text, BLOCK('Quick one'))).toBe(1)
    useEntry.getState().drop()
  })

  it('holds the note while the open entry has a conflict, and adds it once the conflict is answered', async () => {
    const { store, useEntry } = await openEntry()
    useEntry.getState().edit(`${useEntry.getState().buffer!.text}Typed on the phone.\n`)
    const other = `${fileOf(INBOX)}Changed on the computer.\n`
    world().files.set(INBOX, { text: other, hash: hashOf(other) })
    await useEntry.getState().saveNow()
    expect(useEntry.getState().buffer?.conflict).toBeTruthy()
    const r = await send(store, 'Quick one')
    expect(r.status).not.toBe('added')
    expect(fileOf(INBOX)).not.toContain('Quick one')
    await useEntry.getState().keepMine()
    for (let i = 0; i < 10; i++) await tick()
    await store.getState().flush()
    const text = fileOf(INBOX)
    expect(text).toContain('Typed on the phone.')
    expect(blocks(text, BLOCK('Quick one'))).toBe(1)
    expect(queued(store)).toEqual([])
    useEntry.getState().drop()
  })
})

describe('10. last round: submit, the stored count, the Inbox by name, deleting a refused note', () => {
  const gate = (): { wait: Promise<void>; open: () => void } => {
    let open!: () => void
    const wait = new Promise<void>((r) => (open = r))
    return { wait, open }
  }
  const within = <T>(p: Promise<T>, ms = 300): Promise<T | 'still waiting'> => Promise.race([p, new Promise<'still waiting'>((r) => setTimeout(() => r('still waiting'), ms))])

  it('B: submit answers once its own note is added, while a later note is still being delivered', async () => {
    const first = gate()
    const second = gate()
    let n = 0
    h.state.before['novel:saveFile'] = async () => {
      n++
      await (n === 1 ? first.wait : second.wait)
      return undefined
    }
    const store = await fresh()
    const one = send(store, 'One')
    for (let i = 0; i < 10; i++) await tick()
    const two = send(store, 'Two')
    for (let i = 0; i < 10; i++) await tick()
    first.open()
    expect(await within(one)).toEqual({ status: 'added' })
    second.open()
    expect(await two).toEqual({ status: 'added' })
    expect(blocks(fileOf(INBOX), BLOCK('Two'))).toBe(1)
  })

  it('B: tells the screen the note is kept on the phone before its delivery is answered', async () => {
    const save = gate()
    h.state.before['novel:saveFile'] = once(async () => {
      await save.wait
      return undefined
    })
    const store = await fresh()
    const kept = vi.fn()
    const adding = store.getState().submit({ folder: FOLDER, projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', text: 'Hello', onKept: kept } as never)
    for (let i = 0; i < 10; i++) await tick()
    expect(saves()).toBe(1)
    expect(kept).toHaveBeenCalledTimes(1)
    expect((h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1.map((x) => x.text)).toEqual(['Hello'])
    save.open()
    expect((await adding).status).toBe('added')
    expect(kept).toHaveBeenCalledTimes(1)
  })

  it('B: a note that is not kept never says it is', async () => {
    h.state.prefFail = (key) => key === 'captureQueue'
    const store = await fresh()
    const kept = vi.fn()
    const r = await store.getState().submit({ folder: FOLDER, projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', text: 'Hello', onKept: kept } as never)
    expect(r.status).toBe('failed')
    expect(kept).not.toHaveBeenCalled()
  })

  it('D: keeps the stored count when the project could not be opened after a save whose answer was lost', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('queued')
    expect(queued(store)[0].sentCount).toBe(0)
    h.state.before['novel:openProject'] = once(() => {
      throw new h.RemoteError('The computer is busy.')
    })
    await store.getState().flush()
    expect(queued(store)[0].error).toBe('The computer is busy.')
    expect(queued(store)[0].sentCount).toBe(0)
    await store.getState().retry()
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('D: takes a save answered with an error as unknown: the count stays, and a copy written anyway is not added again', async () => {
    h.state.after['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    const store = await fresh()
    const r = await send(store, 'Hello')
    expect(r).toMatchObject({ status: 'refused', error: 'The disk is full.' })
    expect(queued(store)[0].sentCount).toBe(0)
    expect((h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1[0].sentCount).toBe(0)
    await store.getState().retry()
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('D: does not send a note to another entry while its last save may have been written', async () => {
    h.state.after['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    const store = await fresh()
    await send(store, 'Hello')
    const [n] = queued(store)
    await store.getState().retarget(n.id, { folder: FOLDER, projectTitle: 'Ferry', entryId: 'mara', entryName: 'Mara' })
    expect(fileOf(MARA)).not.toContain('Hello')
    expect(queued(store)[0]).toMatchObject({ entryId: null, sentCount: 0, error: 'The disk is full.' })
  })

  it('D: clears the count when the save itself is refused (nothing was written)', async () => {
    h.state.before['novel:saveFile'] = once(() => {
      throw new h.RemoteError('That file is locked.')
    })
    const store = await fresh()
    expect(await send(store, 'Hello')).toMatchObject({ status: 'refused', error: 'That file is locked.' })
    expect(queued(store)[0].sentCount).toBeUndefined()
    h.state.before['novel:saveFile'] = once(() => ({ ok: false, reason: 'readOnly' }))
    await store.getState().retry()
    expect(queued(store)[0].error).toMatch(/can’t be changed/)
    expect(queued(store)[0].sentCount).toBeUndefined()
  })

  it('F: an Inbox note goes to the entry named Inbox now, not to the old Inbox that was renamed', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'By name', { entryId: 'inbox', entryName: 'Inbox', inbox: true })
    const inbox2 = '---\nname: Inbox\nkind: other\n---\n'
    world().bible = [
      { id: 'inbox', name: 'Old ideas', kind: 'other' },
      { id: 'mara', name: 'Mara', kind: 'character' },
      { id: 'inbox-2', name: 'Inbox', kind: 'other' }
    ]
    world().files.set('bible/inbox-2.md', { text: inbox2, hash: hashOf(inbox2) })
    await connect(store)
    expect(blocks(fileOf('bible/inbox-2.md'), BLOCK('By name'))).toBe(1)
    expect(fileOf(INBOX)).not.toContain('By name')
    expect(queued(store)).toEqual([])
  })

  it('F: a note for an entry chosen by itself still goes by id after a rename', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'For Mara', { entryId: 'mara', entryName: 'Mara' })
    world().bible = world().bible.map((e) => (e.id === 'mara' ? { ...e, name: 'Mara Vos' } : e))
    await connect(store)
    expect(blocks(fileOf(MARA), BLOCK('For Mara'))).toBe(1)
  })

  it('H: deleting a refused note sends the notes that waited behind it', async () => {
    h.state.before['novel:saveFile'] = once(() => ({ ok: false, reason: 'readOnly' }))
    const store = await fresh()
    expect((await send(store, 'One')).status).toBe('refused')
    expect(await send(store, 'Two')).toMatchObject({ status: 'queued', behind: true })
    await store.getState().remove(queued(store)[0].id)
    for (let i = 0; i < 10; i++) await tick()
    expect(blocks(fileOf(INBOX), BLOCK('Two'))).toBe(1)
    expect(fileOf(INBOX)).not.toContain('One')
    expect(queued(store)).toEqual([])
  })
})

describe('11. final round: the entry of an unconfirmed save, entry gone, unknown outcomes, waiters', () => {
  /** The Inbox renamed to "Old ideas" and a new entry named Inbox made, on the computer. */
  const renameInbox = (): void => {
    const inbox2 = '---\nname: Inbox\nkind: other\n---\n'
    world().bible = [
      { id: 'inbox', name: 'Old ideas', kind: 'other' },
      { id: 'mara', name: 'Mara', kind: 'character' },
      { id: 'inbox-2', name: 'Inbox', kind: 'other' }
    ]
    world().files.set('bible/inbox-2.md', { text: inbox2, hash: hashOf(inbox2) })
  }
  const INBOX2 = 'bible/inbox-2.md'

  it('1: an Inbox note whose answer was lost is checked against the entry it was sent to, not added again to a new Inbox', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('queued')
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    expect((h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    renameInbox()
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(fileOf(INBOX2)).not.toContain('Hello')
    expect(queued(store)).toEqual([])
  })

  it('1: the same after the app is killed and started again: the entry of the save is kept in Preferences', async () => {
    h.state.loseAnswer = true
    const first = await fresh()
    await send(first, 'Hello')
    h.state.listeners = []
    const store = await fresh()
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    renameInbox()
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(fileOf(INBOX2)).not.toContain('Hello')
    expect(queued(store)).toEqual([])
  })

  it('1: an unconfirmed save that was not written goes to the entry named Inbox now, once', async () => {
    h.state.before['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    const store = await fresh()
    expect(await send(store, 'Hello')).toMatchObject({ status: 'refused' })
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    renameInbox()
    await store.getState().retry()
    expect(fileOf(INBOX)).not.toContain('Hello')
    expect(blocks(fileOf(INBOX2), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('1: the entry an unconfirmed save went to is gone: the count goes and the note is refused, then Try again uses the Inbox by name', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Hello')
    renameInbox()
    world().bible = world().bible.filter((e) => e.id !== 'inbox')
    world().files.delete(INBOX)
    await connect(store)
    expect(fileOf(INBOX2)).not.toContain('Hello')
    const [n] = queued(store)
    expect(n.error).toMatch(/not in the project/)
    expect(n.sentCount).toBeUndefined()
    expect(n.resolvedEntryId).toBeUndefined()
    await store.getState().retry()
    expect(blocks(fileOf(INBOX2), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('2: a note whose unconfirmed save went to an entry deleted since loses its count, so it can be sent to another entry', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })
    expect(queued(store)[0].sentCount).toBe(0)
    world().bible = world().bible.filter((e) => e.id !== 'mara')
    world().files.delete(MARA)
    await connect(store)
    const [n] = queued(store)
    expect(n.error).toMatch(/not in the project/)
    expect(n.sentCount).toBeUndefined()
    expect((h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1[0].sentCount).toBeUndefined()
    await store.getState().retarget(n.id, { folder: FOLDER, projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', inbox: true })
    expect(blocks(fileOf(INBOX), BLOCK('Afraid of water?'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('2: an entry gone at the read (empty hash) clears the count too; other refusals keep it', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })
    // The entry is still listed, but its file is gone when it is read.
    world().files.delete(MARA)
    await connect(store)
    expect(queued(store)[0].error).toMatch(/not in the project/)
    expect(queued(store)[0].sentCount).toBeUndefined()
  })

  it('2: a refusal of the project open keeps the count', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Hello')
    h.state.before['novel:openProject'] = once(() => {
      throw new h.RemoteError('The computer is busy.')
    })
    await store.getState().flush()
    expect(queued(store)[0]).toMatchObject({ error: 'The computer is busy.', sentCount: 0 })
  })

  it('3: submit says the outcome is unknown after an answer "error" or a lost answer, and not after a plain refusal', async () => {
    h.state.after['novel:saveFile'] = once(() => ({ ok: false, reason: 'error', error: 'The disk is full.' }))
    const store = await fresh()
    expect(await send(store, 'One')).toEqual({ status: 'refused', error: 'The disk is full.', unconfirmed: true })
    await store.getState().remove(queued(store)[0].id)
    h.state.loseAnswer = true
    expect(await send(store, 'Two', { entryId: 'mara', entryName: 'Mara' })).toEqual({ status: 'queued', unconfirmed: true })
    await connect(store)
    h.state.readOnly = true
    const r = await send(store, 'Three', { entryId: 'mara', entryName: 'Mara' })
    expect(r.status).toBe('refused')
    expect((r as { unconfirmed?: boolean }).unconfirmed).toBeFalsy()
  })

  it('5: a submit made while a pass ends on a lost answer is answered once its note is added, not "queued" just before', async () => {
    let release!: () => void
    const gate = new Promise<void>((r) => (release = r))
    h.state.before['novel:saveFile'] = once(async () => {
      await gate
      // The computer writes, and the answer is lost.
      h.state.loseAnswer = true
      return undefined
    })
    const store = await fresh()
    const one = send(store, 'One')
    for (let i = 0; i < 10; i++) await tick()
    const two = send(store, 'Two', { entryId: 'mara', entryName: 'Mara' })
    for (let i = 0; i < 10; i++) await tick()
    release()
    expect(await two).toEqual({ status: 'added' })
    expect(blocks(fileOf(MARA), BLOCK('Two'))).toBe(1)
    await one
    await store.getState().flush()
    expect(blocks(fileOf(INBOX), BLOCK('One'))).toBe(1)
  })
})

describe('12. review of the final round: the editor and the entry list at the check of an unconfirmed save', () => {
  it('1: saves the open entry’s unsaved typing before an unconfirmed save is checked there, so Keep mine cannot take the note out', async () => {
    world().owners.set(FOLDER, new Set(['phone']))
    h.state.openApp = FOLDER
    const store = await fresh()
    const { useEntry, resetDraftCache } = await import('../src/stores/editor')
    resetDraftCache()
    expect(await useEntry.getState().open(FOLDER, INBOX)).toBe(true)
    // The note's save is written on the computer, but its answer is lost.
    h.state.loseAnswer = true
    expect((await send(store, 'Quick one')).status).toBe('queued')
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    // Typing in the editor, on the text it had before the note was written.
    useEntry.getState().edit(`${useEntry.getState().buffer!.text}Typed on the phone.\n`)
    await connect(store)
    for (let i = 0; i < 5; i++) await tick()
    // The owner goes on and the editor saves; a conflict, if any, is answered with Keep mine.
    await useEntry.getState().saveNow()
    if (useEntry.getState().buffer?.conflict) await useEntry.getState().keepMine()
    for (let i = 0; i < 10; i++) await tick()
    await store.getState().flush()
    const text = fileOf(INBOX)
    expect(text).toContain('Typed on the phone.')
    expect(blocks(text, BLOCK('Quick one'))).toBe(1)
    expect(queued(store)).toEqual([])
    useEntry.getState().drop()
  })

  it('2: an entry left out of the project’s entry list (the computer could not read it) is not taken as deleted: its unconfirmed save is found there', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })
    expect(queued(store)[0].sentCount).toBe(0)
    // The file is there, but the list leaves the entry out.
    world().bible = world().bible.filter((e) => e.id !== 'mara')
    await connect(store)
    expect(blocks(fileOf(MARA), BLOCK('Afraid of water?'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('2: an Inbox note whose entry is left out of the list keeps its count and is not written to another Inbox', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Hello')
    // The old Inbox is left out of the list; another entry is named Inbox.
    const inbox2 = '---\nname: Inbox\nkind: other\n---\n'
    world().bible = [
      { id: 'mara', name: 'Mara', kind: 'character' },
      { id: 'inbox-2', name: 'Inbox', kind: 'other' }
    ]
    world().files.set('bible/inbox-2.md', { text: inbox2, hash: hashOf(inbox2) })
    await connect(store)
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(fileOf('bible/inbox-2.md')).not.toContain('Hello')
    expect(queued(store)).toEqual([])
  })

  it('2: an Inbox note whose unanswered save never reached the disk does not make a second Inbox while its Inbox is left out of the list', async () => {
    const store = await fresh()
    h.state.before['novel:saveFile'] = once(() => {
      throw new Error('Lost the connection to pc.')
    })
    await send(store, 'Hello')
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    // The Inbox exists on disk but is left out of the list (the computer could not read it for the list).
    world().bible = [{ id: 'mara', name: 'Mara', kind: 'character' }]
    await connect(store)
    expect([...world().files.keys()].filter((k) => k !== INBOX && /inbox/i.test(k))).toEqual([])
    expect(queued(store)[0]).toMatchObject({ sentCount: 0, resolvedEntryId: 'inbox' })
    // Once the list has it again, the note is added to it, once.
    world().bible = [
      { id: 'mara', name: 'Mara', kind: 'character' },
      { id: 'inbox', name: 'Inbox', kind: 'other' }
    ]
    await store.getState().retry(queued(store)[0].id)
    expect(blocks(fileOf(INBOX), BLOCK('Hello'))).toBe(1)
    expect(queued(store)).toEqual([])
  })

  it('2: a read error at the check keeps the count (only a confirmed absence clears it)', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    await send(store, 'Hello')
    h.state.before['novel:readFile'] = once(() => {
      throw new h.RemoteError('The file could not be read.')
    })
    await connect(store)
    expect(queued(store)[0]).toMatchObject({ error: 'The file could not be read.', sentCount: 0, resolvedEntryId: 'inbox' })
  })
})
