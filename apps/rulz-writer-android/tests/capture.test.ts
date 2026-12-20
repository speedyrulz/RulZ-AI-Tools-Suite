import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  appendBlock,
  cleanNote,
  countBlocks,
  defaultEntry,
  defaultProject,
  dequeue,
  enqueue,
  findInbox,
  noteBlock,
  patchNote,
  queueOf,
  sanitizeQueue,
  sendable,
  sharedToNote,
  stampOf,
  waitingLine,
  type QueuedNote
} from '../src/lib/capture'

// Quick capture: the pure functions, then the store against a pretend computer (files in memory, faults on demand).

interface FakeFile {
  text: string
  hash: string
}
type Hook = (args: unknown[]) => unknown

const h = vi.hoisted(() => {
  class RemoteError extends Error {}
  const state = {
    connected: true,
    computerId: 'pc1',
    /** The folder the app itself has open, if any. */
    openApp: null as string | null,
    bible: [] as { id: string; name: string; kind: string }[],
    files: new Map<string, FakeFile>(),
    calls: [] as string[],
    closed: [] as string[],
    prefs: {} as Record<string, unknown>,
    listeners: [] as ((s: { kind: string }) => void)[],
    hooks: {} as Record<string, Hook>,
    /** Number of saves that find the file changed by someone else first. */
    interfere: 0,
    /** The next save is written, but its answer never arrives. */
    loseAnswer: false,
    readOnly: false,
    version: 1
  }
  return { RemoteError, state }
})

vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (key in h.state.prefs ? structuredClone(h.state.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    h.state.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/lib/speech', () => ({ stopReading: () => undefined }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: h.state.computerId, name: 'pc' }), linkedComputerId: () => h.state.computerId }))
vi.mock('../src/stores/project', () => ({
  useProject: {
    getState: () => ({ state: h.state.openApp ? { folder: h.state.openApp, bible: h.state.bible } : null }),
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
    invoke: async (channel: string, ...args: unknown[]) => {
      const s = h.state
      s.calls.push(channel)
      if (!s.connected) throw new Error('Not connected to pc.')
      const hooked = await s.hooks[channel]?.(args)
      if (hooked !== undefined) return hooked
      switch (channel) {
        case 'novel:openProject':
          return { folder: args[0], bible: s.bible }
        case 'novel:closeProject':
          s.closed.push(String(args[0]))
          return undefined
        case 'novel:createEntry': {
          const name = String(args[1])
          const entry = { id: name.toLowerCase(), name, kind: String(args[2]) }
          s.bible.push(entry)
          s.files.set(`bible/${entry.id}.md`, { text: `---\nname: ${name}\n---\n`, hash: `h${s.version++}` })
          return entry
        }
        case 'novel:readFile': {
          const f = s.files.get(String(args[1])) ?? { text: '', hash: '' }
          return { path: args[1], text: f.text, hash: f.hash, meta: { bom: false, eol: 'lf' }, readOnly: s.readOnly, journal: null }
        }
        case 'novel:saveFile': {
          const req = args[0] as { path: string; text: string; baseHash: string }
          let f = s.files.get(req.path) ?? { text: '', hash: '' }
          if (s.interfere > 0) {
            s.interfere--
            f = { text: `${f.text}Changed on the computer.\n`, hash: `h${s.version++}` }
            s.files.set(req.path, f)
          }
          if (req.baseHash !== f.hash) return { ok: false, reason: 'conflict', diskHash: f.hash, diskText: f.text }
          const hash = `h${s.version++}`
          s.files.set(req.path, { text: req.text, hash })
          if (s.loseAnswer) {
            s.loseAnswer = false
            throw new Error('Lost the connection to pc.')
          }
          return { ok: true, hash }
        }
      }
      throw new Error(`unexpected ${channel}`)
    }
  }
}))

const FOLDER = 'C:\\Novels\\Ferry'
const NOON = new Date(2026, 11, 14, 15, 30).getTime()
const BLOCK = (text: string): string => `**2026-12-14 15:30**\n${text}`

const note = (id: string, extra: Partial<QueuedNote> = {}): QueuedNote => ({
  id,
  computerId: 'pc1',
  folder: FOLDER,
  projectTitle: 'Ferry',
  entryId: null,
  entryName: 'Inbox',
  text: `Note ${id}`,
  createdAt: NOON,
  block: BLOCK(`Note ${id}`),
  ...extra
})

describe('note text', () => {
  it('writes the time in the phone’s own time zone, padded', () => {
    expect(stampOf(new Date(2026, 0, 4, 9, 5).getTime())).toBe('2026-01-04 09:05')
    expect(stampOf(NOON)).toBe('2026-12-14 15:30')
  })

  it('cleans line endings and blank lines at the ends, and keeps the writer’s own lines', () => {
    expect(cleanNote('\r\n  \r\nFirst\r\n\r\nSecond  \r\n\r\n')).toBe('First\n\nSecond')
    expect(cleanNote('   ')).toBe('')
  })

  it('makes the block: the time in bold on its own line, then the note', () => {
    expect(noteBlock('Check the ferry times.\r\nAsk Mara.', NOON)).toBe('**2026-12-14 15:30**\nCheck the ferry times.\nAsk Mara.')
  })

  it('adds the block at the end after one blank line, however the entry ends', () => {
    const block = BLOCK('Hello')
    expect(appendBlock('', block)).toBe(`${block}\n`)
    expect(appendBlock('Body', block)).toBe(`Body\n\n${block}\n`)
    expect(appendBlock('Body\n', block)).toBe(`Body\n\n${block}\n`)
    expect(appendBlock('Body\n\n\n', block)).toBe(`Body\n\n${block}\n`)
    expect(appendBlock('Body\r\nMore\r\n', block)).toBe(`Body\nMore\n\n${block}\n`)
    expect(appendBlock('---\nname: Inbox\n---\n', block)).toBe(`---\nname: Inbox\n---\n\n${block}\n`)
  })

  it('J: leaves a lone CR in the entry as it is (only CRLF is made plain, as countBlocks reads it)', () => {
    const block = BLOCK('Hello')
    expect(appendBlock('Old\rline\r\nMore', block)).toBe(`Old\rline\nMore\n\n${block}\n`)
    expect(countBlocks(appendBlock('Old\rline', block), block)).toBe(1)
  })

  it('counts the block only where it stands as a whole block', () => {
    const block = BLOCK('Hello')
    expect(countBlocks(appendBlock('Body', block), block)).toBe(1)
    expect(countBlocks(appendBlock('Body', block).replace(/\n/g, '\r\n'), block)).toBe(1)
    expect(countBlocks('Body\n\n**2026-12-14 15:31**\nHello\n', block)).toBe(0)
    expect(countBlocks('Body', block)).toBe(0)
    // A note whose text is the start of another note's is not counted inside it; two identical notes count two.
    expect(countBlocks(appendBlock('Body', BLOCK('Hello world')), block)).toBe(0)
    expect(countBlocks(appendBlock('Body', BLOCK('Hello\nworld')), block)).toBe(0)
    expect(countBlocks(appendBlock(appendBlock('Body', block), block), block)).toBe(2)
    expect(countBlocks(`${block}\n`, block)).toBe(1)
    expect(countBlocks(`${block}\n\nMore\n`, block)).toBe(1)
    expect(countBlocks(`Body\n${block}\n`, block)).toBe(0)
  })

  it('puts a shared subject on the first line', () => {
    expect(sharedToNote('Ferry times', 'https://example.org/ferry')).toBe('Ferry times\nhttps://example.org/ferry')
    expect(sharedToNote(null, '  Just text ')).toBe('Just text')
    expect(sharedToNote('Only a subject', '')).toBe('Only a subject')
    expect(sharedToNote('Same', 'Same')).toBe('Same')
    expect(sharedToNote('', '')).toBe('')
  })

  it('finds the Inbox: kind other first, then any entry of that name', () => {
    const entries: { id: string; name: string; kind: 'character' | 'place' | 'lore' | 'other' }[] = [
      { id: 'a', name: 'Mara', kind: 'character' },
      { id: 'inbox-2', name: 'inbox', kind: 'lore' },
      { id: 'inbox', name: 'Inbox', kind: 'other' }
    ]
    expect(findInbox(entries)?.id).toBe('inbox')
    expect(findInbox(entries.slice(0, 2))?.id).toBe('inbox-2')
    expect(findInbox(entries.slice(0, 1))).toBeNull()
    expect(defaultEntry(entries)).toBe('inbox')
    expect(defaultEntry([])).toBe('')
  })

  it('starts on the last project a note went to, else the last opened, else the first', () => {
    const projects = [
      { folder: 'A', title: 'A' },
      { folder: 'B', title: 'B' },
      { folder: 'C', title: 'C' }
    ]
    expect(defaultProject(projects, 'C', 'B')).toBe('C')
    expect(defaultProject(projects, 'gone', 'B')).toBe('B')
    expect(defaultProject(projects, undefined, 'gone')).toBe('A')
    expect(defaultProject([], 'C', 'B')).toBe('')
  })

  it('says how many notes wait', () => {
    expect(waitingLine(1)).toBe('1 note waiting to be added')
    expect(waitingLine(2)).toBe('2 notes waiting to be added')
  })
})

describe('the queue', () => {
  it('keeps notes per computer in the order they were written', () => {
    let q = enqueue({}, note('1'))
    q = enqueue(q, note('2'))
    q = enqueue(q, note('3', { computerId: 'pc2' }))
    expect(queueOf(q, 'pc1').map((n) => n.id)).toEqual(['1', '2'])
    expect(queueOf(q, 'pc2').map((n) => n.id)).toEqual(['3'])
    expect(queueOf(q, 'none')).toEqual([])
  })

  it('takes a note out, drops the computer’s key when it was the last, and leaves the rest alone', () => {
    const q = enqueue(enqueue({}, note('1')), note('2'))
    const one = dequeue(q, 'pc1', '1')
    expect(queueOf(one, 'pc1').map((n) => n.id)).toEqual(['2'])
    expect(dequeue(one, 'pc1', '2')).toEqual({})
    expect(dequeue(q, 'pc1', 'zzz')).toBe(q)
    expect(q.pc1).toHaveLength(2)
  })

  it('changes one note without touching the others', () => {
    const q = enqueue(enqueue({}, note('1')), note('2'))
    const next = patchNote(q, 'pc1', '2', { error: 'No.' })
    expect(next.pc1[0].error).toBeUndefined()
    expect(next.pc1[1].error).toBe('No.')
    expect(patchNote(q, 'pc1', 'zzz', { error: 'x' })).toBe(q)
  })

  it('sends in order, and holds back the notes behind a refused one for the same entry only', () => {
    const list = [note('1', { error: 'Refused.' }), note('2'), note('3', { entryId: 'mara' }), note('4', { folder: 'other' }), note('5', { entryId: 'mara' })]
    expect(sendable(list).map((n) => n.id)).toEqual(['3', '4', '5'])
    expect(sendable([note('1'), note('2')]).map((n) => n.id)).toEqual(['1', '2'])
  })

  it('reads a saved queue and drops what is not a note', () => {
    const q = sanitizeQueue({ pc1: [note('1'), { nonsense: true }, null, { ...note('2'), createdAt: 'later' }], pc2: 'bad', pc3: [] })
    expect(q).toEqual({ pc1: [note('1')] })
    expect(sanitizeQueue(null)).toEqual({})
    expect(sanitizeQueue('x')).toEqual({})
  })
})

describe('adding notes (store)', () => {
  const fileOf = (path: string): string => h.state.files.get(path)?.text ?? ''
  const count = (text: string, part: string): number => text.split(part).length - 1

  async function fresh() {
    vi.resetModules()
    // As the project store does it (it is a stand-in here).
    const { setOnScreen } = await import('../src/stores/projectUse')
    setOnScreen(() => h.state.openApp)
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    return useCapture
  }
  const send = (store: Awaited<ReturnType<typeof fresh>>, text: string, extra: { entryId?: string | null; entryName?: string } = {}) =>
    store.getState().submit({ folder: FOLDER, projectTitle: 'Ferry', entryId: extra.entryId ?? null, entryName: extra.entryName ?? 'Inbox', text })
  const connect = async (store: Awaited<ReturnType<typeof fresh>>): Promise<void> => {
    h.state.connected = true
    for (const l of h.state.listeners) l({ kind: 'connected' })
    await store.getState().flush()
  }

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(NOON)
    const s = h.state
    s.connected = true
    s.computerId = 'pc1'
    s.openApp = null
    s.bible = [{ id: 'inbox', name: 'Inbox', kind: 'other' }]
    s.files = new Map([['bible/inbox.md', { text: '---\nname: Inbox\nkind: other\n---\nOld note.\n', hash: 'h0' }]])
    s.calls = []
    s.closed = []
    s.prefs = {}
    s.listeners = []
    s.hooks = {}
    s.interfere = 0
    s.loseAnswer = false
    s.readOnly = false
    s.version = 1
  })
  afterEach(() => vi.useRealTimers())

  it('adds the note to the end of the Inbox and closes the project it opened for that', async () => {
    const store = await fresh()
    expect(await send(store, 'Ask Mara about the ferry.')).toEqual({ status: 'added' })
    expect(fileOf('bible/inbox.md')).toBe(`---\nname: Inbox\nkind: other\n---\nOld note.\n\n${BLOCK('Ask Mara about the ferry.')}\n`)
    await new Promise((r) => setImmediate(r))
    expect(h.state.closed).toEqual([FOLDER])
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
    expect(h.state.prefs.captureQueue).toEqual({})
  })

  it('leaves the project open when the app has it open itself', async () => {
    h.state.openApp = FOLDER
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('added')
    await new Promise((r) => setImmediate(r))
    expect(h.state.closed).toEqual([])
  })

  it('adds a second note under the first, each with its own time', async () => {
    const store = await fresh()
    await send(store, 'One')
    vi.setSystemTime(NOON + 5 * 60_000)
    await send(store, 'Two')
    const text = fileOf('bible/inbox.md')
    expect(text.endsWith('**2026-12-14 15:30**\nOne\n\n**2026-12-14 15:35**\nTwo\n')).toBe(true)
  })

  it('makes the Inbox (kind other) once when the project has none', async () => {
    h.state.bible = []
    h.state.files = new Map()
    const store = await fresh()
    expect((await send(store, 'First')).status).toBe('added')
    expect((await send(store, 'Second')).status).toBe('added')
    expect(h.state.calls.filter((c) => c === 'novel:createEntry')).toHaveLength(1)
    expect(h.state.bible).toEqual([{ id: 'inbox', name: 'Inbox', kind: 'other' }])
    expect(fileOf('bible/inbox.md')).toBe(`---\nname: Inbox\n---\n\n${BLOCK('First')}\n\n${BLOCK('Second')}\n`)
  })

  it('adds to another entry of the project', async () => {
    h.state.bible.push({ id: 'mara', name: 'Mara', kind: 'character' })
    h.state.files.set('bible/mara.md', { text: '---\nname: Mara\n---\nShe sails.\n', hash: 'hm' })
    const store = await fresh()
    expect((await send(store, 'Afraid of water?', { entryId: 'mara', entryName: 'Mara' })).status).toBe('added')
    expect(fileOf('bible/mara.md')).toBe(`---\nname: Mara\n---\nShe sails.\n\n${BLOCK('Afraid of water?')}\n`)
    expect(fileOf('bible/inbox.md')).not.toContain('Afraid')
  })

  it('refuses a note for an entry that is gone, without writing a file for it, and keeps it waiting with the error', async () => {
    const store = await fresh()
    const r = await send(store, 'Hello', { entryId: 'gone', entryName: 'Old entry' })
    expect(r.status).toBe('refused')
    expect(r.status === 'refused' && r.error).toContain('“Old entry” is not in the project any more.')
    expect(h.state.files.has('bible/gone.md')).toBe(false)
    expect(queueOf(store.getState().queue, 'pc1').map((n) => n.error)).toEqual([r.status === 'refused' ? r.error : ''])
  })

  it('reads again and retries when the entry changed meanwhile', async () => {
    h.state.interfere = 2
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('added')
    expect(h.state.calls.filter((c) => c === 'novel:saveFile')).toHaveLength(3)
    const text = fileOf('bible/inbox.md')
    expect(text).toContain('Changed on the computer.')
    expect(count(text, BLOCK('Hello'))).toBe(1)
    // The note goes after what the other change added, not over it.
    expect(text.indexOf('Changed on the computer.')).toBeLessThan(text.indexOf(BLOCK('Hello')))
  })

  it('gives up after three tries and says why; the note waits once, with the error', async () => {
    h.state.interfere = 3
    const store = await fresh()
    const r = await send(store, 'Hello')
    expect(r.status).toBe('refused')
    expect(h.state.calls.filter((c) => c === 'novel:saveFile')).toHaveLength(3)
    expect(fileOf('bible/inbox.md')).not.toContain('Hello')
    expect(queueOf(store.getState().queue, 'pc1').map((n) => [n.text, !!n.error])).toEqual([['Hello', true]])
  })

  it('does not add a note twice when the answer to its save was lost', async () => {
    h.state.loseAnswer = true
    const store = await fresh()
    // The file was written, the answer never came: the note waits, without an error, its outcome unknown.
    expect(await send(store, 'Hello')).toEqual({ status: 'queued', unconfirmed: true })
    expect(count(fileOf('bible/inbox.md'), BLOCK('Hello'))).toBe(1)
    expect(queueOf(store.getState().queue, 'pc1')).toHaveLength(1)
    expect(queueOf(store.getState().queue, 'pc1')[0].error).toBeUndefined()
    // Sent again: the block is found in the entry, so nothing more is written.
    const saves = h.state.calls.filter((c) => c === 'novel:saveFile').length
    await connect(store)
    expect(h.state.calls.filter((c) => c === 'novel:saveFile')).toHaveLength(saves)
    expect(count(fileOf('bible/inbox.md'), BLOCK('Hello'))).toBe(1)
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
  })

  it('does not make the Inbox twice when the answer to its creation was lost', async () => {
    h.state.bible = []
    h.state.files = new Map()
    let lost = true
    h.state.hooks['novel:createEntry'] = async (args) => {
      if (!lost) return undefined
      lost = false
      // The entry is made, but the answer never arrives.
      h.state.bible.push({ id: 'inbox', name: String(args[1]), kind: 'other' })
      h.state.files.set('bible/inbox.md', { text: '---\nname: Inbox\n---\n', hash: 'h9' })
      throw new Error('Lost the connection to pc.')
    }
    const store = await fresh()
    expect((await send(store, 'Hello')).status).toBe('queued')
    await connect(store)
    expect(h.state.calls.filter((c) => c === 'novel:createEntry')).toHaveLength(1)
    expect(count(fileOf('bible/inbox.md'), BLOCK('Hello'))).toBe(1)
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
  })

  it('keeps the note on the phone when the computer is not reachable, and says nothing was sent', async () => {
    h.state.connected = false
    const store = await fresh()
    expect(await send(store, 'Written on the train')).toEqual({ status: 'queued' })
    expect(h.state.calls).toEqual([])
    const saved = (h.state.prefs.captureQueue as Record<string, QueuedNote[]>).pc1
    expect(saved).toHaveLength(1)
    expect(saved[0]).toMatchObject({ computerId: 'pc1', folder: FOLDER, entryId: null, entryName: 'Inbox', text: 'Written on the train', createdAt: NOON })
    expect(typeof saved[0].id).toBe('string')
  })

  it('sends the waiting notes in order when the link connects, also after the app was closed', async () => {
    h.state.connected = false
    const first = await fresh()
    await send(first, 'One')
    vi.setSystemTime(NOON + 60_000)
    await send(first, 'Two')
    vi.setSystemTime(NOON + 120_000)
    await send(first, 'Three', { entryId: 'mara', entryName: 'Mara' })
    h.state.bible.push({ id: 'mara', name: 'Mara', kind: 'character' })
    h.state.files.set('bible/mara.md', { text: '---\nname: Mara\n---\n', hash: 'hm' })
    expect(h.state.calls).toEqual([])

    // The app is closed and opened again: the notes come back from Preferences.
    h.state.listeners = []
    const store = await fresh()
    expect(queueOf(store.getState().queue, 'pc1')).toHaveLength(3)
    await connect(store)
    const inbox = fileOf('bible/inbox.md')
    expect(inbox.indexOf('\nOne\n')).toBeGreaterThan(0)
    expect(inbox.indexOf('\nOne\n')).toBeLessThan(inbox.indexOf('\nTwo\n'))
    expect(fileOf('bible/mara.md')).toContain('\nThree\n')
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
    expect(h.state.prefs.captureQueue).toEqual({})
  })

  it('stops when the connection drops part-way and keeps the rest, without an error', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'One')
    await send(store, 'Two')
    let saves = 0
    h.state.hooks['novel:saveFile'] = async () => {
      if (++saves === 1) return undefined
      h.state.connected = false
      throw new Error('Lost the connection to pc.')
    }
    await connect(store)
    const left = queueOf(store.getState().queue, 'pc1')
    expect(left.map((n) => n.text)).toEqual(['Two'])
    expect(left[0].error).toBeUndefined()
    delete h.state.hooks['novel:saveFile']
    await connect(store)
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
    expect(fileOf('bible/inbox.md')).toContain('\nTwo\n')
  })

  it('keeps a refused note queued with its error, holds the later notes for that entry, and sends all in order on retry', async () => {
    h.state.connected = false
    h.state.bible.push({ id: 'mara', name: 'Mara', kind: 'character' })
    h.state.files.set('bible/mara.md', { text: '---\nname: Mara\n---\n', hash: 'hm' })
    const store = await fresh()
    await send(store, 'One')
    await send(store, 'Two')
    await send(store, 'Three', { entryId: 'mara', entryName: 'Mara' })
    h.state.hooks['novel:saveFile'] = async (args) => ((args[0] as { path: string }).path === 'bible/inbox.md' ? { ok: false, reason: 'error', error: 'The disk is full.' } : undefined)
    await connect(store)
    const left = queueOf(store.getState().queue, 'pc1')
    expect(left.map((n) => [n.text, n.error])).toEqual([
      ['One', 'The disk is full.'],
      ['Two', undefined]
    ])
    expect(fileOf('bible/mara.md')).toContain('\nThree\n')
    expect(h.state.prefs.captureQueue).toMatchObject({ pc1: [{ text: 'One', error: 'The disk is full.' }, { text: 'Two' }] })

    // A refusal that is not a lost connection is not tried again by itself.
    const saves = h.state.calls.filter((c) => c === 'novel:saveFile').length
    await connect(store)
    expect(h.state.calls.filter((c) => c === 'novel:saveFile')).toHaveLength(saves)

    delete h.state.hooks['novel:saveFile']
    await store.getState().retry()
    const inbox = fileOf('bible/inbox.md')
    expect(inbox.indexOf('\nOne\n')).toBeLessThan(inbox.indexOf('\nTwo\n'))
    expect(queueOf(store.getState().queue, 'pc1')).toEqual([])
  })

  it('shows a refusal on the screen at once and keeps that note waiting with its error (not twice)', async () => {
    h.state.readOnly = true
    const store = await fresh()
    const r = await send(store, 'Hello')
    expect(r.status).toBe('refused')
    expect(r.status === 'refused' && r.error).toContain('can’t be changed')
    expect(queueOf(store.getState().queue, 'pc1').map((n) => n.text)).toEqual(['Hello'])
    expect(h.state.calls).not.toContain('novel:saveFile')
  })

  it('deletes a waiting note, and sends the remaining ones only to their own computer', async () => {
    h.state.connected = false
    const store = await fresh()
    await send(store, 'One')
    await send(store, 'Two')
    const [one] = queueOf(store.getState().queue, 'pc1')
    await store.getState().remove(one.id)
    expect(queueOf(store.getState().queue, 'pc1').map((n) => n.text)).toEqual(['Two'])
    // Another computer is the current one: the first computer's note stays where it is.
    h.state.computerId = 'pc2'
    await connect(store)
    expect(h.state.calls).toEqual([])
    expect(queueOf(store.getState().queue, 'pc1')).toHaveLength(1)
  })

  it('does not add an empty note', async () => {
    const store = await fresh()
    expect((await send(store, ' \n ')).status).toBe('failed')
    expect(h.state.calls).toEqual([])
  })
})
