import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { WritingJob } from '../src/shared/phone'
import { PHONE_PROTOCOL } from '../src/shared/phone'
import { cleanHost, parsePairingLink } from '../src/lib/computers'
import { projectTitleFor } from '../src/lib/alerts'
import { RemoteError, RemoteLink } from '../src/lib/remote'

// Regression tests for the app audit (A2-A13): the link, the stores and the helpers, with a pretend computer.

const prefs: Record<string, unknown> = {}
let prefsOk = true
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => (key in prefs ? structuredClone(prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    if (!prefsOk) return false
    prefs[key] = structuredClone(value)
    return true
  },
  deviceName: async () => 'Phone'
}))
const toastError = vi.fn()
vi.mock('sonner', () => ({ toast: { error: (...a: unknown[]) => toastError(...a), success: vi.fn() } }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const calls: Call[] = []
const connect = vi.fn()
vi.mock('../src/lib/remote', async (orig) => ({
  ...(await orig<typeof import('../src/lib/remote')>()),
  link: {
    state: { kind: 'idle' },
    connect: (...a: unknown[]) => connect(...a),
    disconnect: () => undefined,
    onState: () => () => undefined,
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => calls.push({ channel, args, resolve, reject })),
    on: () => () => undefined
  }
}))

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const take = (channel: string): Call => {
  const i = calls.findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return calls.splice(i, 1)[0]
}

beforeEach(() => {
  calls.length = 0
  toastError.mockClear()
  connect.mockClear()
  prefsOk = true
  for (const k of Object.keys(prefs)) delete prefs[k]
})

// ---- the link (A2, A3, A4) ----

class FakeSocket {
  static all: FakeSocket[] = []
  readyState = 0
  sent: Record<string, unknown>[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor(readonly url: string) {
    FakeSocket.all.push(this)
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent)
  }
  welcome(): void {
    this.readyState = 1
    this.onopen?.({} as Event)
    this.reply({ t: 'welcome', protocol: PHONE_PROTOCOL, version: '1', name: 'jeff-ai' })
  }
}

const computer = { id: '1', name: 'jeff-ai', host: '100.88.114.32', port: 7421, token: 'secret' }

describe('the link heartbeat and failures', () => {
  let link: RemoteLink
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.all = []
    link = new RemoteLink((url) => new FakeSocket(url) as never)
    link.connect(computer, 'Pixel')
    FakeSocket.all[0].welcome()
  })
  afterEach(() => {
    link.disconnect()
    vi.useRealTimers()
  })
  const sock = (): FakeSocket => FakeSocket.all[FakeSocket.all.length - 1]

  it('A2: the heartbeat asks for a job that never exists, not for the whole project list', async () => {
    await vi.advanceTimersByTimeAsync(40_000)
    expect(sock().sent.at(-1)).toMatchObject({ t: 'invoke', channel: 'writing:job', args: ['rulz-heartbeat'] })
  })

  it('A3: an answer with ok:false proves the link is alive: no reconnect, pending jobs keep waiting', async () => {
    const other = link.invoke('writing:abort', 'job-1').catch((e: Error) => e)
    await vi.advanceTimersByTimeAsync(40_000)
    const beat = sock().sent.at(-1) as { id: string }
    sock().reply({ t: 'result', id: beat.id, ok: false, error: 'Nope.' })
    await vi.advanceTimersByTimeAsync(0)
    expect(FakeSocket.all).toHaveLength(1)
    expect(link.state.kind).toBe('connected')
    // The other request is still waiting (it was not failed by a reconnect).
    const first = sock().sent[1] as { id: string }
    sock().reply({ t: 'result', id: first.id, ok: true, value: null })
    expect(await other).toBeNull()
  })

  it('A3: an answer with ok:false rejects with a RemoteError that keeps the message', async () => {
    const p = link.invoke('writing:abort', 'job-1')
    const req = sock().sent.at(-1) as { id: string }
    sock().reply({ t: 'result', id: req.id, ok: false, error: 'That job is not running.' })
    const err = await p.catch((e: unknown) => e)
    expect(err).toBeInstanceOf(RemoteError)
    expect((err as Error).message).toBe('That job is not running.')
  })

  it('A3: a heartbeat that gets no answer still reconnects', async () => {
    await vi.advanceTimersByTimeAsync(40_000)
    await vi.advanceTimersByTimeAsync(10_000)
    expect(FakeSocket.all).toHaveLength(2)
  })

  it('a long story that is still arriving on a slow line is not cut off, and a dead line still is', async () => {
    const story = link.invoke('adventure:get', 'a-1').catch((e: Error) => e)
    const id = (sock().sent.at(-1) as { id: string }).id
    // Nothing is seen of a message before all of it is in: 85 s of silence.
    await vi.advanceTimersByTimeAsync(85_000)
    expect(FakeSocket.all).toHaveLength(1)
    sock().reply({ t: 'result', id, ok: true, value: { id: 'a-1' } })
    expect(await story).toEqual({ id: 'a-1' })
    // The heartbeat (asked once, not at every beat) waits on, as something came in.
    expect(sock().sent.filter((m) => m.channel === 'writing:job')).toHaveLength(1)
    // Then nothing at all comes in any more.
    await vi.advanceTimersByTimeAsync(56_000)
    expect(FakeSocket.all).toHaveLength(2)
  })

  it('A4: a send that throws leaves no pending entry or timer behind', async () => {
    const before = vi.getTimerCount()
    sock().send = () => {
      throw new Error('closing')
    }
    await expect(link.invoke('writing:abort', 'x')).rejects.toThrow()
    expect(vi.getTimerCount()).toBe(before)
  })
})

// ---- Preferences (A5) ----

describe('A5: Preferences report failures and keep a corrupt value', () => {
  it('savePref returns false when the storage refuses, true when it works', async () => {
    const store = new Map<string, string>()
    let fail = false
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        if (fail) throw new Error('quota')
        store.set(k, v)
      },
      removeItem: (k: string) => void store.delete(k)
    })
    const native = await vi.importActual<typeof import('../src/lib/native')>('../src/lib/native')
    expect(await native.savePref('a', { x: 1 })).toBe(true)
    fail = true
    expect(await native.savePref('a', { x: 2 })).toBe(false)
    fail = false
    store.set('list', '{broken')
    expect(await native.loadPref('list', ['fallback'])).toEqual(['fallback'])
    expect(store.get('list.corrupt')).toBe('{broken')
    vi.unstubAllGlobals()
  })

  it('a value that is not what it should be is put aside too, and what can be used of it is given', async () => {
    const store = new Map<string, string>()
    let full = false
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        if (full) throw new Error('quota')
        store.set(k, v)
      },
      removeItem: (k: string) => void store.delete(k)
    })
    const native = await vi.importActual<typeof import('../src/lib/native')>('../src/lib/native')
    const { storedDrafts } = await import('../src/lib/autosave')
    const good = { text: 'Mine.', baseHash: 'h1', savedAt: 1 }
    const told: string[] = []
    const load = (): Promise<unknown> => native.loadPref('drafts', {}, (why) => told.push(why), storedDrafts)
    store.set('drafts', JSON.stringify({ a: good }))
    expect(await load()).toEqual({ a: good })
    expect(told).toEqual([])
    store.set('drafts', '[]')
    expect(await load()).toEqual({})
    expect(store.get('drafts.corrupt')).toBe('[]')
    store.set('drafts', JSON.stringify({ a: good, b: { text: 'No base.' } }))
    expect(await load()).toEqual({ a: good })
    expect(store.get('drafts.corrupt-2')).toContain('No base.')
    expect(told).toEqual(['unreadable', 'unreadable'])
    // It could not be put aside: nothing is given, so nothing is written over it.
    store.set('drafts', JSON.stringify({ a: good, c: 1 }))
    full = true
    expect(await load()).toEqual({})
    expect(told.at(-1)).toBe('failed')
    vi.unstubAllGlobals()
  })

  it('a draft that cannot be written to Preferences shows the "couldn’t be kept" message', async () => {
    const { createEditor, resetDraftCache } = await import('../src/stores/editor')
    resetDraftCache()
    const store = createEditor()
    const opening = store.getState().open('F', 'manuscript/a.md')
    await flush()
    take('novel:readFile').resolve({ path: 'manuscript/a.md', text: 'Disk.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    await opening
    store.getState().edit('Mine.')
    prefsOk = false
    const leaving = store.getState().leave()
    await flush()
    take('novel:saveFile').reject(new Error('Lost the connection.'))
    expect(await leaving).toBe(false)
    expect(toastError).toHaveBeenCalledWith(expect.stringContaining('couldn’t be kept'))
    // Kept nowhere else: the file stays open with the owner's text.
    expect(store.getState().buffer?.text).toBe('Mine.')
  })

  it('saving the computers list tells the owner when it fails', async () => {
    const { useLink } = await vi.importActual<typeof import('../src/stores/link')>('../src/stores/link')
    prefsOk = false
    await useLink.getState().add({ name: 'pc', host: '100.1.1.1', port: 7421, token: 't' })
    expect(toastError).toHaveBeenCalled()
  })
})

// ---- the interview (A6) ----

function job(id: string, extra: Partial<WritingJob> = {}): WritingJob {
  return {
    id,
    folder: 'F',
    request: { folder: 'F', action: 'interview', sceneId: null, baseHash: '', cursor: 0, selection: null, note: '', interview: { characterId: 'mara', turns: [] } },
    label: 'Interview',
    status: 'writing',
    alt: 1,
    of: 1,
    progress: null,
    partial: '',
    result: null,
    error: null,
    warnings: [],
    startedAt: 1,
    endedAt: null,
    ...extra
  }
}

describe('A6: an interview job that is already finished when run() returns', () => {
  it('keeps the question, the answer and no "thinking" marker', async () => {
    const { useInterview, chatKey } = await import('../src/stores/interview')
    const { useJobs } = await import('../src/stores/jobs')
    useJobs.setState({ jobs: {}, memos: {}, receivedAt: {}, removedAt: {} })
    useInterview.setState({ chats: {}, waiting: {} })
    await useInterview.getState().init()
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    take('writing:run').resolve(job('j1', { status: 'done', result: { kind: 'interview', characterId: 'mara', reply: 'At home.' } }))
    expect(await asked).toBe(true)
    await flush()
    const key = chatKey('F', 'mara')
    expect(useInterview.getState().chats[key]).toEqual([
      { role: 'user', text: 'Where were you?' },
      { role: 'assistant', text: 'At home.', jobId: 'j1' }
    ])
    expect(useInterview.getState().waiting[key]).toBeUndefined()
  })

  it('a finished job adopted from its event is not brought back as running by the later run() answer', async () => {
    const { useInterview } = await import('../src/stores/interview')
    const { useJobs } = await import('../src/stores/jobs')
    useJobs.setState({ jobs: {}, memos: {}, receivedAt: {}, removedAt: {} })
    useInterview.setState({ chats: {}, waiting: {} })
    await useInterview.getState().init()
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    // The done event comes first (as the writing:job listener would put it in the store); it is adopted and dismissed.
    useJobs.setState((s) => ({ jobs: { ...s.jobs, j2: job('j2', { status: 'done', result: { kind: 'interview', characterId: 'mara', reply: 'At home.' } }) } }))
    await flush()
    take('writing:run').resolve(job('j2', { status: 'preparing' }))
    expect(await asked).toBe(true)
    expect(useJobs.getState().jobs.j2).toBeUndefined()
  })
})

// ---- the scene text for a job (A9) ----

describe('A9: the text sent with a summarize job belongs to the scene asked for', () => {
  it('sends nothing when the open scene changed during the save', async () => {
    const { useScene } = await import('../src/stores/editor')
    const { useProject } = await import('../src/stores/project')
    const { startSummarizeScene } = await import('../src/stores/actions')
    useProject.setState({
      state: {
        folder: 'F',
        outline: { chapters: [{ id: 'c1', title: 'C', scenes: [{ id: 'sA', file: 'a.md' }, { id: 'sB', file: 'b.md' }] }] }
      } as never
    })
    const bufferB = { folder: 'F', path: 'manuscript/b.md', text: 'Text of B.', baseHash: 'hB' }
    useScene.setState({
      buffer: { folder: 'F', path: 'manuscript/a.md', text: 'Text of A.', baseHash: 'hA' } as never,
      saveNow: async () => {
        useScene.setState({ buffer: bufferB as never })
      }
    })
    void startSummarizeScene('sA')
    await flush()
    await flush()
    expect(calls.filter((c) => c.channel === 'writing:run')).toHaveLength(0)
  })
})

// ---- the run memos (A11) ----

describe('A11: run memos of jobs the computer no longer lists', () => {
  it('drops old ones of that folder after a listing, and keeps the rest', async () => {
    const { useJobs } = await import('../src/stores/jobs')
    const day = 86_400_000
    const memo = (folder: string | undefined, age: number) => ({ text: 't', baseHash: 'h', at: Date.now() - age, folder })
    useJobs.setState({
      jobs: {},
      memos: {
        'old-gone': memo('F', 2 * day),
        'old-listed': memo('F', 2 * day),
        'fresh-gone': memo('F', 3_600_000),
        'other-folder': memo('G', 2 * day),
        legacy: memo(undefined, 2 * day)
      }
    })
    const refreshing = useJobs.getState().refresh('F')
    await flush()
    take('writing:jobs').resolve([job('old-listed', { status: 'done', request: { folder: 'F', action: 'continue', sceneId: 's1', baseHash: 'h', cursor: 0, selection: null, note: '' } })])
    await refreshing
    expect(Object.keys(useJobs.getState().memos).sort()).toEqual(['fresh-gone', 'legacy', 'old-listed', 'other-folder'])
  })
})

describe('run memos: only for results that are put in the text', () => {
  it('a check keeps no copy of the scene, each prose action does, and dismissing forgets it', async () => {
    const { useJobs } = await import('../src/stores/jobs')
    const { cardRequest, isProseAction, PROSE_ACTIONS } = await import('../src/lib/runs')
    useJobs.setState({ jobs: {}, memos: {}, removedAt: {}, receivedAt: {} })
    const start = async (action: 'checkScene' | 'summarizeScene' | 'continue', id: string): Promise<void> => {
      const run = useJobs.getState().run(cardRequest('F', action, { text: 'The scene.', baseHash: 'h' }, { sceneId: 's1' }))
      await flush()
      take('writing:run').resolve(job(id))
      await run
    }
    await start('checkScene', 'c')
    await start('summarizeScene', 's')
    expect(useJobs.getState().memos).toEqual({})
    await start('continue', 'p')
    expect(useJobs.getState().memos).toMatchObject({ p: { text: 'The scene.', baseHash: 'h', folder: 'F' } })
    void useJobs.getState().dismiss('c')
    expect(Object.keys(useJobs.getState().memos)).toEqual(['p'])
    void useJobs.getState().dismiss('p')
    expect(useJobs.getState().memos).toEqual({})
    // As the computer's isProseAction has them (novelPrompts.ts of the desktop app).
    expect([...new Set(PROSE_ACTIONS.map((a) => a.action))].sort()).toEqual(['condense', 'continue', 'dialogue', 'draftScene', 'expand', 'rewrite'])
    expect(isProseAction('updateState')).toBe(false)
  })
})

// ---- addresses (A12) and notification titles (A13) ----

describe('A12: typed addresses and pairing links', () => {
  it('keeps every group of a bare IPv6 address', () => {
    expect(cleanHost('fd7a:115c:a1e0::1')).toBe('fd7a:115c:a1e0::1')
    expect(cleanHost('fd7a::1')).toBe('fd7a::1')
  })
  it('takes the port off a bracketed IPv6 address and off a name or IPv4 address', () => {
    expect(cleanHost('[fd7a:115c::1]:7421')).toBe('fd7a:115c::1')
    expect(cleanHost('100.1.2.3:7421')).toBe('100.1.2.3')
    expect(cleanHost('http://pc.ts.net:7421/rulz-writer')).toBe('pc.ts.net')
  })
  it('turns down a pairing host with spaces or odd characters', () => {
    expect(parsePairingLink('rulzwriter://pair?host=100.1.1.1%20evil&token=t')).toBeNull()
    expect(parsePairingLink('rulzwriter://pair?host=a%2Fb&token=t')).toBeNull()
    expect(parsePairingLink('rulzwriter://pair?host=100.1.1.1&token=t&dns=bad%20name')).toBeNull()
    expect(parsePairingLink('rulzwriter://pair?host=fd7a:115c::1&token=t')).toMatchObject({ host: 'fd7a:115c::1' })
    expect(parsePairingLink('rulzwriter://pair?host=::::&token=t')).toBeNull()
    expect(parsePairingLink('rulzwriter://pair?host=fd7a::1::2&token=t')).toBeNull()
  })
})

describe('A13: the project named in a finished-job notification', () => {
  it('uses the job’s own project, then the folder name', () => {
    const open = { folder: 'C:\\W\\One', title: 'One' }
    const list = [{ folder: 'C:\\W\\Two', title: 'Two' }]
    expect(projectTitleFor('C:\\W\\One', open, list)).toBe('One')
    expect(projectTitleFor('C:\\W\\Two', open, list)).toBe('Two')
    expect(projectTitleFor('C:\\W\\Three', open, list)).toBe('Three')
    expect(projectTitleFor('/home/w/Four/', undefined, [])).toBe('Four')
  })
})
