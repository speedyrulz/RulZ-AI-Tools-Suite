import { beforeEach, describe, expect, it, vi } from 'vitest'
import { emptyState, noChanges, type Adventure, type AdventureJob, type AdventureNode } from '../src/shared/adventure'
import type { NovelProjectState } from '../src/shared/novel'
import type { WritingJob } from '../src/shared/phone'
import type { StatRow } from '../src/components/adventure/editHelpers'
import type { Turn } from '../src/stores/interview'

// The interview, voice notes, adventures and Undo the replace, against a pretend computer and phone storage. Every
// request to the computer waits until the test answers it, unless `answers` has one for its channel.

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }

const h = vi.hoisted(() => ({
  prefs: {} as Record<string, string>,
  /** Storage that can't be read, or written, for a key. */
  readFails: (_key: string): boolean => false,
  writeFails: (_key: string): boolean => false,
  /** Requests and storage writes, in order. */
  log: [] as string[],
  answers: {} as Record<string, (...args: unknown[]) => unknown>,
  listeners: {} as Record<string, (v: unknown) => void>,
  errors: [] as string[]
}))
let calls: Call[] = []
const waitingCalls = (channel: string): Call[] => calls.filter((c) => c.channel === channel)
const call = (channel: string): Call => {
  const c = waitingCalls(channel).at(-1)
  if (!c) throw new Error(`${channel} was not sent`)
  return c
}

vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), confirm: () => true })
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void) => {
    if (h.readFails(key)) {
      onTrouble?.('failed')
      return fallback
    }
    return key in h.prefs ? JSON.parse(h.prefs[key]) : fallback
  },
  savePref: async (key: string, value: unknown) => {
    h.log.push(`save ${key}`)
    if (h.writeFails(key)) return false
    h.prefs[key] = JSON.stringify(value)
    return true
  }
}))
vi.mock('sonner', () => ({ toast: { error: (m: string) => h.errors.push(m), success: () => undefined, info: () => undefined, warning: () => undefined } }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc', name: 'pc' }), linkedComputerId: () => 'pc', useLink: () => undefined }))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class extends Error {},
  link: {
    connected: true,
    onState: () => () => undefined,
    on: (channel: string, fn: (v: unknown) => void) => {
      h.listeners[channel] = fn
      return () => undefined
    },
    invoke: (channel: string, ...args: unknown[]) => {
      h.log.push(channel)
      return new Promise((resolve, reject) => {
        calls.push({ channel, args, resolve, reject })
        if (h.answers[channel]) resolve(h.answers[channel](...args))
      })
    }
  }
}))

const settle = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r))
}

beforeEach(() => {
  vi.resetModules()
  calls = []
  Object.assign(h, { prefs: {}, log: [], answers: {}, listeners: {}, errors: [], readFails: () => false, writeFails: () => false })
})

describe('the interview', () => {
  const KEY = 'F\nmara'
  const user = (text: string): Turn => ({ role: 'user', text })
  const job = (id: string, question: string, extra: Partial<WritingJob> = {}): WritingJob => ({
    id,
    folder: 'F',
    request: { folder: 'F', action: 'interview', sceneId: 's', baseHash: '', cursor: 0, selection: null, note: '', interview: { characterId: 'mara', turns: [user(question)] } },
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
  })
  const answered = (id: string, question: string, reply: string): WritingJob => job(id, question, { status: 'done', result: { kind: 'interview', characterId: 'mara', reply } })

  /** Starts the app (again): the phone's storage stays, everything in memory is new. */
  async function start() {
    vi.resetModules()
    const { useInterview } = await import('../src/stores/interview')
    const { useJobs } = await import('../src/stores/jobs')
    await useJobs.getState().init()
    await useInterview.getState().init()
    return {
      ask: (q: string) => useInterview.getState().ask('F', 's', 'mara', q),
      clear: () => useInterview.getState().clear('F', 'mara'),
      texts: () => (useInterview.getState().chats[KEY] ?? []).map((t) => t.text),
      waiting: () => useInterview.getState().waiting[KEY],
      setChat: (turns: Turn[]) => useInterview.setState({ chats: { [KEY]: turns } }),
      event: async (j: WritingJob) => {
        h.listeners['writing:job'](j)
        await settle()
      },
      list: async (jobs: WritingJob[]) => {
        void useJobs.getState().refresh('F')
        call('writing:jobs').resolve(jobs)
        await settle()
      }
    }
  }
  type App = Awaited<ReturnType<typeof start>>
  const asked = async (app: App, id: string, q: string): Promise<void> => {
    const p = app.ask(q)
    call('writing:run').resolve(job(id, q))
    await p
  }
  const sentTurns = (): { role: string; text: string }[] => (call('writing:run').args[0] as { interview: { turns: { role: string; text: string }[] } }).interview.turns

  it('does not send an unanswered question as history, and keeps it on screen', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q1')
    await app.event(answered('j1', 'Q1', 'A1'))
    await asked(app, 'j2', 'Q2')
    await app.event(job('j2', 'Q2', { status: 'error', error: 'No model is loaded.' }))
    void app.ask('Q3')
    expect(sentTurns()).toEqual([user('Q1'), { role: 'assistant', text: 'A1' }, user('Q3')])
    expect(app.texts()).toEqual(['Q1', 'A1', 'Q2', 'Q3'])
  })

  it('sends no answer whose question fell out of the chat', async () => {
    const app = await start()
    app.setChat([{ role: 'assistant', text: 'A0' }, user('Q1'), { role: 'assistant', text: 'A1' }])
    void app.ask('Q2')
    expect(sentTurns().map((t) => t.text)).toEqual(['Q1', 'A1', 'Q2'])
  })

  it('adds the question with an answer when the connection was lost before the job was known', async () => {
    const app = await start()
    const p = app.ask('Where were you?')
    call('writing:run').reject(new Error('Lost the connection'))
    expect(await p).toBe(false)
    await app.list([answered('j1', 'Where were you?', 'At home.')])
    expect(app.texts()).toEqual(['Where were you?', 'At home.'])
  })

  it('keeps the question that waits for its own answer last when another answer comes in', async () => {
    const app = await start()
    await asked(app, 'mine', 'Q2')
    await app.event(answered('other', 'Q1', 'A1'))
    expect(app.texts()).toEqual(['Q1', 'A1', 'Q2'])
    await app.event(answered('mine', 'Q2', 'A2'))
    expect(app.texts()).toEqual(['Q1', 'A1', 'Q2', 'A2'])
  })

  it('does not repeat an open question when its answer comes in after the next one was asked', async () => {
    // The app was restarted while j1 ran, so nothing waited for it any more and the next question could be asked.
    const app = await start()
    app.setChat([user('Q1')])
    await asked(app, 'j2', 'Q2')
    await app.event(answered('j1', 'Q1', 'A1'))
    expect(app.texts()).toEqual(['Q1', 'A1', 'Q2'])
  })

  it('keeps an answer that came in while a question was being sent that then could not be sent', async () => {
    const app = await start()
    const p = app.ask('Q2')
    await app.event(answered('j1', 'Q1', 'A1'))
    call('writing:run').reject(new Error('Refused'))
    expect(await p).toBe(false)
    expect(app.texts()).toEqual(['Q1', 'A1'])
    expect(app.waiting()).toBeUndefined()
    // The question went to storage with that answer: it must not come back at the next start.
    await new Promise((r) => setTimeout(r, 600))
    expect(h.prefs.interviews).not.toContain('Q2')
  })

  it('keeps the answer to a question whose own reply was lost', async () => {
    const app = await start()
    const p = app.ask('Q')
    await app.event(answered('j1', 'Q', 'A'))
    call('writing:run').reject(new Error('Lost the connection'))
    expect(await p).toBe(true)
    expect(app.texts()).toEqual(['Q', 'A'])
    expect(app.waiting()).toBeUndefined()
  })

  it('adds no answer to a conversation that was cleared while the character was thinking', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q')
    app.clear()
    await app.event(answered('j1', 'Q', 'A'))
    expect(app.texts()).toEqual([])
    expect(waitingCalls('writing:dismiss').map((c) => c.args[0])).toEqual(['j1'])
  })

  it('keeps a conversation cleared that was cleared while the question was being sent', async () => {
    const app = await start()
    const p = app.ask('Q')
    app.clear()
    call('writing:run').resolve(job('j1', 'Q'))
    await p
    expect(app.waiting()).toBeUndefined()
    await app.event(answered('j1', 'Q', 'A'))
    expect(app.texts()).toEqual([])

    // The answer can also be faster than the reply that names the job.
    const fast = app.ask('Again')
    app.clear()
    await app.event(answered('j2', 'Again', 'A'))
    call('writing:run').resolve(job('j2', 'Again'))
    await fast
    expect(app.texts()).toEqual([])
  })

  it('has saved the answer before the computer is told to forget it', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q')
    h.log = []
    await app.event(answered('j1', 'Q', 'A'))
    expect(h.log.filter((l) => l === 'save interviews' || l === 'writing:dismiss')).toEqual(['save interviews', 'writing:dismiss'])
    expect(h.prefs.interviews).toContain('"A"')
  })

  it('leaves the answer on the computer while it can’t be saved, and dismisses it once it is', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q')
    h.writeFails = (key) => key === 'interviews'
    await app.event(answered('j1', 'Q', 'A'))
    expect(waitingCalls('writing:dismiss')).toHaveLength(0)
    h.writeFails = () => false
    await app.list([answered('j1', 'Q', 'A')])
    expect(waitingCalls('writing:dismiss')).toHaveLength(1)
    expect(app.texts()).toEqual(['Q', 'A'])
  })

  it('dismisses an answer again when the first dismiss was lost', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q')
    await app.event(answered('j1', 'Q', 'A'))
    call('writing:dismiss').reject(new Error('Lost the connection'))
    await settle()
    await app.list([answered('j1', 'Q', 'A')])
    expect(waitingCalls('writing:dismiss')).toHaveLength(2)
    expect(app.texts()).toEqual(['Q', 'A'])
  })

  it('does not add an answer a second time after a restart', async () => {
    const app = await start()
    await asked(app, 'j1', 'Q')
    await app.event(answered('j1', 'Q', 'A'))
    await new Promise((r) => setTimeout(r, 600))
    const again = await start()
    await again.list([answered('j1', 'Q', 'A')])
    expect(again.texts()).toEqual(['Q', 'A'])
    expect(waitingCalls('writing:dismiss')).toHaveLength(2)
  })
})

describe('a voice note', () => {
  it('does not make an entry again that was deleted on the computer', async () => {
    const { saveVoiceNote } = await import('../src/components/InterviewTab')
    const { useProject } = await import('../src/stores/project')
    useProject.setState({ state: { folder: 'F' } as NovelProjectState })
    h.answers['novel:readFile'] = () => ({ text: '', hash: '', readOnly: false })
    h.answers['novel:saveFile'] = () => ({ ok: true, hash: 'new' })
    expect(await saveVoiceNote('mara', 'Aye.')).toBe(false)
    expect(waitingCalls('novel:saveFile')).toHaveLength(0)
    expect(h.errors).toEqual(['This entry is not in the project any more.'])
  })
})

describe('adventures', () => {
  const node = (id: string, parentId: string | null): AdventureNode => ({ id, parentId, input: { kind: 'start' }, text: id, choices: [], ended: false, changes: noChanges(), state: emptyState(), edited: false, rev: 1, createdAt: 1 })
  const adventure = (id = 'a'): Adventure => ({
    format: 1,
    id,
    setup: { title: 'A', genre: '', premise: '', character: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: null },
    nodes: { one: node('one', null), two: node('two', 'one'), three: node('three', 'two'), side: node('side', 'one') },
    rootId: 'one',
    currentId: 'two',
    rev: 1,
    createdAt: 1,
    updatedAt: 1
  })
  const job = (id: string, extra: Partial<AdventureJob> = {}): AdventureJob => ({ id, adventureId: 'a', kind: 'play', nodeId: 'one', input: { kind: 'action', text: 'Open the old door' }, status: 'done', progress: null, text: '', resultNodeId: 'two', error: null, warnings: [], startedAt: 1, endedAt: 2, ...extra })
  const store = async () => (await import('../src/stores/adventure')).useAdventure

  it('does not announce a passage that was already read after a reconnect', async () => {
    const s = await store()
    h.answers['adventure:get'] = () => adventure()
    h.answers['adventure:jobs'] = () => [job('old')]
    h.answers['adventure:setCurrent'] = () => ({ id: 'a', rev: 2, currentId: 'three' })
    await s.getState().open('a')
    await s.getState().move('three')
    await s.getState().refresh()
    expect(s.getState().otherNode).toBeNull()
    // On another branch it is not on the way to the position, but it was on screen before.
    await s.getState().move('side')
    await s.getState().refresh()
    expect(s.getState().otherNode).toBeNull()
  })

  it('does not announce a passage on the way to where the adventure is opened', async () => {
    const s = await store()
    h.answers['adventure:get'] = () => ({ ...adventure(), currentId: 'three' })
    h.answers['adventure:jobs'] = () => [job('old')]
    await s.getState().open('a')
    expect(s.getState().otherNode).toBeNull()
  })

  it('keeps announcing an unread passage of another device through a reconnect', async () => {
    const s = await store()
    h.answers['adventure:get'] = () => adventure()
    h.answers['adventure:jobs'] = () => [job('theirs', { resultNodeId: 'side' })]
    await s.getState().open('a')
    expect(s.getState().otherNode).toBe('side')
    await s.getState().refresh()
    expect(s.getState().otherNode).toBe('side')
  })

  it('gives a typed action back when its job fails or is stopped without a passage', async () => {
    const s = await store()
    h.answers['adventure:get'] = () => adventure()
    h.answers['adventure:jobs'] = () => []
    await s.getState().open('a')
    for (const [id, status] of [['f1', 'error'], ['f2', 'stopped']] as const) {
      h.answers['adventure:play'] = () => job(id, { status: 'preparing', resultNodeId: null })
      await s.getState().play({ adventureId: 'a', parentId: 'two', input: { kind: 'action', text: 'Open the old door' } })
      expect(s.getState().failedAction).toBeNull()
      s.getState().job(job(id, { status, resultNodeId: null, error: 'No model is loaded.' }))
      expect(s.getState().failedAction).toBe('Open the old door')
      s.setState({ failedAction: null })
    }
    h.answers['adventure:play'] = () => job('kept', { status: 'preparing', resultNodeId: null })
    await s.getState().play({ adventureId: 'a', parentId: 'two', input: { kind: 'action', text: 'Open the old door' } })
    s.getState().job(job('kept', { status: 'stopped', resultNodeId: 'three' }))
    expect(s.getState().failedAction).toBeNull()
  })

  it('goes to an opened adventure only while the list is still on screen', async () => {
    const s = await store()
    const { useUi } = await import('../src/stores/ui')
    const { openFromList } = await import('../src/pages/Adventures')
    h.answers['adventure:jobs'] = () => []
    useUi.setState({ view: 'adventures' })
    const late = openFromList('a')
    useUi.getState().go('workspace')
    call('adventure:get').resolve(adventure())
    await late
    expect(useUi.getState().view).toBe('workspace')
    expect(s.getState().adventure).toBeNull()

    useUi.getState().go('adventures')
    const inTime = openFromList('a')
    call('adventure:get').resolve(adventure())
    await inTime
    expect(useUi.getState().view).toBe('adventure-play')
    expect(s.getState().adventure?.id).toBe('a')
  })

  it('keeps a new adventure when an earlier one opens late', async () => {
    const s = await store()
    const { openFromList, showCreated } = await import('../src/pages/Adventures')
    h.answers['adventure:jobs'] = () => []
    const late = openFromList('a')
    showCreated(adventure('new'))
    call('adventure:get').resolve(adventure())
    await late
    expect(s.getState().adventure?.id).toBe('new')
  })

  it('keeps a stat as it was when its value was not edited', async () => {
    const { statValueOf } = await import('../src/components/adventure/editHelpers')
    const row = (value: string, original?: StatRow['original']): StatRow => ({ key: 'k', name: 'Room', value, original })
    expect(statValueOf(row('007', '007'))).toBe('007')
    expect(statValueOf(row('1.50', '1.50'))).toBe('1.50')
    expect(statValueOf(row('7', 7))).toBe(7)
    expect(statValueOf(row('8', '007'))).toBe(8)
    expect(statValueOf(row('007'))).toBe(7)
  })
})

describe('the phone’s storage failing to read once around a replace', () => {
  const FOLDER = 'C:\\Novels\\Ferry'
  const OTHER = 'pc\nC:\\Other'
  const other = { id: 'x', computerId: 'pc', folder: 'C:\\Other', query: 'a', replacement: 'b', startedAt: 1, status: 'done', seq: 1, entries: [{ n: 1, sceneId: 's', path: 'manuscript/z.md', chapterTitle: '', sceneTitle: 'Z', hashBefore: 'h', hashAfter: 'i', state: 'written' }] }

  /** Opens a project with one scene and makes the preview that turns its cat into a dog. */
  async function previewed() {
    let text = 'The cat sat.\n'
    h.answers['novel:readFile'] = (_folder, path) => ({ path, text, hash: `h:${text}`, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    h.answers['novel:saveFile'] = (req) => {
      text = (req as { text: string }).text
      return { ok: true, hash: `h:${text}` }
    }
    const { useProject } = await import('../src/stores/project')
    const { useSearch, MESSAGES } = await import('../src/stores/search')
    const scene = { id: 's1', title: 'Dock', file: 'a.md', beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null }
    const outline = { format: 1, chapters: [{ id: 'c1', title: 'Arrival', act: '', summary: '', summaryOf: '', scenes: [scene] }] }
    useProject.setState({ state: { folder: FOLDER, outline } as unknown as NovelProjectState })
    await settle()
    const s = useSearch.getState()
    s.setQuery('cat')
    s.setReplacement('dog')
    await s.buildPreview()
    return { s: useSearch, MESSAGES, disk: () => text }
  }

  it('leaves a scene to be undone when its earlier text could not be read', async () => {
    const { s, MESSAGES, disk } = await previewed()
    await s.getState().replace()
    expect(disk()).toBe('The dog sat.\n')
    h.readFails = (key) => key.startsWith('searchReplace.')
    await s.getState().undo()
    expect(s.getState().outcomes?.list.map((o) => [o.status, o.reason])).toEqual([['notUndone', MESSAGES.unreadText]])
    h.readFails = () => false
    await s.getState().undo()
    expect(disk()).toBe('The cat sat.\n')
  })

  it('replaces nothing while the undo records can’t be read, and then keeps those of other projects', async () => {
    h.prefs.searchReplace = JSON.stringify({ [OTHER]: other })
    h.readFails = (key) => key === 'searchReplace'
    const { s, MESSAGES, disk } = await previewed()
    await s.getState().replace()
    expect(disk()).toBe('The cat sat.\n')
    expect(s.getState()).toMatchObject({ error: MESSAGES.recordsUnread, run: null })
    expect(s.getState().preview).not.toBeNull()
    h.readFails = () => false
    await s.getState().replace()
    await settle()
    expect(disk()).toBe('The dog sat.\n')
    expect(Object.keys(JSON.parse(h.prefs.searchReplace))).toEqual([OTHER, `pc\n${FOLDER}`])
  })
})
