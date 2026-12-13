import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { WritingJob } from '../src/shared/phone'
import type { Turn } from '../src/stores/interview'

vi.mock('../src/lib/native', () => ({
  loadPref: async (_key: string, fallback: unknown) => fallback,
  savePref: async () => undefined
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const calls: Call[] = []
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => calls.push({ channel, args, resolve, reject })),
    on: () => () => undefined
  }
}))

const { useInterview, chatKey } = await import('../src/stores/interview')
const { useJobs } = await import('../src/stores/jobs')

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const KEY = chatKey('F', 'mara')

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

beforeEach(async () => {
  calls.length = 0
  useInterview.setState({ chats: {}, waiting: {} })
  useJobs.setState({ jobs: {}, memos: {}, receivedAt: {}, removedAt: {} })
  await useInterview.getState().init()
})

describe('the interview wait marker', () => {
  it('is set before the request goes out and cleared when the job could not start', async () => {
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    expect(useInterview.getState().waiting[KEY]).toBe('pending')
    calls.find((c) => c.channel === 'writing:run')!.reject(new Error('Another job is running.'))
    expect(await asked).toBe(false)
    expect(useInterview.getState().waiting[KEY]).toBeUndefined()
  })

  it('points at the job once it started', async () => {
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    calls.find((c) => c.channel === 'writing:run')!.resolve(job('j1'))
    expect(await asked).toBe(true)
    expect(useInterview.getState().waiting[KEY]).toBe('j1')
  })

  it('is dropped when its job is gone (cleared jobs, a listing without it)', async () => {
    useInterview.setState({ waiting: { [KEY]: 'gone' } })
    useJobs.setState({ jobs: { other: job('other') } })
    expect(useInterview.getState().waiting[KEY]).toBeUndefined()
  })

  it('is dropped when the conversation is cleared', () => {
    useInterview.setState({ chats: { [KEY]: [{ role: 'user', text: 'Hi' }] }, waiting: { [KEY]: 'pending' } })
    useInterview.getState().clear('F', 'mara')
    expect(useInterview.getState().waiting[KEY]).toBeUndefined()
    expect(useInterview.getState().chats[KEY]).toBeUndefined()
  })
})

describe('chat limit', () => {
  it('keeps at most MAX_CHATS chats, dropping the one used longest ago', async () => {
    const { withChat, MAX_CHATS } = await import('../src/stores/interview')
    let chats: Record<string, Turn[]> = {}
    for (let i = 0; i < MAX_CHATS; i++) chats = withChat(chats, `c${i}`, [{ role: 'user', text: 'q' }])
    chats = withChat(chats, 'c0', [{ role: 'user', text: 'again' }])
    chats = withChat(chats, 'new', [{ role: 'user', text: 'q' }])
    const keys = Object.keys(chats)
    expect(keys).toHaveLength(MAX_CHATS)
    expect(keys).not.toContain('c1')
    expect(keys).toContain('c0')
    expect(keys[keys.length - 1]).toBe('new')
  })

  it('does not drop a chat that is still waiting for an answer', async () => {
    const { withChat, MAX_CHATS } = await import('../src/stores/interview')
    let chats: Record<string, Turn[]> = {}
    for (let i = 0; i < MAX_CHATS; i++) chats = withChat(chats, `c${i}`, [{ role: 'user', text: 'q' }])
    chats = withChat(chats, 'new', [{ role: 'user', text: 'q' }], { c0: 'job-1' })
    expect(Object.keys(chats)).toContain('c0')
    expect(Object.keys(chats)).not.toContain('c1')
    expect(Object.keys(chats)).toHaveLength(MAX_CHATS)
  })
})

describe('chat limit when asking', () => {
  const full = (): Record<string, Turn[]> => Object.fromEntries(Array.from({ length: 50 }, (_, i) => [`c${i}`, [{ role: 'user' as const, text: 'q' }]]))

  it('drops no other chat when the question could not start', async () => {
    useInterview.setState({ chats: full() })
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    calls.find((c) => c.channel === 'writing:run')!.reject(new Error('Another job is running.'))
    expect(await asked).toBe(false)
    expect(Object.keys(useInterview.getState().chats)).toHaveLength(50)
    expect(useInterview.getState().chats.c0).toBeDefined()
    expect(useInterview.getState().chats[KEY]).toBeUndefined()
  })

  it('drops the chat used longest ago once the question started', async () => {
    useInterview.setState({ chats: full() })
    const asked = useInterview.getState().ask('F', null, 'mara', 'Where were you?')
    await flush()
    calls.find((c) => c.channel === 'writing:run')!.resolve(job('j1'))
    expect(await asked).toBe(true)
    const keys = Object.keys(useInterview.getState().chats)
    expect(keys).toHaveLength(50)
    expect(keys).not.toContain('c0')
    expect(keys[keys.length - 1]).toBe(KEY)
  })
})
