import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ProjectState, QueueState } from '../src/shared/types'
import { UnconfirmedError } from '../src/lib/remote'
import { checkStop, Replier, REPLY_CONFIRM_MS, REPLY_CONNECT_MS, REPLY_SEND_BY_MS, startedIn, STOP_CONFIRM_MS, STOP_END_MS, STOP_NOTICE_MS, Stopper, type ReplyPress, type ReplyResult, type StopPress, type TaskTarget } from '../src/lib/taskPress'

const P = 'C:\\p'
const target = (over: Partial<TaskTarget> = {}): TaskTarget => ({
  connected: true, connecting: false, computerName: 'pc-b', on: ' on pc-b', version: '0.37.3', projectPath: P, running: false, task: null, newestTask: 'T', batchTask: false, batch: false, queueRunning: false, ...over
})
const running = (id = 'T', over: Partial<TaskTarget> = {}): TaskTarget => target({ running: true, task: { id, title: 'Make it' }, newestTask: id, ...over })

beforeEach(() => vi.useFakeTimers({ now: 1_000_000 }))
afterEach(() => vi.useRealTimers())
const pass = (ms: number): Promise<unknown> => vi.advanceTimersByTimeAsync(ms)

// ---------- Stop ----------

describe('Stop on the ongoing notification', () => {
  let now: TaskTarget | null
  let sent: string[]
  let answer: () => Promise<unknown>
  let stopper: Stopper
  const press = (over: Partial<StopPress> = {}): Promise<void> => stopper.press({ token: 'k', computerId: 'b', projectPath: P, taskId: 'T', at: Date.now(), ...over })
  const says = (): string | undefined => {
    const n = stopper.notice()
    return n ? `${n.title} | ${n.text}` : undefined
  }
  beforeEach(() => {
    now = running()
    sent = []
    answer = async () => null
    const link = { check: async () => undefined, invoke: (channel: string, path: string) => (sent.push(`${channel} ${path}`), answer()) }
    stopper = new Stopper({ target: () => now, link: () => link as never, changed: () => undefined })
  })

  it('checks computer, project, connection and that very task right before sending', async () => {
    const p: StopPress = { token: 'k', computerId: 'b', projectPath: 'c:\\P', taskId: 'T', at: 0 }
    expect(checkStop(p, running())).toBeNull()
    // Also while it waits for an answer: the prompt doesn't matter here.
    expect(checkStop(p, null)).toMatch(/isn’t saved/)
    expect(checkStop(p, running('T', { connected: false }))).toBe('Not connected to pc-b.')
    expect(checkStop(p, running('T', { projectPath: 'C:\\other' }))).toMatch(/Another project/)
    expect(checkStop(p, running('U'))).toMatch(/already ended/)
    expect(checkStop(p, target())).toMatch(/already ended/)
    expect(checkStop(p, running('T', { batchTask: true }))).toMatch(/practice batch/)
    for (const t of [null, running('T', { connected: false }), running('U'), target(), running('T', { batchTask: true })]) {
      now = t
      await press()
      expect(sent).toEqual([])
      expect(stopper.notice()?.title).toMatch(/^Couldn’t stop/)
      await pass(STOP_NOTICE_MS)
      expect(stopper.notice()).toBeNull()
    }
  })

  it('says "Stopping…" until the state shows that it ended', async () => {
    await press()
    expect(sent).toEqual([`task:stop ${P}`])
    expect(says()).toBe('Stopping “Make it”… | Your computer is ending the task.')
    await pass(2000)
    expect(says()).toMatch(/^Stopping/)
    now = target()
    expect(stopper.notice()).toBeNull()
    // A new task right after is none of its business.
    now = running('U')
    expect(stopper.notice()).toBeNull()
    expect(sent).toHaveLength(1)
  })

  it('a second press while one is on its way sends nothing, for whichever task', async () => {
    answer = () => new Promise(() => undefined)
    void press()
    void press({ token: 'l' })
    void press({ token: 'm', taskId: 'U', computerId: 'a' })
    expect(sent).toHaveLength(1)
    // Given up on: then it may be tried again.
    await pass(STOP_CONFIRM_MS + STOP_NOTICE_MS)
    void press({ token: 'n' })
    expect(sent).toHaveLength(2)
  })

  it('is never stuck: no answer, and an answer without an end', async () => {
    answer = () => new Promise(() => undefined)
    void press()
    expect(says()).toBe('Stopping “Make it”… | Telling your computer.')
    await pass(STOP_CONFIRM_MS)
    expect(says()).toBe('Stop sent, not confirmed | No answer from your computer yet. Open the app to check.')
    await pass(STOP_NOTICE_MS)
    expect(says()).toBeUndefined()

    answer = async () => null
    await press({ token: 'l' })
    await pass(STOP_END_MS - 1)
    expect(says()).toMatch(/^Stopping/)
    await pass(1)
    expect(says()).toMatch(/hasn’t ended yet/)
    await pass(STOP_NOTICE_MS)
    expect(says()).toBeUndefined()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('says why it failed, and that it isn’t confirmed when the connection dropped', async () => {
    answer = async () => { throw new Error('A coding practice run is going. Stop it in Coding practice.') }
    await press()
    expect(says()).toBe('Couldn’t stop “Make it” | A coding practice run is going. Stop it in Coding practice.')
    await pass(STOP_NOTICE_MS - 1)
    expect(says()).toBeDefined()
    await pass(1)
    expect(says()).toBeUndefined()
    answer = async () => { now = running('T', { connected: false }); throw new UnconfirmedError('Lost the connection.') }
    await press({ token: 'l' })
    expect(says()).toBe('Stop sent, not confirmed | The connection dropped before your computer confirmed it. Open the app to check.')
    // Connected again, and it is gone: that settles it.
    now = target()
    expect(says()).toBeUndefined()
  })

  it('a press Android gave up on already is not sent', async () => {
    await press({ at: Date.now() - STOP_CONFIRM_MS })
    expect(sent).toEqual([])
    expect(says()).toMatch(/too late, so nothing was sent/)
    await pass(STOP_NOTICE_MS)
    expect(stopper.notice()).toBeNull()
  })
})

// ---------- Reply ----------

describe('Reply on a finished notification', () => {
  let now: TaskTarget | null
  let log: string[]
  let reports: ReplyResult[]
  let replier: Replier
  let answers: Record<string, () => Promise<unknown>>
  let check: () => Promise<unknown>
  const queue = (state: QueueState['state'], items: [string, string][] = [], over: Partial<QueueState> = {}): QueueState => ({ projectPath: P, state, items: items.map(([id, text]) => ({ id, text, status: 'waiting' })), ...over })
  const press = (over: Partial<ReplyPress> = {}): Promise<void> => replier.press({ token: 'k', computerId: 'b', projectPath: P, taskId: 'T', text: '  Make it blue ', at: Date.now(), ...over })
  const sends = (): string[] => log.filter((l) => /^(task:start|queue:add)/.test(l))
  const project = (tasks: string[], said: [string, string][]): ProjectState => ({
    project: { path: P, name: 'p', lastOpened: 0 }, tasks: tasks.map((id) => ({ id, title: id, startedAt: 0, outcome: 'done', steps: [], files: [] })),
    timeline: said.map(([taskId, text], i) => ({ id: `${i}`, kind: 'user', text, taskId })), running: false, prompt: null, runCommand: null, memory: '', context: null, notes: []
  })
  beforeEach(() => {
    now = target()
    log = []
    reports = []
    answers = { 'task:start': async () => null, 'queue:state': async () => queue('idle'), 'queue:add': async () => queue('idle', [['1', 'Make it blue']]), 'projects:current': async () => project(['T'], []) }
    check = async () => undefined
    const link = { check: () => (log.push('check'), check()), invoke: (channel: string, ...args: unknown[]) => (log.push([channel, ...args].join(' ')), answers[channel]()) }
    replier = new Replier({
      target: () => now,
      link: () => link as never,
      ready: async (_, ms) => {
        const until = Date.now() + ms
        while (now && !now.connected && now.connecting && Date.now() < until) await new Promise((r) => setTimeout(r, 100))
      },
      report: (_, r) => reports.push(r)
    })
  })

  it('proves the connection, then starts the task with the trimmed text, once per press', async () => {
    await press()
    await press()
    expect(log).toEqual(['check', `task:start ${P} Make it blue`])
    expect(reports).toEqual([{ ok: true, title: 'Started on pc-b', message: 'Make it blue' }])
  })

  it('reads the state only after the check: what came in meanwhile counts', async () => {
    check = async () => void (now = running('U'))
    answers['queue:state'] = answers['queue:add'] = async () => queue('running', [['1', 'x']])
    await press()
    expect(sends()).toEqual([`queue:add ${P} Make it blue`])
  })

  it('an empty text, a forgotten computer, another project or none: nothing is sent', async () => {
    const cases: [Partial<ReplyPress>, TaskTarget | null, RegExp, boolean][] = [
      [{ text: '  \n ' }, target(), /empty/, true],
      [{}, null, /isn’t saved/, false],
      [{}, target({ projectPath: 'C:\\other' }), /Another project is open on pc-b now, so nothing was started/, true],
      [{}, running('U', { projectPath: 'C:\\other' }), /Another project/, true],
      [{}, target({ projectPath: null }), /No project is open/, true]
    ]
    for (const [i, [over, t, why, retry]] of cases.entries()) {
      now = t
      await press({ token: `k${i}`, ...over })
      expect(reports.at(-1)).toMatchObject({ ok: false, retry, title: 'Not sent', message: expect.stringMatching(why) })
      expect(reports.at(-1)!.unknown).toBeUndefined()
    }
    expect(log.filter((l) => l !== 'check')).toEqual([])
  })

  it('waits for the reconnect, then goes on; not for longer than 20 seconds, and not when nothing is trying', async () => {
    now = target({ connected: false, connecting: true })
    void press()
    await pass(15_000)
    expect(reports).toEqual([])
    now = target()
    await pass(200)
    expect(sends()).toHaveLength(1)

    now = target({ connected: false, connecting: true })
    void press({ token: 'l' })
    await pass(REPLY_CONNECT_MS + 200)
    expect(reports.at(-1)).toMatchObject({ ok: false, retry: true, message: expect.stringContaining('Not connected to pc-b') })
    // Connected later: it was told that nothing was sent, so nothing is.
    now = target()
    await pass(60_000)
    now = target({ connected: false })
    await press({ token: 'm' })
    expect(reports).toHaveLength(3)
    expect(sends()).toHaveLength(1)
  })

  it('never sends after Android may have given up on it', async () => {
    check = () => new Promise(() => undefined)
    void press()
    await pass(REPLY_SEND_BY_MS)
    expect(reports).toMatchObject([{ ok: false, retry: true, message: expect.stringContaining('too long') }])
    check = async () => undefined
    await press({ token: 'l', at: Date.now() - 5 * 60_000 })
    expect(sends()).toEqual([])
  })

  it('busy: into the queue, and says truly whether it runs by itself', async () => {
    const says = async (t: TaskTarget, q: QueueState): Promise<string> => {
      now = t
      answers['queue:add'] = async () => q
      await press({ token: String(Math.random()) })
      return `${reports.at(-1)!.title}: ${reports.at(-1)!.message}`
    }
    expect(await says(running(), queue('running'))).toBe('Added to the queue on pc-b: It runs by itself.')
    expect(await says(target({ queueRunning: true }), queue('running'))).toBe('Added to the queue on pc-b: It runs by itself.')
    expect(await says(running(), queue('running', [], { pausing: true }))).toBe('Added to the queue on pc-b: Start it in the app.')
    expect(await says(running(), queue('idle'))).toBe('Added to the queue on pc-b: Start it in the app.')
    expect(await says(running(), queue('paused'))).toBe('Added to the queue on pc-b: Start it in the app.')
    expect(await says(target({ batch: true }), queue('idle'))).toBe('Added to the queue on pc-b: Start it in the app once the practice batch has ended.')
    expect(sends().every((s) => s.startsWith('queue:add'))).toBe(true)
  })

  it('busy with an older computer app: says so and sends nothing', async () => {
    now = running('U', { version: '0.28.1' })
    await press()
    expect(reports).toMatchObject([{ ok: false, retry: true, message: expect.stringMatching(/pc-b is busy.*0\.29\.0/) }])
    expect(log).toEqual(['check'])
  })

  it('shows the computer’s own limits', async () => {
    now = running()
    answers['queue:add'] = async () => { throw new Error('The queue holds at most 30 requests. Clear the finished ones or remove some first.') }
    await press()
    expect(reports).toMatchObject([{ ok: false, retry: true, message: expect.stringContaining('at most 30') }])
  })

  it('refused because something started meanwhile: a sure no, so it goes into the queue', async () => {
    for (const why of ['A task is already running. Wait for it to finish or press Stop.', 'The queue is running. Pause it first.', 'A batch run is going. Stop it first.']) {
      answers['task:start'] = async () => { throw new Error(why) }
      log = []
      await press({ token: why })
      expect(sends().map((s) => s.split(' ')[0])).toEqual(['task:start', 'queue:add'])
      expect(reports.at(-1)).toMatchObject({ ok: true })
    }
    // Any other refusal is said, not queued.
    answers['task:start'] = async () => { throw new Error('Wait for Undo to finish first.') }
    log = []
    await press({ token: 'z' })
    expect(sends()).toHaveLength(1)
    expect(reports.at(-1)).toMatchObject({ ok: false, retry: true, message: 'Wait for Undo to finish first.' })
  })

  it('the task ended while the queue was read: it starts after all', async () => {
    now = running()
    answers['queue:state'] = async () => { now = target(); return queue('idle') }
    await press()
    expect(sends()).toEqual([`task:start ${P} Make it blue`])
  })

  it('dropped while only reading the queue: nothing was sent, and that is sure', async () => {
    now = running()
    answers['queue:state'] = async () => { throw new UnconfirmedError('Lost the connection to pc-b.') }
    await press()
    expect(reports).toMatchObject([{ ok: false, retry: true }])
    expect(sends()).toEqual([])
  })

  it('dropped after sending: not sure, never again by itself, and settled by the computer’s next state', async () => {
    for (const arrived of [true, false]) {
      reports = []
      log = []
      now = target()
      answers['task:start'] = async () => { now = target({ connected: false, connecting: true }); throw new UnconfirmedError('Lost the connection to pc-b.') }
      answers['projects:current'] = async () => (arrived ? project(['S', 'T', 'U'], [['S', 'Make it blue'], ['U', 'Make it blue']]) : project(['S', 'T'], [['S', 'Make it blue']]))
      await press({ token: `k${arrived}` })
      expect(reports).toEqual([{ ok: false, unknown: true, title: 'Not sure it arrived', message: 'Open the app to check.' }])
      await pass(5 * 60_000)
      now = target()
      await pass(1000)
      expect(reports.slice(1)).toEqual(arrived ? [{ ok: true, title: 'Started on pc-b', message: 'Make it blue' }] : [])
      expect(sends()).toHaveLength(1)
    }
  })

  it('the same for one that went into the queue: only a new entry counts', async () => {
    for (const arrived of [true, false]) {
      reports = []
      now = running()
      const old: [string, string] = ['1', 'Make it blue']
      let q = queue('running', [old])
      answers['queue:state'] = async () => q
      answers['queue:add'] = async () => {
        now = running('T', { connected: false, connecting: true })
        if (arrived) q = queue('running', [old, ['2', 'Make it blue']])
        throw new UnconfirmedError('Lost the connection to pc-b.')
      }
      await press({ token: `k${arrived}` })
      expect(reports).toMatchObject([{ unknown: true }])
      now = running()
      await pass(1000)
      expect(reports.slice(1)).toMatchObject(arrived ? [{ ok: true, message: 'It runs by itself.' }] : [])
    }
    expect(sends()).toHaveLength(2)
  })

  it('a slow answer: not sure first, then what it says', async () => {
    for (const late of [async () => null, async () => { throw new Error('Wait for Undo to finish first.') }] as (() => Promise<unknown>)[]) {
      reports = []
      answers['task:start'] = () => new Promise((r) => setTimeout(r, 30_000)).then(late)
      void press({ token: String(Math.random()) })
      await pass(REPLY_CONFIRM_MS)
      expect(reports).toMatchObject([{ ok: false, unknown: true }])
      expect(reports[0].retry).toBeUndefined()
      await pass(20_000)
      expect(reports).toHaveLength(2)
    }
    expect(reports[1]).toMatchObject({ ok: false, retry: true })
    expect(sends()).toHaveLength(2)
  })

  it('finds a request only in a newer task of the same project, as a request of its own', () => {
    const s = project(['S', 'T', 'U'], [['S', 'a'], ['U', 'b']])
    expect(startedIn(s, 'c:\\P', 'T', 'b')).toBe(true)
    expect(startedIn(s, P, 'T', 'a')).toBe(false)
    expect(startedIn(s, P, null, 'a')).toBe(true)
    expect(startedIn(s, P, 'gone', 'b')).toBe(false)
    expect(startedIn(s, 'C:\\other', 'T', 'b')).toBe(false)
    expect(startedIn(null, P, 'T', 'b')).toBe(false)
    ;(s.timeline[1] as { note?: string }).note = 'queued'
    expect(startedIn(s, P, 'T', 'b')).toBe(false)
  })
})
