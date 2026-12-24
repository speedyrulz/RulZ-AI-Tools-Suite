import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { BatchRun, PendingPrompt, QueueState, TaskRecord } from '../src/shared/types'
import type { Computer } from '../src/lib/computers'

// Reminders and queue alerts through the real stores and connections, with fake time. The phone (its notifications, as
// WaitingNotification.java and Android keep them) and the computers at the other end of the sockets are stand-ins.

type Notice = { title: string; promptId?: string; buttons: boolean; sending?: boolean }

const phone = vi.hoisted(() => ({
  active: [] as ((e: { isActive: boolean }) => void)[],
  press: null as ((p: object) => void) | null,
  prefs: {} as Record<string, string>,
  /** Android's list of notifications, by id. */
  shown: new Map<number, unknown>(),
  /** Every time the phone sounded: a new notification, or a reminder. */
  sounds: [] as string[],
  allowed: true
}))
const shown = phone.shown as Map<number, Notice>

vi.stubGlobal('document', { addEventListener() {} })
vi.mock('sonner', () => ({ toast: { error() {}, success() {} } }))
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (name: string, f: never) => {
      if (name === 'appStateChange') phone.active.push(f)
      return { remove() {} }
    },
    getState: async () => ({ isActive: true })
  }
}))
vi.mock('@capacitor/browser', () => ({ Browser: {} }))
vi.mock('@capacitor/preferences', () => ({
  Preferences: { get: async ({ key }: { key: string }) => ({ value: phone.prefs[key] ?? null }), set: async ({ key, value }: { key: string; value: string }) => void (phone.prefs[key] = value) }
}))
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  SystemBars: {},
  SystemBarsStyle: {},
  registerPlugin: () => ({
    addListener: async (_: string, f: (p: object) => void) => {
      phone.press = f
      return { remove() {} }
    },
    start: async () => undefined,
    stop: async () => undefined,
    update: async () => ({}),
    setBusy: async () => undefined,
    notify: async (n: { id: number; title: string; promptId?: string; buttons?: object }) => {
      if (!phone.allowed) throw new Error('off')
      phone.shown.set(n.id, { title: n.title, promptId: n.promptId, buttons: !!n.buttons })
      phone.sounds.push(n.title)
    },
    remind: async ({ id, promptId }: { id: number; promptId: string }) => {
      const s = phone.shown.get(id) as Notice | undefined
      if (!s || s.promptId !== promptId) return { sounded: false, sending: false }
      if (s.sending) return { sounded: false, sending: true }
      phone.sounds.push(`again ${id}`)
      return { sounded: true, sending: false }
    },
    cancel: async ({ id, force }: { id: number; force?: boolean }) => {
      if (force || !(phone.shown.get(id) as Notice | undefined)?.sending) phone.shown.delete(id)
    },
    actionDone: async ({ ok }: { ok: boolean }) => {
      for (const [id, s] of phone.shown as Map<number, Notice>) {
        if (!s.sending) continue
        if (ok) phone.shown.delete(id)
        else Object.assign(s, { sending: false, title: 'Couldn’t answer from here' })
      }
    },
    notificationStatus: async () => ({ allowed: true }),
    batteryStatus: async () => ({ unrestricted: true })
  })
}))
vi.mock('@capacitor/local-notifications', () => ({ LocalNotifications: { checkPermissions: async () => ({ display: 'granted' }), requestPermissions: async () => ({ display: 'granted' }) } }))

// ---------- The computers ----------

interface Pc {
  reachable: boolean
  /** Takes messages in but never answers: a connection that is dead without knowing it. */
  dead: boolean
  prompt: PendingPrompt | null
  tasks: TaskRecord[]
  queue: QueueState
  runs: BatchRun[]
  activeId: string | null
  /** Refuses answers. */
  refuses: boolean
}
let pcs: Record<string, Pc>

class Socket {
  static all: Socket[] = []
  readyState = 1
  onopen: ((e: unknown) => void) | null = null
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: ((e: unknown) => void) | null = null
  onerror: ((e: unknown) => void) | null = null
  readonly host: string
  constructor(readonly url: string) {
    this.host = Object.keys(pcs).find((h) => url.includes(h))!
    Socket.all.push(this)
    setTimeout(() => (this.pc.reachable ? this.onopen?.({}) : this.onclose?.({})), 0)
  }
  get pc(): Pc {
    return pcs[this.host]
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({})
  }
  reply(m: object): void {
    if (!this.pc.dead) this.onmessage?.({ data: JSON.stringify(m) })
  }
  send(data: string): void {
    const m = JSON.parse(data) as { t: string; id: string; channel: string }
    if (m.t === 'hello') return this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.37.3', name: 'pc' })
    const pc = this.pc
    const values: Record<string, unknown> = {
      'projects:current': { project: { path: 'C:\\p', name: 'shop', lastOpened: 0 }, timeline: [], tasks: pc.tasks, running: pc.tasks.some((t) => t.outcome === 'running'), prompt: pc.prompt, runCommand: null, memory: '', context: null },
      'queue:state': pc.queue,
      'batch:state': { runs: pc.runs, activeId: pc.activeId, stopping: null }
    }
    const ok = !(m.channel === 'task:answer' && pc.refuses)
    if (m.channel === 'task:answer' && ok) pc.prompt = null
    queueMicrotask(() => this.reply({ t: 'result', id: m.id, ok, ...(ok ? { value: values[m.channel] ?? null } : { error: 'No.' }) }))
  }
}
vi.stubGlobal('WebSocket', Socket)

const A = '100.0.0.1'
const B = '100.0.0.2'
const pc = (id: string, host: string, slot: number): Computer => ({ id, name: `pc-${id}`, host, port: 7420, token: `t-${id}`, slot })
const question = (id: string): PendingPrompt => ({ id, kind: 'question', question: 'Which colour?' })
const event = (host: string, channel: string, payload: unknown): void => {
  for (const s of Socket.all) if (s.host === host && s.readyState === 1) s.reply({ t: 'event', channel, payload })
}
const ask = async (host: string, prompt: PendingPrompt | null): Promise<void> => {
  pcs[host].prompt = prompt
  event(host, 'agent:event', { type: 'prompt', projectPath: 'C:\\p', prompt })
  await pass(0)
}
/** Every request has its own id, as on the computer: a queue started afresh holds new ones. */
let queueRound = 0
const setQueue = async (host: string, state: QueueState['state'], done: number, pausedWhy?: string): Promise<void> => {
  if (state === 'running' && done === 0) queueRound++
  pcs[host].queue = { projectPath: 'C:\\p', state, items: [0, 1].map((i) => ({ id: `r${queueRound}-${i}`, text: 'x', status: i < done ? 'done' : 'waiting' })), ...(pausedWhy ? { pausedWhy } : {}) }
  event(host, 'queue:changed', pcs[host].queue)
  await pass(0)
}
const drop = (host: string): void => {
  pcs[host].reachable = false
  for (const s of Socket.all) if (s.host === host && s.readyState === 1) s.close()
}
const MIN = 60_000
const pass = (min: number): Promise<unknown> => vi.advanceTimersByTimeAsync(min * MIN)
const open = async (isActive: boolean): Promise<void> => {
  for (const f of phone.active) f({ isActive })
  await pass(0)
}
const agains = (): string[] => phone.sounds.filter((s) => s.startsWith('again'))

/** Starts the stores with computer a on screen and b watched, as App does; the app is open. */
async function boot(computers = [pc('a', A, 0), pc('b', B, 1)]) {
  vi.resetModules()
  const { link } = await import('../src/lib/remote')
  const { useLink } = await import('../src/stores/link')
  const { useWorkspace } = await import('../src/stores/workspace')
  const { setAppActive } = await import('../src/stores/watchers')
  const { useAlerts } = await import('../src/stores/alerts')
  const { onActiveChange } = await import('../src/lib/native')
  phone.prefs = { ...phone.prefs, computers: JSON.stringify(computers), currentComputer: '"a"', deviceName: '"Pixel"', alertsAsked: 'true' }
  link.onState((s) => {
    if (s.kind === 'connected') void useWorkspace.getState().resync()
  })
  onActiveChange(setAppActive)
  void useLink.getState().load()
  void useAlerts.getState().init()
  await vi.advanceTimersByTimeAsync(50)
  return { alerts: useAlerts, links: useLink, link }
}

beforeEach(() => {
  vi.useFakeTimers()
  const fresh = (): Pc => ({ reachable: true, dead: false, prompt: null, tasks: [{ id: 'T', title: 'Make it', startedAt: 0, outcome: 'running', steps: [], files: [] }], queue: { projectPath: 'C:\\p', state: 'idle', items: [] }, runs: [], activeId: null, refuses: false })
  pcs = { [A]: fresh(), [B]: fresh() }
  Socket.all = []
  shown.clear()
  Object.assign(phone, { active: [], press: null, prefs: {}, sounds: [], allowed: true })
})
afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
})

describe('remind me again', () => {
  it('is on for everyone who had saved settings without it', async () => {
    phone.prefs = { alerts: '{"finished":true,"waiting":true,"background":true}' }
    const { alerts } = await boot()
    expect(alerts.getState().prefs.remind).toBe(true)
  })

  it('left for 20 minutes and longer: two reminders, then quiet; on screen (app closed) and watched alike', async () => {
    await boot()
    await open(false)
    await ask(A, question('q1'))
    await ask(B, question('q2'))
    expect(phone.sounds).toHaveLength(2)
    await pass(4.9)
    expect(agains()).toEqual([])
    await pass(0.2)
    expect(agains().sort()).toEqual(['again 1', 'again 1001'])
    await pass(10)
    expect(agains()).toHaveLength(4)
    await pass(120)
    expect(agains()).toHaveLength(4)
  })

  it('works without buttons too', async () => {
    phone.prefs = { alerts: '{"background":false}' }
    await boot()
    await ask(B, question('q1'))
    expect(shown.get(1001)).toMatchObject({ promptId: 'q1', buttons: false })
    await pass(5.1)
    expect(agains()).toEqual(['again 1001'])
  })

  it('stops once it is answered on the computer, and the next prompt starts its own count', async () => {
    await boot()
    await ask(B, question('q1'))
    await pass(5.1)
    await ask(B, null)
    await ask(B, question('q2'))
    await pass(4.8)
    expect(agains()).toHaveLength(1)
    await pass(60)
    expect(agains()).toHaveLength(3)
  })

  it('never brings back one that was swiped away', async () => {
    await boot()
    await ask(B, question('q1'))
    shown.delete(1001)
    await pass(60)
    expect(agains()).toEqual([])
    expect(shown.has(1001)).toBe(false)
  })

  it('the app open past 15 minutes, then left: one reminder, not two', async () => {
    await boot()
    await open(false)
    await ask(A, question('q1'))
    await open(true)
    await pass(17)
    expect(agains()).toEqual([])
    await open(false)
    expect(agains()).toEqual(['again 1'])
    await pass(60)
    expect(agains()).toHaveLength(1)
  })

  it('not as another computer is chosen in the app: the question was just on screen', async () => {
    const { links } = await boot()
    await open(false)
    await ask(A, question('q1'))
    await open(true)
    await pass(6)
    links.getState().select('b')
    await pass(4.8)
    expect(agains()).toEqual([])
    await pass(0.4)
    expect(agains()).toEqual(['again 1'])
  })

  it('the app open past 5 minutes, then left: one now, the other 10 minutes later', async () => {
    await boot()
    await open(false)
    await ask(A, question('q1'))
    await open(true)
    await pass(14)
    await open(false)
    expect(agains()).toHaveLength(1)
    await pass(9.8)
    expect(agains()).toHaveLength(1)
    await pass(0.4)
    expect(agains()).toHaveLength(2)
  })

  it('away from the computer it waits until it knows, and stays quiet when it was answered meanwhile', async () => {
    for (const answered of [true, false]) {
      phone.sounds = []
      await boot()
      await open(false)
      await ask(B, question('q1'))
      drop(B)
      await pass(30)
      expect(agains()).toEqual([])
      if (answered) pcs[B].prompt = null
      pcs[B].reachable = true
      await pass(3)
      expect(agains()).toHaveLength(answered ? 0 : 1)
      await pass(60)
      expect(agains()).toHaveLength(answered ? 0 : 1)
      vi.clearAllTimers()
      Socket.all = []
      phone.active = []
      shown.clear()
    }
  })

  it('a connection that is dead without knowing it counts as away', async () => {
    await boot()
    await open(false)
    await ask(B, question('q1'))
    await pass(4.99)
    // Answered on the computer, but nothing reaches the phone any more.
    pcs[B].dead = true
    pcs[B].prompt = null
    await pass(0.1)
    expect(agains()).toEqual([])
    pcs[B].dead = false
    await pass(60)
    expect(agains()).toEqual([])
  })

  it('waits for a button press being sent: none after it went through, and on as before when it did not', async () => {
    const press = { token: 'k', computerId: 'b', projectPath: 'C:\\p', promptId: 'q1', kind: 'question', decision: 'reply', text: 'Red' }
    await boot()
    await open(false)
    await ask(B, question('q1'))
    pcs[B].refuses = true
    shown.get(1001)!.sending = true
    phone.press!(press)
    await pass(0)
    expect(shown.get(1001)).toMatchObject({ title: 'Couldn’t answer from here', sending: false })
    await pass(5.1)
    expect(agains()).toEqual(['again 1001'])
    pcs[B].refuses = false
    shown.get(1001)!.sending = true
    phone.press!(press)
    await pass(60)
    expect(agains()).toEqual(['again 1001'])
    expect(shown.has(1001)).toBe(false)
  })

  it('turned off: nothing at once; on again: no burst for the old one', async () => {
    const { alerts } = await boot()
    await ask(B, question('q1'))
    await pass(1)
    for (const patch of [{ remind: false }, { waiting: false }]) {
      await alerts.getState().setPrefs(patch)
      await pass(20)
      await alerts.getState().setPrefs({ remind: true, waiting: true })
      await pass(20)
      expect(agains()).toEqual([])
    }
    await ask(B, question('q2'))
    await pass(5.1)
    expect(agains()).toHaveLength(1)
  })

  it('a question that could not be posted has no reminders, and a forgotten computer none any more', async () => {
    const { links } = await boot()
    phone.allowed = false
    await ask(A, null)
    await ask(B, question('q1'))
    phone.allowed = true
    await pass(20)
    expect(phone.sounds).toEqual([])
    await ask(B, question('q2'))
    void links.getState().remove('b')
    await pass(30)
    expect(agains()).toEqual([])
    expect(shown.has(1001)).toBe(false)
  })
})

describe('queue and batch alerts', () => {
  const queueAlerts = (): string[] => phone.sounds.filter((s) => s.startsWith('Queue') || s.startsWith('Practice'))

  it('tells when the queue finished or failed, not when the owner paused it, nor with the app open on it', async () => {
    await boot()
    await setQueue(A, 'running', 0)
    await setQueue(A, 'idle', 2)
    expect(queueAlerts()).toEqual([])
    await open(false)
    expect(queueAlerts()).toEqual([])
    await setQueue(A, 'running', 0)
    await setQueue(A, 'paused', 1, 'The task failed: no.')
    await setQueue(A, 'running', 1)
    await setQueue(A, 'paused', 1, 'You paused it.')
    await setQueue(A, 'running', 1)
    await setQueue(A, 'idle', 2)
    expect(queueAlerts()).toEqual(['Queue paused · p on pc-a', 'Queue finished · p on pc-a'])
  })

  it('flight mode while a queue finishes, then back on: one alert, on screen and watched', async () => {
    for (const host of [A, B]) await setQueue(host, 'running', 0)
    await boot()
    await open(false)
    drop(A)
    drop(B)
    await setQueue(A, 'idle', 2)
    await setQueue(B, 'idle', 2)
    pcs[A].reachable = pcs[B].reachable = true
    await pass(5)
    expect(queueAlerts().sort()).toEqual(['Queue finished · p on pc-a', 'Queue finished · p on pc-b'])
    drop(A)
    pcs[A].reachable = true
    await pass(5)
    expect(queueAlerts()).toHaveLength(2)
  })

  it('a queue seen on screen that ends after another computer was chosen is told once', async () => {
    const { links } = await boot()
    await setQueue(A, 'running', 0)
    links.getState().select('b')
    await pass(0.1)
    await setQueue(A, 'idle', 2)
    expect(queueAlerts()).toEqual(['Queue finished · p on pc-a'])
    links.getState().select('a')
    await pass(0.1)
    await open(false)
    await pass(1)
    expect(queueAlerts()).toHaveLength(1)
  })

  it('a batch on the computer on screen: one alert, none for its tasks', async () => {
    await boot()
    await open(false)
    const task: TaskRecord = { id: 'P1', title: 'Practice', startedAt: 1100, outcome: 'running', steps: [], files: [], re: { kind: 'practice', target: '', goal: '', record: false, practice: { taskId: 'x', family: 'f', tier: 't' } } }
    const run: BatchRun = {
      id: 'R', label: 'base', createdAt: 1000, status: 'running', projectPath: 'C:\\p', modelName: 'm', kitDir: '', record: false,
      options: { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 0, skills: false }, items: [{ taskId: 'x', family: 'f', tier: 't', attempt: 1, status: 'running' }]
    }
    event(A, 'batch:changed', { runs: [run], activeId: 'R', stopping: null })
    event(A, 'agent:event', { type: 'task-start', projectPath: 'C:\\p', task, item: { id: 'u', kind: 'user', text: 'x', taskId: 'P1' } })
    event(A, 'agent:event', { type: 'task-end', projectPath: 'C:\\p', task: { ...task, outcome: 'done' }, runCommand: null })
    const done = { ...run, status: 'done', finishedAt: 2000, items: [{ ...run.items[0], status: 'solved', taskRecordId: 'P1' }] }
    event(A, 'batch:changed', { runs: [done], activeId: null, stopping: null })
    await pass(1)
    expect(phone.sounds).toEqual(['Practice batch finished · p on pc-a'])
  })
})
