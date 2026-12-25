import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { BatchRun, PendingPrompt, QueueState, TaskRecord, TimelineItem } from '../src/shared/types'
import type { Computer } from '../src/lib/computers'

// Reminders, queue alerts, Stop and Reply through the real stores and connections, with fake time. The phone (its notifications, as
// WaitingNotification.java and Android keep them) and the computers at the other end of the sockets are stand-ins.

type About = { computerId: string; projectPath: string; taskId: string }
/** `reply`: it has a Reply button, about that task. `token`, `typed`: a reply on it being sent, or that didn't go. */
type Notice = { title: string; promptId?: string; buttons: boolean; sending?: boolean; reply?: About; token?: string; typed?: string; body?: string }
type Ongoing = { title: string; text: string; computerId: string; tapComputerId?: string; state: string; pressed?: string; task?: About & { startedAt: number; done: number; total: number; canStop: boolean } }

const phone = vi.hoisted(() => ({
  active: [] as ((e: { isActive: boolean }) => void)[],
  press: null as ((p: object) => void) | null,
  /** A press on Stop or Reply (TaskAction.java). */
  task: null as ((p: object) => void) | null,
  /** The ongoing notification, every time it was posted. */
  ongoing: [] as unknown[],
  busy: false,
  /** Every replyDone. */
  told: [] as object[],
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
    addListener: async (event: string, f: (p: object) => void) => {
      if (event === 'taskAction') phone.task = f
      else phone.press = f
      return { remove() {} }
    },
    start: async (o: object) => void phone.ongoing.push(o),
    stop: async () => undefined,
    update: async (o: object) => (phone.ongoing.push(o), {}),
    setBusy: async ({ busy }: { busy: boolean }) => void (phone.busy = busy),
    notify: async (n: { id: number; title: string; promptId?: string; buttons?: object; reply?: About }) => {
      if (!phone.allowed) throw new Error('off')
      phone.shown.set(n.id, { title: n.title, promptId: n.promptId, buttons: !!n.buttons, ...(n.reply ? { reply: n.reply } : {}) })
      phone.sounds.push(n.title)
    },
    // As TaskAction.done: only the notification that still shows this reply, and Reply again only after a sure no.
    replyDone: async (o: { token: string; ok: boolean; retry?: boolean; title: string; message: string }) => {
      phone.told.push(o)
      for (const n of phone.shown.values() as Iterable<Notice & { about?: About }>) {
        if (n.token !== o.token) continue
        Object.assign(n, { title: o.title, body: o.message || n.typed, reply: o.retry ? n.about : undefined })
        if (o.ok) Object.assign(n, { token: undefined, typed: undefined })
      }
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
  project: string
  timeline: TimelineItem[]
  /** What it was asked to do, in order. */
  asked: string[]
  /** Takes this one request in, but the connection drops before its answer. */
  dropsAt: string | null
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
  /** This connection alone is dead without knowing it (the phone slept). */
  dead = false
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
    if (!this.pc.dead && !this.dead) this.onmessage?.({ data: JSON.stringify(m) })
  }
  send(data: string): void {
    if (this.dead) return
    const m = JSON.parse(data) as { t: string; id: string; channel: string; args: string[] }
    if (m.t === 'hello') return this.reply({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '0.37.3', name: 'pc' })
    const pc = this.pc
    const values: Record<string, unknown> = {
      'projects:current': { project: { path: pc.project, name: 'shop', lastOpened: 0 }, timeline: pc.timeline, tasks: pc.tasks, running: pc.tasks.some((t) => t.outcome === 'running'), prompt: pc.prompt, runCommand: null, memory: '', context: null },
      'queue:state': pc.queue,
      'batch:state': { runs: pc.runs, activeId: pc.activeId, stopping: null }
    }
    let ok = !(m.channel === 'task:answer' && pc.refuses)
    let error = 'No.'
    if (m.channel === 'task:answer' && ok) pc.prompt = null
    if (/^(task|queue:add)/.test(m.channel)) pc.asked.push([m.channel, ...m.args.slice(1).map((a) => (typeof a === 'string' ? a : '…'))].join(' '))
    const going = pc.tasks.find((t) => t.outcome === 'running')
    if (m.channel === 'task:start' && going) [ok, error] = [false, 'A task is already running. Wait for it to finish or press Stop.']
    else if (m.channel === 'task:start') begin(this.host, `N${pc.tasks.length}`, m.args[1])
    if (m.channel === 'task:stop' && going) setTimeout(() => finish(this.host, 'stopped'), 500)
    if (m.channel === 'queue:add') values['queue:add'] = pc.queue = { ...pc.queue, items: [...pc.queue.items, { id: `q${pc.queue.items.length}`, text: m.args[1], status: 'waiting' }] }
    if (pc.dropsAt === m.channel) {
      pc.dropsAt = null
      return drop(this.host)
    }
    queueMicrotask(() => this.reply({ t: 'result', id: m.id, ok, ...(ok ? { value: values[m.channel] ?? null } : { error }) }))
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
/** A task starts on a computer. */
const begin = (host: string, id: string, text = id, over: Partial<TaskRecord> = {}): void => {
  const task: TaskRecord = { id, title: text, startedAt: Date.now(), outcome: 'running', steps: [], files: [], ...over }
  const item: TimelineItem = { id: `u-${id}`, kind: 'user', text, taskId: id }
  pcs[host].tasks = [...pcs[host].tasks, task]
  pcs[host].timeline = [...pcs[host].timeline, item]
  event(host, 'agent:event', { type: 'task-start', projectPath: pcs[host].project, task, item })
}
/** The running one ends. */
const finish = (host: string, outcome: TaskRecord['outcome'] = 'done'): void => {
  const task = { ...pcs[host].tasks.find((t) => t.outcome === 'running')!, outcome }
  pcs[host].tasks = pcs[host].tasks.map((t) => (t.id === task.id ? task : t))
  pcs[host].prompt = null
  event(host, 'agent:event', { type: 'task-end', projectPath: pcs[host].project, task, runCommand: null })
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
  const fresh = (): Pc => ({ reachable: true, dead: false, prompt: null, tasks: [{ id: 'T', title: 'Make it', startedAt: 0, outcome: 'running', steps: [], files: [] }], queue: { projectPath: 'C:\\p', state: 'idle', items: [] }, runs: [], activeId: null, refuses: false, project: 'C:\\p', timeline: [], asked: [], dropsAt: null })
  pcs = { [A]: fresh(), [B]: fresh() }
  Socket.all = []
  shown.clear()
  Object.assign(phone, { active: [], press: null, task: null, ongoing: [], busy: false, told: [], prefs: {}, sounds: [], allowed: true })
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

/** Milliseconds, where pass takes minutes. */
const ms = (n: number): Promise<unknown> => vi.advanceTimersByTimeAsync(n)
let presses = 0

describe('the ongoing notification', () => {
  const ongoing = (): Ongoing => phone.ongoing.at(-1) as Ongoing
  const step = (host: string, id: string, taskId: string): void => event(host, 'agent:event', { type: 'step', projectPath: 'C:\\p', step: { id, taskId, title: id, status: 'running', tool: 'x' } })
  /** A tap on the Stop button shown now, or on an old one. */
  const stop = async (about?: About): Promise<void> => {
    const t = about ?? ongoing().task!
    phone.task!({ kind: 'stop', token: `s${++presses}`, computerId: t.computerId, projectPath: t.projectPath, taskId: t.taskId, at: Date.now() })
    await ms(0)
  }
  const stops = (host: string): number => pcs[host].asked.filter((x) => x === 'task:stop').length
  /** Both computers with nothing going. */
  const idle = (): void => { for (const h of [A, B]) pcs[h].tasks = [] }

  it('shows the running task’s time, steps, checklist and Stop, on screen and watched alike, and nothing once it ended', async () => {
    idle()
    await boot()
    for (const [host, id] of [[A, 'a'], [B, 'b']]) {
      begin(host, 'X', 'Make it', { startedAt: Date.now() - 40 * MIN })
      const started = Date.now()
      step(host, '1', 'X')
      step(host, '1', 'X')
      step(host, '2', 'X')
      event(host, 'agent:event', { type: 'plan', projectPath: 'C:\\p', taskId: 'X', plan: [{ text: 'x', status: 'done' }, { text: 'y', status: 'todo' }] })
      await ms(1000)
      // The computer's clock is 40 minutes behind: the time is counted from when it was seen starting.
      expect(ongoing()).toMatchObject({ computerId: id, state: 'working', task: { computerId: id, projectPath: 'C:\\p', taskId: 'X', startedAt: started, done: 1, total: 2, canStop: true } })
      expect(ongoing().text).toContain('Working… · 2 steps')
      finish(host)
      await ms(1000)
      expect(ongoing()).not.toHaveProperty('task')
    }
  })

  it('posts nothing for a passing second, and at most once a second while much happens', async () => {
    await boot()
    await ms(1500)
    let posts = phone.ongoing.length
    await pass(3)
    expect(phone.ongoing.length).toBe(posts)
    posts = phone.ongoing.length
    for (let i = 0; i < 50; i++) {
      step(A, `s${i}`, 'T')
      await ms(100)
    }
    expect(phone.ongoing.length - posts).toBeLessThanOrEqual(6)
  })

  it('goes with the connection, and a reconnect counts no step twice', async () => {
    pcs[A].tasks = []
    await boot()
    step(B, '1', 'T')
    await ms(1000)
    expect(ongoing()).toMatchObject({ computerId: 'b', task: { canStop: true } })
    pcs[B].tasks = [{ ...pcs[B].tasks[0], steps: [{ id: '1', taskId: 'T', title: '1', status: 'done', tool: 'x' }] }]
    drop(B)
    await ms(1000)
    expect(ongoing()).not.toHaveProperty('task')
    pcs[B].reachable = true
    await ms(5000)
    step(B, '1', 'T')
    await ms(1000)
    expect(ongoing().text).toContain('· 1 step\n')
  })

  it('Stop ends the shown computer’s task, not the other’s of the same name, and says so until it ended', async () => {
    await boot()
    await open(false)
    // Both run a task "T" in the same folder; b's asks something, so the notification is about b.
    await ask(B, question('q1'))
    await ms(1000)
    expect(ongoing()).toMatchObject({ computerId: 'b', state: 'waiting', task: { computerId: 'b', canStop: true } })
    await stop()
    expect(ongoing()).toMatchObject({ title: 'Stopping “Make it”…', tapComputerId: 'b' })
    expect(ongoing()).not.toHaveProperty('task')
    await stop({ computerId: 'b', projectPath: 'C:\\p', taskId: 'T' })
    await ms(1600)
    expect([stops(A), stops(B)]).toEqual([0, 1])
    expect(ongoing()).toMatchObject({ computerId: 'a', task: { computerId: 'a', taskId: 'T' } })
    expect(phone.sounds.filter((x) => x.startsWith('Done'))).toEqual([])
    await stop()
    await ms(1600)
    expect([stops(A), stops(B)]).toEqual([1, 1])
    expect(ongoing().title).toMatch(/^pc-a: Connected|^Connected to pc-a/)
  })

  it('an old button stops nothing: another task, another project, not connected, not read yet', async () => {
    await boot()
    const old = { computerId: 'b', projectPath: 'C:\\p', taskId: 'T' }
    finish(B)
    await ms(0)
    begin(B, 'U')
    await ms(1000)
    await stop(old)
    expect(ongoing()).toMatchObject({ title: 'Couldn’t stop the task', text: 'That task had already ended.' })
    // Long enough to read, then the normal status.
    await ms(7000)
    expect(ongoing().title).toMatch(/^Couldn’t/)
    await ms(2000)
    expect(ongoing().title).not.toMatch(/^Couldn’t/)
    await stop({ ...old, taskId: 'U', projectPath: 'C:\\other' })
    expect(ongoing().text).toMatch(/Another project/)
    await ms(9000)
    drop(B)
    await stop({ ...old, taskId: 'U' })
    expect(ongoing().text).toBe('Not connected to pc-b, so nothing was sent.')
    await stop({ ...old, computerId: 'gone' })
    expect([stops(A), stops(B)]).toEqual([0, 0])
  })

  it('the task ended and the queue’s next one began while the press was on its way: nothing is stopped', async () => {
    await boot()
    await open(false)
    await ask(B, question('q1'))
    await ms(1000)
    // Not told to the phone yet: that news comes just before the answer to its question.
    const s = Socket.all.find((x) => x.host === B && x.readyState === 1)!
    const real = s.send.bind(s)
    s.send = (data) => {
      if (data.includes('app:info')) {
        finish(B)
        begin(B, 'U')
      }
      real(data)
    }
    await stop()
    await ms(2000)
    expect([stops(A), stops(B)]).toEqual([0, 0])
    expect(pcs[B].tasks.at(-1)).toMatchObject({ id: 'U', outcome: 'running' })
    expect(ongoing().title).not.toMatch(/^(Stopping|Stop sent)/)
  })

  it('a connection that is dead without knowing it: nothing is sent, and it says so', async () => {
    await boot()
    await open(false)
    await ask(B, question('q1'))
    await ms(1000)
    for (const s of Socket.all) if (s.host === B) s.dead = true
    await stop()
    expect(ongoing().title).toMatch(/^Stopping/)
    await stop({ computerId: 'b', projectPath: 'C:\\p', taskId: 'T' })
    await ms(5000)
    expect(ongoing()).toMatchObject({ title: 'Couldn’t stop “Make it”', text: 'Not connected to pc-b, so nothing was sent.' })
    await ms(20_000)
    expect(stops(B)).toBe(0)
    expect(ongoing().task).toMatchObject({ computerId: 'b', canStop: true })
  })

  it('in a queue: Stop ends the task, the queue pauses by itself, and that sounds nothing', async () => {
    await boot()
    await open(false)
    await setQueue(A, 'running', 0)
    await ms(1000)
    expect(ongoing().task).toMatchObject({ computerId: 'a', canStop: true })
    await stop()
    await ms(500)
    // As the computer's queue does when a task of its own is stopped (agent/queue.ts, settle).
    await setQueue(A, 'paused', 0, 'The task was stopped.')
    await ms(2000)
    expect(stops(A)).toBe(1)
    expect(phone.sounds).toEqual([])
  })

  it('no Stop while a practice batch runs or may be running, nor without the background connection', async () => {
    idle()
    const re: TaskRecord['re'] = { kind: 'practice', target: '', goal: '', record: false, practice: { taskId: 'x', family: 'f', tier: 't' } }
    const { alerts } = await boot()
    begin(B, 'P1', 'Practice', { re })
    await ms(1000)
    expect(ongoing().task).toMatchObject({ taskId: 'P1', canStop: true })
    const run: BatchRun = {
      id: 'R', label: 'base', createdAt: Date.now() - 5000, status: 'running', projectPath: 'C:\\p', modelName: 'm', kitDir: '', record: false,
      options: { family: '', onlyUnsolved: false, maxTasks: 0, attempts: 1, minutesPerTask: 0, skills: false }, items: []
    }
    pcs[B].runs = [run]
    pcs[B].activeId = 'R'
    event(B, 'batch:changed', { runs: [run], activeId: 'R', stopping: null })
    await ms(1000)
    expect(ongoing().task).toMatchObject({ taskId: 'P1', canStop: false })
    await stop()
    expect(stops(B)).toBe(0)
    expect(ongoing().text).toMatch(/practice batch/)
    await ms(9000)
    event(B, 'batch:changed', { runs: [{ ...run, status: 'done', finishedAt: Date.now() }], activeId: null, stopping: null })
    finish(B)
    await ms(0)
    begin(B, 'O', 'Own task')
    await ms(1000)
    expect(ongoing().task).toMatchObject({ taskId: 'O', canStop: true })
    await alerts.getState().setPrefs({ background: false })
    event(B, 'agent:event', { type: 'status', projectPath: 'C:\\p', status: { phase: 'working', text: 'Testing' } })
    await ms(1000)
    expect((phone.ongoing.at(-1) as Ongoing).task?.canStop ?? false).toBe(false)
  })

  it('the connection drops while stopping: not confirmed, then the normal status again', async () => {
    pcs[A].tasks = []
    await boot()
    await ms(1000)
    pcs[B].dropsAt = 'task:stop'
    await stop()
    expect(ongoing()).toMatchObject({ title: 'Stop sent, not confirmed', tapComputerId: 'b' })
    await ms(9000)
    expect(ongoing()).not.toHaveProperty('tapComputerId')
    expect(stops(B)).toBe(1)
  })
})

describe('Reply on a finished notification', () => {
  /** What TaskAction.java does with a reply typed into the notification. */
  const reply = async (id: number, text: string): Promise<Notice> => {
    const n = shown.get(id)! as Notice & { about?: About }
    if (!n.reply) throw new Error('no Reply button')
    Object.assign(n, { title: 'Sending…', token: `r${++presses}`, typed: text, about: n.reply, reply: undefined })
    phone.task!({ kind: 'reply', token: n.token, ...n.about, text, at: Date.now() })
    await ms(0)
    return n
  }
  const boots = async (): ReturnType<typeof boot> => {
    const b = await boot()
    await open(false)
    finish(A)
    finish(B, 'error')
    await ms(0)
    return b
  }

  it('is on finished tasks only, done and failed, and only with the background connection', async () => {
    const { alerts } = await boots()
    expect(shown.get(100)).toMatchObject({ title: 'Done on pc-a: Make it', reply: { computerId: 'a', projectPath: 'C:\\p', taskId: 'T' } })
    expect(shown.get(1100)).toMatchObject({ title: 'Didn’t finish on pc-b: Make it', reply: { computerId: 'b', projectPath: 'C:\\p', taskId: 'T' } })
    await setQueue(A, 'running', 0)
    await setQueue(A, 'idle', 2)
    expect(shown.get(101)).toMatchObject({ title: 'Queue finished · p on pc-a' })
    expect(shown.get(101)).not.toHaveProperty('reply')
    await alerts.getState().test()
    expect(shown.get(99)).not.toHaveProperty('reply')
    await alerts.getState().setPrefs({ background: false })
    begin(A, 'V')
    finish(A)
    await ms(0)
    expect(shown.get(102)).toMatchObject({ title: 'Done on pc-a: V' })
    expect(shown.get(102)).not.toHaveProperty('reply')
  })

  it('starts the next task on its own computer, on screen or watched, and keeps the phone awake meanwhile', async () => {
    await boots()
    expect(phone.busy).toBe(false)
    for (const [id, host, name] of [[100, A, 'pc-a'], [1100, B, 'pc-b']] as const) {
      const n = await reply(id, ' Now make it blue ')
      expect(pcs[host].asked).toEqual(['task:start Now make it blue'])
      expect(n).toMatchObject({ title: `Started on ${name}`, body: ' Now make it blue ', typed: undefined })
    }
    expect(phone.busy).toBe(true)
  })

  it('after 30 minutes idle on a dead connection: finds out, connects again and sends once', async () => {
    await boots()
    await ms(39_000)
    for (const s of Socket.all) s.dead = true
    const n = await reply(1100, 'Go on')
    expect(n.title).toBe('Sending…')
    expect(phone.busy).toBe(true)
    await ms(6000)
    expect(pcs[B].asked).toEqual(['task:start Go on'])
    expect(n.title).toBe('Started on pc-b')
  })

  it('the computer can’t be reached: says so after a while, keeps the text and offers Reply again', async () => {
    await boots()
    drop(B)
    const n = await reply(1100, 'Go on')
    await ms(21_000)
    expect(n).toMatchObject({ title: 'Not sent', typed: 'Go on', reply: { computerId: 'b' } })
    expect(phone.busy).toBe(false)
    pcs[B].reachable = true
    await pass(2)
    expect(pcs[B].asked).toEqual([])
    await reply(1100, 'Go on')
    expect(pcs[B].asked).toEqual(['task:start Go on'])
  })

  it('while a task runs, or the queue does: into the queue, and says whether it runs by itself', async () => {
    await boots()
    begin(A, 'U')
    expect(await reply(100, 'Later')).toMatchObject({ title: 'Added to the queue on pc-a', body: 'Start it in the app.' })
    expect(pcs[A].asked).toEqual(['queue:add Later'])
    // Between two of the queue's tasks nothing runs.
    await setQueue(B, 'running', 1)
    expect(await reply(1100, 'Then this')).toMatchObject({ title: 'Added to the queue on pc-b', body: 'It runs by itself.' })
    expect(pcs[B].asked).toEqual(['queue:add Then this'])
  })

  it('after another project was opened: nothing starts and the text stays', async () => {
    await boots()
    for (const [id, host] of [[100, A], [1100, B]] as const) {
      Object.assign(pcs[host], { project: 'C:\\other', tasks: [] })
      event(host, 'project:changed', { project: { path: 'C:\\other', name: 'other', lastOpened: 0 }, timeline: [], tasks: [], running: false, prompt: null })
      expect(await reply(id, 'Go on')).toMatchObject({ title: 'Not sent', body: expect.stringContaining('Another project is open'), typed: 'Go on' })
      expect(pcs[host].asked).toEqual([])
    }
  })

  it('the connection drops while sending: not sure, no second try, and the next state settles it', async () => {
    await boots()
    for (const [id, host] of [[100, A], [1100, B]] as const) {
      pcs[host].dropsAt = 'task:start'
      const n = await reply(id, 'Go on')
      expect(n).toMatchObject({ title: 'Not sure it arrived', body: 'Open the app to check.', typed: 'Go on' })
      expect(n.reply).toBeUndefined()
      await pass(1)
      pcs[host].reachable = true
      await pass(1)
      expect(n.title).toBe(`Started on pc-${id === 100 ? 'a' : 'b'}`)
      expect(pcs[host].asked).toEqual(['task:start Go on'])
    }
  })

  it('goes on over the app’s own connection when the owner opens that computer meanwhile', async () => {
    const { links } = await boots()
    drop(B)
    const n = await reply(1100, 'Go on')
    pcs[B].reachable = true
    links.getState().select('b')
    await ms(3000)
    expect(n.title).toBe('Started on pc-b')
    expect(pcs[B].asked).toEqual(['task:start Go on'])
  })

  it('never writes what was typed to the phone’s log', async () => {
    const said = (['log', 'info', 'warn', 'error', 'debug'] as const).map((k) => vi.spyOn(console, k).mockImplementation(() => undefined))
    await boots()
    pcs[B].dropsAt = 'task:start'
    await reply(1100, 'my secret')
    await pass(1)
    expect(JSON.stringify(said.map((x) => x.mock.calls))).not.toContain('my secret')
    // Nor back to Android in a call, which its side of Capacitor logs in a test build.
    await reply(100, 'my secret')
    expect(phone.told).toHaveLength(2)
    expect(JSON.stringify(phone.told)).not.toContain('my secret')
    const { Capacitor } = await import('@capacitor/core')
    expect(Capacitor.isLoggingEnabled).toBe(false)
    for (const x of said) x.mockRestore()
  })
})
