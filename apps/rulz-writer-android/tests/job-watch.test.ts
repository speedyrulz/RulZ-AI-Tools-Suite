import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// F5: one list of running jobs of every kind, for alerts, keeping the phone awake and quick reconnecting.

type Note = { id: number; title: string; body: string }
const h = vi.hoisted(() => ({
  listeners: {} as Record<string, ((e: unknown) => void)[]>,
  notified: [] as { id: number; title: string; body: string }[],
  busy: [] as { busy: boolean; connected: boolean }[],
  ongoing: [] as { title: string; text: string }[],
  toasts: [] as string[],
  calls: [] as { channel: string; args: unknown[] }[],
  answers: {} as Record<string, (...a: unknown[]) => unknown>,
  events: {} as Record<string, ((p: unknown) => void)[]>,
  states: [] as ((s: unknown) => void)[],
  state: { kind: 'idle' } as { kind: string }
}))

vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  SystemBarsStyle: {},
  SystemBars: { setStyle: async () => undefined },
  registerPlugin: () =>
    new Proxy(
      {},
      {
        get: (_t, method) => async (o: never) => {
          if (method === 'notify') h.notified.push(o)
          if (method === 'setBusy') h.busy.push(o)
          if (method === 'start' || method === 'update') h.ongoing.push(o)
          return {}
        }
      }
    )
}))
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (event: string, fn: (e: unknown) => void) => {
      ;(h.listeners[event] ??= []).push(fn)
      return { remove: async () => undefined }
    },
    getState: async () => ({ isActive: true })
  }
}))
vi.mock('@capacitor/local-notifications', () => ({ LocalNotifications: { checkPermissions: async () => ({ display: 'granted' }) } }))
vi.mock('@capacitor/preferences', () => ({ Preferences: { get: async () => ({ value: null }), set: async () => undefined, remove: async () => undefined } }))
vi.mock('sonner', () => {
  const say = (m: string): void => void h.toasts.push(m)
  return { toast: { error: say, success: say, message: say, warning: say, info: say } }
})
vi.mock('../src/lib/remote', async (orig) => {
  const real = await orig<typeof import('../src/lib/remote')>()
  return {
    ...real,
    link: {
      get state() {
        return h.state
      },
      get connected() {
        return h.state.kind === 'connected'
      },
      connect: () => undefined,
      disconnect: () => undefined,
      computerId: null,
      backgroundIdle: false,
      onState: (fn: (s: unknown) => void) => {
        h.states.push(fn)
        return () => undefined
      },
      on: (channel: string, fn: (p: unknown) => void) => {
        ;(h.events[channel] ??= []).push(fn)
        return () => undefined
      },
      invoke: async (channel: string, ...args: unknown[]) => {
        h.calls.push({ channel, args })
        const answer = h.answers[channel]
        if (!answer) throw new real.RemoteError('That is not available from the phone.')
        return answer(...args)
      }
    }
  }
})

const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const settle = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await Promise.resolve()
}
const emit = (channel: string, payload: unknown): void => (h.events[channel] ?? []).forEach((fn) => fn(payload))
const linkState = (kind: string): void => {
  h.state = { kind }
  for (const fn of [...h.states]) fn(h.state)
}
const background = (): void => (h.listeners.appStateChange ?? []).forEach((fn) => fn({ isActive: false }))
const foreground = (): void => (h.listeners.appStateChange ?? []).forEach((fn) => fn({ isActive: true }))
const lastBusy = (): boolean => h.busy.at(-1)?.busy ?? false
const titles = (): string[] => h.notified.map((n: Note) => n.title)

const FOLDER = 'C:\\Novels\\Ferry'
const adv = (status: string, over: object = {}) => ({ id: 'adv-job', adventureId: 'a', kind: 'play', nodeId: null, input: null, status, progress: null, text: status === 'done' ? 'The door opens.' : '', resultNodeId: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...over })
const writing = (status: string, over: object = {}) => ({ id: 'w1', folder: FOLDER, label: 'Continue', status, startedAt: 1, alt: 1, of: 1, progress: null, result: null, error: null, request: { action: 'continue', sceneId: 's1' }, ...over })
const plan = (status: string, over: object = {}) => ({ id: 'p1', folder: FOLDER, kind: 'planChapters', chapterId: null, status, text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null, ...over })
const scene = (status: string, over: object = {}) => ({ id: 'sc1', folder: FOLDER, sceneId: 's1', kind: 'draft', status, versionId: null, progress: null, chars: 0, stream: null, raw: null, error: null, warnings: [], result: null, then: null, startedAt: 1, endedAt: null, ...over })
const assist = (status: string) => ({ id: 'as1', folder: FOLDER, kind: 'fill', template: 'overview', fieldId: null, status, text: '', result: null, error: null, warnings: [], startedAt: 1, endedAt: null })
const projectState = (folder = FOLDER) => ({
  folder,
  project: { id: 'pr1', title: 'The Ferry' },
  outline: { chapters: [{ id: 'c1', title: 'Chapter 1', scenes: [{ id: 's1', title: 'The landing' }, { id: 's2', title: 'Night' }] }] },
  bible: []
})

async function start() {
  const { useLink } = await import('../src/stores/link')
  const { useProject } = await import('../src/stores/project')
  const { useAlerts } = await import('../src/stores/alerts')
  const watch = await import('../src/stores/jobWatch')
  const { useJobs } = await import('../src/stores/jobs')
  const { useAdventure } = await import('../src/stores/adventure')
  await useJobs.getState().init()
  await useAlerts.getState().init()
  useLink.setState({ computers: [{ id: 'pc', name: 'PC', host: 'h', port: 1, token: 't' }, { id: 'pc2', name: 'Other', host: 'i', port: 1, token: 't' }] })
  useLink.getState().select('pc')
  linkState('connected')
  await tick()
  const open = (folder = FOLDER): void => useProject.setState({ state: projectState(folder) as never, fromCopy: false })
  const leave = (): void => useProject.setState({ state: null })
  return { useLink, useProject, useAlerts, useJobs, useAdventure, open, leave, ...watch }
}

/** Starts a passage the way the play page does, through the adventure store. */
async function playHere(s: Awaited<ReturnType<typeof start>>, over: object = {}): Promise<void> {
  h.answers['adventure:play'] = () => adv('preparing', over)
  await s.useAdventure.getState().play({ adventureId: 'a', parentId: null, input: { kind: 'start' } })
}

beforeEach(() => {
  vi.resetModules()
  Object.assign(h, { listeners: {}, notified: [], busy: [], ongoing: [], toasts: [], calls: [], answers: {}, events: {}, states: [], state: { kind: 'idle' } })
  vi.stubGlobal('document', { addEventListener: () => undefined, visibilityState: 'visible', documentElement: { classList: { toggle: () => undefined } } })
})
afterEach(() => {
  vi.useRealTimers()
})

describe('adventure passages', () => {
  it('notify once when started on this phone, also after the adventure was left', async () => {
    const s = await start()
    await playHere(s)
    s.useAdventure.getState().close()
    background()
    expect(s.watchBusy()).toBe(true)
    expect(lastBusy()).toBe(true)
    emit('adventure:job', adv('writing'))
    emit('adventure:job', adv('done'))
    emit('adventure:job', adv('done'))
    await settle()
    expect(titles()).toEqual([expect.stringContaining('New passage is ready')])
    expect(h.notified[0].body).toContain('The door opens.')
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
  })

  it('started elsewhere neither notify nor keep the phone awake', async () => {
    const s = await start()
    background()
    emit('adventure:job', adv('writing'))
    expect(s.watchBusy()).toBe(false)
    emit('adventure:job', adv('done'))
    await settle()
    expect(h.notified).toHaveLength(0)
  })

  it('that end before the answer to the start still notify once', async () => {
    const s = await start()
    let answer!: (j: unknown) => void
    h.answers['adventure:play'] = () => new Promise((r) => (answer = r))
    const playing = s.useAdventure.getState().play({ adventureId: 'a', parentId: null, input: { kind: 'start' } })
    background()
    emit('adventure:job', adv('preparing'))
    emit('adventure:job', adv('error', { error: 'No model is loaded.' }))
    expect(h.notified).toHaveLength(0)
    answer(adv('preparing'))
    await playing
    await settle()
    expect(titles()).toEqual([expect.stringContaining('didn’t finish')])
    expect(h.notified[0].body).toBe('No model is loaded.')
    // The answer's older snapshot does not make it run again.
    expect(s.watchBusy()).toBe(false)
  })

  it('that were stopped do not notify', async () => {
    const s = await start()
    await playHere(s)
    background()
    emit('adventure:job', adv('stopped'))
    await settle()
    expect(h.notified).toHaveLength(0)
    expect(lastBusy()).toBe(false)
  })
})

describe('writing jobs', () => {
  it('notify once, and a chapter check job not at all', async () => {
    const s = await start()
    const { useChapterCheck } = await import('../src/stores/chapterCheck')
    useChapterCheck.setState({ run: { status: 'running', jobId: 'check', ownsJob: true, outcomes: {} } as never })
    background()
    emit('writing:job', writing('writing'))
    emit('writing:job', writing('writing', { id: 'check' }))
    expect(lastBusy()).toBe(true)
    emit('writing:job', writing('done'))
    emit('writing:job', writing('done', { id: 'check' }))
    emit('writing:job', writing('done'))
    await settle()
    expect(titles()).toEqual([expect.stringContaining('Continue is ready')])
    expect(s.watchBusy()).toBe(false)
  })

  it('that were dismissed while running are forgotten without a word', async () => {
    const s = await start()
    emit('writing:job', writing('writing'))
    background()
    h.answers['writing:dismiss'] = () => undefined
    await s.useJobs.getState().dismiss('w1')
    h.answers['writing:job'] = () => null
    linkState('connecting')
    linkState('connected')
    await tick()
    expect(h.notified).toHaveLength(0)
    expect(s.watchBusy()).toBe(false)
  })
})

describe('a writing job that a listing no longer has', () => {
  it('ends and lets the phone sleep', async () => {
    const s = await start()
    emit('writing:job', writing('writing'))
    background()
    h.answers['writing:jobs'] = () => []
    await new Promise((r) => setTimeout(r, 5))
    await s.useJobs.getState().refresh(FOLDER)
    await settle()
    expect(s.watchBusy()).toBe(false)
    expect(titles()).toEqual([expect.stringContaining('Continue ended')])
  })
})

describe('after a reconnect', () => {
  it('asks for the jobs again and notifies those that ended meanwhile, once', async () => {
    const s = await start()
    await playHere(s)
    s.useAdventure.getState().close()
    emit('writing:job', writing('writing'))
    background()
    linkState('connecting')
    expect(h.busy.at(-1)).toEqual({ busy: true, connected: false })
    h.answers['writing:job'] = () => writing('done')
    h.answers['adventure:jobs'] = () => [adv('done')]
    linkState('connected')
    await s.useJobWatch.getState().catchUpProject()
    await tick()
    expect(titles().sort()).toEqual([expect.stringContaining('Continue is ready'), expect.stringContaining('New passage is ready')])
    emit('writing:job', writing('done'))
    emit('adventure:job', adv('done'))
    await settle()
    expect(h.notified).toHaveLength(2)
    expect(lastBusy()).toBe(false)
  })

  it('a job the computer no longer knows ends with a neutral notification', async () => {
    const s = await start()
    await playHere(s)
    emit('writing:job', writing('writing'))
    background()
    linkState('connecting')
    h.answers['writing:job'] = () => null
    h.answers['adventure:jobs'] = () => []
    linkState('connected')
    await s.useJobWatch.getState().catchUpProject()
    await tick()
    expect(titles().sort()).toEqual([expect.stringContaining('Continue ended'), expect.stringContaining('New passage ended')])
    expect(h.notified[0].body).toContain('Open the app to see')
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
  })

  it('a refused list says nothing and lets the phone sleep; a later event still counts', async () => {
    const s = await start()
    await playHere(s)
    background()
    linkState('connecting')
    linkState('connected')
    await tick()
    expect(h.calls.some((c) => c.channel === 'adventure:jobs')).toBe(true)
    expect(h.notified).toHaveLength(0)
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
    emit('adventure:job', adv('writing'))
    expect(s.watchBusy()).toBe(true)
    emit('adventure:job', adv('done'))
    await settle()
    expect(h.notified).toHaveLength(1)
  })

  it('asks the open project for its Guided jobs', async () => {
    const s = await start()
    s.open()
    emit('guided:planJob', plan('writing'))
    emit('guided:sceneJob', scene('writing'))
    background()
    linkState('connecting')
    linkState('connected')
    h.answers['guided:planJobs'] = () => []
    h.answers['guided:sceneJobs'] = () => [scene('done')]
    await s.useJobWatch.getState().checkGuided()
    await settle()
    expect(titles().sort()).toEqual([expect.stringContaining('Chapter plan ended'), expect.stringContaining('Scene draft is ready')])
    expect(s.watchBusy()).toBe(false)
  })
})

describe('Guided jobs', () => {
  it('chapter plans and scene jobs notify, the wizard help does not', async () => {
    const s = await start()
    s.open()
    emit('guided:planJob', plan('writing'))
    emit('guided:sceneJob', scene('writing'))
    emit('guided:job', assist('writing'))
    background()
    emit('guided:job', assist('done'))
    emit('guided:planJob', plan('done'))
    emit('guided:sceneJob', scene('error', { error: 'The model stopped.' }))
    await settle()
    expect(titles()).toEqual(['Chapter plan is ready · The Ferry', 'Scene draft didn’t finish · The Ferry'])
    expect(s.watchBusy()).toBe(false)
  })

  it('a chain notifies once, at its end', async () => {
    const s = await start()
    s.open()
    background()
    const first = { id: 'k1', kind: 'continuity', then: { kind: 'questions', sceneId: 's2' } }
    emit('guided:sceneJob', scene('writing', first))
    emit('guided:sceneJob', scene('done', first))
    // The next job has not arrived yet: the phone stays awake for it.
    expect(h.notified).toHaveLength(0)
    expect(s.watchBusy()).toBe(true)
    emit('guided:sceneJob', scene('writing', { id: 'q2', kind: 'questions', sceneId: 's2', startedAt: 2 }))
    emit('guided:sceneJob', scene('done', { id: 'q2', kind: 'questions', sceneId: 's2', startedAt: 2 }))
    await settle()
    expect(titles()).toEqual(['Questions are ready · The Ferry'])
  })

  it('a chain whose next job never comes notifies the one that ended', async () => {
    const s = await start()
    s.open()
    background()
    vi.useFakeTimers()
    const first = { id: 'k1', kind: 'continuity', then: { kind: 'questions', sceneId: 's2' } }
    emit('guided:sceneJob', scene('writing', first))
    emit('guided:sceneJob', scene('done', first))
    await vi.advanceTimersByTimeAsync(s.CHAIN_WAIT_MS + 10)
    expect(titles()).toEqual(['Continuity is saved · The Ferry'])
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
  })

  it('a chain cut by a drop finds its next job again', async () => {
    const s = await start()
    s.open()
    background()
    vi.useFakeTimers()
    const first = { id: 'k1', kind: 'continuity', then: { kind: 'questions', sceneId: 's2' } }
    emit('guided:sceneJob', scene('writing', first))
    emit('guided:sceneJob', scene('done', first))
    linkState('connecting')
    await vi.advanceTimersByTimeAsync(s.CHAIN_WAIT_MS * 3)
    // Nothing is known of the next job yet, so nothing is said.
    expect(h.notified).toHaveLength(0)
    h.answers['guided:sceneJobs'] = () => [scene('done', first), scene('done', { id: 'q2', kind: 'questions', sceneId: 's2', startedAt: 2 })]
    linkState('connected')
    await s.useJobWatch.getState().checkGuided()
    await vi.advanceTimersByTimeAsync(s.CHAIN_WAIT_MS * 3)
    expect(titles()).toEqual(['Questions are ready · The Ferry'])
    expect(s.watchBusy()).toBe(false)
  })

  it('a chain whose next job is heard of before the end of the first notifies once', async () => {
    const s = await start()
    s.open()
    background()
    vi.useFakeTimers()
    const first = { id: 'k1', kind: 'continuity', then: { kind: 'questions', sceneId: 's2' } }
    const next = { id: 'q2', kind: 'questions', sceneId: 's2', startedAt: 2 }
    emit('guided:sceneJob', scene('writing', first))
    linkState('connecting')
    linkState('connected')
    emit('guided:sceneJob', scene('writing', next))
    emit('guided:sceneJob', scene('done', first))
    await vi.advanceTimersByTimeAsync(s.CHAIN_WAIT_MS * 3)
    expect(h.notified).toHaveLength(0)
    emit('guided:sceneJob', scene('done', next))
    await vi.advanceTimersByTimeAsync(0)
    expect(titles()).toEqual(['Questions are ready · The Ferry'])
  })

  it('continuity that runs inside another scene job says nothing of its own', async () => {
    const s = await start()
    s.open()
    background()
    emit('guided:sceneJob', scene('queued', { id: 'parent', kind: 'questions', sceneId: 's2', startedAt: 1 }))
    emit('guided:sceneJob', scene('writing', { id: 'child', kind: 'continuity', startedAt: 2 }))
    emit('guided:sceneJob', scene('done', { id: 'child', kind: 'continuity', startedAt: 2 }))
    await settle()
    expect(h.notified).toHaveLength(0)
    emit('guided:sceneJob', scene('done', { id: 'parent', kind: 'questions', sceneId: 's2', startedAt: 1 }))
    await settle()
    expect(titles()).toEqual(['Questions are ready · The Ferry'])
  })

  it('of a project that was left do not keep the phone awake, and are told when it is opened again', async () => {
    const s = await start()
    s.open()
    emit('guided:sceneJob', scene('writing'))
    expect(lastBusy()).toBe(true)
    s.leave()
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
    h.answers['guided:sceneJobs'] = () => [scene('done')]
    s.open()
    await tick()
    expect(h.notified).toHaveLength(0)
    expect(h.toasts).toEqual([expect.stringContaining('Scene draft is ready')])
    // Once only.
    s.leave()
    s.open()
    await tick()
    expect(h.toasts).toHaveLength(1)
  })

  it('still running when the project is opened again keep the phone awake again', async () => {
    const s = await start()
    s.open()
    emit('guided:planJob', plan('writing'))
    s.leave()
    h.answers['guided:planJobs'] = () => [plan('writing')]
    s.open()
    await tick()
    expect(s.watchBusy()).toBe(true)
    expect(h.toasts).toHaveLength(0)
  })

  it('of another project, or one open from the copy only, do not keep the phone awake', async () => {
    const s = await start()
    s.open()
    emit('guided:planJob', plan('writing'))
    s.open('C:\\Novels\\Other')
    expect(lastBusy()).toBe(false)
    s.useProject.setState({ state: projectState() as never, fromCopy: true })
    expect(s.watchBusy()).toBe(false)
  })
})

describe('the phone is let go', () => {
  it('when another computer is chosen', async () => {
    const s = await start()
    emit('writing:job', writing('writing'))
    await playHere(s)
    expect(lastBusy()).toBe(true)
    s.useLink.getState().select('pc2')
    await tick()
    expect(s.watchBusy()).toBe(false)
    expect(lastBusy()).toBe(false)
    h.answers['writing:job'] = () => null
    background()
    linkState('connected')
    await tick()
    expect(h.notified).toHaveLength(0)
  })

  it('when the computer turns the phone away', async () => {
    await start()
    emit('writing:job', writing('writing'))
    expect(lastBusy()).toBe(true)
    linkState('denied')
    expect(lastBusy()).toBe(false)
  })

  it('every drop and return of a flapping connection is told to the phone, which counts the ten minutes', async () => {
    const s = await start()
    s.open()
    emit('writing:job', writing('writing'))
    // As the computer does: a new connection holds no project, and is refused its jobs until it has opened it again.
    let reopened = false
    h.answers['writing:job'] = () => {
      if (!reopened) throw new RemoteError('That job belongs to another phone.')
      return writing('writing')
    }
    const { RemoteError } = await import('../src/lib/remote')
    h.busy.length = 0
    for (let i = 0; i < 3; i++) {
      linkState('connecting')
      linkState('connecting')
      reopened = false
      linkState('connected')
      await tick()
      expect(s.watchBusy()).toBe(true)
      reopened = true
      await s.useJobWatch.getState().catchUpProject()
      await tick()
    }
    expect(h.busy.every((b) => b.busy)).toBe(true)
    // (The same state may be told twice: the service is also told after it is started again.)
    const changes = h.busy.filter((b, i) => i === 0 || b.connected !== h.busy[i - 1].connected)
    expect(changes).toEqual([1, 2, 3].flatMap(() => [{ busy: true, connected: false }, { busy: true, connected: true }]))
  })
})

describe('the ongoing notification', () => {
  it('shows an adventure or Guided job that runs', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const s = await start()
    s.open()
    emit('guided:planJob', plan('writing'))
    await vi.advanceTimersByTimeAsync(1100)
    expect(h.ongoing.at(-1)).toEqual({ title: 'Working · The Ferry', text: 'Chapter plan · working' })
    emit('guided:planJob', plan('done'))
    await vi.advanceTimersByTimeAsync(1100)
    expect(h.ongoing.at(-1)?.title).toBe('Connected to PC')
    foreground()
  })
})
