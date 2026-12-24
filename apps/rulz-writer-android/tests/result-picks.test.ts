import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { WritingJob } from '../src/shared/phone'

// What the owner chose from AI results, and the texts the results were written from: kept through a restart, never
// written over when they could not be read, and what becomes of them when the computer forgets a job.

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const h = vi.hoisted(() => ({
  prefs: {} as Record<string, unknown>,
  failRead: new Set<string>(),
  failWrite: false,
  /** Reads wait until it is resolved. */
  gate: null as Promise<void> | null,
  writes: [] as string[],
  calls: [] as unknown[],
  listeners: {} as Record<string, (v: unknown) => void>,
  computerId: 'pc1',
  toast: { error: vi.fn(), success: vi.fn() }
}))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown, onTrouble?: (why: string) => void, check?: (v: unknown) => { value: unknown }) => {
    if (h.gate) await h.gate
    if (h.failRead.has(key)) {
      onTrouble?.('failed')
      return fallback
    }
    if (!(key in h.prefs)) return fallback
    const v = structuredClone(h.prefs[key])
    return check ? check(v).value : v
  },
  savePref: async (key: string, value: unknown) => {
    if (h.failWrite) return false
    h.writes.push(key)
    h.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/lib/remote', () => ({
  link: {
    get computerId() {
      return h.computerId
    },
    invoke: (channel: string, ...args: unknown[]) => new Promise((resolve, reject) => h.calls.push({ channel, args, resolve, reject })),
    on: (channel: string, fn: (v: unknown) => void) => {
      h.listeners[channel] = fn
      return () => undefined
    }
  }
}))

const settle = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) await Promise.resolve()
}
const take = (channel: string): Call => {
  const i = (h.calls as Call[]).findIndex((c) => c.channel === channel)
  if (i < 0) throw new Error(`no pending ${channel}`)
  return h.calls.splice(i, 1)[0] as Call
}

const job = (id: string, over: Partial<WritingJob> = {}): WritingJob => ({
  id,
  folder: 'F',
  request: { folder: 'F', action: 'continue', sceneId: 's1', baseHash: 'h1', cursor: 6, selection: null, note: '' },
  label: 'Continue',
  status: 'done',
  alt: 1,
  of: 2,
  progress: null,
  partial: '',
  result: { kind: 'prose', alts: [{ text: 'Scene.\n\nA.\n\nB.', generated: 'A.\n\nB.', seed: 1 }, { text: 'Scene.\n\nC.\n\nD.', generated: 'C.\n\nD.', seed: 2 }], newSticky: [] },
  error: null,
  warnings: [],
  startedAt: 1,
  endedAt: 2,
  ...over
})
const PLACE = { projectId: 'p1', sceneTitle: 'The quay' }

/** Starts the app (again): the phone's storage stays, everything in memory is new. */
async function start() {
  vi.resetModules()
  const { useJobs } = await import('../src/stores/jobs')
  const mod = await import('../src/stores/resultPicks')
  const picks = mod.useResultPicks
  void useJobs.getState().init()
  void picks.getState().ready()
  await settle()
  return {
    ...mod,
    jobs: useJobs,
    picks,
    event: (j: WritingJob) => h.listeners['writing:job'](j),
    edit: (j: WritingJob, alt: number, text: string | undefined) => picks.getState().setEdit(j, alt, 'Scene.', text, PLACE),
    off: (j: WritingJob, alt: number, off: number[]) => picks.getState().setOff(j, alt, 'Scene.', off, 2, PLACE),
    pick: (id: string, alt = 0) => picks.getState().picks[mod.pickKey('pc1', id, alt)],
    texts: () => Object.values(picks.getState().kept).map((k) => k.text),
    list: async (jobs: WritingJob[], folder = 'F') => {
      const p = useJobs.getState().refresh(folder)
      take('writing:jobs').resolve(jobs)
      await p
      await settle()
    },
    flush: () => picks.getState().flush()
  }
}

beforeEach(() => {
  vi.useRealTimers()
  h.prefs = {}
  h.failRead = new Set()
  h.failWrite = false
  h.gate = null
  h.writes = []
  h.calls = []
  h.computerId = 'pc1'
  h.toast.error.mockClear()
})

describe('the choices', () => {
  it('come back after a restart, with the text and place they were made from', async () => {
    let app = await start()
    app.event(job('j'))
    app.off(job('j'), 0, [1])
    app.edit(job('j'), 1, 'Mine.')
    await app.flush()
    app = await start()
    expect(app.pick('j')).toMatchObject({ off: [1], of: 2, original: 'Scene.', action: 'continue', cursor: 6, selection: null, sceneId: 's1', sceneTitle: 'The quay', projectId: 'p1', folder: 'F' })
    expect(app.pick('j')?.edit).toBeUndefined()
    expect(app.pick('j', 1)?.edit).toBe('Mine.')
  })
  it('are written soon after typing, also while it goes on', async () => {
    const app = await start()
    vi.useFakeTimers()
    for (let i = 0; i < 8; i++) {
      app.edit(job('j'), 0, `Mine ${i}`)
      await vi.advanceTimersByTimeAsync(100)
    }
    expect(h.writes).toContain('resultPicks')
    await vi.advanceTimersByTimeAsync(600)
    expect(Object.values((h.prefs.resultPicks as { picks: Record<string, { edit: string }> }).picks)[0].edit).toBe('Mine 7')
  })
  it('are only stored while something differs from the whole result', async () => {
    const app = await start()
    app.off(job('j'), 0, [])
    expect(app.picks.getState().picks).toEqual({})
    app.off(job('j'), 0, [1])
    app.edit(job('j'), 0, 'x')
    // The ticks are locked while there is typed text, and come back with it gone.
    app.off(job('j'), 0, [0, 1])
    app.edit(job('j'), 0, undefined)
    expect(app.pick('j')).toMatchObject({ off: [1] })
    app.off(job('j'), 0, [])
    expect(app.picks.getState().picks).toEqual({})
  })
  it('are never written over what could not be read, and joined with it once it can', async () => {
    let app = await start()
    app.edit(job('old'), 0, 'Old text.')
    app.edit(job('both'), 0, 'Stored.')
    app.edit(job('rejected'), 0, 'Rejected.')
    await app.flush()
    const stored = structuredClone(h.prefs.resultPicks)
    h.failRead.add('resultPicks')
    app = await start()
    app.edit(job('new'), 0, 'New text.')
    app.off(job('both'), 0, [1])
    void app.jobs.getState().dismiss('rejected')
    await app.flush()
    expect(h.prefs.resultPicks).toEqual(stored)
    expect(h.toast.error).toHaveBeenCalledTimes(1)
    h.failRead.clear()
    await app.flush()
    expect(app.pick('old')?.edit).toBe('Old text.')
    expect(app.pick('new')?.edit).toBe('New text.')
    expect(app.pick('both')?.off).toEqual([1])
    expect(app.pick('rejected')).toBeUndefined()
    // Typed before, never seen since: not lost to the new ticks.
    expect(app.texts()).toEqual(['Stored.'])
    await app.flush()
    expect(Object.keys((h.prefs.resultPicks as { picks: object }).picks)).toHaveLength(3)
  })
  it('are tried again by themselves when they could not be read or written', async () => {
    h.failRead.add('resultPicks')
    vi.useFakeTimers()
    const app = await start()
    h.failRead.clear()
    h.failWrite = true
    app.edit(job('j'), 0, 'Mine.')
    await vi.advanceTimersByTimeAsync(6000)
    expect(h.prefs.resultPicks).toBeUndefined()
    h.failWrite = false
    await vi.advanceTimersByTimeAsync(6000)
    expect(h.prefs.resultPicks).toBeDefined()
  })
  it('a damaged value gives what can be used of it', async () => {
    const app = await start()
    app.edit(job('j'), 0, 'Mine.')
    const good = app.picks.getState().picks
    expect(app.sanitizePicks({ picks: { ...good, bad: { edit: 5 } }, kept: {} })).toEqual({ value: { picks: good, kept: {} }, sound: false })
    expect(app.sanitizePicks(null)).toEqual({ value: { picks: {}, kept: {} }, sound: false })
    expect(app.sanitizePicks({ picks: good, kept: {} }).sound).toBe(true)
  })
})

describe('a job the computer has forgotten', () => {
  it('leaves typed text as kept text, and ticks go quietly', async () => {
    let app = await start()
    app.event(job('typed'))
    app.edit(job('typed'), 0, 'Mine.')
    app.off(job('ticks'), 0, [1])
    app.edit(job('blank'), 0, '  ')
    await app.flush()
    // After a restart nothing is known of the jobs until the computer answers.
    app = await start()
    expect(app.texts()).toEqual([])
    await app.list([])
    expect(app.texts()).toEqual(['Mine.'])
    expect(app.picks.getState().picks).toEqual({})
    await app.flush()
    app = await start()
    expect(app.keptFor(app.picks.getState().kept, 'pc1', 'F', 'p1')).toMatchObject([{ text: 'Mine.', sceneTitle: 'The quay', label: 'Continue' }])
    app.picks.getState().deleteKept(app.keptFor(app.picks.getState().kept, 'pc1', 'F', 'p1')[0].id)
    await app.flush()
    expect((await start()).texts()).toEqual([])
  })
  it('a job that is still listed keeps its choices', async () => {
    const app = await start()
    app.edit(job('j'), 0, 'Mine.')
    await app.list([job('j')])
    expect(app.pick('j')?.edit).toBe('Mine.')
    expect(app.texts()).toEqual([])
  })
  it('another folder, another computer, or no answer says nothing', async () => {
    const app = await start()
    app.edit(job('j'), 0, 'Mine.')
    await app.list([], 'G')
    const p = app.jobs.getState().refresh('F')
    take('writing:jobs').reject(new Error('That project is not open on this phone.'))
    expect(await p).toBe(false)
    h.computerId = 'pc2'
    await app.list([])
    expect(app.pick('j')?.edit).toBe('Mine.')
    expect(app.texts()).toEqual([])
    h.computerId = 'pc1'
    await app.list([])
    expect(app.texts()).toEqual(['Mine.'])
  })
  it('an answer that arrives after another computer was chosen says nothing', async () => {
    const app = await start()
    app.edit(job('j'), 0, 'Mine.')
    const p = app.jobs.getState().refresh('F')
    h.computerId = 'pc2'
    take('writing:jobs').resolve([])
    await p
    await settle()
    expect(app.pick('j')?.edit).toBe('Mine.')
  })
  it('a job that reached the phone after the listing was asked for is not forgotten', async () => {
    const app = await start()
    const now = vi.spyOn(Date, 'now').mockReturnValue(1000)
    const p = app.jobs.getState().refresh('F')
    now.mockReturnValue(1001)
    app.event(job('j'))
    app.edit(job('j'), 0, 'Mine.')
    take('writing:jobs').resolve([])
    await p
    await settle()
    now.mockRestore()
    expect(app.pick('j')?.edit).toBe('Mine.')
    expect(app.texts()).toEqual([])
  })
  it('is also seen when the choices could be read only after the answer', async () => {
    let app = await start()
    app.edit(job('j'), 0, 'Mine.')
    app.edit(job('listed'), 0, 'Other.')
    await app.flush()
    let open = (): void => undefined
    h.gate = new Promise((r) => (open = r))
    app = await start()
    await app.list([job('listed')])
    open()
    await settle()
    expect(app.texts()).toEqual(['Mine.'])
    expect(app.pick('listed')?.edit).toBe('Other.')
  })
  it('a dismissed job never leaves kept text', async () => {
    const app = await start()
    app.event(job('j'))
    app.edit(job('j'), 0, 'Mine.')
    void app.jobs.getState().dismiss('j')
    await app.list([])
    expect(app.pick('j')).toBeUndefined()
    expect(app.texts()).toEqual([])
  })
  it('accepting one alternative keeps the text typed in another', async () => {
    const app = await start()
    app.event(job('j'))
    app.edit(job('j'), 0, 'First.')
    app.edit(job('j'), 1, 'Second.')
    app.picks.getState().accepted('j', 0)
    void app.jobs.getState().dismiss('j')
    expect(app.texts()).toEqual(['Second.'])
    expect(app.picks.getState().picks).toEqual({})
  })
  it('text accepted while the computer forgot the job is not kept as well', async () => {
    const app = await start()
    app.event(job('j'))
    app.edit(job('j'), 0, 'First.')
    await settle()
    await new Promise((r) => setTimeout(r, 3))
    await app.list([])
    expect(app.texts()).toEqual(['First.'])
    app.picks.getState().accepted('j', 0, 'First.')
    expect(app.texts()).toEqual([])
  })
  it('accepting never deletes an older text that is not the accepted one', async () => {
    const a = await start()
    a.event(job('j'))
    a.edit(job('j'), 0, 'Old typed text.')
    await a.flush()
    h.failRead.add('resultPicks')
    const app = await start()
    app.event(job('j'))
    app.edit(job('j'), 0, 'New text.')
    h.failRead.clear()
    await app.flush()
    expect(app.texts()).toEqual(['Old typed text.'])
    app.picks.getState().accepted('j', 0, 'New text.')
    expect(app.texts()).toEqual(['Old typed text.'])
  })
  it('a note typed for Retry is kept when the computer forgets the job, also after a restart', async () => {
    const { retryKey } = await import('../src/lib/savedNotes')
    const a = await start()
    const notes = (await import('../src/stores/savedNotes')).useSavedNotes
    a.event(job('j'))
    notes.getState().setDraft(retryKey('pc1', job('j')), 'Colder, and no lamps.')
    notes.getState().setDraft(retryKey('pc1', job('k', { folder: 'G' })), 'Other project.')
    await notes.getState().flush()
    await a.list([job('j')])
    expect(a.texts()).toEqual([])
    const b = await start()
    const again = (await import('../src/stores/savedNotes')).useSavedNotes
    await again.getState().ready()
    await b.list([])
    await settle()
    expect(b.texts()).toEqual(['Colder, and no lamps.'])
    expect(Object.values(again.getState().drafts)).toEqual(['Other project.'])
  })
  it('a job of another project that the computer forgot stops counting as running', async () => {
    const app = await start()
    app.event(job('a', { folder: 'G', status: 'writing', result: null }))
    app.event(job('b', { folder: 'G', status: 'writing', result: null }))
    await new Promise((r) => setTimeout(r, 3))
    await app.list([])
    take('writing:job').resolve(null)
    await settle()
    take('writing:job').reject(new Error('That job belongs to another phone.'))
    await settle()
    expect(Object.keys(app.jobs.getState().jobs)).toEqual(['b'])
  })
  it('kept text shows for its own project and computer only', async () => {
    const app = await start()
    app.edit(job('j'), 0, 'Mine.')
    await app.list([])
    const { kept } = app.picks.getState()
    expect(app.keptFor(kept, 'pc2', 'F', 'p1')).toEqual([])
    expect(app.keptFor(kept, 'pc1', 'F', 'other')).toEqual([])
    expect(app.keptFor(kept, 'pc1', 'G', undefined)).toEqual([])
    expect(app.keptFor(kept, 'pc1', undefined, undefined)).toEqual([])
    // The project's folder was renamed.
    expect(app.keptFor(kept, 'pc1', 'F2', 'p1')).toHaveLength(1)
  })
})

describe('the texts jobs were started with', () => {
  const memo = (text: string) => ({ text, baseHash: 'h', at: Date.now(), folder: 'F' })
  const run = async (app: Awaited<ReturnType<typeof start>>, id: string): Promise<void> => {
    const p = app.jobs.getState().run({ ...job(id).request, text: `Text of ${id}.` })
    take('writing:run').resolve(job(id))
    await p
    await settle()
  }
  it('a job event is heard while they are still being read', async () => {
    h.gate = new Promise(() => undefined)
    const app = await start()
    app.event(job('j'))
    expect(app.jobs.getState().jobs.j).toBeDefined()
  })
  it('that could not be read are not written over, and are joined with the new ones later', async () => {
    h.prefs.runMemos = { old: memo('Old scene.'), done: memo('Done scene.') }
    h.failRead.add('runMemos')
    const app = await start()
    await run(app, 'new')
    void app.jobs.getState().dismiss('done')
    await settle()
    expect(h.prefs.runMemos).toMatchObject({ old: { text: 'Old scene.' }, done: { text: 'Done scene.' } })
    expect(h.writes).not.toContain('runMemos')
    h.failRead.clear()
    await run(app, 'newer')
    expect(Object.keys(app.jobs.getState().memos).sort()).toEqual(['new', 'newer', 'old'])
    expect(Object.keys(h.prefs.runMemos as object).sort()).toEqual(['new', 'newer', 'old'])
  })
  it('are kept through a restart, and damaged ones are left out', async () => {
    let app = await start()
    await run(app, 'j')
    ;(h.prefs.runMemos as Record<string, unknown>).bad = null
    app = await start()
    expect(Object.keys(app.jobs.getState().memos)).toEqual(['j'])
    h.prefs.runMemos = null
    app = await start()
    expect(app.jobs.getState().memos).toEqual({})
  })
})
