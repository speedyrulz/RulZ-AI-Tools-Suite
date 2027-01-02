// How a rental ends: its limits (held by the rental itself and by Studio), the question after the work, stop and destroy,
// and what vast.ai says in between. What must never happen: it bills on unseen, or it is destroyed with results on it.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SshError } from '../src/main/rental/ssh'
import { FILES, GATED, HOUR, MINUTE, REQUEST, SECOND, World } from './rental-manager-world'
import { VastApiError } from '../src/main/rental/vastApi'

// Hours are played tick by tick.
vi.setConfig({ testTimeout: 120_000 })

let w: World
beforeEach(() => {
  w = new World()
  // Work to do, so that the question at the end of the work stays away.
  w.jobs = { open: 1, done: 0, missing: 0 }
})
afterEach(() => w.close())

const short = { limits: { hours: 0.5, dollars: 5 } }
const phase = async (): Promise<string | undefined> => (await w.svc.state()).rental?.phase

describe('the limits', () => {
  it('are set on the rental and shown as held once it has confirmed them', async () => {
    const from = w.t
    const s = await w.rented()
    expect(s.rental).toMatchObject({ selfStopArmed: false, stopsAt: from + 4 * HOUR })
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', selfStopArmed: true, stopsAt: from + 4 * HOUR, error: null })
    expect(w.pc.cap).toBe((from + 4 * HOUR) / 1000)
    expect(w.svc.quitInfo()).toMatchObject({ selfStopArmed: true, stopsAt: from + 4 * HOUR, openJobs: 1, dollarsPerHour: 0.3 })
  })

  it('end it sooner when it turns out to cost more, so that the dollars still hold', async () => {
    const from = w.t
    // 0.30 an hour: the hours come first. At 1.00 an hour one dollar is gone within the hour.
    await w.ready({ limits: { hours: 3, dollars: 1 } })
    expect((await w.rental()).stopsAt).toBe(from + 3 * HOUR)
    w.vast.only().dollarsPerHour = 1
    await w.run(2 * MINUTE)
    const r = await w.rental()
    expect(r.selfStopArmed).toBe(true)
    expect(r.stopsAt).toBeLessThan(from + 1.1 * HOUR)
    expect(w.pc.cap).toBe(Math.floor((r.stopsAt ?? 0) / 1000))
    // Cheaper again: it does not move back.
    w.vast.only().dollarsPerHour = 0.3
    await w.run(2 * MINUTE)
    expect((await w.rental()).stopsAt).toBe(r.stopsAt)
  })

  it('are given in the clock of the rental', async () => {
    const from = w.t
    w.pc.clockAhead = 7200
    await w.ready()
    expect(w.pc.cap).toBe((from + 4 * HOUR) / 1000 + 7200)
    expect(await w.rental()).toMatchObject({ selfStopArmed: true, stopsAt: from + 4 * HOUR })
  })

  it('are set again when the rental has lost them', async () => {
    await w.ready()
    const cap = w.pc.cap
    w.pc.cap = null
    await w.run(6 * MINUTE)
    expect(w.pc.cap).toBe(cap)
    expect((await w.rental()).selfStopArmed).toBe(true)
  })

  it('when the rental cannot hold them, Studio says so and stops it itself', async () => {
    w.pc.arm = 'cannot'
    await w.ready(short)
    expect((await w.rental()).selfStopArmed).toBe(false)
    await w.run(11 * MINUTE)
    expect((await w.rental()).error).toMatch(/cannot stop itself.*only while the app runs/)
    await w.run(17 * MINUTE)
    expect(await phase()).toBe('ready')
    expect(w.vast.count('stop')).toBe(0)
    await w.run(3 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', error: expect.stringContaining('It reached its limit and was stopped.') })
    expect(w.vast.count('stop')).toBe(1)
    expect(w.vast.count('destroy')).toBe(0)
  })

  it('nothing new is sent in the last two minutes, whose result would be lost', async () => {
    await w.ready(short)
    await w.run(26 * MINUTE)
    expect(w.svc.unavailable(w.id)).toBeNull()
    await w.run(2 * MINUTE)
    expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'wait', reason: expect.stringContaining('about to reach its limit') })
    await w.svc.setLimits({ hours: 1, dollars: 5 })
    await w.run(20 * SECOND)
    expect(w.svc.unavailable(w.id)).toBeNull()
  })

  it('a limit that was moved counts only once the rental has it; until then the earlier end does', async () => {
    const from = w.t
    await w.ready(short)
    w.pc.arm = 'deaf'
    await w.svc.setLimits({ hours: 3, dollars: 5 })
    expect(await w.rental()).toMatchObject({ limits: { hours: 0.5 }, stopsAt: from + HOUR / 2, error: expect.stringContaining('has not confirmed the new limits') })
    // A restart of Studio does not make it confirmed.
    await w.restart()
    expect(await w.rental()).toMatchObject({ limits: { hours: 0.5 }, stopsAt: from + HOUR / 2 })
    await w.run(MINUTE)
    expect((await w.rental()).limits.hours).toBe(0.5)
    w.pc.arm = 'armed'
    await w.run(MINUTE)
    const r = await w.rental()
    expect(r).toMatchObject({ limits: { hours: 3, dollars: 5 }, selfStopArmed: true, error: null })
    expect(w.pc.cap).toBe(Math.floor((r.stopsAt ?? 0) / 1000))
  })

  it('a new limit that never arrives and ends sooner is kept by Studio', async () => {
    await w.ready()
    w.pc.arm = 'deaf'
    await w.svc.setLimits({ hours: 0.25, dollars: 5 })
    await w.run(14 * MINUTE)
    expect(await phase()).toBe('ready')
    await w.run(2 * MINUTE)
    expect(await phase()).toBe('stopped')
  })

  it('refuses limits that would end it at once', async () => {
    await w.ready()
    await expect(w.svc.setLimits({ hours: 100, dollars: 1 })).rejects.toThrow('hours must be')
    await expect(w.svc.setLimits({ hours: 4, dollars: 0 })).rejects.toThrow('dollars must be')
    w.vast.only().dollarsPerHour = 20
    await w.run(MINUTE)
    await expect(w.svc.setLimits({ hours: 4, dollars: 0.1 })).rejects.toThrow('stop it at once')
    expect((await w.rental()).limits).toEqual({ hours: 4, dollars: 5 })
  })

  it('goes on trying when vast.ai does not answer at the limit', async () => {
    await w.ready(short)
    w.vast.down = true
    await w.run(31 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', error: expect.stringContaining('could not be stopped') })
    w.vast.down = false
    await w.run(MINUTE)
    expect(await phase()).toBe('stopped')
  })
})

describe('what vast.ai says', () => {
  it('no answer for an hour changes nothing', async () => {
    await w.ready()
    const { spentDollars } = await w.rental()
    w.vast.down = true
    await w.run(HOUR)
    const r = await w.rental()
    expect(r).toMatchObject({ phase: 'ready', connected: true, error: null })
    expect(r.spentDollars - spentDollars).toBeCloseTo(0.3, 2)
    expect(w.svc.unavailable(w.id)).toBeNull()
  })

  it('notices that it stopped itself while Studio was closed, and counts only until then', async () => {
    await w.ready(short)
    const before = (await w.rental()).spentDollars
    w.vast.only().status = 'exited'
    await w.restart(10 * HOUR)
    await w.run(10 * SECOND)
    const r = await w.rental()
    expect(r).toMatchObject({ phase: 'stopped', connected: false, stopsAt: null, dollarsPerHour: 0.02, error: expect.stringContaining('It stopped itself') })
    // Half an hour of running at the most, and the disk for the rest.
    expect(r.spentDollars - before).toBeLessThan(0.15 + 10 * 0.02 + 0.01)
    expect(r.spentDollars - before).toBeGreaterThan(0.3)
    expect(w.svc.unavailable(w.id)).toEqual({ state: 'gone', reason: 'The rental is stopped.' })
    expect(w.svc.server()).toBeUndefined()
    expect(w.svc.quitInfo()).toBeNull()
  })

  it('counts the whole time when the rental had not confirmed that it can stop itself', async () => {
    w.pc.arm = 'cannot'
    await w.ready(short)
    const before = (await w.rental()).spentDollars
    w.vast.only().status = 'exited'
    await w.restart(10 * HOUR)
    await w.run(10 * SECOND)
    const r = await w.rental()
    expect(r.phase).toBe('stopped')
    expect(r.spentDollars - before).toBeGreaterThan(2.5)
  })

  it('notices a stop that was not its own while it runs', async () => {
    await w.ready()
    w.vast.only().status = 'exited'
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', error: expect.stringContaining('not by RulZ Render') })
    expect(w.tunnels[0].stopped).toBe(true)
  })

  it('one answer without the rental is not enough to call it gone; only five minutes of full ones are', async () => {
    await w.ready()
    const i = w.vast.only()
    const show = w.vast.showInstance.bind(w.vast)
    w.vast.showInstance = async () => null
    await w.run(5 * MINUTE)
    expect(await phase()).toBe('ready')
    w.vast.showInstance = show
    w.vast.instances.clear()
    await w.run(4 * MINUTE)
    expect(await phase()).toBe('ready')
    await w.run(3 * MINUTE)
    expect(await w.rental()).toMatchObject({ gone: true, dollarsPerHour: 0, error: expect.stringContaining('no longer has this rental') })
    expect(w.svc.unavailable(`rental:${i.label}`)).toMatchObject({ state: 'gone' })
    expect((await w.svc.dismissRent()).rental).toBeNull()
  })
})

describe('when the work is done', () => {
  beforeEach(() => {
    w.jobs = { open: 1, done: 3, missing: 0 }
  })
  const finish = async (missing = 0): Promise<void> => {
    await w.ready()
    w.jobs = { open: 0, done: 4, missing }
    w.svc.jobsChanged()
    await w.run(3 * MINUTE)
  }

  it('asks, and destroys after 30 minutes without an answer when every result is here', async () => {
    await finish()
    const { ask } = await w.rental()
    expect(ask).toMatchObject({ action: 'destroy', missing: 0 })
    expect((ask?.actsAt ?? 0) - (ask?.since ?? 0)).toBe(30 * MINUTE)
    await w.run(28 * MINUTE)
    expect(w.vast.count('destroy')).toBe(0)
    await w.run(3 * MINUTE)
    expect(w.vast.count('destroy')).toBe(1)
    expect(w.vast.count('stop')).toBe(0)
    const s = await w.svc.state()
    expect(s.rental).toBeNull()
    expect(s.notice).toContain('nobody answered for 30 minutes')
    expect(w.forgotten).toEqual([9001])
  })

  it('only stops it when a result is missing', async () => {
    await finish(1)
    expect((await w.rental()).ask).toMatchObject({ action: 'stop', missing: 1 })
    await w.run(31 * MINUTE)
    expect(w.vast.count('destroy')).toBe(0)
    expect(await phase()).toBe('stopped')
  })

  it('a result that is found to be missing while it asks turns destroy into stop', async () => {
    await finish()
    expect((await w.rental()).ask?.action).toBe('destroy')
    w.jobs.missing = 2
    await w.run(31 * MINUTE)
    expect(w.vast.count('destroy')).toBe(0)
    expect(w.vast.count('stop')).toBe(1)
  })

  describe('with a ComfyUI that does not come back', () => {
    const state = (): string | undefined => w.svc.unavailable(w.id)?.state
    /** As the queue does it: the jobs end when they are told to. */
    const play = async (ms: number): Promise<void> => {
      for (let i = 0; i < ms / MINUTE && !w.vast.count('destroy'); i++) {
        await w.run(MINUTE)
        if (!w.vast.count('destroy') && state() === 'down') w.jobs.open = 0
      }
    }
    const broken = async (): Promise<void> => {
      await w.ready()
      w.jobs = { open: 2, done: 3, missing: 0 }
      w.pc.comfyAnswers = false
    }

    it('its jobs end after 30 minutes, and then the rental does', async () => {
      await broken()
      await play(28 * MINUTE)
      expect(state()).toBe('wait')
      await play(6 * MINUTE)
      expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'down', reason: expect.stringContaining('30 minutes') })
      expect(w.vast.count('destroy')).toBe(0)
      await play(35 * MINUTE)
      expect(w.vast.count('destroy')).toBe(1)
    })

    it('the same when the computer cannot be reached at all', async () => {
      await broken()
      w.pc.sshError = new SshError('unreachable', 'The connection was lost.')
      await play(36 * MINUTE)
      expect(state()).toBe('down')
      expect((await w.rental()).canRetry).toBe(true)
      await w.svc.retrySetup()
      expect(state()).toBe('wait')
    })

    it('the same when vast.ai says that the computer is offline', async () => {
      await broken()
      await play(3 * MINUTE)
      w.vast.only().status = 'offline'
      await play(36 * MINUTE)
      expect(state()).toBe('down')
    })

    it('a connection that only comes back for a moment does not start it anew', async () => {
      await broken()
      for (let i = 0; i < 4; i++) {
        await play(9 * MINUTE)
        w.pc.comfyAnswers = true
        for (let n = 0; n < 24 && state() !== undefined; n++) await w.run(5_000)
        expect(state()).toBeUndefined()
        w.pc.comfyAnswers = false
      }
      await play(3 * MINUTE)
      expect(state()).toBe('down')
    })

    it('an answer in time starts the 30 minutes anew, and one that comes late brings it back', async () => {
      await broken()
      await play(25 * MINUTE)
      w.pc.comfyAnswers = true
      await play(4 * MINUTE)
      expect(state()).toBeUndefined()
      w.pc.comfyAnswers = false
      await play(25 * MINUTE)
      expect(state()).toBe('wait')
      await play(10 * MINUTE)
      expect(state()).toBe('down')
      w.pc.comfyAnswers = true
      await play(3 * MINUTE)
      expect(state()).toBeUndefined()
    })

    it('"Try again" gives it the whole time once more', async () => {
      await broken()
      await play(35 * MINUTE)
      expect(state()).toBe('down')
      await w.svc.retrySetup()
      expect(state()).toBe('wait')
      await play(25 * MINUTE)
      expect(state()).toBe('wait')
    })

    it('time without internet on this PC, or asleep, does not count', async () => {
      await broken()
      const show = w.vast.showInstance.bind(w.vast)
      w.vast.showInstance = async () => {
        throw new Error('fetch failed')
      }
      await play(60 * MINUTE)
      expect(state()).toBe('wait')
      w.vast.showInstance = show
      w.tick(HOUR)
      await w.settle()
      await play(20 * MINUTE)
      expect(state()).toBe('wait')
    })
  })

  describe('with a model that cannot be downloaded', () => {
    const gated = (): { state: string; bytes: number } | undefined => w.pc.files.get(idOfGated())
    const idOfGated = (): string => [...w.pc.links.at(-1)!.keys()][0]
    /** Adds the model with no job left to do. Each minute `minute` says what the try that runs has by now; text ends it. */
    const added = async (minute: (run: { tries: number; minutes: number; bytes: number }) => number | string | 'done'): Promise<(ms: number) => Promise<void>> => {
      await w.ready()
      const before = w.pc.links.length
      let minutes = 0
      w.pc.downloads = () => {
        minutes = 0
        return 'running'
      }
      await w.svc.addChoices([GATED])
      w.jobs = { open: 0, done: 4, missing: 0 }
      w.svc.jobsChanged()
      return async (ms) => {
        for (const end = w.t + ms; w.t < end; ) {
          await w.run(MINUTE)
          if (!w.pc.downloading) continue
          const bytes = gated()?.bytes ?? 0
          const now = minute({ tries: w.pc.links.length - before, minutes: ++minutes, bytes })
          if (now === 'done') w.pc.finish(FILES.gated)
          else if (typeof now === 'number') w.pc.files.set(idOfGated(), { state: 'running', bytes: now })
          else {
            w.pc.files.set(idOfGated(), { state: 'failed', bytes, reason: now })
            w.pc.downloading = false
          }
        }
      }
    }

    it('asks all the same when every try fails, goes on trying, and destroys it', async () => {
      let tries = 0
      const run = await added((r) => ((tries = r.tries), 'The server answered 503.'))
      await run(20 * MINUTE)
      expect((await w.rental()).ask).toMatchObject({ action: 'destroy' })
      const soFar = tries
      await run(20 * MINUTE)
      expect(tries).toBeGreaterThan(soFar)
      expect(w.vast.count('destroy')).toBe(0)
      await run(15 * MINUTE)
      expect(w.vast.count('destroy')).toBe(1)
    })

    it('asks when the download hangs and brings nothing', async () => {
      const run = await added(() => 0)
      await run(20 * MINUTE)
      expect((await w.rental()).ask).not.toBeNull()
      await run(35 * MINUTE)
      expect(w.vast.count('destroy')).toBe(1)
    })

    it('asks when only a trickle arrives', async () => {
      const run = await added(({ bytes }) => bytes + FILES.gated.size / 10_000)
      await run(20 * MINUTE)
      expect((await w.rental()).ask).not.toBeNull()
      await run(35 * MINUTE)
      expect(w.vast.count('destroy')).toBe(1)
    })

    it('asks when the same file is fetched whole again and again', async () => {
      const run = await added(({ minutes }) => (minutes < 4 ? (FILES.gated.size * minutes) / 3 : 'The file did not match its expected checksum after two tries.'))
      await run(3 * HOUR)
      expect(w.vast.count('destroy')).toBe(1)
    })

    it('the question is taken back when a file comes after all that was fetched too often', async () => {
      let good = false
      const run = await added(({ minutes }) => (minutes < 4 ? (FILES.gated.size * minutes) / 3 : good ? 'done' : 'The file did not match its expected checksum after two tries.'))
      // It is fetched whole four times before nothing of it counts any more.
      await run(25 * MINUTE)
      for (let i = 0; i < 120 && !(await w.rental()).ask; i++) await run(MINUTE)
      const first = (await w.rental()).ask
      expect(first).not.toBeNull()
      good = true
      for (let i = 0; i < 25 && w.pc.files.get(idOfGated())?.state !== 'done'; i++) await run(MINUTE)
      await run(6 * MINUTE)
      const { ask } = await w.rental()
      expect(ask?.since).toBeGreaterThan(first!.since)
    })

    it('a slow download keeps it for as long as it takes, and is asked about when it is done', async () => {
      const run = await added(({ bytes }) => bytes + FILES.gated.size / 1000)
      await run(3 * HOUR)
      expect(await w.rental()).toMatchObject({ phase: 'ready', ask: null })
      w.pc.finish(FILES.gated)
      await run(5 * MINUTE)
      expect((await w.rental()).ask).not.toBeNull()
    })

    it('the question is taken back when the file comes after all, also between two looks', async () => {
      let works = false
      const run = await added(() => (works ? 'done' : 'The server answered 503.'))
      await run(25 * MINUTE)
      const first = (await w.rental()).ask
      expect(first).not.toBeNull()
      works = true
      await run(12 * MINUTE)
      // It asks again, with the whole time to answer.
      const { ask } = await w.rental()
      expect(ask === null || ask.since > first!.since).toBe(true)
      await run(15 * MINUTE)
      expect(w.t).toBeGreaterThan(first!.actsAt)
      expect(w.vast.count('destroy')).toBe(0)
    })

    it('a job that waits for the model still keeps it', async () => {
      const run = await added(() => 'The server answered 503.')
      w.jobs.open = 1
      await run(90 * MINUTE)
      expect(await w.rental()).toMatchObject({ phase: 'ready', ask: null })
    })
  })

  it('a new job takes the question back', async () => {
    await finish()
    w.jobs.open = 1
    w.svc.jobsChanged()
    expect((await w.rental()).ask).toBeNull()
    await w.run(40 * MINUTE)
    expect(await phase()).toBe('ready')
    w.jobs.open = 0
    await w.run(3 * MINUTE)
    const { ask } = await w.rental()
    expect((ask?.actsAt ?? 0) - w.t).toBeGreaterThan(28 * MINUTE)
  })

  it('a job that comes in at the last moment stops the destroy', async () => {
    await finish()
    const show = w.vast.showInstance.bind(w.vast)
    w.vast.showInstance = async (id) => {
      // Between the decision and the request.
      if (((w.onDisk().rental?.ask as { actsAt: number } | null)?.actsAt ?? Infinity) <= w.t) w.jobs.open = 1
      return show(id)
    }
    await w.run(35 * MINUTE)
    expect(w.vast.count('destroy')).toBe(0)
    expect(await phase()).toBe('ready')
  })

  it('a download that goes on takes the question back, also one that had failed before', async () => {
    await finish()
    w.pc.downloads = () => 'http 503'
    await w.svc.addChoices([GATED])
    for (let i = 0; i < 12 && !(await w.rental()).ask; i++) await w.run(30 * SECOND)
    expect((await w.rental()).ask).not.toBeNull()
    w.pc.downloads = () => 'running'
    for (let i = 1; i <= 45; i++) {
      await w.run(MINUTE)
      for (const [id, f] of w.pc.files) if (f.state === 'running') w.pc.files.set(id, { ...f, bytes: i * 50e6 })
    }
    expect(w.vast.count('destroy')).toBe(0)
    expect(await w.rental()).toMatchObject({ phase: 'ready', ask: null })
    w.pc.finish(FILES.gated)
    await w.run(5 * MINUTE)
    expect((await w.rental()).ask).not.toBeNull()
  })

  it('never acts at once after a restart: the 30 minutes start again when they ran out meanwhile', async () => {
    await finish()
    await w.restart(HOUR)
    const { ask } = await w.rental()
    expect(ask?.actsAt).toBe(w.t + 30 * MINUTE)
    await w.run(29 * MINUTE)
    expect(w.vast.count('destroy')).toBe(0)
    await w.run(3 * MINUTE)
    expect(w.vast.count('destroy')).toBe(1)
  })

  it('a restart in between leaves the question as it is', async () => {
    await finish()
    const { ask } = await w.rental()
    await w.restart(5 * MINUTE)
    expect((await w.rental()).ask).toEqual(ask)
  })

  it('keepOneHour: no question for an hour, and the limits reach that far', async () => {
    await w.ready({ limits: { hours: 0.75, dollars: 5 } })
    w.jobs = { open: 0, done: 4, missing: 0 }
    await w.run(3 * MINUTE)
    expect((await w.rental()).ask).not.toBeNull()
    const from = w.t
    const r = (await w.svc.keepOneHour()).rental
    expect(r?.ask).toBeNull()
    expect(r?.stopsAt).toBe(from + HOUR)
    expect(w.pc.cap).toBe(Math.floor((from + HOUR) / 1000))
    await w.run(58 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', ask: null })
  })

  it('keepOneHour leaves limits alone that reach further', async () => {
    const from = w.t
    await finish()
    expect((await w.svc.keepOneHour()).rental).toMatchObject({ ask: null, stopsAt: from + 4 * HOUR, limits: REQUEST.limits })
    await w.run(61 * MINUTE)
    expect((await w.rental()).ask).not.toBeNull()
  })

  it('asks after 15 minutes when there was never any work', async () => {
    w.jobs = { open: 0, done: 0, missing: 0 }
    await w.ready()
    await w.run(13 * MINUTE)
    expect((await w.rental()).ask).toBeNull()
    await w.run(3 * MINUTE)
    expect((await w.rental()).ask).not.toBeNull()
  })
})

describe('stop, start and destroy', () => {
  it('refuses with open jobs or missing results unless the user says so', async () => {
    await w.ready()
    await expect(w.svc.stop(false)).rejects.toThrow('A job is still open')
    w.jobs = { open: 0, done: 3, missing: 2 }
    await expect(w.svc.destroy(w.vast.only().label, false)).rejects.toThrow('2 results are not safely on this PC')
    expect(w.vast.count('stop') + w.vast.count('destroy')).toBe(0)
    expect((await w.svc.stop(true)).rental).toMatchObject({ phase: 'ending', endAction: 'stop' })
    await w.run(10 * SECOND)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', error: null, dollarsPerHour: 0.02 })
  })

  it('starts a stopped one again with new limits from then on', async () => {
    await w.ready()
    await w.svc.stop(true)
    await w.run(MINUTE)
    await expect(w.svc.setLimits({ hours: 1, dollars: 1 })).rejects.toThrow('while the rental runs')
    const from = w.t
    const r = (await w.svc.start({ hours: 2, dollars: 5 })).rental
    expect(r).toMatchObject({ phase: 'starting', stopsAt: from + 2 * HOUR, selfStopArmed: false })
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', connected: true, selfStopArmed: true, stopsAt: from + 2 * HOUR, limits: { hours: 2, dollars: 5 } })
    expect(w.pc.installStarts()).toBe(1)
  })

  it('keeps the new limits when Studio ends right after the start request', async () => {
    await w.ready({ limits: { hours: 6, dollars: 9 } })
    await w.svc.stop(true)
    await w.run(10 * MINUTE)
    const start = w.vast.startInstance.bind(w.vast)
    let atRequest: unknown
    w.vast.startInstance = async (id) => {
      atRequest = w.onDisk().rental
      return start(id)
    }
    await w.svc.start({ hours: 1, dollars: 2 })
    expect(atRequest).toMatchObject({ phase: 'stopped', held: { limits: { hours: 1, dollars: 2 } } })
  })

  it('keeps the old limits when vast.ai refuses the start', async () => {
    await w.ready({ limits: { hours: 6, dollars: 9 } })
    await w.svc.stop(true)
    await w.run(MINUTE)
    w.vast.startInstance = async () => {
      throw new VastApiError('vast.ai refused the start: no credit.', 'client', true)
    }
    await expect(w.svc.start({ hours: 1, dollars: 2 })).rejects.toThrow('no credit')
    await w.run(SECOND)
    expect(w.onDisk().rental).toMatchObject({ phase: 'stopped', held: { limits: { hours: 6, dollars: 9 } } })
  })

  it('destroys only the rental that was confirmed, and only when vast.ai has the same name for it', async () => {
    await w.ready()
    await expect(w.svc.destroy('rulz-studio-00000009', true)).rejects.toThrow('not the rental that was confirmed')
    const i = w.vast.only()
    const { label } = i
    i.label = 'my training'
    await expect(w.svc.destroy(label, true)).rejects.toThrow('not the one RulZ Render gave it')
    await expect(w.svc.stop(true)).rejects.toThrow('not the one RulZ Render gave it')
    w.vast.down = true
    await expect(w.svc.destroy(label, true)).rejects.toThrow('nothing was changed')
    w.vast.down = false
    expect(w.vast.count('stop') + w.vast.count('destroy')).toBe(0)
    i.label = label
    expect((await w.svc.destroy(label, true)).rental).toBeNull()
    expect(w.onDisk().rental).toBeNull()
    expect(w.svc.unavailable(`rental:${label}`)).toMatchObject({ state: 'gone' })
  })

  it('goes on showing a destroy that vast.ai does not carry out, also after a restart, and sends it again', async () => {
    await w.ready()
    w.vast.obeys = false
    const { label } = w.vast.only()
    expect((await w.svc.destroy(label, true)).rental).toMatchObject({ phase: 'ending', endAction: 'destroy', dollarsPerHour: 0.3 })
    await w.run(5 * MINUTE)
    expect(await phase()).toBe('ending')
    expect(w.vast.count('destroy')).toBe(1)
    await expect(w.svc.rent(REQUEST)).rejects.toThrow('There is a rental already')
    await w.restart()
    await w.run(6 * MINUTE)
    expect(w.vast.count('destroy')).toBe(2)
    expect((await w.rental()).error).toContain('It may cost money until it is gone here')
    w.vast.down = true
    await w.run(MINUTE)
    expect(await phase()).toBe('ending')
    w.vast.down = false
    w.vast.instances.clear()
    await w.run(MINUTE)
    expect((await w.svc.state()).rental).toBeNull()
  })

  it('does not take another account for a destroyed rental, and keeps the key that shows it', async () => {
    await w.ready()
    const show = w.vast.showInstance.bind(w.vast)
    w.vast.showInstance = async () => null
    await expect(w.svc.setVastKey('another-key')).rejects.toThrow('the old key was kept')
    w.vast.showInstance = show
    expect(w.secretFile ?? '').not.toContain(Buffer.from('xanother-key').toString('base64'))
    await expect(w.svc.setVastKey('')).rejects.toThrow('needs the key to stop the rental')
    await w.svc.setVastKey('a-new-key-of-the-same-account')
    expect(await phase()).toBe('ready')
  })

  it('a look at the account while another key is tried does not end a destroy that is not done', async () => {
    await w.ready()
    w.vast.obeys = false
    await w.svc.destroy(w.vast.only().label, true)
    const real = { show: w.vast.showInstance.bind(w.vast), list: w.vast.listInstances.bind(w.vast) }
    let asked = 0
    w.vast.showInstance = async () => {
      if (++asked === 1) {
        // The account of the other key, read by the tick in the middle of the trial.
        w.tick(MINUTE)
        await new Promise((r) => setTimeout(r, 50))
      }
      return null
    }
    w.vast.listInstances = async () => []
    await expect(w.svc.setVastKey('another-key')).rejects.toThrow('the old key was kept')
    expect(asked).toBeGreaterThan(1)
    w.vast.showInstance = real.show
    w.vast.listInstances = real.list
    await w.run(MINUTE)
    expect(await phase()).toBe('ending')
  })
})
