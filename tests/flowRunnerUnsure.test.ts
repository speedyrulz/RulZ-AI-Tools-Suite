import { afterEach, describe, expect, it, vi } from 'vitest'
import { readState, unsureOk, UNSURE_MAX, type RunState } from '@shared/flow/run'
import { World, only } from './flow/world'

// What may still run after a stop or close that was not certain is kept as data on the step (`unsure`), next to the
// sentence of its error, so that the window can show it (docs/workflow-runner.md).

vi.setConfig({ testTimeout: 60_000 })

let w: World
afterEach(() => w.remove())

async function click(request: string, more: object = {}): Promise<RunState> {
  w.ask({ request, ...more })
  return (await w.engine()).state!
}

const commandRuns = (): boolean => w.running('jobs run ').length > 0

/** A crawl that hangs, and a stop asked while it runs, that cannot end it. */
async function stubbornStop(): Promise<RunState> {
  w = new World(only('1-collect'))
  w.plans['run crawl'] = [{ hang: true }, {}]
  w.stubborn = 'jobs run '
  let asked = false
  w.onTime = () => {
    if (asked || !commandRuns()) return
    asked = true
    w.ask({ request: 'stop' })
  }
  return click('start')
}

describe('unsure', () => {
  it('is set after a stop that was not certain, with the programs that may still run', async () => {
    const s = await stubbornStop()
    const step = s.steps['1-collect']
    expect(s.status).toBe('failed')
    expect(step.error?.message).toMatch(/could not be stopped for certain/)
    expect(step.unsure).toMatchObject({ after: 'stop', at: expect.any(Number) })
    expect(step.unsure!.programs.length).toBeGreaterThan(0)
    for (const p of step.unsure!.programs) {
      expect(p.pid).toBeGreaterThan(0)
      expect(p.longJob).toBe(false)
      expect(w.rows.some((r) => r.pid === p.pid && r.alive)).toBe(true)
    }
    // read back by readState from the file as written
    const again = readState(JSON.parse(JSON.stringify(s)), w.workflow)
    expect(typeof again).not.toBe('string')
    expect((again as RunState).steps['1-collect'].unsure).toEqual(step.unsure)
  })

  it('says close after a close that was not certain', async () => {
    await stubbornStop()
    const s = await click('close')
    expect(s.status).toBe('failed')
    expect(s.steps['1-collect'].unsure?.after).toBe('close')
  })

  it('is cleared once a later try ends for certain', async () => {
    await stubbornStop()
    w.stubborn = null
    const s = await click('resume')
    expect(s.status).toBe('done')
    expect(s.steps['1-collect']).not.toHaveProperty('unsure')
  })

  it('is cleared by a stop that ends everything', async () => {
    await stubbornStop()
    w.stubborn = null
    const s = await click('stop')
    expect(s.status).toBe('stopped')
    expect(s.steps['1-collect']).not.toHaveProperty('unsure')
  })
})

describe('unsure with a long job', () => {
  it('names the long job of job.json, and stays after a close anyway', async () => {
    w = new World(only('1-collect', '3-prepare', '4-caption', '6-check', '7-train'))
    w.plans['run train'] = [{ longMs: 10_000_000, quit: true, stop: 'error' }]
    expect(await click('start')).toMatchObject({ status: 'failed' })
    w.missing.trainer = 'Install App trainer first.'
    let s = await click('close')
    expect(s.status).toBe('failed')
    const long = s.steps['7-train'].unsure?.programs.filter((p) => p.longJob) ?? []
    expect(long).toHaveLength(1)
    expect(long[0]).toMatchObject({ program: 'python.exe', startedAt: expect.any(Number) })
    // a resume that cannot start the app leaves it: nothing showed that the long job ended
    s = await click('resume')
    expect(s.status).toBe('failed')
    expect(s.steps['7-train'].unsure?.programs.filter((p) => p.longJob)).toHaveLength(1)
    // nor does one whose command cannot start
    delete w.missing.trainer
    w.noStart = 'Access is denied.'
    s = await click('resume')
    expect(s.status).toBe('failed')
    expect(s.steps['7-train'].error?.message).toMatch(/could not be started/)
    expect(s.steps['7-train'].unsure?.programs.filter((p) => p.longJob)).toHaveLength(1)
    w.noStart = null
    s = await click('close', { anyway: true })
    expect(s.status).toBe('closed')
    expect(s.steps['7-train'].unsure).toMatchObject({ after: 'close' })
  })
})

describe('readState and unsure', () => {
  it('still reads state files without it, and refuses a damaged one', async () => {
    w = new World(only('1-collect'))
    const s = await click('start')
    expect(s.steps['1-collect']).not.toHaveProperty('unsure')
    const ok = { after: 'stop', at: 1, programs: [{ pid: 4, program: 'helper.exe', startedAt: null, longJob: false }] }
    expect(unsureOk(ok)).toBe(true)
    const read = (unsure: unknown): unknown => {
      const copy = JSON.parse(JSON.stringify(s)) as RunState & { steps: Record<string, Record<string, unknown>> }
      copy.steps['1-collect'].unsure = unsure as never
      return readState(copy, w.workflow)
    }
    expect(typeof read(ok)).toBe('object')
    for (const bad of [
      null,
      'stop',
      { ...ok, after: 'pause' },
      { ...ok, at: 'now' },
      { ...ok, programs: [{ pid: 0, program: 'x', startedAt: null, longJob: false }] },
      { ...ok, programs: [{ pid: 4, program: 5, startedAt: null, longJob: false }] },
      { ...ok, programs: [{ pid: 4, program: 'x', startedAt: null }] },
      { ...ok, programs: Array.from({ length: UNSURE_MAX + 1 }, (_, i) => ({ pid: i + 1, program: 'x', startedAt: null, longJob: false })) }
    ]) {
      expect(typeof read(bad), JSON.stringify(bad)?.slice(0, 80)).toBe('string')
    }
  })
})
