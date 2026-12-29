import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { worstOfAll } from '@shared/flow/approval'
import type { Rental } from '@shared/flow/contract'
import { newState, readWorkflow, type RunState } from '@shared/flow/run'
import { Flow, type FlowOptions } from '../../src/main/flow'
import { leftNotice, RentalTender, type LeftRental, type TenderDeps } from '../../src/main/flowRentals'
import { loadRun } from '../../src/main/flowFiles'
import { FlowService, type FlowServiceDeps } from '../../src/main/flowService'
import { FlowSettingsStore } from '../../src/main/flowSettings'
import { approvalCopy, runIdOf } from '../../src/runner/files'
import type { RunnerInfo } from '../../src/runner/lock'
import { CAPTION_RENTAL, only, rented, rentsTwice } from './world'

// The launcher's side of steps on vast.ai. The runner is a pretend one, so nothing here starts a program or reaches a network.

const NOW = 1_797_780_000_000 + 3_600_000
const KEY = 'rulz-flow-9f3a51c27be04d18'
let dir: string
let runner: RunnerInfo | 'unknown' | null
let starts: string[][]
const steps = (w: object): unknown[] => (w as { steps: unknown[] }).steps
const WORK = { name: 'mira', steps: steps(rented()) }
const LOCAL = { name: 'local', steps: steps(only('1-collect')) }

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-flow-left-'))
  runner = null
  starts = []
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const data = (): string => join(dir, 'data')
function flow(more: Partial<FlowOptions> = {}): Flow {
  return new Flow({
    userData: data(), program: 'x', runner: 'y', installed: () => undefined, isBusy: () => false, findApp: () => undefined, now: () => NOW, rent: () => true,
    ask: () => Promise.resolve(runner),
    start: (args) => {
      starts.push(args)
      runner = { pid: 1, version: '1', folder: args[3], apps: [] }
      return { exited: new Promise(() => undefined) }
    },
    ...more
  })
}
const json = (file: string): Record<string, unknown> => JSON.parse(readFileSync(file, 'utf8')) as Record<string, unknown>
const rental = (state: Rental['state'], more: Partial<Rental> = {}): Rental => ({
  key: KEY, label: 'rulz-trainer-1a2b3c4d', state, instance: ['asked', 'unclear', 'none'].includes(state) ? null : 5, gpu: 'RTX 4090', pricePerHour: 0.7,
  diskPerDay: 0.5, mostTraffic: 0.5, startedAt: NOW - 3_600_000, timerEndsAt: state === 'running' ? NOW + 3.5 * 3_600_000 : null, ...more
})
/** The training's job.json, as the app wrote it. */
function job(folder: string, r: Rental, state = 'ended'): void {
  mkdirSync(join(folder, 'steps', '7-train'), { recursive: true })
  writeFileSync(join(folder, 'steps', '7-train', 'job.json'), JSON.stringify({ contract: 1, key: r.key, state, programs: [], rentals: [r] }))
}
function setState(folder: string, change: (s: RunState) => void): void {
  const s = newState(readWorkflow(json(join(folder, 'workflow.json')))!)
  change(s)
  writeFileSync(join(folder, 'state.json'), JSON.stringify(s))
}

describe('a new workflow with a step on vast.ai', () => {
  it('needs a limit, which goes into both records and never into the workflow', async () => {
    const f = flow()
    await expect(f.create(dir, WORK)).rejects.toThrow(/^Type how much/)
    await expect(f.create(dir, WORK, 4)).rejects.toThrow(/more than the limit of \$4\.00/)
    expect(readdirSync(dir).filter((n) => n === 'mira')).toEqual([])
    const folder = await f.create(dir, WORK, 5)
    const said = json(join(folder, 'approval.json'))
    expect(said).toMatchObject({ version: 1, at: NOW, rent: { limit: 5, rentals: { '7-train': { hours: 4, pricePerHour: 0.8 } } } })
    expect(json(approvalCopy(data(), folder))).toEqual({ version: 1, folder, at: NOW, rent: said.rent })
    expect((json(join(folder, 'workflow.json')).steps as { id: string; where: { rental: { mostCost: number } } }[]).find((s) => s.id === '7-train')!.where.rental.mostCost).toBe(0)
    // one on this PC has neither
    const local = await f.create(dir, LOCAL, 5)
    expect(json(join(local, 'approval.json'))).not.toHaveProperty('rent')
    expect(existsSync(approvalCopy(data(), local))).toBe(false)
  })

  it('that rents twice needs a limit for both machines together, and keeps the model with what was approved', async () => {
    const f = flow()
    const twice = { name: 'twice', steps: steps(rentsTwice()) }
    const most = worstOfAll(readWorkflow(rentsTwice())!)!
    await expect(f.create(dir, twice, Math.round(most * 100 - 1) / 100)).rejects.toThrow(/^The machines of this workflow may cost \$\d+\.\d\d together, which is more than the limit/)
    expect(readdirSync(dir).filter((n) => n === 'twice')).toEqual([])
    const folder = await f.create(dir, twice, most)
    const said = json(join(folder, 'approval.json'))
    expect(said).toMatchObject({ rent: { limit: most, rentals: { '4-caption': { model: CAPTION_RENTAL.model, then: 'delete' }, '7-train': { then: 'hold' }, '8-test': { use: 'step:7-train' } } } })
    expect(json(approvalCopy(data(), folder))).toEqual({ version: 1, folder, at: NOW, rent: said.rent })
  })

  it('can only be made, started and looked after by the installed launcher', async () => {
    const folder = await flow().create(dir, WORK, 5)
    const other = flow({ rent: () => false })
    await expect(other.create(join(dir, 'b'), WORK, 5)).rejects.toThrow(/Only the installed launcher/)
    expect(await other.send(folder, { request: 'start' })).toMatch(/Only the installed launcher/)
    expect(await other.tend(folder)).toMatch(/Only the installed launcher/)
    expect(starts).toEqual([])
    const local = await other.create(dir, LOCAL)
    expect(await other.send(local, { request: 'start' })).toBeNull()
    expect(starts).toEqual([['--data', data(), '--folder', local]])
  })

  it('leaves nothing behind when it cannot be made', async () => {
    const f = flow()
    mkdirSync(join(data(), 'flow'), { recursive: true })
    // (the folder of the copies cannot be made)
    writeFileSync(join(data(), 'flow', 'approvals'), 'in the way')
    await expect(f.create(dir, WORK, 5)).rejects.toThrow()
    expect(existsSync(join(dir, 'mira'))).toBe(false)
    expect(await f.runs()).toEqual([])
  })

  it('tells the runner that it may rent', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK, 5)
    expect(await f.send(folder, { request: 'start' })).toBeNull()
    expect(starts).toEqual([['--data', data(), '--folder', folder, '--rent']])
  })
})

describe('another workflow', () => {
  it('rents nothing while one still has a machine, or may have', async () => {
    const f = flow()
    const first = await f.create(dir, { ...WORK, name: 'first' }, 5)
    const second = await f.create(dir, { ...WORK, name: 'second' }, 5)
    const local = await f.create(dir, LOCAL)
    const start = async (folder: string): Promise<string | null> => {
      runner = null
      return f.send(folder, { request: 'start' })
    }
    // whatever the state says, closed too, and also when it cannot be read
    for (const status of ['failed', 'stopped', 'done', 'closed'] as const) {
      setState(first, (s) => (s.status = status))
      job(first, rental('running'), 'started')
      expect(await start(second), status).toMatch(/^The workflow first still has the rented RTX 4090 \(instance 5\).*\$16\.80 per day.*End it first\.$/)
      job(first, rental('unclear'), 'asked')
      expect(await start(second), status).toMatch(/^It is not known whether the workflow first rented/)
    }
    writeFileSync(join(first, 'state.json'), '{')
    expect(await start(second)).toMatch(/^It is not known/)
    // one on this PC is in nobody's way
    setState(first, (s) => (s.status = 'closed'))
    expect(await start(local)).toBeNull()
    // the first one may always be ended
    runner = null
    expect(await f.send(first, { request: 'close' })).toBeNull()

    setState(first, (s) => (s.status = 'failed'))
    writeFileSync(join(first, 'steps', '7-train', 'job.json'), '{')
    expect(await start(second)).toMatch(/^It cannot be read whether the workflow first still has/)
    setState(first, (s) => (s.status = 'closed'))
    expect(await start(second)).toBeNull()
    for (const over of ['stopped', 'deleted', 'none'] as const) {
      setState(first, (s) => (s.status = 'closed'))
      job(first, rental(over, over === 'none' ? { startedAt: null } : {}))
      expect(await start(second), over).toBeNull()
    }
  })

  it('finds a machine that only the spending record still knows', async () => {
    const f = flow()
    const first = await f.create(dir, { ...WORK, name: 'first' }, 5)
    const second = await f.create(dir, { ...WORK, name: 'second' }, 5)
    appendFileSync(join(first, 'spend.jsonl'), JSON.stringify({ at: 1, note: { rental: rental('running'), step: '7-train', outs: ['steps/7-train'], at: 1, hours: 4, price: 0.7, settledAt: null } }) + '\n')
    expect(await f.send(second, { request: 'start' })).toMatch(/still has the rented RTX 4090/)
  })
})

describe('a workflow whose files are damaged or lost', () => {
  const spent = (r: Rental): string => `${JSON.stringify({ at: 1, note: { rental: r, step: '7-train', outs: ['steps/7-train'], at: 1, hours: 4, price: 0.7, settledAt: null } })}\n`
  const two = async (f: Flow): Promise<string[]> => [await f.create(dir, { ...WORK, name: 'first' }, 5), await f.create(dir, { ...WORK, name: 'second' }, 5)]

  it('keeps every other one from renting while it may have a machine, and says how to go on', async () => {
    const f = flow()
    const [first, second] = await two(f)
    const local = await f.create(dir, LOCAL)
    writeFileSync(join(first, 'workflow.json'), '{')
    const start = (folder = second): Promise<string | null> => ((runner = null), f.send(folder, { request: 'start' }))
    writeFileSync(join(first, 'spend.jsonl'), spent(rental('running')))
    const no = await start()
    expect(no).toMatch(/^The files of the workflow first are damaged, and it still has the rented RTX 4090 \(instance 5\).*\$16\.80 per day/)
    expect(no).toContain(`Rentals page, then move the folder ${first} somewhere else or delete it.`)
    expect(await start(local)).toBeNull()
    writeFileSync(join(first, 'spend.jsonl'), 'rubbish\n\n')
    expect(await start()).toMatch(/cannot be read whether it still has a rented machine/)
    rmSync(join(first, 'spend.jsonl'))
    mkdirSync(join(first, 'ends', '1'), { recursive: true })
    expect(await start()).toMatch(/cannot be read whether it still has a rented machine/)
    rmSync(join(first, 'ends'), { recursive: true })
    writeFileSync(join(first, 'ends'), 'no folder')
    expect(await start()).toMatch(/cannot be read whether it still has a rented machine/)
    runner = null
    expect((await f.leftRentals()).map((l) => [l.name, l.state])).toEqual([['first', 'broken']])
    // the way out
    rmSync(first, { recursive: true })
    expect(await start()).toBeNull()
  })

  it('one that lost its state and its record blocks too, and its money is not known', async () => {
    const f = flow()
    const [first, second] = await two(f)
    const w = readWorkflow(json(join(first, 'workflow.json')))!
    expect(await f.money(first, w, null, false)).toMatchObject({ known: true, error: null })
    mkdirSync(join(first, 'jobs'))
    writeFileSync(join(first, 'jobs', '7-train.check.json'), '{}')
    expect(await f.send(second, { request: 'start' })).toBeNull()
    runner = null
    writeFileSync(join(first, 'jobs', '7-train.json'), '{}')
    expect(await f.send(second, { request: 'start' })).toMatch(/^It is not known which machines the workflow first rented.*Rentals page, then move the folder/)
    expect(await f.money(first, w, null, false)).toMatchObject({ known: false, error: expect.stringMatching(/cannot be read any more/) as string })
    expect((await f.leftRentals()).map((l) => [l.name, l.state])).toEqual([['first', 'broken']])
    // with the record its machine is known, and a runner ends it
    writeFileSync(join(first, 'spend.jsonl'), spent(rental('running')))
    expect(await f.leftRentals()).toMatchObject([{ name: 'first', state: 'left', toEnd: true }])
    expect(await f.money(first, w, null, false)).toMatchObject({ known: true, rentals: [{ instance: 5 }] })
    writeFileSync(join(first, 'spend.jsonl'), `rubbish\n${spent(rental('running'))}`)
    expect(await f.money(first, w, null, false)).toMatchObject({ known: false, rentals: [{ instance: 5 }] })
    // the window shows it as failed, not as one that was never started
    expect((await loadRun(first))!.damaged).toBe(true)
    expect((await loadRun(second))!.damaged).toBe(false)
  })

  it('a runner that only ends machines there is no permission to go on', async () => {
    const f = flow()
    const [first, second] = await two(f)
    setState(first, (s) => (s.status = 'failed'))
    job(first, rental('running'), 'started')
    setState(second, (s) => (s.status = 'stopped'))
    runner = { pid: 1, version: '1', folder: second, apps: [], endsOnly: true }
    expect(await f.send(second, { request: 'resume' })).toMatch(/^The workflow first still has the rented/)
    expect(readdirSync(join(second, 'requests'))).toEqual([])
    expect(await f.send(second, { request: 'stop' })).toBeNull()
    // one that is at work was allowed before
    runner = { pid: 1, version: '1', folder: second, apps: [] }
    expect(await f.send(second, { request: 'resume' })).toBeNull()
  })

  it('"none left" is never shown beside a machine that is there', async () => {
    const f = flow()
    const [first] = await two(f)
    const w = readWorkflow(json(join(first, 'workflow.json')))!
    const s = newState(w)
    s.look = { at: NOW, sure: true, left: [], why: null }
    expect(await f.money(first, w, s, false)).toMatchObject({ look: { sure: true } })
    job(first, rental('running'), 'started')
    expect(await f.money(first, w, s, false)).toMatchObject({ look: null })
    // nor when it cannot be told whether there is one
    writeFileSync(join(first, 'steps', '7-train', 'job.json'), '{')
    expect(await f.money(first, w, s, false)).toMatchObject({ look: null, unread: ['steps/7-train'], rentals: [] })
    rmSync(join(first, 'steps'), { recursive: true })
    expect(await f.money(first, w, s, false)).toMatchObject({ look: { sure: true } })
    writeFileSync(join(first, 'spend.jsonl'), 'rubbish\n\n')
    expect(await f.money(first, w, s, false)).toMatchObject({ look: null, known: false, unread: [] })
    // one that is not sure is shown as it is
    s.look = { at: NOW, sure: false, left: [], why: 'x' }
    expect(await f.money(first, w, s, false)).toMatchObject({ look: { sure: false } })
  })

  it('of one that was cut off, only what nobody works on is to be ended', async () => {
    const f = flow()
    const [first] = await two(f)
    const working = (more: (s: RunState) => void = () => undefined): void =>
      setState(first, (s) => {
        s.status = 'working'
        s.handled = ['a', 'b']
        Object.assign(s.steps['1-collect'], { state: 'done', attempt: 1, out: 'steps/1-collect' })
        Object.assign(s.steps['7-train'], { state: 'running', attempt: 1, out: 'steps/7-train' })
        s.step = '7-train'
        more(s)
      })
    working()
    job(first, rental('running'), 'started')
    expect(await f.leftRentals()).toMatchObject([{ state: 'interrupted', toEnd: false, offline: false, mark: 'b' }])
    // held for a step that nobody comes to
    working((s) => (s.look = { at: NOW, sure: false, left: [], why: 'vast.ai could not be reached.' }))
    job(first, rental('running', { held: true }))
    expect(await f.leftRentals()).toMatchObject([{ state: 'interrupted', toEnd: true, offline: true }])
  })

  it('a machine that a stopped training handed over is to be ended', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK, 5)
    setState(folder, (s) => {
      Object.assign(s, { status: 'working', wanted: 'stop', step: '7-train' })
      Object.assign(s.steps['1-collect'], { state: 'done', attempt: 1, out: 'steps/1-collect' })
      Object.assign(s.steps['7-train'], { state: 'running', attempt: 1, out: 'steps/7-train' })
    })
    job(folder, rental('running', { held: true }))
    writeFileSync(join(folder, 'steps', '7-train', 'STOP'), '')
    expect(await f.leftRentals()).toMatchObject([{ state: 'interrupted', toEnd: true, notes: [{ rental: { state: 'running', held: true } }] }])
  })
})

describe('machines that were left behind', () => {
  it('are found whatever became of the workflow, and handed to a runner that only ends them', async () => {
    const f = flow()
    const a = await f.create(dir, { ...WORK, name: 'a' }, 5)
    const b = await f.create(dir, { ...WORK, name: 'b' }, 5)
    const c = await f.create(dir, { ...WORK, name: 'c' }, 5)
    const d = await f.create(dir, { ...WORK, name: 'd' }, 5)
    const e = await f.create(dir, { ...WORK, name: 'e' }, 5)
    await f.create(dir, LOCAL)
    expect(await f.leftRentals()).toEqual([])
    job(a, rental('running', { held: true }))
    setState(a, (s) => (s.status = 'closed'))
    job(b, rental('running'), 'started')
    setState(b, (s) => (s.status = 'working'))
    job(c, rental('running'), 'started')
    writeFileSync(join(c, 'state.json'), '{')
    job(d, rental('deleted'))
    setState(d, (s) => (s.status = 'done'))
    const note = (await f.leftRentals()).find((l) => l.name === 'a')!.notes[0]
    writeFileSync(join(e, 'spend.jsonl'), JSON.stringify({ at: 1, note }) + '\n')
    writeFileSync(join(e, 'workflow.json'), '{')
    expect((await f.leftRentals()).map((l) => [l.name, l.state])).toEqual([['a', 'left'], ['b', 'interrupted'], ['c', 'left'], ['e', 'broken']])
    // one whose job.json cannot be read, and of which nothing else is known
    writeFileSync(join(d, 'steps', '7-train', 'job.json'), '{')
    const broken = (await f.leftRentals()).find((l) => l.name === 'd')!
    expect(broken.state).toBe('broken')
    expect(leftNotice(broken, 'now')).toEqual({ title: 'd may have a rented machine', body: expect.stringMatching(/^It cannot be read from its files\./) as string })
    setState(d, (s) => (s.status = 'closed'))
    // a runner is at work on one of them; with one that does not answer nothing can be said
    runner = { pid: 1, version: '1', folder: a, apps: [] }
    expect((await f.leftRentals()).map((l) => l.name)).toEqual(['b', 'c', 'e'])
    expect(await f.tend(c)).toMatch(/Another workflow is running/)
    runner = 'unknown'
    expect(await f.leftRentals()).toEqual([])
    expect(await f.tend(c)).toMatch(/does not answer/)
    runner = null
    expect(await f.tend(c)).toBeNull()
    expect(starts).toEqual([['--data', data(), '--folder', c, '--rent', '--ends-only']])
    expect(readdirSync(join(c, 'requests'))).toEqual([])
    const idle = f.idle(c, 5)
    runner = null
    await idle
    // one whose runner ended at once did its work
    expect(await flow({ start: () => ({ exited: Promise.resolve(0) }) }).tend(a)).toBeNull()
    expect(await flow({ isBusy: () => true }).tend(a)).toMatch(/^Wait until/)
  })
})

describe('the notice of a machine that was left behind', () => {
  const left = (state: LeftRental['state'], r = rental('running')): LeftRental => ({
    folder: 'D:\\x', name: 'mira', state, toEnd: state === 'left', offline: false, mark: 'a', notes: [{ rental: r, step: '7-train', outs: [], at: 1, hours: 4, price: 0.7, settledAt: null }]
  })

  it('names the machine and what it costs per day', () => {
    expect(leftNotice(left('left'), 'now')).toEqual({ title: 'mira has a rented machine', body: expect.stringMatching(/^The RTX 4090 \(instance 5\) on vast\.ai is not ended, .*\$16\.80 per day\. It is being ended now\.$/) as string })
    expect(leftNotice(left('interrupted'), 'now').body).toMatch(/Resume, stop or close the workflow\.$/)
    expect(leftNotice(left('broken'), 'now').body).toMatch(/end it on the Rentals page\.$/)
    expect(leftNotice(left('left', rental('unclear')), 'tried').body).toMatch(/^It is not known whether vast\.ai rented a machine with the label rulz-trainer-1a2b3c4d\./)
  })

  it('comes once, tells the truth when nothing can be started, and each workflow is tried again', async () => {
    let now: LeftRental[] = [left('left')]
    let no: string | null = 'Another workflow is running.'
    const told: string[] = []
    const tended: string[] = []
    const d: TenderDeps = {
      left: () => Promise.resolve(now),
      tend: (folder) => {
        tended.push(folder)
        return Promise.resolve(no)
      },
      idle: () => Promise.resolve(), notify: (n) => void told.push(n.body), log: () => undefined
    }
    const t = new RentalTender(d)
    await t.tick()
    await t.tick()
    expect(told).toEqual([expect.stringMatching(/It cannot be ended now: Another workflow is running\. The launcher tries again/)])
    no = null
    await t.tick()
    expect(told.slice(1)).toEqual([expect.stringMatching(/being ended now\.$/), expect.stringMatching(/Open Workflows, or the Rentals page\.$/)])
    await t.tick()
    expect([told.length, tended.length]).toEqual([3, 4])
    // one that was interrupted is looked at once, a broken one never
    now = [left('interrupted')]
    await t.tick()
    await t.tick()
    now = [left('broken')]
    await t.tick()
    expect([told.length, tended.length]).toEqual([5, 5])
    now = []
    await t.tick()
    expect(told).toHaveLength(5)
  })

  it('the held machine of one that was cut off is tried until it is ended, and one that is cut off again too', async () => {
    let now: LeftRental[] = [{ ...left('interrupted'), toEnd: true }]
    const told: string[] = []
    let tended = 0
    const t = new RentalTender({ left: () => Promise.resolve(now), tend: () => Promise.resolve((tended++, null)), idle: () => Promise.resolve(), notify: (n) => void told.push(n.body) })
    await t.tick()
    await t.tick()
    expect(tended).toBe(2)
    expect(told).toEqual([
      expect.stringMatching(/What nobody works on is being ended now\. Resume, stop or close the workflow\.$/),
      expect.stringMatching(/Ending it failed\. The launcher tries again until it is ended\./)
    ])
    // ended: what is left is the job of the step itself, which is looked at once
    now = [left('interrupted')]
    await t.tick()
    await t.tick()
    expect(tended).toBe(3)
    // resumed, and cut off again before anybody looked
    now = [{ ...left('interrupted'), mark: 'b' }]
    await t.tick()
    await t.tick()
    expect(tended).toBe(4)
    expect(told).toHaveLength(3)
  })

  it('is tried again sooner while vast.ai cannot be reached, and waits longer each time', async () => {
    vi.useFakeTimers()
    try {
      let now: LeftRental[] = [{ ...left('left'), offline: true }]
      let tended = 0
      const t = new RentalTender({ left: () => Promise.resolve(now), tend: () => Promise.resolve((tended++, null)), idle: () => Promise.resolve(), notify: () => undefined, firstMs: 1, everyMs: 1000, soonMs: 100 })
      t.start()
      await vi.advanceTimersByTimeAsync(1)
      expect(tended).toBe(1)
      await vi.advanceTimersByTimeAsync(100)
      expect(tended).toBe(2)
      await vi.advanceTimersByTimeAsync(199)
      expect(tended).toBe(2)
      await vi.advanceTimersByTimeAsync(1)
      expect(tended).toBe(3)
      // any other reason: the usual time
      now = [left('left')]
      await vi.advanceTimersByTimeAsync(400)
      expect(tended).toBe(4)
      await vi.advanceTimersByTimeAsync(999)
      expect(tended).toBe(4)
      await vi.advanceTimersByTimeAsync(1)
      expect(tended).toBe(5)
      t.dispose()
    } finally {
      vi.useRealTimers()
    }
  })

  it('begins by itself, and stops with the launcher', async () => {
    let asked = 0
    const t = new RentalTender({ left: () => Promise.resolve((asked++, [])), tend: () => Promise.resolve(null), idle: () => Promise.resolve(), notify: () => undefined, firstMs: 1, everyMs: 1 })
    t.start()
    await expect.poll(() => asked).toBeGreaterThan(1)
    t.dispose()
    await new Promise((r) => setTimeout(r, 20))
    const then = asked
    await new Promise((r) => setTimeout(r, 30))
    expect(asked).toBe(then)
  })
})

describe('what the Workflows window is given', () => {
  const service = (f: Flow): FlowService =>
    new FlowService({
      flow: f, settings: new FlowSettingsStore({ userData: data(), documents: join(dir, 'Documents') }), token: 'a'.repeat(32), gpus: async () => [], freeMb: async () => 1,
      jobApps: () => [], installed: () => null, isBusy: () => false, options: async () => ({ ok: {} }), pickFolder: async () => null, openPath: async () => '',
      launch: async () => undefined, log: () => undefined, now: () => NOW
    } as unknown as FlowServiceDeps)

  it('the limit, the money, the machines, the last look and the questions', async () => {
    const f = flow()
    const s = service(f)
    const folder = await f.create(dir, WORK, 5)
    const local = await f.create(dir, LOCAL)
    const money = async (of = folder): Promise<unknown> => {
      const r = await s.run(runIdOf(of))
      return 'ok' in r ? r.ok.money : r.error
    }
    expect(await money(local)).toBeUndefined()
    expect(await money()).toMatchObject({ limit: 5, limitError: null, spent: 0, committed: 0, known: true, rentals: [], questions: [], look: null })

    job(folder, rental('running', { held: true }))
    setState(folder, (x) => Object.assign(x, { status: 'failed', rentalError: 'The machine could not be ended.' }))
    const what = { key: KEY, label: 'rulz-trainer-1a2b3c4d', instance: 5, gpu: 'RTX 4090', perDay: 16.8 }
    expect(await money()).toMatchObject({
      spent: 1.2, committed: 2.45, error: 'The machine could not be ended.',
      rentals: [{ ...what, step: '7-train', state: 'running', pricePerHour: 0.7, diskPerDay: 0.5, spent: 1.2, worst: expect.closeTo(3.65, 6) as number, timerEndsAt: NOW + 3.5 * 3_600_000, held: true }],
      questions: [{ ask: 'end', ...what }, { ask: 'delete-anyway', ...what }]
    })
    // nothing can be answered while a runner is at work
    runner = { pid: 1, version: '1', folder, apps: [] }
    expect(await money()).toMatchObject({ questions: [] })
    runner = null
    job(folder, rental('unclear'), 'asked')
    expect(await money()).toMatchObject({ rentals: [{ state: 'unclear', instance: null, worst: 3.65 }], questions: [{ ask: 'end' }, { ask: 'dismiss', instance: null }] })
    job(folder, rental('deleted'))
    expect(await money()).toMatchObject({ rentals: [{ state: 'deleted', perDay: 0 }], questions: [] })
    // what cannot be read is said, and never counted as nothing
    writeFileSync(join(folder, 'steps', '7-train', 'job.json'), '{')
    expect(await money()).toMatchObject({ known: false, unread: ['steps/7-train'] })
    rmSync(approvalCopy(data(), folder))
    expect(await money()).toMatchObject({ limit: null, limitError: expect.stringMatching(/nothing is rented/) as string })
  })

  it('the list says which run still has something about a machine, and what', async () => {
    const f = flow()
    const s = service(f)
    const folder = await f.create(dir, WORK, 5)
    await f.create(dir, LOCAL)
    const machine = async (): Promise<unknown> => (await s.overview()).runs.find((r) => r.name === 'mira')!.machine
    expect(await machine()).toBeUndefined()
    for (const status of ['failed', 'stopped', 'done', 'closed'] as const) {
      setState(folder, (x) => (x.status = status))
      job(folder, rental('stopped'))
      // (one that is over is not read again: its machine is in the state)
      if (status === 'done' || status === 'closed') setState(folder, (x) => Object.assign(x, { status, rentals: [{ rental: rental('stopped'), at: NOW, step: '7-train', outs: [], hours: 4, price: 0.7, settledAt: NOW }] }))
      expect(await machine(), status).toBe('left')
    }
    setState(folder, (x) => (x.status = 'failed'))
    job(folder, rental('unclear'), 'asked')
    expect(await machine()).toBe('unclear')
    writeFileSync(join(folder, 'steps', '7-train', 'job.json'), '{')
    expect(await machine()).toBe('unread')
    job(folder, rental('deleted'))
    expect(await machine()).toBeUndefined()
    // vast.ai still lists one: also when every step is done
    const look = { at: NOW, sure: true, left: [{ key: KEY, instance: 5, label: 'a', gpu: 'RTX 4090', status: 'running', billing: true, perDay: 1 }], why: null }
    setState(folder, (x) => Object.assign(x, { status: 'done', look }))
    expect(await machine()).toBe('left')
    // closed the plain way with one that was deleted and is still listed as stopped: nobody was told
    const deleted = [{ rental: rental('deleted'), at: NOW, step: '7-train', outs: [], hours: 4, price: 0.7, settledAt: NOW }]
    setState(folder, (x) => Object.assign(x, { status: 'closed', look, rentals: deleted }))
    expect(await machine()).toBe('left')
    // (sure is changed too: two saves of one size in the same moment look the same to the window's cache)
    setState(folder, (x) => Object.assign(x, { status: 'closed', look: { ...look, sure: false, at: NOW - 25 * 3_600_000 }, rentals: deleted }))
    expect(await machine(), 'a day later').toBe('closed-left')
    // closed anyway: the user saw it, so it is only a quiet word
    setState(folder, (x) => Object.assign(x, { status: 'closed', after: 'closed', rentalError: 'vast.ai still lists it.', look, rentals: deleted }))
    expect(await machine()).toBe('closed-left')
    setState(folder, (x) => Object.assign(x, { status: 'closed', rentals: deleted }))
    expect(await machine()).toBeUndefined()
    rmSync(join(folder, 'steps'), { recursive: true })
    setState(folder, (x) => {
      Object.assign(x, { status: 'failed', step: '7-train' })
      Object.assign(x.steps['7-train'], { state: 'failed', error: { code: 'no-offer', message: 'None.' } })
    })
    expect(await machine()).toBe('none-found')
    // while a runner works on it only that it is ending its machine
    runner = { pid: 1, version: '1', folder, apps: [] }
    expect(await machine()).toBeUndefined()
    setState(folder, (x) => Object.assign(x, { status: 'working', after: 'stopped' }))
    expect(await machine()).toBe('ending')
  })

  it('when a machine was known to be stopped, and nothing before that', async () => {
    const f = flow()
    const s = service(f)
    const folder = await f.create(dir, WORK, 5)
    const first = async (): Promise<unknown> => {
      const r = await s.run(runIdOf(folder))
      return 'ok' in r ? r.ok.money?.rentals[0] : r.error
    }
    setState(folder, (x) => (x.status = 'failed'))
    job(folder, rental('running'), 'started')
    expect(await first()).toMatchObject({ endedAt: null })
    job(folder, rental('stopped'))
    expect(await first()).toMatchObject({ endedAt: NOW, deletedAt: null, perDay: 0.5 })
    // deleted three hours after that: the first time stays, and is not the time of the deletion
    const file = join(folder, 'steps', '7-train', 'job.json')
    const seen = (settledAt: number): void => setState(folder, (x) => Object.assign(x, { status: 'failed', rentals: [{ rental: rental('stopped'), at: settledAt, step: '7-train', outs: [], hours: 4, price: 0.7, settledAt }] }))
    seen(NOW - 3 * 3_600_000)
    job(folder, rental('deleted'))
    utimesSync(file, NOW / 1000, NOW / 1000)
    expect(await first()).toMatchObject({ state: 'deleted', endedAt: NOW - 3 * 3_600_000, deletedAt: null })
    // stopped and deleted by one command
    seen(NOW - 60_000)
    expect(await first()).toMatchObject({ endedAt: NOW - 60_000, deletedAt: NOW })
  })

  it('that what a workflow was doing is lost', async () => {
    const f = flow()
    const s = service(f)
    const folder = await f.create(dir, WORK, 5)
    const view = async (): Promise<unknown> => {
      const r = await s.run(runIdOf(folder))
      return 'ok' in r ? r.ok : r.error
    }
    expect(await view()).not.toHaveProperty('lost')
    job(folder, rental('stopped'))
    writeFileSync(join(folder, 'state.json'), '{')
    expect(await view()).toMatchObject({ lost: true, shown: 'failed', money: { questions: [], error: expect.stringMatching(/cannot be read any more/) as string } })
  })

  it('whether this launcher may rent, in a sentence', async () => {
    expect(await service(flow()).facts()).toMatchObject({ noRent: null })
    expect(await service(flow({ rent: () => false })).facts()).toMatchObject({ noRent: expect.stringMatching(/^Only the installed launcher/) as string })
  })

  it('a workflow made from its draft, with the limit; a later draft of it has none', async () => {
    const f = flow()
    const s = service(f)
    const folder = await f.create(dir, WORK, 5)
    const again = await s.draftFrom(runIdOf(folder))
    if ('error' in again) throw new Error(again.error)
    expect(again.ok).not.toHaveProperty('limit')
    expect(JSON.stringify(again.ok)).not.toMatch(/"mostCost":[^0]/)
    const workflow = { ...(again.ok as { workflow: object }).workflow, name: 'second' }
    expect(await s.create({ workflow, limit: '7' })).toEqual({ error: 'The limit for vast.ai is not a number.' })
    expect(await s.create({ workflow })).toEqual({ error: expect.stringMatching(/^Type how much/) as string })
  })
})
