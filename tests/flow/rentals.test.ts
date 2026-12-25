import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import type * as Fs from 'node:fs'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { openNote } from '@shared/flow/rentals'
import type { RunState } from '@shared/flow/run'
import { mayHaveRented, readRentals, wasBegun } from '../../src/runner/ledger'
import { EIGHT, RENTAL, rented, World } from './world'

// (in memory: thousands of small writes would slow down every other test file. service.test.ts and real.test.ts use the disk)
vi.mock('node:fs', async (real) => (await import('./memoryFs')).memoryFs(await real<typeof Fs>()))

let w: World
afterEach(() => w?.remove())

async function click(request: string, more: object = {}): Promise<RunState> {
  w.ask({ request, ...more })
  return (await w.engine()).state!
}
/** The commands that were started, such as "run train". */
const starts = (): string[] => w.starts.map((a) => `${a[0]} ${a[2]}`)
const runs = (kind: string): number => starts().filter((s) => s === `run ${kind}`).length
const asked = (file: string): { where: { rental: Record<string, unknown> }; settings: Record<string, unknown> } => w.json('jobs', file)
const ends = (n: number): { settings: { then: string; rentals: { key: string; steps: string[] }[] } } => w.json('ends', `${n}.json`)
const note = (s = w.state()!): NonNullable<RunState['rentals']>[number] => s.rentals![s.rentals!.length - 1]
/** What the window would send for the last machine. */
const about = (how: string, more: object = {}): object => ({ how, key: note().rental.key, label: note().rental.label, instance: note().rental.instance, ...more })
/** The user does something once the training is on its machine. */
const onceItRuns = (act: () => void, after = 20_000): (() => boolean) => {
  let from: number | null = null
  let did = false
  return () => {
    from ??= note2()?.state === 'running' ? w.now : null
    if (!did && from !== null && w.now - from >= after) {
      did = true
      act()
    }
    return false
  }
}
const note2 = (): NonNullable<RunState['rentals']>[number]['rental'] | undefined => w.state()?.rentals?.at(-1)?.rental

describe('a training and its test on one rented machine', () => {
  it('rents once, hands the machine on, and deletes it', async () => {
    w = new World(rented(), 5)
    // (a card of this PC is not looked at)
    w.cards = null
    w.plans = { 'check train': [{ needs: { vramMb: 90_000, diskMb: 0 } }] }
    const s = await click('start')
    expect(s.status).toBe('done')
    expect(w.vast.rented).toHaveLength(1)
    expect(w.vast.machines).toEqual([])
    expect(runs('rental-end')).toBe(0)
    // the start key is known only once the training is through
    expect(asked('8-test.check.json').where).toEqual({ place: 'vast', rental: { use: 'later', then: 'delete' } })
    expect(asked('8-test.json').where).toEqual({ place: 'vast', rental: { use: note(s).rental.key, then: 'delete' } })
    expect(asked('7-train.json').where.rental).toEqual({ ...RENTAL, mostCost: 5 })
    expect(note(s)).toMatchObject({ step: '7-train', outs: ['steps/7-train', 'steps/8-test'], hours: 4, price: 0.7, rental: { state: 'deleted' } })
    expect(s.look).toMatchObject({ sure: true, left: [], why: null })
    expect(w.events()).toContain('No rentals of this workflow are left on vast.ai.')
    expect(w.events().at(-1)).toBe('The workflow is done.')
    expect(s).not.toHaveProperty('after')
    expect(s).not.toHaveProperty('rentalError')
  })

  it('writes every change into the spending record, which brings back what the state lost', async () => {
    w = new World(rented('stop'), 5)
    expect((await click('start')).status).toBe('done')
    const lines = readFileSync(w.path('spend.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l) as { spent: number; committed: number; note: { rental: { state: string } } })
    expect(lines.map((l) => l.note.rental.state)).toEqual(expect.arrayContaining(['running', 'stopped']))
    expect(lines.at(-1)!.committed).toBe(0)
    expect(lines.at(-1)!.spent).toBeGreaterThan(0.5)
    rmSync(w.path('steps', '7-train', 'job.json'))
    w.change((s) => void delete s.rentals)
    await click('rental', { how: 'end', key: `rulz-flow-${'0'.repeat(16)}`, label: 'x', instance: 5 })
    expect(note()).toMatchObject({ rental: { state: 'stopped' }, step: '7-train' })
  })

  it('pauses only after the test that uses the machine', async () => {
    w = new World(rented(), 5)
    w.ask({ request: 'start' })
    const { state } = await w.engine(Infinity, onceItRuns(() => w.ask({ request: 'pause' })))
    expect(state!.status).toBe('done')
    expect(w.vast.rented).toHaveLength(1)
  })

  it('needs the installed launcher, and an app that can end what it rents', async () => {
    w = new World(rented(), 5)
    w.mayRent = false
    expect((await click('start')).steps['7-train'].error?.message).toMatch(/only the installed launcher/)
    w.remove()
    w = new World(rented(), 5)
    // (the app of this world has it only when it may rent)
    w.missing = { trainer: 'Update App trainer first.' }
    expect((await click('start')).steps['7-train'].error?.message).toMatch(/^Update/)
    expect(starts().filter((s) => s.startsWith('run'))).toEqual([])
  })

  it('never captions there', async () => {
    const steps = EIGHT.steps.filter((s) => ['1-collect', '3-prepare', '4-caption'].includes(s.id)).map((s) => (s.id === '4-caption' ? { ...s, where: { place: 'vast', rental: { ...RENTAL, then: 'delete' } } } : s))
    w = new World({ ...EIGHT, steps })
    w.mayRent = true
    expect((await click('start')).steps['4-caption'].error).toMatchObject({ code: 'over-limit', message: expect.stringMatching(/cannot use for it yet/) as string })
  })
})

describe('the limit', () => {
  it('nothing is rented unless both records say the same of this very workflow', async () => {
    const cases: [string, () => void, RegExp][] = [
      ['no copy', () => (w.copy = undefined), /no record of what you approved/],
      ['another limit in the folder', () => writeFileSync(w.path('approval.json'), JSON.stringify({ ...w.json('approval.json'), rent: { ...(w.copy as { rent: object }).rent, limit: 500 } })), /not the one you approved/],
      ['a damaged approval', () => writeFileSync(w.path('approval.json'), '{'), /cannot be read/],
      ['no approval', () => rmSync(w.path('approval.json')), /cannot be read/],
      ['another workflow', () => {
        const rent = structuredClone((w.copy as { rent: { rentals: Record<string, { hours: number }> } }).rent)
        rent.rentals['7-train'].hours = 2
        w.copy = { ...(w.copy as object), rent }
        writeFileSync(w.path('approval.json'), JSON.stringify(w.copy))
      }, /not the one you approved/]
    ]
    for (const [name, act, why] of cases) {
      w = new World(rented(), 5)
      act()
      const s = await click('start')
      expect(s.status, name).toBe('failed')
      expect(s.steps['7-train'].error, name).toMatchObject({ code: 'over-limit', message: expect.stringMatching(why) as string })
      expect(starts().filter((x) => x.startsWith('run')), name).toEqual([])
      w.remove()
    }
  })

  it('is asked again before every start, also after a crash and in the middle of a workflow', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ crash: 'running' }, {}] }
    expect((await click('start')).status).toBe('done')
    expect(runs('train')).toBe(2)
    // (its own machine counts too: whatever is rented after this must fit beside it)
    expect(asked('7-train.json').where.rental.mostCost).toBeCloseTo(5 - (0.7 * 4.5 + 0.5), 2)
    w.remove()

    w = new World(rented(), 5)
    w.ask({ request: 'start' })
    w.dieAt = (what) => what === 'start' && w.state()?.steps['1-collect'].state === 'done'
    await w.engine()
    w.copy = undefined
    expect((await click('resume')).steps['7-train'].error?.message).toMatch(/no record/)
    expect(runs('train')).toBe(0)
  })

  it('counts what earlier machines cost, deleted ones too', async () => {
    w = new World(rented('delete', 'delete', { hours: 1 }), 4)
    // (0.8 an hour for 1.5 hours and the traffic: 1.70 at most each)
    expect((await click('start')).status).toBe('done')
    const cost = (): number => 4 - (asked(`7-train${w.state()!.steps['7-train'].attempt > 1 ? `-${w.state()!.steps['7-train'].attempt}` : ''}.json`).where.rental.mostCost as number)
    expect(cost()).toBe(0)
    let before = 0
    for (let n = 2; n <= 5; n++) {
      const s = await click('rerun', { step: '7-train', settings: null })
      expect(s.status, String(n)).toBe('done')
      expect(cost(), String(n)).toBeGreaterThan(before + 0.5)
      before = cost()
    }
    const s = await click('rerun', { step: '7-train', settings: null })
    expect(s.status).toBe('failed')
    expect(s.steps['7-train'].error).toMatchObject({ code: 'over-limit', message: expect.stringMatching(/may cost \$1\.70, and \$1\.\d\d of your limit of \$4\.00 is left/) as string })
    expect(w.vast.rented).toHaveLength(5)
  })
})

// (half an hour of the pretend clock is thousands of looks)
describe('Stop and Close', { timeout: 60_000 }, () => {
  const stopIt = async (request = 'stop'): Promise<RunState> => {
    w.ask({ request: 'start' })
    return (await w.engine(Infinity, onceItRuns(() => w.ask({ request })))).state!
  }

  it('gives a step with a machine 30 minutes, and then deletes the machine as approved', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ longMs: 3_600_000, slowStop: 25 * 60_000 }] }
    const s = await stopIt()
    expect(s.status).toBe('stopped')
    expect(w.ended).toEqual([])
    expect(ends(1).settings).toEqual({ then: 'delete', rentals: [{ key: note(s).rental.key, steps: [w.path('steps', '7-train')] }] })
    expect(w.vast.machines).toEqual([])
    // the last word comes after the machine
    expect(w.events().at(-1)).toBe('Stopped.')
    // and Resume rents another one for the rest
    w.plans = {}
    expect((await click('resume')).status).toBe('done')
    expect(w.vast.rented).toHaveLength(2)
  })

  it('one that does not stop in time is ended, and its machine by the runner', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ longMs: 3_600_000, slowStop: 90 * 60_000 }] }
    const s = await stopIt()
    expect(w.ended.length).toBeGreaterThan(0)
    expect(w.vast.billing()).toEqual([])
    expect(['stopped', 'failed']).toContain(s.status)
    expect(s.rentals!.filter(openNote)).toEqual([])
  })

  it('leaves a machine stopped when files are missing, and says which', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ longMs: 3_600_000 }], 'run rental-end': [{ missing: ['saves/0002.safetensors'] }] }
    const s = await stopIt('close')
    expect(s.status).toBe('closed')
    expect(s).not.toHaveProperty('rentalError')
    expect(w.vast.machines).toMatchObject([{ status: 'exited' }])
    expect(note(s)).toMatchObject({ rental: { state: 'stopped' }, missing: ['saves/0002.safetensors'], missingCount: 1 })
    expect(s.look).toMatchObject({ sure: true, left: [{ status: 'exited', billing: false, perDay: 0.5 }] })
    expect(w.events().join('\n')).toMatch(/One file of the RTX 4090 \(instance 501\) is not on this PC, so it was not deleted\./)
    expect(w.events().join('\n')).not.toMatch(/No rentals of this workflow are left/)

    // (the next runner still knows them)
    expect(note(await click('close'))).toMatchObject({ missing: ['saves/0002.safetensors'], missingCount: 1 })

    // Deleting it all the same is the user's own word, and names the machine.
    for (const wrong of [{ instance: 999 }, { label: 'other' }, { key: `rulz-flow-${'0'.repeat(16)}` }]) {
      await click('rental', about('delete-anyway', wrong))
      expect(w.events().at(-1)).toMatch(/not the one that was shown/)
      expect(w.vast.machines).toHaveLength(1)
    }
    const over = await click('rental', about('delete-anyway'))
    expect(ends(2).settings.then).toBe('delete-anyway')
    expect(over.status).toBe('closed')
    expect(over).not.toHaveProperty('asked')
    expect(w.vast.machines).toEqual([])
    expect(over.look).toMatchObject({ sure: true, left: [] })
    // (what is gone is not asked about again)
    await click('rental', about('delete-anyway'))
    expect(runs('rental-end')).toBe(2)
  })

  it('a stop that the app cannot carry out is one more try for the runner', async () => {
    w = new World(rented('hold'), 5)
    w.plans = { 'run train': [{ longMs: 3_600_000, stop: 'error' }] }
    const s = await stopIt()
    expect(w.vast.billing()).toEqual([])
    expect(s.status).toBe('failed')
    expect(s.rentals!.filter(openNote)).toEqual([])
  })
})

describe('a machine nobody uses any more', { timeout: 60_000 }, () => {
  it('is ended when the test fails, and the test is not made again without it', async () => {
    w = new World(rented(), 8)
    w.plans = { 'run lora-test': [{ error: 'failed' }, {}] }
    const s = await click('start')
    expect(s.status).toBe('failed')
    expect(s.steps['8-test'].error?.message).toBe('The app said no.')
    expect(ends(1).settings.then).toBe('delete')
    expect(w.vast.machines).toEqual([])
    await click('rerun', { step: '8-test', settings: null })
    expect(w.events().at(-1)).toMatch(/needs the machine of the training, which was ended/)
    expect((await click('resume')).steps['8-test'].error?.message).toMatch(/Make the training again/)
    expect((await click('rerun', { step: '7-train', settings: null })).status).toBe('done')
    expect(w.vast.rented).toHaveLength(2)
  })

  it('that cannot be ended makes the workflow fail, by name and price, whatever was done', async () => {
    w = new World(rented('hold', 'delete'), 8)
    w.plans = { 'run lora-test': [{ error: 'failed' }], 'run rental-end': [{ stuck: true }] }
    let s = await click('start')
    expect(s.status).toBe('failed')
    // the approved end, then a plain stop
    expect([ends(1).settings.then, ends(2).settings.then, runs('rental-end')]).toEqual(['delete', 'stop', 2])
    expect(s.rentalError).toMatch(/The rented RTX 4090 \(instance 501\) could not be ended, and costs \$16\.80 per day\..*vast\.ai did not stop the machine/)
    expect(s.after).toBe('failed')
    // nothing new is begun meanwhile
    await click('rerun', { step: '7-train', settings: null })
    expect(w.events().join('\n')).toMatch(/is not ended yet\. End it first/)
    s = await click('resume')
    expect(s.status).toBe('failed')
    expect(w.vast.rented).toHaveLength(1)
    // a plain close cannot either, and says so
    s = await click('close')
    expect([s.status, s.after]).toEqual(['failed', 'closed'])
    const before = runs('rental-end')
    s = await click('close', { anyway: true })
    expect(runs('rental-end')).toBeGreaterThan(before)
    expect([s.status, s.after]).toEqual(['closed', 'closed'])
    expect(s.rentalError).toMatch(/instance 501/)
    // and the launcher goes on with it, also then
    w.plans = {}
    w.options = { endsOnly: true }
    s = (await w.engine()).state!
    expect(s.status).toBe('closed')
    expect(s).not.toHaveProperty('rentalError')
    expect(w.vast.machines).toEqual([])
  })

  it('a rental-end that hangs, crashes or is told to wait is done again', async () => {
    const cases: [string, object[], number][] = [
      ['hangs', [{ hang: true }, {}], 2],
      ['crashes at the start', [{ crash: 'start' }, {}], 2],
      ['crashes after it did it', [{ crash: 'mid' }, {}], 2],
      ['crashes before its result', [{ crash: 'late' }], 1],
      ['is busy', [{ error: 'busy', retry: true }, { error: 'busy', retry: true }, {}], 3]
    ]
    for (const [name, plan, times] of cases) {
      w = new World(rented(), 8)
      w.plans = { 'run lora-test': [{ error: 'failed' }], 'run rental-end': plan }
      const s = await click('start')
      expect(s, name).not.toHaveProperty('rentalError')
      expect(s, name).not.toHaveProperty('end')
      expect(w.vast.billing(), name).toEqual([])
      expect(runs('rental-end'), name).toBe(times)
      expect(w.running('jobs'), name).toEqual([])
      w.remove()
    }
  })

  it('one that always hangs is given up in the end, and never more than one runs', async () => {
    w = new World(rented(), 8)
    w.plans = { 'run lora-test': [{ error: 'failed' }], 'run rental-end': [{ hang: true }] }
    const s = await click('start')
    expect(s.rentalError).toMatch(/instance 501.*did not answer in time/)
    expect(runs('rental-end')).toBe(2)
    expect(w.running('jobs')).toEqual([])
  })

  it('is believed to be ended only when vast.ai says so too', async () => {
    w = new World(rented(), 8)
    w.plans = { 'run lora-test': [{ error: 'failed' }], 'run rental-end': [{ lie: true }] }
    const s = await click('start')
    expect(s.look).toMatchObject({ sure: true, left: [{ instance: 501, status: 'running', billing: true, perDay: 16.8 }] })
    expect(s.rentalError).toMatch(/vast\.ai still lists the RTX 4090 \(instance 501\) as running, for \$16\.80 per day/)
    expect(w.events().join('\n')).not.toMatch(/No rentals/)
  })
})

describe('the last look', () => {
  it('that fails or is doubtful never says that nothing is left', async () => {
    for (const [name, act, why] of [
      ['no answer', () => (w.vast.down = true), /could not be reached/],
      ['another key', () => (w.vast.otherKey = true), /never saw the RTX 4090 \(instance 501\).*may use another key/]
    ] as [string, () => void, RegExp][]) {
      w = new World(rented(), 5)
      act()
      const s = await click('start')
      expect(s.status, name).toBe('done')
      expect(s.look, name).toMatchObject({ sure: false, left: [], why: expect.stringMatching(why) as string })
      expect(w.events().join('\n'), name).toMatch(/It is not certain what is left on vast\.ai/)
      expect(w.events().join('\n'), name).not.toMatch(/No rentals/)
      w.remove()
    }
  })

  it('a machine that vanished counts as gone only after two lists a minute apart, by a key that knew it', async () => {
    const gone = async (act: () => void): Promise<RunState> => {
      w = new World(rented(), 8)
      w.plans = { 'run lora-test': [{ error: 'failed' }], 'run rental-end': [{ stuck: true }] }
      expect((await click('start')).rentalError).toMatch(/instance 501/)
      w.vast.machines = []
      act()
      w.plans = { 'run rental-end': [{ error: 'failed' }] }
      return click('rental', about('end'))
    }
    let from = 0
    let s = await gone(() => (from = w.now))
    expect(note(s)).toMatchObject({ vanished: true, rental: { state: 'deleted' } })
    expect(w.now - from).toBeGreaterThanOrEqual(60_000)
    expect(w.events().join('\n')).toMatch(/vast\.ai does not list the RTX 4090 \(instance 501\) any more\. This workflow did not delete it\./)
    expect(s).not.toHaveProperty('rentalError')
    w.remove()
    s = await gone(() => (w.vast.otherKey = true))
    expect(openNote(note(s))).toBe(true)
    expect(s.rentalError).toMatch(/instance 501/)
    w.remove()
    s = await gone(() => (w.vast.down = true))
    expect(openNote(note(s))).toBe(true)
    expect(s.look?.sure).toBe(false)
  })
})

describe('a rent that was never answered', () => {
  it('is never sent again, until the user says that there is no such machine', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ answer: 'lost' }, {}] }
    let s = await click('start')
    expect(s.status).toBe('failed')
    expect(s.steps['7-train'].error?.code).toBe('rental-unclear')
    expect(s.rentalError).toMatch(/not known whether a machine with the label rulz-trainer-\w+ was rented/)
    expect(s.look?.sure).toBe(false)
    s = await click('resume')
    expect(s.steps['7-train'].error?.code).toBe('rental-unclear')
    expect(w.vast.rented).toEqual([])
    await click('rental', about('delete-anyway', { instance: 5 }))
    expect(w.events().join('\n')).toMatch(/not the one that was shown/)
    s = await click('rental', about('dismiss'))
    expect(note(s).rental.state).toBe('none')
    expect(s).not.toHaveProperty('rentalError')
    // (its own job.json still says that it was asked for: the word of the user counts)
    expect(w.json('steps', '7-train', 'job.json')).toMatchObject({ state: 'asked', rentals: [{ state: 'unclear' }] })
    w.plans = {}
    s = await click('resume')
    expect(s.status).toBe('done')
    expect(w.vast.rented).toHaveLength(1)
  })

  it('a machine that exists cannot be dismissed', async () => {
    w = new World(rented('delete'), 5)
    w.plans = { 'run train': [{ longMs: 3_600_000 }], 'run rental-end': [{ stuck: true }] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, onceItRuns(() => w.ask({ request: 'stop' })))
    await click('rental', about('dismiss', { instance: null }))
    expect(w.events().join('\n')).toMatch(/not the one that was shown/)
    expect(w.starts.map((a) => a[a.indexOf('--request') + 1]).filter((f) => f.includes('ends')).map((f) => (JSON.parse(readFileSync(f, 'utf8')) as { settings: { then: string } }).settings.then)).not.toContain('dismiss')
  })
})

describe('files that are damaged or gone', () => {
  it('a job.json that cannot be read: the machine is ended from the record, and no other one is rented', async () => {
    w = new World(rented('delete'), 8)
    w.plans = { 'run train': [{ badJob: true }] }
    let s = await click('start')
    expect(s.status).toBe('failed')
    expect(w.vast.billing()).toEqual([])
    expect(s.rentalError).toMatch(/cannot be read whether steps\/7-train still has a rented machine/)
    for (const request of ['resume', 'rerun']) await click(request, { step: '7-train', settings: null })
    expect(w.vast.rented).toHaveLength(1)
    s = await click('close')
    expect([s.status, s.steps['7-train'].unsure?.after]).toEqual(['failed', 'close'])
    expect((await click('close', { anyway: true })).status).toBe('closed')
  })

  it('a job.json that is gone while its machine runs: that one is ended before another is rented', async () => {
    w = new World(rented('delete'), 8)
    w.together = true
    w.plans = { 'run train': [{ longMs: 3_600_000 }, {}] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => note2()?.state === 'running')
    rmSync(w.path('steps', '7-train', 'job.json'))
    w.onTime = () => expect(w.vast.billing().length).toBeLessThan(2)
    const s = await click('resume')
    expect(s.status).toBe('done')
    expect(runs('rental-end')).toBe(1)
    expect(w.vast.rented).toHaveLength(2)
  })

  it('a state that cannot be read: every machine is ended, nothing is rented, and nothing is written over it', async () => {
    w = new World(rented('hold'), 8)
    w.together = true
    w.plans = { 'run train': [{ longMs: 3_600_000 }] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => note2()?.state === 'running')
    const saved = JSON.stringify(w.state())
    w.options = { lost: true }
    w.ask({ request: 'resume' })
    await w.engine()
    expect(w.vast.billing()).toEqual([])
    expect(w.vast.rented).toHaveLength(1)
    expect(JSON.stringify(w.state())).toBe(saved)
  })
})

describe('what is unknown, missing or contradicts itself', () => {
  /** A training that a runner left on its machine when it was ended. */
  async function cutOff(then: 'hold' | 'delete' = 'delete'): Promise<void> {
    w = new World(rented(then), 8)
    w.together = true
    w.plans = { 'run train': [{ longMs: 3_600_000 }] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => note2()?.state === 'running')
    expect(w.vast.billing()).toHaveLength(1)
  }

  it('without state.json every machine is ended, and nobody is told that nothing runs or that it was closed', async () => {
    for (const request of [null, 'stop', 'close', 'resume', 'start']) {
      await cutOff()
      w.loseState()
      const before = w.events().length
      if (request) w.ask({ request })
      else w.options = { endsOnly: true }
      await w.engine()
      expect(w.vast.billing(), String(request)).toEqual([])
      expect(w.vast.rented, String(request)).toHaveLength(1)
      expect(w.state()).toBeNull()
      const said = w.events().slice(before).join('\n')
      expect(said, String(request)).toMatch(/cannot be read any more, so its rented machines are ended/)
      expect(said, String(request)).not.toMatch(/^Stopped|was closed|Nothing is running|has not been started/m)
      w.remove()
    }
    w = new World(rented(), 5)
  })

  it('without state.json and the spending record nobody knows what it rented, and that is said', async () => {
    await cutOff()
    w.loseState()
    rmSync(w.path('spend.jsonl'))
    rmSync(w.path('steps', '7-train', 'job.json'))
    w.ask({ request: 'start' })
    await w.engine()
    expect(w.vast.rented).toHaveLength(1)
    expect(w.events().at(-1)).toMatch(/^It is not known which machines this workflow rented.*Rentals page/)
  })

  it('the spending record counts for a state that was only just made, too', async () => {
    await cutOff()
    w.ask({ request: 'stop' })
    await w.engine()
    const [line] = readFileSync(w.path('spend.jsonl'), 'utf8').trim().split('\n').slice(-1)
    w.remove()
    w = new World(rented('delete'), 4.2)
    writeFileSync(w.path('spend.jsonl'), `${line}\n`)
    w.asNew = true
    const s = await click('start')
    expect(s.steps['7-train'].error?.message).toMatch(/of your limit of \$4\.20 is left/)
    expect(w.vast.rented).toEqual([])
  })

  it('nothing is rented while the spending record cannot be read, and a line that was cut off is no damage', async () => {
    w = new World(rented('delete'), 8)
    writeFileSync(w.path('spend.jsonl'), 'rubbish\n{"at":1}\n')
    w.asNew = true
    expect((await click('start')).steps['7-train'].error).toMatchObject({ code: 'over-limit', message: expect.stringMatching(/spend\.jsonl\) cannot be read/) as string })
    expect(w.vast.rented).toEqual([])
    w.remove()
    await cutOff()
    writeFileSync(w.path('spend.jsonl'), `${readFileSync(w.path('spend.jsonl'), 'utf8')}{"at":5,"no`)
    expect((await click('stop')).status).toBe('stopped')
    // (its next runner wrote on, and the record is whole)
    w.plans = {}
    expect((await click('resume')).status).toBe('done')
    expect(w.vast.rented).toHaveLength(2)
  })

  it('a request that is not the approved one is never started', async () => {
    type Ask = { kind: string; workflow: string; input: { leaveOut: string[] }; settings: Record<string, unknown>; where: { rental: Record<string, unknown> } }
    const cases: [string, (r: Ask) => void][] = [
      ['kind', (r) => (r.kind = 'lora-test')], ['price', (r) => (r.where.rental.pricePerHour = 5)], ['hours', (r) => (r.where.rental.hours = 24)], ['what comes after', (r) => (r.where.rental.then = 'stop')],
      ['input', (r) => (r.input.leaveOut = ['0001'])], ['settings', (r) => (r.settings.name = 'other')], ['workflow', (r) => (r.workflow = 'other')]
    ]
    for (const [name, act] of cases) {
      w = new World(rented('delete'), 50)
      let did = false
      w.onTime = () => {
        if (did || !existsSync(w.path('jobs', '7-train.json'))) return
        did = true
        const r = asked('7-train.json') as unknown as Ask
        act(r)
        writeFileSync(w.path('jobs', '7-train.json'), JSON.stringify(r))
      }
      const s = await click('start')
      expect(did, name).toBe(true)
      expect(s.steps['7-train'].error, name).toMatchObject({ code: 'over-limit', message: expect.stringMatching(/not what you approved/) as string })
      expect([runs('train'), w.vast.rented.length], name).toEqual([0, 0])
      w.remove()
    }
    w = new World(rented(), 5)
  })

  it('a clock that was set back never makes what was spent less', async () => {
    await cutOff()
    await w.pass(1_800_000)
    w.ask({ request: 'resume' })
    const from = w.now
    await w.engine(Infinity, () => w.now - from > 120_000)
    const spent = async (): Promise<number> => (w.ask({ request: 'stop' }), (await w.engine()).state!.rentals![0].last!.spent)
    w.now -= 7 * 3_600_000
    expect(await spent()).toBeCloseTo(0.7 * 4.5 + 0.5, 3)
  })

  it('a folder that is there and cannot be listed is not an empty one', async () => {
    w = new World(rented('delete'), 8)
    writeFileSync(w.path('ends'), 'no folder')
    w.asNew = true
    const s = await click('start')
    w.asNew = false
    expect(s.steps['7-train'].error).toMatchObject({ code: 'over-limit', message: expect.stringMatching(/cannot be read whether something in the folder ends still has a rented machine, so nothing is rented/) as string })
    expect(w.vast.rented).toEqual([])
    expect(s).toMatchObject({ status: 'failed', unread: ['ends'], look: { sure: false } })
    expect(w.events()).not.toContain('No rentals of this workflow are left on vast.ai.')
    rmSync(w.path('ends'))
    expect((await click('resume')).status).toBe('done')
    for (const dir of ['steps', 'ends', 'jobs']) {
      w.remove()
      w = new World(rented('delete'), 8)
      rmSync(w.path(dir), { recursive: true, force: true })
      expect(readRentals(w.folder, w.workflow).unread, dir).toEqual([])
      expect(mayHaveRented(w.folder, w.workflow), dir).toBe(false)
      writeFileSync(w.path(dir), 'no folder')
      expect(readRentals(w.folder, w.workflow).unread, dir).toEqual([dir])
      // (and a state.json that is not there may have been lost)
      expect([mayHaveRented(w.folder, w.workflow), wasBegun(w.folder, w.workflow)], dir).toEqual([true, true])
    }
  })

  it('more than 20 machines are all ended, 20 at a time', async () => {
    await cutOff()
    const first = note()
    w.change((s) => {
      for (let n = 1; n < 45; n++) {
        const key = `rulz-flow-${n.toString(16).padStart(16, '0')}`
        const m = w.vast.rent(`rulz-trainer-${n}`, key, 0.7, 4 * 3_600_000)
        const r = { ...first.rental, key, label: m.label, instance: m.id }
        w.vast.sends.set(key, r)
        s.rentals!.push({ ...first, rental: r })
      }
    })
    expect(w.vast.billing()).toHaveLength(45)
    expect((await click('close')).status).toBe('closed')
    expect(w.vast.billing()).toEqual([])
    expect(runs('rental-end')).toBeGreaterThanOrEqual(3)
  })

  it('a status that does not tell makes the last look unsure', async () => {
    w = new World(rented('stop'), 8)
    w.vast.odd = 'something new'
    const s = await click('start')
    expect(s.look).toMatchObject({ sure: false, left: [{ status: 'something new', billing: null, perDay: null }], why: expect.stringMatching(/does not tell/) as string })
    expect(s.status).toBe('failed')
    expect(w.events()).not.toContain('No rentals of this workflow are left on vast.ai.')
  })

  it('what vast.ai said before counts no more once another machine is asked for', async () => {
    await cutOff()
    let s = await click('stop')
    // (stopped, and then deleted by the user on the Rentals page)
    w.vast.machines = []
    s = await click('stop')
    expect(s.look).toMatchObject({ left: [] })
    w.change((x) => (x.look = { at: w.now, sure: true, left: [], why: null }))
    w.ask({ request: 'resume' })
    await w.engine(Infinity, () => w.vast.billing().length > 0)
    expect(w.vast.rented).toHaveLength(2)
    expect(w.state()!.look).toBeUndefined()
  })
})

describe('the runner that a launcher starts by itself', () => {
  it('leaves an interrupted training on its machine, and the requests of the user, to the next one', async () => {
    w = new World(rented('delete'), 8)
    w.together = true
    w.plans = { 'run train': [{ longMs: 600_000 }] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => note2()?.state === 'running')
    const name = w.ask({ request: 'resume' })
    w.options = { endsOnly: true }
    const before = w.starts.length
    const s = (await w.engine()).state!
    expect(s.status).toBe('working')
    expect(w.starts).toHaveLength(before)
    expect(w.vast.billing()).toHaveLength(1)
    expect(existsSync(w.path('requests', name))).toBe(true)
    expect(w.events().join('\n')).toMatch(/still works for this workflow, and costs \$16\.80 per day\. Resume, stop or close/)
    w.options = {}
    expect((await w.engine()).state!.status).toBe('done')
    expect(w.vast.rented).toHaveLength(1)
  })

  it('carries out a stop itself', async () => {
    w = new World(rented('delete'), 8)
    w.together = true
    w.plans = { 'run train': [{ longMs: 600_000 }] }
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => note2()?.state === 'running')
    w.ask({ request: 'stop' })
    w.options = { endsOnly: true }
    expect((await w.engine()).state!.status).toBe('stopped')
    expect(w.vast.machines).toEqual([])
  })
})
