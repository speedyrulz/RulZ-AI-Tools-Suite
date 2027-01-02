import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { RunState } from '@shared/flow/run'
import { SaveError } from '../../src/runner/engine'
import { CARD, EIGHT, only, World } from './world'

// (minutes and hours of the pretend clock, next to all the other test files)
vi.setConfig({ testTimeout: 60_000 })

let w: World
afterEach(() => w.remove())

/** A world with these steps of the eight; all of them without names. */
function world(...ids: string[]): World {
  w = new World(ids.length ? only(...ids) : EIGHT)
  return w
}

/** One request, then the runner until it comes to rest. */
async function click(request: string, more: object = {}): Promise<RunState> {
  w.ask({ request, ...more })
  return (await w.engine()).state!
}

const at = (id: string): RunState['steps'][string] => w.state()!.steps[id]
const at0 = (id: string): string | undefined => w.state()?.steps[id].state
const runs = (): number => w.starts.filter((a) => a[0] === 'run').length
const commandRuns = (): boolean => w.running('jobs run ').length > 0
const inState = (id: string, state: string) => () => w.state()?.steps[id]?.state === state

/** Makes the request as soon as the pretend PC looks like this. */
function askWhen(when: () => boolean, request: string, more: object = {}): void {
  let asked = false
  w.onTime = () => {
    if (asked || !when()) return
    asked = true
    w.ask({ request, ...more })
  }
}

const TRAIN = ['1-collect', '3-prepare', '4-caption', '6-check', '7-train']
const NEEDS_CARD = { needs: { vramMb: 20_000, diskMb: 0 } }

describe('a whole workflow', () => {
  it('runs the eight steps, with both reviews and their corrections', async () => {
    world()
    expect(await click('start')).toMatchObject({ status: 'waiting-for-you', step: '2-review' })
    // every job step was asked before the first one began
    expect(w.starts.slice(0, 8).map((a) => a[0])).toEqual([...Array<string>(7).fill('check'), 'run'])
    expect(w.json('jobs', '3-prepare.check.json')).toMatchObject({ input: 'later' })
    expect(await click('continue', { step: '2-review', attempt: 1, leaveOut: ['0002'], captions: {} })).toMatchObject({ step: '5-review' })
    const s = await click('continue', { step: '5-review', attempt: 1, leaveOut: [], captions: { '0001': 'mira, smiling' } })
    expect(s).toMatchObject({ status: 'done', wanted: null, command: null })
    expect(Object.values(s.steps).every((x) => x.state === 'done' && x.attempt === 1)).toBe(true)
    expect(w.events().at(-1)).toBe('The workflow is done.')
    // the corrections reached the next step, and no earlier folder was changed
    expect(w.json('jobs', '3-prepare.json')).toMatchObject({ input: { folder: w.path('steps', '1-collect'), leaveOut: ['0002'] } })
    expect(w.json<{ items: object[] }>('steps', '3-prepare', 'result.json').items[1]).toMatchObject({ id: '0002', state: 'left-out' })
    expect(readFileSync(w.path('steps', '6-check', '0001.txt'), 'utf8')).toBe('mira, smiling')
    expect(readFileSync(w.path('steps', '4-caption', '0001.txt'), 'utf8')).toBe('a caption for 0001')
    expect(w.longStarted).toHaveLength(1)
    expect(readdirSync(w.path('requests'))).toEqual([])
    expect(s.handled).toHaveLength(3)
  })

  it('knows no workflow by heart: one step alone, and the same kind twice', async () => {
    world('1-collect')
    expect(await click('start')).toMatchObject({ status: 'done' })
    w.remove()
    const [collect, , prepare] = EIGHT.steps
    w = new World({ version: 1, name: 'x', steps: [collect, prepare, { ...prepare, id: 'again', input: '3-prepare' }] })
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.json('jobs', 'again.json')).toMatchObject({ input: { folder: w.path('steps', '3-prepare') } })
  })

  it('ignores rubbish between the events, and keeps the progress', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ rubbish: true, items: 5 }]
    const seen: unknown[] = []
    w.onTime = () => void seen.push(w.state()?.steps['1-collect'].progress)
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(seen).toContainEqual({ text: 'Working', done: 2, total: 5 })
    expect(readFileSync(w.path('logs', '1-collect.log'), 'utf8')).toContain('not an event')
  })

  it('says when an app is another version than the approved one', async () => {
    world('1-collect')
    writeFileSync(w.path('approval.json'), JSON.stringify({ version: 1, at: 1, apps: { crawler: '0.9.0' } }))
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.events().filter((e) => e.includes('0.9.0'))).toHaveLength(1)
  })
})

describe('the check before the start', () => {
  it('shows every problem with its step, and makes nothing', async () => {
    world('1-collect', '3-prepare', '4-caption')
    const problems = [{ code: 'missing', message: 'Download the crop model first.' }]
    w.plans['check prepare'] = [{ problems }]
    w.plans['check caption'] = [{ error: 'missing' }]
    const s = await click('start')
    expect(s).toMatchObject({ status: 'failed', step: '3-prepare' })
    expect(s.steps['3-prepare']).toMatchObject({ state: 'failed', attempt: 0, problems })
    expect(s.steps['4-caption']).toMatchObject({ state: 'failed', error: { message: 'The app said no.' } })
    expect(s.steps['1-collect'].state).toBe('waiting')
    expect(runs()).toBe(0)
    // the user did what was asked: both ways to go on check everything again
    delete w.plans['check prepare']
    expect(await click('resume')).toMatchObject({ status: 'failed', step: '4-caption' })
    delete w.plans['check caption']
    expect(await click('start')).toMatchObject({ status: 'done' })
  })

  const rental = { gpus: ['RTX 4090'], pricePerHour: 1, hours: 1, diskGb: 10, lookHours: 0, mostCost: 2, then: 'delete' }
  it.each([
    ['vast.ai', { where: { place: 'vast', rental } }, /vast\.ai/],
    ['settings that do not fit', { settings: { nothing: 1 } }, /settings of this step do not fit App captioner/]
  ])('refuses %s', async (_, change, text) => {
    const flow = only('1-collect', '3-prepare', '4-caption') as { steps: object[] }
    flow.steps[2] = { ...flow.steps[2], ...change }
    w = new World(flow)
    const s = await click('start')
    expect(s).toMatchObject({ status: 'failed', step: '4-caption' })
    expect(s.steps['4-caption'].error?.message).toMatch(text)
    expect(runs()).toBe(0)
  })

  it('refuses rental-end, which belongs to vast.ai', async () => {
    const rentals = [{ key: 'rulz-flow-9f3a51c27be04d18', steps: ['D:\\x'] }]
    const end = { id: 'end', type: 'job', app: 'trainer', kind: 'rental-end', input: null, where: { place: 'this-pc', gpu: null }, settings: { rentals, then: 'stop' } }
    w = new World({ version: 1, name: 'x', steps: [end] })
    expect((await click('start')).steps.end.error?.message).toMatch(/vast\.ai/)
    expect(w.starts).toEqual([])
  })

  it('refuses a missing app, a card that is gone or too small, and too little disk space for all steps together', async () => {
    world('1-collect', '3-prepare')
    w.missing.preparer = 'Install App preparer first.'
    expect((await click('start')).steps['3-prepare'].error?.message).toBe('Install App preparer first.')
    w.missing = {}
    w.plans['check crawl'] = [{ needs: { vramMb: 40_000, diskMb: 600 } }]
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/RTX 5090 has 31\.3 GB/)
    w.cards = [{ uuid: 'GPU-other', name: 'x', total: 1, free: 1 }]
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/not in this PC any more/)
    w.cards = [{ uuid: CARD.toUpperCase(), name: 'x', total: 99_000, free: 99_000 }]
    w.plans['check prepare'] = [{ needs: { vramMb: 0, diskMb: 600 } }]
    w.diskFree = 1024
    expect((await click('start')).steps['1-collect'].error?.message).toBe('This workflow needs 1.2 GB of free disk space, and 1 GB are free.')
    expect(runs()).toBe(0)
  })

  it('gives an app 90 seconds to answer, then ends it', async () => {
    world('1-collect')
    w.plans['check crawl'] = [{ hang: true }, { crash: true }]
    const from = w.now
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/did not answer in time/)
    expect(w.now - from).toBeGreaterThanOrEqual(90_000)
    expect(w.now - from).toBeLessThan(95_000)
    expect(w.running('python')).toEqual([])
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/could not say whether/)
  })
})

describe('waiting', () => {
  it('waits for a full card as long as it takes, and says so once', async () => {
    world('1-collect')
    w.plans['check crawl'] = [NEEDS_CARD]
    w.cards![0].free = 5000
    const from = w.now
    const seen = new Set<string>()
    w.onTime = () => {
      if (w.now - from > 600_000) w.cards![0].free = 30_000
      else if (w.now - from > 60_000) seen.add(`${w.state()!.status} ${at('1-collect').state}`)
    }
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect([...seen]).toEqual(['working waiting-for-gpu'])
    expect(w.events().filter((e) => e.startsWith('Waits'))).toEqual(['Waits for the RTX 5090: 19.5 GB are needed and 4.9 GB are free.'])
    expect(at('1-collect').waitingFor).toBeNull()
  })

  it('fails when the card disappears while it waits, but not when it cannot be read for a while', async () => {
    world('1-collect')
    w.plans['check crawl'] = [NEEDS_CARD]
    w.cards = null
    const from = w.now
    w.onTime = () => void (w.now - from > 200_000 && (w.cards = [{ uuid: 'GPU-x', name: 'x', total: 1, free: 1 }]))
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/not in this PC any more/)
    expect(w.now - from).toBeGreaterThan(200_000)
  })

  it('tries a busy app again every 30 seconds, also when its check says so', async () => {
    world('1-collect')
    const busy = { error: 'busy', retry: true }
    w.plans['check crawl'] = [{}, busy, {}]
    w.plans['run crawl'] = [busy, busy, {}]
    const seen = new Set<string>()
    w.onTime = () => void seen.add(w.state()?.steps['1-collect'].state ?? '')
    const from = w.now
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.now - from).toBeGreaterThan(90_000)
    expect(seen).toContain('waiting-for-app')
    expect(runs()).toBe(3)
  })

  it('warns when the memory of the card does not come back', async () => {
    world('1-collect')
    w.plans['check crawl'] = [NEEDS_CARD]
    w.onTime = () => void (commandRuns() && (w.cards![0].free = 10_000))
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.events()).toContain('The RTX 5090 has 19.5 GB less free memory than before this step.')
  })
})

describe('how a command ends', () => {
  it('an error fails the step, and Resume tries again in the same folder', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ error: 'nothing-left' }, {}]
    expect((await click('start')).steps['1-collect']).toMatchObject({ state: 'failed', error: { code: 'nothing-left', message: 'The app said no.' } })
    expect(await click('resume')).toMatchObject({ status: 'done', steps: { '1-collect': { attempt: 1, out: 'steps/1-collect', error: null } } })
  })

  it('a crash is started once more by itself, without making finished items again', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ crash: 'mid' }, {}]
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.made).toEqual(['1-collect 0001', '1-collect 0002', '1-collect 0003'])
  })

  it('a second crash within half an hour fails, and Resume begins to count anew', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ crash: 'start' }, { crash: 'start' }, { crash: 'start' }, {}]
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/tried twice/)
    expect(runs()).toBe(2)
    expect(await click('resume')).toMatchObject({ status: 'done' })
  })

  it('a clock that is put back after a crash does not make the next one count as the second within half an hour', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ crash: 'start' }, { crash: 'mid' }, {}]
    let back = false
    w.onTime = () => {
      if (back || !at('1-collect')?.crashedAt) return
      back = true
      w.putClockBack(3 * 3_600_000)
    }
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(back).toBe(true)
  })

  it('what a crashed command left running is ended, and nobody else', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true, child: true }, {}]
    const stranger = w.spawn(1, 'D:\\tools\\helper.exe', 'of the user')
    // (its Python is gone with it, but was seen before: so its child is still known to be its own)
    const crashAt = w.now + 10_000
    w.onTime = () => {
      if (w.now >= crashAt && runs() === 1) for (const r of w.running('jobs run ')) w.end(r)
    }
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.ended).toEqual(['D:\\tools\\helper.exe'])
    expect(w.running('helper')).toEqual([stranger])
  })

  it('a crash with an open job leaves the job alone and follows it', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ crash: 'long' }, {}]
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(w.longStarted).toHaveLength(1)
    expect(w.runs['run train']).toBe(2)
    expect(w.running('long ')).toHaveLength(3)
    // the job is what uses the card, so nothing was checked before it was followed
    expect(w.runs['check train']).toBe(2)
  })

  it('a crash with a job.json that cannot be read ends nothing and starts nothing', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ crash: 'long', badJob: true }]
    expect((await click('start')).steps['7-train'].error?.message).toMatch(/not certain that nothing of it still runs/)
    expect(w.running('long ')).toHaveLength(3)
    // Resume does not start a second one beside it either
    expect((await click('resume')).steps['7-train'].error?.message).toMatch(/cannot be read whether a long job/)
    expect((await click('rerun', { step: '7-train', settings: null })).steps['7-train'].attempt).toBe(1)
    expect(w.runs['run train']).toBe(1)
    expect(w.ended).toEqual([])
  })

  it('a crash while the programs cannot be listed starts nothing', async () => {
    world('1-collect')
    w.listing = false
    w.plans['run crawl'] = [{ crash: 'start' }]
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/not certain/)
    expect(runs()).toBe(1)
  })

  it('a result that does not fit counts as a crash', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ result: (items) => items.map((i) => ({ ...i, sha256: 'ab'.repeat(32) })) }]
    expect((await click('start')).steps['1-collect'].error?.message).toMatch(/0001\.png is not the one that the step made/)
    expect(runs()).toBe(2)
  })

  it('a command stopped in its app shows the workflow as stopped', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ exit: 3 }, {}]
    expect(await click('start')).toMatchObject({ status: 'stopped', steps: { '1-collect': { state: 'stopped' } } })
    expect(await click('resume')).toMatchObject({ status: 'done' })
  })
})

describe('what the dataset check says', () => {
  const answer = (more: object): object => ({ step: '6-check', attempt: 1, leaveOut: [], captions: {}, ...more })

  it('look: the user goes on with the dataset as it is', async () => {
    world(...TRAIN)
    w.plans['run dataset-check'] = [{ verdict: 'look' }]
    const s = await click('start')
    expect(s).toMatchObject({ status: 'waiting-for-you', step: '6-check' })
    expect(s.steps['6-check']).toMatchObject({ state: 'waiting-for-you', verdict: { verdict: 'look', reasons: ['Too few pictures.'] } })
    expect(await click('resume')).toMatchObject({ status: 'waiting-for-you' })
    expect(await click('continue', answer({ goOn: true }))).toMatchObject({ status: 'done' })
    expect(w.runs['run dataset-check']).toBe(1)
  })

  it('look: the user corrects more, and it is made again in a new folder with all corrections', async () => {
    world()
    w.plans['run dataset-check'] = [{ verdict: 'look' }, {}]
    await click('start')
    await click('continue', { step: '2-review', attempt: 1, leaveOut: [], captions: {} })
    await click('continue', { step: '5-review', attempt: 1, leaveOut: ['0002'], captions: { '0001': 'first' } })
    expect(await click('continue', answer({ leaveOut: ['0003'], goOn: false }))).toMatchObject({ status: 'done' })
    expect(at('6-check')).toMatchObject({ attempt: 2, out: 'steps/6-check-2' })
    expect(w.json('jobs', '6-check-2.json')).toMatchObject({ input: { leaveOut: ['0002', '0003'], captions: { '0001': 'first' } } })
    expect(w.json('jobs', '7-train.json')).toMatchObject({ input: { folder: w.path('steps', '6-check-2'), leaveOut: [], captions: {} } })
  })

  it('stop: failed, and the user may still correct and go on', async () => {
    world(...TRAIN)
    w.plans['run dataset-check'] = [{ verdict: 'stop' }, {}]
    expect(await click('start')).toMatchObject({ status: 'failed', step: '6-check' })
    expect(at('6-check').error?.message).toBe('Too few pictures.')
    expect(await click('continue', answer({ goOn: true }))).toMatchObject({ status: 'failed' })
    expect(await click('continue', answer({ captions: { '0001': 'x' }, goOn: false }))).toMatchObject({ status: 'done' })
  })
})

describe('making a step again', () => {
  it('makes it and all after it in new folders, with the new settings, and forgets their corrections only', async () => {
    world()
    await click('start')
    await click('continue', { step: '2-review', attempt: 1, leaveOut: ['0002'], captions: {} })
    await click('continue', { step: '5-review', attempt: 1, leaveOut: [], captions: { '0001': 'first' } })
    const settings = { prompt: { name: 'other', value: 'c' }, trigger: 'mira' }
    let s = await click('rerun', { step: '4-caption', settings })
    expect(s).toMatchObject({ status: 'waiting-for-you', step: '5-review', corrections: { '1-collect': { leaveOut: ['0002'] } } })
    expect(s.corrections).not.toHaveProperty('4-caption')
    expect(s.steps['3-prepare'].attempt).toBe(1)
    expect(w.json('jobs', '4-caption-2.json')).toMatchObject({ settings })
    expect(w.json('jobs', '4-caption.json')).not.toMatchObject({ settings })
    // the answer to the question before does not answer this one
    s = await click('continue', { step: '5-review', attempt: 1, leaveOut: [], captions: {} })
    expect(s.status).toBe('waiting-for-you')
    s = await click('continue', { step: '5-review', attempt: 2, leaveOut: [], captions: {} })
    expect(s.status).toBe('done')
    expect(s.steps['8-test'].out).toBe('steps/8-test-2')
    expect(w.longStarted).toHaveLength(2)
  })

  it('is refused while a long job of it is open', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ error: undefined, longMs: 10_000_000 }]
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => w.longStarted.length === 1 && w.state()!.command !== null)
    await w.pass(10_000)
    expect(await click('rerun', { step: '4-caption', settings: null })).toMatchObject({ status: 'working' })
    expect(at('4-caption').attempt).toBe(1)
    expect(w.events().at(-1)).toMatch(/may still be running/)
  })
})

describe('requests', () => {
  it('drops what is damaged, unknown, for another step or attempt, or sent twice', async () => {
    world('1-collect', '2-review', '3-prepare')
    expect(await click('start')).toMatchObject({ status: 'waiting-for-you' })
    const before = { ...w.state()!, handled: [] }
    const told = w.events().length
    writeFileSync(w.path('requests', '1797780000000-aaaaaaaa.json'), '{"request":')
    writeFileSync(w.path('requests', 'notes.txt'), 'x')
    await click('dance')
    const fix = { leaveOut: [], captions: {} }
    await click('continue', { step: '3-prepare', attempt: 1, ...fix })
    await click('continue', { step: '2-review', attempt: 2, ...fix })
    await click('continue', { step: '2-review', attempt: 1, ...fix, leaveOut: ['0009'] })
    expect({ ...w.state()!, handled: [] }).toEqual(before)
    expect(w.state()!.handled).toHaveLength(6)
    expect(readdirSync(w.path('requests'))).toEqual(['notes.txt'])
    expect(w.events()).toHaveLength(told + 5)
    w.ask({ request: 'continue', step: '2-review', attempt: 1, ...fix, leaveOut: ['0001'] })
    expect(await click('continue', { step: '2-review', attempt: 1, ...fix })).toMatchObject({ status: 'done' })
    expect(w.state()!.corrections['1-collect'].leaveOut).toEqual(['0001'])
  })

  it('never carries out a request twice when its file is still there', async () => {
    world('1-collect', '2-review', '3-prepare')
    await click('start')
    const name = w.ask({ request: 'stop' })
    const text = readFileSync(w.path('requests', name))
    expect((await w.engine()).state).toMatchObject({ status: 'stopped' })
    expect(await click('resume')).toMatchObject({ status: 'waiting-for-you' })
    writeFileSync(w.path('requests', name), text)
    expect((await w.engine()).state).toMatchObject({ status: 'waiting-for-you' })
    expect(existsSync(w.path('requests', name))).toBe(false)
  })

  it('a runner without a request leaves an interrupted workflow as it is', async () => {
    world('1-collect')
    w.ask({ request: 'start' })
    await w.engine(Infinity, commandRuns)
    await w.pass(5000)
    expect((await w.engine()).state).toMatchObject({ status: 'working', steps: { '1-collect': { state: 'running' } } })
    expect(runs()).toBe(1)
  })
})

describe('pause', () => {
  it('ends local captioning at once, and Resume carries on at the picture', async () => {
    world('1-collect', '3-prepare', '4-caption')
    askWhen(() => w.made.includes('4-caption 0001'), 'pause')
    expect(await click('start')).toMatchObject({ status: 'paused', wanted: null, steps: { '4-caption': { state: 'stopped' } } })
    expect(w.made).not.toContain('4-caption 0003')
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(new Set(w.made).size).toBe(w.made.length)
  })

  it('lets a training run end first', async () => {
    world(...TRAIN, '8-test')
    askWhen(() => w.longStarted.length > 0, 'pause')
    expect(await click('start')).toMatchObject({ status: 'paused', steps: { '7-train': { state: 'done' }, '8-test': { state: 'waiting' } } })
    expect(await click('resume')).toMatchObject({ status: 'done' })
  })

  it('ends a wait at once', async () => {
    world('1-collect')
    w.plans['check crawl'] = [NEEDS_CARD]
    w.cards![0].free = 5000
    askWhen(inState('1-collect', 'waiting-for-gpu'), 'pause')
    const from = w.now
    expect(await click('start')).toMatchObject({ status: 'paused', steps: { '1-collect': { state: 'waiting' } } })
    expect(w.now - from).toBeLessThan(5000)
  })

  it('can be taken back', async () => {
    world(...TRAIN, '8-test')
    let asked = ''
    w.onTime = () => {
      if (!asked && w.longStarted.length) w.ask({ request: (asked = 'pause') })
      else if (asked === 'pause' && w.state()?.wanted === 'pause') w.ask({ request: (asked = 'resume') })
    }
    expect(await click('start')).toMatchObject({ status: 'done' })
    expect(asked).toBe('resume')
  })
})

describe('stop', () => {
  it('during a check: ended at once', async () => {
    world('1-collect')
    w.plans['check crawl'] = [{}, { hang: true }]
    askWhen(() => w.runs['check crawl'] === 2, 'stop')
    const from = w.now
    expect(await click('start')).toMatchObject({ status: 'stopped', steps: { '1-collect': { state: 'stopped' } } })
    expect(w.now - from).toBeLessThan(5000)
    expect(w.running('python')).toEqual([])
    expect(runs()).toBe(0)
  })

  it('during the first checks, and while it waits for the card: nothing ran', async () => {
    world('1-collect')
    w.plans['check crawl'] = [{ hang: true }, NEEDS_CARD]
    askWhen(() => w.runs['check crawl'] === 1, 'stop')
    expect(await click('start')).toMatchObject({ status: 'stopped', steps: { '1-collect': { state: 'waiting', attempt: 0 } } })
    w.cards![0].free = 5000
    askWhen(inState('1-collect', 'waiting-for-gpu'), 'stop')
    expect(await click('resume')).toMatchObject({ status: 'stopped', steps: { '1-collect': { state: 'stopped' } } })
    expect(runs()).toBe(0)
  })

  it('a running command finishes its picture and ends with 3; Resume removes STOP', async () => {
    world('1-collect')
    askWhen(() => w.made.length === 1, 'stop')
    expect(await click('start')).toMatchObject({ status: 'stopped', command: null })
    expect(existsSync(w.path('steps', '1-collect', 'STOP'))).toBe(true)
    expect(runs()).toBe(1)
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(existsSync(w.path('steps', '1-collect', 'STOP'))).toBe(false)
    expect(w.made).toHaveLength(3)
  })

  it('ends a long job too, with ten minutes for it', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ slowStop: 300_000, longMs: 10_000_000 }, {}]
    askWhen(() => w.longStarted.length === 1, 'stop')
    expect(await click('start')).toMatchObject({ status: 'stopped', steps: { '7-train': { state: 'stopped' } } })
    expect(w.running('long ')).toEqual([])
    expect(w.json('steps', '7-train', 'job.json')).toMatchObject({ state: 'ended' })
    expect(w.ended).toEqual([])
    expect(w.runs['run train']).toBe(1)
  })

  it('a command that ignores STOP is ended without its long job, and a second one ends that', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ deaf: true, longMs: 10_000_000 }, {}]
    askWhen(() => w.longStarted.length === 1, 'stop')
    const ask = w.onTime!
    let long = 0
    w.onTime = () => {
      ask()
      if (w.ended.length) long ||= w.running('long ').length
    }
    const from = w.now
    expect(await click('start')).toMatchObject({ status: 'stopped' })
    expect(w.now - from).toBeGreaterThan(600_000)
    // the long job was still whole after the command was ended, its starter too
    expect(w.ended.every((c) => c.includes('run --kind train'))).toBe(true)
    expect(long).toBe(3)
    expect(w.running('long ')).toEqual([])
  })

  it('one that never ends with 3 is shown as failed, never as stopped', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true, child: true }]
    askWhen(commandRuns, 'stop')
    const s = await click('start')
    expect(s).toMatchObject({ status: 'failed', wanted: null })
    expect(s.steps['1-collect'].error?.message).toMatch(/could not be stopped for certain/)
    expect(runs()).toBe(2)
    expect(w.running('helper')).toEqual([])
  })

  it('says what may still run when the app cannot end its long job, and a second Stop tries again', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ deaf: true, longMs: 10_000_000 }, { stop: 'error' }, {}]
    askWhen(() => w.longStarted.length === 1, 'stop')
    const s = await click('start')
    expect(s).toMatchObject({ status: 'failed' })
    expect(s.steps['7-train'].error?.message).toMatch(/its long job \(python\.exe, process \d+\)/)
    expect(w.events()).toContain('The training run could not be ended.')
    expect(await click('stop')).toMatchObject({ status: 'stopped' })
    expect(w.running('long ')).toEqual([])
  })

  it('ends nothing when the programs cannot be listed, and keeps the command in mind', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true }, {}]
    askWhen(commandRuns, 'stop')
    w.listing = false
    const s = await click('start')
    expect(s.status).toBe('failed')
    expect(s.command).not.toBeNull()
    expect(commandRuns()).toBe(true)
    expect(runs()).toBe(1)
    w.listing = true
    expect(await click('stop')).toMatchObject({ status: 'stopped', command: null })
    expect(commandRuns()).toBe(false)
  })

  it('ends a long job that was let go, when no command is left', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ longMs: 10_000_000 }]
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => w.longStarted.length === 1 && w.state()!.command !== null)
    await w.pass(10_000)
    expect(commandRuns()).toBe(false)
    expect(w.running('long ')).toHaveLength(3)
    expect(await click('stop')).toMatchObject({ status: 'stopped', steps: { '7-train': { state: 'stopped' } } })
    expect(w.running('long ')).toEqual([])
  })

  it('is finished by the next runner when the one that began it is gone', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true }, {}]
    askWhen(commandRuns, 'stop')
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => existsSync(w.path('steps', '1-collect', 'STOP')))
    expect((await w.engine()).state).toMatchObject({ status: 'stopped', steps: { '1-collect': { state: 'stopped' } } })
    // nothing of it runs and it has no long job, so the app is not started for it
    expect(runs()).toBe(1)
  })

  it('leaves a failed step failed, and a workflow that waits can be stopped, carried on and closed for good', async () => {
    world('1-collect', '2-review')
    w.plans['run crawl'] = [{ error: 'failed' }, {}]
    await click('start')
    expect(await click('stop')).toMatchObject({ status: 'failed' })
    expect(await click('resume')).toMatchObject({ status: 'waiting-for-you' })
    expect(await click('stop')).toMatchObject({ status: 'stopped', steps: { '2-review': { state: 'waiting-for-you' } } })
    expect(await click('resume')).toMatchObject({ status: 'waiting-for-you' })
    expect(await click('close')).toMatchObject({ status: 'closed' })
    for (const r of ['start', 'resume', 'pause', 'stop', 'close']) expect(await click(r)).toMatchObject({ status: 'closed' })
  })

  it('that comes when the last step has just become done leaves the workflow done', async () => {
    for (const [request, status] of [['stop', 'done'], ['close', 'closed']]) {
      world('1-collect')
      w.plans['check crawl'] = [NEEDS_CARD]
      w.onTime = () => void (commandRuns() && (w.cards![0].free = 10_000))
      const low = w.onTime
      let asked = false
      w.onTime = () => {
        low()
        if (!asked && at0('1-collect') === 'done') asked = !!w.ask({ request })
      }
      expect(await click('start')).toMatchObject({ status, wanted: null, steps: { '1-collect': { state: 'done' } } })
      expect(asked).toBe(true)
      if (request === 'stop') w.remove()
    }
  })

  it('close stops what runs first', async () => {
    world('1-collect')
    askWhen(commandRuns, 'close')
    expect(await click('start')).toMatchObject({ status: 'closed', steps: { '1-collect': { state: 'stopped' } } })
  })
})

describe('when it is not certain that all has ended', () => {
  /** The command crashes after ten seconds and leaves a helper that nobody can end. */
  async function stray(): Promise<RunState> {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true, child: true }, {}]
    w.stubborn = 'helper'
    const crashAt = w.now + 10_000
    w.onTime = () => {
      if (w.now >= crashAt && runs() === 1) for (const r of w.running('jobs run ')) w.end(r)
    }
    return click('start')
  }

  it('keeps the command in mind, starts no second one, and forgets it when nothing of it is left', async () => {
    let s = await stray()
    expect(s).toMatchObject({ status: 'failed', steps: { '1-collect': { state: 'failed' } } })
    expect(s.command?.left?.map((x) => [x.program, x.own])).toContainEqual(['D:\\tools\\helper.exe', false])
    // the next runner cannot know the helper for certain: it names it, but does not end it, though it could now
    w.stubborn = null
    const [{ pid }] = w.running('helper')
    s = await click('resume')
    expect(s.steps['1-collect'].error?.message).toContain(`This may still run: helper.exe, process ${pid}.`)
    s = await click('stop')
    expect(s.steps['1-collect'].error?.message).toMatch(/could not be stopped for certain\. This may still run: helper\.exe/)
    expect(await click('close')).toMatchObject({ status: 'failed' })
    expect(await click('rerun', { step: '1-collect', settings: null })).toMatchObject({ status: 'failed' })
    expect([runs(), w.ended, w.running('helper').length]).toEqual([1, [], 1])
    w.end(w.running('helper')[0])
    expect(await click('resume')).toMatchObject({ status: 'done', command: null })
  })

  it('forgets it at a Stop too, without starting the app', async () => {
    await stray()
    w.end(w.running('helper')[0])
    expect(await click('stop')).toMatchObject({ status: 'stopped', command: null, steps: { '1-collect': { state: 'stopped' } } })
    expect(runs()).toBe(1)
  })

  it('ends a command that would not end before, once it can', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true }, {}]
    w.stubborn = 'jobs run '
    askWhen(commandRuns, 'stop')
    expect(await click('start')).toMatchObject({ status: 'failed', command: { left: [{ own: true }, { own: true }] } })
    w.stubborn = null
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(w.ended.length).toBeGreaterThan(0)
    expect(w.ended.every((c) => c.includes('jobs run '))).toBe(true)
  })

  it('a crash while the programs cannot be listed is looked at again', async () => {
    world('1-collect')
    w.listing = false
    w.plans['run crawl'] = [{ crash: 'start' }, {}]
    expect((await click('start')).command).not.toBeNull()
    expect((await click('resume')).steps['1-collect'].error?.message).toMatch(/not certain that the last try/)
    expect(runs()).toBe(1)
    w.listing = true
    expect(await click('resume')).toMatchObject({ status: 'done' })
  })

  it('never ends a program on the word of the state alone', async () => {
    world('1-collect')
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => !!w.state()?.command)
    await w.pass(60_000)
    // a run folder from elsewhere that names two programs of this PC, right to the second
    const stranger = w.spawn(1, 'D:\\mine\\editor.exe', 'editor.exe my text')
    const child = w.spawn(stranger.pid, 'D:\\mine\\child.exe', 'child.exe')
    const of = (p: typeof stranger): object => ({ pid: p.pid, startedAt: w.now, startedBy: w.now, program: p.path })
    w.change((s) => (s.command = { ...of(stranger), left: [{ ...of(stranger), own: true, endedAt: null }, { ...of(child), own: false, endedAt: null }] } as never))
    expect((await click('resume')).steps['1-collect'].error?.message).toMatch(/child\.exe, process \d+/)
    expect([stranger.alive, child.alive, w.ended]).toEqual([true, true, []])
    // with the editor alone it is plain that the state is not about it
    w.end(child)
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect([stranger.alive, w.ended]).toEqual([true, []])
  })
})

describe('closing anyway', () => {
  const ANYWAY = { anyway: true }

  it.each([
    ['a job.json that cannot be read', { crash: 'long' as const, badJob: true }, null, /its long job/],
    [
      'an open job whose app is gone', { longMs: 10_000_000, quit: true, stop: 'error' as const }, 'Install App trainer first.',
      /its long job \(python\.exe, process \d+\)/
    ]
  ])('ends a workflow with %s', async (_, plan, missing, names) => {
    world(...TRAIN)
    w.plans['run train'] = [plan]
    expect(await click('start')).toMatchObject({ status: 'failed' })
    if (missing) w.missing.trainer = missing
    for (const request of ['stop', 'resume', 'close']) expect(await click(request), request).toMatchObject({ status: 'failed' })
    const ended = w.ended.length
    const s = await click('close', ANYWAY)
    expect(s).toMatchObject({ status: 'closed', wanted: null, steps: { '7-train': { state: 'failed' } } })
    expect(s).not.toHaveProperty('anyway')
    expect(s.steps['7-train'].error?.message).toMatch(names)
    expect(w.events().at(-1)).toMatch(/^The workflow was closed anyway\. This step could not be stopped for certain\. This may still run/)
    expect(w.ended).toHaveLength(ended)
    expect(w.running('long ')).toHaveLength(3)
  })

  it('is forgotten when the workflow is resumed instead', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true }, {}]
    askWhen(commandRuns, 'close', ANYWAY)
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => w.state()?.anyway === true)
    let resumed = 0
    w.onTime = () => {
      const s = w.state()
      if (s?.wanted !== null) return
      resumed++
      expect(s).not.toHaveProperty('anyway')
    }
    await click('resume')
    expect(resumed).toBeGreaterThan(0)
  })

  it('is a normal close when that works, also when it comes while one is under way', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ longMs: 10_000_000 }]
    askWhen(() => w.longStarted.length === 1, 'close', ANYWAY)
    const s = await click('start')
    expect(s).toMatchObject({ status: 'closed', steps: { '7-train': { state: 'stopped', error: null } } })
    expect(s).not.toHaveProperty('anyway')
    expect(w.running('long ')).toEqual([])
    w.remove()

    world(...TRAIN)
    w.plans['run train'] = [{ deaf: true, longMs: 10_000_000 }, { stop: 'error' }]
    let asked = 0
    w.onTime = () => {
      if (asked === 0 && w.longStarted.length) asked = +!!w.ask({ request: 'close' })
      else if (asked === 1 && w.state()?.wanted === 'close') asked = 1 + +!!w.ask({ request: 'close', anyway: true })
    }
    expect(await click('start')).toMatchObject({ status: 'closed', steps: { '7-train': { state: 'failed' } } })
  })
})

describe('a step whose command was through when the runner ended', () => {
  /** Ends the runner while it looks at the result of the step. */
  async function whileHashing(id: string): Promise<void> {
    w.ask({ request: 'start' })
    w.dieAt = (what) => what === 'hash' && at(id).state === 'running'
    expect((await w.engine()).how).toBe('killed')
  }

  it('is finished without its command', async () => {
    world('1-collect')
    await whileHashing('1-collect')
    expect(await click('resume')).toMatchObject({ status: 'done', steps: { '1-collect': { state: 'done', attempt: 1 } } })
    expect(runs()).toBe(1)
  })

  it('keeps what the dataset check said', async () => {
    for (const [verdict, status] of [['look', 'waiting-for-you'], ['stop', 'failed']] as const) {
      world('1-collect', '3-prepare', '4-caption', '6-check')
      w.plans['run dataset-check'] = [{ verdict }]
      await whileHashing('6-check')
      expect(await click('resume')).toMatchObject({ status, steps: { '6-check': { state: status, verdict: { verdict, reasons: ['Too few pictures.'] } } } })
      expect(w.runs['run dataset-check']).toBe(1)
      if (verdict === 'look') w.remove()
    }
  })

  it('a check that said no is made again by Resume', async () => {
    world('1-collect', '3-prepare', '4-caption', '6-check')
    w.plans['run dataset-check'] = [{ verdict: 'stop' }, { verdict: 'ok' }]
    expect(await click('start')).toMatchObject({ status: 'failed' })
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(w.runs['run dataset-check']).toBe(2)
  })

  it('is started again after a Stop: then only the app knows whether all was made', async () => {
    world('1-collect')
    await whileHashing('1-collect')
    expect(await click('stop')).toMatchObject({ status: 'stopped' })
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(runs()).toBe(2)
  })

  it.each(['checking', 'running'] as const)('is started again after a Stop, also when the runner is cut off once more while the step is %s', async (state) => {
    world('1-collect')
    await whileHashing('1-collect')
    expect(await click('stop')).toMatchObject({ status: 'stopped' })
    w.ask({ request: 'resume' })
    w.dieAt = () => at('1-collect').state === state
    expect((await w.engine()).how).toBe('killed')
    const before = runs()
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(runs()).toBe(before + 1)
  })

  it('is started again when the result is not whole', async () => {
    world('1-collect')
    await whileHashing('1-collect')
    writeFileSync(w.path('steps', '1-collect', '0002.png'), 'changed')
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(runs()).toBe(2)
  })
})

describe('a long job that is still open when its command says otherwise', () => {
  it('done: the step fails, and Resume follows the job', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ early: true }, {}]
    const at7 = (await click('start')).steps['7-train']
    expect(at7.state).toBe('failed')
    expect(at7.error?.message).toMatch(/says this step is done, but its long job may still run/)
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(w.longStarted).toHaveLength(1)
  })

  it('stopped, as asked: not for certain', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ stop: 'lie', longMs: 10_000_000 }]
    askWhen(() => w.longStarted.length === 1, 'stop')
    const s = await click('start')
    expect(s).toMatchObject({ status: 'failed', wanted: null, command: null })
    expect(s.steps['7-train'].error?.message).toMatch(/its long job \(python/)
  })

  it('stopped in the app: the rest is stopped as by the user, or it fails', async () => {
    world(...TRAIN)
    w.plans['run train'] = [{ quit: true, longMs: 10_000_000 }, {}]
    expect(await click('start')).toMatchObject({ status: 'stopped', wanted: null, steps: { '7-train': { state: 'stopped' } } })
    expect(w.running('long ')).toEqual([])
    w.remove()
    world(...TRAIN)
    w.plans['run train'] = [{ quit: true, longMs: 10_000_000 }, { stop: 'error' }]
    expect((await click('start')).steps['7-train'].error?.message).toMatch(/could not be stopped for certain/)
  })
})

describe('what a runner that is gone left', () => {
  it('a command that does not end by itself gets a minute, then it is ended', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ hang: true, child: true }, {}]
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => !!w.state()?.command)
    const from = w.now
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(w.now - from).toBeGreaterThan(60_000)
    expect(w.running('helper')).toEqual([])
    expect(commandRuns()).toBe(false)
  })

  it('a program that has the id of the command now is left alone, with what it started', async () => {
    world('1-collect')
    w.ask({ request: 'start' })
    await w.engine(Infinity, () => !!w.state()?.command)
    const { pid } = w.state()!.command!
    await w.pass(600_000)
    const stranger = w.spawn(1, 'D:\\other\\python.exe')
    stranger.pid = pid
    const child = w.spawn(pid, 'D:\\other\\child.exe')
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect([stranger.alive, child.alive]).toEqual([true, true])
    expect(w.ended).toEqual([])
  })
})

describe('a state that cannot be saved', () => {
  it('ends the runner after a minute, and the command learns of it', async () => {
    world('1-collect')
    w.plans['run crawl'] = [{ items: 200 }]
    w.onTime = () => void (w.full = w.made.length > 0)
    w.ask({ request: 'start' })
    const from = w.now
    await expect(w.engine()).rejects.toThrow(SaveError)
    expect(w.now - from).toBeGreaterThan(60_000)
    expect(w.now - from).toBeLessThan(80_000)
    await w.pass(5000)
    expect(commandRuns()).toBe(false)
    w.onTime = null
    w.full = false
    expect(await click('resume')).toMatchObject({ status: 'done' })
    expect(new Set(w.made).size).toBe(200)
    expect(w.made).toHaveLength(200)
  })
})
