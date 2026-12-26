import { describe, expect, it } from 'vitest'
import { requestOk } from '@shared/flow/contract'
import {
  answerRequest, appsOf, attemptName, jobRequest, newState, nextStep, pausesAtOnce, readRequest, readState, readWorkflow, REQUEST_NAME, requestName,
  shownStatus, usedStep, type Around, type FlowRequest, type JobStep, type RunState, type Workflow
} from '@shared/flow/run'
import { EIGHT } from './world'

const flow = (): Workflow => readWorkflow(structuredClone(EIGHT))!
const copy = (change: (w: Record<string, unknown> & { steps: Record<string, unknown>[] }) => void): unknown => {
  const w = JSON.parse(JSON.stringify(EIGHT)) as Parameters<typeof change>[0]
  change(w)
  return w
}

describe('workflow.json', () => {
  it('takes the eight steps and drops what it does not know', () => {
    const w = flow()
    expect(w.steps.map((s) => s.id)).toEqual(EIGHT.steps.map((s) => s.id))
    expect(appsOf(w)).toEqual(['crawler', 'preparer', 'captioner', 'trainer'])
    expect(readWorkflow(copy((x) => (x.steps[0].program = 'evil.exe')))!.steps[0]).not.toHaveProperty('program')
  })

  it.each<[string, (w: Record<string, unknown> & { steps: Record<string, unknown>[] }) => void]>([
    ['another version', (w) => (w.version = 2)],
    ['a name that leaves the folder', (w) => (w.name = '..\\x')],
    ['no steps', (w) => (w.steps = [])],
    ['a step id with a path', (w) => (w.steps[0].id = '../x')],
    ['a device name', (w) => (w.steps[0].id = 'con')],
    ['the same id twice', (w) => (w.steps[7].id = '7-train')],
    ['an id that is the second attempt of another', (w) => (w.steps[7].id = '7-train-2')],
    ['an unknown kind', (w) => (w.steps[0].kind = 'cook')],
    ['an unknown type', (w) => (w.steps[0].type = 'shell')],
    ['an input that comes later', (w) => (w.steps[2].input = '4-caption')],
    ['an input that is a review', (w) => (w.steps[2].input = '2-review')],
    ['a kind that needs pictures without them', (w) => (w.steps[2].input = null)],
    ['a review of nothing', (w) => (w.steps[1].of = '3-prepare')],
    ['an app id with a path', (w) => (w.steps[0].app = '..\\x')],
    ['no settings', (w) => delete w.steps[0].settings]
  ])('refuses %s', (_, change) => {
    expect(readWorkflow(copy(change))).toBeNull()
  })

  it('refuses what is not one at all', () => {
    for (const x of [null, undefined, 1, 'x', [], {}]) expect(readWorkflow(x)).toBeNull()
  })
})

describe('a machine that is held for the test', () => {
  const rental = { gpus: ['RTX 4090'], pricePerHour: 0.8, hours: 8, diskGb: 100, mostTraffic: 0.5, lookHours: 6, mostCost: 8, then: 'hold' }
  const train = { id: '7-train', type: 'job', app: 'trainer', kind: 'train', input: '6-check', where: { place: 'vast', rental }, settings: {} }
  const test = { id: '8-test', type: 'job', app: 'trainer', kind: 'lora-test', input: '7-train', where: { place: 'vast', rental: { use: 'step:7-train', then: 'delete' } }, settings: {} }
  const before = [
    { id: '1-collect', type: 'job', app: 'crawler', kind: 'crawl', input: null, where: {}, settings: {} },
    { id: '6-check', type: 'job', app: 'trainer', kind: 'dataset-check', input: '1-collect', where: {}, settings: {} }
  ]
  const read = (...steps: object[]): Workflow | null => readWorkflow(structuredClone({ version: 1, name: 'mira', steps: [...before, ...steps] }))
  const using = (r: unknown, more: object = {}): object => ({ ...test, where: { place: 'vast', rental: r }, ...more })
  const review = { id: 'look', type: 'review', of: '7-train' }
  const here = { place: 'this-pc', gpu: null }

  it('is used by the very next step, which names the training', () => {
    const w = read(train, test)!
    expect(w.steps.map(usedStep)).toEqual([null, null, null, '7-train'])
    expect(read(train, using({ use: 'step:7-train', then: 'stop' }))).not.toBeNull()
    expect(read(train, test, { ...review, of: '8-test' })).not.toBeNull()
    // the runner puts the start key there: the step itself is no request
    expect(requestOk('check', jobRequest(w, newState(w), w.steps[3] as JobStep, 'D:\\x', true))).toBe(false)
  })

  it('is not needed: each step may rent its own, or run on this PC', () => {
    const own = { place: 'vast', rental: { ...rental, then: 'delete' } }
    expect(read({ ...train, where: own }, { ...test, where: own })).not.toBeNull()
    expect(read({ ...train, where: own }, review, { ...test, where: here })).not.toBeNull()
    expect(read({ ...train, where: here }, { ...test, where: own })).not.toBeNull()
  })

  it.each<[string, object[]]>([
    ['nothing after the training', [train]],
    ['a review in between', [train, review, test]],
    ['a review after it', [train, review]],
    ['a test on this PC', [train, { ...test, where: here }]],
    ['a test that rents its own', [train, using({ ...rental, then: 'delete' })]],
    ['a test of another step', [train, using({ use: 'step:6-check', then: 'delete' })]],
    ['a test of a step that is not there', [train, using({ use: 'step:7-train-2', then: 'delete' })]],
    ['a start key, which nobody knows yet', [train, using({ use: 'rulz-flow-9f3a51c27be04d18', then: 'delete' })]],
    ['"later", which is for a check', [train, using({ use: 'later', then: 'delete' })]],
    ['the step without its prefix', [train, using({ use: '7-train', then: 'delete' })]],
    ['a use that is no text', [train, using({ use: 7, then: 'delete' })]],
    ['a test that holds it again', [train, using({ use: 'step:7-train', then: 'hold' })]],
    ['a test that does not say what comes then', [train, using({ use: 'step:7-train' })]],
    ['new hours for it', [train, using({ use: 'step:7-train', then: 'delete', hours: 8 })]],
    ['a test of other saves', [{ ...train, id: '7-first', where: here }, train, { ...test, input: '7-first' }]],
    ['a training that uses it', [train, { ...train, id: '8-again', where: test.where }]],
    ['a machine that is deleted after the training', [{ ...train, where: { place: 'vast', rental: { ...rental, then: 'delete' } } }, test]],
    ['a training on this PC', [{ ...train, where: here }, test]],
    ['a second test on it', [train, test, { ...test, id: '9-test' }]],
    ['a test that holds a machine of its own', [{ ...train, where: here }, { ...test, where: train.where }]]
  ])('refuses %s', (_, steps) => {
    expect(read(...steps)).toBeNull()
  })
})

describe('state.json', () => {
  it('a new one is read again', () => {
    const w = flow()
    expect(readState(JSON.parse(JSON.stringify(newState(w))), w)).toEqual(newState(w))
    expect(nextStep(w, newState(w))?.id).toBe('1-collect')
  })

  it.each<[string, (s: Record<string, unknown> & { steps: Record<string, Record<string, unknown>> }) => void]>([
    ['an unknown status', (s) => (s.status = 'dancing')],
    ['a step that is not there', (s) => (s.step = 'x')],
    ['a missing step', (s) => delete s.steps['3-prepare']],
    ['an out folder elsewhere', (s) => (s.steps['1-collect'].out = '../../x')],
    ['a command without an id', (s) => (s.command = { pid: 'x' })],
    ['corrections of a review', (s) => (s.corrections = { '2-review': { leaveOut: [], captions: {} } })]
  ])('is damaged with %s', (_, change) => {
    const w = flow()
    const s = JSON.parse(JSON.stringify(newState(w))) as Parameters<typeof change>[0]
    change(s)
    expect(readState(s, w)).toBe('damaged')
  })

  it('keeps what is known of a command that may still run, and only when it is whole', () => {
    const w = flow()
    const root = { pid: 4, startedAt: 1, startedBy: 2, program: 'x.exe', endedAt: null, own: true }
    const command = { pid: 4, startedAt: 1, startedBy: 2, program: 'x.exe' }
    const read = (left: unknown): unknown => readState({ ...newState(w), command: { ...command, left } }, w)
    expect(read([root, { ...root, endedAt: 5, own: false }])).toMatchObject({ command: { left: [{ own: true }, { endedAt: 5 }] } })
    for (const bad of [{}, [null], [{ ...root, pid: 'x' }], [{ ...root, own: 1 }], [{ ...root, endedAt: 'x' }], [command]]) expect(read(bad), JSON.stringify(bad)).toBe('damaged')
    expect(readState({ ...newState(w), anyway: 1 }, w)).toBe('damaged')
  })

  it('tells a newer one from a damaged one', () => {
    const w = flow()
    expect(readState({ ...newState(w), version: 2 }, w)).toBe('newer')
    expect(readState(null, w)).toBe('damaged')
  })

  it('is interrupted when it should be working and nobody is', () => {
    const s = newState(flow())
    expect(shownStatus({ ...s, status: 'working' }, false)).toBe('interrupted')
    expect(shownStatus({ ...s, status: 'checking' }, false)).toBe('interrupted')
    expect(shownStatus({ ...s, status: 'working' }, true)).toBe('working')
    expect(shownStatus({ ...s, status: 'paused' }, false)).toBe('paused')
  })
})

describe('the request of a step', () => {
  it('holds the corrections of its pictures, and later ones do not exist yet', () => {
    const w = flow()
    const s = newState(w)
    s.steps['4-caption'].out = 'steps/4-caption-2'
    s.corrections['4-caption'] = { leaveOut: ['b', 'a'], captions: { a: 'dropped with it', c: 'kept' } }
    const step = w.steps[5] as JobStep
    const r = jobRequest(w, s, step, 'D:\\runs\\mira')
    expect(r).toMatchObject({ kind: 'dataset-check', workflow: 'mira', input: { folder: 'D:\\runs\\mira\\steps\\4-caption-2', leaveOut: ['a', 'b'], captions: { c: 'kept' } } })
    expect(requestOk('run', r)).toBe(true)
    const later = jobRequest(w, s, step, 'D:\\runs\\mira', true)
    expect(later.input).toBe('later')
    expect(requestOk('check', later)).toBe(true)
  })

  it('every step of the eight makes one that fits the contract', () => {
    const w = flow()
    for (const step of w.steps) if (step.type === 'job') expect(requestOk('check', jobRequest(w, newState(w), step, 'D:\\x', true)), step.id).toBe(true)
  })

  it('attempts have their own names', () => {
    expect([1, 2, 12].map((n) => attemptName('6-train', n))).toEqual(['6-train', '6-train-2', '6-train-12'])
  })

  it('only local picture steps are ended by a pause', () => {
    const jobs = flow().steps.filter((s): s is JobStep => s.type === 'job')
    expect(jobs.filter(pausesAtOnce).map((s) => s.kind)).toEqual(['crawl', 'prepare', 'caption'])
    expect(pausesAtOnce({ ...jobs[2], where: { place: 'vast' } })).toBe(false)
  })
})

describe('requests', () => {
  it('reads what the window writes, and nothing else', () => {
    expect(REQUEST_NAME.test(requestName(1_797_780_000_000.7, '0a1b2c3d'))).toBe(true)
    expect(requestName(5, 'ffffffff')).toBe('0000000000005-ffffffff.json')
    expect(readRequest({ request: 'start', more: 1 })).toEqual({ request: 'start' })
    expect(readRequest({ request: 'continue', step: 'a', attempt: 1, leaveOut: ['x'], captions: { y: 'z' }, goOn: true })).toMatchObject({ goOn: true })
    expect(readRequest({ request: 'close', anyway: true })).toEqual({ request: 'close', anyway: true })
    expect(readRequest({ request: 'stop', anyway: true })).toEqual({ request: 'stop' })
    const bad: unknown[] = [
      { request: 'close', anyway: 'yes' }, { request: 'close', anyway: false },
      null, 'start', {}, { request: 'dance' }, { request: 'continue', step: 'a' }, { request: 'rerun', step: 'a' },
      { request: 'continue', step: 'a', attempt: 1, leaveOut: ['../x'], captions: {} },
      { request: 'continue', step: 'a', attempt: 1.5, leaveOut: [], captions: {} },
      { request: 'continue', step: 'a', attempt: 1, leaveOut: [], captions: { x: 1 } }
    ]
    for (const x of bad) expect(readRequest(x), JSON.stringify(x)).toBeNull()
  })

  const around = (more: Partial<Around> = {}): Around => ({
    live: false, openJob: () => false, items: () => new Map([['a', 'from-a'], ['b', null]]), settingsOk: () => true, ...more
  })
  const w = flow()
  /** A state where everything before `step` is done and the step is in `state`. */
  const at = (step: string, state: RunState['steps'][string]['state'], status: RunState['status'], more: object = {}): RunState => {
    const s = newState(w)
    for (const x of w.steps) {
      if (x.id === step) break
      Object.assign(s.steps[x.id], { state: 'done', attempt: 1, out: x.type === 'job' ? `steps/${x.id}` : null })
    }
    Object.assign(s.steps[step], { state, attempt: 1, ...more })
    return { ...s, status, step }
  }
  const go = (s: RunState | null, r: FlowRequest, a: Partial<Around> = {}): RunState | string => {
    const x = answerRequest(w, s, r, around(a))
    return 'no' in x ? x.no : x.state
  }
  const fix = { leaveOut: [], captions: {} }

  it('never changes the state it was given', () => {
    const s = at('2-review', 'waiting-for-you', 'waiting-for-you')
    const before = structuredClone(s)
    go(s, { request: 'continue', step: '2-review', attempt: 1, leaveOut: ['a'], captions: {} })
    go(s, { request: 'rerun', step: '1-collect', settings: null })
    go(s, { request: 'stop' })
    expect(s).toEqual(before)
  })

  it('start: only before the first step was begun', () => {
    expect(go(null, { request: 'start' })).toMatchObject({ status: 'checking' })
    expect(go({ ...newState(w), status: 'failed' }, { request: 'start' })).toMatchObject({ status: 'checking' })
    expect(go(at('3-prepare', 'failed', 'failed'), { request: 'start' })).toMatch(/started already/)
    expect(go(newState(w), { request: 'start' }, { live: true })).toMatch(/started already/)
  })

  it('resume: not a workflow that is over, never started, or working', () => {
    expect(go(null, { request: 'resume' })).toMatch(/not been started/)
    expect(go({ ...newState(w), status: 'done' }, { request: 'resume' })).toMatch(/is over/)
    expect(go(at('3-prepare', 'running', 'working'), { request: 'resume' }, { live: true })).toMatch(/working already/)
    expect(go({ ...at('3-prepare', 'running', 'working'), wanted: 'stop' }, { request: 'resume' }, { live: true })).toMatch(/being stopped/)
    expect(go({ ...at('3-prepare', 'running', 'working'), wanted: 'pause' }, { request: 'resume' }, { live: true })).toMatchObject({ wanted: null })
    const s = at('3-prepare', 'failed', 'failed', { crashedAt: 5 })
    expect(go(s, { request: 'resume' })).toMatchObject({ status: 'working', steps: { '3-prepare': { crashedAt: null } } })
  })

  it('stop and pause only work on something, and stop never weakens close', () => {
    expect(go(null, { request: 'stop' })).toMatch(/nothing to stop/)
    expect(go(at('3-prepare', 'failed', 'failed'), { request: 'pause' })).toMatch(/nothing to pause/)
    const s = { ...at('3-prepare', 'running', 'working'), wanted: 'close' as const }
    expect(go(s, { request: 'stop' }, { live: true })).toMatchObject({ wanted: 'close' })
    // a plain close after one that a lost runner did not finish is plain again; one during the other changes nothing
    expect(go({ ...s, wanted: 'close', anyway: true }, { request: 'close' })).not.toHaveProperty('anyway')
    expect(go({ ...s, wanted: 'close', anyway: true }, { request: 'close' }, { live: true })).toMatchObject({ anyway: true })
    expect(go(s, { request: 'pause' }, { live: true })).toMatch(/being stopped/)
  })

  it('continue: the corrections go to the step that was looked at', () => {
    const s = at('5-review', 'waiting-for-you', 'waiting-for-you')
    expect(go(s, { request: 'continue', step: '5-review', attempt: 1, leaveOut: ['b', 'b'], captions: { a: 'x' } })).toMatchObject({
      status: 'working', corrections: { '4-caption': { leaveOut: ['b'], captions: { a: 'x' } } }, steps: { '5-review': { state: 'done' } }
    })
    expect(go(s, { request: 'continue', step: '5-review', attempt: 1, ...fix }, { live: true })).toMatch(/not waiting/)
    expect(go(s, { request: 'continue', step: '5-review', attempt: 1, leaveOut: ['a'], captions: {} }, { items: () => null })).toMatch(/do not fit/)
    expect(go(at('5-review', 'done', 'working'), { request: 'continue', step: '5-review', attempt: 1, ...fix })).toMatch(/not waiting/)
  })

  it('continue after a dataset check: corrections reach the pictures it was made from, by their own ids', () => {
    const s = at('6-check', 'waiting-for-you', 'waiting-for-you', { verdict: { verdict: 'look', reasons: [] }, out: 'steps/6-check' })
    s.corrections['4-caption'] = { leaveOut: ['before'], captions: { 'from-a': 'old', other: 'stays' } }
    const answer = { request: 'continue' as const, step: '6-check', attempt: 1 }
    expect(go(s, { ...answer, leaveOut: ['b'], captions: { a: 'new' }, goOn: false })).toMatchObject({
      corrections: { '4-caption': { leaveOut: ['before', 'b'], captions: { 'from-a': 'new', other: 'stays' } } },
      steps: { '6-check': { state: 'waiting', attempt: 1, out: null } }
    })
    expect(go(s, { ...answer, ...fix })).toMatch(/does not say/)
    expect(go(s, { ...answer, leaveOut: ['b'], captions: {}, goOn: true })).toMatch(/drop the corrections/)
    expect(go(s, { ...answer, ...fix, goOn: true })).toMatchObject({ steps: { '6-check': { state: 'done' } } })
  })

  it('rerun: nothing before it open, nothing of it running', () => {
    const s = at('8-test', 'done', 'done')
    const again: FlowRequest = { request: 'rerun', step: '7-train', settings: null }
    expect(go(s, again)).toMatchObject({ status: 'working', step: '7-train', steps: { '6-check': { state: 'done' }, '7-train': { state: 'waiting', attempt: 1 } } })
    expect(go(s, again, { openJob: (id) => id === '7-train' })).toMatch(/still be running/)
    expect(go(s, again, { openJob: (id) => id === '4-caption' })).toMatchObject({ status: 'working' })
    expect(go({ ...s, command: { pid: 4, startedAt: 1, startedBy: 1, program: 'x' } }, again)).toMatch(/still be running/)
    expect(go({ ...s, status: 'working' }, again)).toMatch(/still be running/)
    expect(go({ ...s, status: 'closed' }, again)).toMatch(/is over/)
    expect(go(s, { ...again, settings: {} }, { settingsOk: () => false })).toMatch(/settings do not fit/)
    expect(go(s, { ...again, step: '5-review', settings: {} })).toMatch(/settings do not fit/)
    expect(go(s, { ...again, step: 'x' })).toMatch(/no such step/)
    expect(go(at('3-prepare', 'failed', 'failed'), again)).toMatch(/not done yet/)
    // (a machine of this step or a later one is not ended yet)
    expect(go(s, again, { openRental: (id) => id === '8-test' })).toMatch(/is not ended yet\. End it first/)
    expect(go(s, again, { openRental: (id) => id === '4-caption' })).toMatchObject({ status: 'working' })
  })
})
