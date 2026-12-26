import { describe, expect, it } from 'vitest'
import { answerRequest, newState, type Around, type FlowRequest, type RunState, type Workflow } from '@shared/flow/run'
import { groupOf, offersOf, unsureStep } from '@shared/flow/view'
import type { StepStateV } from '@shared/flow/window'

const w: Workflow = {
  version: 1,
  name: 'mira_v1',
  steps: [
    { id: 'collect', type: 'job', app: 'rulz-image-crawler', kind: 'crawl', input: null, where: { place: 'this-pc' }, settings: {} },
    { id: 'look', type: 'review', of: 'collect' },
    { id: 'train', type: 'job', app: 'rulz-trainer', kind: 'train', input: 'collect', where: { place: 'this-pc' }, settings: {} }
  ]
}

function state(change: (s: RunState) => void): RunState {
  const s = newState(w)
  change(s)
  return s
}

const around = (live: boolean): Around => ({ live, openJob: () => false, items: () => new Map(), settingsOk: () => true })

/** A button is only offered when the runner would take its request. */
function takes(s: RunState | null, live: boolean, r: FlowRequest): boolean {
  return !('no' in answerRequest(w, s, r, around(live)))
}

describe('groupOf', () => {
  it('puts every shown status in one group', () => {
    expect(groupOf('working')).toBe('running')
    expect(groupOf('checking')).toBe('running')
    expect(groupOf('waiting-for-you')).toBe('waiting')
    expect(groupOf('interrupted')).toBe('waiting')
    expect(groupOf('paused')).toBe('waiting')
    expect(groupOf('failed')).toBe('waiting')
    expect(groupOf('done')).toBe('finished')
    expect(groupOf('stopped')).toBe('finished')
    expect(groupOf('closed')).toBe('finished')
  })

  it('a finished one with something left about a rented machine waits for the user; one that is ending its machine does not', () => {
    for (const machine of ['left', 'unclear', 'unread'] as const) for (const shown of ['done', 'stopped', 'closed'] as const) expect(groupOf(shown, machine), machine).toBe('waiting')
    expect(groupOf('working', 'ending')).toBe('running')
    expect(groupOf('done', 'ending')).toBe('finished')
    expect(groupOf('interrupted', 'left')).toBe('waiting')
  })
})

describe('offersOf with a rented machine', () => {
  it('of one whose state is lost only Stop and Close are offered', () => {
    const o = offersOf(w, state((x) => (x.status = 'failed')), false, true)
    expect(o).toEqual({ start: false, pause: false, resume: false, stop: true, close: true, closeAnyway: false, answer: false, busy: false })
    expect(offersOf(w, null, true, true)).toMatchObject({ stop: false, close: true, busy: true })
  })

  it('while its machine is being ended it can be neither paused nor stopped, and closed once', () => {
    const ending = (after: 'stopped' | 'closed'): RunState => state((x) => Object.assign(x, { status: 'working', after }))
    expect(offersOf(w, ending('stopped'), true)).toMatchObject({ pause: false, stop: false, close: true, busy: true })
    expect(offersOf(w, ending('closed'), true)).toMatchObject({ pause: false, stop: false, close: false, busy: true })
    // (cut off there: it can be ended again)
    expect(offersOf(w, ending('stopped'), false)).toMatchObject({ stop: true, close: true, busy: false })
  })

  it('a close that left a machine offers Close anyway, with no program left either', () => {
    expect(offersOf(w, state((x) => Object.assign(x, { status: 'failed', after: 'closed' })), false).closeAnyway).toBe(true)
    expect(offersOf(w, state((x) => Object.assign(x, { status: 'failed', after: 'stopped' })), false).closeAnyway).toBe(false)
  })
})

describe('offersOf', () => {
  it('offers Start and Close for a workflow that was made but never begun', () => {
    const o = offersOf(w, null, false)
    expect(o.start && o.close).toBe(true)
    expect(o.resume || o.stop || o.pause || o.closeAnyway).toBe(false)
    expect(takes(null, false, { request: 'start' })).toBe(true)
  })

  it('offers Pause, Stop and Close while it works', () => {
    const s = state((x) => {
      x.status = 'working'
      x.steps.collect.attempt = 1
      x.steps.collect.state = 'running'
    })
    const o = offersOf(w, s, true)
    expect([o.pause, o.stop, o.close, o.start, o.resume, o.busy]).toEqual([true, true, true, false, false, false])
    for (const r of ['pause', 'stop', 'close'] as const) expect(takes(s, true, { request: r })).toBe(true)
  })

  it('waits while a stop is under way, but a close may still be asked', () => {
    const s = state((x) => {
      x.status = 'working'
      x.wanted = 'stop'
      x.steps.collect.attempt = 1
    })
    const o = offersOf(w, s, true)
    expect(o.busy).toBe(true)
    expect(o.stop || o.pause || o.resume).toBe(false)
    expect(o.close).toBe(true)
  })

  it('offers Resume for a pause being taken back, and for an interrupted run', () => {
    const paused = state((x) => {
      x.status = 'working'
      x.wanted = 'pause'
      x.steps.collect.attempt = 1
    })
    expect(offersOf(w, paused, true).resume).toBe(true)
    expect(takes(paused, true, { request: 'resume' })).toBe(true)
    const gone = state((x) => {
      x.status = 'working'
      x.steps.collect.attempt = 1
    })
    const o = offersOf(w, gone, false)
    expect(o.resume && o.stop && o.close).toBe(true)
    expect(takes(gone, false, { request: 'resume' })).toBe(true)
  })

  it('asks for an answer at a review, and does not offer Resume there', () => {
    const s = state((x) => {
      x.status = 'waiting-for-you'
      x.step = 'look'
      x.steps.collect.attempt = 1
      x.steps.collect.state = 'done'
      x.steps.look.attempt = 1
      x.steps.look.state = 'waiting-for-you'
    })
    const o = offersOf(w, s, false)
    expect(o.answer).toBe(true)
    expect(o.resume).toBe(false)
  })

  it('offers nothing once closed, and only Close once done', () => {
    expect(Object.values(offersOf(w, state((x) => (x.status = 'closed')), false)).some(Boolean)).toBe(false)
    const done = offersOf(w, state((x) => {
      x.status = 'done'
      for (const k of Object.keys(x.steps)) Object.assign(x.steps[k], { attempt: 1, state: 'done' })
    }), false)
    expect(done.close).toBe(true)
    expect(done.start || done.resume || done.stop).toBe(false)
  })

  it('offers Close anyway only after a close that was not certain', () => {
    const unsure = (after: 'stop' | 'close'): RunState =>
      state((x) => {
        x.status = 'failed'
        x.step = 'train'
        x.steps.collect = { ...x.steps.collect, attempt: 1, state: 'done' }
        x.steps.look = { ...x.steps.look, attempt: 1, state: 'done' }
        const t = x.steps.train as StepStateV
        Object.assign(t, { attempt: 1, state: 'failed', unsure: { after, at: 1, programs: [{ pid: 4, program: 'python.exe', startedAt: 1, longJob: true }] } })
      })
    const afterClose = unsure('close')
    expect(unsureStep(w, afterClose)?.unsure?.programs[0].pid).toBe(4)
    expect(offersOf(w, afterClose, false).closeAnyway).toBe(true)
    expect(offersOf(w, afterClose, true).closeAnyway).toBe(false)
    expect(takes(afterClose, false, { request: 'close', anyway: true })).toBe(true)
    const afterStop = offersOf(w, unsure('stop'), false)
    expect(afterStop.closeAnyway).toBe(false)
    expect(afterStop.close && afterStop.stop).toBe(true)
  })
})
