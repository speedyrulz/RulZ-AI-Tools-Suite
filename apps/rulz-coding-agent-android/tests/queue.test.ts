import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { QueueItem, QueueState } from '@shared/types'

const { invoke, listeners, toastError } = vi.hoisted(() => ({
  invoke: vi.fn(async (..._args: unknown[]): Promise<unknown> => undefined),
  listeners: new Map<string, (payload: unknown) => void>(),
  toastError: vi.fn()
}))
vi.mock('../src/lib/api', () => ({
  invoke: (...args: unknown[]) => invoke(...args),
  on: (channel: string, fn: (payload: unknown) => void) => {
    listeners.set(channel, fn)
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('sonner', () => ({ toast: { error: (...a: unknown[]) => toastError(...a), success: vi.fn(), message: vi.fn() } }))

import { QUEUE_MIN_VERSION, computerAtLeast } from '../src/lib/version'
import { queueAddProblem, queueControls, queueOffMachineWarning, queueSummary, QUEUE_MAX_TEXT } from '../src/lib/queueLogic'
import { useQueue } from '../src/stores/queue'
import { useWorkspace } from '../src/stores/workspace'

const PATH = 'C:/p/app'
const item = (status: QueueItem['status'], text: string = status): QueueItem => ({ id: `${text}-id`, text, status })
const state = (items: QueueItem[], extra: Partial<QueueState> = {}): QueueState => ({ projectPath: PATH, items, state: 'idle', ...extra })

describe('queue view (phone)', () => {
  it('sums the queue up in one line', () => {
    expect(queueSummary(state([item('done'), item('running'), item('waiting')], { state: 'running' }))).toBe('Running · 1 of 3 done')
    expect(queueSummary(state([item('running')], { state: 'running', pausing: true }))).toBe('Pausing after this task')
    expect(queueSummary(state([item('failed'), item('waiting')], { state: 'paused', pausedWhy: 'x' }))).toBe('Paused')
    expect(queueSummary(state([item('waiting'), item('paused-here')]))).toBe('2 waiting')
    expect(queueSummary(state([item('done')]))).toBe('Finished')
  })

  it('shows Start only with something waiting, Pause/Stop while running, and Clear when finished ones are idle', () => {
    expect(queueControls(state([item('waiting')]), false)).toMatchObject({ start: true, startDisabled: false, pause: false, stop: false, clear: false })
    // A typed task is running: Start waits (the computer refuses too).
    expect(queueControls(state([item('waiting')]), true)).toMatchObject({ start: true, startDisabled: true })
    expect(queueControls(state([item('running'), item('waiting')], { state: 'running' }), true)).toMatchObject({ start: false, pause: true, stop: true, clear: false })
    expect(queueControls(state([item('running')], { state: 'running', pausing: true }), true)).toMatchObject({ pause: false, stop: true })
    expect(queueControls(state([item('done'), item('paused-here')], { state: 'paused' }), false)).toMatchObject({ start: true, clear: true })
    expect(queueControls(state([item('done')]), false)).toMatchObject({ start: false, clear: true })
  })

  it('warns before a model off the computer, and not for one on it', () => {
    expect(queueOffMachineWarning({ cloud: { tier: 'paid' } as never })).toMatch(/OpenRouter/)
    expect(queueOffMachineWarning({ rental: { label: 'A', reconnecting: false } as never })).toMatch(/rented computer/)
    expect(queueOffMachineWarning({})).toBeNull()
    expect(queueOffMachineWarning(undefined)).toBeNull()
  })

  it('checks a request before sending it', () => {
    expect(queueAddProblem('  ', null)).toMatch(/Type a request/)
    expect(queueAddProblem('x'.repeat(QUEUE_MAX_TEXT + 1), null)).toMatch(/4,000/)
    expect(queueAddProblem('x'.repeat(QUEUE_MAX_TEXT), null)).toBeNull()
    expect(queueAddProblem('ok', state(Array.from({ length: 30 }, (_, i) => item('waiting', `r${i}`))))).toMatch(/at most 30/)
  })

  it('needs RulZ Coding Agent 0.29.0 on the computer', () => {
    expect(computerAtLeast('0.28.0', QUEUE_MIN_VERSION)).toBe(false)
    expect(computerAtLeast('0.29.0', QUEUE_MIN_VERSION)).toBe(true)
  })
})

describe('queue actions (phone)', () => {
  beforeEach(() => {
    invoke.mockReset()
    toastError.mockReset()
    useWorkspace.setState({ project: { path: PATH, name: 'app' } as never })
    useQueue.setState({ queue: null })
  })

  it('loads the open project’s queue and follows queue:changed for it only', async () => {
    invoke.mockResolvedValueOnce(state([item('waiting', 'a')]))
    await useQueue.getState().load()
    expect(invoke).toHaveBeenCalledWith('queue:state', PATH)
    expect(useQueue.getState().queue?.items.map((i) => i.text)).toEqual(['a'])
    listeners.get('queue:changed')!(state([item('running', 'a')], { state: 'running' }))
    expect(useQueue.getState().queue?.state).toBe('running')
    listeners.get('queue:changed')!({ ...state([]), projectPath: 'C:/other' })
    expect(useQueue.getState().queue?.state).toBe('running')
  })

  it('an older computer (queue:state unknown) shows no queue', async () => {
    invoke.mockRejectedValueOnce(new Error('Unknown request "queue:state".'))
    await useQueue.getState().load()
    expect(useQueue.getState().queue).toBeNull()
    expect(toastError).not.toHaveBeenCalled()
  })

  it('adds, removes, moves and clears with the open project', async () => {
    invoke.mockResolvedValue(state([item('waiting', 'a')]))
    expect(await useQueue.getState().add('a')).toBe(true)
    expect(invoke).toHaveBeenLastCalledWith('queue:add', PATH, 'a')
    await useQueue.getState().remove('a-id')
    expect(invoke).toHaveBeenLastCalledWith('queue:remove', PATH, 'a-id')
    await useQueue.getState().move('a-id', -1)
    expect(invoke).toHaveBeenLastCalledWith('queue:move', PATH, 'a-id', -1)
    await useQueue.getState().clearDone()
    expect(invoke).toHaveBeenLastCalledWith('queue:clearDone', PATH)
  })

  it('does not send an empty request, and keeps the text when the computer refuses', async () => {
    expect(await useQueue.getState().add('   ')).toBe(false)
    expect(invoke).not.toHaveBeenCalled()
    invoke.mockRejectedValueOnce(new Error('The queue holds at most 30 requests.'))
    expect(await useQueue.getState().add('one more')).toBe(false)
    expect(toastError).toHaveBeenCalledWith('The queue holds at most 30 requests.')
  })

  it('starts with the yes for a model off the computer, pauses and stops', async () => {
    invoke.mockResolvedValue(state([item('running', 'a')], { state: 'running' }))
    expect(await useQueue.getState().start(true)).toBe(true)
    expect(invoke).toHaveBeenLastCalledWith('queue:start', PATH, true)
    await useQueue.getState().start(false)
    expect(invoke).toHaveBeenLastCalledWith('queue:start', PATH, false)
    await useQueue.getState().pause()
    expect(invoke).toHaveBeenLastCalledWith('queue:pause', PATH)
    await useQueue.getState().stop()
    expect(invoke).toHaveBeenLastCalledWith('queue:stop', PATH)
    invoke.mockRejectedValueOnce(new Error('The queue is running. Pause it first.'))
    expect(await useQueue.getState().start(false)).toBe(false)
    expect(toastError).toHaveBeenCalledWith('The queue is running. Pause it first.')
  })

  it('never shows the queue of the project before while the new one is still being read', async () => {
    useQueue.setState({ queue: state([item('waiting', 'a')]) })
    let answer = (_q: QueueState): void => undefined
    invoke.mockImplementationOnce(() => new Promise((r) => (answer = r as typeof answer)))
    useWorkspace.setState({ project: { path: 'C:/p/other', name: 'other', lastOpened: 0 } })
    const loading = useQueue.getState().load()
    expect(useQueue.getState().queue).toBeNull()
    const other = state([item('waiting', 'b')], { projectPath: 'C:/p/other' })
    answer(other)
    await loading
    expect(useQueue.getState().queue).toEqual(other)
    // Read again after a reconnect: the same project's stays on screen meanwhile.
    invoke.mockImplementationOnce(() => new Promise(() => undefined))
    void useQueue.getState().load()
    expect(useQueue.getState().queue).toEqual(other)
  })

  it('does nothing without an open project', async () => {
    useWorkspace.setState({ project: null })
    expect(await useQueue.getState().add('a')).toBe(false)
    await useQueue.getState().start(false)
    expect(invoke).not.toHaveBeenCalled()
  })
})
