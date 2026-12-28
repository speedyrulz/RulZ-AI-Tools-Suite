// The speed audit of 2026-12-28 (phone access): the phone gets a project without the step outputs it doesn't show.
import { readFileSync } from 'node:fs'
import { afterEach, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import { CODING_HANDS_OFF_CHANNELS } from '../src/main/agent/codingRuns'
import { stepOutput, withoutOutputs } from '../src/main/project/stepOutputs'
import { isComputerOnly, REMOTE_PATH, RemoteServer } from '../src/main/remote/server'
import { REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { ProjectState, Step, TaskRecord } from '../src/shared/types'

/** Nothing in here may be changed: it is the session's own data. */
function frozen<T>(value: T): T {
  if (value && typeof value === 'object') {
    Object.freeze(value)
    Object.values(value).forEach(frozen)
  }
  return value
}

const step = (taskId: string, i: number, output?: string): Step => ({ id: `${taskId}${i}`, taskId, title: `Step ${i}`, tool: 'run_command', status: 'done', detail: 'npm test', ...(output === undefined ? {} : { output }) })
const long = (name: string): string => `${name} `.repeat(1000)
const task = (id: string): TaskRecord => ({ id, title: id, startedAt: 1, outcome: 'done', files: [{ path: 'a.ts', change: 'changed' }], steps: [step(id, 1, long(id)), step(id, 2, 'one short line'), step(id, 3)] })
const project = (tasks: TaskRecord[]): ProjectState =>
  frozen({ project: { path: 'C:\\p', name: 'p', lastOpened: 1 }, timeline: [{ id: 'i', kind: 'assistant', text: 'Done.', taskId: 'B' }], tasks, running: false, prompt: null, runCommand: null, memory: '', context: null, notes: [] })
const sent = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T

describe('the project as the phone asks for it', () => {
  const state = project([task('A'), task('B')])
  const without = (t: TaskRecord): TaskRecord => ({ ...t, steps: [{ ...step(t.id, 1), outputLeft: true }, t.steps[1], t.steps[2]] })

  it('a phone that asks for nothing special, as every older one does, gets it whole', () => {
    for (const opts of [undefined, null, {}, 'last', { outputs: 'all' }, { outputs: null }]) expect(withoutOutputs(state, opts)).toBe(state)
    expect(withoutOutputs(null, { outputs: 'last' })).toBeNull()
  })

  it("'last' leaves out the long outputs of all tasks but the newest, and marks them", () => {
    const got = sent(withoutOutputs(state, { outputs: 'last' })!)
    expect(got).toEqual({ ...state, tasks: [without(state.tasks[0]), state.tasks[1]] })
    expect(got.tasks[0].steps[0]).not.toHaveProperty('output')
  })

  it("'none' leaves them all out", () => {
    expect(sent(withoutOutputs(state, { outputs: 'none' }))).toEqual({ ...state, tasks: state.tasks.map(without) })
    expect(withoutOutputs(project([]), { outputs: 'last' })?.tasks).toEqual([])
  })

  it('a left out output is there when its step is opened', () => {
    expect(stepOutput(state.tasks, 'A', 'A1')).toBe(long('A'))
    expect(stepOutput(state.tasks, 'A', 'A3')).toBe('')
    for (const [t, s] of [['A', 'B1'], ['C', 'A1'], [undefined, undefined], [{}, 1]]) expect(() => stepOutput(state.tasks, t, s)).toThrow("That step isn't there any more.")
  })
})

describe('over the connection', () => {
  let server: RemoteServer | null = null
  afterEach(async () => {
    await server?.close()
    server = null
  })

  it('a long project is a fraction of the size, with everything but the old outputs in it', async () => {
    const tasks = Array.from({ length: 60 }, (_, t): TaskRecord => ({ ...task(`t${t}`), steps: Array.from({ length: 20 }, (_, i) => step(`t${t}`, i, i % 2 ? 'Wrote 3 lines.' : `${t}.${i} `.repeat(600))) }))
    const state = project(tasks)
    // The two requests as index.ts answers them (see below).
    const answers: Record<string, (...args: unknown[]) => unknown> = {
      'projects:current': (opts) => withoutOutputs(state, opts),
      'task:stepOutput': (_path, t, s) => stepOutput(state.tasks, t, s)
    }
    server = new RemoteServer({ version: '1', name: 'pc', subscribe: () => () => undefined, invoke: async (channel, args) => answers[channel](...args) }, () => undefined)
    await server.listen(['127.0.0.1'], 0, 'tok')
    const ws = new WebSocket(`ws://127.0.0.1:${server.port}${REMOTE_PATH}`)
    await new Promise((r, j) => ws.once('open', r).once('error', j))
    const ask = async (msg: object): Promise<{ size: number; value: unknown; error?: string }> => {
      const reply = new Promise<string>((r) => ws.once('message', (d) => r(d.toString())))
      ws.send(JSON.stringify(msg))
      const text = await reply
      return { size: text.length, ...(JSON.parse(text) as { value: unknown; error?: string }) }
    }
    const invoke = (channel: string, ...args: unknown[]) => ask({ t: 'invoke', id: '1', channel, args })
    await ask({ t: 'hello', token: 'tok', device: 'x', protocol: REMOTE_PROTOCOL })

    const old = await invoke('projects:current')
    expect(old.value).toEqual(state)
    const last = await invoke('projects:current', { outputs: 'last' })
    const none = await invoke('projects:current', { outputs: 'none' })
    expect(last.size).toBeLessThan(old.size / 5)
    expect(none.size).toBeLessThan(last.size)
    const got = last.value as ProjectState
    expect(got.tasks.at(-1)).toEqual(tasks.at(-1))
    expect(got.tasks.flatMap((t) => t.steps.map((s) => s.id))).toEqual(tasks.flatMap((t) => t.steps.map((s) => s.id)))
    expect((await invoke('task:stepOutput', 'C:\\p', 't7', 't74')).value).toBe(tasks[7].steps[4].output)
    expect((await invoke('task:stepOutput', 'C:\\p', 't7', 'gone')).error).toBe("That step isn't there any more.")
    ws.terminate()
  })

  it('both requests are there for the phone, also while a coding practice run goes', () => {
    const index = readFileSync(new URL('../src/main/index.ts', import.meta.url), 'utf8')
    expect(index).toContain("handle('projects:current', (opts) => withoutOutputs(currentState(), opts))")
    expect(index).toContain("handle('task:stepOutput', (path, taskId, stepId) => stepOutput(requireSession(path).data.tasks, taskId, stepId))")
    for (const channel of ['projects:current', 'task:stepOutput']) {
      expect(isComputerOnly(channel)).toBe(false)
      expect(CODING_HANDS_OFF_CHANNELS.has(channel as never)).toBe(false)
    }
  })
})
