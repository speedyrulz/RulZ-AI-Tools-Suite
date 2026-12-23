import { mkdirSync, mkdtempSync, rmSync, promises as fs } from 'node:fs'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { AgentEvent, TaskRecord, WireMessage } from '@shared/types'
import { compactCallArgs, compactToolResult, estimateTokens, mechanicalSummary, transcript } from '../src/main/agent/context'
import { parseRunLine, parseShareLine } from '../src/main/agent/prompt'
import { practiceTask } from '../src/main/agent/reTasks'
import { ProjectSession, type SessionDeps } from '../src/main/agent/session'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions, type MockRequest, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-audit-session-'))
afterAll(() => rmSync(base, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

const MODEL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const EMOJI = '\u{1F4E6}'
const call = (name: string, args: unknown): { name: string; args: unknown } => ({ name, args })
const write = (path: string, content: unknown = 'x\n'): { name: string; args: unknown } => call('write_file', { path, content, summary: `Writing ${path}` })
const ok = (s: string): boolean => (s as string & { isWellFormed(): boolean }).isWellFormed()

type StartOpts = Parameters<ProjectSession['start']>[1]
interface Harness {
  s: ProjectSession
  root: string
  requests: MockRequest[]
  end: () => Promise<TaskRecord>
  run: (text: string, opts?: StartOpts) => Promise<TaskRecord>
  redo: (id: string, text?: string) => Promise<TaskRecord>
  /** The messages of the last chat turn. */
  last: () => NonNullable<MockRequest['body']['messages']>
  notices: () => string[]
}

const closers: (() => Promise<void>)[] = []
afterEach(async () => {
  for (const c of closers.splice(0)) await c()
})

let n = 0
async function harness(mock: MockOptions, o: { toolServers?: SessionDeps['toolServers']; onEvent?: (e: AgentEvent, s: ProjectSession) => void; settings?: object } = {}): Promise<Harness> {
  const m = await startMockRulz(mock)
  const root = join(base, `project-${++n}`)
  mkdirSync(root)
  const data = join(base, `data-${n}`)
  const store = new ProjectStore(data)
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(data, 'trash'), { recursive: true })
    await fs.rename(abs, join(data, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const ended: ((t: TaskRecord) => void)[] = []
  const settings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MODEL, maxSteps: 500, ...o.settings }
  const s: ProjectSession = new ProjectSession(emptyProject(root), {
    client: new RulzClient(() => ({ url: m.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      o.onEvent?.(e, s)
      if (e.type === 'prompt' && e.prompt?.kind === 'approval') {
        const id = e.prompt.id
        setTimeout(() => s.answer(id, { kind: 'approval', decision: 'allow' }), 5)
      }
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => [{ id: MODEL, loaded: true, loadedContext: 65536 }],
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash,
    checkSyntax: async () => null,
    toolServers: o.toolServers
  })
  closers.push(async () => {
    await s.close()
    await m.close()
  })
  const end = (): Promise<TaskRecord> => new Promise((r) => ended.push(r))
  return {
    s,
    root,
    requests: m.requests,
    end,
    run: (text, opts) => {
      const e = end()
      s.start(text, opts)
      return e
    },
    redo: async (id, text) => {
      const e = end()
      await s.redo(id, text)
      return e
    },
    last: () => m.requests.filter((r) => r.body.stream).at(-1)!.body.messages!,
    notices: () => s.data.timeline.flatMap((i) => (i.kind === 'notice' ? [i.text] : []))
  }
}

/** Ten steps that fill a 16K context, so the older ones are folded into the summary while the task runs. */
const longTask = (_r: MockRequest, i: number): MockTurn =>
  i < 10 ? { content: `step ${i} ${'word '.repeat(1200)}`, toolCalls: [write(`f${i}.js`, 'const a = 1;\n'.repeat(1500))] } : { content: 'Done.' }

const request = (s: ProjectSession, task: TaskRecord): string => s.data.timeline.find((i) => i.kind === 'user' && i.taskId === task.id)!.id

describe('removing or repeating a request', () => {
  it('keeps the note about an earlier Undo when the next request is run again or deleted', async () => {
    const h = await harness({ turns: [{ toolCalls: [write('a.txt')] }, { content: 'Built a.txt.' }] })
    await h.run('Make a.txt')
    await h.s.undo()
    let b = await h.run('Now add a title')
    expect(JSON.stringify(h.last())).toContain('Undo last task')
    b = await h.redo(b.id)
    expect(JSON.stringify(h.last())).toContain('Undo last task')
    b = await h.redo(b.id, 'Add a subtitle')
    expect(JSON.stringify(h.last()).split('Undo last task')).toHaveLength(2)
    // Never sent as fields of their own.
    expect(h.last().some((m) => 'notes' in m || 'task' in m)).toBe(false)
    await h.s.deleteItem(request(h.s, b))
    await h.run('Something else')
    expect(JSON.stringify(h.last())).toContain('Undo last task')
  }, 30_000)

  it('moves such a note to the request after the deleted one, since later tasks change files again', async () => {
    const h = await harness({ turns: [{ toolCalls: [write('a.txt')] }, { content: 'Built a.txt.' }] })
    await h.run('Make a.txt')
    await h.s.undo()
    const b = await h.run('What is this?')
    await h.run('Next one')
    await h.s.deleteItem(request(h.s, b))
    expect(h.s.data.notes).toEqual([])
    await h.run('Last one')
    const users = h.last().filter((m) => m.role === 'user').map((m) => m.content)
    expect(users.find((c) => c.includes('Undo last task'))).toMatch(/Next one$/)
    expect(users.at(-1)).toBe('Last one')
  }, 30_000)

  it('tells the model when part of the removed task is in the summary', async () => {
    const h = await harness({ nCtx: 16384, turns: longTask })
    const a = await h.run('Build the big app')
    expect(h.s.data.summary).not.toBe('')
    const b = await h.redo(a.id, 'Say hello')
    const text = JSON.stringify(h.last().slice(1))
    expect(text).toContain('files are back to how they were before the task')
    expect(text).toContain('The first try no longer counts')
    expect(text).not.toContain("Don't act on it any more")
    expect(b.outcome).toBe('done')
  }, 60_000)

  it('run again does not tell the model to ignore a request it never got', async () => {
    let bad = true
    const h = await harness({ propsFor: () => (bad ? { status: 503, error: 'failed to load model' } : undefined) })
    const a = await h.run('Make a todo app')
    expect(a.outcome).toBe('error')
    bad = false
    const b = await h.redo(a.id)
    expect(h.last().at(-1)!.content).toBe('Make a todo app')
    // A request that was sent, but is no longer in the history (an older version's data), is still told, without the contradiction.
    for (const m of h.s.data.messages) delete m.task
    await h.redo(b.id)
    expect(JSON.stringify(h.last())).toContain('The first try no longer counts')
    expect(JSON.stringify(h.last())).not.toContain("Don't act on it any more")
  }, 30_000)
})

it('run again of a request the model never got says nothing about undoing it either', async () => {
  let bad = true
  const h = await harness({ propsFor: () => (bad ? { status: 503, error: 'failed to load model' } : undefined) })
  const a = await h.run('Make a todo app')
  // Something in the folder changed while the model was loading.
  a.files = [{ path: 'log.txt', change: 'created' }]
  bad = false
  await h.redo(a.id)
  expect(h.last().at(-1)!.content).toBe('Make a todo app')
}, 30_000)

it('unloads extra tools that do not fit the context of the next task', async () => {
  const model = { id: MODEL, state: 'loaded' as const, loaded_context_length: 131072 }
  const tools = [1, 2, 3, 4, 5, 6].map((i) => ({ qualifiedName: `rea__t${i}`, server: 'rea', name: `t${i}`, description: 'd'.repeat(9000), inputSchema: { type: 'object' }, destructive: false }))
  const toolServers = {
    configured: async () => ['rea'],
    status: () => ({ configPath: '', error: null, servers: [{ name: 'rea', state: 'connected', tools: 6, log: [] }] }),
    start: async () => undefined,
    find: (q: string) => tools.find((t) => t.qualifiedName === q),
    search: () => tools,
    instructions: () => [],
    call: async () => ({ text: '', isError: false })
  } as unknown as SessionDeps['toolServers']
  const h = await harness(
    { models: [model], propsFor: () => ({ nCtx: model.loaded_context_length }), turns: [{ toolCalls: [call('load_tools', { names: tools.map((t) => t.qualifiedName) })] }] },
    { toolServers }
  )
  await h.run('one')
  expect(JSON.stringify(h.requests.at(-1)!.body.tools)).toContain('rea__t6')
  model.loaded_context_length = 16384
  await h.run('two')
  expect(estimateTokens(JSON.stringify(h.requests.at(-1)!.body.tools))).toBeLessThan(16384 * 0.8)
}, 30_000)

describe('replies without a usable answer', () => {
  it('says so when every tool call came as plain text', async () => {
    const h = await harness({ turns: () => ({ content: '<tool_call>\n<function=write_file>\n<parameter=path>\na.txt' }) })
    const t = await h.run('Make a.txt')
    expect(t.outcome).toBe('error')
    expect(h.requests).toHaveLength(4)
    expect(h.notices().join()).toContain('as plain text')
  }, 30_000)

  it('asks again after a reply that was only thinking', async () => {
    const h = await harness({ turns: [{ reasoning: 'I need to write it. <tool_call>', content: '' }, { toolCalls: [write('a.txt')] }, { content: 'Made it.' }] })
    const t = await h.run('Make a page')
    expect(t.outcome).toBe('done')
    expect(t.steps).toHaveLength(1)
    expect(h.requests[1].body.messages!.at(-1)!.content).toContain('no answer and no tool call')
    expect(h.requests[1].body.messages!.some((m) => m.role === 'assistant')).toBe(false)
  }, 30_000)

  it('takes closing words that came with the finished checklist as the answer', async () => {
    const plan = (status: string): { name: string; args: unknown } => call('set_plan', { items: [{ text: 'Make a.txt', status }] })
    const h = await harness({ turns: [{ content: 'Done: open a.txt.', toolCalls: [plan('done')] }, { content: '' }] })
    expect((await h.run('Make a.txt')).outcome).toBe('done')
    expect(h.requests).toHaveLength(2)
    expect(h.notices().join()).not.toContain('without a final answer')
    // With work left on the checklist it is asked to go on.
    const g = await harness({ turns: [{ content: 'First a plan.', toolCalls: [plan('doing')] }, { content: '' }, { content: 'Made it.' }] })
    await g.run('Make a.txt')
    expect(g.requests).toHaveLength(3)
    // So it is when the owner wrote something meanwhile.
    let noted = false
    const n = await harness(
      { turns: [{ content: 'Done: open a.txt.', toolCalls: [plan('done')] }, { content: '' }, { content: 'Blue now.' }] },
      { onEvent: (e, s) => void (e.type === 'plan' && !noted && ((noted = true), s.addNote('Make it blue'))) }
    )
    await n.run('Make a.txt')
    expect(n.requests).toHaveLength(3)
  }, 30_000)

  it('and tells the owner when that does not help', async () => {
    const h = await harness({ turns: () => ({ reasoning: 'Hmm.', content: '' }) })
    expect((await h.run('Make a page')).outcome).toBe('error')
    expect(h.requests).toHaveLength(4)
    expect(h.notices().join()).toContain('without an answer')
    // With work done, the work counts and the owner is told there is no final answer.
    const g = await harness({ turns: (_r, i) => (i ? { reasoning: 'Hmm.', content: '' } : { toolCalls: [write('a.txt')] }) })
    expect((await g.run('Make a page')).outcome).toBe('done')
    expect(g.notices().join()).toContain('without a final answer')
  }, 30_000)
})

it('a note sent while the notes are being tidied up goes into the next turn', async () => {
  let noted = false
  let h!: Harness
  h = await harness({
    nCtx: 16384,
    complete: () => {
      if (!noted) h.s.addNote('USE BLUE', true)
      noted = true
      return undefined
    },
    turns: (r, i) => (noted ? { content: 'Done.' } : longTask(r, i))
  })
  await h.run('Build')
  expect(noted).toBe(true)
  const first = h.requests.findIndex((r) => !r.body.stream)
  const next = h.requests.slice(first + 1).find((r) => r.body.stream)!
  expect(JSON.stringify(next.body.messages)).toContain('USE BLUE')
}, 60_000)

describe('only this task counts', () => {
  const practice = (id: string): [string, StartOpts] => {
    const p = practiceTask({ target: 'C:\\work\\xor.exe', prompt: 'Key?', family: 'xor', tier: 't1' }, id, false, false)
    return [p.text, { shown: p.shown, re: p.info, batch: true }]
  }

  it('a practice task without an answer is not graded with the one before', async () => {
    const h = await harness({ turns: (_r, i) => (i ? { reasoning: 'Hmm.', content: '' } : { content: 'ANSWER: 42' }) })
    expect((await h.run(...practice('xor-1'))).re?.practice?.passed).toBe(true)
    const second = await h.run(...practice('xor-1'))
    expect(second.outcome).toBe('done')
    expect(second.re?.practice).toMatchObject({ passed: false, answer: null })
  }, 30_000)

  it('Run my app and Share my app do not use an old line', async () => {
    // (One step in each task, so the empty answer at its end is not an error of its own.)
    const step = { toolCalls: [call('list_files', {})] }
    const h = await harness({
      turns: (r, i) => {
        if (i === 0) return { toolCalls: [write('old.exe')] }
        if (i === 1) return { content: 'RUN: npm start\nSHARE: old.exe' }
        return r.body.messages!.at(-1)!.role === 'user' && !r.body.messages!.at(-1)!.content.includes('no answer') ? step : { content: '' }
      }
    })
    await h.run('Build it')
    await h.run('How do I run it?', { howToRun: true })
    expect(h.s.data.runCommand).toBeNull()
    await h.run('Share it', { share: true })
    expect(h.notices().join()).toContain("couldn't find a packaged file")
  }, 30_000)
})

it('counts the tool rounds of a task whatever is folded away', async () => {
  const h = await harness({ nCtx: 16384, turns: longTask })
  expect(h.s.taskToolRounds).toBe(0)
  await h.run('Build the big app')
  expect(h.s.data.messages.filter((m) => m.tool_calls?.length).length).toBeLessThan(10)
  expect(h.s.taskToolRounds).toBe(10)
  await h.run('And now?')
  expect(h.s.taskToolRounds).toBe(0)
}, 60_000)

it('shows what is written when a JSON file comes as an object', async () => {
  const details: string[] = []
  const h = await harness(
    { turns: [{ toolCalls: [write('package.json', { scripts: { postinstall: 'node evil.js' } })] }] },
    { settings: { approval: 'careful' }, onEvent: (e) => void (e.type === 'prompt' && e.prompt?.kind === 'approval' && details.push(e.prompt.detail ?? '')) }
  )
  await h.run('Make it')
  expect(details.join()).toContain('node evil.js')
}, 30_000)

describe('emoji at a cut', () => {
  it('no shortened text holds half of one', () => {
    for (const pad of [0, 1]) {
      const text = 'x'.repeat(499 - pad) + EMOJI + 'y'.repeat(1000) + EMOJI + 'z'.repeat(199 - pad)
      const c = compactCallArgs({ id: '1', type: 'function', function: { name: 'write_file', arguments: JSON.stringify({ content: text }) } })
      expect(ok((JSON.parse(c.function.arguments) as { content: string }).content)).toBe(true)
      expect(ok(compactToolResult(text))).toBe(true)
      const m: WireMessage[] = [{ role: 'user', content: 'a'.repeat(299 - pad) + EMOJI + 'b'.repeat(50) }]
      expect(ok(mechanicalSummary(m))).toBe(true)
      expect(ok(transcript([{ role: 'user', content: EMOJI.repeat(50) }], 21 - pad))).toBe(true)
    }
  })

  it('and half of one from elsewhere never reaches the server', async () => {
    const h = await harness({ turns: [{ toolCalls: [call('write_file', '{"path":"a.txt","content":"box \\ud83d"}')] }] })
    await h.run('Look: \ud83d')
    const seen = h.last()
    expect(seen.every((m) => ok(m.content))).toBe(true)
    const args = JSON.parse(seen.find((m) => m.tool_calls)!.tool_calls![0].function.arguments) as { path: string; content: string }
    expect(args.path).toBe('a.txt')
    expect(ok(args.content)).toBe(true)
  }, 30_000)
})

describe('when summaries fail', () => {
  it('the summary stays small and keeps the newest', async () => {
    let step = 0
    const h = await harness({
      nCtx: 16384,
      complete: () => ({ status: 500, error: 'down' }),
      // 24 steps, then an answer.
      turns: (_r, i) => (i % 25 === 24 ? { content: 'word '.repeat(1800) } : { content: `Step ${step++}: ${'I will do this now. '.repeat(12)}`, toolCalls: [call('list_files', { path: '.', depth: (i % 4) + 1, summary: 'x'.repeat(150) })] })
    })
    for (let t = 0; t < 4; t++) await h.run(`Task ${t} please`)
    expect(h.s.data.summary.length).toBeGreaterThan(1000)
    expect(h.s.data.summary.length).toBeLessThanOrEqual(8000)
    expect(h.s.data.summary).toContain('Task 2 please')
  }, 60_000)

  it('a summary that an older version let grow is cut in the request', async () => {
    const h = await harness({ nCtx: 16384 })
    h.s.data.summary = Array.from({ length: 2000 }, (_, i) => `- Step number ${i} of long ago`).join('\n')
    await h.run('Hello')
    const system = h.last()[0].content
    expect(estimateTokens(system)).toBeLessThan(16384 * 0.8)
    expect(system).toContain('Step number 1999')
    expect(system).not.toContain('Step number 5 ')
  }, 30_000)

  it('the summary made without the model keeps the requests and the newest steps', () => {
    const m: WireMessage[] = [
      { role: 'user', content: 'Build a shop', task: 't' },
      ...Array.from({ length: 60 }, (_, i): WireMessage => ({ role: 'assistant', content: `Step ${i} ${'z'.repeat(190)}` }))
    ]
    const s = mechanicalSummary(m)
    expect(s.length).toBeLessThanOrEqual(6000)
    expect(s).toContain('Build a shop')
    expect(s).toContain('Step 59')
    expect(s).not.toContain('Step 3 ')
  })
})

it('reads RUN and SHARE lines with bold around them', () => {
  for (const line of ['**RUN: npm start**', '**RUN:** npm start', 'RUN: **npm start**', '**RUN: `npm start`**', 'RUN:**npm start**', '**RUN:** `npm start`']) expect(parseRunLine(`It works.\n${line}`), line).toBe('npm start')
  expect(parseShareLine('**SHARE: dist/app.exe**')).toBe('dist/app.exe')
  // A command's own asterisks stay.
  expect(parseRunLine('RUN: npx serve dist/**')).toBe('npx serve dist/**')
  expect(parseRunLine('**RUN:** npx serve dist/**')).toBe('npx serve dist/**')
})

it("waits longer for the server than fetch's own limit", async () => {
  const server = createServer((req, res) => {
    req.resume()
    // A load, then a long silence in the middle of the reply.
    setTimeout(() => {
      if (req.url === '/quick') return void res.end('late')
      if (req.url!.startsWith('/props')) return void res.end('{"n_ctx":4096}')
      res.write('\n')
      setTimeout(() => res.end(req.headers['x-stream'] ? 'data: {"choices":[{"delta":{"content":"late"},"finish_reason":"stop"}]}\n\n' : '{"choices":[{"message":{"content":"late"}}]}'), 2500)
    }, 2500)
  })
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
  await fetch('data:,')
  // Node's 5 minutes, made half a second for this test.
  const pools = globalThis as unknown as Record<symbol, object>
  const keys = ['undici.globalDispatcher.1', 'undici.globalDispatcher.2'].map((k) => Symbol.for(k)).filter((k) => pools[k])
  const before = keys.map((k) => pools[k])
  const Pool = before[0].constructor as new (o: object) => { destroy(): Promise<void> }
  const impatient = new Pool({ headersTimeout: 500, bodyTimeout: 500 })
  for (const k of keys) pools[k] = impatient
  try {
    const client = new RulzClient(() => ({ url, apiKey: '' }))
    const messages: WireMessage[] = [{ role: 'user', content: 'x' }]
    const [plain, props, summary, turn] = await Promise.all([
      fetch(`${url}/quick`).then(() => 'answered', () => 'gave up'),
      client.modelProps('m'),
      client.complete('m', messages, 10),
      client.streamTurn({ model: 'm', messages }, new AbortController().signal, {}, { 'x-stream': '1' })
    ])
    expect(plain).toBe('gave up')
    expect(props.nCtx).toBe(4096)
    expect(summary).toBe('late')
    expect(turn.content).toBe('late')
  } finally {
    keys.forEach((k, i) => (pools[k] = before[i]))
    await impatient.destroy()
    server.closeAllConnections()
    await new Promise((r) => server.close(r))
  }
}, 30_000)
