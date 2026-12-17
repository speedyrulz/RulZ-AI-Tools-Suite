// Guided writing's AI help jobs (src/main/guided/runs.ts) with a fake chat and model library and a real Writing store on
// a temp folder (no model, no GPU): the model gate is held for the whole job and given back on done, error, stop and
// dismiss; the project stays open while a job runs; jobs never write files; replies that do not parse end as errors
// with the raw text; the model lock against window chat requests.
import { mkdtempSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import type { GuidedJob } from '../src/shared/guided'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { GateIpc } from '../src/main/gateIpc'
import { GuidedRuns } from '../src/main/guided/runs'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore } from '../src/main/novel/store'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat, WritingModels } from '../src/main/writing/runs'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

type Reply = string | { chunks: string[]; hold?: Promise<void>; stopReason?: string; error?: string }

function makeChat(reply: (req: ChatRequest, n: number) => Reply) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  const aborts = new Map<string, () => void>()
  const chat: WritingChat = {
    countText: async (_m, text) => Math.ceil(text.length / 4),
    countTokens: async (_m, messages) => messages.reduce((n, m) => n + Math.ceil(String(m.content).length / 4) + 4, 0),
    start: async (req) => {
      requests.push(req)
      const send = (e: StreamEvent): void => handlers.get(req.requestId)?.(e)
      const r = reply(req, requests.length - 1)
      const spec: Exclude<Reply, string> = typeof r === 'string' ? { chunks: [r] } : r
      send({ type: 'progress', requestId: req.requestId, processed: 5, total: 10 })
      for (const c of spec.chunks) send({ type: 'delta', requestId: req.requestId, content: c })
      let stopped = false
      if (spec.hold) await Promise.race([spec.hold, new Promise<void>((res) => aborts.set(req.requestId, () => ((stopped = true), res())))])
      if (spec.error) return send({ type: 'error', requestId: req.requestId, error: spec.error } as StreamEvent)
      send({ type: 'done', requestId: req.requestId, stats: { stopReason: stopped ? 'stopped' : (spec.stopReason ?? 'stop') } } as StreamEvent)
    },
    abort: (id) => aborts.get(id)?.(),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
  return { chat, requests }
}

interface Opts {
  reply?: Parameters<typeof makeChat>[0]
  busy?: () => string | null
  contextLength?: number
  ensureFails?: boolean
  holds?: (owner: string, folder: string) => boolean
}

async function setup(opts: Opts = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-runs-'))
  dirs.push(base)
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Date.now()}`)),
    emit: () => undefined,
    watch: false
  })
  const st = await novel.createProject('Lantern')
  const folder = st.folder
  writeFileSync(join(folder, 'bible', 'mara.md'), '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n')
  writeFileSync(join(folder, 'bible', 'story-overview.md'), '---\nname: Story overview\nkind: lore\n---\n## Premise\nA keeper guards a lamp.\n')
  const c = makeChat(opts.reply ?? (() => JSON.stringify({ values: { role: 'Hero', look: 'Tall.' } })))
  const ensured: string[] = []
  const models: WritingModels = {
    list: () => [{ id: 'm1', name: 'Model One' }],
    ready: (id) => (id === null || id === 'm1' ? { modelId: 'm1', instanceId: 'inst-1', contextLength: opts.contextLength ?? 8192 } : undefined),
    ensure: async (id) => {
      ensured.push(id)
      if (opts.ensureFails) throw new Error('no GPU in tests')
      return { modelId: id, instanceId: 'inst-2', contextLength: 8192 }
    }
  }
  const gate = new ModelGate()
  const gateIpc = new GateIpc({ gate, broadcast: () => undefined, newToken: () => 'tok-1' })
  const events: GuidedJob[] = []
  let n = 0
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: c.chat,
    models,
    gate,
    busyReason: opts.busy,
    holds: opts.holds,
    emit: (j) => events.push(j),
    newId: () => `id${++n}`,
    throttleMs: 0
  })
  return { ...c, novel, folder, runs, gate, gateIpc, events, ensured, models }
}

const RUNNING = ['queued', 'waiting', 'writing']

async function finished(runs: GuidedRuns, folder: string, jobId: string): Promise<GuidedJob> {
  for (let i = 0; i < 2000; i++) {
    const j = runs.list(folder).find((x) => x.id === jobId)
    if (j && !RUNNING.includes(j.status)) return j
    await new Promise((r) => setTimeout(r, 2))
  }
  throw new Error('the job did not finish')
}

async function waitFor(cond: () => boolean): Promise<void> {
  for (let i = 0; i < 2000 && !cond(); i++) await new Promise((r) => setTimeout(r, 2))
  if (!cond()) throw new Error('condition not met')
}

const fillReq = (folder: string, over: Record<string, unknown> = {}) => ({
  folder,
  kind: 'fill',
  template: 'character',
  values: { summary: 'A smuggler.', role: '' },
  before: {},
  name: 'Wren',
  ...over
})

function bibleFiles(folder: string): string[] {
  return readdirSync(join(folder, 'bible')).sort()
}

describe('a fill job', () => {
  it('holds the gate and the project for the whole job, sends one schema request with thinking off, and writes nothing', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const t = await setup({ reply: () => ({ chunks: ['{"values":', '{"role":"Hero","look":"Tall.","summary":"x"}}'], hold }) })
    const filesBefore = bibleFiles(t.folder)
    const job = t.runs.assist(fillReq(t.folder))
    expect(job.status).toBe('queued')
    expect(t.gate.heldBy()).toBe(`guided:${job.id}`)
    await waitFor(() => t.requests.length === 1)
    expect(t.novel.ownersOf(t.folder)).toContain(`job:${job.id}`)
    // The window closing the project does not close it under the job.
    await t.novel.closeProject(t.folder, 'window')
    expect(t.novel.ownersOf(t.folder)).toEqual([`job:${job.id}`])
    expect(t.gate.heldBy()).toBe(`guided:${job.id}`)
    release()
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('done')
    // summary was already filled in the form: dropped by the parser, with a warning.
    expect(done.result).toEqual({ values: { role: 'Hero', look: 'Tall.' } })
    expect(done.warnings.join(' ')).toContain('Summary already has text')
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder)).toEqual([])
    const req = t.requests[0]
    expect(req.resumeKey).toMatch(/^writing:./)
    expect(req.disableThinking).toBe(true)
    expect(req.sampling.thinking).toBe('off')
    expect(req.sampling.maxTokens).toBe(1024)
    expect(JSON.parse(req.sampling.jsonSchema).properties.values.required).not.toContain('summary')
    expect(req.sampling.stop).toEqual([])
    expect(req.messages[1].content).toContain('A keeper guards a lamp.')
    expect(req.messages[1].content).toContain('Mara (character)')
    expect(bibleFiles(t.folder)).toEqual(filesBefore)
    // Every status went out as an event, ending with the finished job.
    expect(t.events.map((e) => e.status)).toContain('writing')
    expect(t.events[t.events.length - 1].status).toBe('done')
  })

  it('a reply that does not parse ends as an error with the raw text; the gate is free again', async () => {
    const t = await setup({ reply: () => 'Sure! Here are some ideas: be brave.' })
    const job = t.runs.assist(fillReq(t.folder))
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('error')
    expect(done.error).toBe('The reply is not valid JSON.')
    expect(done.text).toBe('Sure! Here are some ideas: be brave.')
    expect(done.result).toBeNull()
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder)).toEqual(['window'])
  })

  it('a reply cut off at its limit is an error that says so, with the raw text kept', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{"values":{"role":"He'], stopReason: 'length' }) })
    const done = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder)).id)
    expect(done.status).toBe('error')
    expect(done.error).toContain('cut off')
    expect(done.text).toBe('{"values":{"role":"He')
    expect(t.gate.heldBy()).toBeNull()
  })

  it('a request error ends as an error and gives the gate back', async () => {
    const t = await setup({ reply: () => ({ chunks: [], error: 'The server went away.' }) })
    const done = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder)).id)
    expect(done.status).toBe('error')
    expect(done.error).toBe('The server went away.')
    expect(t.gate.heldBy()).toBeNull()
  })

  it('a model that cannot be loaded fails the job while preparing; gate and project are given back', async () => {
    const t = await setup({ ensureFails: true })
    await t.novel.projectPatch(t.folder, { modelId: 'm9' })
    const done = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder)).id)
    expect(done.status).toBe('error')
    expect(done.error).toContain("The project's model could not be loaded")
    expect(t.ensured).toEqual(['m9'])
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder)).toEqual(['window'])
  })

  it('Stop ends the job as stopped and gives the gate back', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{"val'], hold: new Promise(() => undefined) }) })
    const job = t.runs.assist(fillReq(t.folder))
    await waitFor(() => t.requests.length === 1)
    expect(t.gate.heldBy()).toBe(`guided:${job.id}`)
    t.runs.abort(job.id)
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('stopped')
    expect(t.gate.heldBy()).toBeNull()
    await waitFor(() => !t.runs.hasRunning())
    expect(t.novel.ownersOf(t.folder)).toEqual(['window'])
  })

  it('dismissing a running job stops it, forgets it, and the gate is free once it has ended', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{'], hold: new Promise(() => undefined) }) })
    const job = t.runs.assist(fillReq(t.folder))
    await waitFor(() => t.requests.length === 1)
    t.runs.dismiss(job.id)
    expect(t.runs.list(t.folder)).toEqual([])
    await waitFor(() => !t.runs.hasRunning())
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder)).toEqual(['window'])
  })
})

describe('checks before anything is taken', () => {
  it('refuses bad requests without taking the gate', async () => {
    const t = await setup()
    const bad: [Record<string, unknown>, string][] = [
      [{ kind: 'options', fieldId: 'nope' }, 'That field is not on this form.'],
      [{ kind: 'fill', values: { summary: 'a', role: 'b', look: 'c', personality: 'd', background: 'e', wantsFears: 'f', arc: 'g', relationships: 'h', voice: 'i' } }, 'Every field already has text.'],
      [{ kind: 'sample' }, 'only for the writing style'],
      [{ kind: 'suggest', template: 'overview' }, 'Suggest is for'],
      [{ kind: 'interviewFill', questions: ['Q1'], answers: [] }, 'Every question needs its answer'],
      [{ kind: 'describeStyle', template: 'style', pasted: '  ' }, 'Paste some writing first.'],
      [{ kind: 'nope' }, 'That AI help is not known.'],
      [{ template: 'poem' }, 'That wizard is not known.'],
      [{ folder: 'relative' }, 'full path'],
      [{ values: { role: 5 } }, 'is not text']
    ]
    for (const [over, msg] of bad) {
      expect(() => t.runs.assist(fillReq(t.folder, over))).toThrow(msg)
      expect(t.gate.heldBy()).toBeNull()
    }
    expect(t.requests).toEqual([])
  })

  it('a guided job is refused while a window chat turn holds the gate (also between its tool rounds)', async () => {
    const t = await setup()
    const took = t.gateIpc.take(1, 'chat:turn-1')
    expect(took).toEqual({ token: 'tok-1' })
    // Between two tool rounds no request is in flight, but the turn still holds the gate.
    expect(() => t.runs.assist(fillReq(t.folder))).toThrow('LLM Suite is already writing a chat reply on the computer. Try again when it has finished.')
    t.gateIpc.release(1, 'tok-1')
    const done = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder)).id)
    expect(done.status).toBe('done')
  })

  it('a window chat request without the token is refused while a guided job holds the gate', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{'], hold: new Promise(() => undefined) }) })
    const job = t.runs.assist(fillReq(t.folder))
    expect(() => t.gateIpc.checkRequest(1, { modelId: 'm1' })).toThrow('LLM Suite is already writing a guided writing step on the computer.')
    expect(t.gateIpc.take(1, 'chat:turn-2')).toEqual({ refused: 'LLM Suite is already writing a guided writing step on the computer.' })
    // A second guided job is refused too (one at a time).
    expect(() => t.runs.assist(fillReq(t.folder))).toThrow('a guided writing step')
    t.runs.abort(job.id)
    await waitFor(() => !t.runs.hasRunning())
    expect(t.gate.heldBy()).toBeNull()
  })

  it('busyReason is asked before the gate', async () => {
    const t = await setup({ busy: () => 'LLM Suite is running a benchmark on the computer.' })
    expect(() => t.runs.assist(fillReq(t.folder))).toThrow('LLM Suite is running a benchmark on the computer. Try again when it has finished.')
    expect(t.gate.heldBy()).toBeNull()
  })
})

describe('the other kinds', () => {
  it('sample is prose (no schema) and keeps its text; interviewFill and describeStyle get 2,048 reply tokens', async () => {
    const t = await setup({
      reply: (_req, n) => (n === 0 ? '```\nThe lamp guttered.\n```' : JSON.stringify({ values: { tone: 'Dry.', prose: 'Short sentences.' } }))
    })
    const sample = await finished(t.runs, t.folder, t.runs.assist({ folder: t.folder, kind: 'sample', template: 'style', values: { tone: 'Dry' } }).id)
    expect(sample.status).toBe('done')
    expect(sample.result).toEqual({ text: 'The lamp guttered.' })
    expect(t.requests[0].sampling.jsonSchema).toBe('')
    expect(t.requests[0].sampling.maxTokens).toBe(1024)
    const style = await finished(t.runs, t.folder, t.runs.assist({ folder: t.folder, kind: 'describeStyle', template: 'style', values: {}, pasted: 'He ran. She waited.' }).id)
    expect(style.status).toBe('done')
    expect(t.requests[1].sampling.maxTokens).toBe(2048)
    const fill = await finished(
      t.runs,
      t.folder,
      t.runs.assist({ folder: t.folder, kind: 'interviewFill', template: 'style', values: {}, questions: ['How does it feel?'], answers: ['Dry.'] }).id
    )
    expect(fill.status).toBe('done')
    expect(t.requests[2].sampling.maxTokens).toBe(2048)
  })

  it('suggest leaves out names already in the bible', async () => {
    const t = await setup({ reply: () => JSON.stringify({ cards: [{ name: 'Mara', line: 'x' }, { name: 'Ossian', line: 'A lighthouse keeper.' }] }) })
    const job = await finished(t.runs, t.folder, t.runs.assist({ folder: t.folder, kind: 'suggest', template: 'character', values: {} }).id)
    expect(job.status).toBe('done')
    expect(job.result).toEqual({ cards: [{ name: 'Ossian', line: 'A lighthouse keeper.' }] })
    expect(t.requests[0].messages[1].content).toContain('do not suggest them: Mara')
  })

  it('options carries its field on the job', async () => {
    const t = await setup({ reply: () => JSON.stringify({ options: ['Hero', 'Rival', 'Mentor'] }) })
    const job = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder, { kind: 'options', fieldId: 'role' })).id)
    expect(job.fieldId).toBe('role')
    expect(job.result).toEqual({ options: ['Hero', 'Rival', 'Mentor'] })
  })

  it('a context too small for the form and the reply fails with a sentence', async () => {
    const t = await setup({ contextLength: 900 })
    const job = await finished(t.runs, t.folder, t.runs.assist(fillReq(t.folder)).id)
    expect(job.status).toBe('error')
    expect(job.error).toContain('does not fit in the context')
    expect(t.requests).toEqual([])
    expect(t.gate.heldBy()).toBeNull()
  })
})

describe('phones', () => {
  it('a phone may stop or forget only jobs of projects it holds open', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{'], hold: new Promise(() => undefined) }), holds: (owner) => owner === 'phone:a' })
    const job = t.runs.assist(fillReq(t.folder))
    expect(() => t.runs.abort(job.id, 'phone:b')).toThrow('That project is not open on this phone.')
    expect(() => t.runs.dismiss(job.id, 'phone:b')).toThrow('That project is not open on this phone.')
    expect(t.runs.list(t.folder)).toHaveLength(1)
    t.runs.abort(job.id, 'phone:a')
    expect((await finished(t.runs, t.folder, job.id)).status).toBe('stopped')
  })
})
