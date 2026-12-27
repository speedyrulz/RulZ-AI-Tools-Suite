// Dataset generator (0.74.0): input parsing, the plan of items, the run loop with a fake chat and gate, verdicts and
// edits, and the training-data export. No model, temp folders only.
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { cleanRun, datasetProblems, datasetRows, fillTemplate, parseCsv, parseInputs, planItems, type DatasetConfig, type DatasetRun } from '../src/shared/dataset'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { DatasetService } from '../src/main/dataset/service'
import { exportDatasetRun } from '../src/main/dataset/export'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})
const tmp = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'rulz-dataset-'))
  dirs.push(d)
  return d
}
const cfg = (over: Partial<DatasetConfig> = {}): DatasetConfig => ({ template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm1', temperature: 0.7, topP: null, maxTokens: 100 }], samples: 1, thinkingOff: true, ...over })

describe('inputs', () => {
  it('reads CSV with quotes, commas and line breaks in cells, and names odd headers', () => {
    expect(parseCsv('a,b\n"x, y","say ""hi""\nthere"\n\n')).toEqual([
      ['a', 'b'],
      ['x, y', 'say "hi"\nthere']
    ])
    expect(parseInputs('Topic,2\nsea,"x"\n', 'csv')).toEqual([{ Topic: 'sea', column2: 'x' }])
  })

  it('reads JSONL objects and strings, and plain lines, dropping empty rows', () => {
    expect(parseInputs('{"q":"one","n":2}\n"two"\n\n{"q":""}', 'jsonl')).toEqual([{ q: 'one', n: '2' }, { input: 'two' }])
    expect(() => parseInputs('{"q":1}\nnope', 'jsonl')).toThrow(/Line 2/)
    expect(parseInputs(' a \n\n b', 'lines')).toEqual([{ input: 'a' }, { input: 'b' }])
  })

  it('gives every column a name of its own when headers clean to the same one', () => {
    expect(parseInputs('item,price (€),price ($)\nlamp,10,11\n', 'csv')).toEqual([{ item: 'lamp', price: '10', 'price 2': '11' }])
    expect(parseInputs('id,id,id 2\n1,2,3\n', 'csv')).toEqual([{ id: '1', 'id 3': '2', 'id 2': '3' }])
    // A header that needs no cleaning keeps its name, also behind one that cleans to it.
    expect(parseInputs('質問,column1\na,b\n', 'csv')).toEqual([{ 'column1 2': 'a', column1: 'b' }])
    expect(parseInputs('{"text.":"c"}\n{"text":"important","text.":"d"}', 'jsonl')).toEqual([{ 'text 2': 'c' }, { text: 'important', 'text 2': 'd' }])
  })

  it('keeps long column names usable as a {{field}}', () => {
    // Cut at 40 characters, the first one would end in a space.
    const [row] = parseInputs(`a question about the garden and its many fine flowers,${'x'.repeat(50)},${'x'.repeat(60)}\none,two,three\n`, 'csv')
    const names = Object.keys(row)
    expect(names).toHaveLength(3)
    expect(names.map((n) => fillTemplate(`{{${n}}}`, row))).toEqual(['one', 'two', 'three'])
  })

  it('fills the template and names what is missing', () => {
    expect(fillTemplate('{{q}} / {{ missing }}', { q: 'hi' })).toBe('hi / ')
    expect(datasetProblems({ title: 't', config: cfg({ template: 'About {{topic}}' }), inputs: [{ input: 'x' }] })).toEqual(['The inputs have no column "topic".'])
    expect(datasetProblems({ title: 't', config: cfg({ template: 'Same for all' }), inputs: [{ input: 'x' }] })[0]).toMatch(/no \{\{field\}\}/)
  })
})

describe('the plan', () => {
  it('goes model by model, then input, then sample, each with a seed', () => {
    let n = 0
    const items = planItems([{ input: 'a' }, { input: 'b' }], cfg({ models: [{ modelId: 'm1', temperature: 1, topP: null, maxTokens: 10 }, { modelId: 'm2', temperature: 1, topP: null, maxTokens: 10 }], samples: 2 }), () => `i${n++}`, () => 0.5)
    expect(items.map((i) => `${i.modelId}:${i.input}:${i.sample}`)).toEqual(['m1:0:0', 'm1:0:1', 'm1:1:0', 'm1:1:1', 'm2:0:0', 'm2:0:1', 'm2:1:0', 'm2:1:1'])
    expect(items.every((i) => i.seed === 1_000_000_000 && i.state === 'pending')).toBe(true)
  })
})

function fakes(opts: { busyFirst?: number; fail?: string } = {}) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  let busy = opts.busyFirst ?? 0
  const loads: string[] = []
  return {
    requests,
    loads,
    chat: {
      countText: async () => null,
      countTokens: async () => null,
      start: async (req: ChatRequest) => {
        requests.push(req)
        const h = handlers.get(req.requestId)!
        const user = String(req.messages[req.messages.length - 1].content)
        setTimeout(() => {
          if (opts.fail && user.includes(opts.fail)) return h({ type: 'error', requestId: req.requestId, error: 'boom' } as StreamEvent)
          h({ type: 'delta', requestId: req.requestId, content: `ok: ${user}` })
          h({ type: 'done', requestId: req.requestId, stats: { stopReason: user.includes('long') ? 'length' : 'eos', predictedTokens: 5, tokensPerSecond: 50 } } as StreamEvent)
        }, 1)
      },
      abort: () => undefined,
      subscribe: (id: string, h: (e: StreamEvent) => void) => {
        handlers.set(id, h)
        return () => handlers.delete(id)
      }
    },
    models: {
      list: () => [{ id: 'm1', name: 'Model one' }, { id: 'm2', name: 'Model two' }],
      ready: () => undefined,
      ensure: async (id: string) => {
        loads.push(id)
        if (id === 'm2' && opts.fail === 'load') throw new Error('no memory')
        return { modelId: id, instanceId: `inst-${id}`, contextLength: 4096 }
      }
    },
    gate: {
      take: (_h: string) => (busy-- > 0 ? 'LLM Suite is already writing a chat reply on the computer.' : () => undefined)
    }
  }
}

async function finished(s: DatasetService, id: string): Promise<DatasetRun> {
  for (let i = 0; i < 1000; i++) {
    const r = await s.read(id)
    if (r.status === 'done' || (r.status === 'idle' && i > 0)) return r
    await new Promise((x) => setTimeout(x, 5))
  }
  throw new Error('timeout')
}

describe('a run', () => {
  it('writes every item, waits while the gate is taken, and keeps the run between starts', async () => {
    const d = tmp()
    const f = fakes({ busyFirst: 2 })
    const changes: DatasetRun[] = []
    let n = 0
    const s = new DatasetService({ userData: d, chat: f.chat, models: f.models as never, gate: f.gate, onChange: (r) => changes.push(r), onDelta: () => undefined, newId: () => `id${n++}`, sleep: async () => undefined })
    const run = await s.create({ title: 'T', config: cfg({ systemPrompt: 'Be brief.' }), inputs: [{ input: 'a' }, { input: 'long b' }] })
    await s.start(run.id)
    const done = await finished(s, run.id)
    expect(done.status).toBe('done')
    expect(done.items.map((i) => [i.state, i.output, i.stopReason])).toEqual([
      ['done', 'ok: Say a', 'eos'],
      ['done', 'ok: Say long b', 'length']
    ])
    expect(changes.some((c) => c.status === 'waiting' && /Waiting: LLM Suite is already writing/.test(c.note ?? ''))).toBe(true)
    expect(f.requests[0]).toMatchObject({ modelId: 'm1', instanceId: 'inst-m1', disableThinking: true, messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Say a' }] })
    expect(f.requests[0].sampling).toMatchObject({ temperature: 0.7, maxTokens: 100, seed: done.items[0].seed })
    await s.stopAll()
    const again = new DatasetService({ userData: d, chat: f.chat, models: f.models as never, gate: f.gate, onChange: () => undefined, onDelta: () => undefined })
    expect((await again.list()).map((x) => [x.title, x.done, x.total])).toEqual([['T', 2, 2]])
  })

  it('marks every item of a model that cannot load, and goes on with the other model', async () => {
    const f = fakes({ fail: 'load' })
    const s = new DatasetService({ userData: tmp(), chat: f.chat, models: f.models as never, gate: f.gate, onChange: () => undefined, onDelta: () => undefined, sleep: async () => undefined })
    const two = cfg({ models: [{ modelId: 'm2', temperature: 1, topP: null, maxTokens: 10 }, { modelId: 'm1', temperature: 1, topP: null, maxTokens: 10 }] })
    const run = await s.create({ title: 'T', config: two, inputs: [{ input: 'a' }, { input: 'b' }] })
    await s.start(run.id)
    const done = await finished(s, run.id)
    expect(done.items.map((i) => [i.modelId, i.state])).toEqual([
      ['m2', 'error'],
      ['m2', 'error'],
      ['m1', 'done'],
      ['m1', 'done']
    ])
    expect(f.loads.filter((x) => x === 'm2')).toHaveLength(1)
    await s.stopAll()
  })

  it('refuses a model that is not in the library and a run with problems', async () => {
    const f = fakes()
    const s = new DatasetService({ userData: tmp(), chat: f.chat, models: f.models as never, gate: f.gate, onChange: () => undefined, onDelta: () => undefined })
    await expect(s.create({ title: 'T', config: cfg({ models: [{ modelId: 'nope', temperature: 1, topP: null, maxTokens: 10 }] }), inputs: [{ input: 'a' }] })).rejects.toThrow(/not in the library/)
    await expect(s.create({ title: '', config: cfg(), inputs: [] })).rejects.toThrow(/name.*inputs/s)
  })

  it('keeps a verdict and an edit, and writes an item again from scratch', async () => {
    const f = fakes()
    const s = new DatasetService({ userData: tmp(), chat: f.chat, models: f.models as never, gate: f.gate, onChange: () => undefined, onDelta: () => undefined, sleep: async () => undefined })
    const run = await s.create({ title: 'T', config: cfg(), inputs: [{ input: 'a' }] })
    await s.start(run.id)
    const done = await finished(s, run.id)
    const id = done.items[0].id
    expect(await s.mark(run.id, id, { verdict: 'keep', edited: 'better' })).toMatchObject({ verdict: 'keep', edited: 'better' })
    expect((await s.mark(run.id, id, { edited: 'ok: Say a' })).edited).toBeNull()
    await s.retry(run.id, [id])
    const again = await finished(s, run.id)
    expect(again.items[0]).toMatchObject({ verdict: null, edited: null, state: 'done' })
    await s.stopAll()
  })
})

describe('training rows and the export', () => {
  const base = (): DatasetRun => {
    let n = 0
    const items = planItems([{ input: 'a' }, { input: 'b' }], cfg({ samples: 2, systemPrompt: 'S' }), () => `i${n++}`)
    const out = ['a1', 'a2', 'b1', 'b2']
    items.forEach((it, k) => Object.assign(it, { state: 'done', output: out[k] }))
    return { id: 'r', title: 'Run', createdAt: 0, updatedAt: 0, config: cfg({ samples: 2, systemPrompt: 'S' }), inputs: [{ input: 'a' }, { input: 'b' }], items, status: 'done', note: null }
  }

  it('trains on kept outputs (edited text first), pairs kept over rejected and edits over the model', () => {
    const run = base()
    Object.assign(run.items[0], { verdict: 'keep', edited: 'A1!' })
    Object.assign(run.items[1], { verdict: 'reject' })
    Object.assign(run.items[2], { verdict: 'keep', stopReason: 'length' })
    const r = datasetRows(run, { undecided: false })
    expect(r.train.map((t) => t.messages)).toEqual([[{ role: 'system', content: 'S' }, { role: 'user', content: 'Say a' }, { role: 'assistant', content: 'A1!' }]])
    expect(r.pairs.map((p) => [p.chosen, p.rejected, p.meta.source])).toEqual([
      ['A1!', 'a1', 'edit'],
      ['A1!', 'a2', 'dataset']
    ])
    expect(r.dropped).toEqual({ cutOff: 1 })
    expect(datasetRows(run, { undecided: true }).train.map((t) => t.messages[2].content)).toEqual(['A1!', 'b2'])
  })

  it('writes the three files into a new folder and refuses when nothing is kept', async () => {
    const run = base()
    run.items[0].verdict = 'keep'
    run.inputs[0] = { input: 'mail me at someone@example.com' }
    const d = tmp()
    const out = join(d, 'export')
    const r = await exportDatasetRun(run, out, { undecided: false, forbid: [], appVersion: '0.74.0', modelName: (id) => `name-${id}` })
    expect([r.train, r.pairs]).toEqual([1, 0])
    const line = readFileSync(join(out, 'train.jsonl'), 'utf8')
    expect(line).not.toContain('someone@example.com')
    const mf = JSON.parse(readFileSync(join(out, 'manifest.json'), 'utf8'))
    expect(mf).toMatchObject({ kind: 'dataset', project: 'Run', files: { 'train.jsonl': 1, 'pairs.jsonl': 0 }, models: [{ id: 'm1', name: 'name-m1' }] })
    await expect(exportDatasetRun(base(), join(d, 'e2'), { undecided: false, forbid: [], appVersion: 'x', modelName: (x) => x })).rejects.toThrow(/keep some outputs/)
  })

  it('reads a saved run back, and a running item comes back pending', () => {
    const run = base()
    run.items[0].state = 'running'
    const back = cleanRun(JSON.parse(JSON.stringify(run)))!
    expect(back.items[0].state).toBe('pending')
    expect(back.status).toBe('done')
    expect(cleanRun({ id: '../x' })).toBeNull()
  })
})
