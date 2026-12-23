// Dataset runs: waiting for the gate, pairs of identical texts, and input files with a byte order mark or
// column names in other scripts.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { datasetRows, parseInputs, type DatasetConfig, type DatasetItem, type DatasetRun } from '../src/shared/dataset'
import { DatasetService } from '../src/main/dataset/service'

const config: DatasetConfig = { template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm1', temperature: 0.7, topP: null, maxTokens: 100 }], samples: 1, thinkingOff: true }

describe('dataset runs', () => {
  it('reports waiting once, not at every check of the gate', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-dataset-audit-'))
    try {
      const waiting: DatasetRun[] = []
      let sleeps = 0
      const s: DatasetService = new DatasetService({
        userData: dir,
        chat: {} as never,
        models: { list: () => [{ id: 'm1', name: 'One' }] } as never,
        gate: { take: () => 'A chat reply is being written.' } as never,
        onChange: (r) => void (r.status === 'waiting' && waiting.push(r)),
        onDelta: () => undefined,
        sleep: async () => {
          if (++sleeps === 5) for (const r of await s.list()) s.stop(r.id, false)
        }
      })
      const run = await s.create({ title: 'T', config, inputs: [{ input: 'a' }] })
      await s.start(run.id)
      for (let i = 0; i < 500 && (await s.read(run.id)).status !== 'idle'; i++) await new Promise((r) => setTimeout(r, 5))
      await s.stopAll()
      expect(sleeps).toBe(5)
      expect(waiting).toHaveLength(1)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('writes no pair whose chosen and rejected texts are the same', () => {
    const item = (id: string, verdict: DatasetItem['verdict'], output: string): DatasetItem => ({ id, input: 0, modelId: 'm1', sample: 0, seed: 1, state: 'done', output, edited: null, verdict, error: null, stopReason: 'eos', tokens: 1, tokensPerSecond: 1 })
    const run: DatasetRun = { id: 'r', title: 'T', createdAt: 0, updatedAt: 0, config: { ...config, samples: 3 }, inputs: [{ input: 'a' }], items: [item('1', 'keep', 'Yes.'), item('2', 'reject', 'Yes.'), item('3', 'reject', 'No.')], status: 'done', note: null }
    const rows = datasetRows(run, { undecided: false })
    expect(rows.pairs.map((p) => [p.chosen, p.rejected])).toEqual([['Yes.', 'No.']])
    expect(rows.dropped).toEqual({ samePair: 1 })
  })
})

describe('input files', () => {
  it('reads JSONL and plain text that start with a byte order mark', () => {
    expect(parseInputs('\uFEFFfirst\nsecond', 'lines')).toEqual([{ input: 'first' }, { input: 'second' }])
    expect(parseInputs('\uFEFF{"input":"first"}\n{"input":"second"}', 'jsonl')).toEqual([{ input: 'first' }, { input: 'second' }])
  })

  it('keeps every JSONL column when the names are not Latin letters', () => {
    const [row] = parseInputs('{"вопрос":"q text","ответ":"a text"}', 'jsonl')
    expect(Object.values(row).sort()).toEqual(['a text', 'q text'])
    // A key keeps its column when a line leaves another key out.
    const rows = parseInputs('{"вопрос":"q1","ответ":"a1"}\n{"ответ":"a2"}', 'jsonl')
    expect(rows).toEqual([{ column1: 'q1', column2: 'a1' }, { column2: 'a2' }])
  })
})
