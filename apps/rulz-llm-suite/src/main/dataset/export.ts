// Dataset generator (0.74.0): a run's kept outputs as training data, in the files the chat export writes (train.jsonl,
// pairs.jsonl, manifest.json), so RulZ LLM Trainer reads them as they are. Email addresses are replaced in every string;
// a failed export leaves nothing behind.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { datasetRows, droppedText, type DatasetRun } from '@shared/dataset'
import { prepareNewFolder } from '../chat/export'
import { LineSink } from '../novel/records'
import { scrub, scrubbedLine } from '../re/traces'

export interface DatasetExportOutcome {
  outDir: string
  train: number
  pairs: number
  dropped: Record<string, number>
}

export async function exportDatasetRun(
  run: DatasetRun,
  outDir: string,
  opts: { undecided: boolean; forbid: readonly string[]; appVersion: string; modelName: (id: string) => string; now?: () => Date }
): Promise<DatasetExportOutcome> {
  const rows = datasetRows(run, { undecided: opts.undecided }, scrub)
  if (!rows.train.length && !rows.pairs.length) {
    const why = opts.undecided ? 'Nothing to export: no usable output is kept or undecided.' : 'Nothing to export yet: keep some outputs first (or export the undecided ones too).'
    throw new Error([why, droppedText(rows.dropped)].filter(Boolean).join(' '))
  }
  const target = await prepareNewFolder(outDir, opts.forbid)
  const tag = Math.random().toString(16).slice(2, 10)
  const sink = (name: string): LineSink => new LineSink(join(target.dir, name), join(target.dir, `.${name}.${tag}.tmp`))
  const train = sink('train.jsonl')
  const pairs = sink('pairs.jsonl')
  const mf = sink('manifest.json')
  try {
    await train.open()
    await pairs.open()
    for (const r of rows.train) await train.write(scrubbedLine(r))
    for (const r of rows.pairs) await pairs.write(scrubbedLine(r))
    await train.commit()
    await pairs.commit()
    const manifest = {
      format: 1,
      kind: 'dataset',
      app: opts.appVersion,
      created: (opts.now ?? (() => new Date()))().toISOString(),
      project: run.title,
      files: { 'train.jsonl': train.count, 'pairs.jsonl': pairs.count },
      models: run.config.models.map((m) => ({ id: m.modelId, name: opts.modelName(m.modelId), temperature: m.temperature, topP: m.topP, maxTokens: m.maxTokens })),
      inputs: run.inputs.length,
      outputs: run.items.length,
      kept: run.items.filter((i) => i.verdict === 'keep').length,
      rejected: run.items.filter((i) => i.verdict === 'reject').length,
      dropped: rows.dropped,
      options: { undecided: opts.undecided, samples: run.config.samples, thinking: run.config.thinkingOff ? 'off' : 'model default', systemPrompt: !!run.config.systemPrompt.trim() }
    }
    await mf.open()
    await mf.write(JSON.stringify(manifest, (_k, v: unknown) => (typeof v === 'string' ? scrub(v) : v), 2))
    await mf.commit()
  } catch (err) {
    await Promise.all([train.abort(), pairs.abort(), mf.abort()])
    for (const n of ['train.jsonl', 'pairs.jsonl', 'manifest.json']) await fs.rm(join(target.dir, n), { force: true }).catch(() => undefined)
    if (target.created) await fs.rmdir(target.dir).catch(() => undefined)
    throw new Error(`The export failed: ${err instanceof Error ? err.message : String(err)}`)
  }
  return { outDir: target.dir, train: train.count, pairs: pairs.count, dropped: rows.dropped }
}
