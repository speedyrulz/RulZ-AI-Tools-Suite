import { createHash } from 'node:crypto'
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { MAX_MIXES, QuantReportStore } from '../src/main/quant/reports'
import type { QuantMix, QuantOptimizerSettings } from '../src/shared/quant'

let root: string
let reportsDir: string

beforeEach(async () => {
  root = await mkdtemp(path.join(os.tmpdir(), 'mqo-reports-'))
  reportsDir = path.join(root, 'quant', 'reports')
})

afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

function reportObj(over: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    schema: 'mqo/1',
    kind: 'report',
    created: '2026-11-30T10:00:00Z',
    model: { name: 'Model-X.safetensors', sha256: 'a'.repeat(64) },
    non_quantizable_bytes: 1000,
    baseline_step_ms: 120,
    layers: [
      {
        name: 'blocks.0.attn',
        block: 'blocks.0',
        kind: 'linear',
        shape: [4, 4],
        params: 16,
        allowed: ['bf16', 'int8_convrot', 'nvfp4'],
        bytes: { bf16: 32, int8_convrot: 16, nvfp4: 8 },
        error: { int8_convrot: { rel_mse: 0.01 }, nvfp4: { rel_mse: 0.05 } },
        time_ms: { bf16: 1, int8_convrot: 0.8, nvfp4: 0.7 },
      },
      {
        name: 'blocks.0.mlp',
        block: 'blocks.0',
        kind: 'linear',
        shape: [4, 8],
        params: 32,
        allowed: ['bf16', 'int8_convrot'],
        bytes: { bf16: 64, int8_convrot: 32 },
        error: { int8_convrot: { rel_mse: 0.02 } },
        time_ms: { bf16: 2, int8_convrot: 1.5 },
      },
    ],
    ...over,
  }
}

function reportText(over: Record<string, unknown> = {}): string {
  return JSON.stringify(reportObj(over), null, 2)
}

const OPTS = { origin: 'measured' as const, source: null, measureJobId: 'job-1' }

function sha(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

function settings(over: Partial<QuantOptimizerSettings> = {}): QuantOptimizerSettings {
  return { mode: 'error_budget', budget: 0.5, targetGb: 0, speedWeight: 0.2, int8Threshold: 0.03, pins: {}, ...over }
}

function mix(over: Partial<QuantMix> = {}, s: Partial<QuantOptimizerSettings> = {}): QuantMix {
  return { id: 'm-1', name: 'Mix one', settings: settings(s), createdAt: 1, updatedAt: 2, ...over }
}

function counterIds(prefix = 'id'): () => string {
  let n = 0
  return () => `${prefix}-${++n}`
}

function makeStore(extra: { now?: () => number; newId?: () => string } = {}): QuantReportStore {
  return new QuantReportStore({ dir: reportsDir, now: extra.now ?? (() => Date.UTC(2026, 10, 30, 12)), newId: extra.newId ?? counterIds() })
}

describe('add', () => {
  it('stores the three files and returns the meta', async () => {
    const store = makeStore()
    const text = reportText()
    const meta = await store.add(text, { origin: 'measured', source: ' Dir/model.safetensors', measureJobId: 'job-9' })

    expect(meta).toEqual({
      id: 'id-1',
      name: 'Model-X · 2026-11-30',
      origin: 'measured',
      source: ' Dir/model.safetensors',
      modelName: 'Model-X.safetensors',
      modelSha256: 'a'.repeat(64),
      reportSha256: sha(text),
      createdAt: Date.UTC(2026, 10, 30, 12),
      layers: 2,
      hasTiming: true,
      measureJobId: 'job-9',
    })
    const folder = path.join(reportsDir, 'id-1')
    expect((await readdir(folder)).sort()).toEqual(['meta.json', 'mixes.json', 'report.json'])
    expect(await readFile(path.join(folder, 'report.json'), 'utf8')).toBe(text)
    expect(JSON.parse(await readFile(path.join(folder, 'mixes.json'), 'utf8'))).toEqual([])
  })

  it('uses the default id rule and an empty mix list', async () => {
    const store = new QuantReportStore({ dir: reportsDir })
    const meta = await store.add(reportText(), OPTS)
    expect(meta.id).toMatch(/^r-[a-z0-9]+-[a-z0-9]{6}$/)
    expect(meta.id.length).toBeLessThanOrEqual(64)
    const got = await store.get(meta.id)
    expect(got.mixes).toEqual([])
  })

  it('names the report from created, or from now when created is missing', async () => {
    const store = makeStore({ now: () => Date.UTC(2026, 0, 5) })
    const meta = await store.add(reportText({ created: undefined }), OPTS)
    expect(meta.name).toBe('Model-X · 2026-01-05')
  })

  it('reports hasTiming false when a layer or the baseline is not timed', async () => {
    const store = makeStore()
    const noLayerTime = await store.add(
      reportText({
        layers: [
          { name: 'a', block: 'b', kind: 'linear', shape: [1, 1], params: 1, allowed: ['bf16', 'nvfp4'], bytes: { bf16: 2, nvfp4: 1 }, error: {}, time_ms: { bf16: 1 } },
        ],
      }),
      OPTS,
    )
    expect(noLayerTime.hasTiming).toBe(false)
    const noBaseline = await store.add(reportText({ baseline_step_ms: null }), OPTS)
    expect(noBaseline.hasTiming).toBe(false)
    const nullTimes = await store.add(
      reportText({
        layers: [{ name: 'a', block: 'b', kind: 'linear', shape: [1, 1], params: 1, allowed: ['bf16'], bytes: { bf16: 2 }, error: {}, time_ms: null }],
      }),
      OPTS,
    )
    expect(nullTimes.hasTiming).toBe(false)
  })

  it('rejects files that are not an mqo report, with plain messages', async () => {
    const store = makeStore()
    await expect(store.add('not json', OPTS)).rejects.toThrow('This file is not an mqo report.')
    await expect(store.add('[]', OPTS)).rejects.toThrow('This file is not an mqo report.')
    await expect(store.add(reportText({ schema: 'mqo/2' }), OPTS)).rejects.toThrow('This file is not an mqo report.')
    await expect(store.add(reportText({ kind: 'job' }), OPTS)).rejects.toThrow('This file is not an mqo report.')
    await expect(store.add(reportText({ model: { name: '', sha256: 'a'.repeat(64) } }), OPTS)).rejects.toThrow('The report has no model name.')
    await expect(store.add(reportText({ model: { name: 'M', sha256: 'xyz' } }), OPTS)).rejects.toThrow('The report has no valid model checksum.')
    await expect(store.add(reportText({ layers: [] }), OPTS)).rejects.toThrow('The report has no layers.')
    await expect(store.add(reportText({ non_quantizable_bytes: -1 }), OPTS)).rejects.toThrow('The report has no valid non-quantizable size.')
    const badLayer = reportObj()
    ;(badLayer.layers as Array<Record<string, unknown>>)[1].bytes = []
    await expect(store.add(JSON.stringify(badLayer), OPTS)).rejects.toThrow('Layer 2 of the report is not valid.')
    expect(await store.list()).toEqual([])
  })

  it('refuses an id that already exists', async () => {
    const store = makeStore({ newId: () => 'same' })
    await store.add(reportText(), OPTS)
    await expect(store.add(reportText(), OPTS)).rejects.toThrow('That report already exists.')
  })
})

describe('list and get', () => {
  it('lists newest first and skips broken folders without deleting them', async () => {
    let t = 0
    const store = makeStore({ now: () => Date.UTC(2026, 0, 1) + t++ * 1000, newId: counterIds('r') })
    const a = await store.add(reportText(), OPTS) // r-1
    const b = await store.add(reportText(), OPTS) // r-2
    const c = await store.add(reportText(), OPTS) // r-3
    await rm(path.join(reportsDir, b.id, 'meta.json'))
    await writeFile(path.join(reportsDir, c.id, 'report.json'), 'garbage', 'utf8')

    const listed = await store.list()
    expect(listed.map((m) => m.id)).toEqual([a.id])
    expect((await readdir(path.join(reportsDir, b.id))).length).toBe(2)
    expect((await readdir(path.join(reportsDir, c.id))).length).toBe(3)
  })

  it('orders several readable reports by createdAt, newest first', async () => {
    const times = [Date.UTC(2026, 0, 2), Date.UTC(2026, 0, 5), Date.UTC(2026, 0, 3)]
    let i = 0
    const store = makeStore({ now: () => times[i++], newId: counterIds('r') })
    for (let k = 0; k < 3; k++) await store.add(reportText(), OPTS)
    const listed = await store.list()
    expect(listed.map((m) => m.createdAt)).toEqual([Date.UTC(2026, 0, 5), Date.UTC(2026, 0, 3), Date.UTC(2026, 0, 2)])
  })

  it('returns an empty list when the folder does not exist', async () => {
    expect(await makeStore().list()).toEqual([])
  })

  it('get returns meta, parsed report and mixes; unknown or invalid ids throw', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const got = await store.get(meta.id)
    expect(got.meta).toEqual(meta)
    expect(got.report.model.name).toBe('Model-X.safetensors')
    expect(got.mixes).toEqual([])

    await expect(store.get('nope')).rejects.toThrow('That report is not known.')
    await expect(store.get('../quant')).rejects.toThrow('That report is not known.')
    await expect(store.get('')).rejects.toThrow('That report is not known.')
  })
})

describe('saveMixes', () => {
  it('saves mixes and get returns them', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const saved = await store.saveMixes(meta.id, [mix({}, { pins: { 'blocks.0.attn': 'nvfp4' } })])
    expect(saved).toHaveLength(1)
    expect((await store.get(meta.id)).mixes).toEqual(saved)
  })

  it('keeps a w6a8 pin where the layer allows it and drops it where the report has no w6a8', async () => {
    const store = makeStore()
    const layers = reportObj().layers as Array<{ name: string; allowed: string[] }>
    const meta = await store.add(reportText({ layers: layers.map((l, i) => (i === 0 ? { ...l, allowed: [...l.allowed, 'w6a8'] } : l)) }), OPTS)
    const [saved] = await store.saveMixes(meta.id, [mix({}, { pins: { [layers[0].name]: 'w6a8', [layers[1].name]: 'w6a8' } })])
    expect(saved.settings.pins).toEqual({ [layers[0].name]: 'w6a8' })
  })

  it('drops pins to unknown layers and to formats the layer does not allow', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const [saved] = await store.saveMixes(
      meta.id,
      [
        mix(
          {},
          {
            pins: {
              'blocks.0.attn': 'nvfp4',
              'blocks.0.mlp': 'nvfp4', // not allowed on this layer
              'no.such.layer': 'bf16',
            },
          },
        ),
      ],
    )
    expect(saved.settings.pins).toEqual({ 'blocks.0.attn': 'nvfp4' })
  })

  it('trims the name and keeps the order of the mixes', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const saved = await store.saveMixes(meta.id, [mix({ id: 'm-a', name: '  Small  ' }), mix({ id: 'm-b', name: 'Big' })])
    expect(saved.map((m) => [m.id, m.name])).toEqual([
      ['m-a', 'Small'],
      ['m-b', 'Big'],
    ])
  })

  it('rejects bad mixes and keeps the previous mixes', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const kept = await store.saveMixes(meta.id, [mix({ id: 'm-keep', name: 'Keep' })])

    const bad: Array<[string, QuantMix[], string]> = [
      ['duplicate', [mix({ id: 'a', name: 'Same' }), mix({ id: 'b', name: 'same' })], 'A mix named "same" is already saved.'],
      ['empty name', [mix({ name: '   ' })], 'needs a name of 1 to 80 characters'],
      ['long name', [mix({ name: 'x'.repeat(81) })], 'needs a name of 1 to 80 characters'],
      ['bad id', [mix({ id: 'bad id!' })], 'has an invalid id'],
      ['bad mode', [mix({}, { mode: 'fast' as 'error_budget' })], 'has an unknown mode'],
      ['negative budget', [mix({}, { budget: -1 })], 'has a budget that is not 0 or more'],
      ['infinite target', [mix({}, { targetGb: Infinity })], 'has a target size that is not 0 or more'],
      ['speed weight', [mix({}, { speedWeight: 0.95 })], 'has a speed weight outside 0 to 0.9'],
      ['int8 threshold', [mix({}, { int8Threshold: NaN })], 'has an int8 threshold that is not 0 or more'],
      ['bad pin format', [mix({}, { pins: { 'blocks.0.attn': 'fp8' as 'bf16' } })], 'pins blocks.0.attn to an unknown format'],
      ['bad dates', [mix({ createdAt: NaN })], 'has no valid dates'],
    ]
    for (const [, mixes, message] of bad) {
      await expect(store.saveMixes(meta.id, mixes)).rejects.toThrow(message)
    }
    expect((await store.get(meta.id)).mixes).toEqual(kept)
  })

  it('refuses more than MAX_MIXES mixes', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    const many = Array.from({ length: MAX_MIXES + 1 }, (_, i) => mix({ id: `m-${i}`, name: `Mix ${i}` }))
    await expect(store.saveMixes(meta.id, many)).rejects.toThrow(`At most ${MAX_MIXES} mixes can be saved.`)
    const fifty = many.slice(0, MAX_MIXES)
    expect(await store.saveMixes(meta.id, fifty)).toHaveLength(MAX_MIXES)
  })

  it('throws for an unknown report', async () => {
    await expect(makeStore().saveMixes('nope', [])).rejects.toThrow('That report is not known.')
  })
})

describe('setSource', () => {
  it('sets, keeps a leading space (another name on Windows) and clears the source', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    expect((await store.setSource(meta.id, '  Folder/a.safetensors')).source).toBe('  Folder/a.safetensors')
    expect((await store.get(meta.id)).meta.source).toBe('  Folder/a.safetensors')
    expect((await store.setSource(meta.id, '   ')).source).toBeNull()
    expect((await store.setSource(meta.id, null)).source).toBeNull()
  })

  it('throws for an unknown report', async () => {
    await expect(makeStore().setSource('nope', 'x')).rejects.toThrow('That report is not known.')
  })
})

describe('remove', () => {
  it('removes the report folder', async () => {
    const store = makeStore()
    const meta = await store.add(reportText(), OPTS)
    await store.remove(meta.id)
    expect(await store.list()).toEqual([])
    await expect(store.get(meta.id)).rejects.toThrow('That report is not known.')
  })

  it('refuses an invalid id and leaves the folder alone', async () => {
    const store = makeStore()
    await store.add(reportText(), OPTS)
    await expect(store.remove('..')).rejects.toThrow('That report is not known.')
    await expect(store.remove('../quant')).rejects.toThrow('That report is not known.')
    expect(await store.list()).toHaveLength(1)
  })
})

describe('serialised writes', () => {
  it('runs concurrent writes one after another without leftover temp files', async () => {
    const store = makeStore({ newId: counterIds('c') })
    const metas = await Promise.all(Array.from({ length: 5 }, () => store.add(reportText(), OPTS)))
    expect(new Set(metas.map((m) => m.id)).size).toBe(5)
    expect(await store.list()).toHaveLength(5)
    for (const m of metas) {
      const names = await readdir(path.join(reportsDir, m.id))
      expect(names.some((n) => n.includes('.tmp-'))).toBe(false)
    }
  })
})
