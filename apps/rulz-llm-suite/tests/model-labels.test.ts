// Model labels (src/shared/modelLabels.ts, kept by SettingsStore in model-labels.json) and the column filters of the
// model lists (src/renderer/src/lib/modelFilters.ts).
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { displayName, labelEmpty, labelOf, parseLabel, parseLabels, parseTags, type AllModelLabels } from '@shared/modelLabels'
import type { GgufInfo, ModelEntry } from '@shared/types'
import { SettingsStore } from '../src/main/settings/store'
import { activeFilterCount, filterOptions, matchesSearch, NO_FILTERS, NONE, passesFilters, type ModelFilters } from '../src/renderer/src/lib/modelFilters'

const GB = 1024 ** 3
const dirs: string[] = []
const tempDir = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'rulz-labels-'))
  dirs.push(d)
  return d
}
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

const model = (id: string, info: Partial<GgufInfo> | null, extra: Partial<ModelEntry> = {}): ModelEntry => ({
  id,
  name: id.replace(/\.gguf$/, ''),
  folder: '',
  path: `/models/${id}`,
  files: [`/models/${id}`],
  sizeBytes: 5 * GB,
  info: info as GgufInfo | null,
  modifiedAt: 0,
  ...extra
})

describe('labels', () => {
  it('cleans what is typed: trimmed names, tags without repeats, known colours only', () => {
    expect(parseTags(' coding, Coding ,, favourite , coding ')).toEqual(['coding', 'favourite'])
    expect(parseLabel({ name: '  My   fast  one ', tags: ['a', 3, ' b '], color: 'blue' })).toEqual({ name: 'My fast one', tags: ['a', 'b'], color: 'blue' })
    expect(parseLabel({ color: 'chartreuse' }).color).toBeNull()
    expect(parseLabel(null)).toEqual({ name: '', tags: [], color: null })
    expect(labelEmpty(parseLabel({ name: '   ', tags: [' '] }))).toBe(true)
  })

  it('reads the file, dropping empty and broken entries, and treats odd ids as plain keys', () => {
    const all = parseLabels({ 'a.gguf': { name: 'A' }, 'b.gguf': { name: '' }, 'c.gguf': 'nonsense', constructor: { tags: ['x'] } })
    expect(Object.keys(all).sort()).toEqual(['a.gguf', 'constructor'])
    expect(labelOf(all, 'constructor')?.tags).toEqual(['x'])
    expect(labelOf({}, 'constructor')).toBeUndefined()
    expect(labelOf({}, 'toString')).toBeUndefined()
    expect(parseLabels([1, 2])).toEqual({})
  })

  it('shows the label name in place of the model name, else the model name', () => {
    const labels: AllModelLabels = { 'a.gguf': { name: 'Fast coder', tags: [], color: null }, 'b.gguf': { name: '', tags: ['x'], color: null } }
    expect(displayName({ id: 'a.gguf', name: 'qwen-coder' }, labels)).toBe('Fast coder')
    expect(displayName({ id: 'b.gguf', name: 'llama' }, labels)).toBe('llama')
  })

  it('are saved to model-labels.json, read back, forgotten with null and with the model', async () => {
    const dir = tempDir()
    const store = new SettingsStore(dir)
    await store.init()
    await store.setLabel('a.gguf', { name: 'Alpha', tags: ['coding'], color: 'green' })
    await store.setLabel('b.gguf', { name: 'Beta', tags: [], color: null })
    expect(JSON.parse(readFileSync(join(dir, 'model-labels.json'), 'utf8'))).toEqual({
      'a.gguf': { name: 'Alpha', tags: ['coding'], color: 'green' },
      'b.gguf': { name: 'Beta', tags: [], color: null }
    })

    const again = new SettingsStore(dir)
    await again.init()
    expect(again.allLabels()['a.gguf']).toEqual({ name: 'Alpha', tags: ['coding'], color: 'green' })
    // A copy: changing it changes nothing stored.
    again.allLabels()['a.gguf'].tags.push('oops')
    expect(again.allLabels()['a.gguf'].tags).toEqual(['coding'])

    await again.setLabel('b.gguf', null)
    await again.setLabel('a.gguf', { name: '', tags: [], color: null })
    expect(again.allLabels()).toEqual({})

    await again.setLabel('c.gguf', { name: 'C', tags: [], color: null })
    await again.forgetModel('c.gguf')
    expect(again.allLabels()).toEqual({})
    expect(JSON.parse(readFileSync(join(dir, 'model-labels.json'), 'utf8'))).toEqual({})
  })

  it('never overwrite a labels file that could not be read at start-up', async () => {
    const dir = tempDir()
    writeFileSync(join(dir, 'model-labels.json'), '{ broken')
    const store = new SettingsStore(dir)
    await store.init()
    expect(store.allLabels()).toEqual({})
    // A file that does not parse is set aside and the app starts without labels; saving works again.
    await store.setLabel('a.gguf', { name: 'A', tags: [], color: null })
    expect(store.allLabels()['a.gguf'].name).toBe('A')
  })

  it('saves one after another, so quick saves are not lost', async () => {
    const store = new SettingsStore(tempDir())
    await store.init()
    await Promise.all([
      store.setLabel('a.gguf', { name: 'A', tags: [], color: null }),
      store.setLabel('b.gguf', { name: 'B', tags: [], color: null }),
      store.setLabel('c.gguf', { name: 'C', tags: [], color: null })
    ])
    expect(Object.keys(store.allLabels()).sort()).toEqual(['a.gguf', 'b.gguf', 'c.gguf'])
  })
})

describe('column filters', () => {
  const models: ModelEntry[] = [
    model('qwen-7b.gguf', { architecture: 'qwen2', sizeLabel: '7B', quantization: 'Q4_K_M', contextLength: 32768 }, { sizeBytes: 4.5 * GB, mmproj: { path: '/m/mm.gguf', sizeBytes: 1 } }),
    model('qwen-30b.gguf', { architecture: 'qwen3moe', sizeLabel: '30B-A3B', quantization: 'Q4_K_M', contextLength: 131072 }, { sizeBytes: 18 * GB }),
    model('tiny.gguf', { architecture: 'llama', sizeLabel: '135M', quantization: 'Q8_0', contextLength: 8192 }, { sizeBytes: 0.2 * GB }),
    model('broken.gguf', null, { error: 'bad file' }),
    model('vast/big.gguf', null, { remote: true, remoteArch: { architecture: 'llama' }, sizeBytes: 70 * GB })
  ]
  const labels: AllModelLabels = {
    'qwen-7b.gguf': { name: 'Everyday chat', tags: ['Chat', 'fast'], color: 'blue' },
    'tiny.gguf': { name: '', tags: ['fast'], color: null }
  }
  const pass = (f: Partial<ModelFilters>): string[] => models.filter((m) => passesFilters(m, { ...NO_FILTERS, ...f }, labels)).map((m) => m.id)

  it('offers the values the models have, in a sensible order, with counts and Unknown last', () => {
    expect(filterOptions(models, 'params', labels).map((o) => o.label)).toEqual(['135M', '7B', '30B-A3B', 'Unknown'])
    expect(filterOptions(models, 'context', labels).map((o) => o.label)).toEqual(['8K', '32K', '128K', 'Unknown'])
    expect(filterOptions(models, 'arch', labels).map((o) => [o.label, o.count])).toEqual([
      ['llama', 2],
      ['qwen2', 1],
      ['qwen3moe', 1],
      ['Unknown', 1]
    ])
    expect(filterOptions(models, 'size', labels).map((o) => o.label)).toEqual(['Under 4 GB', '4–8 GB', '16–32 GB', '64 GB and up'])
    expect(filterOptions(models, 'source', labels).map((o) => o.label)).toEqual(['This PC', 'vast.ai'])
    // Tags whatever their case, shown as first written; no "Unknown" for tags.
    expect(filterOptions(models, 'tag', labels).map((o) => [o.label, o.count])).toEqual([
      ['Chat', 1],
      ['fast', 2]
    ])
  })

  it('keeps the models that have the chosen value in every set column', () => {
    expect(pass({})).toHaveLength(models.length)
    expect(pass({ quant: 'Q4_K_M' })).toEqual(['qwen-7b.gguf', 'qwen-30b.gguf'])
    expect(pass({ quant: 'Q4_K_M', context: '131072' })).toEqual(['qwen-30b.gguf'])
    expect(pass({ arch: 'llama' })).toEqual(['tiny.gguf', 'vast/big.gguf'])
    expect(pass({ arch: NONE })).toEqual(['broken.gguf'])
    expect(pass({ tag: 'chat' })).toEqual(['qwen-7b.gguf'])
    expect(pass({ tag: 'fast', vision: 'no' })).toEqual(['tiny.gguf'])
    expect(pass({ source: 'vast' })).toEqual(['vast/big.gguf'])
    expect(pass({ size: '4-8' })).toEqual(['qwen-7b.gguf', 'broken.gguf'])
    expect(activeFilterCount({ ...NO_FILTERS, tag: 'fast', vision: 'no' })).toBe(2)
  })

  it('searches label names and tags as well as the file, every word anywhere', () => {
    const find = (q: string): string[] => models.filter((m) => matchesSearch(m, q, labels)).map((m) => m.id)
    expect(find('everyday')).toEqual(['qwen-7b.gguf'])
    expect(find('fast q8')).toEqual(['tiny.gguf'])
    expect(find('  ')).toHaveLength(models.length)
    expect(find('qwen moe')).toEqual(['qwen-30b.gguf'])
  })
})
