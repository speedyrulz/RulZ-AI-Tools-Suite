// Small stores and the grep tool: files that cannot be read or written for a moment, and text files with a byte order mark.
import { mkdirSync, mkdtempSync, promises as fsp, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SAMPLING } from '@shared/defaults'
import type { QualityMeasurement } from '@shared/quality'
import { grepFiles } from '../src/main/files/fileTools'
import { QualityStore } from '../src/main/models/qualityStore'
import { SettingsStore } from '../src/main/settings/store'
import { WritingBenchStore } from '../src/main/wbench/store'

const dirs: string[] = []
const temp = (): string => {
  const d = mkdtempSync(join(tmpdir(), 'rulz-audit-store-'))
  dirs.push(d)
  return d
}
afterEach(() => {
  vi.restoreAllMocks()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

it('writing benchmark: prompts that are locked for a moment are not read as "no prompts"', async () => {
  const dir = temp()
  const mine = { id: 'mine', title: 'Mine', text: 'A scene.', builtin: false }
  await new WritingBenchStore(dir).savePrompts([mine])
  const real = fsp.readFile.bind(fsp) as (...a: unknown[]) => Promise<unknown>
  let locked = 1
  vi.spyOn(fsp, 'readFile').mockImplementation((async (...a: unknown[]) => {
    if (String(a[0]).endsWith('prompts.json') && locked-- > 0) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' })
    return real(...a)
  }) as never)
  // The page adds a prompt to what it was given and saves the whole list: an empty answer here loses the others.
  expect(await new WritingBenchStore(dir).prompts()).toEqual([mine])
  locked = Infinity
  await expect(new WritingBenchStore(dir).prompts()).rejects.toThrow('EBUSY')
})

it.each(['presets', 'model defaults'])('settings: %s that could not be saved are not kept in memory', async (what) => {
  const dir = temp()
  // Folders in the place of the files: they can be neither read nor written.
  mkdirSync(join(dir, 'presets.json'))
  mkdirSync(join(dir, 'model-defaults.json'))
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  const s = new SettingsStore(dir)
  await s.init()
  if (what === 'presets') {
    await expect(s.savePreset({ id: 'p', name: 'P', systemPrompt: '', sampling: DEFAULT_SAMPLING, updatedAt: 0 })).rejects.toThrow()
    expect(s.listPresets()).toEqual([])
  } else {
    await expect(s.setModelDefaults('m.gguf', { ...DEFAULT_LOAD_CONFIG })).rejects.toThrow()
    expect(s.getModelDefaults('m.gguf').custom).toBe(false)
  }
})

it('settings: saves that overlap are all kept, on disk too', async () => {
  const dir = temp()
  const s = new SettingsStore(dir)
  await s.init()
  const preset = (id: string) => ({ id, name: id, systemPrompt: '', sampling: DEFAULT_SAMPLING, updatedAt: 0 })
  await Promise.all([s.savePreset(preset('a')), s.savePreset(preset('b')), s.setModelDefaults('a.gguf', { ...DEFAULT_LOAD_CONFIG }), s.setModelDefaults('b.gguf', { ...DEFAULT_LOAD_CONFIG })])
  const again = new SettingsStore(dir)
  await again.init()
  for (const x of [s, again]) {
    expect(x.listPresets().map((p) => p.id)).toEqual(['a', 'b'])
    expect(['a.gguf', 'b.gguf'].map((id) => x.getModelDefaults(id).custom)).toEqual([true, true])
  }
  // A delete that cannot be written leaves the list as it was.
  rmSync(join(dir, 'presets.json'))
  mkdirSync(join(dir, 'presets.json'))
  await expect(s.deletePreset('a')).rejects.toThrow()
  expect(s.listPresets().map((p) => p.id)).toEqual(['a', 'b'])
})

it('quality numbers: a save is not lost to a read of the store that started at the same time', async () => {
  const dir = temp()
  const model = join(dir, 'm.gguf')
  writeFileSync(model, 'x')
  const st = await fsp.stat(model)
  const m: QualityMeasurement = {
    path: model, sizeBytes: st.size, mtimeMs: st.mtimeMs, referenceName: 'r', textName: 't', measuredAt: 1,
    numbers: { meanKld: 0.1, meanKldUncertainty: null, sameTopPercent: 90, sameTopUncertainty: null, pplRatio: 1, pplRatioUncertainty: null, chunks: 1 }
  }
  const path = join(dir, 'quality.json')
  writeFileSync(path, '{"version":1,"files":{}}')
  // The second read of the file (the one of get) takes longer than the first.
  const real = fsp.readFile.bind(fsp) as (...a: unknown[]) => Promise<unknown>
  let reads = 0
  vi.spyOn(fsp, 'readFile').mockImplementation((async (...a: unknown[]) => {
    const slow = String(a[0]) === path && ++reads === 2
    const out = await real(...a)
    if (slow) await new Promise((r) => setTimeout(r, 100))
    return out
  }) as never)
  const store = new QualityStore(path)
  await Promise.all([store.save(m), store.get(model)])
  expect(await store.get(model)).toEqual(m)
})

it('grep: "^" matches the first line of a UTF-8 file with a byte order mark', async () => {
  const dir = await fsp.realpath(temp())
  writeFileSync(join(dir, 'a.ini'), '\ufeff[main]\r\nkey=1\r\n')
  writeFileSync(join(dir, 'b.ini'), '[main]\r\nkey=1\r\n')
  const r = await grepFiles({ pattern: '^\\[main\\]', path: dir, regex: true })
  expect(r.text).toContain('b.ini:1: [main]')
  expect(r.text).toContain('a.ini:1: [main]')
})
