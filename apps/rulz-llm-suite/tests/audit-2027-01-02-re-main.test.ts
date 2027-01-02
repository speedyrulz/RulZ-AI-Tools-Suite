// Reverse Engineering parts of the main process on a real disk: the set generator, the skills folder, the saved runs.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_BATCH_OPTIONS, type BatchRun } from '@shared/batch'
import type { ReGenerateProgress } from '@shared/types'
import { BatchStore } from '../src/main/re/batches'
import { generatorArgs, SetGenerator } from '../src/main/re/generate'
import { SkillLibrary } from '../src/main/re/skills'
import { SettingsStore } from '../src/main/settings/store'

const dirs: string[] = []
const tmp = (): string => (dirs.push(mkdtempSync(join(tmpdir(), 'rulz-re-'))), dirs.at(-1)!)
afterAll(() => dirs.forEach((d) => rmSync(d, { recursive: true, force: true, maxRetries: 3 })))

describe('the set generator', () => {
  it('hands over a label that starts with a dash as part of its option', () => {
    const args = generatorArgs('v2-1234', 'out', { label: '-v2', perFamily: 1, families: ['xor'], seed: 1 })
    expect(args).toContain('--label=-v2')
    expect(args).not.toContain('-v2')
  })

  it('says how far it is from its start to its end, also when it fails', async () => {
    const kit = tmp()
    mkdirSync(join(kit, 'kit'))
    const script = join(kit, 'fake.cjs')
    writeFileSync(
      script,
      `const fs = require('fs'), path = require('path'), a = process.argv
if (a.includes('--list-families')) { console.log('["xor"]'); process.exit(0) }
console.log('TOTAL 1')
if (a.includes('--label=bad')) process.exit(3)
console.log('x-000 [easy] x.exe')
fs.writeFileSync(path.join(a[a.indexOf('--out') + 1], 'set.json'), '{}')`
    )
    const states: (ReGenerateProgress | null)[] = []
    const gen = new SetGenerator({
      findPython: async () => ({ command: 'python', args: [], version: '3' }),
      buildCommand: (_py, args) => ({ command: process.execPath, args: [script, ...args] }),
      onState: (p) => states.push(p)
    })
    const going = gen.generate(kit, { label: 'good', perFamily: 1, families: ['xor'], seed: 1 }, () => undefined)
    expect(gen.progress).toEqual({ done: 0, total: 0, line: '' })
    await going
    expect(states.at(-2)).toMatchObject({ done: 1, total: 1 })
    expect(states.at(-1)).toBeNull()
    await expect(gen.generate(kit, { label: 'bad', perFamily: 1, families: ['xor'], seed: 1 }, () => undefined)).rejects.toThrow(/exit code 3/)
    expect(states.at(-1)).toBeNull()
    expect(gen.progress).toBeNull()
  })
})

describe('the skills folder', () => {
  it('is the one just chosen once the settings have settled', async () => {
    const user = tmp()
    mkdirSync(join(user, 'mine'))
    writeFileSync(join(user, 'mine', 'SKILL.md'), '---\nname: mine\ndescription: My own skill.\n---\nText')
    const settings = new SettingsStore(tmp())
    await settings.init()
    const lib = new SkillLibrary({ bundledDir: () => join(user, 'none'), userDir: () => settings.get().re.skillsDir })
    const saved = settings.update({ re: { ...settings.get().re, skillsDir: user } })
    // As the re:skills handler does it.
    await settings.settled()
    lib.reload()
    expect((await lib.info()).user).toBe(1)
    await saved
  })

  it('is read only after the settings have settled', () => {
    const index = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    expect(index).toMatch(/handle\('re:skills', async \(reload\) => \{[^}]*?await settings\.settled\(\)\s+if \(reload\)/)
  })
})

describe('the saved batch runs', () => {
  const run = (id: string): BatchRun => ({
    id, label: id, createdAt: 1, status: 'done', modelId: 'm', modelName: 'm', contextLength: 1, maxToolRounds: 80, kitDir: 'k', options: DEFAULT_BATCH_OPTIONS,
    items: [{ taskId: 't', family: 'xor', tier: 'easy', attempt: 1, status: 'solved' }]
  })

  it('are written without indentation and read in both forms', async () => {
    const path = join(tmp(), 'runs.json')
    writeFileSync(path, JSON.stringify([run('old')], null, 2))
    await new BatchStore(path).save({ ...run('new'), createdAt: 2 })
    expect(readFileSync(path, 'utf8')).not.toContain('\n')
    expect((await new BatchStore(path).list()).map((r) => r.id)).toEqual(['new', 'old'])
    await new BatchStore(path).delete('old')
    expect(readFileSync(path, 'utf8')).not.toContain('\n')
  })
})

describe('removing a set', () => {
  it('is refused while a batch run may be using it', () => {
    const index = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    const handler = index.slice(index.indexOf("handle('re:removeSet'"))
    expect(handler.indexOf('if (pool.busy) throw')).toBeGreaterThan(0)
    expect(handler.indexOf('if (pool.busy) throw')).toBeLessThan(handler.indexOf('shell.trashItem('))
  })
})
