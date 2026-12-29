import { spawnSync } from 'node:child_process'
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'

// .claude/skills/ship-app/bump.py on a copy of every version file, with the real ship.json.

const root = resolve(__dirname, '..')
const copy = mkdtempSync(join(tmpdir(), 'bump-'))
afterAll(() => rmSync(copy, { recursive: true, force: true, maxRetries: 5 }))

const SCRIPT = '.claude/skills/ship-app/bump.py'
const PYTHON = process.platform === 'win32' ? 'python' : 'python3'
interface App { id: string; version: { files: { path: string }[] } }
const apps = (JSON.parse(readFileSync(join(root, '.claude/ship.json'), 'utf8')) as { components: App[] }).components
for (const p of ['.claude/ship.json', SCRIPT, ...apps.flatMap((a) => a.version.files.map((f) => f.path))]) {
  mkdirSync(dirname(join(copy, p)), { recursive: true })
  cpSync(join(root, p), join(copy, p))
}
const run = (...args: string[]) => spawnSync(PYTHON, [join(copy, SCRIPT), ...args], { encoding: 'utf8' })

describe('bump.py', () => {
  it.each(apps.map((a) => a.id))('%s: only the version changes, everywhere', (id) => {
    const files = [...new Set(apps.find((a) => a.id === id)!.version.files.map((f) => f.path))]
    const before = files.map((f) => readFileSync(join(copy, f), 'latin1').split('\n'))
    const done = run(id, '987.6.5')
    expect(done.stderr).toBe('')
    files.forEach((f, i) => {
      const after = readFileSync(join(copy, f), 'latin1').split('\n')
      expect(after).toHaveLength(before[i].length)
      const changed = after.filter((line, n) => line !== before[i][n])
      expect(changed.length, f).toBeGreaterThan(0)
      for (const line of changed) expect(line).toMatch(/987\.6\.5|versionCode/)
      if (f.includes('build.gradle')) expect(changed.join()).toMatch(/versionCode/)
    })
    expect(run(id).stdout).toContain('version: 987.6.5 \n'.trim())
  })

  it('refuses a lower version, a wrong one and an unknown app, and changes nothing', () => {
    const file = join(copy, apps[0].version.files[0].path)
    const before = readFileSync(file)
    expect(run(apps[0].id, '0.0.1').status).toBe(1)
    expect(run(apps[0].id, '1.2').status).toBe(2)
    expect(run('nope', '1.2.3').status).toBe(2)
    expect(readFileSync(file)).toEqual(before)
  })

  it('writes no file when one of them has no version', () => {
    const app = apps.find((a) => a.id === 'music-trainer')!
    const [first, second] = app.version.files.map((f) => join(copy, f.path))
    writeFileSync(second, 'nothing here\n')
    const before = readFileSync(first)
    expect(run(app.id, '988.0.0').status).not.toBe(0)
    expect(readFileSync(first)).toEqual(before)
  })
})
