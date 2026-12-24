import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

const ROOT = join(__dirname, '..')
const APP = join(ROOT, 'apps', 'RulZ-Image-Tournament')
const SCRIPT = join(ROOT, 'tools', 'screenshots', 'build_tournament_copy.ps1')

/** The options a script gives the compiler for the app's .exe, without where the .exe goes. */
function options(file: string): string[] {
  const text = readFileSync(file, 'utf8').replace(/`\r?\n/g, ' ')
  const line = text.split(/\r?\n/).find((l) => l.includes('& $csc') && l.includes('/target:winexe'))
  if (!line) throw new Error(`no app build in ${file}`)
  const all = line.slice(line.indexOf('$csc') + 4).match(/"[^"]*"|\S+/g) ?? []
  return all.map((o) => o.replace(/"/g, '')).filter((o) => !o.startsWith('/out:'))
}

describe("the screenshots' Image Tournament build", () => {
  it("uses the same compiler options as the app's build.ps1", () => {
    const own = options(join(APP, 'build.ps1'))
    expect(own).toContain('/recurse:src\\*.cs')
    expect(options(SCRIPT)).toEqual(own)
  })

  it.runIf(process.platform === 'win32')('compiles the app outside the repository and refuses a folder in it', () => {
    const run = (out: string): string =>
      execFileSync('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', SCRIPT, '-Out', out], {
        encoding: 'utf8',
        stdio: 'pipe',
        windowsHide: true
      })
    const dir = mkdtempSync(join(tmpdir(), 'rulz tournament '))
    const status = (): string => execFileSync('git', ['status', '--porcelain', '--ignored', '--', APP], { cwd: ROOT, encoding: 'utf8' })
    try {
      const before = status()
      run(join(dir, 'build'))
      expect(existsSync(join(dir, 'build', 'RulZ Image Tournament.exe'))).toBe(true)
      const inside = join(APP, 'screenshot-build')
      let refusal = ''
      try {
        run(inside)
      } catch (e) {
        // PowerShell breaks its error text at the console's width, also inside words.
        refusal = String((e as { stderr?: string }).stderr).replace(/\s+/g, '')
      }
      expect(refusal).toContain('mustbeoutsidetherepository')
      expect(existsSync(inside)).toBe(false)
      expect(status()).toBe(before)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }, 120_000)
})
