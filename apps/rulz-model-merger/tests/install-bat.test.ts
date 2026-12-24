// install.bat, run by the real cmd.exe in a folder of its own. npm and Electron's download script are stand-ins, so nothing
// is installed; Node.js is the real one, and a preload changes the version it reports.
import { spawnSync } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

describe.skipIf(process.platform !== 'win32')('install.bat', () => {
  let dir = ''
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'merger-install-'))
    copyFileSync(join(__dirname, '..', 'install.bat'), join(dir, 'install.bat'))
    mkdirSync(join(dir, 'node_modules', 'electron'), { recursive: true })
    writeFileSync(join(dir, 'node_modules', 'electron', 'install.js'), "console.log('ELECTRON STEP')\n")
    mkdirSync(join(dir, 'bin'))
    writeFileSync(join(dir, 'bin', 'npm.cmd'), '@echo NPM %*\r\n@exit /b 0\r\n')
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  const run = (version: string): { status: number | null; out: string } => {
    const preload = join(dir, 'version.cjs')
    writeFileSync(preload, `Object.defineProperty(process, 'versions', { value: { ...process.versions, node: '${version}' } })\n`)
    const pathKey = Object.keys(process.env).find((k) => k.toUpperCase() === 'PATH') ?? 'Path'
    const env = { ...process.env, [pathKey]: `${join(dir, 'bin')};${process.env[pathKey]}`, NODE_OPTIONS: `--require "${preload.replaceAll('\\', '/')}"` }
    const r = spawnSync('cmd.exe', ['/d', '/c', 'install.bat'], { cwd: dir, env, input: '\r\n', encoding: 'utf8', timeout: 60_000 })
    return { status: r.status, out: r.stdout + r.stderr }
  }

  it.each(['22.12.0', '22.20.1', '24.0.0'])('goes through all steps with Node.js %s', (version) => {
    const r = run(version)
    expect(r.out).toContain('NPM install --no-audit --no-fund')
    expect(r.out).toContain('ELECTRON STEP')
    expect(r.out).toContain('NPM run build')
    expect(r.out).toContain('Done. Start the app with run.bat')
    expect(r.status).toBe(0)
  }, 70_000)

  it.each(['22.11.0', '20.19.5'])('stops before npm with Node.js %s', (version) => {
    const r = run(version)
    expect(r.out).toContain('This Node.js is too old')
    expect(r.out).not.toContain('NPM ')
    expect(r.status).toBe(1)
  }, 70_000)
})
