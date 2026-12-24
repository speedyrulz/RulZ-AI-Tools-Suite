// TEMPORARY, removed before the merge: the end-to-end tests and the Windows-only fixes on the Windows CI runner.
import { spawn, spawnSync } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { expect, it } from 'vitest'
import { GitSnapshots } from '../src/main/project/snapshots'

const win = process.platform === 'win32'
const cwd = resolve(__dirname, '..')
const env = { ...process.env, VITEST: undefined, VITEST_POOL_ID: undefined, VITEST_WORKER_ID: undefined, NODE_ENV: undefined } as NodeJS.ProcessEnv
const go = (cmd: string): Promise<{ code: number | null; out: string }> =>
  new Promise((done) => {
    let out = ''
    const p = spawn(cmd, { cwd, shell: true, env })
    p.stdout.on('data', (d) => (out += d))
    p.stderr.on('data', (d) => (out += d))
    p.on('close', (code) => done({ code, out }))
  })
const project = (): { root: string; data: string } => {
  const base = mkdtempSync(join(tmpdir(), 'rulz-tmpwin-'))
  mkdirSync(join(base, 'p'))
  writeFileSync(join(base, 'p', 'a.txt'), 'old')
  return { root: join(base, 'p'), data: join(base, 'data') }
}

it.runIf(win)('a git.exe inside the project is not the one that runs', { timeout: 60_000 }, async () => {
  const { root, data } = project()
  copyFileSync('C:\\Windows\\System32\\whoami.exe', join(root, 'git.exe'))
  // The danger itself: a bare name with this folder as cwd runs the planted one.
  console.log('BARE', JSON.stringify(spawnSync('git', ['--version'], { cwd: root, encoding: 'utf8' }).stdout))
  const s = new GitSnapshots(data, root)
  const snap = await s.begin('t1', 'test')
  writeFileSync(join(root, 'a.txt'), 'new')
  await s.restore(snap, 'test')
  expect(readFileSync(join(root, 'a.txt'), 'utf8')).toBe('old')
})

for (const kind of ['whole', 'part'])
  it.runIf(win)(`a file another program holds (${kind}) does not switch Undo off`, { timeout: 60_000 }, async () => {
    const { root, data } = project()
    const held = join(root, 'held.bin')
    writeFileSync(held, 'x'.repeat(5000))
    const lock = kind === 'whole' ? `[IO.File]::Open('${held}','Open','ReadWrite','None')` : `[IO.File]::Open('${held}','Open','ReadWrite','ReadWrite')`
    const p = spawn('powershell.exe', ['-NoProfile', '-Command', `$f=${lock}; ${kind === 'part' ? '$f.Lock(0,5000);' : ''} 'held'; Start-Sleep 60`])
    await new Promise<void>((done) => p.stdout.once('data', () => done()))
    try {
      const s = new GitSnapshots(data, root)
      const snap = await s.begin('t1', 'test')
      writeFileSync(join(root, 'a.txt'), 'new')
      await s.restore(snap, 'test')
      expect(readFileSync(join(root, 'a.txt'), 'utf8')).toBe('old')
    } finally {
      p.kill()
    }
    await new Promise((r) => setTimeout(r, 500))
    expect(readFileSync(held, 'utf8')).toBe('x'.repeat(5000))
  })

it.runIf(win)('install.bat accepts this Node.js and refuses an old one', { timeout: 60_000 }, () => {
  const line = readFileSync(join(cwd, 'install.bat'), 'utf8').split(/\r?\n/).find((l) => l.startsWith('node -e'))!
  const dir = mkdtempSync(join(tmpdir(), 'rulz-tmpbat-'))
  const run = (l: string): number | null => {
    writeFileSync(join(dir, 't.bat'), `@echo off\r\n${l}\r\nif errorlevel 1 exit /b 7\r\nexit /b 0\r\n`)
    return spawnSync('cmd.exe', ['/c', join(dir, 't.bat')]).status
  }
  expect([run(line), run(line.replace('process.versions.node', "'22.11.0'")), run(line.replace('process.versions.node', "'22.12.0'"))]).toEqual([0, 7, 0])
})

it.runIf(win)('end to end', { timeout: 2_400_000 }, async () => {
  for (const c of ['node node_modules/electron/install.js', 'npm run build']) {
    const r = await go(c)
    expect(r.code, r.out.slice(-3000)).toBe(0)
  }
  const r = await go('npx vitest run --config vitest.e2e.config.ts --reporter=verbose --exclude **/real-model.e2e.ts')
  console.log(r.out)
  expect(r.code, r.out.slice(-6000)).toBe(0)
})
