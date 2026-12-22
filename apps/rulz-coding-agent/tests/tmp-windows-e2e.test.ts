// TEMPORARY, removed before the merge: runs the end-to-end tests on the Windows CI runner.
import { spawn, spawnSync } from 'node:child_process'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { expect, it } from 'vitest'
import { AppRunner } from '../src/main/project/runApp'

const cwd = resolve(__dirname, '..')
const go = (cmd: string): Promise<{ code: number | null; out: string }> =>
  new Promise((done) => {
    let out = ''
    const p = spawn(cmd, { cwd, shell: true, env: { ...process.env, VITEST: undefined, VITEST_POOL_ID: undefined, VITEST_WORKER_ID: undefined, NODE_ENV: undefined } as NodeJS.ProcessEnv })
    p.stdout.on('data', (d) => (out += d))
    p.stderr.on('data', (d) => (out += d))
    p.on('close', (code) => done({ code, out }))
  })
const count = (): number => (spawnSync('tasklist', ['/FI', 'IMAGENAME eq winver.exe'], { encoding: 'utf8' }).stdout.match(/winver\.exe/gi) ?? []).length

it.runIf(process.platform === 'win32')('a program with a window', { timeout: 60_000 }, async () => {
  const run = new AppRunner(mkdtempSync(join(tmpdir(), 'win-')), () => undefined, async () => undefined)
  await run.start('winver.exe', true)
  await expect.poll(count, { timeout: 20_000 }).toBe(1)
  await new Promise((r) => setTimeout(r, 4000))
  expect(run.get().running).toBe(true)
  await run.stop()
  expect(run.get().running).toBe(false)
  await expect.poll(count, { timeout: 10_000 }).toBe(0)
})

it.runIf(process.platform === 'win32')('end-to-end on Windows', { timeout: 1_500_000 }, async () => {
  for (const c of ['node node_modules/electron/install.js', 'npm run build']) {
    const r = await go(c)
    expect(r.code, r.out.slice(-3000)).toBe(0)
  }
  const e2e = 'npx vitest run --config vitest.e2e.config.ts --reporter=verbose '
  const parts = await Promise.all(['coding-kit', 'app.e2e saved-checks top-bar queue delete-safety', 'page-actions images stuck-helper coding-practice audit-pages audit-renderer'].map((f) => go(e2e + f)))
  for (const p of parts) console.log(p.out)
  expect(parts.map((p) => p.code)).toEqual([0, 0, 0])
})
