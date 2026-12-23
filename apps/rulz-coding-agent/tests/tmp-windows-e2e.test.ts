// TEMPORARY, removed before the merge: runs the end-to-end tests on the Windows CI runner and times main against this branch.
import { spawn } from 'node:child_process'
import { resolve } from 'node:path'
import { expect, it } from 'vitest'

const cwd = resolve(__dirname, '..')
const go = (cmd: string, dir = cwd): Promise<{ code: number | null; out: string }> =>
  new Promise((done) => {
    let out = ''
    const p = spawn(cmd, { cwd: dir, shell: true, env: { ...process.env, VITEST: undefined, VITEST_POOL_ID: undefined, VITEST_WORKER_ID: undefined, NODE_ENV: undefined } as NodeJS.ProcessEnv })
    p.stdout.on('data', (d) => (out += d))
    p.stderr.on('data', (d) => (out += d))
    p.on('close', (code) => done({ code, out }))
  })

it.runIf(process.platform === 'win32')('on Windows', { timeout: 1_700_000 }, async () => {
  for (const c of ['node node_modules/electron/install.js', 'npm run build']) {
    const r = await go(c)
    expect(r.code, r.out.slice(-3000)).toBe(0)
  }
  // ---- end-to-end ----
  const e2e = 'npx vitest run --config vitest.e2e.config.ts --reporter=verbose '
  const parts: { code: number | null; out: string }[] = []
  for (const f of ['long-conversation', 'app.e2e', 'long-conversation window-focus']) parts.push(await go(e2e + f))
  for (const x of parts) console.log(x.out)
  expect(parts.map((x) => x.code)).toEqual([0, 0, 0])
})

