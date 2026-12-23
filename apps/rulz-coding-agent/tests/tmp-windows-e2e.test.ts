// TEMPORARY, removed before the merge: runs the end-to-end tests on the Windows CI runner and times main against this branch.
import { spawn } from 'node:child_process'
import { symlinkSync } from 'node:fs'
import { join, resolve } from 'node:path'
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
  const e2e = 'npx vitest run --config vitest.e2e.config.ts --reporter=verbose app.e2e'
  // main, built next to the repository: Vite can't build from the runner's short temp path (RUNNER~1) or another drive.
  const tree = resolve(cwd, '../../../old-main')
  const old = join(tree, 'apps', 'rulz-coding-agent')
  for (const c of ['git fetch --depth=1 origin main', `git worktree add --detach "${tree}" FETCH_HEAD`]) {
    const r = await go(c)
    expect(r.code, r.out.slice(-2000)).toBe(0)
  }
  symlinkSync(join(cwd, 'node_modules'), join(old, 'node_modules'), 'junction')
  const built = await go('npm run build', old)
  expect(built.code, built.out.slice(-3000)).toBe(0)
  const codes: Record<string, (number | null)[]> = { main: [], branch: [] }
  for (let i = 0; i < 3; i++) {
    for (const [k, dir] of i % 2 ? [['branch', cwd], ['main', old]] : [['main', old], ['branch', cwd]]) {
      const r = await go(e2e, dir)
      codes[k].push(r.code)
      console.log(`==== ${k} run ${i + 1}: exit ${r.code}\n${r.out}`)
    }
  }
  console.log(`CODES ${JSON.stringify(codes)}`)
  expect(codes).toEqual({ main: [0, 0, 0], branch: [0, 0, 0] })
})
