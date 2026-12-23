// TEMPORARY, removed before the merge: runs the end-to-end tests on the Windows CI runner and times main against this branch.
import { execFileSync, spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { cpus, tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { build as esbuild } from 'esbuild'
import { createRequire } from 'node:module'
import { _electron as electron } from 'playwright-core'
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
const med = (a: number[]): number => Math.round([...a].sort((x, y) => x - y)[a.length >> 1])

it.runIf(process.platform === 'win32')('on Windows', { timeout: 1_700_000 }, async () => {
  for (const c of ['node node_modules/electron/install.js', 'npm run build']) {
    const r = await go(c)
    expect(r.code, r.out.slice(-3000)).toBe(0)
  }
  // ---- end-to-end ----
  const e2e = 'npx vitest run --config vitest.e2e.config.ts --reporter=verbose '
  const parts = await Promise.all(['coding-kit', 'app.e2e saved-checks top-bar queue delete-safety', 'page-actions images stuck-helper coding-practice audit-pages audit-renderer long-conversation window-focus'].map((f) => go(e2e + f)))
  for (const x of parts) console.log(x.out)
  expect(parts.map((x) => x.code)).toEqual([0, 0, 0])
})

it.runIf(process.platform === 'win32')('timing on Windows', { timeout: 900_000 }, async () => {
  const exe = (await import('electron')).default as unknown as string
  // ---- main, built next to this branch, and both started in turns ----
  // Next to the repository: Vite can't build from the runner's short temp path (RUNNER~1) or another drive.
  const tree = resolve(cwd, '../../../old-main')
  const old = join(tree, 'apps', 'rulz-coding-agent')
  for (const c of ['git fetch --depth=1 origin main', `git worktree add --detach "${tree}" FETCH_HEAD`]) {
    const r = await go(c)
    expect(r.code, r.out.slice(-2000)).toBe(0)
  }
  symlinkSync(join(cwd, 'node_modules'), join(old, 'node_modules'), 'junction')
  const built = await go('npm run build', old)
  expect(built.code, built.out.slice(-3000)).toBe(0)
  const times: Record<string, number[]> = { main: [], branch: [] }
  for (let i = 0; i < 11; i++) {
    for (const [k, dir] of i % 2 ? [['main', old], ['branch', cwd]] : [['branch', cwd], ['main', old]]) {
      const ud = mkdtempSync(join(tmpdir(), 'ud-'))
      writeFileSync(join(ud, 'settings.json'), '{"firstRunDone":true}')
      const t = Date.now()
      const app = await electron.launch({ executablePath: exe, args: [dir], env: { ...process.env, RULZ_AGENT_USER_DATA: ud, RULZ_AGENT_CANDIDATES: 'http://127.0.0.1:9' } as Record<string, string> })
      const page = await app.firstWindow()
      await page.waitForFunction(() => (globalThis as any).document.querySelectorAll('button').length > 1, null, { polling: 10 })
      if (i) times[k].push(Date.now() - t)
      await app.close()
      rmSync(ud, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
    }
  }
  console.log(`TIMING cpu ${cpus()[0].model} x${cpus().length}`)
  console.log(`TIMING start to first screen, 10 each, median ms: main ${med(times.main)} branch ${med(times.branch)} | ${JSON.stringify(times)}`)
  // ---- the look at the files after each command ----
  const p = join(mkdtempSync(join(tmpdir(), 'proj-')), 'p')
  mkdirSync(join(p, 'data'), { recursive: true })
  for (let i = 0; i < 10_000; i++) writeFileSync(join(p, 'data', `${i}.txt`), 'x')
  for (let i = 0; i < 500; i++) writeFileSync(join(p, `f${i}.js`), `const a = ${i}`)
  writeFileSync(join(p, '.gitignore'), 'data/\n')
  for (const [k, dir] of [['main', old], ['branch', cwd], ['main', old], ['branch', cwd]]) {
    const file = join(dir, 'out', 'snap.cjs')
    await esbuild({ entryPoints: [join(dir, 'src/main/project/snapshots.ts')], bundle: true, platform: 'node', format: 'cjs', external: ['electron'], alias: { '@shared': join(dir, 'src/shared') }, outfile: file, logLevel: 'silent' })
    const { GitSnapshots } = createRequire(__filename)(file) as typeof import('../src/main/project/snapshots')
    const g = new GitSnapshots(mkdtempSync(join(tmpdir(), 'g-')), p)
    const s = await g.begin('t', 't')
    const a: number[] = []
    for (let i = 0; i < 7; i++) {
      const t = performance.now()
      await g.changedSince(s, { rescan: false })
      a.push(performance.now() - t)
    }
    console.log(`TIMING after each command, 10,000 ignored files, median ms: ${k} ${med(a)}`)
  }
  const t = performance.now()
  for (let i = 0; i < 10; i++) execFileSync('git', ['--version'])
  console.log(`TIMING git --version ${Math.round((performance.now() - t) / 10)} ms`)
  await go(`git worktree remove --force "${tree}"`)
})
