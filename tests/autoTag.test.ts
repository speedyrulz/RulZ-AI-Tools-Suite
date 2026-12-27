import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { PYTHON3, bash, hasBash, stepScript } from './workflowStep'

// The two steps of auto-tag.yml, run for real against a repository in a temporary folder, with a gh that only writes down
// what it is asked for. A tag pushed with the workflow's token starts nothing by itself, so a release that is not
// started here is never built.

vi.setConfig({ testTimeout: 60_000 })

const root = resolve(__dirname, '..')
const yml = readFileSync(join(root, '.github/workflows/auto-tag.yml'), 'utf8').replace(/\r\n/g, '\n')

const made: string[] = []
afterAll(() => {
  for (const dir of made) rmSync(dir, { recursive: true, force: true, maxRetries: 5 })
})

// gh: every call goes to gh.log. A release start fails as long as fail.txt has a line for it, and otherwise makes a run
// (runs.txt), which `gh run list` counts. sleep: only written down.
const STUBS = `${PYTHON3}
gh() {
  case "$1 $2" in
    'release view') grep -qxF "$3" releases.txt ;;
    'run list') grep -cxF "$6" runs.txt || true ;;
    'workflow run')
      echo "$3 $5" >> gh.log
      if grep -qxF "$5" fail.txt; then
        sed "0,/^$5\\$/{/^$5\\$/d}" fail.txt > fail.new; mv fail.new fail.txt
        echo 'could not create workflow dispatch event: HTTP 502' >&2; return 1
      fi
      echo "$5" >> runs.txt ;;
  esac
}
sleep() { echo "$1" >> sleep.log; }
`

function merge() {
  const dir = mkdtempSync(join(tmpdir(), 'auto-tag-'))
  made.push(dir)
  const work = join(dir, 'w')
  const write = (path: string, text: string) => {
    mkdirSync(dirname(join(work, path)), { recursive: true })
    writeFileSync(join(work, path), text)
  }
  const git = (...args: string[]) =>
    execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'core.autocrlf=false', ...args], { cwd: work, encoding: 'utf8', stdio: 'pipe' }).trim()
  const app = (id: string) => ({ id, version: { source: 'files', files: [{ path: `${id}.json`, json: 'version' }] } })
  write('.claude/ship.json', JSON.stringify({ components: [app('image-grid'), app('image-preparer')] }))
  for (const file of ['.github/scripts/auto_tag.py', '.github/workflows/app-branches.yml']) write(file, readFileSync(join(root, file), 'utf8'))
  const versions = (v: string) => ['image-grid', 'image-preparer'].forEach((id) => write(`${id}.json`, JSON.stringify({ version: v })))
  versions('1.0.0')
  git('init', '-q')
  git('init', '-q', '--bare', '../remote.git')
  git('remote', 'add', 'origin', '../remote.git')
  git('add', '-A')
  git('commit', '-q', '-m', 'one')
  versions('1.0.1')
  git('commit', '-q', '-a', '-m', 'two')
  for (const name of ['gh.log', 'sleep.log', 'fail.txt', 'runs.txt', 'releases.txt']) writeFileSync(join(work, name), '')

  const env = {
    ...process.env,
    RUNNER_TEMP: dir.replace(/\\/g, '/'),
    GITHUB_OUTPUT: join(dir, 'out.txt').replace(/\\/g, '/'),
    GITHUB_STEP_SUMMARY: join(dir, 'summary.txt').replace(/\\/g, '/')
  }
  const sh = (name: string, more: Record<string, string>) => {
    const file = join(dir, 'step.sh')
    writeFileSync(file, STUBS + stepScript(yml, `name: ${name}`))
    const out = spawnSync(bash, ['--noprofile', '--norc', '-e', file.replace(/\\/g, '/')], { cwd: work, encoding: 'utf8', env: { ...env, ...more } })
    return { status: out.status, text: out.stdout + out.stderr }
  }
  const lines = (name: string) => readFileSync(join(work, name), 'utf8').split('\n').filter(Boolean)
  return {
    git,
    lines,
    put: (name: string, ...text: string[]) => writeFileSync(join(work, name), text.map((l) => `${l}\n`).join('')),
    tags: () => git('ls-remote', '--tags', 'origin').split('\n').filter(Boolean).map((l) => l.replace(/.*refs\/tags\//, '')),
    /** One run of the workflow: a fresh checkout has the tags that are on origin. */
    run: () => {
      const found = sh('Find version bumps', { BEFORE: git('rev-parse', 'HEAD^'), AFTER: git('rev-parse', 'HEAD') })
      expect(found.status, found.text).toBe(0)
      return sh('Push tags', { AFTER: git('rev-parse', 'HEAD') })
    }
  }
}

const GRID = 'image-grid-v1.0.1'
const PREPARER = 'image-preparer-v1.0.1'

describe.skipIf(!hasBash)('auto-tag.yml', () => {
  it('tags every bumped app and starts each release once, also when the job runs again', () => {
    const repo = merge()
    expect(repo.run().status).toBe(0)
    expect(repo.tags()).toEqual([GRID, PREPARER])
    // The Preparer is installed from source: its source tag is made by app-branches.yml.
    expect(repo.lines('gh.log')).toEqual([`apps.yml ${GRID}`, `apps.yml ${PREPARER}`, 'app-branches.yml main'])
    expect(repo.run().status).toBe(0)
    expect(repo.lines('gh.log').filter((l) => l.startsWith('apps.yml'))).toHaveLength(2)
  })

  it('asks again when GitHub fails to start a release', () => {
    const repo = merge()
    repo.put('fail.txt', GRID)
    expect(repo.run().status).toBe(0)
    expect(repo.lines('runs.txt')).toEqual([GRID, PREPARER, 'main'])
  })

  it('does the other apps when one release cannot be started, fails, and a re-run starts what is missing', () => {
    const repo = merge()
    repo.put('fail.txt', GRID, GRID, GRID, GRID)
    const first = repo.run()
    expect(first.status).toBe(1)
    expect(first.text).toContain(`Not started: ${GRID}.`)
    expect(repo.tags()).toEqual([GRID, PREPARER])
    expect(repo.lines('runs.txt')).toEqual([PREPARER, 'main'])
    expect(repo.run().status).toBe(0)
    expect(repo.lines('runs.txt').filter((l) => l !== 'main')).toEqual([PREPARER, GRID])
  })

  it('leaves a tag alone that is released, or that is on another commit', () => {
    const repo = merge()
    repo.git('tag', GRID, 'HEAD^')
    repo.git('tag', PREPARER)
    repo.git('push', '-q', 'origin', '--tags')
    repo.put('releases.txt', PREPARER)
    expect(repo.run().status).toBe(0)
    expect(repo.lines('gh.log').filter((l) => l.startsWith('apps.yml'))).toEqual([])
  })
})
