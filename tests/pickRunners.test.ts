import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'

// .github/scripts/pick_runners.py decides which test shards of the Apps workflow go to the owner's own PC. A wrong pick
// runs a stranger's code there, or leaves jobs waiting for a runner that never comes, so it is run for real here.

const root = resolve(__dirname, '..')
const python = process.platform === 'win32' ? 'python' : 'python3'
const dir = mkdtempSync(join(tmpdir(), 'pick-runners-'))
afterAll(() => rmSync(dir, { recursive: true, force: true }))

const REPO = 'me/suite'
type Job = { status: string; labels: string[] }
type Claim = { run: number; hoursAgo?: number; jobs: Job[] }
const own = (status: string): Job => ({ status, labels: ['self-hosted', 'Windows', 'X64'] })
const hosted = (status: string): Job => ({ status, labels: ['windows-latest'] })

function api(waiting: number, claims: Claim[] = []): Record<string, unknown> {
  const answers: Record<string, unknown> = {
    [`repos/${REPO}/actions/runs?status=queued&per_page=1`]: { total_count: waiting },
    [`repos/${REPO}/actions/artifacts?name=local-runner-claim&per_page=100`]: {
      artifacts: claims.map((c) => ({
        created_at: new Date(Date.now() - (c.hoursAgo ?? 1) * 3600_000).toISOString().replace(/\.\d+Z$/, 'Z'),
        workflow_run: { id: c.run }
      }))
    }
  }
  for (const c of claims) answers[`repos/${REPO}/actions/runs/${c.run}/jobs?filter=all&per_page=100`] = { jobs: c.jobs }
  return answers
}

function pick(answers: Record<string, unknown>, over: Record<string, string> = {}): string[] {
  const file = join(dir, 'api.json')
  writeFileSync(file, JSON.stringify(answers))
  const args: Record<string, string> = {
    repo: REPO,
    event: 'push',
    ref: 'refs/heads/main',
    apps: '["rulz-trainer","hf-manager"]',
    shards: '{"rulz-trainer":4,"music-trainer":3,"llm-trainer":3}',
    'api-json': file,
    ...over
  }
  const argv = Object.entries(args).map(([k, v]) => `--${k}=${v}`)
  const out = execFileSync(python, [join(root, '.github/scripts/pick_runners.py'), ...argv], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
  expect(out).toMatch(/^local=\[.*\]\s*$/)
  return JSON.parse(out.slice('local='.length)) as string[]
}

const TWO = ['trainer-tests (1)', 'trainer-tests (2)']

describe('pick_runners.py', () => {
  it("uses GitHub's runners first, and the PC only above the limit", () => {
    expect(pick(api(5))).toEqual([])
    expect(pick(api(6))).toEqual(TWO)
    expect(pick(api(6), { 'queue-limit': '20' })).toEqual([])
    expect(pick(api(1), { 'queue-limit': '0' })).toEqual(TWO)
  })

  it('never uses the PC for a fork, a release, a manual run, a re-run, or when it is switched off', () => {
    const pr = { event: 'pull_request', ref: 'refs/pull/9/merge' }
    expect(pick(api(99), { ...pr, 'head-repo': REPO })).toEqual(TWO)
    expect(pick(api(99), { ...pr, 'head-repo': 'stranger/suite' })).toEqual([])
    expect(pick(api(99), { ...pr, 'head-repo': '' })).toEqual([]) // the fork was deleted
    expect(pick(api(99), { event: 'pull_request_target', 'head-repo': REPO })).toEqual([])
    expect(pick(api(99), { ref: 'refs/tags/rulz-trainer-v9.0.0' })).toEqual([])
    expect(pick(api(99), { event: 'workflow_dispatch' })).toEqual([])
    expect(pick(api(99), { attempt: '2' })).toEqual([])
    expect(pick(api(99), { switch: 'off' })).toEqual([])
  })

  it('only sends the tests that hide the GPUs', () => {
    expect(pick(api(99), { apps: '["clip-extractor","llm-suite","hf-manager"]' })).toEqual([])
    expect(pick(api(99), { apps: '["llm-trainer"]' })).toEqual(['llm-tests (1)', 'llm-tests (2)'])
    expect(pick(api(99), { apps: '[]' })).toEqual([])
  })

  it('counts what already waits or runs on the PC', () => {
    expect(pick(api(99, [{ run: 1, jobs: [own('in_progress'), own('completed'), hosted('queued')] }]))).toEqual(['trainer-tests (1)'])
    expect(pick(api(99, [{ run: 1, jobs: [own('queued')] }, { run: 2, jobs: [own('in_progress')] }]))).toEqual([])
    expect(pick(api(99, [{ run: 1, jobs: [own('completed'), hosted('in_progress')] }]))).toEqual(TWO)
    expect(pick(api(99, [{ run: 1, hoursAgo: 30, jobs: [own('queued'), own('queued')] }]))).toEqual(TWO)
  })

  it('leaves the PC alone while a claiming run has not made its jobs yet', () => {
    expect(pick(api(99, [{ run: 1, jobs: [hosted('in_progress')] }]))).toEqual([])
    expect(pick(api(99, [{ run: 1, jobs: [hosted('completed')] }]))).toEqual(TWO)
  })

  it("falls back to GitHub's runners on any error", () => {
    expect(pick({})).toEqual([])
    expect(pick(api(99), { apps: '' })).toEqual([])
    expect(pick(api(99), { 'queue-limit': 'many' })).toEqual([])
  })
})

describe('trainer_already_tested.py', () => {
  const passed = (labels: string[]): string => {
    const file = join(dir, 'jobs.json')
    const job = (n: number, l: string[]) => ({ name: `trainer-tests (${n})`, conclusion: 'success', labels: l })
    writeFileSync(file, JSON.stringify([job(1, ['windows-latest']), job(2, labels)]))
    const argv = ['--sha=x', `--repo=${REPO}`, '--shards=2', `--jobs-json=${file}`]
    return execFileSync(python, [join(root, '.github/scripts/trainer_already_tested.py'), ...argv], { encoding: 'utf8' }).trim()
  }

  it("does not let a release skip tests that only ran on the owner's PC", () => {
    expect(passed(['windows-latest'])).toBe('passed=true')
    expect(passed(['self-hosted', 'Windows', 'X64'])).toBe('passed=false')
  })
})

describe('apps.yml', () => {
  const workflow = readFileSync(join(root, '.github/workflows/apps.yml'), 'utf8').replace(/\r\n/g, '\n')
  const jobs = new Map(
    workflow
      .slice(workflow.indexOf('\njobs:\n'))
      .split(/\n(?= {2}[a-z-]+:\n)/)
      .slice(1)
      .map((text) => [text.trim().split(':')[0], text])
  )

  it('sends only the three trainer test jobs to a self-hosted runner, under the names the script picks', () => {
    const own = [...jobs].filter(([, text]) => /runs-on:.*self-hosted/.test(text)).map(([name]) => name)
    expect(own).toEqual(['trainer-tests', 'music-tests', 'llm-tests'])
    for (const name of own) {
      const text = jobs.get(name)!
      expect(text).toContain(`github.run_attempt == 1 && contains(fromJSON(needs.plan.outputs.local), format('${name} ({0})', matrix.shard))`)
      expect(text).toContain("|| 'windows-latest' }}")
      expect(text).toContain("CUDA_VISIBLE_DEVICES: '-1'")
      // setup-python changes the registry entries of the PC's own Python, and its cache is the PC's pip cache
      expect(text).toMatch(/if: runner\.environment != 'self-hosted'\n {8}uses: actions\/setup-python/)
      expect(text).toContain('own_runner_setup.ps1')
    }
  })
})
