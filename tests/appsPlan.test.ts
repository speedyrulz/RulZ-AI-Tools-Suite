import { execFileSync, spawnSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { PYTHON3, bash, hasBash, stepScript } from './workflowStep'

// Which apps the Apps workflow picks for a change (the plan job's `pick` step, run for real), and which other apps' tests
// read what changed (.github/scripts/cross_app_tests.py).

vi.setConfig({ testTimeout: 60_000, hookTimeout: 60_000 })

const root = resolve(__dirname, '..')
const yml = readFileSync(join(root, '.github/workflows/apps.yml'), 'utf8').replace(/\r\n/g, '\n')
const scripts = join(root, '.github/scripts')
const python = process.platform === 'win32' ? 'python' : 'python3'

describe.skipIf(!hasBash)('the pick step of apps.yml', () => {
  let dir = ''
  const git = (...args: string[]) =>
    execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'core.autocrlf=false', ...args], { cwd: dir, encoding: 'utf8', stdio: 'pipe' }).trim()
  const write = (path: string, text: string) => {
    mkdirSync(dirname(join(dir, path)), { recursive: true })
    writeFileSync(join(dir, path), text)
  }

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'pick-'))
    cpSync(scripts, join(dir, '.github/scripts'), { recursive: true, filter: (f) => !f.includes('__pycache__') })
    write('apps/RulzTrainer/rulztrainer/lora.py', 'x = 1\n'.repeat(20))
    write('apps/RulZ-Image-Organizer/rulz/grid.py', 'y = 1\n'.repeat(20))
    write('apps/rulz-llm-suite/src/shared/tools.ts', 'export const a = 1\n')
    write('step.sh', `${PYTHON3}\n${stepScript(yml, 'id: pick')}`)
    git('init', '-q')
    git('add', '-A')
    git('commit', '-q', '-m', 'one')
  })
  afterAll(() => rmSync(dir, { recursive: true, force: true, maxRetries: 5 }))

  /** What the step picks for a commit with this change. */
  function pick(change: () => void) {
    change()
    git('add', '-A')
    git('commit', '-q', '-m', 'next')
    const out = join(dir, '.git', 'output.txt')
    writeFileSync(out, '')
    const env = { ...process.env, GITHUB_REF: 'refs/heads/main', GITHUB_OUTPUT: out.replace(/\\/g, '/'), BEFORE: git('rev-parse', 'HEAD^'), BASE: '' }
    const done = spawnSync(bash, ['--noprofile', '--norc', '-eo', 'pipefail', 'step.sh'], { cwd: dir, encoding: 'utf8', env })
    expect(done.status, done.stdout + done.stderr).toBe(0)
    const value = (key: string) => (JSON.parse(new RegExp(`^${key}=(.*)$`, 'm').exec(readFileSync(out, 'utf8'))![1]) as string[]).sort()
    return { picked: value('picked'), cross: value('cross') }
  }

  it('picks both apps when a file moves from one to the other', () => {
    const moved = pick(() => renameSync(join(dir, 'apps/RulZ-Image-Organizer/rulz/grid.py'), join(dir, 'apps/RulzTrainer/grid.py')))
    expect(moved.picked).toEqual(['image-organizer', 'rulz-trainer'])
  })

  it('names the apps that did not change, but whose tests read a file that did', () => {
    expect(pick(() => write('apps/RulzTrainer/rulztrainer/lora.py', 'x = 2\n'))).toEqual({
      picked: ['rulz-trainer'],
      cross: ['music-trainer', 'trainer-optimizer']
    })
    expect(pick(() => write('apps/RulzTrainer/rulztrainer/datacheck.py', 'x = 2\n')).cross).toEqual(['image-preparer', 'music-trainer', 'trainer-optimizer'])
    expect(pick(() => write('apps/rulz-llm-suite/src/shared/tools.ts', 'export const a = 2\n')).cross).toEqual(['llm-trainer'])
  })

  it('does not name an app that is tested anyway, or for a file nobody else reads', () => {
    const both = pick(() => {
      write('apps/RulzTrainer/rulztrainer/lora.py', 'x = 3\n')
      write('apps/rulz-music-trainer/rulzmusic/common/lora.py', 'x = 3\n')
    })
    expect(both).toEqual({ picked: ['music-trainer', 'rulz-trainer'], cross: ['trainer-optimizer'] })
    expect(pick(() => write('apps/rulz-llm-suite/src/shared/other.ts', 'export const a = 2\n'))).toEqual({ picked: ['llm-suite'], cross: [] })
  })
})

describe('cross_app_tests.py and this repository', () => {
  const ask = (script: string, flag: string) => JSON.parse(execFileSync(python, ['-B', join(scripts, script), flag], { encoding: 'utf8' })) as Record<string, string[]>
  const depends = ask('tested_before.py', '--list-depends')
  const checks = ask('cross_app_tests.py', '--list')

  it('has tests for every app whose tests read another app’s folder, and they are there', () => {
    expect(Object.keys(checks).sort()).toEqual(Object.keys(depends).sort())
    for (const [app, files] of Object.entries(checks)) {
      expect(files.filter((f) => !existsSync(join(root, 'apps', app, 'tests', f))), app).toEqual([])
    }
  })
})

describe('ci.yml', () => {
  it('runs these tests for a change to any workflow, apps.yml and app-branches.yml included', () => {
    const ci = readFileSync(join(root, '.github/workflows/ci.yml'), 'utf8')
    expect(ci.match(/paths-ignore: .*/g)).toEqual(["paths-ignore: ['apps/**']", "paths-ignore: ['apps/**']"])
  })
})
