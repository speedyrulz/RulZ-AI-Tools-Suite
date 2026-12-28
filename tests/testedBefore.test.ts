import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'

// Every test starts git and Python, which a busy Windows runner can take seconds over.
vi.setConfig({ testTimeout: 60_000 })

// .github/scripts/tested_before.py decides which apps' tests the Apps workflow leaves out, because the same code
// (version number aside) already passed them. A wrong "already passed" ships untested code, so it is run for real here.

const root = resolve(__dirname, '..')
const script = join(root, '.github/scripts/tested_before.py')
const python = process.platform === 'win32' ? 'python' : 'python3'
const made: string[] = []

afterAll(() => {
  for (const dir of made) rmSync(dir, { recursive: true, force: true })
})

const SHIP = {
  components: [
    {
      id: 'py-app',
      paths: ['apps/py-app/**'],
      version: {
        files: [
          { path: 'apps/py-app/pyproject.toml', regex: '^version\\s*=\\s*"([^"]+)"' },
          { path: 'apps/py-app/pkg/__init__.py', regex: '^__version__\\s*=\\s*"([^"]+)"' }
        ]
      }
    },
    {
      id: 'node-app',
      paths: ['apps/node-app/**'],
      version: {
        files: [
          { path: 'apps/node-app/package.json', json: 'version' },
          { path: 'apps/node-app/package-lock.json', json: 'version' },
          { path: 'apps/node-app/package-lock.json', json: ['packages', '', 'version'] },
          { path: 'apps/node-app/android/app/build.gradle', regex: 'versionName\\s+"([^"]+)"' }
        ]
      }
    },
    {
      id: 'net-app',
      paths: ['apps/net-app/**'],
      version: {
        files: [{ path: 'apps/net-app/src/Program.cs', regex: 'Assembly(?:File)?Version\\("(\\d+\\.\\d+\\.\\d+)\\.\\d+"\\)', count: 2 }]
      }
    },
    {
      id: 'kts-app',
      paths: ['apps/kts-app/**'],
      version: { files: [{ path: 'apps/kts-app/app/build.gradle.kts', regex: 'versionName\\s*=\\s*"([^"]+)"' }] }
    },
    {
      id: 'llm-suite',
      paths: ['apps/rulz-llm-suite/**'],
      version: { files: [{ path: 'apps/rulz-llm-suite/package.json', json: 'version' }] }
    }
  ]
}
const IDS = SHIP.components.map((c) => c.id)

/** The files of a small suite; `v` is the version of every app, `code` the gradle versionCode. */
function files(v = '1.2.0', code = 7): Record<string, string> {
  const lock = { name: 'n', version: v, packages: { '': { version: v }, 'node_modules/x': { version: '9.9.9' } } }
  return {
    '.claude/ship.json': JSON.stringify(SHIP),
    '.gitattributes': '* text=auto eol=lf\n',
    '.github/workflows/apps.yml': 'name: Apps\n',
    '.github/scripts/trainer_shard.py': '# shards\n',
    'tests/fixtures/shared.json': '{}\n',
    'apps/py-app/pyproject.toml': `[project]\nversion = "${v}"\n`,
    'apps/py-app/pkg/__init__.py': `__version__ = "${v}"\n`,
    'apps/py-app/pkg/code.py': 'x = 1\n',
    'apps/py-app/tests/test_code.py': 'assert True\n',
    'apps/node-app/package.json': JSON.stringify({ name: 'n', version: v }, null, 2),
    'apps/node-app/package-lock.json': JSON.stringify(lock, null, 2),
    'apps/node-app/android/app/build.gradle': `versionCode ${code}\nversionName "${v}"\n`,
    'apps/net-app/src/Program.cs': `[assembly: AssemblyVersion("${v}.0")]\n[assembly: AssemblyFileVersion("${v}.0")]\n`,
    'apps/kts-app/app/build.gradle.kts': `versionCode = ${code}\nversionName = "${v}"\n`,
    'apps/rulz-llm-suite/package.json': JSON.stringify({ version: v }),
    'apps/rulz-writer-android/src/shared/a.ts': 'export const a = 1\n'
  }
}

const git = (dir: string, ...args: string[]) =>
  execFileSync('git', ['-c', 'core.autocrlf=false', ...args], { cwd: dir, encoding: 'utf8', stdio: 'pipe' }).trim()

// One repository for all the tests, and trees instead of commits: every process costs a lot of time on Windows.
let shared = ''
function repo(): string {
  if (shared) return shared
  shared = mkdtempSync(join(tmpdir(), 'tested-'))
  made.push(shared)
  git(shared, 'init', '-q')
  return shared
}

/** The git tree that holds exactly these files. */
function tree(content: Record<string, string>): string {
  const dir = repo()
  for (const name of readdirSync(dir)) if (name !== '.git') rmSync(join(dir, name), { recursive: true, force: true })
  for (const [path, text] of Object.entries(content)) {
    mkdirSync(dirname(join(dir, path)), { recursive: true })
    writeFileSync(join(dir, path), text)
  }
  git(dir, 'add', '-A')
  return git(dir, 'write-tree')
}

function run(ref: string, apps: string[], extra: string[] = ['--no-skip'], dir = repo()) {
  const out = execFileSync(python, [script, '--root', dir, '--ref', ref, '--repo', 'o/r', '--apps', JSON.stringify(apps), ...extra], {
    encoding: 'utf8',
    stdio: 'pipe',
    env: { ...process.env, GITHUB_STEP_SUMMARY: '' }
  })
  const value = (key: string) => JSON.parse(new RegExp(`^${key}=(.*)$`, 'm').exec(out)![1])
  return { skip: value('skip') as string[], markers: value('markers') as Record<string, string> }
}

const known = new Map<string, Record<string, string>>()
function markersOf(content: Record<string, string>): Record<string, string> {
  const ref = tree(content)
  if (!known.has(ref)) known.set(ref, run(ref, IDS).markers)
  return known.get(ref)!
}

/** Which apps' fingerprints a change alters. */
function changedBy(change: Record<string, string>, base = files()): string[] {
  const before = markersOf(base)
  const after = markersOf({ ...base, ...change })
  expect(Object.keys(before)).toEqual(IDS)
  expect(Object.keys(after)).toEqual(IDS)
  return IDS.filter((id) => before[id] !== after[id])
}

describe('tested_before.py: the fingerprint', () => {
  it('stays the same for a version-only renumber, in every kind of version file', () => {
    expect(changedBy(files('1.3.0', 8))).toEqual([])
  })

  it('changes with one byte of code, only for that app', () => {
    expect(changedBy({ 'apps/py-app/pkg/code.py': 'x = 2\n' })).toEqual(['py-app'])
  })

  it('changes when something else in a version file changes with the version', () => {
    expect(changedBy({ ...files('1.3.0'), 'apps/node-app/package.json': JSON.stringify({ name: 'm', version: '1.3.0' }) })).toEqual(['node-app'])
  })

  it('changes for every app with the workflow, a test helper or the shared test cases', () => {
    expect(changedBy({ '.github/workflows/apps.yml': 'name: Apps 2\n' })).toEqual(IDS)
    expect(changedBy({ '.github/scripts/trainer_shard.py': '# other\n' })).toEqual(IDS)
    expect(changedBy({ '.github/scripts/trainer_shard_seconds.json': '{}\n' })).toEqual(IDS)
    expect(changedBy({ 'tests/fixtures/shared.json': '{"a":1}\n' })).toEqual(IDS)
  })

  it('changes with code another app’s tests read', () => {
    expect(changedBy({ 'apps/rulz-writer-android/src/shared/a.ts': 'export const a = 2\n' })).toEqual(['llm-suite'])
  })

  it('counts the version when the version files disagree', () => {
    const base = { ...files(), 'apps/py-app/pkg/__init__.py': '__version__ = "1.1.0"\n' }
    expect(changedBy({ 'apps/py-app/pyproject.toml': '[project]\nversion = "1.3.0"\n' }, base)).toEqual(['py-app'])
    const two = { 'apps/net-app/src/Program.cs': '[assembly: AssemblyVersion("1.2.0.0")]\n[assembly: AssemblyFileVersion("1.1.0.0")]\n' }
    expect(changedBy({ 'apps/net-app/src/Program.cs': two['apps/net-app/src/Program.cs'].replace('1.2.0', '1.3.0') }, { ...files(), ...two })).toEqual(['net-app'])
  })

  it('counts the version when a test names it', () => {
    const base = { ...files(), 'apps/py-app/tests/test_code.py': "assert __version__ == '1.2.0'\n" }
    const change = {
      'apps/py-app/pyproject.toml': '[project]\nversion = "1.3.0"\n',
      'apps/py-app/pkg/__init__.py': '__version__ = "1.3.0"\n'
    }
    expect(changedBy(change, base)).toEqual(['py-app'])
    expect(changedBy(change)).toEqual([])
  })

  it('gives no marker for an app it cannot fingerprint', () => {
    expect(run(tree(files()), ['unknown', 'py-app']).markers).toEqual({ 'py-app': expect.stringMatching(/^tested-py-app-[0-9a-f]{32}$/) })
  })
})

describe('tested_before.py: the lookup', () => {
  const ref = tree(files())
  const name = run(ref, ['py-app']).markers['py-app']
  const list = `repos/o/r/actions/artifacts?name=${name}&per_page=100`
  const artifact = (over: object = {}, workflowRun: object = {}) => ({
    name,
    expired: false,
    workflow_run: { id: 5, repository_id: 1, head_repository_id: 1, ...workflowRun },
    ...over
  })
  const ask = (answers: object) => {
    const file = join(repo(), '.git', 'api.json')
    writeFileSync(file, JSON.stringify(answers))
    return run(ref, ['py-app'], ['--api-json', file])
  }
  const runOf = (path: string) => ({ 'repos/o/r/actions/runs/5': { path, html_url: 'https://example.test/5' } })

  it('skips on a marker this repository’s Apps workflow uploaded', () => {
    const answer = ask({ [list]: { artifacts: [artifact()] }, ...runOf('.github/workflows/apps.yml') })
    expect(answer.skip).toEqual(['py-app'])
    expect(answer.markers['py-app']).toBe(name)
  })

  it.each([
    ['there is none', { artifacts: [] }, '.github/workflows/apps.yml'],
    ['a fork uploaded it', { artifacts: [artifact({}, { head_repository_id: 2 })] }, '.github/workflows/apps.yml'],
    ['it has expired', { artifacts: [artifact({ expired: true })] }, '.github/workflows/apps.yml'],
    ['another workflow uploaded it', { artifacts: [artifact()] }, '.github/workflows/other.yml']
  ])('does not skip when %s', (_why, artifacts, path) => {
    expect(ask({ [list]: artifacts, ...runOf(path) }).skip).toEqual([])
  })

  it('skips nothing when a lookup fails', () => {
    const answer = ask({ [list]: { artifacts: [artifact()] } }) // the run cannot be read
    expect(answer.skip).toEqual([])
    expect(answer.markers['py-app']).toBe(name)
  })
})

describe('tested_before.py and this repository', () => {
  const yml = readFileSync(join(root, '.github/workflows/apps.yml'), 'utf8').replace(/\r\n/g, '\n')
  const apps = [...yml.matchAll(/\[([a-z-]+)\]=([A-Za-z-]+)/g)].map((m) => ({ id: m[1], dir: m[2] }))
  const jobs = yml.slice(yml.indexOf('\njobs:\n')).split(/\n(?= {2}[a-z-]+:\n)/).slice(1)

  it('can fingerprint every app the Apps workflow builds', () => {
    expect(apps.length).toBeGreaterThan(20)
    const { markers } = run('HEAD', apps.map((a) => a.id), ['--no-skip'], root)
    for (const { id } of apps) expect(markers[id], id).toMatch(new RegExp(`^tested-${id}-[0-9a-f]{32}$`))
    const side = ['trainer-unzip-linux', 'model-library-linux', 'workflow-to-bucket-ubuntu-latest', 'workflow-to-bucket-windows-latest']
    for (const key of [...side, ...[1, 2, 3].map((n) => `coding-agent-app-tests-${n}`)]) {
      expect(markers[key], key).toBeDefined()
    }
  }, 60_000)

  it('tests the Coding Agent’s app again when only its build passed', () => {
    const { markers } = run('HEAD', ['coding-agent'], ['--no-skip'], root)
    const answers = Object.entries(markers).map(([key, name]) => [
      `repos/o/r/actions/artifacts?name=${name}&per_page=100`,
      // The build job was green and uploaded its marker; the app tests failed in the same run.
      { artifacts: key === 'coding-agent' ? [{ name, expired: false, workflow_run: { id: 5, repository_id: 1, head_repository_id: 1 } }] : [] }
    ])
    const file = join(repo(), '.git', 'api-agent.json')
    writeFileSync(file, JSON.stringify({ ...Object.fromEntries(answers), 'repos/o/r/actions/runs/5': { path: '.github/workflows/apps.yml' } }))
    expect(run('HEAD', ['coding-agent'], ['--api-json', file], root).skip).toEqual(['coding-agent'])
    const job = jobs.find((j) => j.startsWith('  coding-agent-app-tests:'))!
    expect(job).toContain("contains(fromJSON(needs.plan.outputs.picked), 'coding-agent')")
    for (const n of [1, 2, 3]) expect(job).toContain(`contains(fromJSON(needs.plan.outputs.skip), 'coding-agent-app-tests-${n}')`)
    expect(job).toMatch(/shard: \[1, 2, 3\]/)
    // The marker is the last step, so it is only there when the tests before it passed.
    const last = job.split(/\n(?= {6}- )/).at(-1)!
    expect(last).toContain("name: ${{ fromJSON(needs.plan.outputs.markers)[format('coding-agent-app-tests-{0}', matrix.shard)] }}")
  })

  it('leaves out a job on the app’s own marker only when the build job, which uploads it, waits for that job', () => {
    const name = (job: string) => /^ {2}([a-z-]+):/.exec(job)![1]
    const needs = /\n {4}needs: \[(.+)\]/.exec(jobs.find((j) => name(j) === 'build-sharded')!)![1].split(', ')
    const onApps = jobs.filter((j) => /\n {4}if: .*needs\.plan\.outputs\.apps\)/.test(j)).map(name)
    expect(onApps.length).toBeGreaterThan(4)
    expect(onApps.filter((n) => !needs.includes(n))).toEqual([])
  })

  it('knows every app whose tests or build read another app’s folder', () => {
    const depends = JSON.parse(execFileSync(python, [script, '--list-depends'], { encoding: 'utf8' })) as Record<string, string[]>
    const dirs = apps.map((a) => a.dir)
    const walk = (dir: string): string[] =>
      readdirSync(dir).flatMap((name) => {
        if (['node_modules', '.venv', 'dist', 'out', 'build', 'bin', '__pycache__'].includes(name)) return []
        const path = join(dir, name)
        return statSync(path).isDirectory() ? walk(path) : [path]
      })
    const missing: string[] = []
    for (const app of dirs) {
      const base = join(root, 'apps', app)
      for (const file of walk(base)) {
        const short = file.slice(base.length + 1).replace(/\\/g, '/')
        if (!/\.(py|ts|tsx|mjs|cs|kt|kts|json)$/.test(short) || !/(^|\/)tests?\/|test[^/]*$|^(vite|vitest|tsconfig)/i.test(short)) continue
        const text = readFileSync(file, 'utf8')
        for (const other of dirs) {
          if (other === app || (depends[app] ?? []).some((d) => d.split('/')[1] === other)) continue
          // "parent / 'X'", "'..', 'X'" and "'../../X": a path that leaves the app's folder for another one.
          const reaches = new RegExp(`(\\.parent\\s*/\\s*|parents\\[\\d\\]\\s*/\\s*|['"]\\.\\.['"],\\s*|\\.\\./)['"]?${other}(?![\\w-])`)
          // The Captioner's tests make their own pretend "apps/RulzTrainer" in a temporary folder.
          if (app === 'Rulz-Training-Captioner' && other === 'RulzTrainer') continue
          if (reaches.test(text)) missing.push(`${app} -> ${other} (${short})`)
        }
      }
    }
    expect(missing).toEqual([])
  }, 60_000)

  it('leaves out every test step of the build job for an app that already passed', () => {
    const build = yml.slice(yml.indexOf('\n  build:\n'))
    const steps = build.split(/\n(?= {6}- )/)
    const testing = steps.filter((s) => /name: Run the .* tests/.test(s))
    expect(testing.length).toBeGreaterThanOrEqual(9)
    for (const step of testing) expect(step).toContain("env.TESTED_BEFORE != 'true'")
    // A marker is only uploaded when the tests of this run really ran.
    const marker = steps.find((s) => s.includes('markers)[matrix.app]'))!
    expect(marker).toContain("env.TESTED_BEFORE != 'true' && needs.trainer-already-tested.outputs.passed != 'true'")
    expect(build.indexOf(marker)).toBeLessThan(build.indexOf('- name: Publish the release'))
  })
})
