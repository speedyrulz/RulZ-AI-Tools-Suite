import { execFileSync, spawnSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { bash, hasBash, stepScript } from './workflowStep'

// What the workflows must not wait for or do twice (audit of 2026-12-28): a build that waits for another app's tests, test
// shards dealt without a look at what the files cost, a history split for an app that did not change, and an install of
// parts of Qt that an app does not use. The steps and scripts are run for real.

vi.setConfig({ testTimeout: 180_000, hookTimeout: 180_000 })

const root = resolve(__dirname, '..')
const scripts = join(root, '.github/scripts')
const python = process.platform === 'win32' ? 'python' : 'python3'
const workflow = (name: string) => readFileSync(join(root, '.github/workflows', name), 'utf8').replace(/\r\n/g, '\n')
const apps = workflow('apps.yml')
const unix = (path: string) => path.replace(/\\/g, '/')

const made: string[] = []
const folder = (name: string) => {
  const dir = mkdtempSync(join(tmpdir(), name))
  made.push(dir)
  return dir
}
afterAll(() => {
  for (const dir of made) rmSync(dir, { recursive: true, force: true, maxRetries: 5 })
})

const jobs = new Map(
  apps
    .slice(apps.indexOf('\njobs:\n'))
    .split(/\n(?= {2}[a-z-]+:\n)/)
    .slice(1)
    .map((text) => [text.trim().split(':')[0], text])
)
const everyApp = [...apps.matchAll(/\[([a-z-]+)\]=[A-Za-z-]+/g)].map((m) => m[1])

// GitHub's runners have jq; a PC may not.
const hasJq = hasBash && (!!process.env.CI || spawnSync(bash, ['-c', 'jq --version']).status === 0)

describe.skipIf(!hasJq)('the two lists of apps the plan job of apps.yml makes', () => {
  /** The outputs of plan's `tested` step, when tested_before.py finds these keys passed. */
  function plan(picked: string[], { skip = [] as string[], ref = 'refs/heads/main' } = {}) {
    const dir = folder('plan-')
    const out = join(dir, 'out.txt')
    const stubs = `python3() { echo 'skip=${JSON.stringify(skip)}'; echo 'markers={}'; }\njq() { command jq "$@" | tr -d '\\r'; }\n`
    writeFileSync(join(dir, 'step.sh'), stubs + stepScript(apps, 'id: tested'))
    const env = {
      ...process.env,
      PICKED: JSON.stringify(picked),
      GITHUB_REF: ref,
      GITHUB_REPOSITORY: 'o/r',
      GITHUB_RUN_ATTEMPT: '1',
      GITHUB_EVENT_NAME: 'push',
      GITHUB_OUTPUT: unix(out)
    }
    const done = spawnSync(bash, ['--noprofile', '--norc', '-eo', 'pipefail', 'step.sh'], { cwd: dir, encoding: 'utf8', env })
    expect(done.status, done.stdout + done.stderr).toBe(0)
    // Compared as text: the jobs' `if` compares with '[]'.
    const value = (key: string) => new RegExp(`^${key}=(.*)$`, 'm').exec(readFileSync(out, 'utf8'))?.[1]
    return { plain: value('apps_plain'), sharded: value('apps_sharded'), apps: value('apps') }
  }

  it('keeps an app that tests itself in its build apart from one that waits for its test shards', () => {
    expect(plan(['image-organizer'])).toEqual({ plain: '["image-organizer"]', sharded: '[]', apps: '["image-organizer"]' })
    expect(plan(['rulz-trainer'])).toEqual({ plain: '[]', sharded: '["rulz-trainer"]', apps: '["rulz-trainer"]' })
    expect(plan(['rulz-trainer', 'image-organizer'])).toMatchObject({ plain: '["image-organizer"]', sharded: '["rulz-trainer"]' })
    expect(plan([])).toEqual({ plain: '[]', sharded: '[]', apps: '[]' })
  })

  it('leaves out an app that already passed, but builds it once on its release tag', () => {
    expect(plan(['rulz-trainer', 'image-organizer'], { skip: ['image-organizer'] })).toMatchObject({ plain: '[]', sharded: '["rulz-trainer"]' })
    expect(plan(['rulz-trainer'], { skip: ['rulz-trainer'] })).toMatchObject({ plain: '[]', sharded: '[]' })
    for (const skip of [[], ['clip-extractor', 'image-grid']]) {
      expect(plan(['clip-extractor'], { skip, ref: 'refs/tags/clip-extractor-v1.2.3' })).toMatchObject({ plain: '[]', sharded: '["clip-extractor"]' })
      expect(plan(['image-grid'], { skip, ref: 'refs/tags/image-grid-v1.2.3' })).toMatchObject({ plain: '["image-grid"]', sharded: '[]' })
    }
  })

  it('puts every app in exactly one list, and in the sharded one exactly the apps with test jobs of their own', () => {
    expect(everyApp.length).toBeGreaterThan(20)
    const all = plan(everyApp)
    const [plain, sharded] = [all.plain, all.sharded].map((list) => JSON.parse(list!) as string[])
    expect([...plain, ...sharded].sort()).toEqual([...everyApp].sort())
    const own = [...jobs].filter(([name]) => name.endsWith('-tests')).flatMap(([, text]) => /outputs\.apps\), '([a-z-]+)'\)/.exec(text)?.[1] ?? [])
    expect(sharded.sort()).toEqual(own.sort())
    // The gate of each: without its shards' results it stops the build.
    for (const app of own) expect(jobs.get('build')).toMatch(new RegExp(`- if: env\\.APP == '${app}'\\n {8}name: Check the .+ tests passed\\n`))
  })
})

describe('the two build jobs of apps.yml', () => {
  it('run the same steps, and only the one with the sharded apps waits for the test shards', () => {
    const [build, sharded] = [jobs.get('build')!, jobs.get('build-sharded')!]
    expect(build).toMatch(/\n {4}needs: plan\n/)
    expect(build).toContain("needs.plan.outputs.apps_plain != '[]'")
    expect(build).toContain('app: ${{ fromJSON(needs.plan.outputs.apps_plain) }}')
    expect(sharded).toContain("needs.plan.outputs.apps_sharded != '[]'")
    expect(sharded).toContain('app: ${{ fromJSON(needs.plan.outputs.apps_sharded) }}')
    // One text for both. An anchor has to come before its aliases.
    for (const [key, name] of [['env', 'build_env'], ['steps', 'build_steps']]) {
      expect(build).toContain(`\n    ${key}: &${name}\n`)
      expect(sharded).toContain(`\n    ${key}: *${name}\n`)
    }
    expect(apps.indexOf('\n  build:\n')).toBeLessThan(apps.indexOf('\n  build-sharded:\n'))
  })
})

describe('trainer_shard.py', () => {
  /** Runs Python code with the script imported as `t`; what it prints is JSON. */
  const run = (code: string, dir = scripts) =>
    JSON.parse(execFileSync(python, ['-B', '-c', `import json, sys; sys.path.insert(0, sys.argv[1]); import trainer_shard as t\n${code}`, dir], { encoding: 'utf8' }))

  it('deals the slow files over the shards, and every file to exactly one', () => {
    // Four slow files, by name all in shard 1 of a round-robin over three.
    const files = Array.from({ length: 12 }, (_, i) => `tests/test_${String(i).padStart(2, '0')}.py`)
    const seconds = { [files[0]]: 90, [files[3]]: 60, [files[6]]: 40, [files[9]]: 30, 'tests/test_gone.py': 500 }
    const given = `files = ${JSON.stringify(files)}\nseconds = ${JSON.stringify(seconds)}\n`
    const three = run(`${given}print(json.dumps([t.shard_files(files, s, 3, seconds) for s in (1, 2, 3)]))`) as string[][]
    const work = three.map((shard) => shard.reduce((sum, f) => sum + (seconds[f] ?? 2), 0))
    expect(Math.max(...work)).toBeLessThanOrEqual(90)
    expect(three.map((shard) => [...shard].sort())).toEqual(three)
    const off = run(`${given}
print(json.dumps([n for n in range(1, 11) for given in (seconds, None)
                  if sorted(sum((t.shard_files(files, s, n, given) for s in range(1, n + 1)), [])) != files]))`)
    expect(off).toEqual([])
  })

  it('takes the seconds of the app it runs for, and deals round-robin for an app that has none', () => {
    const dir = folder('shard-')
    cpSync(join(scripts, 'trainer_shard.py'), join(dir, '.github/scripts/trainer_shard.py'))
    writeFileSync(join(dir, '.github/scripts/trainer_shard_seconds.json'), JSON.stringify({ Known: { 'tests/test_a.py': 50, 'tests/test_c.py': 50 } }))
    const shards = (app: string) => {
      mkdirSync(join(dir, 'apps', app, 'tests'), { recursive: true })
      for (const name of ['a', 'b', 'c', 'd']) writeFileSync(join(dir, 'apps', app, 'tests', `test_${name}.py`), '')
      const args = (n: number) => ['-B', '../../.github/scripts/trainer_shard.py', '--dir', '.', '--shard', String(n), '--of', '2']
      return [1, 2].map((n) => execFileSync(python, args(n), { cwd: join(dir, 'apps', app), encoding: 'utf8', stdio: 'pipe' }).trim().split(/\s+/))
    }
    expect(shards('Known')).toEqual([['tests/test_a.py', 'tests/test_b.py'], ['tests/test_c.py', 'tests/test_d.py']])
    expect(shards('Other')).toEqual([['tests/test_a.py', 'tests/test_c.py'], ['tests/test_b.py', 'tests/test_d.py']])
  })

  it('leaves out no test file of the Trainer with the seconds it has', () => {
    const [files, seconds, missing] = run(`
files = t.list_test_files()
seconds = json.loads(t.SECONDS_FILE.read_text(encoding='utf-8'))['RulzTrainer']
dealt = {n: sorted(sum((t.shard_files(files, s, n, seconds) for s in range(1, n + 1)), [])) for n in range(1, 11)}
print(json.dumps([len(files), len(set(seconds) & set(files)), [n for n, d in dealt.items() if d != files]]))`)
    expect(files).toBeGreaterThan(400)
    expect(seconds).toBeGreaterThan(50) // still names of files that are there
    expect(missing).toEqual([])
  })
})

const hasSubtree = hasBash && existsSync(join(execFileSync('git', ['--exec-path'], { encoding: 'utf8' }).trim(), 'git-subtree'))

describe.skipIf(!hasSubtree)('the split step of app-branches.yml', () => {
  const yml = workflow('app-branches.yml')
  let dir = ''
  let work = ''
  const git = (cwd: string, ...args: string[]) =>
    execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'core.autocrlf=false', ...args], { cwd, encoding: 'utf8', stdio: 'pipe' }).trim()
  const commit = (path: string, text: string) => {
    mkdirSync(dirname(join(work, path)), { recursive: true })
    writeFileSync(join(work, path), text)
    git(work, 'add', '-A')
    git(work, 'commit', '-q', '-m', `${path}: ${text}`)
  }
  const release = (tag: string) => git(work, 'tag', tag)
  const refs = (remote: string) => git(dir, 'ls-remote', join(dir, remote), 'refs/heads/app/*', 'refs/tags/*src-v*')

  let runs = 0
  /** A push of main, then the job in a fresh clone, as actions/checkout makes it. Returns the apps it split. */
  function run(remote = 'remote.git', change = (step: string) => step) {
    git(work, 'push', '-q', '--tags', join(dir, remote), 'HEAD:refs/heads/main')
    const clone = `run-${++runs}`
    git(dir, 'clone', '-q', '--no-local', join(dir, remote), clone)
    const steps = ['Split and push', 'Source tags'].map((name) => stepScript(yml, `name: ${name}`))
    writeFileSync(join(dir, 'step.sh'), `git() { if [ "$1" = subtree ]; then echo "$*" >> "$RUNNER_TEMP/splits.txt"; fi; command git "$@"; }\n${change(steps[0])}\n${steps[1]}`)
    writeFileSync(join(dir, 'splits.txt'), '')
    const env = { ...process.env, APPS: 'One:one:one-v Two:two:two-v', RUNNER_TEMP: unix(dir) }
    const done = spawnSync(bash, ['--noprofile', '--norc', '-e', '../step.sh'], { cwd: join(dir, clone), encoding: 'utf8', env })
    expect(done.status, done.stdout + done.stderr).toBe(0)
    return [...readFileSync(join(dir, 'splits.txt'), 'utf8').matchAll(/--prefix=apps\/(\S+)/g)].map((m) => m[1])
  }

  beforeAll(() => {
    dir = folder('split-')
    work = join(dir, 'work')
    for (const bare of ['remote.git', 'always.git']) git(dir, 'init', '-q', '--bare', '-b', 'main', bare)
    git(dir, 'init', '-q', '-b', 'main', 'work')
    commit('apps/One/a.py', '1')
    commit('apps/Two/a.py', '1')
  })

  it('splits only an app that changed or has a release its branch may not hold, and ends at the same commits and tags', () => {
    expect(run()).toEqual(['One', 'Two']) // no branches yet
    commit('README.md', 'x')
    expect(run()).toEqual([])
    commit('apps/One/a.py', '2')
    release('one-v1.0.0')
    expect(run()).toEqual(['One'])
    expect(refs('remote.git')).toContain('refs/tags/one-src-v1.0.0')
    // Changed and changed back between two runs, with a release in the middle: that release is not on the branch yet.
    commit('apps/Two/a.py', '2')
    release('two-v1.0.0')
    commit('apps/Two/a.py', '1')
    expect(run()).toEqual(['Two'])
    expect(refs('remote.git')).toContain('refs/tags/two-src-v1.0.0')
    expect(run()).toEqual([])
    // The same without a release: the next change brings those commits too.
    commit('apps/One/a.py', '3')
    commit('apps/One/a.py', '2')
    expect(run()).toEqual([])
    commit('apps/One/a.py', '4')
    expect(run()).toEqual(['One'])
    // The run auto-tag.yml starts after a release: the branch has that commit already, only its source tag is made.
    release('one-v2.0.0')
    expect(run()).toEqual([])
    expect(refs('remote.git')).toContain('refs/tags/one-src-v2.0.0')
    // Every app split each time, as before.
    const always = (step: string) => {
      expect(step).toContain('if unchanged; then')
      return step.replace('if unchanged; then', 'if false; then')
    }
    expect(run('always.git', always)).toEqual(['One', 'Two'])
    expect(refs('remote.git')).toBe(refs('always.git'))
    expect(refs('remote.git').split('\n')).toHaveLength(5)
  })
})

describe('the source apps with a Qt window', () => {
  // PySide6 also brings PySide6-Addons, with a whole web browser engine: 175 MB more to download, 460 MB more on disk.
  const essentials =
    'Concurrent Core DBus Designer Gui Help Network OpenGL OpenGLWidgets PrintSupport Qml Quick QuickControls2 QuickTest QuickWidgets Sql Svg SvgWidgets Test UiTools Widgets Xml'
      .split(' ')
      .map((name) => `Qt${name}`)

  it.each(['Rulz-Training-Captioner', 'RulZ-Image-Preparer', 'RulZ-Pose-and-Body-Match'])('%s installs PySide6-Essentials, and uses nothing else', (app) => {
    const base = join(root, 'apps', app)
    const asked = readFileSync(join(base, 'requirements.txt'), 'utf8').match(/^PySide6.*$/gm)
    expect(asked).toEqual([expect.stringMatching(/^PySide6-Essentials>=/)])
    const files = readdirSync(base, { recursive: true, encoding: 'utf8' }).filter((f) => /\.pyw?$/.test(f) && !/(^|[\\/])(\.venv|build|dist)[\\/]/.test(f))
    const used = files.flatMap((f) =>
      [...readFileSync(join(base, f), 'utf8').matchAll(/\bPySide6\.(Qt\w+)|from PySide6 import ([^\n]+)/g)].flatMap((m) => m[1] ?? m[2].match(/\bQt\w+/g) ?? [])
    )
    expect(used).toContain('QtWidgets')
    expect([...new Set(used)].filter((name) => !essentials.includes(name))).toEqual([])
  })
})
