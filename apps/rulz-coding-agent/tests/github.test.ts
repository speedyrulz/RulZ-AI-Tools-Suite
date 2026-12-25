// Save to GitHub: real git against a LOCAL bare repository, and a fake GitHub CLI (an injected runner). Nothing here
// talks to GitHub.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, describe, expect, it } from 'vitest'
import type { GithubPlan, GithubRepoInfo, TaskRecord } from '@shared/types'
import { findProgram } from '../src/main/agent/syntaxCheck'
import { appGitDir, cleanRepoName, commitMessage, GithubSaver, MAX_LEFT_OUT, REMOTE_CHANGED, rootProblem, SAVING_MESSAGE, validRepo, type SaveTarget } from '../src/main/github/save'
import { fixedExcludeOf, knownBinaryKind, leftOutBy, MAX_HITS_PER_FILE, SCAN_TOO_LONG, scanBlob, scanText, textEncoding } from '../src/main/github/secrets'
import { credentialHelper, ghConfigDir, ghEnv, gitEnv, gitVersionOk, ProcessRunner, type RunOptions, type RunResult, type Runner } from '../src/main/github/tools'
import { isComputerOnly } from '../src/main/remote/server'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-gh-'))
const real = new ProcessRunner()
afterAll(async () => {
  await real.dispose()
  rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
})

const GH = 'C:/Program Files/Fake GH/gh.exe'
const gitPath = await findProgram('git', base)
let n = 0

const git = (cwd: string, ...args: string[]): string =>
  execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', '-c', 'init.defaultBranch=main', ...args], {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: join(base, 'none') }
  })

const write = (root: string, rel: string, content: string | Buffer): void => {
  mkdirSync(join(root, rel, '..'), { recursive: true })
  writeFileSync(join(root, rel), content)
}

interface FakeRepo {
  id: number
  full_name: string
  name: string
  private: boolean
  visibility?: string
  owner: { login: string }
  html_url: string
}

interface Call {
  file: string
  args: string[]
  env: NodeJS.ProcessEnv
}

/** The fake GitHub: a signed-in user, the repositories it has, and every call made. */
class FakeGithub {
  login = 'octo'
  id = 4242
  signedIn = true
  apiError = false
  repos = new Map<string, FakeRepo>()
  calls: Call[] = []
  nextId = 900
  /** Holds `auth status` until released (to see the reservation). */
  hold: Promise<void> | null = null

  constructor(private readonly remotes: string) {}

  remotePath(owner: string, name: string): string {
    return join(this.remotes, `${owner}--${name}.git`)
  }

  remoteUrl = (owner: string, name: string): string => pathToFileURL(this.remotePath(owner, name)).href

  ghCalls(): string[][] {
    return this.calls.filter((c) => c.file === GH).map((c) => c.args)
  }

  run: Runner = async (file: string, args: string[], opts: RunOptions): Promise<RunResult> => {
    this.calls.push({ file, args, env: opts.env })
    if (file !== GH) return real.run(file, args, opts)
    const ok = (body: unknown): RunResult => ({ code: 0, stdout: typeof body === 'string' ? body : JSON.stringify(body), stderr: '' })
    const fail = (stderr: string): RunResult => ({ code: 1, stdout: '', stderr })
    if (args[0] === 'auth' && args[1] === 'status') {
      if (this.hold) await this.hold
      return this.signedIn ? ok('Logged in to github.com') : fail('You are not logged into any GitHub hosts.')
    }
    if (this.apiError && args[0] === 'api' && args[1].startsWith('repos/')) return fail('gh: Server Error (HTTP 500)')
    if (args[0] === 'api' && args[1] === 'user') return ok({ login: this.login, id: this.id })
    if (args[0] === 'api' && args[1] === '-X' && args[2] === 'PUT') return ok('')
    if (args[0] === 'api' && args[1].startsWith('repos/')) {
      const repo = this.repos.get(args[1].slice(6).toLowerCase())
      return repo ? ok(repo) : fail('gh: Not Found (HTTP 404)')
    }
    if (args[0] === 'repo' && args[1] === 'create') {
      if (!args[2].startsWith('github.com/')) return fail('fake gh: no host named')
      args = [...args.slice(0, 2), args[2].slice('github.com/'.length), ...args.slice(3)]
      const [owner, name] = args[2].split('/')
      if (this.repos.has(args[2].toLowerCase())) return fail('Name already exists on this account')
      this.repos.set(args[2].toLowerCase(), {
        id: this.nextId++,
        full_name: args[2],
        name,
        private: args.includes('--private'),
        visibility: args.includes('--private') ? 'private' : 'public',
        owner: { login: owner },
        html_url: `https://github.com/${args[2]}`
      })
      mkdirSync(this.remotes, { recursive: true })
      git(this.remotes, 'init', '--quiet', '--bare', this.remotePath(owner, name))
      return ok(`https://github.com/${args[2]}\n`)
    }
    return fail(`fake gh: unexpected ${args.join(' ')}`)
  }
}

interface Setup {
  root: string
  userData: string
  fake: FakeGithub
  saver: GithubSaver
  target: SaveTarget
  data: SaveTarget['data']
}

function setup(opts: { baseEnv?: NodeJS.ProcessEnv; maxFileBytes?: number; maxFiles?: number; maxFolders?: number; folder?: string } = {}): Setup {
  const dir = join(base, `t${++n}`)
  const root = join(dir, opts.folder ?? 'My Cool App')
  const userData = join(dir, 'userData')
  mkdirSync(root, { recursive: true })
  const fake = new FakeGithub(join(dir, 'remotes'))
  const saver = new GithubSaver({
    dir: join(userData, 'github'),
    run: fake.run,
    find: async (name) => (name === 'git' ? gitPath : GH),
    remoteUrl: fake.remoteUrl,
    baseEnv: opts.baseEnv ?? process.env,
    maxFileBytes: opts.maxFileBytes,
    maxFiles: opts.maxFiles,
    maxFolders: opts.maxFolders
  })
  const data: SaveTarget['data'] = { tasks: [] }
  return { root, userData, fake, saver, data, target: { root, data, persist: async () => undefined } }
}

const task = (title: string, at: number): TaskRecord => ({ id: `id-${title}`, title, startedAt: at, endedAt: at + 1, outcome: 'done', steps: [], files: [] })

async function ready(s: Setup, name?: string): Promise<Extract<GithubPlan, { status: 'ready' }>> {
  const plan = await s.saver.prepare(s.target, name)
  if (plan.status !== 'ready') throw new Error(`expected ready, got ${JSON.stringify(plan)}`)
  return plan
}

/** First save under the name "my-cool-app". */
async function firstSave(s: Setup): Promise<GithubRepoInfo> {
  const plan = await ready(s, 'my-cool-app')
  await s.saver.save(s.target, plan.planId)
  return s.data.github!
}

const remote = (s: Setup, ...args: string[]): string => git(s.fake.remotePath('octo', 'my-cool-app'), ...args)
const remoteFiles = (s: Setup): string[] => remote(s, 'ls-tree', '-r', '--name-only', 'main').split('\n').filter(Boolean).sort()

describe.runIf(!!gitPath)('Save to GitHub', { timeout: 120_000 }, () => {
  it('first save asks for a name, creates a private repository and pushes; the second save fast-forwards', async () => {
    const s = setup()
    write(s.root, 'index.html', '<h1>hi</h1>\n')
    write(s.root, 'src/app.js', 'console.log(1)\n')
    s.data.tasks.push(task('Make the page', 1000))

    const first = await s.saver.prepare(s.target)
    expect(first).toEqual({ status: 'name', login: 'octo', proposed: 'My-Cool-App' })
    const plan = await ready(s, 'my-cool-app')
    expect(plan.repo).toEqual({ fullName: 'octo/my-cool-app', isNew: true })
    expect(plan.files).toBe(2)
    expect(plan.message).toBe('Saved from RulZ Coding Agent\n\n- Make the page\n')
    // Nothing was created yet: the owner hasn't confirmed.
    expect(s.fake.repos.size).toBe(0)

    const saved = await s.saver.save(s.target, plan.planId)
    expect(saved.fullName).toBe('octo/my-cool-app')
    const create = s.fake.ghCalls().find((a) => a[0] === 'repo')!
    expect(create).toEqual(['repo', 'create', 'github.com/octo/my-cool-app', '--private', '--disable-wiki', '--disable-issues'])
    expect(s.fake.ghCalls()).toContainEqual(['api', '-X', 'PUT', 'repos/octo/my-cool-app/actions/permissions', '-F', 'enabled=false', '--hostname', 'github.com'])
    expect(s.data.github).toMatchObject({ owner: 'octo', name: 'my-cool-app', id: 900, fullName: 'octo/my-cool-app', url: 'https://github.com/octo/my-cool-app', lastCommit: saved.commit })
    expect(remoteFiles(s)).toEqual(['index.html', 'src/app.js'])
    expect(remote(s, 'log', '-1', '--format=%an <%ae>|%s', 'main').trim()).toBe('octo <4242+octo@users.noreply.github.com>|Saved from RulZ Coding Agent')
    // The project has no .git of its own and none was made.
    expect(existsSync(join(s.root, '.git'))).toBe(false)

    // Nothing changed: nothing to send.
    expect((await s.saver.prepare(s.target)).status).toBe('nothing')

    write(s.root, 'src/app.js', 'console.log(2)\n')
    s.data.tasks.push(task('Change the log', s.data.github!.lastSavedAt! + 10))
    const second = await ready(s)
    expect(second.repo).toEqual({ fullName: 'octo/my-cool-app', isNew: false, url: 'https://github.com/octo/my-cool-app' })
    expect(second.message).toBe('Saved from RulZ Coding Agent\n\n- Change the log\n')
    const again = await s.saver.save(s.target, second.planId)
    expect(remote(s, 'rev-parse', 'main^').trim()).toBe(saved.commit)
    expect(remote(s, 'rev-parse', 'main').trim()).toBe(again.commit)
    expect(s.fake.ghCalls().filter((a) => a[0] === 'repo')).toHaveLength(1)
  })

  it('never pushes into a repository it did not create: a taken name asks for another', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    s.fake.repos.set('octo/taken', { id: 1, full_name: 'octo/taken', name: 'taken', private: true, owner: { login: 'octo' }, html_url: 'https://github.com/octo/taken' })
    const plan = await s.saver.prepare(s.target, 'taken')
    expect(plan).toMatchObject({ status: 'name', proposed: 'taken', why: expect.stringContaining('already have a repository named octo/taken') })
    const bad = await s.saver.prepare(s.target, '-rf')
    expect(bad).toMatchObject({ status: 'name', why: expect.stringContaining('letters, digits') })
  })

  it('honours .gitignore and the fixed list, and leaves the owner\'s own .git alone', async () => {
    const s = setup()
    git(s.root, 'init', '--quiet')
    write(s.root, '.gitignore', 'private-notes/\n*.log\n')
    write(s.root, 'app.js', 'x\n')
    write(s.root, 'private-notes/plan.txt', 'p\n')
    write(s.root, 'debug.log', 'l\n')
    write(s.root, 'node_modules/pkg/index.js', 'm\n')
    write(s.root, '.env', 'KEY=1\n')
    write(s.root, 'deploy/server.pem', 'pem\n')
    write(s.root, '.github/workflows/ci.yml', 'on: push\n')
    git(s.root, 'add', 'app.js')
    git(s.root, 'commit', '--quiet', '-m', 'own')
    const ownHead = git(s.root, 'rev-parse', 'HEAD').trim()
    const ownIndex = readFileSync(join(s.root, '.git', 'index'))

    const plan = await ready(s, 'my-cool-app')
    expect(plan.leftOut.fixed).toEqual(expect.arrayContaining(['.env', 'deploy/server.pem', '.github/workflows/', 'node_modules/']))
    await s.saver.save(s.target, plan.planId)
    expect(remoteFiles(s)).toEqual(['.gitignore', 'app.js'])
    expect(git(s.root, 'rev-parse', 'HEAD').trim()).toBe(ownHead)
    expect(readFileSync(join(s.root, '.git', 'index')).equals(ownIndex)).toBe(true)
    expect(git(s.root, 'remote').trim()).toBe('')
  })

  it("refuses a fixed-list file a .gitignore lets back in (`!.env`), in any case", async () => {
    const s = setup()
    write(s.root, '.gitignore', '!.env\n!ID_RSA\n')
    write(s.root, 'app.js', 'x\n')
    write(s.root, '.env', 'NAME=1\n')
    write(s.root, 'keys/ID_RSA', 'k\n')
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan.status).toBe('blocked')
    if (plan.status !== 'blocked') return
    expect(plan.problems.map((p) => p.file).sort()).toEqual(['.env', 'keys/ID_RSA'])
    expect(s.fake.repos.size).toBe(0)
  })

  it('names folders that are separate git projects and leaves them out', async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    write(s.root, 'vendor/lib/lib.js', 'lib\n')
    git(join(s.root, 'vendor/lib'), 'init', '--quiet')
    git(join(s.root, 'vendor/lib'), 'add', '-A')
    git(join(s.root, 'vendor/lib'), 'commit', '--quiet', '-m', 'lib')
    write(s.root, 'empty-repo/readme.txt', 'r\n')
    git(join(s.root, 'empty-repo'), 'init', '--quiet')
    const plan = await ready(s, 'my-cool-app')
    expect(plan.leftOut.nested).toEqual(['empty-repo', 'vendor/lib'])
    await s.saver.save(s.target, plan.planId)
    expect(remoteFiles(s)).toEqual(['app.js'])
  })

  it('refuses files over the size limit', async () => {
    const s = setup({ maxFileBytes: 1000 })
    write(s.root, 'app.js', 'x\n')
    write(s.root, 'video.bin', Buffer.alloc(2000, 1))
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan).toMatchObject({ status: 'blocked', problems: [{ file: 'video.bin', what: expect.stringContaining('over') }] })
    // Found by its size before staging: never read into the app's git dir.
    const sha = git(s.root, 'hash-object', 'video.bin').trim()
    const gitDir = await appGitDir(join(s.userData, 'github'), s.root)
    expect(() => execFileSync('git', ['--git-dir', gitDir, 'cat-file', '-e', sha], { stdio: 'ignore' })).toThrow()
  })

  it('clears lock files a stopped git left behind', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    const dir = (await appGitDir(join(s.userData, 'github'), s.root))
    writeFileSync(join(dir, 'index.lock'), '')
    writeFileSync(join(dir, 'refs', 'heads', 'main.lock'), '')
    write(s.root, 'a.txt', 'b\n')
    const plan = await ready(s)
    await s.saver.save(s.target, plan.planId)
    expect(remote(s, 'show', 'main:a.txt')).toBe('b\n')
  })

  it('picks up a save the app was closed in the middle of (pushed, not yet noted)', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    const dir = (await appGitDir(join(s.userData, 'github'), s.root))
    // The commit reached GitHub, but the app stopped before moving its own main.
    const other = join(base, `clone${n}`)
    git(base, 'clone', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), other)
    write(other, 'a.txt', 'pushed\n')
    git(other, 'commit', '--quiet', '-am', 'Saved from RulZ Coding Agent')
    git(other, 'push', '--quiet', 'origin', 'HEAD:main')
    const pushed = remote(s, 'rev-parse', 'main').trim()
    git(base, '--git-dir', dir, 'fetch', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), 'main')
    git(base, '--git-dir', dir, 'update-ref', 'refs/rulz/pushing', pushed)
    write(s.root, 'a.txt', 'next\n')
    const plan = await ready(s)
    await s.saver.save(s.target, plan.planId)
    expect(remote(s, 'rev-parse', 'main^').trim()).toBe(pushed)
    expect(git(base, '--git-dir', dir, 'for-each-ref', 'refs/rulz/pushing').trim()).toBe('')
  })

  it('refuses a file reached through a junction to a folder outside the project', async () => {
    const s = setup()
    const outside = join(base, `outside${n}`)
    write(outside, 'secret.txt', 'outside\n')
    write(s.root, 'app.js', 'x\n')
    symlinkSync(outside, join(s.root, 'linked'), 'junction')
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    // Found as a link before git reads anything through it.
    expect(plan).toMatchObject({ status: 'blocked', problems: [{ file: 'linked', what: expect.stringContaining('Folder links are not saved') }] })
  })

  it('blocks a save with a secret (masked), also in a UTF-16 file and far into a long line', async () => {
    const s = setup()
    write(s.root, 'app.js', `const key = "ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"\n`)
    write(s.root, 'notes-utf16.txt', Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(`line one\r\nAWS AKIAQWERTYUIOPASDFGH\r\n`, 'utf16le')]))
    write(s.root, 'picture.bin', Buffer.from([0, 1, 2, 3, 0, 0]))
    write(s.root, 'bundle.min.js', `var a="${'q'.repeat(10_000)}",k="sk-ant-api03-${'aB3dE5fG7h'.repeat(3)}";`)
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan.status).toBe('blocked')
    if (plan.status !== 'blocked') return
    expect(plan.problems).toEqual(
      expect.arrayContaining([
        { file: 'app.js', line: 1, what: 'GitHub token', masked: 'ghp_…' },
        { file: 'notes-utf16.txt', line: 2, what: 'AWS access key', masked: 'AKIA…' },
        { file: 'bundle.min.js', line: 1, what: 'Anthropic API key', masked: 'sk-a…' }
      ])
    )
    // The full value is never in what is shown.
    expect(JSON.stringify(plan)).not.toContain('a1B2c3D4')
  })

  it('leaves a task title that holds a key out of the commit message, and says so', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    s.data.tasks.push(task('Add login', 5), task(`Use token sk-ant-${'x1Y2z3'.repeat(5)}`, 6))
    const plan = await ready(s, 'my-cool-app')
    expect(plan.message).toBe('Saved from RulZ Coding Agent\n\n- Add login\n')
    expect(plan.omittedTitles).toBe(1)
    await s.saver.save(s.target, plan.planId)
    expect(remote(s, 'log', '-1', '--format=%B', 'main')).not.toContain('sk-ant')
  })

  it('"Leave this file out" works and is enforced even when .gitignore lets the file back in', async () => {
    const s = setup()
    write(s.root, '.gitignore', '!notes.txt\n')
    write(s.root, 'app.js', 'x\n')
    write(s.root, 'notes.txt', `password = "Zx9!qL2#vB7$wK4m"\n`)
    write(s.root, 'drafts/a.txt', 'a\n')
    const blocked = await s.saver.prepare(s.target, 'my-cool-app')
    expect(blocked).toMatchObject({ status: 'blocked', problems: [{ file: 'notes.txt', what: 'password or key', masked: 'Zx9!…' }] })
    await s.saver.setLeftOut(s.target, 'notes.txt', true)
    await s.saver.setLeftOut(s.target, 'drafts', true)
    expect(s.data.githubLeftOut).toEqual(['notes.txt', 'drafts'])
    const plan = await ready(s, 'my-cool-app')
    expect(plan.leftOut.owner).toEqual(['drafts', 'notes.txt'])
    expect(readFileSync(join(await appGitDir(join(s.userData, 'github'), s.root), 'info', 'exclude'), 'utf8')).toContain('/notes.txt')
    await s.saver.save(s.target, plan.planId)
    expect(remoteFiles(s)).toEqual(['.gitignore', 'app.js'])
    // Nothing about it is written into the project.
    expect(readFileSync(join(s.root, '.gitignore'), 'utf8')).toBe('!notes.txt\n')
    await expect(s.saver.setLeftOut(s.target, '../outside.txt', true)).rejects.toThrow('not a file in the project')
  })

  const tampered: [string, (r: FakeRepo, f: FakeGithub) => void, string][] = [
    ['not private', (r) => ((r.private = false), (r.visibility = 'public')), 'is not private'],
    ['a different id', (r) => (r.id = 12345), 'not the repository this app created'],
    ['renamed', (r) => (r.full_name = 'octo/renamed'), 'renamed or moved'],
    ['owned by someone else', (r) => (r.owner = { login: 'mallory' }), 'belongs to someone else'],
    ['an API error', (_r, f) => (f.apiError = true), "didn't answer"],
    ['gone', (_r, f) => f.repos.clear(), "isn't on GitHub any more"]
  ]
  for (const [what, change, said] of tampered) {
    it(`stops before the push when the repository is ${what}`, async () => {
      const s = setup()
      write(s.root, 'a.txt', 'a\n')
      await firstSave(s)
      const before = remote(s, 'rev-parse', 'main').trim()
      write(s.root, 'a.txt', 'b\n')
      // Between the confirm dialog and the push.
      const plan = await ready(s)
      change(s.fake.repos.get('octo/my-cool-app')!, s.fake)
      await expect(s.saver.save(s.target, plan.planId)).rejects.toThrow(said)
      // And when it was already so before.
      await expect(s.saver.prepare(s.target)).rejects.toThrow(said)
      expect(remote(s, 'rev-parse', 'main').trim()).toBe(before)
    })
  }

  it('stops when the GitHub CLI is signed in as another account', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    s.fake.login = 'someone'
    await expect(s.saver.prepare(s.target)).rejects.toThrow('signed in as someone')
  })

  it('after the git dir was lost, fetches main first so the push is a fast-forward', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    const first = remote(s, 'rev-parse', 'main').trim()
    rmSync((await appGitDir(join(s.userData, 'github'), s.root)), { recursive: true, force: true })
    write(s.root, 'b.txt', 'b\n')
    const plan = await ready(s)
    await s.saver.save(s.target, plan.planId)
    expect(remote(s, 'rev-parse', 'main^').trim()).toBe(first)
    expect(remoteFiles(s)).toEqual(['a.txt', 'b.txt'])
  })

  it('stops without overwriting when GitHub has changes the app did not make', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    // Someone changed main on GitHub.
    const other = join(base, `clone${n}`)
    git(base, 'clone', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), other)
    write(other, 'theirs.txt', 't\n')
    git(other, 'add', '-A')
    git(other, 'commit', '--quiet', '-m', 'theirs')
    git(other, 'push', '--quiet', 'origin', 'HEAD:main')
    const theirs = remote(s, 'rev-parse', 'main').trim()
    write(s.root, 'a.txt', 'changed\n')
    const plan = await ready(s)
    await expect(s.saver.save(s.target, plan.planId)).rejects.toThrow("has changes this app didn't make")
    expect(remote(s, 'rev-parse', 'main').trim()).toBe(theirs)
  })

  it('pushes with the signed-in gh as the only credential helper, never with force', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    const saved = await (async () => {
      const plan = await ready(s, 'my-cool-app')
      return s.saver.save(s.target, plan.planId)
    })()
    const push = s.fake.calls.find((c) => c.args.includes('push'))!
    expect(push.file).toBe(gitPath)
    const at = push.args.indexOf('credential.helper=')
    expect(at).toBeGreaterThan(0)
    expect(push.args[at + 2]).toBe("credential.helper=!'C:/Program Files/Fake GH/gh.exe' auth git-credential")
    expect(push.args.slice(-2)).toEqual([s.fake.remoteUrl('octo', 'my-cool-app'), `${saved.commit}:refs/heads/main`])
    expect(push.args.some((a) => a === '--force' || a === '-f' || a.startsWith('+') || a.startsWith('--force'))).toBe(false)
    // Every program by its absolute path; git never from the project.
    for (const c of s.fake.calls) expect(c.file === GH || c.file === gitPath).toBe(true)
  })

  it('ignores the global git config, git variables and gh tokens from the environment', async () => {
    const dir = join(base, `env${++n}`)
    const hooks = join(dir, 'hooks')
    write(hooks, 'pre-push', '#!/bin/sh\nexit 1\n')
    write(hooks, 'pre-commit', '#!/bin/sh\nexit 1\n')
    const globalConfig = join(dir, 'global.gitconfig')
    write(
      dir,
      'global.gitconfig',
      `[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = C:/nowhere/gpg.exe\n[core]\n\thooksPath = ${hooks.replace(/\\/g, '/')}\n\texcludesFile = ${join(dir, 'ignore-all').replace(/\\/g, '/')}\n[url "file:///Z:/nowhere/"]\n\tinsteadOf = file:///\n`
    )
    write(dir, 'ignore-all', '*\n')
    const baseEnv = {
      ...process.env,
      GIT_CONFIG_GLOBAL: globalConfig,
      GIT_DIR: join(dir, 'not-a-repo'),
      GIT_INDEX_FILE: join(dir, 'other-index'),
      GIT_CONFIG_COUNT: '1',
      GIT_CONFIG_KEY_0: 'commit.gpgsign',
      GIT_CONFIG_VALUE_0: 'true',
      GH_TOKEN: 'gho_leak',
      GITHUB_TOKEN: 'ghp_leak',
      GH_HOST: 'evil.example.com',
      GH_REPO: 'mallory/repo',
      GH_ENTERPRISE_TOKEN: 'x',
      GITHUB_ENTERPRISE_TOKEN: 'y'
    }
    const s = setup({ baseEnv })
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    write(s.root, 'a.txt', 'b\n')
    const plan = await ready(s)
    await s.saver.save(s.target, plan.planId)
    expect(remoteFiles(s)).toEqual(['a.txt'])
    expect(remote(s, 'show', 'main:a.txt')).toBe('b\n')
    for (const c of s.fake.calls) {
      for (const k of ['GH_TOKEN', 'GITHUB_TOKEN', 'GH_HOST', 'GH_REPO', 'GH_ENTERPRISE_TOKEN', 'GITHUB_ENTERPRISE_TOKEN', 'GIT_DIR', 'GIT_INDEX_FILE', 'GIT_CONFIG_COUNT'])
        expect(c.env[k]).toBeUndefined()
      if (c.file === gitPath) expect(c.env.GIT_CONFIG_GLOBAL).not.toBe(globalConfig)
    }
    // gh is asked about github.com only.
    for (const a of s.fake.ghCalls().filter((x) => x[0] === 'api' || x[0] === 'auth')) expect(a.slice(-2)).toEqual(['--hostname', 'github.com'])
  })

  it('holds a reservation while it works: other work and a second save are refused', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    let release!: () => void
    s.fake.hold = new Promise((r) => (release = r))
    const going = s.saver.prepare(s.target, 'my-cool-app')
    expect(s.saver.isBusy).toBe(true)
    expect(() => s.saver.assertIdle()).toThrow(SAVING_MESSAGE)
    await expect(s.saver.prepare(s.target, 'my-cool-app')).rejects.toThrow(SAVING_MESSAGE)
    await expect(s.saver.setLeftOut(s.target, 'a.txt', true)).rejects.toThrow(SAVING_MESSAGE)
    release()
    expect((await going).status).toBe('ready')
    expect(() => s.saver.assertIdle()).not.toThrow()
  })

  it('refuses a stale or unknown plan, and explains a missing gh or sign-in', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    const plan = await ready(s, 'my-cool-app')
    await expect(s.saver.save(s.target, 'made-up')).rejects.toThrow('out of date')
    // The made-up id used the plan up: the real one is gone too.
    await expect(s.saver.save(s.target, plan.planId)).rejects.toThrow('out of date')
    s.fake.signedIn = false
    await expect(s.saver.prepare(s.target, 'my-cool-app')).rejects.toThrow('gh auth login')
    const none = new GithubSaver({ dir: join(s.userData, 'github'), run: s.fake.run, find: async () => null })
    await expect(none.prepare(s.target)).rejects.toThrow('needs Git for Windows and the GitHub CLI (gh)')
  })
})

describe('Save to GitHub: secret patterns', () => {
  const hits = (text: string): string[] => scanText(text, 'f').map((h) => h.kind)
  const cases: [string, string][] = [
    ['private key', '-----BEGIN RSA PRIVATE KEY-----'],
    ['private key', '-----BEGIN OPENSSH PRIVATE KEY-----'],
    ['AWS access key', 'id = AKIAQWERTYUIOPASDFGH'],
    ['AWS access key', 'ASIAQWERTYUIOPASDFGH'],
    ['GitHub token', `ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8`],
    ['GitHub token', `gho_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8`],
    ['GitHub token', `ghs_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8`],
    ['GitHub token', `github_pat_${'11ABCDEFG0'.repeat(6)}`],
    ['OpenAI API key', `sk-${'aB3dE5fG7h'.repeat(3)}`],
    ['OpenAI API key', `sk-proj-${'aB3dE5fG7h'.repeat(3)}`],
    ['Anthropic API key', `sk-ant-api03-${'aB3dE5fG7h'.repeat(3)}`],
    ['Slack token', 'xoxb-123456789012-abcdefABCDEF'],
    ['Google API key', `AIza${'Sy3dE5fG7h'.repeat(3)}abcde`],
    ['Stripe secret key', `sk_live_${'aB3dE5fG7h'.repeat(2)}`],
    ['Stripe secret key', `rk_live_${'aB3dE5fG7h'.repeat(2)}`],
    ['Hugging Face token', `hf_${'aB3dE5fG7h'.repeat(3)}`],
    ['password or key', 'DB_PASSWORD=Zx9!qL2#vB7$wK4m'],
    ['password or key', '"api_key": "q8F2kLm9Xv3Rt7Wz"'],
    ['password or key', "secret: 'Tq7#Lp2vX9mK4wR8'"],
    // AWS's own documentation key: a recognised format is never skipped as a placeholder.
    ['AWS access key', 'AKIAIOSFODNN7EXAMPLE']
  ]
  for (const [kind, text] of cases) it(`finds ${kind}: ${text.slice(0, 24)}`, () => expect(hits(text)).toEqual([kind]))

  const clean = [
    'const items = document.querySelectorAll(".task-list-item-component-name")',
    'disk-usage-monitor-component-wrapper',
    'API_KEY=your_api_key_here',
    'password = "xxxxxxxxxxxxxxxxxxxx"',
    'token: process.env.GITHUB_TOKEN_VALUE_FROM_ENV',
    'apiKey = ${API_KEY_FROM_THE_ENVIRONMENT}',
    'secret = os.environ["MY_SECRET_VALUE_HERE"]',
    `ghp_${'x'.repeat(36)}`,
    `sk-${'x'.repeat(30)}`,
    'token = getToken(currentUser, scopeList)',
    'password = "changeme-changeme-changeme"',
    'const tokenizer = new Tokenizer(options)',
    '-----BEGIN PUBLIC KEY-----'
  ]
  for (const text of clean) it(`does not flag: ${text.slice(0, 40)}`, () => expect(hits(text)).toEqual([]))

  it('reads whole lines, however long', () => {
    expect(hits(`${'x'.repeat(10_000)} AKIAQWERTYUIOPASDFGH`)).toEqual(['AWS access key'])
  })

  it('masks to the first 4 characters and gives the line', () => {
    expect(scanText(`a\nb\nkey = "sk-${'aB3dE5fG7h'.repeat(3)}"`, 'x.js')).toEqual([{ file: 'x.js', line: 3, kind: 'OpenAI API key', masked: 'sk-a…', column: 7 }])
  })

  it('reads UTF-16 with a BOM (a key in it is found) and skips binaries', async () => {
    const text = Buffer.from(`héllo\nconst k = "ghp_${'aB3dE6gH9jK2mN5pQ8sT1vW4xY7zA0cD3fG6'}"\n`, 'utf16le')
    const le = Buffer.concat([Buffer.from([0xff, 0xfe]), text])
    const be = Buffer.concat([Buffer.from([0xfe, 0xff]), Buffer.from(text).swap16()])
    expect(textEncoding(le)).toEqual({ enc: 'utf16le', skip: 2 })
    expect(textEncoding(be)).toEqual({ enc: 'utf16be', skip: 2 })
    for (const b of [le, be]) expect((await scanBlob(b, 'a.txt')).hits).toMatchObject([{ line: 2, masked: 'ghp_…' }])
    expect(textEncoding(Buffer.from([0xef, 0xbb, 0xbf, 0x61]))).toEqual({ enc: 'utf8', skip: 3 })
    expect(textEncoding(Buffer.from([0x89, 0x50, 0x00, 0x01]))).toBeNull()
  })

  it('matches the fixed list per path segment, case-insensitively, like git', () => {
    expect(fixedExcludeOf('.ENV')).toBe('.env')
    expect(fixedExcludeOf('config/.env.local')).toBe('.env.*')
    expect(fixedExcludeOf('keys/ID_RSA')).toBe('id_rsa*')
    expect(fixedExcludeOf('a/node_modules/x/y.js')).toBe('node_modules/')
    expect(fixedExcludeOf('.github/workflows/ci.yml')).toBe('.github/workflows/')
    expect(fixedExcludeOf('sub/.github/workflows/ci.yml')).toBeNull()
    expect(fixedExcludeOf('.github/dependabot.yml')).toBeNull()
    expect(fixedExcludeOf('src/environment.ts')).toBeNull()
    expect(fixedExcludeOf('node_modules')).toBeNull()
    expect(fixedExcludeOf('infra/prod.tfstate.backup')).toBe('*.tfstate.*')
  })
})

describe('Save to GitHub: names, messages, environments, phone', () => {
  it('cleans a folder name to GitHub rules', () => {
    expect(cleanRepoName('My Cool App')).toBe('My-Cool-App')
    expect(cleanRepoName('  --Café über!!.git')).toBe('Cafe-uber')
    expect(cleanRepoName('???')).toBe('my-project')
  })

  it('lists the tasks since the last save, not undone ones', () => {
    const tasks = [task('Old', 1), task('New one', 100), { ...task('Undone', 101), undone: true }]
    expect(commitMessage(tasks, 50)).toEqual({ message: 'Saved from RulZ Coding Agent\n\n- New one\n', omitted: 0 })
    expect(commitMessage([], undefined)).toEqual({ message: 'Saved from RulZ Coding Agent\n', omitted: 0 })
    // "Just ask" and "Plan first" changed nothing: the owner's questions stay out of the commit message.
    const asked = tasks.map((t) => ({ ...t, request: { text: t.title, readOnly: 'ask' as const } }))
    expect(commitMessage(asked, 50)).toEqual({ message: 'Saved from RulZ Coding Agent\n', omitted: 0 })
  })

  it("builds the programs' environments without tokens or git variables", () => {
    const env = { PATH: 'C:\\bin', SystemRoot: 'C:\\Windows', GH_TOKEN: 't', GITHUB_TOKEN: 't', GIT_DIR: 'x', GIT_ASKPASS: 'a', SSH_ASKPASS: 'a', GIT_SSH_COMMAND: 's', HTTPS_PROXY: 'http://p' }
    const gh = ghEnv(env)
    expect(gh).toMatchObject({ PATH: 'C:\\bin', SystemRoot: 'C:\\Windows', HTTPS_PROXY: 'http://p', GH_PROMPT_DISABLED: '1' })
    for (const k of ['GH_TOKEN', 'GITHUB_TOKEN', 'GIT_DIR', 'GIT_ASKPASS', 'SSH_ASKPASS', 'GIT_SSH_COMMAND']) expect(gh[k]).toBeUndefined()
    const g = gitEnv('C:\\app\\empty', env)
    expect(g).toMatchObject({ GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: 'C:\\app\\empty', GIT_TERMINAL_PROMPT: '0' })
    expect(g.GH_TOKEN).toBeUndefined()
    expect(credentialHelper('C:\\Program Files\\GitHub CLI\\gh.exe')).toBe("!'C:/Program Files/GitHub CLI/gh.exe' auth git-credential")
    expect(() => credentialHelper("C:\\it's\\gh.exe")).toThrow()
  })

  it('refuses every Save to GitHub channel from the phone', () => {
    for (const c of ['github:status', 'github:prepare', 'github:save', 'github:leaveOut', 'github:anythingNew']) expect(isComputerOnly(c)).toBe(true)
  })
})

describe.runIf(!!gitPath)('Save to GitHub: review fixes', { timeout: 120_000 }, () => {
  it('item 1: checks every file, binaries by the text in them; an unknown binary blocks; the plan counts what was checked', async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    const png = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]), Buffer.from('IHDR')])
    write(s.root, 'logo.png', png)
    write(s.root, 'blob.dat', Buffer.from([0, 1, 2, 3, 0, 0, 9, 8]))
    write(s.root, 'shot.png', Buffer.concat([png, Buffer.from('tEXt key=ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8\0')]))
    write(s.root, 'font.woff', Buffer.concat([Buffer.from('wOFF'), Buffer.from([0, 0, 0, 0]), Buffer.from('AKIAQWERTYUIOPASDFGH', 'utf16le'), Buffer.from([0, 0])]))
    const blocked = await s.saver.prepare(s.target, 'my-cool-app')
    expect(blocked.status).toBe('blocked')
    if (blocked.status !== 'blocked') return
    expect(blocked.problems).toEqual(
      expect.arrayContaining([
        { file: 'shot.png', what: 'GitHub token (inside a binary file)', masked: 'ghp_…' },
        { file: 'font.woff', what: 'AWS access key (inside a binary file)', masked: 'AKIA…' },
        { file: 'blob.dat', what: expect.stringContaining("can't read") }
      ])
    )
    await s.saver.setLeftOut(s.target, 'blob.dat', true)
    await s.saver.setLeftOut(s.target, 'shot.png', true)
    await s.saver.setLeftOut(s.target, 'font.woff', true)
    const plan = await ready(s, 'my-cool-app')
    expect(plan.checked).toBe(2)
    expect(plan.leftOut.binaries).toEqual(['logo.png'])
  })

  it('item 1: a text file over 8 MB is read to its end, across chunk edges', async () => {
    const token = 'ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8'
    // The token straddles the 4 MB chunk edge, in a line with no line end for a long way.
    const before = 'a'.repeat(4 * 1024 * 1024 - 12)
    const text = `line\n${before} ${token}\n${`${'b'.repeat(99)}\n`.repeat(60_000)}last ${token.replace('ghp', 'gho')}\n`
    const r = await scanBlob(Buffer.from(text), 'big.txt')
    expect(r.binary).toBeNull()
    expect(r.hits.map((h) => [h.line, h.masked])).toEqual([
      [2, 'ghp_…'],
      [60_003, 'gho_…']
    ])
    // UTF-16 without a BOM is text too.
    expect((await scanBlob(Buffer.from(`id=${token}\r\n`.repeat(3), 'utf16le'), 'w.txt')).hits).toHaveLength(3)
    expect(knownBinaryKind(Buffer.from('%PDF-1.7'))).toBe('PDF')
  })

  it('item 2: a link (junction) inside the project is refused before staging, and can be left out', async () => {
    const s = setup()
    write(s.root, 'app.js', 'x\n')
    write(s.root, 'real/inner.txt', 'i\n')
    symlinkSync(join(s.root, 'real'), join(s.root, 'alias'), 'junction')
    const plan = await s.saver.prepare(s.target, 'my-cool-app')
    expect(plan).toMatchObject({ status: 'blocked', problems: [{ file: 'alias', what: expect.stringContaining('link') }] })
    // An ignored link is not asked about.
    write(s.root, '.gitignore', 'alias/\n')
    expect((await s.saver.prepare(s.target, 'my-cool-app')).status).toBe('ready')
    write(s.root, '.gitignore', '')
    await s.saver.setLeftOut(s.target, 'alias', true)
    const ok = await ready(s, 'my-cool-app')
    await s.saver.save(s.target, ok.planId)
    expect(remoteFiles(s)).toEqual(['.gitignore', 'app.js', 'real/inner.txt'])
  })

  it('item 2: a link that appears, or a file that changes, while git reads the project is caught after write-tree', async () => {
    for (const how of ['link', 'change'] as const) {
      const s = setup()
      write(s.root, 'app.js', 'x\n')
      write(s.root, 'docs/a.txt', 'a\n')
      const outside = join(base, `out${n}`)
      write(outside, 'x.txt', 'x\n')
      const run = s.fake.run
      s.fake.run = async (file, args, opts) => {
        if (args.includes('write-tree')) {
          if (how === 'link') symlinkSync(outside, join(s.root, 'swapped'), 'junction')
          else write(s.root, 'docs/a.txt', 'changed\n')
        }
        return run(file, args, opts)
      }
      const saver = new GithubSaver({ dir: join(s.userData, 'github'), run: (f, a, o) => s.fake.run(f, a, o), find: async (x) => (x === 'git' ? gitPath : GH), remoteUrl: s.fake.remoteUrl })
      const plan = await saver.prepare(s.target, 'my-cool-app')
      expect(plan).toMatchObject({
        status: 'blocked',
        problems: [how === 'link' ? { file: 'swapped', what: expect.stringContaining('appeared') } : { file: 'docs/a.txt', what: expect.stringContaining('changed') }]
      })
    }
  })

  it('item 5: refuses a folder with too many files', async () => {
    const s = setup({ maxFiles: 3 })
    for (const f of ['a', 'b', 'c', 'd']) write(s.root, `${f}.txt`, f)
    await expect(s.saver.prepare(s.target, 'my-cool-app')).rejects.toThrow('This folder has 4 files. Save to GitHub is for one project folder.')
  })

  it('item 6: the leave-out list refuses past its limit and never forgets entries', async () => {
    const s = setup()
    s.data.githubLeftOut = Array.from({ length: MAX_LEFT_OUT }, (_v, i) => `f${i}.txt`)
    await expect(s.saver.setLeftOut(s.target, 'one-more.txt', true)).rejects.toThrow(`At most ${MAX_LEFT_OUT}`)
    expect(s.data.githubLeftOut).toHaveLength(MAX_LEFT_OUT)
    expect(s.data.githubLeftOut[0]).toBe('f0.txt')
    // Putting one back still works.
    await s.saver.setLeftOut(s.target, 'f0.txt', false)
    expect(s.data.githubLeftOut).toHaveLength(MAX_LEFT_OUT - 1)
  })

  it('item 8: refuses git older than 2.32, and points git (not gh) at an empty home', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    const run = s.fake.run
    s.fake.run = async (file, args, opts) => (args[0] === '--version' ? { code: 0, stdout: 'git version 2.31.1.windows.1\n', stderr: '' } : run(file, args, opts))
    const old = new GithubSaver({ dir: join(s.userData, 'github'), run: (f, a, o) => s.fake.run(f, a, o), find: async (x) => (x === 'git' ? gitPath : GH), remoteUrl: s.fake.remoteUrl })
    await expect(old.prepare(s.target, 'my-cool-app')).rejects.toThrow('Save to GitHub needs Git 2.32 or newer')
    s.fake.run = run
    await firstSave(s)
    const empty = join(s.userData, 'github', 'empty-home')
    for (const c of s.fake.calls) {
      if (c.file === gitPath) {
        expect([c.env.HOME, c.env.USERPROFILE, c.env.XDG_CONFIG_HOME]).toEqual([empty, empty, empty])
        expect(c.env.GH_CONFIG_DIR).toBe(ghConfigDir(process.env))
      } else expect(c.env.HOME ?? c.env.USERPROFILE).not.toBe(empty)
    }
  })

  it('item 11: damaged repository details are not used: the owner names a repository again', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    s.data.github = { owner: 'octo', name: 'app', id: 7, fullName: 'octo/app', url: 'javascript:alert(1)' }
    expect(s.saver.status(s.target).repo).toBeNull()
    const plan = await s.saver.prepare(s.target)
    expect(plan).toMatchObject({ status: 'name', why: expect.stringContaining('damaged') })
    expect(s.data.github).toBeUndefined()
  })

  it('item 12 (strict since round 2): after an interrupted push, a GitHub main that moved past it is not adopted', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    await firstSave(s)
    const dir = (await appGitDir(join(s.userData, 'github'), s.root))
    const other = join(base, `clone${n}`)
    git(base, 'clone', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), other)
    write(other, 'a.txt', 'pushed\n')
    git(other, 'commit', '--quiet', '-am', 'Saved from RulZ Coding Agent')
    git(other, 'push', '--quiet', 'origin', 'HEAD:main')
    const pushed = remote(s, 'rev-parse', 'main').trim()
    git(base, '--git-dir', dir, 'fetch', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), 'main')
    git(base, '--git-dir', dir, 'update-ref', 'refs/rulz/pushing', pushed)
    write(other, 'b.txt', 'b\n')
    git(other, 'add', '-A')
    git(other, 'commit', '--quiet', '-m', 'later')
    git(other, 'push', '--quiet', 'origin', 'HEAD:main')
    await expect(s.saver.prepare(s.target)).rejects.toThrow(REMOTE_CHANGED)
    expect(git(base, '--git-dir', dir, 'rev-parse', 'refs/rulz/pushing').trim()).toBe(pushed)
  })
})

describe('Save to GitHub: review fixes, pure parts', () => {
  it('item 3: a recognised key is caught even with "xxxx" or "example" in it', () => {
    expect(scanText('ghp_a1B2xxxx3D4e5F6g7H8i9J0k1L2m3N4o5P6q', 'f').map((h) => h.kind)).toEqual(['GitHub token'])
    expect(scanText(`sk-ant-api03-example${'aB3dE5fG7h'.repeat(2)}`, 'f').map((h) => h.kind)).toEqual(['Anthropic API key'])
    // The generic rule still skips placeholders.
    expect(scanText('password = "example-password-1234"', 'f')).toEqual([])
  })

  it('item 4: the new patterns', () => {
    const kinds = (t: string): string[] => scanText(t, 'f').map((h) => h.kind)
    expect(kinds('-----BEGIN PGP PRIVATE KEY BLOCK-----')).toEqual(['private key'])
    expect(kinds('-----BEGIN PKCS8 PRIVATE KEY-----')).toEqual(['private key'])
    expect(kinds('url = "postgres://admin:S3cretPass@db.local/app"')).toEqual(['password in a web address'])
    expect(kinds('https://user:@host/x and https://user:password@host and https://u:${DB_PASS}@h')).toEqual([])
    expect(kinds(`t = eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U`)).toEqual(['JSON web token'])
    expect(kinds(`npm_${'aB3dE5fG7h'.repeat(3)}aB3dE5`)).toEqual(['npm token'])
    expect(kinds(`SG.${'aB3dE5fG7h_'.repeat(2)}.${'aB3dE5fG7h-'.repeat(3)}aB3dE5fG7h`)).toEqual(['SendGrid API key'])
    expect(kinds(`SK${'0123456789abcdef'.repeat(2)}`)).toEqual(['Twilio API key'])
    expect(kinds(`DefaultEndpointsProtocol=https;AccountName=x;AccountKey=${'aB3dE5fG7h+/'.repeat(4)}==`)).toEqual(['Azure storage key'])
    expect(kinds(`{"private_key_id": "0123456789abcdef0123", "client_email": "x"}`)).toEqual([])
    expect(kinds(`{"private_key_id": "0123456789abcdef0123", "private_key": "x"}`)).toEqual(['Google service account key'])
    // A value with brackets or a leading $ is still a value; only an exact reference is skipped.
    expect(kinds('password = "$9fK2(mQ7)vL4xR8w"')).toEqual(['password or key'])
    expect(kinds('password = $DATABASE_PASSWORD_VALUE')).toEqual([])
  })

  it('items 4 and 10: the fixed list grew, and trailing dots and spaces do not get around it or the leave-out list', () => {
    for (const p of ['prod.env', '.envrc', 'infra/main.tfvars', '.yarnrc.yml', '.git-credentials', '.aws/credentials', 'home/.ssh/config', '.gnupg/x', 'credentials', 'credentials.json', 'AuthKey.p8', 'vault.kdbx', '.dev.vars', 'service-account-prod.json', 'data.sqlite', 'data.sqlite3', 'app.db'])
      expect(fixedExcludeOf(p), p).not.toBeNull()
    expect(fixedExcludeOf('.env.')).toBe('.env')
    expect(fixedExcludeOf('.env ')).toBe('.env')
    expect(fixedExcludeOf('node_modules./x.js')).toBe('node_modules/')
    expect(leftOutBy('notes.txt. ', ['notes.txt'])).toBe('notes.txt')
    expect(leftOutBy('drafts /a.txt', ['drafts'])).toBe('drafts')
  })

  it('item 5: refuses a drive, the home folder, a folder holding the app data, and system folders', () => {
    const where = { home: 'C:\\Users\\me', userData: 'C:\\Users\\me\\AppData\\Roaming\\RulZ Coding Agent', systemDirs: ['C:\\Windows', 'C:\\Program Files'] }
    expect(rootProblem('C:\\', where)).toContain('whole drive')
    expect(rootProblem('C:\\Users\\me', where)).toContain('user folder')
    expect(rootProblem('C:\\Users\\me\\AppData', where)).toContain("app's own data")
    expect(rootProblem('C:\\Program Files\\Thing', where)).toContain('inside C:\\Program Files')
    expect(rootProblem('C:\\Users\\me\\code\\app', where)).toBeNull()
  })

  it('item 8: git version and environment', () => {
    expect(gitVersionOk('git version 2.32.0')).toBe(true)
    expect(gitVersionOk('git version 2.52.0.windows.1')).toBe(true)
    expect(gitVersionOk('git version 2.31.9')).toBe(false)
    expect(gitVersionOk('nonsense')).toBe(false)
    const env = gitEnv('C:\\e', { PATH: 'p', USERPROFILE: 'C:\\Users\\me', HOME: 'C:\\Users\\me', APPDATA: 'C:\\Users\\me\\AppData\\Roaming' }, 'C:\\empty')
    expect(env).toMatchObject({ HOME: 'C:\\empty', USERPROFILE: 'C:\\empty', XDG_CONFIG_HOME: 'C:\\empty' })
    if (process.platform === 'win32') expect(env.GH_CONFIG_DIR).toBe(join('C:\\Users\\me\\AppData\\Roaming', 'GitHub CLI'))
    expect(gitEnv('C:\\e', { GH_CONFIG_DIR: 'D:\\gh' }, 'C:\\empty').GH_CONFIG_DIR).toBe('D:\\gh')
    // gh's own environment keeps the real home.
    expect(ghEnv({ USERPROFILE: 'C:\\Users\\me' }).USERPROFILE).toBe('C:\\Users\\me')
  })

  it('item 11: validates stored repository details', () => {
    const good = { owner: 'octo', name: 'app', id: 7, fullName: 'octo/app', url: 'https://github.com/octo/app' }
    expect(validRepo(good)).toEqual(good)
    for (const bad of [
      { ...good, url: 'https://evil.example/octo/app' },
      { ...good, fullName: 'mallory/app' },
      { ...good, id: 0 },
      { ...good, id: 1.5 },
      { ...good, owner: '-octo', fullName: '-octo/app', url: 'https://github.com/-octo/app' },
      { ...good, name: '..', fullName: 'octo/..', url: 'https://github.com/octo/..' },
      null,
      'x'
    ])
      expect(validRepo(bad)).toBeNull()
  })

  it('item 7: a timeout kills the whole tree and settles even when a grandchild holds the output open', async () => {
    const dir = mkdtempSync(join(base, 'runner-'))
    const grand = join(dir, 'grand.js')
    const pids = join(dir, 'pids.txt')
    writeFileSync(grand, `require('fs').appendFileSync(${JSON.stringify(pids)}, process.pid + '\\n')\nsetInterval(() => {}, 1000)\n`)
    const child = join(dir, 'child.js')
    // The grandchild inherits stdout and stderr, then the child hangs.
    writeFileSync(child, `require('child_process').spawn(process.execPath, [${JSON.stringify(grand)}], { stdio: 'inherit' })\nsetInterval(() => {}, 1000)\n`)
    const runner = new ProcessRunner()
    const started = Date.now()
    const r = await runner.run(process.execPath, [child], { cwd: dir, env: process.env, timeoutMs: 1500 })
    expect(r.timedOut).toBe(true)
    expect(r.code).toBeNull()
    expect(Date.now() - started).toBeLessThan(15_000)
    const alive = (pid: number): boolean => {
      try {
        process.kill(pid, 0)
        return true
      } catch {
        return false
      }
    }
    const first = Number(readFileSync(pids, 'utf8').trim())
    // The grandchild went with it.
    expect(alive(first)).toBe(false)
    // A program that exits while its grandchild keeps the pipe open settles a short grace after it exits.
    writeFileSync(child, `require('child_process').spawn(process.execPath, [${JSON.stringify(grand)}], { stdio: 'inherit' }).unref()\nprocess.stdout.write('done')\n`)
    const t0 = Date.now()
    const quick = await runner.run(process.execPath, [child], { cwd: dir, env: process.env, timeoutMs: 60_000 })
    try {
      expect(quick.code).toBe(0)
      expect(quick.stdout).toBe('done')
      expect(Date.now() - t0).toBeLessThan(10_000)
    } finally {
      for (const pid of readFileSync(pids, 'utf8').trim().split('\n').map(Number)) if (alive(pid)) process.kill(pid)
      await runner.dispose()
    }
  })
})

describe.runIf(!!gitPath)('Save to GitHub: second review round', { timeout: 120_000 }, () => {
  it('r2 item 1: a new repository starts its own history (nothing from the earlier repository is its parent)', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    write(s.root, 'secret-notes.txt', 'old notes\n')
    await firstSave(s)
    await s.saver.setLeftOut(s.target, 'secret-notes.txt', true)
    // The details are damaged: the owner is asked for a name, and the next save goes to a new repository.
    s.data.github = { ...s.data.github!, url: 'https://evil.example/' }
    expect((await s.saver.prepare(s.target)).status).toBe('name')
    const plan = await ready(s, 'fresh-start')
    expect(plan.repo).toEqual({ fullName: 'octo/fresh-start', isNew: true })
    await s.saver.save(s.target, plan.planId)
    const b = (...args: string[]): string => git(s.fake.remotePath('octo', 'fresh-start'), ...args)
    expect(b('rev-list', '--count', 'main').trim()).toBe('1')
    expect(b('log', '--all', '--format=%H', '--', 'secret-notes.txt').trim()).toBe('')
    expect(b('ls-tree', '-r', '--name-only', 'main').trim()).toBe('a.txt')
  })

  it('r2 item 3: the link walk fails closed past its folder limit', async () => {
    const s = setup({ maxFolders: 2 })
    for (const d of ['a', 'b', 'c']) write(s.root, `${d}/x.txt`, d)
    await expect(s.saver.prepare(s.target, 'my-cool-app')).rejects.toThrow('more than 2 folders')
  })

  it('r2 item 4: a project opened through a junction is refused, and its real path is what is checked', async () => {
    const s = setup()
    write(s.root, 'a.txt', 'a\n')
    const home = join(base, `home${n}`)
    write(home, 'app/a.txt', 'a\n')
    const make = (root: string): Setup['target'] => ({ root, data: { tasks: [] }, persist: async () => undefined })
    const saver = new GithubSaver({ dir: join(s.userData, 'github'), run: s.fake.run, find: async (x) => (x === 'git' ? gitPath : GH), remoteUrl: s.fake.remoteUrl, home })
    // The opened folder is itself a junction.
    const link = join(base, `link${n}`)
    symlinkSync(join(home, 'app'), link, 'junction')
    await expect(saver.prepare(make(link), 'x')).rejects.toThrow('Open the real folder, not a link to it')
    // A junction above it: the real path is the home folder itself.
    const above = join(base, `above${n}`)
    symlinkSync(join(home, '..'), above, 'junction')
    await expect(saver.prepare(make(join(above, `home${n}`)), 'x')).rejects.toThrow('not your whole user folder')
  })

  it('r2 items 5, 6 and 10: recovery adopts only an exact match, writes it to the stored data, and otherwise keeps refusing', async () => {
    // GitHub's main IS the commit that was being sent: taken as the last save, in the data that is saved.
    {
      const s = setup()
      let savedJson = ''
      s.target.persist = async () => {
        savedJson = JSON.stringify(s.data)
      }
      write(s.root, 'a.txt', 'a\n')
      await firstSave(s)
      const dir = (await appGitDir(join(s.userData, 'github'), s.root))
      const other = join(base, `clone${n}`)
      git(base, 'clone', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), other)
      write(other, 'a.txt', 'pushed\n')
      git(other, 'commit', '--quiet', '-am', 'Saved from RulZ Coding Agent')
      git(other, 'push', '--quiet', 'origin', 'HEAD:main')
      const pushed = remote(s, 'rev-parse', 'main').trim()
      git(base, '--git-dir', dir, 'fetch', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), 'main')
      git(base, '--git-dir', dir, 'update-ref', 'refs/rulz/pushing', pushed)
      // The project is what was being sent.
      write(s.root, 'a.txt', 'pushed\n')
      expect((await s.saver.prepare(s.target)).status).toBe('nothing')
      expect((JSON.parse(savedJson) as { github: GithubRepoInfo }).github.lastCommit).toBe(pushed)
    }
    // GitHub's main moved past it (or anywhere else): refused, the note kept, nothing fetched or adopted, every time.
    {
      const s = setup()
      write(s.root, 'a.txt', 'a\n')
      await firstSave(s)
      const dir = (await appGitDir(join(s.userData, 'github'), s.root))
      const other = join(base, `clone${n}`)
      git(base, 'clone', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), other)
      write(other, 'a.txt', 'pushed\n')
      git(other, 'commit', '--quiet', '-am', 'Saved from RulZ Coding Agent')
      git(other, 'push', '--quiet', 'origin', 'HEAD:main')
      const pushed = remote(s, 'rev-parse', 'main').trim()
      git(base, '--git-dir', dir, 'fetch', '--quiet', s.fake.remotePath('octo', 'my-cool-app'), 'main')
      git(base, '--git-dir', dir, 'update-ref', 'refs/rulz/pushing', pushed)
      write(other, 'newer.txt', 'n\n')
      git(other, 'add', '-A')
      git(other, 'commit', '--quiet', '-m', 'later')
      git(other, 'push', '--quiet', 'origin', 'HEAD:main')
      const later = remote(s, 'rev-parse', 'main').trim()
      const localBefore = git(base, '--git-dir', dir, 'rev-parse', 'main').trim()
      write(s.root, 'a.txt', 'next\n')
      for (let i = 0; i < 2; i++) await expect(s.saver.prepare(s.target)).rejects.toThrow(REMOTE_CHANGED)
      expect(git(base, '--git-dir', dir, 'rev-parse', 'refs/rulz/pushing').trim()).toBe(pushed)
      expect(git(base, '--git-dir', dir, 'rev-parse', 'main').trim()).toBe(localBefore)
      expect(remote(s, 'rev-parse', 'main').trim()).toBe(later)
      expect(remoteFiles(s)).toContain('newer.txt')
    }
    // The push never arrived (GitHub's main is still the app's last save): the note is dropped and saving goes on.
    {
      const s = setup()
      write(s.root, 'a.txt', 'a\n')
      await firstSave(s)
      const dir = (await appGitDir(join(s.userData, 'github'), s.root))
      const tree = git(base, '--git-dir', dir, 'rev-parse', 'main^{tree}').trim()
      const lost = git(base, '--git-dir', dir, 'commit-tree', tree, '-p', 'main', '-m', 'never arrived').trim()
      git(base, '--git-dir', dir, 'update-ref', 'refs/rulz/pushing', lost)
      write(s.root, 'a.txt', 'b\n')
      const plan = await ready(s)
      await s.saver.save(s.target, plan.planId)
      expect(remote(s, 'show', 'main:a.txt')).toBe('b\n')
      expect(git(base, '--git-dir', dir, 'for-each-ref', 'refs/rulz/pushing').trim()).toBe('')
    }
  })

  it('r2 item 9: an entry can be put back at the limit, making room', async () => {
    const s = setup()
    s.data.githubLeftOut = Array.from({ length: MAX_LEFT_OUT }, (_v, i) => `f${i}.txt`)
    await expect(s.saver.setLeftOut(s.target, 'new.txt', true)).rejects.toThrow(`At most ${MAX_LEFT_OUT}`)
    const st = await s.saver.setLeftOut(s.target, 'f7.txt', false)
    expect(st.leftOut).toHaveLength(MAX_LEFT_OUT - 1)
    expect(st.leftOut).not.toContain('f7.txt')
    expect((await s.saver.setLeftOut(s.target, 'new.txt', true)).leftOut).toContain('new.txt')
  })
})

describe('Save to GitHub: second review round, pure parts', () => {
  it('r2 item 2: text only when valid throughout; every file has its readable runs checked', async () => {
    const key = 'ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8'
    // An ASCII header, then UTF-16LE text holding a key: not text, and the key is still found.
    const mixed = Buffer.concat([Buffer.from('HEADER v1 plain ascii here\n'), Buffer.from(`token ${key}`, 'utf16le')])
    const r = await scanBlob(mixed, 'mixed.dat')
    expect(r.binary).toBe('unknown')
    expect(r.hits.map((h) => h.kind)).toEqual(['GitHub token'])
    // A zero byte after the first 8000 bytes: binary, and its key is found.
    const late = Buffer.concat([Buffer.from('x'.repeat(9000)), Buffer.from([0]), Buffer.from(` ${key} `)])
    expect(textEncoding(late)).toBeNull()
    expect((await scanBlob(late, 'late.bin')).hits.map((h) => h.kind)).toEqual(['GitHub token'])
    // Broken UTF-8: binary.
    expect(textEncoding(Buffer.from([0x61, 0x62, 0xc3, 0x28, 0x63]))).toBeNull()
    // UTF-16 without a BOM must hold its zero-byte pattern across the whole file.
    const u16 = Buffer.from('hello world, plain text\n'.repeat(500), 'utf16le')
    expect(textEncoding(u16)?.enc).toBe('utf16le')
    const broken = Buffer.from(u16)
    broken[broken.length - 2] = 0
    expect(textEncoding(broken)).toBeNull()
    // A key in a text file is named once, with its line.
    expect((await scanBlob(Buffer.from(`a\nk = ${key}\n`), 't.txt')).hits).toEqual([{ file: 't.txt', line: 2, kind: 'GitHub token', masked: 'ghp_…', column: 4 }])
  })

  it('r2 item 7: a password in a web address is found however plain, also inside binary files', async () => {
    const kinds = (t: string): string[] => scanText(t, 'f').map((h) => h.kind)
    expect(kinds('db = "https://user:a7Q@host/x"')).toEqual(['password in a web address'])
    expect(kinds('mysql://root:example@localhost')).toEqual(['password in a web address'])
    for (const t of ['https://u:password@h', 'https://u:***@h', 'https://u:xxx@h', 'https://u:${PASS}@h', 'https://u:$PASS@h', 'https://u:@h'])
      expect(kinds(t), t).toEqual([])
    const bin = Buffer.concat([Buffer.from([0, 1, 2, 0]), Buffer.from('conn=ftp://me:a7Q9@files.local/\0')])
    expect((await scanBlob(bin, 'x.bin')).hits.map((h) => h.kind)).toEqual(['password in a web address'])
  })

  it('r2 item 8: a 5 MB one-line file of keys is checked quickly, lists 50 and says there are more; the check has a time limit', async () => {
    const one = 'ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8 '
    const big = Buffer.from(one.repeat(Math.ceil((5 * 1024 * 1024) / one.length)))
    const started = Date.now()
    // Different keys, so none are repeats of each other.
    let k = 0
    const varied = Buffer.from(big.toString('latin1').replace(/q7R8/g, () => (k++ % 10000).toString().padStart(4, '0')), 'latin1')
    const r = await scanBlob(varied, 'keys.txt')
    expect(Date.now() - started).toBeLessThan(5000)
    expect(r.hits).toHaveLength(MAX_HITS_PER_FILE)
    expect(r.more).toBe(true)
    // Lots of things that look like keys and are not: still quick.
    const t0 = Date.now()
    await scanBlob(Buffer.from(`ghp_${'x'.repeat(36)} `.repeat(120_000)), 'stand-ins.txt')
    expect(Date.now() - t0).toBeLessThan(5000)
    await expect(scanBlob(big, 'keys.txt', Date.now() - 1)).rejects.toThrow(SCAN_TOO_LONG)
  })
})
