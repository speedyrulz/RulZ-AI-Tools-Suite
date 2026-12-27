// "Save to GitHub": backs the open project up to a PRIVATE repository under the owner's GitHub login, using the GitHub
// CLI they are signed in to. The app does every step; the model is never involved.
//
// - Its own bare git dir (userData/github/<projectKey>.git) with the project as work tree: the owner's own .git is
//   never read or written, and nothing here writes into the project (no checkout, reset, merge or stash).
// - Two steps: prepare() stages, checks and scans and pins the tree it checked; save() commits exactly that tree and
//   pushes that commit, so nothing can change between the check and the push.
// - It never makes a repository public, never pushes into one it didn't create, and never forces a push.
import { randomUUID } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join, parse, resolve, sep } from 'node:path'
import { isReadOnlyTask } from '@shared/history'
import type { GithubPlan, GithubProblem, GithubRepoInfo, GithubSaved, GithubStatus, TaskRecord } from '@shared/types'
import { projectKey } from '../project/store'
import { excludeLine, FIXED_EXCLUDES, fixedExcludeOf, leftOutMatcher, MAX_HITS_PER_FILE, scanBlob, scanText } from './secrets'
import { credentialHelper, findPrograms, ghEnv, gitEnv, gitVersionOk, OLD_GIT, type Programs, type RunResult, type Runner } from './tools'

/** The project as the save sees it: its folder, its saved data (read and written), and how to save that data. */
export interface SaveTarget {
  root: string
  data: { github?: GithubRepoInfo; githubLeftOut?: string[]; tasks: TaskRecord[] }
  persist: () => Promise<void>
}

export interface GithubSaverDeps {
  /** The app's folder for this feature (userData/github). */
  dir: string
  run: Runner
  /** Finds a program on the computer's PATH, never inside the project (default: syntaxCheck's findProgram). */
  find?: (name: string, root: string) => Promise<string | null>
  /** Where a repository is pushed to and fetched from (tests use a local bare repository). */
  remoteUrl?: (owner: string, name: string) => string
  /** The environment the programs' own is built from (tests pass a fake one). */
  baseEnv?: NodeJS.ProcessEnv
  maxFileBytes?: number
  /** More files than this: not one project folder (default 20,000). */
  maxFiles?: number
  /** Where the app keeps its data (default: the folder above `dir`), the owner's home folder, and system folders: never saved. */
  userData?: string
  home?: string
  systemDirs?: string[]
  /** More folders than this to look through for links: the save stops (default 100,000). */
  maxFolders?: number
  /** How long the check for passwords and keys may take in all (default 10 minutes). */
  scanBudgetMs?: number
  now?: () => number
}

export const SAVING_MESSAGE = 'Checking or saving to GitHub. Wait for it to finish.'
const MAX_FILE_BYTES = 50 * 1024 * 1024
const MAX_FILES = 20_000
const MAX_FOLDERS = 100_000
const SCAN_BUDGET_MS = 10 * 60_000
/** Content read from git at a time while checking for secrets: about twice this is in memory at once. */
const SCAN_BATCH_BYTES = 8 * 1024 * 1024
/** The project changed while the save looked at it. */
export const PROJECT_CHANGED = 'The project changed while it was being checked. Wait until nothing is changing its files, then try again.'
export const REMOTE_CHANGED =
  "GitHub has changes this app didn't make, so the save stopped (nothing was sent or overwritten). Look at the repository on GitHub: an earlier save from this app may not have finished."
/** At most this many files and folders left out by the owner. */
export const MAX_LEFT_OUT = 500
const PLAN_TTL_MS = 30 * 60_000
const LOCAL_MS = 5 * 60_000
/** Staging and reading a big project's files. */
const LONG_MS = 30 * 60_000
const GH_MS = 60_000
const NETWORK_MS = 15 * 60_000
const MAX_TITLES = 20

const LOGIN_RE = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/
const NAME_RE = /^[A-Za-z0-9._][A-Za-z0-9._-]{0,99}$/

/** A folder name made into a repository name GitHub accepts: letters, digits, `.`, `-`, `_`; at most 100. */
export function cleanRepoName(folder: string): string {
  const clean = folder
    .normalize('NFKD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/-{2,}/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '')
    .slice(0, 100)
    .replace(/\.git$/i, '')
    .replace(/[-.]+$/g, '')
  return clean || 'my-project'
}

/** Why a name can't be a repository name, or null when it can. */
export function repoNameProblem(name: string): string | null {
  if (!NAME_RE.test(name) || name === '.' || name === '..' || /\.git$/i.test(name))
    return 'A repository name can only have letters, digits, ".", "-" and "_" (at most 100), and can\'t start with "-".'
  return null
}

/**
 * The stored repository, checked before any use: GitHub's naming rules, `fullName` exactly `owner/name`, the url exactly
 * `https://github.com/owner/name`, a positive id. Anything else is no repository (the owner is asked for a name again).
 */
export function validRepo(x: unknown): GithubRepoInfo | null {
  if (!x || typeof x !== 'object') return null
  const r = x as Record<string, unknown>
  if (typeof r.owner !== 'string' || !LOGIN_RE.test(r.owner) || typeof r.name !== 'string' || repoNameProblem(r.name)) return null
  const fullName = `${r.owner}/${r.name}`
  if (r.fullName !== fullName || r.url !== `https://github.com/${fullName}`) return null
  if (typeof r.id !== 'number' || !Number.isSafeInteger(r.id) || r.id <= 0) return null
  const lastSavedAt = typeof r.lastSavedAt === 'number' && Number.isFinite(r.lastSavedAt) ? r.lastSavedAt : undefined
  const lastCommit = typeof r.lastCommit === 'string' && /^[0-9a-f]{40,64}$/.test(r.lastCommit) ? r.lastCommit : undefined
  return { owner: r.owner, name: r.name, id: r.id, fullName, url: r.url, ...(lastSavedAt !== undefined ? { lastSavedAt } : {}), ...(lastCommit ? { lastCommit } : {}) }
}

/** Why a folder can't be saved as one project: a drive, the home folder, the app's own data, or inside a system folder. */
export function rootProblem(root: string, where: { home: string; userData: string; systemDirs: string[] }): string | null {
  const norm = (p: string): string => resolve(p).replace(/[\\/]+$/, '').toLowerCase()
  const r = norm(root)
  if (norm(parse(resolve(root)).root) === r) return 'Save to GitHub is for one project folder, not a whole drive.'
  if (r === norm(where.home)) return 'Save to GitHub is for one project folder, not your whole user folder.'
  const data = norm(where.userData)
  if (data === r || data.startsWith(r + sep)) return "This folder holds the app's own data. Save to GitHub is for one project folder."
  for (const d of where.systemDirs) {
    const sys = norm(d)
    if (r === sys || r.startsWith(sys + sep)) return `Save to GitHub doesn't save folders inside ${d}.`
  }
  return null
}

/**
 * The commit message: the app's line, then the titles of the tasks since the last save. A title that looks like it holds
 * a key is left out (`omitted` counts them): titles can't be edited, so it would otherwise block every save.
 */
export function commitMessage(tasks: TaskRecord[], since: number | undefined): { message: string; omitted: number } {
  // A question or a request for a plan changed nothing, so it is not part of what is saved.
  const all = tasks
    .filter((t) => !t.undone && !isReadOnlyTask(t) && t.outcome !== 'running' && (since === undefined || (t.endedAt ?? t.startedAt) > since))
    .map((t) => t.title.replace(/\s+/g, ' ').trim().slice(0, 120))
    .filter(Boolean)
  const titles = all.filter((t) => !scanText(t, '').length)
  const shown = titles.slice(-MAX_TITLES)
  const more = titles.length - shown.length
  const message = ['Saved from RulZ Coding Agent', ...(shown.length ? ['', ...shown.map((t) => `- ${t}`), ...(more ? [`- and ${more} earlier tasks`] : [])] : [])].join('\n') + '\n'
  return { message, omitted: all.length - titles.length }
}

interface Login {
  login: string
  id: number
}

interface Plan {
  id: string
  root: string
  tree: string
  parent: string | null
  message: string
  login: Login
  repo: { owner: string; name: string; isNew: boolean }
  at: number
}

interface RepoJson {
  id?: unknown
  full_name?: unknown
  name?: unknown
  private?: unknown
  visibility?: unknown
  html_url?: unknown
  owner?: { login?: unknown }
}

const firstLine = (r: RunResult): string =>
  (String(r.stderr || r.stdout || '').split(/\r?\n/).find((l) => l.trim()) ?? (r.timedOut ? 'it took too long' : 'no answer')).trim().slice(0, 300)
const splitZ = (s: string | Buffer): string[] => String(s).split('\0').filter(Boolean)
const isNotFound = (r: RunResult): boolean => r.code !== 0 && r.code !== null && /HTTP 404|Not Found/i.test(String(r.stderr))

export class GithubSaver {
  private busy = false
  private plan: Plan | null = null
  private readonly find: NonNullable<GithubSaverDeps['find']> | undefined
  private readonly remoteUrl: (owner: string, name: string) => string
  private readonly maxFileBytes: number
  private readonly maxFiles: number
  private readonly now: () => number

  constructor(private readonly deps: GithubSaverDeps) {
    this.find = deps.find
    this.remoteUrl = deps.remoteUrl ?? ((owner, name) => `https://github.com/${owner}/${name}.git`)
    this.maxFileBytes = deps.maxFileBytes ?? MAX_FILE_BYTES
    this.maxFiles = deps.maxFiles ?? MAX_FILES
    this.now = deps.now ?? Date.now
  }

  /** True while a save is being prepared or sent. */
  get isBusy(): boolean {
    return this.busy
  }

  /** Refuses while a save is being prepared or sent (the combined assertIdle in index.ts calls it). */
  assertIdle(): void {
    if (this.busy) throw new Error(SAVING_MESSAGE)
  }

  private async reserved<T>(fn: () => Promise<T>): Promise<T> {
    this.assertIdle()
    this.busy = true
    try {
      return await fn()
    } finally {
      this.busy = false
    }
  }

  status(t: SaveTarget): GithubStatus {
    return { repo: validRepo(t.data.github), leftOut: [...(t.data.githubLeftOut ?? [])] }
  }

  /** "Leave this file out" (or put it back): kept in the project's app data, never in the project. */
  async setLeftOut(t: SaveTarget, file: unknown, leave: unknown): Promise<GithubStatus> {
    this.assertIdle()
    if (typeof file !== 'string') throw new Error('Which file?')
    const rel = file.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '')
    if (!rel || rel.length > 500 || rel.split('/').some((p) => p === '..' || p === '.' || !p) || /^[A-Za-z]:/.test(rel) || /[\0\n\r]/.test(rel))
      throw new Error('That is not a file in the project.')
    const list = (t.data.githubLeftOut ?? []).filter((p) => p.toLowerCase() !== rel.toLowerCase())
    if (leave !== false) {
      // Never forgotten silently: past the limit, the owner is told instead.
      if (list.length >= MAX_LEFT_OUT) throw new Error(`At most ${MAX_LEFT_OUT} files and folders can be left out. Leave out a whole folder instead, or put some back.`)
      list.push(rel)
    }
    t.data.githubLeftOut = list
    // A plan made before this no longer says what would be sent.
    this.plan = null
    await t.persist()
    return this.status(t)
  }

  /**
   * The project as it really is on disk: the opened folder must not itself be a link or junction, its real path (links
   * in the folders above it resolved) is checked as well as the opened one, and the real path is the work tree.
   */
  private async realTarget(t: SaveTarget): Promise<SaveTarget> {
    const opened = resolve(t.root)
    const st = await fs.lstat(opened).catch(() => null)
    if (!st || !st.isDirectory()) {
      if (st?.isSymbolicLink()) throw new Error('This project folder is a link to another folder. Open the real folder, not a link to it.')
      throw new Error("The project folder can't be found.")
    }
    const real = await fs.realpath(opened)
    const where = { home: this.deps.home ?? homedir(), userData: this.deps.userData ?? dirname(this.deps.dir), systemDirs: this.deps.systemDirs ?? systemDirs() }
    // The same folder can have two names (a short 8.3 name like RUNNER~1, links above it): the opened path is checked
    // against the folders as given, the real path against their real paths.
    const realOf = (p: string): Promise<string> => fs.realpath(resolve(p)).catch(() => resolve(p))
    const realWhere = { home: await realOf(where.home), userData: await realOf(where.userData), systemDirs: await Promise.all(where.systemDirs.map(realOf)) }
    for (const [r, w] of [
      [opened, where],
      [real, realWhere]
    ] as const) {
      const bad = rootProblem(r, w)
      if (bad) throw new Error(bad)
    }
    return { root: real, data: t.data, persist: t.persist }
  }

  // ---------- running git and gh ----------

  private get emptyConfig(): string {
    return join(this.deps.dir, 'empty-gitconfig')
  }

  private get noHooks(): string {
    return join(this.deps.dir, 'no-hooks')
  }

  /** git's home folders point here: empty, so no per-user git file is read. */
  private get emptyHome(): string {
    return join(this.deps.dir, 'empty-home')
  }

  private get gitEnvNow(): NodeJS.ProcessEnv {
    return gitEnv(this.emptyConfig, this.deps.baseEnv, this.emptyHome)
  }

  /** git and gh, and a git new enough to keep the owner's own settings out. */
  private async programs(root: string): Promise<Programs> {
    const p = await findPrograms(root, this.find)
    await fs.mkdir(this.emptyHome, { recursive: true })
    await fs.writeFile(this.emptyConfig, '', 'utf8')
    const v = await this.deps.run(p.git, ['--version'], { env: this.gitEnvNow, cwd: this.deps.dir, timeoutMs: LOCAL_MS })
    if (v.code !== 0 || !gitVersionOk(String(v.stdout))) throw new Error(OLD_GIT)
    return p
  }

  private gitDirOf(root: string): string {
    return join(this.deps.dir, `${projectKey(root)}.git`)
  }

  private async gh(p: Programs, args: string[], timeoutMs = GH_MS): Promise<RunResult> {
    await fs.mkdir(this.deps.dir, { recursive: true })
    // Not the project folder: gh would read the owner's own repository there.
    return this.deps.run(p.gh, args, { env: ghEnv(this.deps.baseEnv), cwd: this.deps.dir, timeoutMs })
  }

  private async git(
    p: Programs,
    root: string,
    args: string[],
    opts: { input?: string | Buffer; buffer?: boolean; timeoutMs?: number; login?: Login; maxBuffer?: number; workTree?: boolean } = {}
  ): Promise<RunResult> {
    const login = opts.login
    const full = [
      '--git-dir',
      this.gitDirOf(root),
      ...(opts.workTree ? ['--work-tree', root] : []),
      '-c',
      'core.autocrlf=false',
      '-c',
      'core.safecrlf=false',
      '-c',
      'core.quotepath=false',
      '-c',
      'core.longpaths=true',
      '-c',
      'core.fsmonitor=false',
      '-c',
      'core.untrackedCache=false',
      '-c',
      `core.hooksPath=${this.noHooks}`,
      // Git for Windows' own setting (in the system config, which is not read): the computer's certificate store.
      ...(process.platform === 'win32' ? ['-c', 'core.ignorecase=true', '-c', 'http.sslBackend=schannel'] : []),
      '-c',
      'commit.gpgsign=false',
      '-c',
      'tag.gpgsign=false',
      '-c',
      'gc.auto=0',
      '-c',
      'maintenance.auto=false',
      '-c',
      'filter.lfs.clean=',
      '-c',
      'filter.lfs.smudge=',
      '-c',
      'filter.lfs.process=',
      '-c',
      'filter.lfs.required=false',
      '-c',
      'init.defaultBranch=main',
      ...(login ? ['-c', `user.name=${login.login}`, '-c', `user.email=${login.id}+${login.login}@users.noreply.github.com`] : []),
      ...args
    ]
    // Only the commands that read the project's files run in it (pathspecs like '.' are read from there); the rest,
    // and everything that talks to GitHub, run in the app's folder. git itself is started by its absolute path.
    return this.deps.run(p.git, full, {
      env: this.gitEnvNow,
      cwd: opts.workTree ? root : this.deps.dir,
      timeoutMs: opts.timeoutMs ?? LOCAL_MS,
      input: opts.input,
      buffer: opts.buffer,
      maxBuffer: opts.maxBuffer
    })
  }

  private async gitOk(p: Programs, root: string, args: string[], opts: Parameters<GithubSaver['git']>[3] = {}): Promise<RunResult> {
    const r = await this.git(p, root, args, opts)
    if (r.code !== 0) throw new Error(`git ${args[0]} failed: ${firstLine(r)}`)
    return r
  }

  /** The app's git dir for a project, its fixed settings, and the lists that leave files out. */
  private async prepareGitDir(p: Programs, t: SaveTarget): Promise<void> {
    const dir = this.gitDirOf(t.root)
    await fs.mkdir(this.noHooks, { recursive: true })
    await fs.writeFile(this.emptyConfig, '', 'utf8')
    const exists = await fs.stat(join(dir, 'HEAD')).then(
      () => true,
      () => false
    )
    if (!exists) {
      const r = await this.deps.run(p.git, ['-c', 'init.defaultBranch=main', 'init', '--quiet', '--bare', dir], {
        env: this.gitEnvNow,
        cwd: this.deps.dir,
        timeoutMs: LOCAL_MS
      })
      if (r.code !== 0) throw new Error(`git init failed: ${firstLine(r)}`)
      await this.gitOk(p, t.root, ['config', 'core.bare', 'false'])
    }
    // A git that was stopped (a timeout, the app quitting) leaves its lock files, and every later save would fail on
    // them. Nothing else uses this git dir, and the reservation keeps two saves apart.
    await removeLocks(dir)
    const info = join(dir, 'info')
    await fs.mkdir(info, { recursive: true })
    const leftOut = (t.data.githubLeftOut ?? []).map(excludeLine)
    await fs.writeFile(join(info, 'exclude'), ['# Managed by RulZ Coding Agent (Save to GitHub)', ...FIXED_EXCLUDES, ...leftOut].join('\n') + '\n', 'utf8')
    await fs.writeFile(join(info, 'rulz-fixed'), FIXED_EXCLUDES.join('\n') + '\n', 'utf8')
    // Files are sent byte for byte: no line-ending changes, no LFS or other filters from the project's .gitattributes.
    await fs.writeFile(join(info, 'attributes'), '* -text -eol -filter -ident -working-tree-encoding\n', 'utf8')
  }

  // ---------- GitHub ----------

  private async login(p: Programs): Promise<Login> {
    const status = await this.gh(p, ['auth', 'status', '--hostname', 'github.com'])
    if (status.code !== 0) throw new Error('Sign in to the GitHub CLI first: run `gh auth login` once in a terminal, then try again.')
    const user = await this.gh(p, ['api', 'user', '--hostname', 'github.com'])
    if (user.code !== 0) throw new Error(`GitHub didn't say who is signed in: ${firstLine(user)}`)
    let json: { login?: unknown; id?: unknown }
    try {
      json = JSON.parse(String(user.stdout)) as { login?: unknown; id?: unknown }
    } catch {
      throw new Error("GitHub's answer about who is signed in couldn't be read.")
    }
    if (typeof json.login !== 'string' || !LOGIN_RE.test(json.login) || typeof json.id !== 'number' || !Number.isSafeInteger(json.id) || json.id <= 0)
      throw new Error("GitHub's answer about who is signed in couldn't be read.")
    return { login: json.login, id: json.id }
  }

  /** The repository as GitHub describes it; null only for a clear "not found". Any other failure throws. */
  private async repo(p: Programs, owner: string, name: string): Promise<RepoJson | null> {
    if (!LOGIN_RE.test(owner) || repoNameProblem(name)) throw new Error(`"${owner}/${name}" is not a repository name.`)
    const r = await this.gh(p, ['api', `repos/${owner}/${name}`, '--hostname', 'github.com'])
    if (isNotFound(r)) return null
    if (r.code !== 0) throw new Error(`GitHub didn't answer about ${owner}/${name}: ${firstLine(r)}. The save stopped; nothing was sent.`)
    try {
      return JSON.parse(String(r.stdout)) as RepoJson
    } catch {
      throw new Error(`GitHub's answer about ${owner}/${name} couldn't be read. The save stopped; nothing was sent.`)
    }
  }

  /**
   * Before every push: the stored repository must still be the one the app made: private, the same id, the same
   * full name (a rename or transfer, which the API follows, changes it), owned by the login signed in now.
   */
  private async verify(p: Programs, stored: GithubRepoInfo, login: Login): Promise<void> {
    const stop = (why: string): never => {
      throw new Error(`${why} The save stopped; nothing was sent.`)
    }
    if (stored.owner.toLowerCase() !== login.login.toLowerCase())
      stop(`This project is saved to ${stored.fullName}, but the GitHub CLI is signed in as ${login.login}.`)
    const r = await this.repo(p, stored.owner, stored.name)
    if (!r) return stop(`${stored.fullName} isn't on GitHub any more (or was renamed or moved).`)
    if (r.private !== true || (r.visibility !== undefined && r.visibility !== 'private')) stop(`${stored.fullName} is not private on GitHub any more.`)
    if (r.id !== stored.id) stop(`${stored.fullName} on GitHub is not the repository this app created (it was deleted and made again).`)
    if (r.full_name !== stored.fullName) stop(`${stored.fullName} was renamed or moved on GitHub (it is now ${String(r.full_name)}).`)
    const owner = r.owner?.login
    if (typeof owner !== 'string' || owner.toLowerCase() !== login.login.toLowerCase()) stop(`${stored.fullName} belongs to someone else on GitHub now.`)
  }

  private async create(p: Programs, t: SaveTarget, owner: string, name: string, login: Login): Promise<{ repo: GithubRepoInfo; warning?: string }> {
    if (owner !== login.login) throw new Error('This save is out of date. Press Save to GitHub again.')
    if (await this.repo(p, owner, name)) throw new Error(`You already have a repository named ${owner}/${name} on GitHub. Pick another name: the app only saves into a repository it made.`)
    // No --source and no --push: the repository is made empty, and the push below is the app's own.
    // github.com named in the argument: gh's default host or GH_HOST never decides where it goes.
    const made = await this.gh(p, ['repo', 'create', `github.com/${owner}/${name}`, '--private', '--disable-wiki', '--disable-issues'])
    if (made.code !== 0) throw new Error(`GitHub didn't make the repository ${owner}/${name}: ${firstLine(made)}`)
    const r = await this.repo(p, owner, name)
    if (!r || typeof r.id !== 'number' || typeof r.full_name !== 'string') throw new Error(`GitHub made ${owner}/${name} but didn't describe it. Try Save to GitHub again.`)
    if (r.private !== true) throw new Error(`GitHub made ${owner}/${name}, but not as a private repository. Nothing was sent; check it on GitHub.`)
    if (typeof r.owner?.login !== 'string' || r.owner.login.toLowerCase() !== login.login.toLowerCase())
      throw new Error(`GitHub made ${owner}/${name} under another owner. Nothing was sent; check it on GitHub.`)
    // Exactly as GitHub names it (its case), and the link built from that, never taken from the answer as it is.
    const [madeOwner, madeName] = r.full_name.split('/')
    const repo = validRepo({ owner: madeOwner, name: madeName, id: r.id, fullName: r.full_name, url: `https://github.com/${r.full_name}` })
    if (!repo) throw new Error(`GitHub made ${owner}/${name} but described it oddly (${r.full_name}). Nothing was sent; check it on GitHub.`)
    // Kept at once: from now on this is the repository the app made, and later saves push into it.
    t.data.github = repo
    await t.persist()
    // Workflows are left out anyway; this is a second fence so a push never runs anything on the owner's minutes.
    const off = await this.gh(p, ['api', '-X', 'PUT', `repos/${owner}/${name}/actions/permissions`, '-F', 'enabled=false', '--hostname', 'github.com'])
    return off.code === 0 ? { repo } : { repo, warning: `GitHub Actions couldn't be turned off for ${repo.fullName} (${firstLine(off)}). Workflow files are never sent, so nothing runs.` }
  }

  private pushConfig(p: Programs): string[] {
    return ['-c', 'credential.helper=', '-c', `credential.helper=${credentialHelper(p.gh)}`, '-c', 'credential.interactive=false', '-c', 'http.followRedirects=false']
  }

  /** The repository's `main` on GitHub (fetched into the git dir), or null when it has none yet. */
  private async fetchMain(p: Programs, root: string, repo: GithubRepoInfo): Promise<string | null> {
    const url = this.remoteUrl(repo.owner, repo.name)
    const ls = await this.git(p, root, [...this.pushConfig(p), 'ls-remote', url, 'refs/heads/main'], { timeoutMs: NETWORK_MS })
    if (ls.code !== 0) throw new Error(`Couldn't read ${repo.fullName} from GitHub: ${firstLine(ls)}`)
    if (!String(ls.stdout).trim()) return null
    const f = await this.git(p, root, [...this.pushConfig(p), 'fetch', '--quiet', '--no-tags', '--no-write-fetch-head', url, '+refs/heads/main:refs/rulz/github-main'], { timeoutMs: NETWORK_MS })
    if (f.code !== 0) throw new Error(`Couldn't read ${repo.fullName} from GitHub: ${firstLine(f)}`)
    return String((await this.gitOk(p, root, ['rev-parse', '--verify', 'refs/rulz/github-main^{commit}'])).stdout).trim()
  }

  // ---------- step 1: stage, check, scan ----------

  /**
   * Gets a save ready: signs in, checks the repository (or asks for a name the first time), stages the project and
   * checks what would be sent. Nothing is sent. `name` is the owner's choice of name for the first save.
   */
  prepare(t: SaveTarget, name?: unknown): Promise<GithubPlan> {
    return this.reserved(() => this.prepareNow(t, typeof name === 'string' ? name.trim() : undefined))
  }

  private async prepareNow(opened: SaveTarget, name: string | undefined): Promise<GithubPlan> {
    this.plan = null
    const t = await this.realTarget(opened)
    const p = await this.programs(t.root)
    const login = await this.login(p)
    // Damaged details (an edited or broken data file) are never used: the owner names a repository again.
    let damaged = false
    if (t.data.github !== undefined && !validRepo(t.data.github)) {
      delete t.data.github
      await t.persist()
      damaged = true
    }
    const stored = validRepo(t.data.github)
    let target: Plan['repo']
    if (stored) {
      await this.verify(p, stored, login)
      target = { owner: stored.owner, name: stored.name, isNew: false }
    } else {
      const proposed = cleanRepoName(basename(resolve(t.root)))
      if (damaged)
        return {
          status: 'name',
          login: login.login,
          proposed,
          why: "This project's saved GitHub details were damaged, so the app can't tell which repository it made. Choose a new name."
        }
      if (!name) return { status: 'name', login: login.login, proposed }
      const bad = repoNameProblem(name)
      if (bad) return { status: 'name', login: login.login, proposed: name, why: bad }
      if (await this.repo(p, login.login, name))
        return { status: 'name', login: login.login, proposed: name, why: `You already have a repository named ${login.login}/${name}. Pick another name: the app only saves into a repository it made.` }
      target = { owner: login.login, name, isNew: true }
    }

    // A new repository starts its own history: nothing from the app's history for an earlier repository (files that
    // were left out since, or that the old repository had) may become its parent.
    if (!stored) await fs.rm(this.gitDirOf(t.root), { recursive: true, force: true, maxRetries: 3 })
    await this.prepareGitDir(p, t)
    if (stored) await this.finishInterruptedPush(p, t, stored)
    let parent = await this.localMain(p, t.root)
    // The git dir was lost (a new PC, the app's data deleted) but the repository exists: build on what is on GitHub,
    // so the push is a fast-forward.
    if (!parent && stored) parent = await this.fetchMain(p, t.root, stored)

    const staged = await this.stage(p, t)
    const tree = String((await this.gitOk(p, t.root, ['write-tree'])).stdout).trim()
    // The project may have changed while git read it (a folder swapped for a link to somewhere else): what was staged
    // must still be exactly the project's own files.
    const recheck = staged.problems.length ? [] : await this.recheck(p, t, staged.blobs)
    const { message, omitted } = commitMessage(t.data.tasks, stored?.lastSavedAt)
    const problems = [...staged.problems, ...recheck, ...scanText(message, '').map((h) => ({ file: '', line: h.line, what: `${h.kind} in the commit message`, masked: h.masked }))]
    const { hits, binaries } = await this.scan(p, t.root, staged.blobs)
    problems.push(...hits)
    if (problems.length) {
      const secrets = problems.some((x) => x.masked)
      return {
        status: 'blocked',
        why: secrets
          ? 'Nothing was sent: these look like passwords or keys. Take them out of the files (keep them in a .env file, which is never sent), or leave the file out.'
          : "Nothing was sent: these files can't be sent as they are. Leave them out, or move them.",
        problems
      }
    }
    if (parent && stored) {
      const before = String((await this.gitOk(p, t.root, ['rev-parse', `${parent}^{tree}`])).stdout).trim()
      if (before === tree && t.data.github?.lastCommit === parent) return { status: 'nothing', repo: validRepo(t.data.github) ?? stored }
    }
    const fixed = splitZ(
      (await this.gitOk(p, t.root, ['ls-files', '-z', '--others', '--ignored', '--directory', `--exclude-from=${join(this.gitDirOf(t.root), 'info', 'rulz-fixed')}`], { workTree: true, timeoutMs: LONG_MS })).stdout
    )
    if (target.isNew && parent) throw new Error('This save is out of date. Press Save to GitHub again.')
    const plan: Plan = { id: randomUUID(), root: t.root, tree, parent, message, login, repo: target, at: this.now() }
    this.plan = plan
    return {
      status: 'ready',
      planId: plan.id,
      repo: { fullName: `${target.owner}/${target.name}`, isNew: target.isNew, ...(stored ? { url: stored.url } : {}) },
      files: staged.blobs.length,
      bytes: staged.blobs.reduce((n, b) => n + b.size, 0),
      checked: staged.blobs.length,
      leftOut: { fixed, owner: [...(t.data.githubLeftOut ?? [])].sort(), nested: staged.nested, binaries },
      message,
      omittedTitles: omitted
    }
  }

  /**
   * A save the app was closed in the middle of, or whose push failed (the commit it was sending is noted in
   * refs/rulz/pushing):
   * - GitHub's main IS that commit: it arrived, and is taken as the last save.
   * - GitHub's main is still the app's own last save: it never arrived, and the note is dropped.
   * - Anything else: GitHub has changes this app didn't make. The note is kept and every save stops until the owner
   *   has sorted it out on GitHub; nothing is fetched or adopted.
   */
  private async finishInterruptedPush(p: Programs, t: SaveTarget, repo: GithubRepoInfo): Promise<void> {
    const r = await this.git(p, t.root, ['rev-parse', '--verify', '--quiet', 'refs/rulz/pushing^{commit}'])
    const pushing = r.code === 0 ? String(r.stdout).trim() : ''
    if (!pushing) return
    const ls = await this.git(p, t.root, [...this.pushConfig(p), 'ls-remote', this.remoteUrl(repo.owner, repo.name), 'refs/heads/main'], { timeoutMs: NETWORK_MS })
    if (ls.code !== 0) throw new Error(`Couldn't read ${repo.fullName} from GitHub: ${firstLine(ls)}`)
    const remoteMain = String(ls.stdout).split(/\s/)[0] || null
    const local = await this.localMain(p, t.root)
    if (remoteMain === pushing) {
      await this.gitOk(p, t.root, ['update-ref', 'refs/heads/main', pushing])
      // Written to the project's own data (not a copy), then kept.
      if (t.data.github) {
        t.data.github.lastCommit = pushing
        t.data.github.lastSavedAt = this.now()
      }
      await t.persist()
    } else if (remoteMain !== local) {
      throw new Error(REMOTE_CHANGED)
    }
    await this.gitOk(p, t.root, ['update-ref', '-d', 'refs/rulz/pushing'])
  }

  private async localMain(p: Programs, root: string): Promise<string | null> {
    const r = await this.git(p, root, ['rev-parse', '--verify', '--quiet', 'refs/heads/main^{commit}'])
    return r.code === 0 ? String(r.stdout).trim() || null : null
  }

  /**
   * Stages the project from an empty index, honouring its .gitignore files and the app's lists, then checks every
   * staged path again: folders that are git projects of their own are taken out (and named), files the owner left out
   * are taken out, and anything on the fixed list, a link, a file outside the project or one too big is a problem.
   */
  private async stage(
    p: Programs,
    t: SaveTarget
  ): Promise<{ blobs: { path: string; sha: string; size: number }[]; nested: string[]; problems: GithubProblem[] }> {
    const root = t.root
    await this.gitOk(p, root, ['read-tree', '--empty'])
    const problems: GithubProblem[] = []
    // Links (symbolic links, junctions) are never followed: git would read whatever they point to.
    const links = await this.linksToCheck(p, t)
    for (const l of links) problems.push({ file: l, what: 'Folder links are not saved: this is a link (symbolic link or junction) to another place' })
    // What `add` would take, listed without reading any file: very big files are found by their size first, so a
    // video of several GB is never hashed into the app's folder.
    const linkSpec = links.map((l) => `:(exclude,literal)${l}`)
    const listed = splitZ(
      (await this.gitOk(p, root, ['ls-files', '-z', '--others', '--exclude-standard', '--', '.', ...linkSpec], { workTree: true, timeoutMs: LONG_MS })).stdout
    ).filter((f) => !f.endsWith('/'))
    if (listed.length > this.maxFiles)
      throw new Error(`This folder has ${listed.length.toLocaleString('en-US')} files. Save to GitHub is for one project folder.`)
    const fileSizes = await sizesOf(listed.map((f) => join(root, f)))
    const big = listed.filter((_f, i) => fileSizes[i] > this.maxFileBytes)
    // One the owner left out (a .gitignore `!` can let it back in) is simply not taken.
    const leftOut = leftOutMatcher(t.data.githubLeftOut ?? [])
    for (const f of big) if (!leftOut(f)) problems.push({ file: f, what: `over ${Math.round(this.maxFileBytes / 1024 / 1024)} MB` })
    const nested: string[] = []
    const spec = join(this.gitDirOf(root), 'info', 'rulz-add-pathspec')
    for (let tries = 0; ; tries++) {
      await fs.writeFile(spec, ['.', ...linkSpec, ...[...big, ...nested].map((n) => `:(exclude,literal)${n}`)].join('\0') + '\0', 'utf8')
      const r = await this.git(p, root, ['add', '--all', `--pathspec-from-file=${spec}`, '--pathspec-file-nul'], { workTree: true, timeoutMs: LONG_MS })
      if (r.code === 0) break
      // A folder with a .git of its own but no commit can't be staged at all: it is left out and named.
      // (The whole line: the folder's name can have an apostrophe itself.)
      const empty = /^error: '(.+)' does not have a commit checked out\r?$/m.exec(String(r.stderr))?.[1].replace(/\/+$/, '')
      // Named again although it was left out: another try would only fail the same way.
      if (!empty || nested.includes(empty) || tries > 200) throw new Error(`git couldn't read the project's files: ${firstLine(r)}`)
      nested.push(empty)
    }
    const entries = splitZ((await this.gitOk(p, root, ['ls-files', '-s', '-z'])).stdout).map((line) => {
      const tab = line.indexOf('\t')
      const [mode, sha] = line.slice(0, tab).split(' ')
      return { mode, sha, path: line.slice(tab + 1) }
    })
    const remove: string[] = []
    const kept: { path: string; sha: string }[] = []
    const realRoot = await fs.realpath(root)
    const inside = `${realRoot.toLowerCase()}${sep}`
    for (const e of entries) {
      if (e.mode === '160000') {
        nested.push(e.path)
        remove.push(e.path)
        continue
      }
      if (leftOut(e.path)) {
        remove.push(e.path)
        continue
      }
      const fixed = fixedExcludeOf(e.path)
      if (fixed) {
        problems.push({ file: e.path, what: `never sent (matches ${fixed}); your .gitignore lets it in` })
        continue
      }
      if (e.mode === '120000') {
        problems.push({ file: e.path, what: 'a link to another place: links are not sent' })
        continue
      }
      const real = await fs.realpath(join(root, e.path)).catch(() => null)
      if (!real) {
        problems.push({ file: e.path, what: "can't be read" })
        continue
      }
      if (!`${real.toLowerCase()}${sep}`.startsWith(inside)) {
        problems.push({ file: e.path, what: 'is outside the project (through a link or junction)' })
        continue
      }
      kept.push(e)
    }
    if (remove.length) await this.gitOk(p, root, ['update-index', '--force-remove', '-z', '--stdin'], { input: remove.join('\0') + '\0' })
    // Sizes of the blobs that will be sent (not of the files now, which may have changed since).
    const sizes = kept.length ? String((await this.gitOk(p, root, ['cat-file', '--batch-check=%(objectname) %(objectsize)'], { input: kept.map((k) => k.sha).join('\n') + '\n' })).stdout).split('\n') : []
    const sizeOf = new Map(sizes.filter(Boolean).map((l) => l.split(' ')).map(([sha, n]) => [sha, Number(n)]))
    const blobs: { path: string; sha: string; size: number }[] = []
    for (const k of kept) {
      const size = sizeOf.get(k.sha) ?? 0
      if (size > this.maxFileBytes) problems.push({ file: k.path, what: `over ${Math.round(this.maxFileBytes / 1024 / 1024)} MB` })
      else blobs.push({ ...k, size })
    }
    return { blobs, nested: [...new Set(nested)].sort(), problems }
  }

  /**
   * Links in the project that git would follow, except those in folders git leaves out anyway (.gitignore, the app's
   * lists) and those the owner left out.
   */
  private async linksToCheck(p: Programs, t: SaveTarget): Promise<string[]> {
    const leftOut = leftOutMatcher(t.data.githubLeftOut ?? [])
    const found = (await findLinks(t.root, this.deps.maxFolders ?? MAX_FOLDERS)).filter((l) => !leftOut(l))
    if (!found.length) return []
    // Asked both as a file and as a folder (a link to a folder is a folder to the .gitignore rules that end in /).
    const ignored = new Set<string>()
    const ask = async (paths: string[]): Promise<RunResult> => {
      const r = await this.git(p, t.root, ['check-ignore', '--no-index', '-z', '--stdin'], { workTree: true, input: paths.join('\0') + '\0' })
      if (r.code === 0) for (const x of splitZ(r.stdout)) ignored.add(x.replace(/\/+$/, '').toLowerCase())
      return r
    }
    const failed = (r: RunResult): Error => new Error(`git couldn't check the project's links: ${firstLine(r)}`)
    // git refuses to look at `link/` when it sees the link as a symbolic link (a junction it takes as a folder), and
    // the refusal ends the whole question. To git such a link is a file, so only its plain name counts.
    const beyond = (r: RunResult): boolean => /beyond a symbolic link/.test(String(r.stderr))
    const plain = await ask(found)
    if (plain.code !== 0 && plain.code !== 1) throw failed(plain)
    const left = found.filter((l) => !ignored.has(l.toLowerCase()))
    const asFolders = left.length ? await ask(left.map((l) => `${l}/`)) : null
    if (asFolders && asFolders.code !== 0 && asFolders.code !== 1) {
      if (!beyond(asFolders)) throw failed(asFolders)
      for (const l of left) {
        const r = await ask([`${l}/`])
        if (r.code !== 0 && r.code !== 1 && !beyond(r)) throw failed(r)
      }
    }
    return left.filter((l) => !ignored.has(l.toLowerCase())).sort()
  }

  /**
   * After staging: no link appeared meanwhile, and every staged file still hashes to what was staged, read again
   * through its own path inside the project (so its bytes came from there).
   */
  private async recheck(p: Programs, t: SaveTarget, blobs: { path: string; sha: string }[]): Promise<GithubProblem[]> {
    const problems: GithubProblem[] = (await this.linksToCheck(p, t)).map((l) => ({ file: l, what: 'a link that appeared while the project was being checked: links are not saved' }))
    const hashable = blobs.filter((b) => !/[\n\r]/.test(b.path))
    for (const b of blobs) if (/[\n\r]/.test(b.path)) problems.push({ file: b.path, what: 'has a line break in its name' })
    for (let i = 0; i < hashable.length; i += 2000) {
      const group = hashable.slice(i, i + 2000)
      const r = await this.gitOk(p, t.root, ['hash-object', '--stdin-paths'], { workTree: true, input: group.map((b) => b.path).join('\n') + '\n', timeoutMs: LONG_MS })
      const shas = String(r.stdout).split('\n')
      group.forEach((b, k) => {
        if (shas[k]?.trim() !== b.sha) problems.push({ file: b.path, what: 'changed while it was being checked: press Check again' })
      })
    }
    return problems
  }

  /**
   * Reads every staged blob (what will be sent, not the file now) and looks for secrets: text line by line, binary
   * files by the key-shaped text in them. A binary file of a kind the check doesn't know is a problem.
   */
  private async scan(p: Programs, root: string, blobs: { path: string; sha: string; size: number }[]): Promise<{ hits: GithubProblem[]; binaries: string[] }> {
    const hits: GithubProblem[] = []
    const binaries: string[] = []
    const deadline = Date.now() + (this.deps.scanBudgetMs ?? SCAN_BUDGET_MS)
    // A batch at a time, at most SCAN_BATCH_BYTES of content each (a bigger file goes alone; it is at most the size limit).
    for (let i = 0; i < blobs.length; ) {
      const group: typeof blobs = []
      let bytes = 0
      while (i < blobs.length && (group.length === 0 || bytes + blobs[i].size <= SCAN_BATCH_BYTES)) {
        bytes += blobs[i].size
        group.push(blobs[i++])
      }
      const r = await this.gitOk(p, root, ['cat-file', '--batch'], {
        input: group.map((b) => b.sha).join('\n') + '\n',
        buffer: true,
        maxBuffer: bytes + group.length * 128 + 1024 * 1024,
        timeoutMs: LONG_MS
      })
      const out = r.stdout as Buffer
      let at = 0
      for (const b of group) {
        const nl = out.indexOf(0x0a, at)
        const header = out.subarray(at, nl).toString('utf8').split(' ')
        const size = Number(header[2])
        if (header[0] !== b.sha || !Number.isFinite(size)) throw new Error("git's answer while checking for secrets couldn't be read.")
        const content = out.subarray(nl + 1, nl + 1 + size)
        at = nl + 1 + size + 1
        const found = await scanBlob(content, b.path, deadline)
        for (const h of found.hits) hits.push({ file: h.file, ...(h.line ? { line: h.line } : {}), what: found.binary ? `${h.kind} (inside a binary file)` : h.kind, masked: h.masked })
        if (found.more) hits.push({ file: b.path, what: `and more passwords or keys in this file (only the first ${MAX_HITS_PER_FILE} are listed)` })
        if (found.binary === 'unknown') hits.push({ file: b.path, what: "a binary file of a kind the check can't read (not a known picture, font, archive, sound or video)" })
        else if (found.binary) binaries.push(b.path)
      }
    }
    return { hits, binaries: binaries.sort() }
  }

  // ---------- step 2: commit what was checked, push it ----------

  /** Sends the save `planId` describes: creates the repository the first time, checks it, commits the checked tree, pushes. */
  save(t: SaveTarget, planId: unknown): Promise<GithubSaved> {
    return this.reserved(() => this.saveNow(t, planId))
  }

  private async saveNow(opened: SaveTarget, planId: unknown): Promise<GithubSaved> {
    const plan = this.plan
    this.plan = null
    if (!plan || typeof planId !== 'string' || plan.id !== planId || this.now() - plan.at > PLAN_TTL_MS) throw new Error('This save is out of date. Press Save to GitHub again.')
    const t = await this.realTarget(opened)
    if (plan.root.toLowerCase() !== t.root.toLowerCase()) throw new Error('This save is out of date. Press Save to GitHub again.')
    const p = await this.programs(t.root)
    const login = await this.login(p)
    if (login.id !== plan.login.id || login.login !== plan.login.login) throw new Error('The GitHub CLI is signed in as someone else now. Press Save to GitHub again.')
    let warning: string | undefined
    if (plan.repo.isNew) {
      if (t.data.github) throw new Error('This project already has a repository. Press Save to GitHub again.')
      const made = await this.create(p, t, plan.repo.owner, plan.repo.name, login)
      warning = made.warning
    }
    const repo = validRepo(t.data.github) ? t.data.github : undefined
    if (!repo || repo.owner !== plan.repo.owner || repo.name !== plan.repo.name) throw new Error('This save is out of date. Press Save to GitHub again.')
    await this.verify(p, repo, login)

    // Exactly the tree that was checked: commit-tree takes it as it is, and the push sends that commit.
    const commit = String(
      (await this.gitOk(p, t.root, ['commit-tree', plan.tree, ...(plan.parent ? ['-p', plan.parent] : []), '-F', '-'], { input: plan.message, login })).stdout
    ).trim()
    // Noted first: if the app is closed between the push and the lines below, the next save picks it up.
    await this.gitOk(p, t.root, ['update-ref', 'refs/rulz/pushing', commit])
    const push = await this.git(p, t.root, [...this.pushConfig(p), 'push', '--no-verify', '--porcelain', this.remoteUrl(repo.owner, repo.name), `${commit}:refs/heads/main`], {
      timeoutMs: NETWORK_MS
    })
    if (push.code !== 0) {
      const said = `${String(push.stdout)}\n${push.stderr}`
      if (/non-fast-forward|\(fetch first\)/i.test(said))
        throw new Error(`${repo.fullName} on GitHub has changes this app didn't make, so the save stopped (nothing was overwritten). Look at it on GitHub.`)
      throw new Error(`The save to ${repo.fullName} failed: ${firstLine(push)}`)
    }
    await this.gitOk(p, t.root, ['update-ref', 'refs/heads/main', commit])
    await this.gitOk(p, t.root, ['update-ref', '-d', 'refs/rulz/pushing'])
    repo.lastSavedAt = this.now()
    repo.lastCommit = commit
    await t.persist()
    return { url: repo.url, fullName: repo.fullName, commit, ...(warning ? { warning } : {}) }
  }
}

/** File sizes (0 for one that can't be read), a batch at a time. */
async function sizesOf(paths: string[]): Promise<number[]> {
  const out: number[] = []
  for (let i = 0; i < paths.length; i += 256) {
    out.push(...(await Promise.all(paths.slice(i, i + 256).map((abs) => fs.stat(abs).then((st) => st.size, () => 0)))))
  }
  return out
}

/** Lock files a stopped git left in the app's own git dir (index.lock, HEAD.lock, refs/…/x.lock). */
async function removeLocks(gitDir: string): Promise<void> {
  const walk = async (dir: string, depth: number): Promise<void> => {
    const entries = await fs.readdir(dir, { withFileTypes: true }).catch(() => [])
    for (const e of entries) {
      const abs = join(dir, e.name)
      if (e.isFile() && e.name.endsWith('.lock')) await fs.rm(abs, { force: true })
      else if (e.isDirectory() && depth < 8 && (dir !== gitDir || e.name === 'refs')) await walk(abs, depth + 1)
    }
  }
  await walk(gitDir, 0)
}

/**
 * The app's git folder for a project: keyed by the project's real path, so a short (8.3) name, a long name or a path
 * through a link above it all reach the same folder.
 */
export async function appGitDir(dir: string, root: string): Promise<string> {
  return join(dir, `${projectKey(await fs.realpath(resolve(root)))}.git`)
}

/** Default system folders a project is never saved from. */
function systemDirs(): string[] {
  const env = process.env
  return [env.SystemRoot ?? env.windir, env.ProgramFiles, env['ProgramFiles(x86)'], env.ProgramW6432].filter((d): d is string => !!d)
}

/**
 * Symbolic links and junctions in the project (relative paths), not going into .git, node_modules or virtual envs.
 * Fails closed: a folder that can't be read, or more folders than `maxFolders`, stops the save.
 */
async function findLinks(root: string, maxFolders: number): Promise<string[]> {
  const out: string[] = []
  const skip = new Set(['.git', 'node_modules', '.venv', 'venv', '__pycache__'])
  let folders = 0
  const walk = async (dir: string, rel: string): Promise<void> => {
    const entries = await fs.readdir(dir, { withFileTypes: true }).catch((e: NodeJS.ErrnoException) => {
      if (e.code === 'ENOENT' || e.code === 'ENOTDIR') throw new Error(PROJECT_CHANGED)
      throw new Error(`The folder "${rel || '.'}" in the project can't be read (${e.code ?? e.message}), so its links can't be checked. The save stopped; nothing was sent.`)
    })
    for (const e of entries) {
      const r = rel ? `${rel}/${e.name}` : e.name
      if (e.isSymbolicLink()) out.push(r)
      else if (e.isDirectory() && !skip.has(e.name.toLowerCase())) {
        if (++folders > maxFolders)
          throw new Error(`This project has more than ${maxFolders.toLocaleString('en-US')} folders to look through. Save to GitHub is for one project folder.`)
        await walk(join(dir, e.name), r)
      }
    }
  }
  await walk(root, '')
  return out
}
