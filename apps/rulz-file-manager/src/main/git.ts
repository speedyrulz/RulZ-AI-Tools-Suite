// "Git pull" on a folder. Only fast-forward: a pull from here never makes a merge, never rebases and never leaves conflicts.
// Git is started by absolute path: by its bare name, Windows could run a git.exe that lies in the folder itself.
import { win32 } from 'node:path'
import type { GitPullResult } from '@shared/types'
import { Refused } from './errors'
import type { FileSystem } from './fileSystem'
import { baseName, childOf, fullPath, isAtOrInside, parentOf } from './paths'
import type { RunProgram, RunResult } from './systemPrograms'

type Env = Record<string, string | undefined>

export interface GitDeps {
  fs: FileSystem
  run: RunProgram
  env?: Env
  /** Lets go of the watchers in a folder while Git works in it: Windows does not remove a folder that is open. */
  releaseFolder: (folder: string) => () => void
  pullMs?: number
}

const PULL_MS = 10 * 60_000
const LOOK_MS = 30_000

/** The person's settings, without what would point Git at another repo, and with no question Git could wait on unseen. */
export function gitEnv(env: Env): Env {
  const out: Env = {}
  for (const [key, value] of Object.entries(env)) {
    if (!/^(git_(dir|work_tree|index_file|common_dir|object_directory|alternate_object_directories|namespace|prefix)|lc_all|language)$/i.test(key)) out[key] = value
  }
  // English, because reasonFrom() reads the messages
  return { ...out, GIT_TERMINAL_PROMPT: '0', LC_ALL: 'C.UTF-8' }
}

/** Git's own words, made safe to show: no sign-in inside an address, no control characters. */
function shown(stderr: string): string[] {
  return stderr
    .split(/[\r\n]+/)
    // eslint-disable-next-line no-control-regex
    .map((l) => l.replace(/[\u0000-\u001f\u007f]/g, ' ').replace(/:\/\/[^@/\s]+@/g, '://').trim())
    .filter((l) => l !== '' && !l.startsWith('hint:'))
    .slice(-12)
    .map((l) => l.slice(0, 500))
}

const REASONS: [RegExp, string][] = [
  [/dubious ownership/i, 'Git does not trust this folder, because another Windows user owns it.'],
  [/fast-forward|divergent branches|have diverged/i, 'Your branch and the one on the server have both changed. They must be merged or rebased first. Nothing in your files was changed.'],
  [/would be overwritten/i, 'Files you changed or added here would be overwritten. Commit or put them aside first. Nothing in your files was changed.'],
  [/not currently on a branch/i, 'This repo is not on a branch, so there is nothing to pull into.'],
  [/no tracking information|no such ref was fetched|no remote repository specified|no such remote/i, 'This branch is not linked to a branch on a server that Git can pull from.'],
  [/unmerged files|unresolved conflict|you have not concluded your merge/i, 'An earlier merge in this repo is not finished. Finish it first.'],
  [/authentication failed|could not read (username|password)|permission denied \(|host key verification failed|terminal prompts disabled/i, 'The server did not accept your sign-in. Pull once in a terminal to sign in.'],
  [/could not resolve host|failed to connect|connection (timed out|refused|was reset)|unable to access/i, 'The server could not be reached.'],
  [/repository .*not found|does not appear to be a git repository/i, 'The repo was not found on the server, or you have no access to it.'],
  [/index\.lock|another git process/i, 'Another Git program is working in this repo. Try again when it is done.']
]

export function reasonFrom(stderr: string): string {
  const reason = REASONS.find(([words]) => words.test(stderr))?.[1] ?? 'Git could not pull.'
  const lines = shown(stderr)
  return lines.length > 0 ? `${reason}\n${lines.join('\n')}` : reason
}

export class Git {
  private readonly busy = new Set<string>()
  private waiting: (() => void)[] = []

  constructor(private readonly deps: GitDeps) {}

  /** True while a pull runs. */
  get running(): boolean {
    return this.busy.size > 0
  }

  /** Resolves when no pull runs any more. */
  async idle(): Promise<void> {
    while (this.running) await new Promise<void>((go) => this.waiting.push(go))
  }

  /** The top folder of the repo that a folder is in, or null. Starts no program. */
  async root(folder: string): Promise<string | null> {
    let at: string | null
    try {
      at = fullPath(await this.deps.fs.realpath(folder))
    } catch {
      return null
    }
    while (at !== null) {
      try {
        await this.deps.fs.lstat(childOf(at, '.git'))
        return at
      } catch {
        at = parentOf(at)
      }
    }
    return null
  }

  async pull(folder: string): Promise<GitPullResult> {
    const root = await this.root(folder)
    if (!root) throw new Refused('This folder is not in a Git repo.')
    const key = root.toLowerCase()
    if (this.busy.has(key)) throw new Refused('A Git pull is already running in this repo.')
    this.busy.add(key)
    let giveBack: (() => void) | undefined
    try {
      const git = await this.program(root)
      if (!git) throw new Refused('Git is not installed, or it is not on the PATH. You can get it from git-scm.com.')
      giveBack = this.deps.releaseFolder(root)
      const before = await this.head(git, root)
      const r = await this.start(git, ['pull', '--no-rebase', '--ff-only', '--no-stat'], root, this.deps.pullMs ?? PULL_MS, await this.quietSsh(git, root))
      if (r.timedOut) throw new Refused('Git did not finish in 10 minutes, so it was stopped.')
      if (r.code !== 0) throw new Refused(reasonFrom((r.stderr ?? Buffer.alloc(0)).toString('utf8')))
      return { name: baseName(root) || root, commits: await this.count(git, root, before) }
    } finally {
      this.busy.delete(key)
      giveBack?.()
      for (const go of this.waiting.splice(0)) go()
    }
  }

  /** SSH would ask for a passphrase or about a new server in a window that nobody sees: it must fail instead. */
  private async quietSsh(git: string, root: string): Promise<Env> {
    const env = this.deps.env ?? process.env
    if (Object.keys(env).some((k) => /^git_ssh(_command)?$/i.test(k))) return {}
    const own = await this.start(git, ['config', '--get', 'core.sshCommand'], root, LOOK_MS)
    return own.stdout.toString('utf8').trim() === '' ? { GIT_SSH_COMMAND: 'ssh -oBatchMode=yes' } : {}
  }

  private start(git: string, args: string[], cwd: string, timeoutMs: number, more: Env = {}): Promise<RunResult> {
    return this.deps.run(git, args, { cwd, timeoutMs, wholeTree: true, env: { ...gitEnv(this.deps.env ?? process.env), ...more }, maxBytes: 4 * 1024 * 1024 })
  }

  private async head(git: string, root: string): Promise<string | null> {
    const r = await this.start(git, ['rev-parse', '--verify', '--quiet', 'HEAD'], root, LOOK_MS)
    const id = r.stdout.toString('utf8').trim()
    return r.code === 0 && /^[0-9a-f]{40,64}$/.test(id) ? id : null
  }

  private async count(git: string, root: string, before: string | null): Promise<number | null> {
    if (!before) return null
    const r = await this.start(git, ['rev-list', '--count', `${before}..HEAD`], root, LOOK_MS)
    const n = r.stdout.toString('utf8').trim()
    return r.code === 0 && /^\d+$/.test(n) ? Number(n) : null
  }

  /** git.exe from the PATH's full folders, but never one inside the repo itself, else from where its setup puts it. */
  private async program(root: string): Promise<string | null> {
    const env = this.deps.env ?? process.env
    const get = (name: string): string => Object.entries(env).find(([k]) => k.toLowerCase() === name)?.[1] ?? ''
    const local = get('localappdata')
    const folders = [
      ...get('path').split(';').map((p) => p.replace(/"/g, '').trim()),
      ...[get('programfiles'), get('programw6432')].filter(Boolean).map((p) => win32.join(p, 'Git', 'cmd')),
      ...(local ? [win32.join(local, 'Programs', 'Git', 'cmd')] : [])
    ]
    for (const folder of folders) {
      const file = /^[A-Za-z]:[\\/]/.test(folder) ? win32.join(folder, 'git.exe') : null
      if (!file || isAtOrInside(file, root)) continue
      try {
        if ((await this.deps.fs.stat(file)).isFile()) return file
      } catch {
        /* not in this one */
      }
    }
    return null
  }
}
