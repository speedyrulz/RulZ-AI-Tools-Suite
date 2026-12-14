// The programs "Save to GitHub" runs (git and the GitHub CLI), how they are found, and the environment they get.
// Every child process: execFile with an argument array (no shell), a timeout, and killed when the app quits.
import { execFile, type ChildProcess } from 'node:child_process'
import { killTree } from '../agent/commands'
import { findProgram } from '../agent/syntaxCheck'

export interface RunOptions {
  env: NodeJS.ProcessEnv
  cwd: string
  timeoutMs: number
  /** Written to the program's input, then closed. */
  input?: string | Buffer
  /** stdout as bytes (blobs), not text. */
  buffer?: boolean
  maxBuffer?: number
}

export interface RunResult {
  /** The exit code; null when the program could not start, timed out or was killed. */
  code: number | null
  stdout: string | Buffer
  stderr: string
  timedOut?: boolean
}

/** Runs a program (by its absolute path) and never throws: the result says how it went. */
export type Runner = (file: string, args: string[], opts: RunOptions) => Promise<RunResult>

/** The real runner: execFile, no shell, a timeout; its children are killed by `dispose()`. */
export class ProcessRunner {
  private readonly children = new Set<ChildProcess>()
  private disposed = false

  readonly run: Runner = (file, args, opts) =>
    new Promise((resolve) => {
      if (this.disposed) return resolve({ code: null, stdout: '', stderr: 'The app is closing.' })
      let child: ChildProcess
      try {
        child = execFile(
          file,
          args,
          {
            cwd: opts.cwd,
            env: opts.env,
            timeout: opts.timeoutMs,
            killSignal: 'SIGKILL',
            windowsHide: true,
            shell: false,
            maxBuffer: opts.maxBuffer ?? 64 * 1024 * 1024,
            encoding: opts.buffer ? 'buffer' : 'utf8'
          },
          (err, stdout, stderr) => {
            this.children.delete(child)
            const failure = err as (Error & { code?: unknown; killed?: boolean; signal?: unknown }) | null
            const code = !failure ? 0 : typeof failure.code === 'number' ? failure.code : null
            resolve({
              code,
              stdout: stdout ?? (opts.buffer ? Buffer.alloc(0) : ''),
              stderr: String(stderr ?? '') || (failure && code === null ? failure.message : ''),
              ...(failure?.killed ? { timedOut: true } : {})
            })
          }
        )
      } catch (e) {
        return resolve({ code: null, stdout: '', stderr: e instanceof Error ? e.message : String(e) })
      }
      this.children.add(child)
      child.stdin?.on('error', () => undefined)
      child.stdin?.end(opts.input ?? '')
    })

  /** Kills every program still running (the app is quitting). */
  async dispose(): Promise<void> {
    this.disposed = true
    await Promise.allSettled([...this.children].map((c) => killTree(c)))
    this.children.clear()
  }
}

export interface Programs {
  git: string
  gh: string
}

export const MISSING_PROGRAMS =
  'Save to GitHub needs Git for Windows and the GitHub CLI (gh). Install them, then run `gh auth login` once in a terminal.'

/** git and gh from the computer's PATH, never from inside the project or a relative PATH entry (see findProgram). */
export async function findPrograms(root: string, find: (name: string, root: string) => Promise<string | null> = findProgram): Promise<Programs> {
  const [git, gh] = await Promise.all([find('git', root), find('gh', root)])
  if (!git || !gh) throw new Error(MISSING_PROGRAMS)
  return { git, gh }
}

/**
 * Variables the programs get from the app's environment; everything else (GIT_DIR, GIT_INDEX_FILE, GIT_CONFIG_COUNT,
 * GIT_SSH_COMMAND, *_ASKPASS, GH_TOKEN, GITHUB_TOKEN, GH_HOST, GH_REPO…) is left behind.
 */
const KEPT = new Set(
  [
    'PATH',
    'PATHEXT',
    'SYSTEMROOT',
    'SYSTEMDRIVE',
    'WINDIR',
    'COMSPEC',
    'TEMP',
    'TMP',
    'TMPDIR',
    'USERPROFILE',
    'HOME',
    'HOMEDRIVE',
    'HOMEPATH',
    'APPDATA',
    'LOCALAPPDATA',
    'PROGRAMDATA',
    'PROGRAMFILES',
    'PROGRAMFILES(X86)',
    'PROGRAMW6432',
    'COMMONPROGRAMFILES',
    'COMMONPROGRAMFILES(X86)',
    'COMMONPROGRAMW6432',
    'USERNAME',
    'USERDOMAIN',
    'COMPUTERNAME',
    'NUMBER_OF_PROCESSORS',
    'PROCESSOR_ARCHITECTURE',
    'OS',
    'LANG',
    'LC_ALL',
    // A proxy and a company's certificates are needed to reach GitHub at all on some networks.
    'HTTP_PROXY',
    'HTTPS_PROXY',
    'NO_PROXY',
    'SSL_CERT_FILE',
    'SSL_CERT_DIR',
    // Where gh keeps its sign-in, when the owner moved it.
    'GH_CONFIG_DIR',
    'XDG_CONFIG_HOME'
  ].map((k) => k.toUpperCase())
)

/** gh's token and host variables: never passed on (the save uses the owner's `gh auth login` for github.com only). */
export const DROPPED_GH_VARS = ['GH_TOKEN', 'GITHUB_TOKEN', 'GH_HOST', 'GH_REPO', 'GH_ENTERPRISE_TOKEN', 'GITHUB_ENTERPRISE_TOKEN']

function kept(base: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}
  for (const [k, v] of Object.entries(base)) if (v !== undefined && KEPT.has(k.toUpperCase())) env[k] = v
  return env
}

/** The GitHub CLI's environment: no tokens or hosts from variables, no prompts, no update checks. */
export function ghEnv(base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  return { ...kept(base), GH_PROMPT_DISABLED: '1', GH_NO_UPDATE_NOTIFIER: '1', GH_SPINNER_DISABLED: '1', NO_COLOR: '1', GH_PAGER: '', PAGER: '' }
}

/**
 * git's environment: no system or global config (`emptyConfig` is an empty file in the app's folder), never a password
 * prompt. git starts gh as its credential helper with this environment, so gh's variables are left out here too.
 */
export function gitEnv(emptyConfig: string, base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  return {
    ...ghEnv(base),
    GIT_CONFIG_NOSYSTEM: '1',
    GIT_CONFIG_GLOBAL: emptyConfig,
    GIT_TERMINAL_PROMPT: '0',
    // English messages: a few are read (a folder with a .git but no commit).
    LC_ALL: 'C',
    GIT_OPTIONAL_LOCKS: '0',
    GCM_INTERACTIVE: 'never'
  }
}

/** The credential helper git runs for the push: the owner's signed-in gh, by its absolute path (single-quoted: it usually has a space). */
export function credentialHelper(gh: string): string {
  const path = gh.replace(/\\/g, '/')
  if (/['\n\r]/.test(path)) throw new Error(`The GitHub CLI's path can't be used: ${gh}`)
  return `!'${path}' auth git-credential`
}
