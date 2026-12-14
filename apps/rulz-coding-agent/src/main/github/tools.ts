// The programs "Save to GitHub" runs (git and the GitHub CLI), how they are found, and the environment they get.
// Every child process: spawn with an argument array (no shell), a timeout, and killed when the app quits.
import { spawn, type ChildProcess } from 'node:child_process'
import { homedir } from 'node:os'
import { join } from 'node:path'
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

/** After a program exits, how long its output may still come (a program it started can hold the pipes open). */
const EXIT_GRACE_MS = 1500

/**
 * The real runner: spawn, no shell, a timeout. On a timeout the whole process tree is killed (a hung
 * git-remote-https or credential helper is a grandchild) and the result is settled once the program has exited, even
 * when something it started still holds its output open. `dispose()` kills whatever still runs.
 */
export class ProcessRunner {
  private readonly children = new Set<ChildProcess>()
  private disposed = false

  readonly run: Runner = (file, args, opts) =>
    new Promise((resolve) => {
      if (this.disposed) return resolve({ code: null, stdout: '', stderr: 'The app is closing.' })
      let child: ChildProcess
      try {
        child = spawn(file, args, { cwd: opts.cwd, env: opts.env, windowsHide: true, shell: false, stdio: ['pipe', 'pipe', 'pipe'] })
      } catch (e) {
        return resolve({ code: null, stdout: '', stderr: e instanceof Error ? e.message : String(e) })
      }
      this.children.add(child)
      const maxBuffer = opts.maxBuffer ?? 64 * 1024 * 1024
      const out: Buffer[] = []
      const err: Buffer[] = []
      let outBytes = 0
      let errBytes = 0
      let timedOut = false
      let tooMuch = false
      let exitCode: number | null = null
      let settled = false
      let grace: NodeJS.Timeout | undefined
      const kill = (): void => void killTree(child).catch(() => undefined)
      const timer = setTimeout(() => {
        timedOut = true
        kill()
        // If even the kill doesn't end it, the caller is not kept waiting much longer.
        setTimeout(() => settle(), 10_000).unref()
      }, opts.timeoutMs)
      const settle = (): void => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        clearTimeout(grace)
        this.children.delete(child)
        child.stdout?.destroy()
        child.stderr?.destroy()
        const stdout = Buffer.concat(out)
        const stderr = Buffer.concat(err).toString('utf8')
        const failed = timedOut || tooMuch
        resolve({
          code: failed ? null : exitCode,
          stdout: opts.buffer ? stdout : stdout.toString('utf8'),
          stderr: tooMuch ? `${stderr}\nThe program's answer was too long.` : timedOut ? `${stderr}\nit took too long`.trim() : stderr,
          ...(timedOut ? { timedOut: true } : {})
        })
      }
      child.stdout?.on('data', (d: Buffer) => {
        outBytes += d.length
        if (outBytes > maxBuffer) {
          if (!tooMuch) {
            tooMuch = true
            kill()
          }
          return
        }
        out.push(d)
      })
      child.stderr?.on('data', (d: Buffer) => {
        errBytes += d.length
        if (errBytes <= 1024 * 1024) err.push(d)
      })
      child.on('error', (e) => {
        err.push(Buffer.from(e.message))
        settle()
      })
      child.on('exit', (code) => {
        exitCode = code
        grace = setTimeout(settle, EXIT_GRACE_MS)
      })
      child.on('close', settle)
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

/** A variable whatever its case (Windows names are not case-sensitive). */
const getVar = (env: NodeJS.ProcessEnv, key: string): string | undefined => {
  const k = Object.keys(env).find((x) => x.toUpperCase() === key.toUpperCase())
  return k === undefined ? undefined : env[k]
}
const setVar = (env: NodeJS.ProcessEnv, key: string, value: string): void => {
  for (const k of Object.keys(env)) if (k.toUpperCase() === key.toUpperCase()) delete env[k]
  env[key] = value
}

/** Where gh keeps its sign-in (as gh itself works it out), so git's credential helper finds it with git's own home moved. */
export function ghConfigDir(base: NodeJS.ProcessEnv = process.env): string {
  const own = getVar(base, 'GH_CONFIG_DIR')
  if (own) return own
  const xdg = getVar(base, 'XDG_CONFIG_HOME')
  if (xdg) return join(xdg, 'gh')
  const appData = getVar(base, 'APPDATA')
  if (process.platform === 'win32' && appData) return join(appData, 'GitHub CLI')
  return join(getVar(base, 'HOME') ?? getVar(base, 'USERPROFILE') ?? homedir(), '.config', 'gh')
}

/**
 * git's environment: no system or global config (`emptyConfig` is an empty file in the app's folder), its home folders
 * pointed at an empty folder of the app's (so no ~/.gitconfig, ~/.config/git or other per-user file is read), never a
 * password prompt. git starts gh as its credential helper with this environment, so gh's variables are left out here
 * too, and gh is told where its own sign-in is.
 */
export function gitEnv(emptyConfig: string, base: NodeJS.ProcessEnv = process.env, emptyHome?: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    ...ghEnv(base),
    GIT_CONFIG_NOSYSTEM: '1',
    GIT_CONFIG_GLOBAL: emptyConfig,
    GIT_TERMINAL_PROMPT: '0',
    // English messages: a few are read (a folder with a .git but no commit).
    LC_ALL: 'C',
    GIT_OPTIONAL_LOCKS: '0',
    GCM_INTERACTIVE: 'never'
  }
  setVar(env, 'GH_CONFIG_DIR', ghConfigDir(base))
  if (emptyHome) for (const k of ['HOME', 'USERPROFILE', 'XDG_CONFIG_HOME']) setVar(env, k, emptyHome)
  return env
}

/** GIT_CONFIG_GLOBAL (how the owner's own git settings are kept out) needs git 2.32. */
export const OLD_GIT = 'Save to GitHub needs Git 2.32 or newer. Update Git for Windows, then try again.'

/** True for `git version 2.32.0` and later (`git version 2.52.0.windows.1`). */
export function gitVersionOk(versionText: string): boolean {
  const m = /git version (\d+)\.(\d+)/.exec(versionText)
  if (!m) return false
  const [major, minor] = [Number(m[1]), Number(m[2])]
  return major > 2 || (major === 2 && minor >= 32)
}

/** The credential helper git runs for the push: the owner's signed-in gh, by its absolute path (single-quoted: it usually has a space). */
export function credentialHelper(gh: string): string {
  const path = gh.replace(/\\/g, '/')
  if (/['\n\r]/.test(path)) throw new Error(`The GitHub CLI's path can't be used: ${gh}`)
  return `!'${path}' auth git-credential`
}
