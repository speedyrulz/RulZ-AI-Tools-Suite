// The app's own SSH key for rented machines: <userData>\ssh\id_ed25519 (ed25519, no passphrase), made with Windows' own
// ssh-keygen and only on the user's click. An existing key is never written over. The private key is never read here:
// only ssh-keygen opens it, which also refuses (as ssh does) a key file that other users of this PC can read.
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { userInfo } from 'node:os'
import { win32 } from 'node:path'

export const SSH_KEY_NAME = 'id_ed25519'
export const SSH_KEY_COMMENT = 'rulz-model-merger'

/** What a short Windows tool printed; `code` null when it could not start or did not end in time. */
export interface ToolResult {
  code: number | null
  stdout: string
  stderr: string
}
export type RunTool = (file: string, args: string[]) => Promise<ToolResult>

export interface AppSshKey {
  exists: boolean
  publicKey: string | null
  fingerprint: string | null
}

const NO_KEY: AppSshKey = { exists: false, publicKey: null, fingerprint: null }
const PUBLIC_KEY = /^ssh-ed25519 ([A-Za-z0-9+/]+={0,2})(?: [^\r\n]*)?$/

const systemRoot = (env: NodeJS.ProcessEnv): string => {
  const key = Object.keys(env).find((k) => k.toLowerCase() === 'systemroot')
  return (key && env[key]) || 'C:\\Windows'
}

/** Windows' own OpenSSH folder (ssh, scp, ssh-keygen). A Git ssh or scp reads `C:\x` as a host name, so it is not used. */
export function opensshDir(env: NodeJS.ProcessEnv = process.env): string {
  return win32.join(systemRoot(env), 'System32', 'OpenSSH')
}

export const runTool: RunTool = (file, args) =>
  new Promise((resolve) => {
    // No stdin: ssh-keygen's "Overwrite (y/n)?" then ends with nothing changed.
    const child = execFile(file, args, { windowsHide: true, timeout: 60_000, encoding: 'utf8' }, (err, stdout, stderr) => {
      const code = err ? (err as NodeJS.ErrnoException & { code?: unknown }).code : 0
      resolve({ code: typeof code === 'number' ? code : null, stdout: String(stdout ?? ''), stderr: String(stderr ?? '') })
    })
    child.stdin?.end()
  })

/** `256 SHA256:<hash> <comment> (ED25519)`, as `ssh-keygen -lf` prints it. null when it is not an ed25519 public key. */
export function sshFingerprint(publicKey: string): string | null {
  const m = PUBLIC_KEY.exec(publicKey.trim())
  if (!m) return null
  const hash = createHash('sha256').update(Buffer.from(m[1], 'base64')).digest('base64').replace(/=+$/, '')
  return `256 SHA256:${hash} ${publicKey.trim().split(/\s+/).slice(2).join(' ') || 'no comment'} (ED25519)`
}

const isFile = async (p: string): Promise<boolean> => (await stat(p).catch(() => null))?.isFile() ?? false
const keyBody = (publicKey: string): string => publicKey.trim().split(/\s+/)[1] ?? ''

export class AppSshKeys {
  private making: Promise<AppSshKey> | null = null

  constructor(
    readonly dir: string,
    private readonly run: RunTool = runTool,
    private readonly env: NodeJS.ProcessEnv = process.env
  ) {}

  /** The private key file (given to the engine as MQO_SSH_KEY; never opened by the app). */
  get file(): string {
    return win32.join(this.dir, SSH_KEY_NAME)
  }

  private keygen(args: string[]): Promise<ToolResult> {
    return this.run(win32.join(opensshDir(this.env), 'ssh-keygen.exe'), args)
  }

  /** The key pair as the page shows it. Starts nothing. */
  async status(): Promise<AppSshKey> {
    if (!(await isFile(this.file))) return { ...NO_KEY }
    const text = await readFile(`${this.file}.pub`, 'utf8').catch(() => '')
    const publicKey = text.split(/\r?\n/)[0].trim()
    const fingerprint = sshFingerprint(publicKey)
    return fingerprint ? { exists: true, publicKey, fingerprint } : { ...NO_KEY }
  }

  /** Makes the pair when there is none; an existing key stays as it is. Two clicks at once share one. */
  create(): Promise<AppSshKey> {
    this.making ??= this.make().finally(() => {
      this.making = null
    })
    return this.making
  }

  private async make(): Promise<AppSshKey> {
    if (!(await isFile(win32.join(opensshDir(this.env), 'ssh-keygen.exe')))) {
      throw new Error(`Windows' own ssh-keygen was not found (${opensshDir(this.env)}). Add "OpenSSH Client" under Windows Settings, System, Optional features.`)
    }
    if (!(await isFile(this.file))) {
      if (await isFile(`${this.file}.pub`)) {
        throw new Error(`There is a public key without its private key in ${this.dir}. Move ${SSH_KEY_NAME}.pub away, then make the key again.`)
      }
      await mkdir(this.dir, { recursive: true })
      const r = await this.keygen(['-q', '-t', 'ed25519', '-N', '', '-C', SSH_KEY_COMMENT, '-f', this.file])
      if (r.code !== 0 || !(await isFile(this.file))) throw new Error('The SSH key was not made: ssh-keygen stopped with an error.')
    } else if (!(await isFile(`${this.file}.pub`))) {
      // A pair whose public half is missing: it is worked out again from the private key.
      const r = await this.keygen(['-y', '-P', '', '-f', this.file])
      const line = r.stdout.split(/\r?\n/)[0].trim()
      if (r.code !== 0 || !sshFingerprint(line)) throw new Error(`The SSH key in ${this.dir} cannot be used and was left alone. Move it away, then make the key again.`)
      const text = line.split(/\s+/).length > 2 ? line : `${line} ${SSH_KEY_COMMENT}`
      await writeFile(`${this.file}.pub`, `${text}\n`, { encoding: 'utf8', flag: 'wx' })
    }
    const problem = await this.problem()
    if (problem) throw new Error(problem)
    return this.status()
  }

  /**
   * Why Windows' ssh would not use the key, or null when it does: ssh-keygen opens the private key under the same rules as
   * ssh (nobody but this user, the administrators and the system may read it) and must give the public key shown here.
   * Access rights that are too wide are narrowed once.
   */
  async problem(): Promise<string | null> {
    const st = await this.status()
    if (!st.exists || !st.publicKey) return 'Make the app SSH key first.'
    const works = async (): Promise<boolean> => {
      const r = await this.keygen(['-y', '-P', '', '-f', this.file])
      return r.code === 0 && keyBody(r.stdout) === keyBody(st.publicKey as string)
    }
    if (await works()) return null
    const me = `${this.env.USERDOMAIN ? `${this.env.USERDOMAIN}\\` : ''}${userInfo().username}`
    const icacls = win32.join(systemRoot(this.env), 'System32', 'icacls.exe')
    // Only what the folder gives, then only these three: this user, Windows itself and the administrators.
    await this.run(icacls, [this.file, '/reset'])
    await this.run(icacls, [this.file, '/inheritance:r', '/grant:r', `${me}:F`, '*S-1-5-18:F', '*S-1-5-32-544:F'])
    if (await works()) return null
    return `Windows' ssh does not accept the app SSH key (${this.file}): other users of this PC may be able to read it, or it does not belong to the public key beside it. Move both files away and make the key again.`
  }
}
