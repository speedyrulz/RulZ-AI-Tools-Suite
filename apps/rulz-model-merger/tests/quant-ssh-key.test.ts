// The app's SSH key (src/main/quant/sshKey.ts) and the environment of an engine run that goes online.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { AppSshKeys, opensshDir, runTool, sshFingerprint, type RunTool } from '../src/main/quant/sshKey'
import { onlineSpec, sshFirstPath } from '../src/main/quant/winEngine'

const folder = (): string => join(mkdtempSync(join(tmpdir(), 'rulz-sshkey-')), 'ssh')
const PUB = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPWIcQXKXnFMLseFCTsym5O/cH0D0URQW0BmbZoxu2iF rulz-model-merger'
const windows = process.platform === 'win32' && existsSync(join(opensshDir(), 'ssh-keygen.exe'))

describe('the app SSH key', () => {
  it('the fingerprint is the one ssh-keygen -lf prints', () => {
    expect(sshFingerprint(PUB)).toBe('256 SHA256:D6dYj6y47NICaKjZaQb4dOKGcNtYy81UrT6T6uNLv6k rulz-model-merger (ED25519)')
    expect(sshFingerprint('ssh-rsa AAAA x')).toBeNull()
  })

  it.runIf(windows)('makes a pair that Windows’ ssh accepts, and never writes over it (real ssh-keygen)', async () => {
    const calls: string[][] = []
    const run: RunTool = (f, a) => {
      calls.push([f, ...a])
      return runTool(f, a)
    }
    const k = new AppSshKeys(folder(), run)
    expect(await k.status()).toEqual({ exists: false, publicKey: null, fingerprint: null })
    expect(await k.problem()).toMatch(/Make the app SSH key/)
    expect(calls).toEqual([])
    const [a, b] = await Promise.all([k.create(), k.create()])
    expect(a).toEqual(b)
    expect(a.publicKey).toMatch(/^ssh-ed25519 \S+ rulz-model-merger$/)
    expect(calls[0]).toEqual([join(opensshDir(), 'ssh-keygen.exe'), '-q', '-t', 'ed25519', '-N', '', '-C', 'rulz-model-merger', '-f', k.file])
    expect(calls.filter((c) => c.includes('-t'))).toHaveLength(1)
    expect(await k.problem()).toBeNull()
    const secret = readFileSync(k.file)
    expect(await k.create()).toEqual(a)
    expect(readFileSync(k.file).equals(secret)).toBe(true)
    expect(calls.filter((c) => c.includes('-t'))).toHaveLength(1)
  }, 30_000)

  it.runIf(windows)('narrows access rights that ssh would refuse (real icacls)', async () => {
    const k = new AppSshKeys(folder())
    await k.create()
    await runTool('C:\\Windows\\System32\\icacls.exe', [k.file, '/grant', '*S-1-1-0:R'])
    const refused = await runTool(join(opensshDir(), 'ssh-keygen.exe'), ['-y', '-P', '', '-f', k.file])
    expect(refused.code).not.toBe(0)
    const secret = readFileSync(k.file)
    expect(await k.problem()).toBeNull()
    expect(readFileSync(k.file).equals(secret)).toBe(true)
  }, 30_000)

  it('an odd half pair is refused in plain words and left alone', async () => {
    const dir = folder()
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, 'id_ed25519.pub'), `${PUB}\n`)
    const sys = mkdtempSync(join(tmpdir(), 'rulz-sys-'))
    const env = { SystemRoot: sys }
    let ran = 0
    const run: RunTool = async () => {
      ran++
      return { code: 1, stdout: '', stderr: 'C:\\secret path' }
    }
    await expect(new AppSshKeys(dir, run, env).create()).rejects.toThrow(/ssh-keygen was not found.*Optional features/)
    mkdirSync(opensshDir(env), { recursive: true })
    writeFileSync(join(opensshDir(env), 'ssh-keygen.exe'), '')
    await expect(new AppSshKeys(dir, run, env).create()).rejects.toThrow(/public key without its private key/)
    expect(ran).toBe(0)
    expect(readFileSync(join(dir, 'id_ed25519.pub'), 'utf8')).toBe(`${PUB}\n`)
    writeFileSync(join(dir, 'id_ed25519'), 'broken')
    await expect(new AppSshKeys(dir, run, env).create()).rejects.toThrow(/does not accept the app SSH key/)
    expect(readFileSync(join(dir, 'id_ed25519'), 'utf8')).toBe('broken')
  })
})

describe('the environment of an engine run that goes online', () => {
  const s = { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI' }
  const base = { SystemRoot: 'C:\\Windows', Path: 'C:\\Git\\usr\\bin;C:\\Windows', HF_TOKEN: 'from-the-pc', hugging_face_hub_token: 'from-the-pc', CIVITAI_TOKEN: 'from-the-pc', HF_HUB_OFFLINE: '1', CUDA_VISIBLE_DEVICES: '0' }

  it('all three key names are set, Windows’ OpenSSH comes first, no GPU, not offline, and the reaper must outlive the app', () => {
    const spec = onlineSpec(s, { helpersDir: 'C:\\h', cwd: 'C:\\r', args: ['run', 'job.json'], keys: { VAST_API_KEY: 'made-up' }, sshKeyFile: 'C:\\u\\ssh\\id_ed25519' }, base)
    expect(spec.args).toEqual(['C:\\h\\mqo_run.py', 'run', 'job.json'])
    expect(spec.env).toMatchObject({
      VAST_API_KEY: 'made-up',
      HF_TOKEN: '',
      CIVITAI_TOKEN: '',
      MQO_SSH_KEY: 'C:\\u\\ssh\\id_ed25519',
      MQO_REAPER_MUST_OUTLIVE: '1',
      CUDA_VISIBLE_DEVICES: '-1',
      PATH: 'C:\\Windows\\System32\\OpenSSH;C:\\Git\\usr\\bin;C:\\Windows'
    })
    const names = Object.keys(spec.env!).map((k) => k.toUpperCase())
    expect(names).not.toContain('HF_HUB_OFFLINE')
    expect(names).not.toContain('HUGGING_FACE_HUB_TOKEN')
    expect(names.filter((n) => n === 'PATH')).toHaveLength(1)
    expect(JSON.stringify(spec.env)).not.toContain('from-the-pc')
    expect(JSON.stringify(spec.args)).not.toContain('made-up')
  })

  it('a helper script finds the engine through PYTHONPATH', () => {
    const spec = onlineSpec(s, { helpersDir: 'C:\\h', cwd: 'C:\\r', script: 'rental_check.py', engineDir: 'C:\\app\\engine', args: ['--request', 'x.json'], keys: {} }, base)
    expect(spec.args).toEqual(['C:\\h\\rental_check.py', '--request', 'x.json'])
    expect(spec.env).toMatchObject({ PYTHONPATH: 'C:\\app\\engine', VAST_API_KEY: '' })
    expect(spec.env).not.toHaveProperty('MQO_SSH_KEY')
    expect(sshFirstPath(undefined, 'C:\\S')).toBe('C:\\S')
  })
})
