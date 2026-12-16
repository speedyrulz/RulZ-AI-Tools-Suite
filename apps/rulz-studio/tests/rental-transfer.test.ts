// src/main/rental/transfer.ts: the upload against a rental played in memory (lost connections, damaged bytes, a file that
// reads differently, cancelling), and the same scripts in real bash (WSL on Windows, bash elsewhere; skipped without).
import { spawn, spawnSync } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Readable } from 'node:stream'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { frameScript, marker, markers, shq, SshError, type RunOptions, type RunResult, type ScriptRunner } from '../src/main/rental/ssh'
import { assertRemotePath, hashLocalFile, partSize, uploadFile, uploadFinishScript, uploadPartScript, uploadStateScript, type TransferProgress, type UploadOptions } from '../src/main/rental/transfer'

vi.setConfig({ testTimeout: 240_000 })

const dir = mkdtempSync(join(tmpdir(), 'rulz-upload-'))
afterAll(() => rmSync(dir, { recursive: true, force: true }))
const sha = (b: Buffer | string): string => createHash('sha256').update(b).digest('hex')
let files = 0
function localFile(content: Buffer): string {
  const p = join(dir, `f${++files}.safetensors`)
  writeFileSync(p, content)
  return p
}
const noSleep = async (): Promise<void> => undefined

// ---------- A rental in memory ----------

interface Part {
  offset: number
  bytes: Buffer
}
type PartHook = (p: Part, n: number) => void | Promise<void>

class FakeRental implements ScriptRunner {
  final: Buffer | null = null
  parts = new Map<number, Buffer>()
  calls: string[] = []
  running = 0
  most = 0
  free = 1e12
  sentBytes = 0
  partRuns = 0
  /** May throw (a lost connection) or change the bytes. */
  onPart: PartHook = () => undefined
  onState: () => void = () => undefined
  onFinish: () => void = () => undefined
  /** So many state and finish scripts end without an answer. */
  silent = { state: 0, finish: 0 }

  async run(_id: number, script: string, opts: RunOptions = {}): Promise<RunResult> {
    const ok = (...lines: string[]): RunResult => ({ code: 0, stdout: lines.map((l) => `@rz ${l}\n`).join(''), stderr: '' })
    if (opts.signal?.aborted) throw new SshError('aborted', 'Cancelled.')
    if (script.includes('emit DISCARDED')) {
      this.calls.push('discard')
      this.parts.clear()
      return ok('DISCARDED=1')
    }
    const want = /cut -d' ' -f1\)" = '([0-9a-f]{64})'/.exec(script)?.[1] ?? ''
    if (script.includes('emit FINAL ok')) {
      this.calls.push('state')
      this.onState()
      if (this.silent.state-- > 0) return ok()
      if (this.final && sha(this.final) === want) return ok('FINAL=ok')
      return ok(...[...this.parts.keys()].map((o) => `DONE=${o}`), `DISK_FREE=${this.free}`)
    }
    const seek = /seek=(\d+)/.exec(script)
    if (seek) {
      this.calls.push('part')
      this.most = Math.max(this.most, ++this.running)
      try {
        const chunks: Buffer[] = []
        for await (const c of opts.stdin as Readable) {
          if (opts.signal?.aborted) throw new SshError('aborted', 'Cancelled.')
          chunks.push(c as Buffer)
          await new Promise((r) => setImmediate(r))
        }
        const p: Part = { offset: Number(seek[1]), bytes: Buffer.concat(chunks) }
        this.sentBytes += p.bytes.length
        await this.onPart(p, ++this.partRuns)
        if (sha(p.bytes) !== want) return ok('RESULT=mismatch')
        this.parts.set(p.offset, p.bytes)
        return ok('RESULT=ok')
      } finally {
        this.running--
      }
    }
    this.calls.push('finish')
    this.onFinish()
    if (this.silent.finish-- > 0) return ok()
    const all = Buffer.concat([...this.parts.entries()].sort((a, b) => a[0] - b[0]).map(([, b]) => b))
    if (sha(all) !== want) return ok('RESULT=mismatch')
    this.final = all
    return ok('RESULT=ok')
  }
}

const options = (ssh: ScriptRunner, localPath: string, over: Partial<UploadOptions> = {}): UploadOptions => ({
  ssh,
  rentalId: 7,
  localPath,
  remotePath: '/workspace/models/loras/my lora.safetensors',
  partBytes: 100_000,
  sleep: noSleep,
  ...over
})

describe('uploadFile', () => {
  const content = randomBytes(950_000)

  it('sends the parts over four connections at once, checks, and reports progress that never goes down', async () => {
    const r = new FakeRental()
    const seen: TransferProgress[] = []
    r.onPart = () => new Promise((done) => setTimeout(done, 40))
    const res = await uploadFile(options(r, localFile(content), { onProgress: (p) => seen.push(p) }))
    expect(res).toEqual({ size: 950_000, sha256: sha(content) })
    expect(r.final?.equals(content)).toBe(true)
    expect(r.parts.size).toBe(10)
    expect(r.most).toBe(4)
    expect(r.calls[0]).toBe('state')
    expect(r.calls.at(-1)).toBe('finish')
    const up = seen.filter((p) => p.stage.startsWith('Uploading')).map((p) => p.bytesDone)
    expect(up).toEqual([...up].sort((a, b) => a - b))
    expect(up.at(-1)).toBe(950_000)
    // It moves inside a part too.
    expect(up.some((n) => n % 50_000 !== 0)).toBe(true)
    expect(seen.every((p) => p.bytesTotal === 950_000)).toBe(true)
  })

  it('goes on with the parts an earlier try left there', async () => {
    const r = new FakeRental()
    const path = localFile(content)
    r.onPart = (_p, n) => {
      if (n > 4) throw new SshError('auth', 'refused')
    }
    await expect(uploadFile(options(r, path, { connections: 1 }))).rejects.toMatchObject({ kind: 'auth' })
    expect(r.parts.size).toBe(4)
    expect(r.calls).not.toContain('discard')
    r.onPart = () => undefined
    r.sentBytes = 0
    const seen: number[] = []
    await uploadFile(options(r, path, { onProgress: (p) => p.stage.startsWith('Uploading') && seen.push(p.bytesDone) }))
    expect(r.sentBytes).toBe(550_000)
    expect(seen[0]).toBe(400_000)
    expect(r.final?.equals(content)).toBe(true)
  })

  it('sends nothing when the checked file is there already', async () => {
    const r = new FakeRental()
    r.final = content
    await uploadFile(options(r, localFile(content)))
    expect(r.calls).toEqual(['state'])
  })

  it('sends a part again after a lost connection, with longer waits, and gives up after the last try', async () => {
    const r = new FakeRental()
    const waits: number[] = []
    r.onPart = (_p, n) => {
      if (n <= 3) throw new SshError(n === 2 ? 'timeout' : 'unreachable', 'gone')
    }
    await uploadFile(options(r, localFile(content), { connections: 1, sleep: async (ms) => void waits.push(ms) }))
    expect(waits).toEqual([1000, 2000, 4000])
    expect(r.final?.equals(content)).toBe(true)

    const dead = new FakeRental()
    dead.onPart = () => {
      throw new SshError('unreachable', 'It does not answer.')
    }
    await expect(uploadFile(options(dead, localFile(content), { connections: 1, tries: 3 }))).rejects.toThrow('It does not answer.')
    expect(dead.partRuns).toBe(3)
  })

  it('sends a part again that arrived damaged', async () => {
    const r = new FakeRental()
    r.onPart = (p, n) => {
      if (n === 2) p.bytes = Buffer.concat([p.bytes.subarray(1), Buffer.from('x')])
    }
    await uploadFile(options(r, localFile(content)))
    expect(r.partRuns).toBe(11)
    expect(r.final?.equals(content)).toBe(true)
  })

  it('reads the file again after the upload, and a file that reads differently gets no name on the rental', async () => {
    const r = new FakeRental()
    const path = localFile(content)
    r.onPart = (_p, n) => {
      if (n !== 10) return
      const bad = Buffer.from(content)
      bad[123_456] ^= 1
      writeFileSync(path, bad)
    }
    await expect(uploadFile(options(r, path))).rejects.toThrow(/reads differently each time on this PC/)
    expect(r.final).toBeNull()
    expect(r.calls).not.toContain('finish')
    // What was sent cannot be trusted.
    expect(r.calls.at(-1)).toBe('discard')
  })

  it('does not even send a part that reads differently from the first time', async () => {
    const r = new FakeRental()
    const path = localFile(content)
    r.onState = () => {
      const bad = Buffer.from(content)
      bad[5] ^= 1
      writeFileSync(path, bad)
    }
    await expect(uploadFile(options(r, path, { connections: 1 }))).rejects.toThrow(/reads differently/)
    expect(r.partRuns).toBe(0)
    expect(r.calls).toEqual(['state', 'discard'])
  })

  it('starts over once when the whole does not match on the rental, then says so', async () => {
    const r = new FakeRental()
    let broken = 1
    r.onFinish = () => {
      if (broken-- > 0) r.parts.set(0, Buffer.from('not the part'))
    }
    await uploadFile(options(r, localFile(content)))
    expect(r.calls.filter((c) => c === 'discard')).toHaveLength(1)
    expect(r.final?.equals(content)).toBe(true)

    const never = new FakeRental()
    never.onFinish = () => void never.parts.set(0, Buffer.from('not the part'))
    await expect(uploadFile(options(never, localFile(content)))).rejects.toThrow(/arrived damaged/)
    expect(never.calls.filter((c) => c === 'finish')).toHaveLength(2)
    expect(never.final).toBeNull()
  })

  it('asks again when a check ends without an answer, and throws nothing away for it', async () => {
    const r = new FakeRental()
    r.silent = { state: 2, finish: 2 }
    await uploadFile(options(r, localFile(content)))
    expect(r.calls.filter((c) => c === 'state')).toHaveLength(3)
    expect(r.calls.filter((c) => c === 'finish')).toHaveLength(3)
    expect(r.partRuns).toBe(10)
    expect(r.calls).not.toContain('discard')
    const never = new FakeRental()
    never.silent = { state: 0, finish: 99 }
    await expect(uploadFile(options(never, localFile(content), { tries: 2 }))).rejects.toThrow(/gave no answer/)
    expect(never.calls).not.toContain('discard')
    expect(never.parts.size).toBe(10)
  })

  it('stops at once when it is cancelled, and keeps the parts for the next try', async () => {
    const r = new FakeRental()
    const ctl = new AbortController()
    r.onPart = (_p, n) => {
      if (n === 3) ctl.abort()
    }
    await expect(uploadFile(options(r, localFile(content), { signal: ctl.signal }))).rejects.toMatchObject({ kind: 'aborted' })
    expect(r.partRuns).toBeLessThanOrEqual(6)
    expect(r.calls).not.toContain('finish')
    expect(r.calls).not.toContain('discard')
    const before = new FakeRental()
    await expect(uploadFile(options(before, localFile(content), { signal: ctl.signal }))).rejects.toMatchObject({ kind: 'aborted' })
    expect(before.calls).toEqual([])
  })

  it('cancels the wait between two tries too', async () => {
    const r = new FakeRental()
    const ctl = new AbortController()
    r.onPart = () => {
      setImmediate(() => setImmediate(() => ctl.abort()))
      throw new SshError('unreachable', 'gone')
    }
    // The clock stands still: only the cancelling can end the wait.
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      await expect(uploadFile({ ...options(r, localFile(content), { signal: ctl.signal, connections: 1 }), sleep: undefined })).rejects.toMatchObject({ kind: 'aborted' })
    } finally {
      vi.useRealTimers()
    }
    expect(r.partRuns).toBe(1)
  })

  it('one part that fails for good ends the others, with that reason', async () => {
    const r = new FakeRental()
    r.onPart = async (_p, n) => {
      if (n === 2) throw new SshError('hostkey', 'another key')
    }
    await expect(uploadFile(options(r, localFile(content)))).rejects.toThrow('another key')
    expect(r.partRuns).toBeLessThanOrEqual(5)
  })

  it('says in words what is wrong: no room, an empty file, a missing file', async () => {
    const r = new FakeRental()
    r.free = 1_000_000
    await expect(uploadFile(options(r, localFile(content)))).rejects.toThrow(/does not fit on the rental: its disk has 0\.0 GB free/)
    expect(r.partRuns).toBe(0)
    await expect(uploadFile(options(r, localFile(Buffer.alloc(0))))).rejects.toThrow(/is empty on this PC/)
    await expect(uploadFile(options(r, join(dir, 'none')))).rejects.toThrow('my lora.safetensors could not be read on this PC (ENOENT).')
  })
})

describe('parts and paths', () => {
  it('divides a file over the connections, within 4 and 32 MiB', () => {
    const M = 1024 * 1024
    expect(partSize(1)).toBe(4 * M)
    expect(partSize(40 * M)).toBe(10 * M)
    expect(partSize(500 * M)).toBe(32 * M)
  })

  it('hashes the whole and every part in one read', async () => {
    const b = randomBytes(250)
    const h = await hashLocalFile(localFile(b), 100)
    expect(h).toEqual({ size: 250, sha256: sha(b), parts: [sha(b.subarray(0, 100)), sha(b.subarray(100, 200)), sha(b.subarray(200))] })
    const exact = randomBytes(200)
    expect((await hashLocalFile(localFile(exact), 100)).parts).toHaveLength(2)
    const big = randomBytes(9 * 1024 * 1024 + 17)
    const g = await hashLocalFile(localFile(big), 1024 * 1024)
    expect(g.parts).toHaveLength(10)
    expect(g.parts[4]).toBe(sha(big.subarray(4 * 1024 * 1024, 5 * 1024 * 1024)))
  })

  it('takes absolute file paths only', () => {
    expect(assertRemotePath('/workspace/a b/it\'s "x".safetensors')).toBeTruthy()
    for (const bad of ['', 'a/b', '/', '/a/', '/a//b', '/a/../b', '/a/./b', '/a\nb', '/a\0b', `/${'x'.repeat(1001)}`]) expect(() => assertRemotePath(bad), bad).toThrow()
  })
})

// ---------- Real bash ----------

const distro = process.env.RULZ_WSL_DISTRO ?? 'Ubuntu-24.04'
const bashCmd: { exe: string; args: string[] } =
  process.platform === 'win32'
    ? { exe: 'wsl.exe', args: ['-d', distro, '--', 'bash', '--noprofile', '--norc', '-s'] }
    : { exe: 'bash', args: ['--noprofile', '--norc', '-s'] }
const sh = (script: string): string => spawnSync(bashCmd.exe, bashCmd.args, { input: frameScript(script), encoding: 'utf8', timeout: 120_000, maxBuffer: 64 << 20 }).stdout?.trim() ?? ''
const hasBash = ((): boolean => {
  try {
    return sh('echo rz-ok').includes('rz-ok')
  } catch {
    return false
  }
})()

/** Runs the scripts in a real bash the way ssh does: framed, with the bytes behind them on stdin. */
class BashRental implements ScriptRunner {
  running = 0
  most = 0
  parts = 0
  /** Cuts the connection of the nth part after some bytes. */
  cut = new Set<number>()
  constructor(readonly root: string) {}
  async run(_id: number, script: string, opts: RunOptions = {}): Promise<RunResult> {
    const isPart = script.includes('oflag=seek_bytes')
    const n = isPart ? ++this.parts : 0
    this.most = Math.max(this.most, ++this.running)
    try {
      return await new Promise<RunResult>((resolve, reject) => {
        const c = spawn(bashCmd.exe, bashCmd.args, { windowsHide: true, signal: opts.signal })
        let stdout = ''
        let stderr = ''
        c.stdout.on('data', (d: Buffer) => (stdout += d.toString()))
        c.stderr.on('data', (d: Buffer) => (stderr += d.toString()))
        c.on('error', () => reject(new SshError('aborted', 'Cancelled.')))
        c.stdin.on('error', () => undefined)
        c.on('close', (code) => (this.cut.has(n) ? reject(new SshError('unreachable', 'cut')) : resolve({ code: code ?? -1, stdout, stderr })))
        c.stdin.write(frameScript(`export RZ_ROOT=${shq(`${this.root}/rulz-studio`)}\n${script}`))
        const body = opts.stdin as Readable | undefined
        if (!body) c.stdin.end()
        else if (this.cut.has(n)) {
          body.once('data', (d: Buffer) => {
            body.pause()
            c.stdin.end(d)
          })
        } else body.pipe(c.stdin)
      })
    } finally {
      this.running--
    }
  }
}

describe.skipIf(!hasBash)('bash: upload', () => {
  const inRental = async (fn: (r: BashRental) => Promise<void>): Promise<void> => {
    const root = sh('mktemp -d')
    if (!/^\/tmp\/tmp\.[A-Za-z0-9]+$/.test(root)) throw new Error(`unexpected temp folder ${root}`)
    try {
      await fn(new BashRental(root))
    } finally {
      sh(`rm -rf ${root}`)
    }
  }
  const remoteSha = (p: string): string => sh(`sha256sum <${shq(p)} | cut -d' ' -f1`)

  it('puts a file in place under a path with odd characters, byte for byte, and leaves nothing else', () =>
    inRental(async (r) => {
      const content = randomBytes(1_000_003)
      const remotePath = `${r.root}/models/lo ras/it's $(id) @{x} "q" *.safetensors`
      await uploadFile(options(r, localFile(content), { remotePath, partBytes: 130_000 }))
      expect(remoteSha(remotePath)).toBe(sha(content))
      expect(r.most).toBe(4)
      expect(sh(`ls -A ${shq(`${r.root}/models/lo ras`)} | wc -l`)).toBe('1')
      // A setup or upload that goes on is what keeps the watchdog from an idle stop.
      expect(sh(`ls ${r.root}/rulz-studio`)).toBe('busy')
      // Again: only the check.
      const before = r.parts
      await uploadFile(options(r, localFile(content), { remotePath, partBytes: 130_000 }))
      expect(r.parts).toBe(before)
    }))

  it('survives cut connections, and replaces an older file only when the new one is complete', () =>
    inRental(async (r) => {
      const content = randomBytes(700_000)
      const path = localFile(content)
      const remotePath = `${r.root}/a.safetensors`
      sh(`echo old >${remotePath}`)
      r.cut = new Set([2, 3, 5])
      await expect(uploadFile(options(r, path, { remotePath, tries: 1 }))).rejects.toThrow('cut')
      expect(sh(`cat ${remotePath}`)).toBe('old')
      r.cut = new Set([r.parts + 1])
      await uploadFile(options(r, path, { remotePath }))
      expect(remoteSha(remotePath)).toBe(sha(content))
      expect(sh(`ls -A ${r.root}`).split('\n').sort()).toEqual(['a.safetensors', 'rulz-studio'])
    }))

  it('clears what another version of the same file left, and only that', () =>
    inRental(async (r) => {
      const one = { remotePath: `${r.root}/a.bin`, size: 5, sha256: sha('hello'), partBytes: 5 }
      const other = { ...one, sha256: sha('HELLO') }
      const neighbour = { ...one, remotePath: `${r.root}/b.bin` }
      for (const t of [one, neighbour]) await r.run(7, uploadStateScript(t))
      const { PassThrough } = await import('node:stream')
      const send = async (t: typeof one, text: string): Promise<string | undefined> => {
        const s = new PassThrough()
        s.end(text)
        return marker((await r.run(7, uploadPartScript(t, 0, 5, t.sha256), { stdin: s })).stdout, 'RESULT')
      }
      expect(await send(one, 'hell')).toBe('short')
      expect(await send(one, 'hellO')).toBe('mismatch')
      expect(await send(one, 'hello')).toBe('ok')
      expect(await send(neighbour, 'hello')).toBe('ok')
      expect(markers((await r.run(7, uploadStateScript(one))).stdout, 'DONE')).toEqual(['0'])
      expect(markers((await r.run(7, uploadStateScript(other))).stdout, 'DONE')).toEqual([])
      expect(markers((await r.run(7, uploadStateScript(one))).stdout, 'DONE')).toEqual([])
      expect(marker((await r.run(7, uploadFinishScript(one))).stdout, 'RESULT')).toBe('short')
      expect(marker((await r.run(7, uploadFinishScript(neighbour))).stdout, 'RESULT')).toBe('ok')
      // A finish whose answer was lost runs again and is still fine.
      expect(marker((await r.run(7, uploadFinishScript(neighbour))).stdout, 'RESULT')).toBe('ok')
      expect(marker((await r.run(7, uploadFinishScript({ ...neighbour, sha256: other.sha256 }))).stdout, 'RESULT')).toBe('mismatch')
    }))

  it('refuses a folder with the name of the file, and never moves the file into it', () =>
    inRental(async (r) => {
      sh(`mkdir ${r.root}/a.bin`)
      await expect(uploadFile(options(r, localFile(Buffer.from('hello')), { remotePath: `${r.root}/a.bin` }))).rejects.toThrow(/There is a folder with the name/)
      expect(sh(`ls -A ${r.root}/a.bin`)).toBe('')
    }))
})
