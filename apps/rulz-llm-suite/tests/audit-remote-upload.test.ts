// Regressions of uploadFile (src/main/remote/transfer.ts) against a fake instance that keeps the bytes in memory.
import { createHash } from 'node:crypto'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { SshError, type RunOptions, type RunResult, type ScriptRunner } from '../src/main/remote/ssh'
import { memoryHashCache, uploadFile } from '../src/main/remote/transfer'

const DATA = Buffer.from(Array.from({ length: 1000 }, (_, i) => i % 251))
let dir = ''
let path = ''
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-audit-upload-'))
  path = join(dir, 'm.gguf')
  writeFileSync(path, DATA)
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

/** `room`: bytes that fit on its disk. `before` runs ahead of every script and may throw. */
class Instance implements ScriptRunner {
  final: Buffer | null = null
  part: Buffer | null = null
  received = 0
  discards = 0
  room = Infinity
  before: (kind: string) => void = () => undefined

  async run(_id: number, script: string, opts: RunOptions = {}): Promise<RunResult> {
    const kind = script.includes('cat >>') ? 'append' : script.includes('RESULT') ? 'finish' : script.includes('DISCARDED') ? 'discard' : 'state'
    // As ssh.ts does: an error of the file is reported there, never thrown.
    if (opts.stdin instanceof Readable) opts.stdin.on('error', () => undefined)
    this.before(kind)
    const out = (s: string): RunResult => ({ code: 0, stdout: s, stderr: '' })
    if (kind === 'state') return out(`@rz FINAL=${this.final?.length ?? -1}\n@rz PART=${this.part?.length ?? -1}\n`)
    if (kind === 'discard') {
      this.discards++
      this.final = this.part = null
      return out('@rz DISCARDED=1\n')
    }
    if (kind === 'append') {
      // As `cat >>` on a full disk: it writes what fits and ends, whatever is still to come.
      for await (const c of opts.stdin as Readable) {
        const bytes = (c as Buffer).subarray(0, Math.max(0, this.room - (this.part?.length ?? 0)))
        this.received += bytes.length
        this.part = Buffer.concat([this.part ?? Buffer.alloc(0), bytes])
        if (bytes.length < (c as Buffer).length) break
      }
      return out('@rz PART=1\n')
    }
    const f = script.includes('src="$f"".part"') ? this.part : this.final
    if ((f?.length ?? -1) !== DATA.length) return out('@rz RESULT=short\n')
    if (createHash('sha256').update(f as Buffer).digest('hex') !== createHash('sha256').update(DATA).digest('hex')) return out('@rz RESULT=mismatch\n')
    if (f === this.part) [this.final, this.part] = [this.part, null]
    return out('@rz RESULT=ok\n')
  }
}

const upload = (ssh: ScriptRunner, over: Partial<Parameters<typeof uploadFile>[0]> = {}) =>
  uploadFile({ ssh, rentalId: 7, slug: 'm', remoteName: 'm.gguf', localPath: path, onProgress: () => undefined, cache: memoryHashCache(), sleep: async () => undefined, ...over })

describe('uploadFile', () => {
  it('goes on after a connection that is down for more than one try', async () => {
    const box = new Instance()
    let down = 0
    let dropped = false
    box.before = (kind) => {
      if (kind === 'append' && !dropped) {
        dropped = true
        down = 2
        throw new SshError('transport', 'Connection reset')
      }
      if (down > 0) {
        down--
        throw new SshError('unreachable', 'does not answer yet')
      }
    }
    await expect(upload(box)).resolves.toMatchObject({ size: DATA.length })
    expect(box.final?.equals(DATA)).toBe(true)
  })

  it('goes on when the connection drops during the last check', async () => {
    const box = new Instance()
    let drops = 0
    box.before = (kind) => {
      if (kind === 'finish' && drops++ === 0) throw new SshError('transport', 'Connection reset')
    }
    await expect(upload(box)).resolves.toMatchObject({ size: DATA.length })
    expect(box.received).toBe(DATA.length)
  })

  it('says so at once when the disk of the instance is full, and keeps what has arrived', async () => {
    const box = new Instance()
    box.room = 600
    let appends = 0
    const full: ScriptRunner = {
      run: async (id, script, opts) => {
        const res = await box.run(id, script, opts)
        if (!script.includes('cat >>')) return res
        appends++
        return { ...res, stderr: 'cat: write error: No space left on device\n' }
      }
    }
    await expect(upload(full)).rejects.toThrow(/disk of the instance is full, so m\.gguf does not fit/)
    expect(appends).toBe(1)
    expect(box.discards).toBe(0)
    expect(box.part?.length).toBe(600)
  })

  it('gives up after its retries', async () => {
    const box = new Instance()
    let tries = 0
    box.before = () => {
      tries++
      throw new SshError('unreachable', 'does not answer yet')
    }
    await expect(upload(box, { retries: 2 })).rejects.toThrow('does not answer yet')
    expect(tries).toBe(3)
  })

  it('keeps what has arrived when the instance has no room for the rest', async () => {
    const box = new Instance()
    box.room = 600
    await expect(upload(box)).rejects.toThrow(/did not arrive completely/)
    expect(box.discards).toBe(0)
    expect(box.received).toBe(600)
    // With room again, the next setup sends only the rest.
    box.room = Infinity
    await upload(box)
    expect(box.received).toBe(DATA.length)
  })

  it('closes the local file when the instance stops reading', async () => {
    const box = new Instance()
    box.room = 0
    const opened: Readable[] = []
    const openStream = (_p: string, start: number): Readable => {
      let at = start
      const r = new Readable({
        highWaterMark: 16,
        read() {
          this.push(at < DATA.length ? DATA.subarray(at, (at += 16)) : null)
        }
      })
      opened.push(r)
      return r
    }
    // The fake reads the stream with an iterator, which would close it; the real one leaves it as it is.
    const ssh: ScriptRunner = { run: (id, script, opts) => (script.includes('cat >>') ? Promise.resolve({ code: 0, stdout: '@rz PART=0\n', stderr: '' }) : box.run(id, script, opts)) }
    await expect(upload(ssh, { openStream })).rejects.toThrow()
    expect(opened.length).toBeGreaterThan(0)
    expect(opened.every((s) => s.destroyed)).toBe(true)
  })
})
