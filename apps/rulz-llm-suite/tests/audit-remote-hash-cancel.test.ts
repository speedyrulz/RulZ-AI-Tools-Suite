// Regression: a setup cancelled before its file is read must not leave the model file open (Windows keeps an open file
// from being moved or deleted).
import { mkdtempSync, rmSync, writeFileSync, type ReadStream } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { hashFile, memoryHashCache } from '../src/main/remote/transfer'

const opened = vi.hoisted(() => [] as unknown[])
vi.mock('node:fs', async (original) => {
  const fs = await original<typeof import('node:fs')>()
  const createReadStream: typeof fs.createReadStream = (...a) => {
    const s = fs.createReadStream(...a)
    opened.push(s)
    return s
  }
  return { ...fs, default: fs, createReadStream }
})

it('hashFile leaves no file open when it was cancelled before it began', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-audit-hash-'))
  const path = join(dir, 'm.gguf')
  writeFileSync(path, 'x'.repeat(1000))
  const stop = new AbortController()
  stop.abort()
  try {
    await expect(hashFile(path, { cache: memoryHashCache(), signal: stop.signal })).rejects.toThrow('Cancelled.')
    const streams = opened as ReadStream[]
    const left = streams.filter((s) => !s.destroyed)
    for (const s of left) await new Promise<void>((r) => s.once('close', () => r()).destroy())
    expect(left).toHaveLength(0)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
