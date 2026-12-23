// The launcher holds no more memory than it needs: what a closed window or a finished parse leaves behind is let go.
import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Root } from 'hast'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { eachOf, RunCache, ThumbCache, type LoadedRun } from '../src/main/flowFiles'
import { readmeTree, resetReadmeTrees, type ReadmeWorker } from '../src/renderer/src/lib/readmeTrees'
import { hashFile, logFile } from '../src/runner/files'
import type { ReadmeDoc } from '../src/shared/types'

let dir = ''
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-memory-'))
})
afterEach(() => {
  resetReadmeTrees()
  vi.useRealTimers()
  rmSync(dir, { recursive: true, force: true })
})

describe('the README worker', () => {
  const doc = (length: number): ReadmeDoc => ({ markdown: 'x'.repeat(length), assetBase: 'rulz://catalog/a/repo/', linkBase: null, source: 'bundled' })
  const make = () => {
    const ended = vi.fn()
    const maker = vi.fn((): ReadmeWorker => {
      const w: ReadmeWorker = {
        postMessage: ({ id }) => queueMicrotask(() => w.onmessage?.({ data: { id, tree: { type: 'root', children: [] } as Root } })),
        terminate: ended,
        onmessage: null,
        onerror: null,
        onmessageerror: null
      }
      return w
    })
    resetReadmeTrees(maker)
    return { ended, maker }
  }

  it('ends soon after a long README, and stays for the next after short ones', async () => {
    vi.useFakeTimers()
    const { ended, maker } = make()
    await readmeTree('long', doc(700_000))
    vi.advanceTimersByTime(900)
    expect(ended).not.toHaveBeenCalled()
    vi.advanceTimersByTime(200)
    expect(ended).toHaveBeenCalledTimes(1)
    // The new worker starts from nothing: a short README does not end it early.
    await readmeTree('short', doc(70_000))
    expect(maker).toHaveBeenCalledTimes(2)
    vi.advanceTimersByTime(29_000)
    expect(ended).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(2_000)
    expect(ended).toHaveBeenCalledTimes(2)
  })
})

describe('the caches of the Workflows window', () => {
  it('ThumbCache: cleared, it holds no bytes and makes a copy again', async () => {
    const file = join(dir, 'a.png')
    writeFileSync(file, 'a')
    const cache = new ThumbCache()
    const thumb = vi.fn(async () => ({ type: 'image/png', body: Buffer.alloc(1000) }))
    await cache.get(file, thumb)
    await cache.get(file, thumb)
    expect(thumb).toHaveBeenCalledTimes(1)
    cache.clear()
    expect(cache.size).toBe(0)
    await cache.get(file, thumb)
    expect(thumb).toHaveBeenCalledTimes(2)
    expect(cache.size).toBe(1000)
  })

  it('ThumbCache: a copy still being made when it is cleared is handed out and not kept', async () => {
    const file = join(dir, 'a.png')
    writeFileSync(file, 'a')
    const cache = new ThumbCache()
    let done = (): void => undefined
    const started = new Promise<void>((go) => {
      done = go
    })
    let finish = (): void => undefined
    const pending = cache.get(file, () => {
      done()
      return new Promise((r) => {
        finish = () => r({ type: 'image/png', body: Buffer.alloc(10) })
      })
    })
    await started
    cache.clear()
    finish()
    expect((await pending)?.body.length).toBe(10)
    expect(cache.size).toBe(0)
  })

  it('RunCache: cleared, it reads again', async () => {
    const load = vi.fn(async () => ({ damaged: null }) as unknown as LoadedRun)
    const runs = new RunCache(500, load)
    await runs.get(dir)
    await runs.get(dir)
    expect(load).toHaveBeenCalledTimes(1)
    runs.clear()
    await runs.get(dir)
    expect(load).toHaveBeenCalledTimes(2)
  })
})

describe('eachOf', () => {
  it('keeps the order and never works on more than 32 at once', async () => {
    let now = 0
    let most = 0
    const items = Array.from({ length: 200 }, (_, i) => i)
    const made = await eachOf(items, async (i) => {
      most = Math.max(most, ++now)
      await new Promise((r) => setTimeout(r, i % 3))
      now--
      return i * 2
    })
    expect(made).toEqual(items.map((i) => i * 2))
    expect(most).toBe(32)
    expect(await eachOf([], async () => 1)).toEqual([])
  })

  it('fails when one of them fails', async () => {
    await expect(eachOf([1, 2], async (i) => (i === 2 ? Promise.reject(new Error('no')) : i))).rejects.toThrow('no')
  })
})

describe('hashFile', () => {
  const sha = (b: Buffer): string => createHash('sha256').update(b).digest('hex')

  it('gives the right hash for files of every size, also several at once', async () => {
    const mb = 1024 * 1024
    const files = [0, 1, 1000, mb - 1, mb, mb + 1, 3 * mb + 7].map((size, n) => {
      const body = Buffer.alloc(size, n + 1)
      const file = join(dir, `${n}.bin`)
      writeFileSync(file, body)
      return { file, want: sha(body) }
    })
    expect(await Promise.all(files.map((f) => hashFile(f.file)))).toEqual(files.map((f) => f.want))
    for (const f of files) expect(await hashFile(f.file)).toBe(f.want)
    // Again at once, now that a buffer is left over: only one of them may take it.
    expect(await Promise.all(files.map((f) => hashFile(f.file)))).toEqual(files.map((f) => f.want))
  })

  it('fails for a missing file, and the next one is right', async () => {
    await expect(hashFile(join(dir, 'none'))).rejects.toMatchObject({ code: 'ENOENT' })
    const file = join(dir, 'a')
    writeFileSync(file, 'hello')
    expect(await hashFile(file)).toBe(sha(Buffer.from('hello')))
  })
})

describe('a full log', () => {
  /** What logFile did before: the kept half joined to the note. */
  const before = (text: Buffer, max: number): Buffer => {
    const keep = text.subarray(text.length - Math.min(text.length, Math.floor(max / 2)))
    return Buffer.concat([Buffer.from('(older lines were removed)\n'), keep.subarray(keep.indexOf(10) + 1)])
  }

  for (const [name, text, max] of [
    ['lines', Array.from({ length: 40 }, (_, i) => `line ${i}\n`).join(''), 300],
    ['one long line without an end', 'x'.repeat(300), 300],
    ['a line end as the last character', `${'x'.repeat(299)}\n`, 300],
    ['a log smaller than the kept half', 'a\nbc', 20]
  ] as const) {
    it(`keeps the same bytes: ${name}`, () => {
      const file = join(dir, 'a.log')
      writeFileSync(file, text)
      const line = 'the new line'.repeat(3)
      logFile(file, max)(line)
      expect(readFileSync(file, 'utf8')).toBe(`${before(Buffer.from(text), max).toString('utf8')}${line}\n`)
    })
  }
})
