// Cleanup that never hides a leak: only "already gone" is silent (win/leftovers.ts), and an (empty) folder is removed
// with a few retries also while Windows still reports it as not empty (win/retry.ts rmdirWithRetry).
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { isEnoent, Leftovers, withNote } from '../src/main/win/leftovers'
import { retryOnLock, rmdirWithRetry } from '../src/main/win/retry'

const err = (code: string): NodeJS.ErrnoException => Object.assign(new Error(code), { code })
const noWait = { sleep: async (): Promise<void> => undefined }

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-left-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

describe('Leftovers', () => {
  it('is silent for a file that is already gone, and for success', async () => {
    const log: string[] = []
    const l = new Leftovers((t) => log.push(t))
    expect(await l.attempt('a', async () => undefined)).toBe(true)
    expect(await l.attempt('b', async () => Promise.reject(err('ENOENT')))).toBe(true)
    expect(l.any).toBe(false)
    expect(l.sentence()).toBeNull()
    expect(log).toEqual([])
    expect(isEnoent(err('ENOENT'))).toBe(true)
    expect(isEnoent(err('EBUSY'))).toBe(false)
    expect(isEnoent(new Error('x'))).toBe(false)
  })

  it('remembers, logs once and names every other failure in one sentence', async () => {
    const log: string[] = []
    const l = new Leftovers((t) => log.push(t))
    expect(await l.attempt('C:\\j\\a.bin', async () => Promise.reject(err('EBUSY')))).toBe(false)
    expect(await l.attempt('C:\\j\\a.bin', async () => Promise.reject(err('EBUSY')))).toBe(false)
    expect(l.sentence()).toBe('Could not remove a leftover file or folder of this job: C:\\j\\a.bin (EBUSY). Delete it by hand.')
    expect(await l.attempt('C:\\j', async () => Promise.reject(Object.assign(new Error('no access to it'), {})))).toBe(false)
    expect(l.paths()).toEqual(['C:\\j\\a.bin', 'C:\\j'])
    expect(l.sentence()).toBe('Could not remove 2 leftover files or folders of this job: C:\\j\\a.bin (EBUSY); C:\\j (no access to it). Delete them by hand.')
    expect(log).toEqual(['Could not remove C:\\j\\a.bin (EBUSY).', 'Could not remove C:\\j (no access to it).'])
  })

  it('a later success or "already gone" takes the file off the list', async () => {
    const l = new Leftovers(() => undefined)
    await l.attempt('x', async () => Promise.reject(err('EPERM')))
    expect(l.any).toBe(true)
    await l.attempt('x', async () => Promise.reject(err('ENOENT')))
    expect(l.any).toBe(false)
    await l.attempt('y', async () => Promise.reject(err('EPERM')))
    await l.attempt('y', async () => undefined)
    expect(l.sentence()).toBeNull()
  })

  it('withNote joins a message and an optional note', () => {
    expect(withNote('a.', 'b.')).toBe('a. b.')
    expect(withNote('a.', null)).toBe('a.')
    expect(withNote('a.', undefined)).toBe('a.')
  })
})

describe('rmdirWithRetry', () => {
  it('removes an empty folder, and a missing one counts as removed', async () => {
    const d = join(dir, 'a')
    mkdirSync(d)
    await rmdirWithRetry(d)
    expect(existsSync(d)).toBe(false)
    await rmdirWithRetry(d)
  })

  it('tries again while the folder is not empty yet (a delete-pending file), then removes it', async () => {
    const d = join(dir, 'b')
    mkdirSync(d)
    const f = join(d, 'pending.txt')
    writeFileSync(f, 'x')
    let waits = 0
    await rmdirWithRetry(d, {
      delayMs: 1,
      sleep: async () => {
        // the "pending" file goes after the second wait
        if (++waits === 2) rmSync(f)
      }
    })
    expect(waits).toBe(2)
    expect(existsSync(d)).toBe(false)
  })

  it('a folder that stays not empty fails with ENOTEMPTY after a few tries, and nothing inside is deleted', async () => {
    const d = join(dir, 'c')
    mkdirSync(d)
    writeFileSync(join(d, 'theirs.txt'), 'keep')
    let waits = 0
    await expect(rmdirWithRetry(d, { sleep: async () => void waits++ })).rejects.toMatchObject({ code: 'ENOTEMPTY' })
    expect(waits).toBe(5)
    expect(existsSync(join(d, 'theirs.txt'))).toBe(true)
  })

  it('retryOnLock retries the extra codes it is given, and only those besides the lock codes', async () => {
    let n = 0
    await expect(
      retryOnLock(async () => {
        n++
        throw err('ENOTEMPTY')
      }, { ...noWait, attempts: 3 })
    ).rejects.toThrow('ENOTEMPTY')
    expect(n).toBe(1)
    n = 0
    await expect(
      retryOnLock(async () => {
        n++
        throw err('ENOTEMPTY')
      }, { ...noWait, attempts: 3, also: ['ENOTEMPTY'] })
    ).rejects.toThrow('ENOTEMPTY')
    expect(n).toBe(3)
  })
})
