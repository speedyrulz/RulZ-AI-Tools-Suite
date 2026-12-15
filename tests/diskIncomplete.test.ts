import { mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import type { AppView } from '@shared/types'

// opendir is wrapped so that a folder named "unreadable" fails on its second read: a read error, not the end of the folder.
const state = { mode: 'eio' as 'eio' | 'eacces-open' | 'off' }
vi.mock('node:fs/promises', async (importOriginal) => {
  const real = await importOriginal<typeof import('node:fs/promises')>()
  return {
    ...real,
    opendir: async (path: string, ...rest: unknown[]) => {
      const handle = await (real.opendir as (...a: unknown[]) => Promise<import('node:fs').Dir>)(path, ...rest)
      if (state.mode === 'off' || !/unreadable$/.test(path)) return handle
      if (state.mode === 'eacces-open') throw Object.assign(new Error('denied'), { code: 'EACCES' })
      let reads = 0
      return {
        read: async () => {
          if (++reads === 2) throw Object.assign(new Error('disk error'), { code: 'EIO' })
          return handle.read()
        },
        close: () => handle.close()
      }
    }
  }
})

const { folderSize, measureAll } = await import('../src/main/diskUse')
const { Maintenance } = await import('../src/main/maintenance')

let root: string
beforeEach(async () => {
  state.mode = 'eio'
  root = await mkdtemp(join(await realpath(tmpdir()), 'rulz-incomplete-'))
  await mkdir(join(root, 'App', 'unreadable'), { recursive: true })
  await writeFile(join(root, 'App', 'unreadable', 'a.bin'), Buffer.alloc(10))
  await writeFile(join(root, 'App', 'unreadable', 'b.bin'), Buffer.alloc(10))
  await writeFile(join(root, 'App', 'ok.bin'), Buffer.alloc(100))
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

describe('a measurement that could not read everything', () => {
  it('tells a read error from the end of a folder', async () => {
    let unreadable = 0
    await folderSize(join(root, 'App'), { onUnreadable: () => unreadable++ })
    expect(unreadable).toBe(1)
    unreadable = 0
    state.mode = 'off'
    await folderSize(join(root, 'App'), { onUnreadable: () => unreadable++ })
    expect(unreadable).toBe(0)
    state.mode = 'eacces-open'
    await folderSize(join(root, 'App'), { onUnreadable: () => unreadable++ })
    expect(unreadable).toBe(1)
  })

  it('marks the report incomplete, and a clean one is not marked', async () => {
    const target = [{ appId: 'a', name: 'A', dir: join(root, 'App') }]
    const env = { HF_HOME: join(root, 'x1'), TORCH_HOME: join(root, 'x2'), LOCALAPPDATA: join(root, 'x3') }
    expect((await measureAll(target, env, root))?.incomplete).toBe(true)
    state.mode = 'off'
    expect((await measureAll(target, env, root))?.incomplete).toBeUndefined()
  })

  it('never overwrites a complete saved report with an incomplete or cancelled one', async () => {
    await mkdir(join(root, 'ud'), { recursive: true })
    const view = { app: { ...findApp('rulz-trainer')!, id: 'a' }, installed: { dir: join(root, 'App'), managed: true } } as unknown as AppView
    const m = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [view],
      anyBusy: () => false,
      setLock: () => undefined,
      trash: async () => undefined,
      open: async () => '',
      env: { HF_HOME: join(root, 'x1'), TORCH_HOME: join(root, 'x2'), LOCALAPPDATA: join(root, 'x3') },
      home: root,
      emitRow: () => undefined,
      emitProgress: () => undefined
    })
    // Nothing saved yet: an incomplete report is kept (and marked), better than nothing.
    const first = await m.measureDisk()
    expect(first?.incomplete).toBe(true)
    expect((await m.cachedDisk())?.incomplete).toBe(true)
    // A complete one replaces it.
    state.mode = 'off'
    const good = await m.measureDisk()
    expect(good?.incomplete).toBeUndefined()
    expect((await m.cachedDisk())?.measuredAt).toBe(good?.measuredAt)
    // Now an incomplete run must not replace the complete one, and neither may a cancelled one.
    state.mode = 'eio'
    await new Promise((r) => setTimeout(r, 5))
    const bad = await m.measureDisk()
    expect(bad?.incomplete).toBe(true)
    const kept = await m.cachedDisk()
    expect(kept?.incomplete).toBeUndefined()
    expect(kept?.measuredAt).toBe(good?.measuredAt)
    const run = m.measureDisk()
    m.cancelDisk()
    expect(await run).toBeNull()
    expect((await m.cachedDisk())?.measuredAt).toBe(good?.measuredAt)
  })
})
