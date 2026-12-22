// What a sweep leaves on disk when a write fails or a cancel comes while a file is written. The file functions are the real
// ones; a test may act right before one of them, so nothing here depends on timing.
import { existsSync } from 'node:fs'
import { readdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridJob } from '@shared/grid'
import { makeRig, until, type Rig } from './fixtures/twoGpu'

const hooks = vi.hoisted(() => ({
  write: null as ((path: string) => Promise<void> | void) | null,
  rename: null as ((to: string) => Promise<void> | void) | null
}))
type Fs = typeof import('node:fs/promises')
const hooked = vi.hoisted(() => (real: Fs): Fs => ({
  ...real,
  writeFile: (async (path: string, ...rest: unknown[]) => {
    await hooks.write?.(String(path))
    return (real.writeFile as (...a: unknown[]) => Promise<void>)(path, ...rest)
  }) as Fs['writeFile'],
  rename: async (from, to) => {
    await hooks.rename?.(String(to))
    return real.rename(from, to)
  }
}))
vi.mock('node:fs/promises', async (original) => hooked(await original<Fs>()))
vi.mock('node:fs', async (original) => {
  const real = await original<typeof import('node:fs')>()
  return { ...real, promises: hooked(real.promises) }
})

vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
beforeEach(async () => {
  r = await makeRig()
})
afterEach(async () => {
  hooks.write = hooks.rename = null
  await r.cleanUp()
})

const fault = (code: string): Error => Object.assign(new Error(`${code}: test`), { code })
const idle = (): Promise<void> => until(() => !r.grids.isBusy(), 'the service to be idle')
const folders = async (): Promise<string[]> => (existsSync(r.gridsDir) ? await readdir(r.gridsDir) : [])
const onDisk = async (id: string): Promise<GridJob> => (JSON.parse(await readFile(join(r.gridsDir, id, 'grid.json'), 'utf8')) as { job: GridJob }).job

describe('a start whose files cannot be written', () => {
  for (const cards of ['one card', 'two cards']) {
    const request = (): Parameters<Rig['grids']['start']>[0] => (cards === 'one card' ? r.oneCard() : r.req())
    for (const name of ['template.json', 'grid.json']) {
      it(`${cards}, ${name}: refused, nothing stays running, no folder is left, and the next start works`, async () => {
        await r.startFirst()
        if (name === 'template.json') {
          hooks.write = (path) => {
            if (path.endsWith(name)) throw fault('ENOSPC')
          }
        } else {
          hooks.rename = (to) => {
            if (to.endsWith(name)) throw fault('ENOSPC')
          }
        }
        await expect(r.grids.start(request())).rejects.toThrow('ENOSPC')
        await idle()
        expect(await folders()).toEqual([])
        expect(await r.grids.list()).toEqual([])
        expect(r.comfy1.seen).toEqual([])
        hooks.write = hooks.rename = null
        expect((await r.ended((await r.grids.start(request())).id)).status).toBe('done')
      })
    }
  }
})

describe('grid.json held by another program for a moment', () => {
  /** The next replacement of grid.json is refused once, as Windows does while a reader has the file open. */
  const holdOnce = (): { refused: number } => {
    const seen = { refused: 0 }
    hooks.rename = (to) => {
      if (!to.endsWith('grid.json') || seen.refused) return
      seen.refused++
      throw fault('EPERM')
    }
    return seen
  }

  it('a sweep still starts, and favourites are still saved (this session and an earlier one)', async () => {
    await r.startFirst()
    const first = holdOnce()
    const { id } = await r.grids.start(r.oneCard())
    expect((await r.ended(id)).status).toBe('done')
    const second = holdOnce()
    await r.grids.setFavourites(id, [{ col: 0, row: 1 }])
    expect((await onDisk(id)).favourites).toEqual([{ col: 0, row: 1 }])
    // As after a restart of the app.
    ;(r.grids as unknown as { jobs: unknown[] }).jobs = []
    const third = holdOnce()
    await r.grids.setFavourites(id, [{ col: 1, row: 0 }])
    expect((await onDisk(id)).favourites).toEqual([{ col: 1, row: 0 }])
    expect([first.refused, second.refused, third.refused]).toEqual([1, 1, 1])
  })
})

describe('a sweep stopped while an image is fetched or written', () => {
  /** Every lane has ended. */
  const lanesEnded = (): (() => Promise<unknown>) => {
    const spy = vi.spyOn(r.grids as unknown as { runLane: () => Promise<void> }, 'runLane')
    return () => Promise.all(spy.mock.results.map((x) => x.value as Promise<void>))
  }
  /** grid.json, the job in memory and the folder name the same images. */
  const agree = async (id: string): Promise<GridJob> => {
    const disk = await onDisk(id)
    expect((await r.grids.getJob(id))?.cells).toEqual(disk.cells)
    const named = disk.cells.filter((c) => c.status === 'done').map((c) => c.file)
    expect((await readdir(join(r.gridsDir, id))).filter((n) => /^c\d/.test(n)).sort()).toEqual(named.sort())
    return disk
  }

  it('by Cancel while it is written', async () => {
    await r.startFirst()
    const ended = lanesEnded()
    hooks.write = async (path) => {
      if (path.endsWith('c0-r1.png')) await r.grids.cancel('g1')
    }
    const { id } = await r.grids.start(r.oneCard())
    await r.ended(id)
    await ended()
    const job = await agree(id)
    expect(job.status).toBe('cancelled')
    expect(job.cells.filter((c) => c.status === 'done')).toHaveLength(1)
  })

  it('by the first server going down while the second card\'s image is fetched', async () => {
    await r.startFirst()
    const ended = lanesEnded()
    const real = r.comfy2.client.viewImage.bind(r.comfy2.client)
    r.comfy2.client.viewImage = async (img) => {
      const bytes = await real(img)
      await r.first.stop()
      await r.ended('g1')
      return bytes
    }
    const { id } = await r.grids.start(r.req())
    await r.ended(id)
    await ended()
    expect((await agree(id)).status).toBe('error')
    await idle()
  })

  it('a late failure of the stopped card changes nothing that was recorded', async () => {
    r.comfy1.holdFrom = 1
    r.comfy1.stopFails = true
    await r.startFirst()
    const ended = lanesEnded()
    r.comfy2.client.viewImage = async () => {
      await until(() => r.comfy1.holding === 1, 'the first card to render')
      // Reaches the second card only; its cells are recorded as cancelled.
      await expect(r.grids.cancel('g1')).rejects.toThrow(/that card goes on/)
      throw Object.assign(new Error('not found'), { status: 404 })
    }
    const { id } = await r.grids.start(r.req())
    await until(() => r.proc2()?.exited === true, 'the second server to stop')
    r.comfy1.release()
    await r.ended(id)
    await ended()
    const job = await agree(id)
    expect(job.cells.filter((c) => c.row >= 2).map((c) => c.status)).toEqual(['cancelled', 'cancelled', 'cancelled', 'cancelled'])
    await idle()
  })

  it('an image that could not be written whole is removed', async () => {
    await r.startFirst()
    const { writeFile } = await vi.importActual<Fs>('node:fs/promises')
    hooks.write = async (path) => {
      if (!path.endsWith('c0-r0.png')) return
      await writeFile(path, 'half')
      throw fault('ENOSPC')
    }
    const { id } = await r.grids.start(r.oneCard())
    await r.ended(id)
    const job = await agree(id)
    expect(job.cells.find((c) => c.col === 0 && c.row === 0)).toMatchObject({ status: 'error', file: null })
  })
})
