// A job that lacks only RAM on the user's own, idle ComfyUI offers to have it unload its models (0.18.0). Render never
// does that by itself there: seen live on 2026-12-22, an H3 video waited behind the Krea 2 models ComfyUI kept.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { waitFor, type FakeComfy } from './helpers/fakeClient'
import { createHarness, type Harness } from './helpers/fakeRecipes'

const open: Harness[] = []
afterEach(() => {
  for (const x of open.splice(0)) x.close()
})

/** Every job needs 16 GiB of models + 12 GiB margin; each server can be asked to unload, which leaves `after` free. */
function rig(servers: Parameters<typeof createHarness>[0], after = 60): { h: Harness; asked: string[] } {
  const h = createHarness(servers)
  open.push(h)
  const asked: string[] = []
  h.fakes.forEach((f, i) =>
    Object.assign(f, {
      freeMemory: async () => {
        asked.push(h.configs[i].name)
        for (const x of h.fakes) x.stats.ramFreeGiB = after // one PC: the RAM is shared
      }
    })
  )
  return { h, asked }
}
const foreign = (f: FakeComfy): void => void f.running.push({ promptId: 'someone-else', clientId: 'another-program' })
const offered = async (h: Harness, id: string): Promise<void> => waitFor(() => h.job(id).canFreeMemory !== undefined, 4000, 'the offer')
/** Two polls, so that a dispatch pass on fresh numbers has run. */
async function settle(h: Harness): Promise<void> {
  for (let i = 0; i < 2; i++) {
    await h.scheduler.refresh()
    await new Promise((r) => setTimeout(r, 40))
  }
}

describe('freeing the memory of the own ComfyUI', () => {
  it('is offered on the waiting job, does nothing by itself, and lets the job start when asked', async () => {
    const { h, asked } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    expect(h.job(id)).toMatchObject({ state: 'waiting', canFreeMemory: 'only', waitReason: 'Waiting: only needs 28.0 GiB free RAM, has 20.0' })
    await settle(h)
    expect(asked).toEqual([])
    await h.scheduler.freeMemory(id)
    expect(asked).toEqual(['only'])
    await waitFor(() => h.job(id).state === 'queued', 4000, 'the job to be sent')
    expect(h.job(id).canFreeMemory).toBeUndefined()
  })

  it('is offered once per PC, and covers an idle neighbour that shares its RAM', async () => {
    const { h, asked } = rig({ servers: [{ name: 'fast', ramFreeGiB: 20 }, { name: 'slow', ramFreeGiB: 20 }] })
    await h.scheduler.start()
    const ids = h.submit({ count: 3, gpu: h.configs[0].id }).jobIds
    await offered(h, ids[0])
    await settle(h)
    expect(h.scheduler.list().filter((j) => j.canFreeMemory).map((j) => [j.id, j.canFreeMemory])).toEqual([[ids[0], 'fast and slow']])
    await h.scheduler.freeMemory(ids[0])
    expect(asked).toEqual(['fast', 'slow'])
  })

  it('is not offered while another program renders there, and a neighbour at work is left alone', async () => {
    const { h, asked } = rig({ servers: [{ name: 'fast', ramFreeGiB: 20 }, { name: 'slow', ramFreeGiB: 20 }] })
    foreign(h.fakes[0])
    await h.scheduler.start()
    const id = h.submit({ count: 1, gpu: h.configs[0].id }).jobIds[0]
    await waitFor(() => h.job(id).waitReason !== undefined)
    await settle(h)
    expect(h.job(id).canFreeMemory).toBeUndefined()
    await expect(h.scheduler.freeMemory(id)).rejects.toThrow('does not wait for the memory')
    h.fakes[0].running = []
    foreign(h.fakes[1])
    await settle(h)
    await offered(h, id)
    expect(h.job(id).canFreeMemory).toBe('fast')
    await h.scheduler.freeMemory(id)
    expect(asked).toEqual(['fast'])
  })

  it('looks at the queue again on the click: a job that started since keeps its models', async () => {
    const { h, asked } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    foreign(h.fakes[0])
    await expect(h.scheduler.freeMemory(id)).rejects.toThrow('ComfyUI is busy with another job')
    expect(asked).toEqual([])
  })

  it('a server switched off while its queue is read is not asked', async () => {
    const { h, asked } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    const read = h.fakes[0].queue.bind(h.fakes[0])
    h.fakes[0].queue = async () => {
      h.handles.splice(0, 1)
      return read()
    }
    await expect(h.scheduler.freeMemory(id)).rejects.toThrow('was switched off')
    expect(asked).toEqual([])
  })

  it('says so when it was not enough, and offers it again after a minute', async () => {
    let t = 1_000_000
    const { h, asked } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }], now: () => t }, 24)
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    await h.scheduler.freeMemory(id)
    await settle(h)
    expect(h.job(id).waitReason).toContain('has 24.0. ComfyUI is unloading its models')
    expect(h.job(id).canFreeMemory).toBeUndefined()
    t += 16_000
    await settle(h)
    expect(h.job(id).waitReason).toContain('that was not enough: close other programs, or lower the RAM margin in Settings')
    t += 45_000
    await settle(h)
    await offered(h, id)
    expect(asked).toEqual(['only'])
  })

  it('a request that failed says why and can be made again', async () => {
    const { h } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    Object.assign(h.fakes[0], { freeMemory: async () => { throw new Error('HTTP 500') } })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    await expect(h.scheduler.freeMemory(id)).rejects.toThrow('only did not free its memory: HTTP 500')
    await settle(h)
    expect(h.job(id).canFreeMemory).toBe('only')
  })

  it('two quick clicks ask once, and no job is sent there meanwhile', async () => {
    const { h, asked } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    let go = (): void => undefined
    const gate = new Promise<void>((r) => (go = r))
    Object.assign(h.fakes[0], { freeMemory: async () => { asked.push('only'); h.fakes[0].stats.ramFreeGiB = 60; await gate } })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    const first = h.scheduler.freeMemory(id)
    await h.scheduler.freeMemory(id)
    await waitFor(() => asked.length === 1)
    await settle(h)
    expect(h.fakes[0].log.queued).toHaveLength(0)
    go()
    await first
    await waitFor(() => h.fakes[0].log.queued.length === 1)
    expect(asked).toHaveLength(1)
  })

  it('the offer is never written to jobs.json', async () => {
    const { h } = rig({ servers: [{ name: 'only', ramFreeGiB: 20 }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await offered(h, id)
    await h.scheduler.stop()
    const saved = readFileSync(join(h.appData, 'jobs.json'), 'utf8')
    expect(saved).toContain(id)
    expect(saved).not.toContain('canFreeMemory')
  })
})
