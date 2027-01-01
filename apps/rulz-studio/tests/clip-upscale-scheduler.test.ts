// The hold of this PC's servers while a clip is upscaled (Scheduler.holdLocal and the calls around it).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { InputRef } from '@shared/types'
import { pickServer, type PickCandidate } from '../src/main/scheduler/pick'
import { makePng, waitFor } from './helpers/fakeClient'
import { createFakeInputs, createHarness, makeSettings, type Harness } from './helpers/fakeRecipes'

const WHY = 'RulZ Video Upscaler is upscaling a clip on this PC'
const open: Harness[] = []
afterEach(() => {
  for (const h of open.splice(0)) h.close()
})
/** `remote`: the number of the server that is on another computer. */
function rig(o: Parameters<typeof createHarness>[0] = {}, remote?: number): Harness {
  const h = createHarness(o)
  open.push(h)
  if (remote !== undefined) h.configs[remote].url = 'http://192.168.1.20:8188'
  return h
}
/** Two looks with their dispatch passes. */
const look = async (h: Harness): Promise<void> => {
  await h.scheduler.refresh()
  await h.scheduler.refresh()
}

describe('the hold', () => {
  it('sends nothing to this PC, says why, and sends again after the release', async () => {
    const h = rig()
    await h.scheduler.start()
    h.scheduler.holdLocal(WHY)
    const [id] = h.submit({}).jobIds
    await waitFor(() => h.job(id).waitReason !== undefined)
    await look(h)
    expect(h.job(id)).toMatchObject({ state: 'waiting', waitReason: `Waiting: ${WHY}` })
    expect(h.scheduler.localWaiting()).toBe(true)
    h.scheduler.releaseLocal()
    expect(h.scheduler.localWaiting()).toBe(false)
    await waitFor(() => h.job(id).state === 'queued')
    expect(h.fakes[0].log.queued.length + h.fakes[1].log.queued.length).toBe(1)
  })

  it('lets a server on another computer go on', async () => {
    const h = rig({}, 1)
    await h.scheduler.start()
    h.scheduler.holdLocal(WHY)
    const [first, second] = h.submit({ count: 2 }).jobIds
    await waitFor(() => h.job(first).state === 'queued')
    expect(h.job(first).serverId).toBe('test:slow')
    await look(h)
    expect(h.job(second)).toMatchObject({ state: 'waiting' })
    expect(h.job(second).waitReason).toContain(WHY)
    expect(h.job(second).waitReason).toContain('slow busy')
    expect(h.fakes[0].log.queued).toEqual([])
    expect(h.scheduler.localWaiting()).toBe(true)
  })

  it('counts localhost, [::1] and WSL as this PC', async () => {
    const h = rig({ servers: [{ name: 'a' }, { name: 'b' }, { name: 'c' }] })
    h.configs[0].url = 'http://localhost:8188'
    h.configs[1].url = 'http://[::1]:8188'
    Object.assign(h.configs[2], { url: 'http://172.20.1.2:8188', wslDistro: 'Ubuntu' })
    await h.scheduler.start()
    h.scheduler.holdLocal(WHY)
    const [id] = h.submit({}).jobIds
    await look(h)
    expect(h.job(id).waitReason).toBe(`Waiting: ${WHY}`)
  })

  it('a job that also lacks RAM counts as waiting because of it, one for a server that is off does not', async () => {
    const h = rig({ servers: [{ name: 'fast', ramFreeGiB: 20 }, { name: 'slow' }] })
    h.fakes[1].online = false
    await h.scheduler.start()
    h.scheduler.holdLocal(WHY)
    const [off] = h.submit({ gpu: h.configs[1].id }).jobIds
    await look(h)
    expect(h.job(off).waitReason).toBe('slow is offline')
    expect(h.scheduler.localWaiting()).toBe(false)
    const [low] = h.submit({ gpu: h.configs[0].id }).jobIds
    await look(h)
    expect(h.job(low).waitReason).toBe(`Waiting: ${WHY}`)
    expect(h.job(low).canFreeMemory).toBeUndefined()
    expect(h.scheduler.localWaiting()).toBe(true)
    await h.scheduler.cancel(low)
    expect(h.scheduler.localWaiting()).toBe(false)
  })

  it('stops a job that is in the middle of choosing its server', async () => {
    let choosing = false
    let go: () => void = () => undefined
    const gate = new Promise<void>((r) => (go = r))
    const h = rig({
      servers: [{ name: 'fast' }],
      fileSizeHook: () => {
        choosing = true
        return gate
      }
    })
    await h.scheduler.start()
    const [id] = h.submit({}).jobIds
    await waitFor(() => choosing)
    h.scheduler.holdLocal(WHY)
    go()
    await waitFor(() => h.job(id).waitReason !== undefined)
    await look(h)
    expect(h.job(id)).toMatchObject({ state: 'waiting', waitReason: `Waiting: ${WHY}` })
    expect(h.fakes[0].log.queued).toEqual([])
  })

  it('stops a job whose picture is still being sent', async () => {
    const inputs = createFakeInputs()
    const image = (await inputs.add(makePng(64, 48, 1), 'image')).ref as InputRef
    const mask = (await inputs.add(makePng(64, 48, 2), 'mask')).ref as InputRef
    const h = rig({ servers: [{ name: 'fast' }], inputs })
    let go: () => void = () => undefined
    h.fakes[0].uploadGate = new Promise<void>((r) => (go = r))
    await h.scheduler.start()
    const [id] = h.submit({ settings: makeSettings({ recipeId: 'test-edit', values: { prompt: 'x', seed: 1, image, mask } }) }).jobIds
    await waitFor(() => inputs.reads.length > 0)
    expect(h.scheduler.localIdleFor()).toBe(0) // it is being sent
    h.scheduler.holdLocal(WHY)
    go()
    await waitFor(() => h.job(id).state === 'waiting')
    await look(h)
    expect(h.job(id).waitReason).toBe(`Waiting: ${WHY}`)
    expect(h.fakes[0].log.queued).toEqual([])
    h.scheduler.releaseLocal()
    await waitFor(() => h.job(id).state === 'queued')
  })

  it('is not saved: after a restart the job is sent', async () => {
    const h = rig()
    await h.scheduler.start()
    h.scheduler.holdLocal(WHY)
    const [id] = h.submit({}).jobIds
    await look(h)
    await h.scheduler.stop()
    expect(Object.keys(JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8')) as object).join()).not.toMatch(/hold/i)
    // it leaves the folder to the next one, which has its files open
    h.close(true)
    open.splice(open.indexOf(h), 1)
    const again = rig({ dirs: { root: h.root, appData: h.appData }, fakes: h.fakes })
    await again.scheduler.start()
    await waitFor(() => again.job(id).state === 'queued')
  })

  it('a hold from before the start counts from the first job on', async () => {
    const h = rig()
    h.scheduler.holdLocal(WHY)
    const [id] = h.submit({}).jobIds
    await h.scheduler.start()
    await look(h)
    expect(h.job(id).state).toBe('waiting')
  })

  it('says one reason once', () => {
    const c = (name: string): PickCandidate => ({ id: name, name, order: 0, online: true, feedBusy: false, holds: false, reservedGiB: 0, ramNeedGiB: 1, studioJobs: 0, blockedBy: WHY })
    expect(pickServer([c('a'), c('b')], { vramNeedMiB: 0, ramMarginGiB: 0, prefersNvfp4: false })).toEqual({ reason: `Waiting: ${WHY}` })
  })
})

describe('how long this PC has had nothing to do', () => {
  it('grows while nothing runs, starts again after any work, and passes over other computers', async () => {
    let t = 1_000_000
    const h = rig({ now: () => t, pollMs: 3_600_000 }, 1)
    expect(h.scheduler.localIdleFor()).toBe(0)
    await h.scheduler.start()
    h.fakes[1].addForeign('running')
    t += 12_000
    // only what a look has seen counts
    expect(h.scheduler.localIdleFor()).toBe(0)
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(12_000)
    const other = h.fakes[0].addForeign('pending')
    t += 1000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(0)
    h.fakes[0].finishForeign(other)
    t += 4000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(4000)
    // work that came and went between two looks
    h.fakes[0].emit({ type: 'status', queueRemaining: 1 })
    t += 500
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(500)
  })

  it('a job of RulZ Render counts until it ends, and a server that is off counts as idle', async () => {
    let t = 1_000_000
    const h = rig({ servers: [{ name: 'fast' }, { name: 'slow' }], now: () => t, pollMs: 3_600_000 })
    h.fakes[1].online = false
    await h.scheduler.start()
    t += 11_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(11_000)
    h.submit({})
    await waitFor(() => h.fakes[0].log.queued.length === 1)
    t += 11_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(0)
    // it misses a few looks: its job may still run there
    h.fakes[0].online = false
    t += 60_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(0)
    t += 300_000
    await h.scheduler.refresh()
    await h.scheduler.refresh()
    t += 11_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBeGreaterThanOrEqual(11_000)
  })

  it('a server that goes silent in the middle of work is not idle, whoever gave it the work', async () => {
    let t = 1_000_000
    const h = rig({ servers: [{ name: 'fast' }], now: () => t, pollMs: 3_600_000 })
    await h.scheduler.start()
    h.fakes[0].addForeign('running')
    await h.scheduler.refresh()
    h.fakes[0].online = false
    for (let i = 0; i < 3; i++) {
      t += 11_000
      await h.scheduler.refresh()
      expect(h.scheduler.localIdleFor()).toBe(0)
    }
    // silent for long: it was switched off
    t += 300_000
    await h.scheduler.refresh()
    t += 11_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBeGreaterThanOrEqual(11_000)
  })

  it('a canceled job of a silent server may still run there', async () => {
    let t = 1_000_000
    const h = rig({ servers: [{ name: 'fast' }], now: () => t, pollMs: 3_600_000 })
    await h.scheduler.start()
    const [id] = h.submit({}).jobIds
    await waitFor(() => h.job(id).state === 'queued')
    h.fakes[0].online = false
    await h.scheduler.refresh()
    await h.scheduler.cancel(id)
    t += 11_000
    await h.scheduler.refresh()
    expect(h.scheduler.localIdleFor()).toBe(0)
  })

  it('begins anew at a release that jobs waited for, so they go first', async () => {
    let t = 1_000_000
    const h = rig({ now: () => t, pollMs: 3_600_000 })
    await h.scheduler.start()
    t += 20_000
    await h.scheduler.refresh()
    h.scheduler.holdLocal(WHY)
    h.scheduler.releaseLocal()
    expect(h.scheduler.localIdleFor()).toBe(20_000)
    h.scheduler.holdLocal(WHY)
    h.submit({})
    await look(h)
    h.scheduler.releaseLocal()
    expect(h.scheduler.localIdleFor()).toBe(0)
  })
})

describe('freeing the memory of this PC', () => {
  it('asks the idle servers here, forgets what they held, and minds no failure', async () => {
    const h = rig({ servers: [{ name: 'a' }, { name: 'b' }, { name: 'far' }, { name: 'works' }, { name: 'off' }] }, 2)
    const asked: string[] = []
    h.fakes.forEach((f, i) =>
      Object.assign(f, {
        freeMemory: async () => {
          asked.push(h.configs[i].name)
          expect(h.scheduler.localIdleFor()).toBe(0)
          if (i === 1) throw new Error('no')
        }
      })
    )
    h.fakes[4].online = false
    await h.scheduler.start()
    const [id] = h.submit({ gpu: h.configs[0].id }).jobIds
    await waitFor(() => h.job(id).state === 'queued')
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => h.job(id).state === 'done')
    await look(h)
    expect(h.scheduler.status()[0].heldModelKey).toBeDefined()
    h.fakes[3].addForeign('running') // since the last look
    await h.scheduler.freeLocal()
    expect(asked.sort()).toEqual(['a', 'b'])
    expect(h.scheduler.status()[0].heldModelKey).toBeUndefined()
  })
})
