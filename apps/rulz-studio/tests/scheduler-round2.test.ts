// Fix round 2: stale decisions in a long dispatch pass, quitting while collecting, reservations across a restart,
// abandoned prompts, machine keys, and jobs that can never fit.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { JobState } from '@shared/types'
import { ComfyHttpError } from '../src/main/contracts'
import { hostKey, sameMachine } from '../src/main/scheduler/util'
import { waitFor, removeDir } from './helpers/fakeClient'
import { GIB, createHarness, makeSettings, type Harness, type HarnessOptions } from './helpers/fakeRecipes'

const open: Harness[] = []
const roots = new Set<string>()

afterEach(() => {
  for (const x of open.splice(0)) x.close(true)
  for (const r of roots) removeDir(r)
  roots.clear()
})

function harness(o: HarnessOptions): Harness {
  const h = createHarness(o)
  open.push(h)
  roots.add(h.root)
  return h
}

/** Closes h (keeping its folders and servers) and starts a new app on them. */
function restart(h: Harness, o: HarnessOptions = {}): Harness {
  h.close(true)
  open.splice(open.indexOf(h), 1)
  return harness({ servers: h.configs.map((c) => ({ name: c.name })), ...o, fakes: h.fakes, dirs: { root: h.root, appData: h.appData } })
}

const waitState = (h: Harness, id: string, s: JobState): Promise<void> =>
  waitFor(() => h.job(id).state === s, 4000, `job ${id} to be ${s}`)

async function warm(h: Harness, i = 0): Promise<void> {
  const id = h.submit({ count: 1, gpu: h.configs[i].id }).jobIds[0]
  await waitState(h, id, 'queued')
  h.fakes[i].startNext()
  h.fakes[i].finishRunning()
  await waitState(h, id, 'done')
}

const OTHER = makeSettings({ models: { diffusion: 'other_diffusion.safetensors', textEncoder: 'example_te.safetensors' } })
const TWO = [
  { name: 'fast', ramFreeGiB: 40 },
  { name: 'slow', ramFreeGiB: 40 }
]

describe('1 and 5: decisions are checked again right before the send', () => {
  it('does not send a job as warm when the affinity was lost while the pass was busy', async () => {
    let armed = false
    let h: Harness | undefined
    h = harness({
      servers: [{ name: 'only', ramFreeGiB: 70 }],
      settings: { ramMarginGiB: 0 },
      fileSizeHook: (file) => {
        if (armed && file === 'example_lora.safetensors') {
          armed = false
          h?.fakes[0].emit({ type: 'socket', state: 'closed' }) // the server goes away mid-pass
        }
      }
    })
    await h.scheduler.start()
    await warm(h)
    h.sizes.set('example_lora.safetensors', 1 * GIB)
    h.fakes[0].stats.ramFreeGiB = 5 // enough for the LoRA, not for a cold load of 16 GiB
    armed = true
    const id = h.submit({ count: 1, settings: makeSettings({ loras: [{ file: 'example_lora.safetensors', strength: 1, triggers: [] }] }) }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(id).state).toBe('waiting')
    expect(h.job(id).waitReason).toMatch(/needs 17\.0 GiB free WSL RAM, has 5\.0/)
    expect(h.fakes[0].log.queued.length).toBe(1) // only the warm-up job
  })

  it('reads free RAM again before a cold send, after the pass awaited file sizes', async () => {
    let h: Harness | undefined
    h = harness({
      servers: [{ name: 'only', ramFreeGiB: 40 }],
      fileSizeHook: (file) => {
        if (file === 'fresh_diffusion.safetensors' && h) h.fakes[0].stats.ramFreeGiB = 5 // another program loads
      }
    })
    await h.scheduler.start()
    const id = h.submit({ count: 1, settings: makeSettings({ models: { diffusion: 'fresh_diffusion.safetensors', textEncoder: 'example_te.safetensors' } }) }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(id).state).toBe('waiting')
    expect(h.job(id).waitReason).toMatch(/needs 28\.0 GiB free WSL RAM, has 5\.0/)
    expect(h.fakes[0].log.queued).toEqual([])
  })
})

describe('2: quitting while a result is being filed', () => {
  it('changes no job after the final flush, and stop() waits for the collect in flight', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    const id = h.submit({ count: 1 }).jobIds[0]
    await waitState(h, id, 'queued')
    let addStarted = false
    let addSettled = false
    h.library.add = () => {
      addStarted = true
      return new Promise((_res, rej) =>
        setTimeout(() => {
          addSettled = true
          rej(new Error('database is not open')) // the library was closed under it
        }, 60)
      )
    }
    h.fakes[0].startNext()
    h.fakes[0].finishRunning()
    await waitFor(() => addStarted, 4000, 'filing started')
    await h.scheduler.stop()
    expect(addSettled).toBe(true)
    await new Promise((r) => setTimeout(r, 40))
    expect(h.job(id).state).toBe('collecting') // not failed by the closed library
    const saved = JSON.parse(readFileSync(join(h.appData, 'jobs.json'), 'utf8'))
    expect(saved.jobs.find((j: { id: string }) => j.id === id).state).toBe('collecting')
    // and the next start files it
    const h2 = restart(h)
    await h2.scheduler.start()
    await waitState(h2, id, 'done')
    expect(h2.library.has(id)).toBe(true)
  })
})

describe('2b: nothing is written after the final flush', () => {
  it('leaves jobs.json as stop() wrote it', async () => {
    const h = harness({ servers: [{ name: 'only' }] })
    await h.scheduler.start()
    h.submit({ count: 1 })
    await h.scheduler.stop()
    const file = join(h.appData, 'jobs.json')
    const before = readFileSync(file, 'utf8')
    h.submit({ count: 2 })
    await new Promise((r) => setTimeout(r, 300))
    expect(readFileSync(file, 'utf8')).toBe(before)
  })
})

describe('3 and 4: reservations survive a restart of Studio', () => {
  it('keeps the RAM of a load that may be in progress set aside after a restart', async () => {
    const h1 = harness({ servers: TWO })
    await h1.scheduler.start()
    const a = h1.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(h1, a, 'queued')
    const h2 = restart(h1, { servers: TWO })
    await h2.scheduler.start()
    expect(h2.job(a).state).toBe('queued')
    const b = h2.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h2.scheduler.refresh()
    expect(h2.job(b).state).toBe('waiting')
    expect(h2.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 23\.0/) // 17 GiB: the variant's figure
  })

  it('keeps stops (and their RAM) across a restart and goes on retrying them', async () => {
    const h1 = harness({ servers: TWO })
    await h1.scheduler.start()
    const a = h1.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(h1, a, 'queued')
    h1.fakes[0].startNext()
    await waitState(h1, a, 'running')
    h1.fakes[0].failStops = true
    await h1.scheduler.cancel(a)
    const h2 = restart(h1, { servers: TWO })
    const saved = JSON.parse(readFileSync(join(h2.appData, 'jobs.json'), 'utf8'))
    expect(saved.stops).toMatchObject([{ serverId: 'test:fast', jobId: a, gib: 16 }])
    await h2.scheduler.start()
    const b = h2.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h2.scheduler.refresh()
    expect(h2.job(b).state).toBe('waiting')
    expect(h2.job(b).waitReason).toMatch(/has 24\.0/)
    h2.fakes[0].failStops = false
    await h2.scheduler.refresh() // interrupted now
    await h2.scheduler.refresh() // a fresh /queue shows it gone
    await waitState(h2, b, 'queued')
  })
})

describe('6: an abandoned prompt id keeps the RAM until its POST cannot land any more', () => {
  it('moves the job\'s reservation onto the stop and keeps it for the grace time', async () => {
    let t = Date.now()
    const h = harness({ servers: [{ name: 'fast', ramFreeGiB: 50 }, { name: 'slow', ramFreeGiB: 50 }], now: () => t })
    await h.scheduler.start()
    h.fakes[0].rejectNext = new ComfyHttpError('No answer from http://fast.test/prompt after 10 s.', 0, null)
    const a = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitFor(() => /did not answer/.test(h.job(a).waitReason ?? ''), 4000, 'no answer')
    for (let n = 0; n < 6 && h.fakes[0].log.queued.length === 0; n++) await h.scheduler.refresh()
    await waitFor(() => h.fakes[0].log.queued.length === 1, 4000, 'sent again')
    await waitState(h, a, 'queued')
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/slow needs 28\.0 GiB free WSL RAM, has 18\.0/) // 50 - 16 (new) - 16 (old id)
    t += 10_000 + 2 * 600_000 + 1 // POST timeout + two polls of the harness
    await h.scheduler.refresh()
    await h.scheduler.refresh()
    await waitState(h, b, 'queued')
  })
})

describe('7: which servers share RAM', () => {
  it('puts every WSL distro and every loopback server in one pool; other hosts stay apart', () => {
    expect(hostKey('http://192.168.1.5:8188', 'Ubuntu-24.04')).toBe('wsl')
    expect(hostKey('http://127.0.0.1:8189', 'Debian')).toBe('wsl')
    expect(hostKey('http://localhost:8188')).toBe('wsl')
    expect(hostKey('http://127.0.0.2:8188')).toBe('wsl')
    const wsl = (url: string, d = 'Ubuntu-24.04'): { url: string; wslDistro: string } => ({ url, wslDistro: d })
    expect(sameMachine(wsl('http://192.168.1.5:8188'), wsl('http://127.0.0.1:8189'))).toBe(true)
    expect(sameMachine(wsl('http://127.0.0.1:8188'), wsl('http://172.20.0.2:8189', 'Debian'))).toBe(true) // one VM
    expect(sameMachine({ url: 'http://[::1]:8188' }, wsl('http://172.20.0.2:8189'))).toBe(true)
    expect(sameMachine({ url: 'http://10.0.0.2:8188' }, { url: 'http://10.0.0.3:8188' })).toBe(false)
    expect(sameMachine({ url: 'http://10.0.0.2:8188' }, wsl('http://10.0.0.2:8188'))).toBe(false)
  })
})

describe('8: a reservation of an offline server is named in the reason', () => {
  it('says how much is set aside for which offline server', async () => {
    const h = harness({ servers: TWO })
    await h.scheduler.start()
    const a = h.submit({ count: 1, gpu: 'test:fast' }).jobIds[0]
    await waitState(h, a, 'queued')
    h.fakes[0].online = false
    await h.scheduler.refresh()
    const b = h.submit({ count: 1, settings: OTHER }).jobIds[0]
    await h.scheduler.refresh()
    expect(h.job(b).state).toBe('waiting')
    expect(h.job(b).waitReason).toMatch(/16\.0 GiB is still set aside for fast, which is offline: cancel its jobs to release it/)
  })
})

describe('9: pictures written just before a crash are not filed twice', () => {
  it('rebuilds the library index at start when jobs were collecting', async () => {
    const h1 = harness({ servers: [{ name: 'only' }] })
    await h1.scheduler.start()
    const id = h1.submit({ count: 1 }).jobIds[0]
    await waitState(h1, id, 'queued')
    h1.fakes[0].startNext()
    h1.fakes[0].finishRunning()
    await waitState(h1, id, 'done')
    h1.close(true)
    open.splice(open.indexOf(h1), 1)
    // as if the app died after writing the files but before the index and jobs.json said so
    const file = join(h1.appData, 'jobs.json')
    const saved = JSON.parse(readFileSync(file, 'utf8'))
    saved.jobs[0].state = 'collecting'
    saved.jobs[0].resultIds = []
    writeFileSync(file, JSON.stringify(saved))
    const { DatabaseSync } = await import('node:sqlite')
    const db = new DatabaseSync(join(h1.appData, 'library.sqlite'))
    db.exec('DELETE FROM items; DELETE FROM tags;')
    db.close()
    h1.fakes[0].log.fetched.length = 0
    const h2 = harness({ servers: [{ name: 'only' }], fakes: h1.fakes, dirs: { root: h1.root, appData: h1.appData } })
    await h2.scheduler.start()
    await waitState(h2, id, 'done')
    expect(h2.job(id).resultIds).toEqual([`${id}-1`])
    expect(h1.fakes[0].log.fetched).toEqual([])
    const lib = join(h1.root, 'studio', 'Library')
    const pngs = readdirSync(lib, { recursive: true }).filter((f) => String(f).endsWith('.png'))
    expect(pngs.length).toBe(1)
  })
})

describe('a job that can never fit', () => {
  it('fails at once when its need is more than the machine has in all', async () => {
    const h = harness({ servers: TWO })
    await h.scheduler.start()
    h.sizes.set('huge_diffusion.safetensors', 90 * GIB)
    const id = h.submit({ count: 1, settings: makeSettings({ models: { diffusion: 'huge_diffusion.safetensors', textEncoder: 'example_te.safetensors' } }) }).jobIds[0]
    await waitState(h, id, 'failed')
    expect(h.job(id).error).toMatch(/Needs 110\.0 GiB of WSL RAM \(models \+ 12 GiB margin\), more than the server's machine has in all \(96\.0 GiB\)/)
  })
})
