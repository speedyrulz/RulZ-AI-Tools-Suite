import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { newState, readWorkflow } from '@shared/flow/run'
import type { CatalogApp, InstalledInfo } from '@shared/types'
import { Flow, type FlowOptions } from '../src/main/flow'
import type { RunnerInfo } from '../src/runner/lock'
import type { Proc } from '../src/runner/processes'
import { only } from './flow/world'

// What a workflow keeps the launcher from doing, and the other way round, as fixed after the review of stage 3: a stop or
// close only goes past Clean up or a restore when its runner is alive, programs that may still run after a stop that was
// not certain keep guarding their app, an app's `options` is a use of the app, and an app Stop holds workflows.

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
const { AppManager } = await import('../src/main/apps')
const { Store } = await import('../src/main/store')

let dir = ''
let runner: RunnerInfo | 'unknown' | null
let held: Set<string>
let starts: string[][]
const APPS: Record<string, Partial<CatalogApp>> = { crawler: { name: 'Crawler' }, preparer: { name: 'Preparer' } }
const WORK = { name: 'mira', steps: (only('1-collect', '3-prepare') as { steps: unknown[] }).steps }
const HELD = 'Wait until the launcher has finished cleaning up, restoring settings or stopping the app, then try again.'

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-flowguard2-'))
  runner = null
  held = new Set()
  starts = []
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

function flow(more: Partial<FlowOptions> = {}): Flow {
  return new Flow({
    userData: join(dir, 'data'), program: 'x', runner: 'y', installed: () => ({}) as InstalledInfo, isBusy: () => false,
    isHeld: (id) => held.has(id), findApp: (id) => APPS[id] as CatalogApp | undefined, ask: () => Promise.resolve(runner),
    start: (args) => {
      starts.push(args)
      runner = { pid: 1, version: '1', folder: args[3], apps: ['crawler', 'preparer'] }
      return { exited: new Promise(() => undefined) }
    },
    list: async () => [],
    ...more
  })
}

describe('a stop or close while Clean up or a restore holds the app', () => {
  it('goes to a runner alive for this folder', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    runner = { pid: 1, version: '1', folder, apps: ['crawler', 'preparer'] }
    held.add('crawler')
    expect(await f.send(folder, { request: 'stop' })).toBeNull()
    expect(await f.send(folder, { request: 'close' })).toBeNull()
    expect(await f.send(folder, { request: 'resume' })).toBe(HELD)
    expect(starts).toEqual([])
  })

  it('starts no runner when none is alive: that one might start the app', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    held.add('preparer')
    expect(await f.send(folder, { request: 'stop' })).toBe(HELD)
    expect(await f.send(folder, { request: 'close' })).toBe(HELD)
    expect(starts).toEqual([])
    held.clear()
    expect(await f.send(folder, { request: 'stop' })).toBeNull()
    expect(starts).toHaveLength(1)
  })
})

describe('programs that may still run after a stop that was not certain', () => {
  const T = Date.parse('2026-12-21T10:00:00.000Z')
  const proc = (over: Partial<Proc> = {}): Proc => ({ pid: 4242, ppid: 1, path: 'D:\\apps\\crawler\\.venv\\Scripts\\python.exe', created: '2026-12-21T10:00:00.4000000Z', marked: false, ...over })

  async function leftOver(programs: object[], status = 'closed'): Promise<string> {
    const folder = await flow().create(dir, WORK)
    const w = readWorkflow(JSON.parse(readFileSync(join(folder, 'workflow.json'), 'utf8')))!
    const s = newState(w)
    s.status = status as never
    s.steps['1-collect'] = { ...s.steps['1-collect'], state: 'failed', attempt: 1, out: 'steps/1-collect', unsure: { after: 'close', at: T, programs: programs as never } }
    writeFileSync(join(folder, 'state.json'), JSON.stringify(s))
    return folder
  }
  const one = { pid: 4242, program: 'python.exe', startedAt: T, longJob: false }

  it('keep guarding their app while one of them is still there: same id, start time and file name', async () => {
    await leftOver([one])
    const f = flow({ list: async () => [proc()] })
    expect(await f.blocks('crawler')).toBe(
      'Programs of the workflow mira may still be running and use Crawler (python.exe, process 4242). Wait until they have ended, or end them, then try again.'
    )
    // (another app of the same workflow is free)
    expect(await f.blocks('preparer')).toBeNull()
  })

  it('never by the process id alone', async () => {
    await leftOver([one])
    for (const p of [proc({ path: 'C:\\Games\\game.exe' }), proc({ created: '2026-12-21T11:00:00.0000000Z' }), proc({ pid: 99 }), proc({ path: '', created: '' })]) {
      expect(await flow({ list: async () => [p] }).blocks('crawler'), JSON.stringify(p)).toBeNull()
    }
    // with no start time saved, the file name must fit
    rmSync(dir, { recursive: true, force: true })
    dir = mkdtempSync(join(tmpdir(), 'rulz-flowguard2-'))
    await leftOver([{ ...one, startedAt: null }])
    expect(await flow({ list: async () => [proc({ created: '' })] }).blocks('crawler')).toMatch(/^Programs of the workflow mira/)
    expect(await flow({ list: async () => [proc({ path: 'C:\\x\\other.exe' })] }).blocks('crawler')).toBeNull()
  })

  it('guard their app when the running programs cannot be listed', async () => {
    await leftOver([one])
    expect(await flow({ list: async () => null }).blocks('crawler')).toBe(
      'Programs of the workflow mira may still be running and use Crawler, and the running programs cannot be listed. Try again in a moment.'
    )
  })

  it('do not list the programs at all when no run has such a step', async () => {
    await flow().create(dir, WORK)
    let listed = 0
    const f = flow({
      list: async () => {
        listed++
        return []
      }
    })
    expect(await f.blocks('crawler')).toBeNull()
    expect(listed).toBe(0)
  })
})

describe("an app's options", () => {
  it('mark the app while they run: nothing changes it meanwhile', async () => {
    const f = flow()
    let during: string | null = null
    const r = await f.withApp('crawler', async () => {
      during = await f.blocks('crawler')
      return 'answer'
    })
    expect(r).toEqual({ ok: 'answer' })
    expect(during).toBe('The Workflows window is asking Crawler for its saved choices. Try again in a moment.')
    expect(await f.blocks('crawler')).toBeNull()
  })

  it('are refused while the app is changed, held or stopped, asked after the mark', async () => {
    const order: string[] = []
    const seen: Promise<string | null>[] = []
    const f: Flow = flow({
      isBusy: (id) => {
        order.push(`busy ${id}`)
        // (the mark is there already when the question is asked: a change that begins now sees it)
        seen.push(f.blocks(id))
        return false
      },
      isHeld: (id) => held.has(id)
    })
    held.add('crawler')
    const work = vi.fn(async () => 1)
    expect(await f.withApp('crawler', work)).toEqual({ error: HELD })
    expect(work).not.toHaveBeenCalled()
    const g = flow({ isBusy: () => true })
    expect(await g.withApp('crawler', work)).toEqual({ error: 'Wait until Crawler is installed, updated or removed, then try again.' })
    expect(order).toEqual(['busy crawler'])
    expect(await Promise.all(seen)).toEqual(['The Workflows window is asking Crawler for its saved choices. Try again in a moment.'])
  })
})

describe('an app Stop', () => {
  it('holds workflows of the app while it is under way', async () => {
    const store = new Store(join(dir, 'store'))
    await store.init()
    let answer: (v: string | null) => void = () => undefined
    let asked = false
    const m = new AppManager({
      store, catalogDir: join(dir, 'catalog'), downloadsDir: join(dir, 'downloads'), iconsDir: join(dir, 'icons'),
      emitApps: () => undefined, emitJob: () => undefined, emitLog: () => undefined,
      workflowBlocks: () => {
        asked = true
        return new Promise((r) => (answer = r))
      }
    })
    expect(m.holdsWorkflows('rulz-trainer')).toBe(false)
    const stopping = m.stop('rulz-trainer').catch((e: Error) => e.message)
    // (marked at once, before the question whether a workflow uses it)
    expect(m.holdsWorkflows('rulz-trainer')).toBe(true)
    expect(m.holdsWorkflows('other')).toBe(false)
    await vi.waitFor(() => expect(asked).toBe(true))
    expect(m.holdsWorkflows('rulz-trainer')).toBe(true)
    answer('in use')
    expect(await stopping).toBe('in use')
    await new Promise((r) => setImmediate(r))
    expect(m.holdsWorkflows('rulz-trainer')).toBe(false)
  })
})
