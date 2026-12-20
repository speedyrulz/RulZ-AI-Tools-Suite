import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { newState, readWorkflow, type RunState } from '@shared/flow/run'
import type { CatalogApp, InstalledInfo } from '@shared/types'
import { Flow, type FlowOptions } from '../../src/main/flow'
import { getFetch, setFetch } from '../../src/main/github'
import { Store } from '../../src/main/store'
import type { RunnerInfo } from '../../src/runner/lock'
import { only } from './world'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))
const { AppManager } = await import('../../src/main/apps')

let dir: string
let runner: RunnerInfo | 'unknown' | null
let starts: string[][]
let busy: Set<string>
const installed: Record<string, Partial<InstalledInfo> | undefined> = {}
const APPS: Record<string, Partial<CatalogApp>> = {
  crawler: { name: 'Crawler', jobs: { file: 'jobs.json', module: 'crawl.jobs', python: '.venv\\Scripts\\python.exe', kinds: ['crawl', 'caption'] } },
  preparer: { name: 'Preparer' }
}
const WORK = { name: 'mira', steps: (only('1-collect', '3-prepare') as { steps: unknown[] }).steps }

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-flow-launcher-'))
  runner = null
  starts = []
  busy = new Set()
  for (const k of Object.keys(installed)) delete installed[k]
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

/** A launcher whose runner answers as soon as it is started. */
function flow(more: Partial<FlowOptions> = {}): Flow {
  return new Flow({
    userData: join(dir, 'data'), program: 'x', runner: 'y', installed: (id) => installed[id] as InstalledInfo | undefined, isBusy: (id) => busy.has(id),
    findApp: (id) => APPS[id] as CatalogApp | undefined, ask: () => Promise.resolve(runner),
    start: (args) => {
      starts.push(args)
      runner = { pid: 1, version: '1', folder: args[3], apps: ['crawler', 'preparer'] }
      return { exited: new Promise(() => undefined) }
    },
    ...more
  })
}
const json = (...names: string[]): unknown => JSON.parse(readFileSync(join(...names), 'utf8'))
const waiting = (folder: string): string[] => readdirSync(join(folder, 'requests'))
function setState(folder: string, change: (s: RunState) => void): void {
  const s = newState(readWorkflow(json(folder, 'workflow.json'))!)
  change(s)
  writeFileSync(join(folder, 'state.json'), JSON.stringify(s))
}

describe('a new workflow', () => {
  it('gets its own folder, with what the user agreed to', async () => {
    installed.crawler = { version: 'v1.2.0' }
    const f = flow({ now: () => 5 })
    const folder = await f.create(join(dir, 'runs'), WORK)
    expect(folder).toBe(join(dir, 'runs', 'mira'))
    expect(readWorkflow(json(folder, 'workflow.json'))).toMatchObject({ name: 'mira', steps: [{ id: '1-collect' }, { id: '3-prepare' }] })
    expect(json(folder, 'approval.json')).toEqual({ version: 1, at: 5, apps: { crawler: 'v1.2.0', preparer: null } })
    expect(await f.runs()).toEqual([folder])
    await expect(f.create(join(dir, 'runs'), WORK)).rejects.toThrow(/already a folder/)
    await expect(f.create(join(dir, 'runs'), { ...WORK, name: '..' })).rejects.toThrow(/does not fit/)
    await expect(f.create('relative', WORK)).rejects.toThrow(/cannot be kept/)
    expect(existsSync('relative')).toBe(false)
  })

  it('is never lost from the list when two are made at once', async () => {
    const f = flow()
    const made = await Promise.all(['a', 'b', 'c', 'd'].map((name) => f.create(dir, { ...WORK, name })))
    expect(await f.runs()).toEqual(made)
  })

  it('keeps a damaged list beside the new one', async () => {
    mkdirSync(join(dir, 'data', 'flow'), { recursive: true })
    writeFileSync(join(dir, 'data', 'flow', 'runs.json'), '{"version":1,"fol')
    const f = flow()
    const folder = await f.create(dir, WORK)
    expect(await f.runs()).toEqual([folder])
    expect(readFileSync(join(dir, 'data', 'flow', 'runs.json.damaged'), 'utf8')).toBe('{"version":1,"fol')
  })
})

describe('a request', () => {
  it('starts a runner when none is alive, and only then', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    expect(await f.send(folder, { request: 'start' })).toBeNull()
    expect(starts).toEqual([['--data', join(dir, 'data'), '--folder', folder]])
    expect(await f.send(folder, { request: 'pause' })).toBeNull()
    expect(starts).toHaveLength(1)
    expect(waiting(folder)).toHaveLength(2)
    expect(waiting(folder).map((n) => json(folder, 'requests', n))).toEqual([{ request: 'start' }, { request: 'pause' }])
  })

  it('is refused while another workflow runs, a runner does not say which, or the launcher is being updated', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    runner = { pid: 1, version: '1', folder: 'D:\\other', apps: [] }
    expect(await f.send(folder, { request: 'start' })).toMatch(/Another workflow is running in D:\\other/)
    expect(await f.send(folder, { request: 'stop' })).toMatch(/Another workflow is running/)
    runner = 'unknown'
    expect(await f.send(folder, { request: 'start' })).toMatch(/does not answer/)
    runner = null
    f.hold(true)
    expect(await f.send(folder, { request: 'start' })).toMatch(/launcher is being updated/)
    expect([starts, waiting(folder)]).toEqual([[], []])
    f.hold(false)
    expect(await f.send(folder, { request: 'start' })).toBeNull()
  })

  it('is refused while an app of the workflow is being changed', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    busy.add('preparer')
    expect(await f.send(folder, { request: 'start' })).toMatch(/^Wait until Preparer is installed, updated or removed/)
    expect([starts, waiting(folder)]).toEqual([[], []])
    expect(await f.blocks('crawler')).toBeNull()
  })

  it('is taken back when the runner does not start', async () => {
    let code: number | null = 3
    const f = flow({ start: () => ({ exited: Promise.resolve(code) }) })
    const folder = await f.create(dir, WORK)
    expect(await f.send(folder, { request: 'start' })).toMatch(/damaged, or from a newer version/)
    code = null
    expect(await f.send(folder, { request: 'start' })).toMatch(/could not be started/)
    expect(waiting(folder)).toEqual([])
    expect(await f.blocks('crawler')).toBeNull()
    // one that is through already did its work
    code = 0
    expect(await f.send(folder, { request: 'close' })).toBeNull()
  })

  it('never takes the runner of another folder for its own', async () => {
    const other = { pid: 1, version: '1', folder: 'D:\\other', apps: [] }
    // it comes between the first look and the second, or wins the pipe while this one starts
    for (const late of [1, 3]) {
      let asked = 0
      const f = flow({ ask: () => Promise.resolve(asked++ < late ? null : other), start: () => ({ exited: new Promise(() => undefined) }) })
      const folder = await f.create(join(dir, String(late)), WORK)
      expect(await f.send(folder, { request: 'start' })).toBe('Another workflow is running in D:\\other. Stop or close it first.')
      expect(waiting(folder)).toEqual([])
      expect(await f.running()).not.toBe('mira')
    }
  })

  it('is taken back when anything goes wrong after it was written', async () => {
    const f = flow({
      start: () => {
        throw new Error('no such program')
      }
    })
    const folder = await f.create(dir, WORK)
    expect(await f.send(folder, { request: 'start' })).toBe('The workflow could not be reached: no such program')
    expect(waiting(folder)).toEqual([])
  })

  it('leaves the list of apps alone while its runner reads it', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    expect(await f.send(folder, { request: 'start' })).toBeNull()
    const file = join(dir, 'data', 'flow', 'apps.json')
    writeFileSync(file, 'as it was')
    expect(await f.send(folder, { request: 'pause' })).toBeNull()
    expect(readFileSync(file, 'utf8')).toBe('as it was')
  })

  it('has arrived when the started runner found the pipe taken by one at work here, or the request gone', async () => {
    const make = async (name: string, taken: boolean, here: boolean): Promise<string | null> => {
      let asked = 0
      let folder = ''
      const f = flow({
        ask: () => Promise.resolve(here && asked++ > 1 ? { pid: 1, version: '1', folder, apps: [] } : null),
        start: () => {
          if (taken) for (const n of waiting(folder)) rmSync(join(folder, 'requests', n))
          return { exited: Promise.resolve(4) }
        }
      })
      folder = await f.create(join(dir, name), WORK)
      return f.send(folder, { request: 'start' })
    }
    expect(await make('a', false, true)).toBeNull()
    expect(await make('b', true, false)).toBeNull()
    expect(await make('c', false, false)).toBe('Another workflow is still running.')
  })

  it('waits for an interrupted workflow to be settled, which is always possible', async () => {
    const f = flow()
    const first = await f.create(join(dir, 'a'), { ...WORK, name: 'first' })
    const second = await f.create(join(dir, 'b'), { ...WORK, name: 'second' })
    setState(first, (s) => (s.status = 'working'))
    setState(second, (s) => (s.status = 'working'))
    expect(await f.send(second, { request: 'resume' })).toBe('The workflow first was interrupted. Resume, stop or close it first.')
    expect(await f.send(first, { request: 'close' })).toBeNull()
    runner = null
    setState(first, (s) => (s.status = 'closed'))
    expect(await f.send(second, { request: 'resume' })).toBeNull()
  })

  it('waits for one that may still have a long job too', async () => {
    const f = flow()
    const first = await f.create(join(dir, 'a'), { ...WORK, name: 'first' })
    const second = await f.create(join(dir, 'b'), { ...WORK, name: 'second' })
    setState(first, (s) => {
      s.status = 'failed'
      Object.assign(s.steps['1-collect'], { state: 'failed', attempt: 1, out: 'steps/1-collect' })
    })
    mkdirSync(join(first, 'steps', '1-collect'), { recursive: true })
    const job = { contract: 1, key: 'rulz-flow-9f3a51c27be04d18', state: 'started', programs: [], rentals: [] }
    for (const text of ['{', JSON.stringify(job)]) {
      writeFileSync(join(first, 'steps', '1-collect', 'job.json'), text)
      expect(await f.send(second, { request: 'start' })).toMatch(/^The workflow first may still have something running/)
    }
    writeFileSync(join(first, 'steps', '1-collect', 'job.json'), JSON.stringify({ ...job, state: 'ended' }))
    expect(await f.send(second, { request: 'start' })).toBeNull()
    // one that was closed anyway is in nobody's way
    runner = null
    writeFileSync(join(first, 'steps', '1-collect', 'job.json'), '{')
    const closed = json(first, 'state.json') as RunState
    writeFileSync(join(first, 'state.json'), JSON.stringify({ ...closed, status: 'closed' }))
    expect(await f.send(second, { request: 'start' })).toBeNull()
  })

  it('does nothing in a folder without a workflow', async () => {
    expect(await flow().send(dir, { request: 'start' })).toMatch(/no workflow in this folder/)
  })

  it('tells the runner how each app is started, or why it cannot be', async () => {
    const f = flow()
    const folder = await f.create(dir, WORK)
    const app = async (): Promise<unknown> => {
      runner = null
      expect(await f.send(folder, { request: 'start' })).toBeNull()
      return (json(dir, 'data', 'flow', 'apps.json') as { apps: Record<string, unknown> }).apps.crawler
    }
    expect(await app()).toEqual({ name: 'Crawler', problem: 'Install Crawler first.' })
    expect((json(dir, 'data', 'flow', 'apps.json') as { apps: Record<string, unknown> }).apps.preparer).toEqual({
      name: 'Preparer', problem: 'Preparer cannot do a step of a workflow yet.'
    })
    installed.crawler = { dir, version: 'v1', needsSetup: true }
    expect(await app()).toMatchObject({ problem: expect.stringMatching(/Repair it first/) as string })
    installed.crawler.needsSetup = false
    expect(await app()).toMatchObject({ problem: 'Update Crawler first.' })
    writeFileSync(join(dir, 'jobs.json'), JSON.stringify({ version: 2, kinds: ['crawl'] }))
    expect(await app()).toMatchObject({ problem: 'Update RulZ AI Tools Suite first.' })
    // (only the kinds that both the app and the launcher know)
    writeFileSync(join(dir, 'jobs.json'), JSON.stringify({ version: 1, kinds: ['crawl', 'dance'] }))
    expect(await app()).toEqual({
      name: 'Crawler', dir, program: join(dir, '.venv\\Scripts\\python.exe'), args: ['-m', 'crawl.jobs'], kinds: ['crawl'], version: 'v1'
    })
  })
})

describe('an app that a workflow uses', () => {
  it('is blocked from the click on, and while the runner is alive', async () => {
    let answer: (x: null) => void = () => undefined
    const f = flow()
    const folder = await f.create(dir, WORK)
    const slow = flow({ ask: () => new Promise((r) => (answer = r)) })
    const sent = slow.send(folder, { request: 'start' })
    await new Promise((r) => setTimeout(r, 50))
    expect(await slow.blocks('crawler')).toBe('The workflow mira is running and uses Crawler. Stop it or wait until it is finished, then try again.')
    expect(await slow.running()).toBe('mira')
    answer(null)
    void sent
    runner = { pid: 1, version: '1', folder, apps: ['crawler'] }
    expect(await f.blocks('crawler')).toMatch(/^The workflow mira is running/)
    expect(await f.blocks('preparer')).toBeNull()
    expect(await f.running()).toBe('mira')
    runner = 'unknown'
    expect(await f.blocks('preparer')).toMatch(/^A workflow is running and uses Preparer/)
    expect(await f.running()).toBe('')
    runner = null
    expect([await f.blocks('crawler'), await f.running()]).toEqual([null, null])
  })

  const ID = 'image-organizer'
  const release = (v: string): object => ({
    tag_name: `${ID}-${v}`, name: v, published_at: '2026-12-01T00:00:00Z', prerelease: false, draft: false, html_url: 'https://example.test/', body: '',
    assets: [{ name: `RulZ-Image-Organizer-${v}-win64.zip`, size: 5, browser_download_url: `https://example.test/${v}.zip` }]
  })
  async function manager(workflowBlocks?: (id: string) => Promise<string | null>): Promise<InstanceType<typeof AppManager>> {
    const store = new Store(join(dir, 'store'))
    await store.init()
    const info: InstalledInfo = {
      dir: join(dir, 'app'), launchPath: join(dir, 'app', 'x.exe'), launchArgs: [], version: 'v1.2.0', method: 'zip', managed: true,
      installedAt: '2026-11-13T00:00:00.000Z', shortcuts: { desktop: null, startMenu: null }, components: [], needsSetup: false
    }
    await store.setInstalled(ID, info)
    await store.setInstalled('rulz-trainer', { ...info, dir: join(dir, 'trainer') })
    const at = { catalogDir: join(dir, 'catalog'), downloadsDir: join(dir, 'downloads'), iconsDir: join(dir, 'icons') }
    return new AppManager({ store, ...at, emitApps: () => undefined, emitJob: () => undefined, emitLog: () => undefined, ...(workflowBlocks ? { workflowBlocks } : {}) })
  }

  it('is not updated, repaired or removed, and is marked as being changed while that is asked', async () => {
    const asked: [string, boolean][] = []
    const m = await manager((id) => {
      asked.push([id, m.isBusy(id)])
      return Promise.resolve(`${id} is in use`)
    })
    await expect(m.update(ID)).rejects.toThrow(`${ID} is in use`)
    const original = getFetch()
    setFetch((url) => Promise.resolve(new Response(JSON.stringify(url.includes('/releases?') ? ['v1.2.0', 'v1.1.0'].map(release) : []))))
    await m.installVersion(ID, `${ID}-v1.1.0`).then(() => expect.unreachable(), (e: Error) => expect(e.message).toBe(`${ID} is in use`))
    setFetch(original)
    await expect(m.repair(ID)).rejects.toThrow(`${ID} is in use`)
    await expect(m.repair('rulz-trainer')).rejects.toThrow('rulz-trainer is in use')
    await expect(m.uninstall(ID)).rejects.toThrow(`${ID} is in use`)
    expect(asked).toEqual([[ID, true], [ID, true], [ID, true], ['rulz-trainer', true], [ID, true]])
    expect([m.isBusy(ID), m.isBusy('rulz-trainer')]).toEqual([false, false])
  })

  it('is never both changed and used: whoever comes second is refused', async () => {
    const apps: { m?: InstanceType<typeof AppManager> } = {}
    APPS[ID] = { name: 'Organizer' }
    const f = flow({ isBusy: (id) => apps.m!.isBusy(id) })
    const steps = WORK.steps.map((s) => ({ ...(s as object), app: ID }))
    const folder = await f.create(dir, { name: 'both', steps })
    // the app first: asked right after it was marked, so the workflow sees the mark
    let sent: Promise<string | null> = Promise.resolve(null)
    apps.m = await manager(async (id) => {
      sent = f.send(folder, { request: 'start' })
      await sent
      return (await f.blocks(id)) ?? 'the test ends here'
    })
    await expect(apps.m.uninstall(ID)).rejects.toThrow('the test ends here')
    expect(await sent).toMatch(/^Wait until Organizer is installed/)
    // the workflow first
    apps.m = await manager((id) => f.blocks(id))
    expect(await f.send(folder, { request: 'start' })).toBeNull()
    await expect(apps.m.uninstall(ID)).rejects.toThrow(/^The workflow both is running and uses Organizer/)
    delete APPS[ID]
  })
})

describe('the update of the launcher itself', () => {
  it('waits for a running workflow, asked before the download', async () => {
    const { busyReason, installSelfUpdate } = await import('../../src/main/selfUpdate')
    expect(busyReason([], null)).toBeNull()
    expect(busyReason([], '')).toMatch(/^A workflow is still running/)
    expect(busyReason(['X'], 'mira')).toMatch(/^X is still being installed/)
    const original = getFetch()
    const fetched = vi.fn(() => Promise.resolve(new Response('')))
    setFetch(fetched)
    try {
      const u = { version: '9.9.9', tag: 'v9.9.9', size: 1, url: 'https://x/setup.exe', notesUrl: '' }
      await expect(installSelfUpdate(u, () => undefined, () => [], () => Promise.resolve('mira'))).rejects.toThrow(/^The workflow mira is still running/)
      expect(fetched).not.toHaveBeenCalled()
    } finally {
      setFetch(original)
    }
  })
})
