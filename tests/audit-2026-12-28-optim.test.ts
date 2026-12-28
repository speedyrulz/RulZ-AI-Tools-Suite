// Audit 2026-12-28 (optimizations): work the launcher does not do again when nothing changed, a long README that is laid
// out in parts, and what a removed field must not break.
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Obj } from '@shared/flow/contract'
import type { RowMachine } from '@shared/flow/window'
import { CatalogCache } from '../src/main/catalogCache'
import { clearEtags, etagSnapshot, getFetch, headCommit, loadEtags, setFetch } from '../src/main/github'
import type { RunnerInfo } from '../src/runner/lock'
import { makeRun, picture, tempDir, type TestRun } from './flowMainRun'
import { tinyPage, TinyElement } from './tinyPage'

/** The files that were looked at, and the run folders whose id was worked out. */
const seen = vi.hoisted(() => ({ stats: [] as string[], ids: [] as string[] }))
vi.mock('node:fs/promises', async (original) => {
  const real = await original<typeof import('node:fs/promises')>()
  return { ...real, stat: (path: string, ...rest: []) => (seen.stats.push(String(path)), real.stat(path, ...rest)) }
})
vi.mock('../src/runner/files', async (original) => {
  const real = await original<typeof import('../src/runner/files')>()
  return { ...real, runIdOf: (folder: string) => (seen.ids.push(folder), real.runIdOf(folder)) }
})

const { itemsOf, loadRun, ResultCache, RunCache, runIdOf } = await import('../src/main/flowFiles')
const { FlowService } = await import('../src/main/flowService')
const { FlowSettingsStore } = await import('../src/main/flowSettings')
const { FlowWatch } = await import('../src/main/flowWatch')
type Change = import('../src/main/flowWatch').Change

let dir = ''
beforeEach(() => {
  dir = tempDir('rulz-optim-')
  seen.stats = []
  seen.ids = []
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

/** The names the type check does not follow: this file is checked without the browser's types. */
const load = (file: string): Promise<Record<string, any>> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

describe('the watch of the runs', () => {
  let runs: TestRun[]
  let now: number
  let alive: RunnerInfo | 'unknown' | null
  let told: Change[]
  let fire: Map<string, () => void>
  let settled: (folder: string) => Promise<boolean>
  let watch: InstanceType<typeof FlowWatch>

  const save = (run: TestRun, status: TestRun['state']['status']): void => {
    run.state.status = status
    run.save()
  }
  /** How often the files of a run were looked at since the last question. */
  const looked = (run: TestRun): number => {
    const n = seen.stats.filter((p) => p.startsWith(run.folder)).length
    seen.stats = []
    return n
  }
  const works = (run: TestRun): RunnerInfo => ({ folder: run.folder, apps: [] }) as unknown as RunnerInfo

  beforeEach(async () => {
    runs = ['old', 'other'].map((n) => makeRun(join(dir, 'runs'), n))
    save(runs[1], 'failed')
    now = 0
    alive = null
    told = []
    fire = new Map()
    // (as FlowService says it, without its own looks at the files)
    settled = async (folder) => JSON.parse(readFileSync(join(folder, 'state.json'), 'utf8')).status === 'done'
    mkdirSync(join(dir, 'flow'))
    writeFileSync(join(dir, 'flow', 'runs.json'), '{}')
    watch = new FlowWatch({
      userData: dir,
      runs: async () => runs.map((r) => r.folder),
      alive: async () => alive,
      emit: (c) => void told.push(c),
      settled: (folder) => settled(folder),
      watchDir: (folder, change) => {
        fire.set(folder, change)
        return { close: () => undefined }
      },
      everyMs: 1e9,
      settleMs: 1e9,
      now: () => now
    })
    watch.start()
    // (noted, asked whether it is over, seen to be the same after that)
    for (let i = 0; i < 3; i++) await watch.tick()
    looked(runs[0])
  })
  afterEach(() => watch.stop())

  it('looks at the files of a done run once a minute, and at those of any other run every time', async () => {
    for (now = 1000; now < 60_000; now += 1000) await watch.tick()
    expect(seen.stats.filter((p) => p.startsWith(runs[1].folder))).toHaveLength(59 * 3)
    expect(looked(runs[0])).toBe(0)
    now = 60_000
    await watch.tick()
    expect(looked(runs[0])).toBe(3)
    now = 61_000
    await watch.tick()
    expect(looked(runs[0])).toBe(0)
    expect(told).toEqual([])
  })

  it('tells a change of a done run when its minute is over, and then every one at once', async () => {
    save(runs[0], 'waiting-for-you')
    now = 59_000
    await watch.tick()
    expect(told).toEqual([])
    now = 60_000
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(runs[0].folder) }])
    save(runs[0], 'failed')
    now = 61_000
    await watch.tick()
    expect(told).toHaveLength(2)
  })

  it('tells it at the next look when its folder is watched or the user asked something of it', async () => {
    fire.get(runs[0].folder)!()
    save(runs[0], 'paused')
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(runs[0].folder) }])
    save(runs[0], 'done')
    for (let i = 0; i < 4; i++) await watch.tick()
    looked(runs[0])
    await watch.tick()
    expect(looked(runs[0])).toBe(0)
    told.length = 0
    save(runs[0], 'closed')
    watch.wake(runs[0].folder)
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(runs[0].folder) }])
  })

  it('looks every time at the run a runner works on, and at all while the runner is not known', async () => {
    alive = works(runs[0])
    await watch.tick()
    looked(runs[0])
    await watch.tick()
    expect(looked(runs[0])).toBe(3)
    // What it wrote last is seen in the look that finds it gone, and also when that comes a moment later.
    alive = null
    save(runs[0], 'closed')
    told.length = 0
    await watch.tick()
    save(runs[0], 'done')
    await watch.tick()
    expect(told).toHaveLength(2)
    for (let i = 0; i < 3; i++) await watch.tick()
    alive = 'unknown'
    looked(runs[0])
    await watch.tick()
    await watch.tick()
    expect(looked(runs[0])).toBe(6)
  })

  it('loses no change made while it asks whether the run is over', async () => {
    const answer = settled
    settled = async (folder) => {
      const over = await answer(folder)
      if (folder === runs[0].folder && over) save(runs[0], 'waiting-for-you')
      return over
    }
    // Touched, so that it is asked again.
    runs[0].event({ at: 1, level: 'info', text: 'more' })
    watch.wake(runs[0].folder)
    await watch.tick()
    await watch.tick()
    expect(JSON.parse(readFileSync(join(runs[0].folder, 'state.json'), 'utf8')).status).toBe('waiting-for-you')
    told.length = 0
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(runs[0].folder) }])
  })
})

describe('the runs behind the Workflows window', () => {
  let machine: RowMachine | undefined
  let sent: string[]
  let folders: string[]

  beforeEach(() => {
    machine = undefined
    sent = []
    folders = []
  })

  function service(): InstanceType<typeof FlowService> {
    return new FlowService({
      flow: {
        runs: async () => [...folders],
        alive: async () => ({ folder: folders[0], apps: [] }) as unknown as RunnerInfo,
        create: async () => '',
        machine: () => machine,
        send: async (folder) => (sent.push(`sent ${folder}`), null),
        jobApp: async (): Promise<Obj> => ({ problem: 'no' }),
        withApp: async () => ({ error: 'no' })
      },
      settings: new FlowSettingsStore({ userData: join(dir, 'userData'), documents: join(dir, 'Documents') }),
      token: 'a'.repeat(32),
      loaded: new RunCache(500, loadRun, () => Date.now() + 60_000),
      gpus: async () => null,
      freeMb: async () => null,
      jobApps: () => [],
      installed: () => null,
      isBusy: () => false,
      options: async () => ({ error: 'no' }),
      pickFolder: async () => null,
      openPath: async () => '',
      launch: async () => undefined,
      onSent: (folder) => void sent.push(`told ${folder}`),
      log: () => undefined
    })
  }

  it('works out the id of a run folder once, however often the list is asked for', async () => {
    folders = ['a', 'b', 'c'].map((n) => makeRun(join(dir, 'runs'), n).folder)
    const s = service()
    const first = await s.overview()
    expect(first.runs.map((r) => r.label)).toEqual([...folders].reverse())
    expect(first.live).toBe(first.runs[2].id)
    expect(await s.overview()).toEqual(first)
    await s.run(first.runs[0].id)
    for (const f of folders) expect(seen.ids.filter((x) => x === f), f).toHaveLength(1)
  })

  it('a run is settled when it is done or closed, can be read, and has no machine left', async () => {
    const run = makeRun(join(dir, 'runs'), 'a')
    const s = service()
    const says = async (status: TestRun['state']['status']): Promise<boolean> => {
      run.state.status = status
      run.save()
      return s.settled(run.folder)
    }
    expect([await says('done'), await says('closed')]).toEqual([true, true])
    for (const status of ['checking', 'working', 'waiting-for-you', 'paused', 'stopped', 'failed'] as const) expect(await says(status), status).toBe(false)
    for (const m of ['left', 'ending', 'unclear', 'unread'] as const) {
      machine = m
      expect([await says('done'), await says('closed')], m).toEqual([false, false])
    }
    machine = undefined
    writeFileSync(join(run.folder, 'state.json'), '{ half')
    expect(await s.settled(run.folder)).toBe(false)
    expect(await s.settled(join(dir, 'runs', 'gone'))).toBe(false)
  })

  it('a request to a run is told to the watch, after the runner has it', async () => {
    const run = makeRun(join(dir, 'runs'), 'a')
    folders = [run.folder]
    expect(await service().send(runIdOf(run.folder), { request: 'close' })).toBeNull()
    expect(sent).toEqual([`sent ${run.folder}`, `told ${run.folder}`])
  })

  it('an item names its small picture only, not also a full one that nothing shows', async () => {
    const run = makeRun(join(dir, 'runs'), 'a')
    run.result([picture(run, 'a1')])
    const items = await itemsOf((await loadRun(run.folder))!, '4-caption', 'a'.repeat(32), new ResultCache())
    expect(items).toHaveLength(1)
    expect(JSON.stringify(items).match(/rulz:\/\/flow\//g)).toHaveLength(1)
    expect((items as { thumb: string }[])[0].thumb).toMatch(/\/a1\/thumb\?v=/)
  })
})

describe('the screenshots of the catalog', () => {
  const original = getFetch()
  afterEach(() => {
    setFetch(original)
    clearEtags()
  })

  const entry = (sha: string): object => ({ sha, where: 'cache' })
  const files = {
    'llm-suite/screenshots/02.png': entry('b2'),
    'llm-suite/screenshots/01.png': entry('a1'),
    'llm-suite/screenshots/deep/03.png': entry('c3'),
    'llm-suite/screenshots/notes.txt': entry('d4'),
    'llm-suite/repo/screenshots/04.png': entry('e5'),
    'llm-suite/icon.png': entry('f6'),
    'hf-manager/screenshots/01.png': entry('a7'),
    'hf-manager/README.md': entry('b8')
  }

  async function cache(): Promise<CatalogCache> {
    mkdirSync(join(dir, 'cache'))
    writeFileSync(join(dir, 'cache', 'manifest.json'), JSON.stringify({ launcher: '1', checkedAt: 1, commit: 'c1', failed: 0, files }))
    const c = new CatalogCache({ repo: 'o/r', branch: 'main', bundledDir: join(dir, 'bundled'), cacheDir: join(dir, 'cache'), launcherVersion: '1', appIds: ['llm-suite', 'hf-manager'] })
    expect(c.screenshots('llm-suite')).toBeNull()
    await c.load()
    return c
  }

  it('are looked for once in the list of all files, not once for each app at each change', async () => {
    const c = await cache()
    expect(c.screenshots('llm-suite')).toEqual([{ name: '01.png', sha: 'a1' }, { name: '02.png', sha: 'b2' }])
    const all = vi.spyOn(Object, 'entries')
    try {
      for (let i = 0; i < 20; i++) c.screenshots('llm-suite')
      expect(c.screenshots('hf-manager')).toEqual([{ name: '01.png', sha: 'a7' }])
      expect(c.screenshots('image-grid')).toEqual([])
      expect(all).not.toHaveBeenCalled()
    } finally {
      all.mockRestore()
    }
  })

  it('are the new ones after a check that found another list', async () => {
    const c = await cache()
    expect(c.screenshots('llm-suite')).toHaveLength(2)
    let head = 'c1'
    setFetch(async (url) =>
      new Response(url.includes('/commits?sha=main') ? JSON.stringify([{ sha: head, commit: { message: 'm', committer: null } }]) : JSON.stringify({ truncated: false, tree: [] }))
    )
    await c.sync()
    expect(c.screenshots('llm-suite')).toHaveLength(2)
    head = 'c2'
    await c.sync()
    expect(c.screenshots('llm-suite')).toEqual([])
    expect(existsSync(join(dir, 'cache', 'manifest.json'))).toBe(true)
  })

  it('an answer saved by an older launcher, with the text of the commit, is still good', async () => {
    clearEtags()
    setFetch(async () => new Response(JSON.stringify([{ sha: 'new', commit: { message: 'm', committer: null } }]), { status: 200, headers: { etag: '"1"' } }))
    await headCommit('o/r', 'main')
    const [[path, kept]] = Object.entries(JSON.parse(JSON.stringify(etagSnapshot())) as Record<string, object>)
    clearEtags()
    loadEtags({ [path]: { ...kept, body: { sha: 'old', date: '2026-10-01', message: 'Fix it' } } } as never)
    setFetch(async () => new Response(null, { status: 304 }))
    expect(await headCommit('o/r', 'main')).toMatchObject({ sha: 'old', date: '2026-10-01' })
  })
})

describe('the page of an app', () => {
  const ID = 'image-preparer'
  const page = '../src/renderer/src/components'
  afterEach(() => {
    vi.doUnmock('sonner')
    vi.doUnmock(`${page}/Readme`)
    vi.doUnmock(`${page}/AppActions`)
    vi.unstubAllGlobals()
    delete (TinyElement.prototype as { closest?: unknown }).closest
  })

  it('draws only the newest line again when the log of an install goes on', async () => {
    vi.resetModules()
    vi.doMock('sonner', () => ({ toast: {}, Toaster: () => null }))
    vi.doMock(`${page}/Readme`, () => ({ Readme: () => null }))
    let drawn = 0
    vi.doMock(`${page}/AppActions`, async (original) => ({ ...(await original<object>()), AppActions: () => (drawn++, null) }))
    const { body, act, draw } = await tinyPage({ invoke: () => new Promise(() => undefined), on: () => () => undefined })
    Object.assign(TinyElement.prototype, { closest: () => null })
    vi.stubGlobal('IntersectionObserver', class { observe(): void {} disconnect(): void {} })
    const { useApps } = await load('stores/apps')
    const { AppPage } = await load('pages/AppPage')
    const { findApp } = await import('@shared/catalog')
    const view = { app: { ...findApp(ID)!, phoneApp: undefined }, installed: null, icon: '', screenshots: [], latest: null, running: false, updateAvailable: false, job: null }
    const job = { appId: ID, action: 'install', phase: 'setup', label: 'Setting up', progress: 0.4 }
    await act(() => useApps.setState({ apps: [view], jobs: { [ID]: job }, logs: {} }))
    const undraw = await draw(createElement(AppPage as ComponentType<Record<string, unknown>>, { view, previous: null, next: null, focusArrow: null, onBack: () => undefined, onInstall: () => undefined, onOpenApp: () => undefined }))
    // (how far the job is, until its first line)
    expect(body.textContent).toContain('40%Show log')
    expect(drawn).toBeGreaterThan(0)
    drawn = 0
    for (let i = 1; i <= 5; i++) await act(() => useApps.setState({ logs: { [ID]: Array.from({ length: i }, (_, k) => `Collecting package ${k + 1}`) } }))
    expect(body.textContent).toContain('Collecting package 5Show log')
    expect(drawn).toBe(0)
    await undraw()
  }, 30_000)
})

describe('a long README', () => {
  class Block {
    readonly style: { contentVisibility?: string } = {}
  }
  let idle: (() => void)[]
  let cancelled: number[]
  let layout: Record<string, any>

  beforeEach(async () => {
    idle = []
    cancelled = []
    vi.stubGlobal('requestIdleCallback', (f: () => void) => idle.push(f))
    vi.stubGlobal('cancelIdleCallback', (id: number) => cancelled.push(id))
    vi.stubGlobal('CSS', { escape: (s: string) => s })
    layout = await load('lib/readmeLayout')
  })
  afterEach(() => vi.unstubAllGlobals())

  function readme(n: number): { md: { children: Block[]; classList: Set<string> & { contains(c: string): boolean; remove(c: string): void } }; laidOut: () => number } {
    const classes = new Set<string>(['md'])
    const classList = Object.assign(classes, { contains: (c: string) => classes.has(c), remove: (c: string) => void classes.delete(c) })
    const children = Array.from({ length: n }, () => new Block())
    return { md: { children, classList }, laidOut: () => children.filter((b) => b.style.contentVisibility === 'visible').length }
  }

  it('is laid out a few blocks at a time while nothing else is to do, and then has no guessed heights left', () => {
    const { md, laidOut } = readme(1261)
    layout.layOutInParts(md)
    expect(md.classList.contains('md-parts')).toBe(true)
    let before = 0
    for (let i = 0; i < idle.length; i++) {
      expect(md.classList.contains('md-parts')).toBe(true)
      idle[i]()
      expect(laidOut() - before).toBeLessThanOrEqual(50)
      expect(laidOut()).toBeGreaterThan(before)
      before = laidOut()
    }
    expect(laidOut()).toBe(1261)
    expect(md.classList.contains('md-parts')).toBe(false)
    expect(idle).toHaveLength(26)
  })

  it('a jump to a heading has all of it laid out first', () => {
    const { md, laidOut } = readme(300)
    layout.layOutInParts(md)
    idle[0]()
    const calls: unknown[] = []
    const heading = {
      closest: (what: string) => (expect(what).toBe('.md'), md),
      scrollIntoView: (how: object) => void calls.push([how, md.classList.contains('md-parts')])
    }
    const box = { querySelector: (what: string) => (what === '.md [id="setup"]' ? heading : null) }
    layout.scrollToId(box, 'setup')
    expect(calls).toEqual([[{ behavior: 'smooth', block: 'start' }, false]])
    // The parts that were to come do nothing any more.
    idle[1]()
    expect(laidOut()).toBe(50)
    expect(idle).toHaveLength(2)
    layout.scrollToId(box, 'nowhere')
    layout.scrollToId(null, 'setup')
    expect(calls).toHaveLength(1)
  })

  it('stops with the page', () => {
    const { md } = readme(300)
    const stop = layout.layOutInParts(md)
    idle[0]()
    stop()
    expect(cancelled).toEqual([2])
  })

  it('guesses only the heights of blocks that look the same as boxes of their own', () => {
    const css = readFileSync(join(__dirname, '../src/renderer/src/styles.css'), 'utf8').replace(/\r\n/g, '\n')
    const [, blocks] = /\.md-parts > :is\(([^{]+)\) \{\n {2}content-visibility: auto;/.exec(css)!
    expect(blocks.split(', ')).toEqual(['p', 'ul', 'ol', 'pre', 'table', 'blockquote', 'details:not([open])'])
    expect(css.match(/content-visibility/g)).toHaveLength(1)
    // The last block in a list: its margin and the one of the list are one only while the list is no box of its own. Only
    // until all is laid out: text right after a code block at the end of an item would lose its distance.
    expect(css).toMatch(/\n\.md-parts li:last-child > :is\(p, ul, ol, pre, table, blockquote\):last-child \{\n {2}margin-bottom: 0;/)
    expect(css.match(/li:last-child/g)).toHaveLength(1)
  })
})
