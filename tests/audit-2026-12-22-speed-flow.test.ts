import { EventEmitter } from 'node:events'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Obj } from '@shared/flow/contract'
import { loadRun, RunCache, type LoadedRun } from '../src/main/flowFiles'
import { FlowService, type FlowPort } from '../src/main/flowService'
import { FlowSettingsStore } from '../src/main/flowSettings'
import { listsWanted } from '../src/renderer/src/flow/model'
import { makeRun, tempDir } from './flowMainRun'

vi.mock('electron', () => ({ app: {}, BrowserWindow: {}, dialog: {}, ipcMain: { handle: () => undefined }, nativeImage: {}, screen: {}, shell: {} }))
const { restWhileMinimized } = await import('../src/main/flowWindow')

// The speed audit of the Workflows window (2026-12-22): runs are read again only when their files changed, the PC's cards
// and the apps' saved lists are asked for only when somebody looks at them.

let dir = ''
let reads: string[]
let folders: string[]

beforeEach(() => {
  dir = tempDir()
  reads = []
  folders = []
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const counting = async (folder: string): Promise<LoadedRun | null> => {
  reads.push(folder)
  return loadRun(folder)
}

function service(loaded: RunCache): FlowService {
  const flow: FlowPort = {
    runs: async () => [...folders],
    alive: async () => null,
    create: async () => '',
    send: async () => null,
    jobApp: async (): Promise<Obj> => ({ problem: 'no' }),
    withApp: async () => ({ error: 'no' })
  }
  return new FlowService({
    flow,
    settings: new FlowSettingsStore({ userData: join(dir, 'userData'), documents: join(dir, 'Documents') }),
    token: 'a'.repeat(32),
    loaded,
    gpus: async () => null,
    freeMb: async () => null,
    jobApps: () => [],
    installed: () => null,
    isBusy: () => false,
    options: async () => ({ error: 'no' }),
    pickFolder: async () => null,
    openPath: async () => '',
    launch: async () => undefined,
    log: () => undefined
  })
}

describe('F1 the overview, a run and its items read a run again only when its files changed', () => {
  it('reads no run file again for runs that did not change, and sees a changed state.json', async () => {
    const a = makeRun(join(dir, 'runs'), 'a')
    const b = makeRun(join(dir, 'runs'), 'b')
    a.result([])
    b.result([])
    folders = [a.folder, b.folder]
    const s = service(new RunCache(500, counting))
    const first = await s.overview()
    expect(first.runs).toHaveLength(2)
    expect(reads).toHaveLength(2)
    expect(await s.overview()).toEqual(first)
    expect(reads).toHaveLength(2)
    // run() and items() share the same cached reads
    const id = first.runs[0].id
    expect('ok' in (await s.run(id))).toBe(true)
    expect('ok' in (await s.items(id, '4-caption'))).toBe(true)
    expect(reads).toHaveLength(2)
    // a changed state.json is seen
    const state = JSON.parse(readFileSync(join(a.folder, 'state.json'), 'utf8'))
    state.status = 'failed'
    writeFileSync(join(a.folder, 'state.json'), JSON.stringify(state) + '   ')
    const next = await s.overview()
    expect(reads).toHaveLength(3)
    expect(next.runs.find((r) => r.label === a.folder)!.shown).toBe('failed')
    expect(next.runs.find((r) => r.label === b.folder)!.shown).toBe('done')
  })

  it('gives the same rows for a damaged and a missing run as reading for real, and keeps neither', async () => {
    const good = makeRun(join(dir, 'runs'), 'good')
    const hurt = makeRun(join(dir, 'runs'), 'hurt')
    const gone = join(dir, 'runs', 'gone')
    writeFileSync(join(hurt.folder, 'state.json'), '{ not json')
    folders = [good.folder, hurt.folder, gone]
    const s = service(new RunCache(500, counting))
    const rows = (await s.overview()).runs
    const plain = (await service(new RunCache(0, loadRun)).overview()).runs
    expect(rows).toEqual(plain)
    expect(rows.map((r) => r.label)).toEqual([hurt.folder, good.folder])
    expect(rows[0].shown).toBe('failed')
    // the damaged and the missing one are read again each time (nothing is kept for them); the good one is not
    reads.length = 0
    await s.overview()
    expect(reads.sort()).toEqual([gone, hurt.folder].sort())
    // repaired: seen at once
    hurt.save()
    expect((await s.overview()).runs.find((r) => r.label === hurt.folder)!.shown).toBe('done')
    expect(await s.run((await s.overview()).runs[0].id)).toMatchObject({ ok: { name: 'hurt' } })
  })
})

describe('RunCache keeps its most recent runs', () => {
  it('still hits for more runs than the old limit of 100', async () => {
    // (one run's two files in 105 folders: making 105 whole runs takes seconds on a busy disk)
    const src = makeRun(join(dir, 'src'), 'r').folder
    const files = ['workflow.json', 'state.json'].map((n) => [n, readFileSync(join(src, n))] as const)
    for (let i = 0; i < 105; i++) {
      const f = join(dir, 'runs', `r${i}`)
      mkdirSync(f, { recursive: true })
      for (const [n, text] of files) writeFileSync(join(f, n), text)
      folders.push(f)
    }
    const s = service(new RunCache(500, counting))
    await s.overview()
    expect(reads).toHaveLength(105)
    await s.overview()
    expect(reads).toHaveLength(105)
  }, 30_000)

  it('drops the run used longest ago when it is full, and never grows past its limit', async () => {
    const fs = ['a', 'b', 'c'].map((n) => makeRun(join(dir, 'runs'), n).folder)
    const cache = new RunCache(2, counting)
    for (const f of fs) await cache.get(f)
    expect(reads).toHaveLength(3)
    // a was dropped for c: b and c hit, a is read again
    await cache.get(fs[1])
    await cache.get(fs[2])
    expect(reads).toHaveLength(3)
    await cache.get(fs[0])
    expect(reads).toHaveLength(4)
    // that read dropped b (the oldest): c still hits
    await cache.get(fs[2])
    expect(reads).toHaveLength(4)
  })
})

describe('F2 a minimized window', () => {
  const setUp = () => {
    const calls: string[] = []
    const watch = {
      running: true,
      start: () => void (calls.push('start'), (watch.running = true)),
      stop: () => void (calls.push('stop'), (watch.running = false))
    }
    const w = new EventEmitter()
    restWhileMinimized(w as unknown as Parameters<typeof restWhileMinimized>[0], watch, () => calls.push('read all'))
    return { w, calls }
  }

  it('looks for nothing until it is back, then reads everything once', () => {
    const { w, calls } = setUp()
    w.emit('minimize')
    expect(calls).toEqual(['stop'])
    // Windows sends both when a minimized window comes back.
    w.emit('restore')
    w.emit('focus')
    expect(calls).toEqual(['stop', 'start', 'read all'])
  })

  it('a focus alone reads nothing again, and brings back a watch whose restore was not told', () => {
    const { w, calls } = setUp()
    w.emit('focus')
    expect(calls).toEqual([])
    w.emit('minimize')
    w.emit('focus')
    expect(calls).toEqual(['stop', 'start', 'read all'])
  })
})

describe('F3 the saved lists', () => {
  it('wants the saved lists only on the set-up page', () => {
    expect(listsWanted('setup')).toBe(true)
    for (const page of ['runs', 'run', 'review', 'captions', 'result']) expect(listsWanted(page)).toBe(false)
  })
})
