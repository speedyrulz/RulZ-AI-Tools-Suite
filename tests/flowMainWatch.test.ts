import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type { RunnerInfo } from '../src/runner/lock'
import { runIdOf } from '../src/main/flowFiles'
import { FlowNotices, noticeOf, type Notice } from '../src/main/flowNotices'
import { FlowWatch, type Change } from '../src/main/flowWatch'
import { makeRun, tempDir, type TestRun } from './flowMainRun'

// What tells the Workflows window that something changed (flowWatch.ts), and the Windows notices of the runs
// (flowNotices.ts). No real notification is shown.

let dir = ''
let run: TestRun
let runs: string[]
beforeEach(() => {
  dir = tempDir('rulz-flowwatch-')
  run = makeRun(join(dir, 'runs'))
  runs = [run.folder]
  mkdirSync(join(dir, 'userData', 'flow'), { recursive: true })
  writeFileSync(join(dir, 'userData', 'flow', 'runs.json'), JSON.stringify({ version: 1, folders: runs }))
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('changed', () => {
  let watch: FlowWatch
  afterEach(() => watch.stop())

  function start(alive: () => RunnerInfo | 'unknown' | null = () => null): Change[] {
    const told: Change[] = []
    watch = new FlowWatch({
      userData: join(dir, 'userData'),
      runs: async () => [...runs],
      alive: async () => alive(),
      emit: (c) => void told.push(c),
      watchDir: () => null,
      everyMs: 1e9
    })
    watch.start()
    return told
  }

  it('tells nothing at the first look, then each run that changed, once', async () => {
    const told = start()
    await watch.tick()
    expect(told).toEqual([])
    run.state.status = 'failed'
    run.save()
    await watch.tick()
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(run.folder) }])
    run.event({ at: 1, step: null, level: 'info', text: 'more' })
    await watch.tick()
    expect(told).toHaveLength(2)
  })

  it('tells the list when runs.json changed', async () => {
    const told = start()
    await watch.tick()
    const other = makeRun(join(dir, 'runs'), 'second')
    runs.push(other.folder)
    writeFileSync(join(dir, 'userData', 'flow', 'runs.json'), JSON.stringify({ version: 1, folders: runs }))
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: null }])
  })

  it('tells the run whose runner started or ended', async () => {
    let alive: RunnerInfo | null = null
    const told = start(() => alive)
    await watch.tick()
    alive = { folder: run.folder, apps: [] } as unknown as RunnerInfo
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(run.folder) }])
  })

  it('looks again next time when the list of runs cannot be read', async () => {
    const told = start()
    await watch.tick()
    const keep = runs
    runs = null as never
    await watch.tick()
    runs = keep
    run.state.status = 'failed'
    run.save()
    await watch.tick()
    expect(told).toEqual([{ overview: true, run: runIdOf(run.folder) }])
  })

  it('stops looking when the window closes', async () => {
    const told = start()
    expect(watch.running).toBe(true)
    watch.stop()
    expect(watch.running).toBe(false)
    run.state.status = 'failed'
    run.save()
    expect(told).toEqual([])
  })
})

describe('notices', () => {
  function notices(): { n: FlowNotices; told: Notice[] } {
    const told: Notice[] = []
    return { n: new FlowNotices({ runs: async () => [...runs], notify: (x) => void told.push(x), everyMs: 1e9 }), told }
  }

  it('announce nothing that was so before the launcher started', async () => {
    const { n, told } = notices()
    await n.tick()
    await n.tick()
    expect(told).toEqual([])
  })

  it('announce waiting for you, done and failed, once for each change', async () => {
    const { n, told } = notices()
    run.state.status = 'working'
    run.save()
    await n.tick()
    run.state.status = 'waiting-for-you'
    run.state.step = '2-review'
    run.save()
    await n.tick()
    await n.tick()
    expect(told).toEqual([{ title: 'mira waits for you', body: 'Look at the pictures, then go on.' }])
    run.state.status = 'failed'
    run.state.step = '4-caption'
    run.state.steps['4-caption'].error = { code: 'failed', message: 'The captioner ran out of memory.' }
    run.save()
    await n.tick()
    expect(told.at(-1)).toEqual({ title: 'mira stopped with a problem', body: 'The captioner ran out of memory.' })
    run.state.status = 'paused'
    run.save()
    await n.tick()
    expect(told).toHaveLength(2)
  })

  it('announce a run made after the start when it is done', async () => {
    const { n, told } = notices()
    await n.tick()
    const other = makeRun(join(dir, 'runs'), 'second')
    rmSync(join(other.folder, 'state.json'))
    runs.push(other.folder)
    await n.tick()
    other.state.status = 'done'
    other.save()
    await n.tick()
    expect(told).toEqual([{ title: 'second is done', body: 'Open Workflows to see the result.' }])
  })

  it('say nothing of a state that cannot be read', async () => {
    const { n, told } = notices()
    await n.tick()
    writeFileSync(join(run.folder, 'state.json'), '{ half')
    await n.tick()
    expect(told).toEqual([])
    expect(noticeOf('x', 'working', null, null)).toBeNull()
  })
})
