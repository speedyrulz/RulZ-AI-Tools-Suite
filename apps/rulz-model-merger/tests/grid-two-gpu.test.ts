// A sweep split over two servers of the app: the real services over fake processes (tests/fixtures/twoGpu.ts).
import { existsSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import * as nativePath from 'node:path'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GRID_MEMORY_CODE, GRID_START_CANCELLED, GRID_VERSION, gridCardOfPage, gridRowParts, type GridJob } from '@shared/grid'
import type { RunningServer } from '@shared/types'
import { ComfyError } from '../src/main/comfy/client'
import type { OwnFolders } from '../src/main/grid/inputs'
import { BusyError, TargetError } from '../src/main/queue/busy'
import { BASE, CARD1, CARD2, GIB, makeRig, objectInfo, PORT1, until, WORKFLOW, type Rig } from './fixtures/twoGpu'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

let r: Rig
beforeEach(async () => {
  r = await makeRig()
})
afterEach(async () => {
  await r.cleanUp()
})

const imageOf = (id: string, file: string): Promise<string> => readFile(join(r.gridsDir, id, file), 'utf8')
const record = async (id: string): Promise<{ version?: number; job: GridJob }> => JSON.parse(await readFile(join(r.gridsDir, id, 'grid.json'), 'utf8'))
const idle = (): Promise<void> => until(() => !r.grids.isBusy(), 'the second server to be gone')
const gridFolders = async (): Promise<string[]> => (existsSync(r.gridsDir) ? await readdir(r.gridsDir) : [])
const starting = (): Promise<void> => until(() => r.secondOwn.state().status === 'starting' && !!r.proc2(), 'the second server to start')

describe('a sweep on two cards', () => {
  it('renders each page whole on one card, and each card builds every merge once', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(r.comfy1.seen).toEqual(['0.2|one|5', '0.2|two|5', '0.8|one|5', '0.8|two|5'])
    expect(r.comfy2.seen).toEqual(['0.2|three|5', '0.2|four|5', '0.8|three|5', '0.8|four|5'])
    expect(job.lanes?.map((l) => [l.card, l.pages, l.status])).toEqual([
      [CARD1, [0, 1], 'done'],
      [CARD2, [2, 3], 'done']
    ])
    for (const c of job.cells) {
      const page = gridRowParts(job.request, c.row).page
      expect(await imageOf(id, c.file as string)).toMatch(page < 2 ? /^card1:/ : /^card2:/)
      expect(gridCardOfPage(job, page)).toEqual(page < 2 ? CARD1 : CARD2)
    }
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(r.first.state().status).toBe('running')
    expect(r.states.map((s) => s?.phase ?? null)).toEqual(['checking', 'starting', null, 'stopping', null])
  })

  it('keeps every second value of a page on the page\'s card', async () => {
    await r.startFirst()
    const lora = { name: 'l.safetensors', strength: 1, clipStrength: 1 }
    const { id } = await r.grids.start(r.req({ recipe: { ...r.oneCard().recipe, loras: [lora] }, axisY: { kind: 'loraStrength', loraIndex: 0, values: [0, 0.5, 1] }, prompts: ['one', 'two'] }))
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(r.comfy1.seen).toEqual(Array(3).fill('0.2|one|5').concat(Array(3).fill('0.8|one|5')))
    expect(r.comfy2.seen).toEqual(Array(3).fill('0.2|two|5').concat(Array(3).fill('0.8|two|5')))
  })

  it('gives the extra page to the card with the higher compute capability', async () => {
    r.caps = { 0: 8.9, 1: 12 }
    await r.startFirst()
    const job = await r.ended((await r.grids.start(r.req({ prompts: ['one', 'two', 'three'] }))).id)
    expect(job.lanes?.map((l) => l.pages)).toEqual([[0], [1, 2]])
    await idle()
    r.caps = {}
    const same = await r.ended((await r.grids.start(r.req({ prompts: ['one', 'two', 'three'] }))).id)
    expect(same.lanes?.map((l) => l.pages)).toEqual([[0, 1], [2]])
  })

  it('writes a version 3 record that loads again; a broken one is not shown', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await r.ended(id)
    const saved = await record(id)
    // Older apps show versions up to GRID_VERSION only, so they hide this sweep.
    expect(saved.version).toBe(3)
    expect(saved.version).toBeGreaterThan(GRID_VERSION)
    const fresh = new (await import('../src/main/grid/service')).GridService({ ...(r.grids as unknown as { d: ConstructorParameters<typeof import('../src/main/grid/service').GridService>[0] }).d, second: undefined })
    expect((await fresh.list()).map((j) => [j.id, j.lanes?.map((l) => l.card.index)])).toEqual([[id, [0, 1]]])

    const file = join(r.gridsDir, id, 'grid.json')
    for (const breakIt of [
      (j: GridJob): unknown => delete j.lanes,
      (j: GridJob): unknown => delete j.request.twoGpus,
      (j: GridJob): unknown => (j.lanes![1].pages = [1, 2, 3]),
      (j: GridJob): unknown => (j.lanes![1].card = CARD1)
    ]) {
      const bad = structuredClone(saved)
      breakIt(bad.job)
      await writeFile(file, JSON.stringify(bad))
      expect(await fresh.list()).toEqual([])
    }
  })

  it('a one-card sweep has no lanes and keeps its record version', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(r.oneCard())
    const job = await r.ended(id)
    expect(job.lanes).toBeUndefined()
    expect((await record(id)).version ?? 0).toBeLessThanOrEqual(GRID_VERSION)
    expect(r.comfy2.seen).toEqual([])
    expect(r.procs).toHaveLength(1)
  })

  it('compares model files too: each file is loaded once per card, and Model A alone is left out', async () => {
    const models = ['a.safetensors', 'b.safetensors']
    const over = { axis: { kind: 'modelFile' as const, loraIndex: null, values: [0, 1], models }, prompts: ['one', 'two'] }
    await r.startFirst()
    const job = await r.ended((await r.grids.start(r.req(over, { references: true }))).id)
    expect(job.status).toBe('done')
    expect(job.referencesError).toBeNull()
    expect(r.comfy1.seen).toEqual(['A|one|5', 'A|one|5'])
    expect(r.comfy2.seen).toEqual(['A|two|5', 'A|two|5'])
    await idle()
    r.comfy2.info = objectInfo(['a.safetensors'])
    await expect(r.grids.start(r.req(over))).rejects.toThrow(/lists "b\.safetensors", but the second server does not/)
  })

  it('shows the progress of each card; job.progress is the first card\'s', async () => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 1
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1)
    r.comfy1.progress(3, 20)
    r.comfy2.progress(7, 20)
    const now = (await r.grids.list()).find((j) => j.id === id) as GridJob
    expect(now.lanes?.map((l) => l.progress)).toEqual([
      { node: 'KSampler', value: 3, max: 20 },
      { node: 'KSampler', value: 7, max: 20 }
    ])
    expect(now.progress).toEqual({ node: 'KSampler', value: 3, max: 20 })
    r.comfy1.release()
    r.comfy2.release()
    expect((await r.ended(id)).status).toBe('done')
  })
})

describe('the start is refused', () => {
  const refused = async (over: Parameters<Rig['req']>[0], two: Parameters<Rig['req']>[1], text: RegExp, kind: new (message: string) => Error = Error): Promise<void> => {
    const e = await r.grids.start(r.req(over, two)).then(
      () => null,
      (x: Error) => x
    )
    expect(e).toBeInstanceOf(kind)
    expect(e?.message).toMatch(text)
    await idle()
    // No sweep, no folder, no second server, and never a sweep on one card instead.
    expect(await gridFolders()).toEqual([])
    expect(r.proc2()?.exited ?? true).toBe(true)
    expect(r.comfy1.seen).toEqual([])
    expect(r.first.state().status).toBe('running')
  }

  it('with one page, or the same card twice', async () => {
    await r.startFirst()
    await refused({ prompts: ['one'] }, {}, /at least 2 prompts or 2 seeds/)
    await refused({}, { second: CARD1 }, /must be different/)
    expect(r.procs).toHaveLength(1)
  })

  it('when the own server runs on another card than the sweep was set up for', async () => {
    r.live.own = { ...r.live.own, device: { kind: 'gpu', ...CARD2 } }
    await r.startFirst()
    await refused({}, {}, /set up with the own server on NVIDIA GeForce RTX 4060 Ti/, TargetError)
  })

  it('when the cards changed places', async () => {
    await r.startFirst()
    r.gpus = r.gpus.map((g) => ({ ...g, name: 'NVIDIA GeForce GT 710' }))
    await refused({}, {}, /GPU 1 is not the NVIDIA GeForce RTX 5060 Ti any more/, TargetError)
  })

  it('when a server by URL is used', async () => {
    await r.startFirst()
    r.live.mode = 'url'
    await refused({}, {}, /needs the app's own server/, TargetError)
  })

  it('when only the first server lists a file, or has a node', async () => {
    await r.startFirst()
    r.comfy2.info = objectInfo(['a.safetensors'])
    await refused({}, {}, /own server lists "b\.safetensors", but the second server does not/)
    r.comfy2.info = objectInfo()
    delete r.comfy2.info.VAEDecode
    await refused({}, {}, /has no VAEDecode node/)
  })

  it('when the two ComfyUI versions differ', async () => {
    r.versions.two = '0.50.0'
    await r.startFirst()
    await refused({}, {}, /different ComfyUI versions \(0\.49\.0 and 0\.50\.0\)/, TargetError)
  })

  it('when the second server does not start', async () => {
    r.answers.two = false
    await r.startFirst()
    const p = refused({}, {}, /could not be started: ComfyUI exited before it was ready/, TargetError)
    await starting()
    r.proc2()?.exit(1)
    await p
  })

  it('until the user agrees to share a card with another ComfyUI; that server is never touched', async () => {
    const theirs: RunningServer = { url: 'http://127.0.0.1:8188', port: 8188, version: '0.49.0', devices: [], cudaDevice: null, gpuIndexes: [CARD2.index], own: false }
    r.others.set(8188, theirs)
    await r.startFirst()
    const check = await r.grids.checkTwoGpus(r.req())
    expect(check.possible).toBe(true)
    expect(check.issues.map((i) => [i.level, i.code])).toEqual([['confirm', 'gpu-in-use-by-server']])
    await refused({}, {}, /Confirm first: .*port 8188/, TargetError)
    const job = await r.ended((await r.grids.start(r.req({}, { confirmed: ['gpu-in-use-by-server'] }))).id)
    expect(job.status).toBe('done')
    expect(r.procs.every((p) => !p.launch.args.includes('8188'))).toBe(true)
  })

  it('until the user agrees to tight memory: the largest model plus the LoRAs, against what is free', async () => {
    r.memory = { free: 20 * GIB, sizes: { 'a.safetensors': 12 * GIB, 'b.safetensors': 15 * GIB, 'l.safetensors': 2 * GIB } }
    await r.startFirst()
    const loras = [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }]
    const over = { recipe: { ...r.oneCard().recipe, loras } }
    const check = await r.grids.checkTwoGpus(r.req(over))
    expect(check.memory).toEqual({ needBytes: 17 * GIB, freeBytes: 20 * GIB })
    expect(check.issues.map((i) => [i.level, i.code])).toEqual([['confirm', GRID_MEMORY_CODE]])
    await refused(over, {}, /may need about 17\.0 GiB of memory and only 20\.0 GiB is free/, TargetError)
    const { id } = await r.grids.start(r.req(over, { confirmed: [GRID_MEMORY_CODE] }))
    expect((await r.ended(id)).status).toBe('done')
    expect(r.second.logTail()).toMatch(/20\.0 GiB of memory was free[\s\S]*ready after [\d.]+ s/)
    // Sizes that are not known never ask.
    await idle()
    r.memory.sizes = {}
    expect((await r.grids.checkTwoGpus(r.req(over))).issues).toEqual([])
  })

  it('when the sweep cannot be saved: the second server goes and no sweep is left running', async () => {
    await r.startFirst()
    // A folder where grid.json belongs: the first write fails.
    await mkdir(join(r.gridsDir, 'g1', 'grid.json'), { recursive: true })
    await expect(r.grids.start(r.req())).rejects.toThrow()
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(r.comfy1.seen).toEqual([])
    expect((await r.ended((await r.grids.start(r.req())).id)).status).toBe('done')
  })

  it('while a Quantize run uses the second card', async () => {
    r.held = 'A Quantize measurement or verification'
    await r.startFirst()
    expect(await r.grids.checkTwoGpus(r.req())).toMatchObject({ possible: false, reason: expect.stringContaining('A Quantize measurement') })
    await refused({}, {}, /is using the NVIDIA GeForce RTX 5060 Ti/, TargetError)
  })
})

describe('the check of the page', () => {
  it('says how the pages are split and which cards are used, and starts nothing', async () => {
    await r.startFirst()
    const c = await r.grids.checkTwoGpus(r.req())
    expect(c).toMatchObject({ possible: true, reason: null, first: CARD1, second: CARD2, choices: [CARD2], pages: { first: [0, 1], second: [2, 3] }, issues: [] })
    expect(r.procs).toHaveLength(1)
    expect(r.grids.isBusy()).toBe(false)
  })

  it('says why two cards are not possible', async () => {
    const why = async (over = {}): Promise<string | null> => (await r.grids.checkTwoGpus(r.oneCard(over))).reason
    expect(await why()).toMatch(/not running/)
    await r.startFirst()
    expect(await why({ prompts: ['one'] })).toMatch(/at least 2/)
    expect(await why({ prompts: undefined, recipe: undefined, axis: undefined })).toMatch(/at least 2/)
    r.live.mode = 'url'
    expect(await why()).toMatch(/app's own server/)
    r.live.mode = 'own'
    r.gpus = r.gpus.slice(0, 1)
    expect(await why()).toMatch(/No second/)
    await r.first.stop()
    r.live.own = { ...r.live.own, device: { kind: 'cpu' } }
    // The CPU has no card to share with.
    const cpu = r.first.start(PORT1)
    await cpu
    expect(await why()).toMatch(/runs on the CPU/)
  })
})

describe('the second server', () => {
  it('runs with the settings the first one was started with, in its own folder and port', async () => {
    r.live.own = { ...r.live.own, baseDir: `${BASE}\\`, extraArgs: '--fast', modelsDir: 'D:\\models' }
    await r.startFirst()
    r.live.own = { ...r.live.own, baseDir: 'C:\\other', extraArgs: '--lowvram', modelsDir: 'E:\\new', comfyDir: 'C:\\else' }
    r.comfy1.holdFrom = 1
    const { id } = await r.grids.start(r.req())
    const [one, two] = r.procs.map((p) => p.launch)
    expect(one.baseDir).toBe(BASE)
    expect(two.baseDir).toBe(`${BASE}-2`)
    expect(two.cwd).toBe(one.cwd)
    expect(two.python).toBe(one.python)
    expect(two.args).toEqual([...one.args.slice(0, 1), '--base-directory', `${BASE}-2`, '--port', String(PORT1 + 1), ...one.args.slice(5, 8), '--cuda-device', '1', '--models-directory', 'D:\\models', '--input-directory', `${BASE}\\input`, ...one.args.slice(one.args.indexOf('D:\\models') + 1).map((a) => a.replace(BASE, `${BASE}-2`))])
    expect(two.args).toContain('--fast')
    expect([...r.files.records.keys()].sort()).toEqual([BASE, `${BASE}-2`])
    expect(r.second.reservedPorts()).toEqual([PORT1 + 1])
    expect(r.second.gpu()).toBe(CARD2.index)
    r.comfy1.release()
    await r.ended(id)
    await idle()
    expect([...r.files.records.keys()]).toEqual([BASE])
    expect(r.second.reservedPorts()).toEqual([])
    expect(r.second.gpu()).toBeNull()
  })

  it('keeps the app busy until it is known to be gone', async () => {
    await r.startFirst()
    r.stopEnds = 'never'
    const { id } = await r.grids.start(r.req())
    await r.ended(id)
    await until(() => r.secondOwn.state().status === 'error', 'the failed stop')
    expect(r.grids.isBusy()).toBe(true)
    expect(r.second.gpu()).toBe(CARD2.index)
    await expect(r.grids.start(r.req())).rejects.toBeInstanceOf(BusyError)
    await expect(r.grids.start(r.oneCard())).rejects.toBeInstanceOf(BusyError)
    r.stopEnds = 'ctrl-c'
    r.proc2()?.exit(0)
    await idle()
    expect((await r.ended((await r.grids.start(r.req())).id)).status).toBe('done')
  })

  it('a leftover of an earlier session is stopped at app start, and one that is not ours is left alone', async () => {
    const made = '2026-12-21T08:00:00.0000000Z'
    r.files.records.set(`${BASE}-2`, { pid: 777, creationDate: made, port: 8289, baseDir: `${BASE}-2` })
    r.table.add(777, made, '"C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe" "C:\\else\\server.py"')
    await r.second.cleanStale(r.live.own)
    expect(r.table.procs.has(777)).toBe(true)
    expect(r.second.logTail()).toContain('it is left alone')
    r.table.remove(777)
    await r.second.cleanStale(r.live.own)
    expect(r.files.records.size).toBe(0)
    expect(r.procs).toHaveLength(0)
  })

  it('is not started after the app began to close', async () => {
    await r.startFirst()
    await r.second.dispose()
    await expect(r.grids.start(r.req())).rejects.toThrow('The app is closing.')
    expect(r.procs).toHaveLength(1)
    await expect(r.second.start({ card: CARD2, confirmed: [], files: { models: [], loras: [] }, ticket: r.second.begin() })).rejects.toThrow('The app is closing.')
  })
})

describe('a start that is stopped', () => {
  it('by Cancel on the page: the second server goes, nothing is left, and the next sweep works', async () => {
    r.answers.two = false
    await r.startFirst()
    expect(r.grids.cancelStart()).toBe(false)
    const p = r.grids.start(r.req())
    const failed = expect(p).rejects.toThrow(GRID_START_CANCELLED)
    await starting()
    expect(r.grids.twoGpuState()).toMatchObject({ phase: 'starting', card: CARD2 })
    expect(r.grids.cancelStart()).toBe(true)
    await failed
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(await gridFolders()).toEqual([])
    expect(r.grids.twoGpuState()).toBeNull()
    expect((await r.ended((await r.grids.start(r.oneCard())).id)).status).toBe('done')
    await idle()
    r.answers.two = true
    expect((await r.ended((await r.grids.start(r.req())).id)).status).toBe('done')
  })

  it('by Cancel before the second server is started', async () => {
    await r.startFirst()
    const p = r.grids.start(r.req())
    const failed = expect(p).rejects.toThrow(GRID_START_CANCELLED)
    expect(r.grids.cancelStart()).toBe(true)
    await failed
    expect(r.procs).toHaveLength(1)
    expect(r.grids.isBusy()).toBe(false)
  })

  it('by closing the app', async () => {
    r.answers.two = false
    await r.startFirst()
    const p = r.grids.start(r.req())
    const failed = expect(p).rejects.toThrow('The app is closing.')
    await starting()
    r.grids.close()
    await Promise.all([r.first.dispose(), r.second.dispose()])
    await failed
    expect(r.procs.every((x) => x.exited)).toBe(true)
    expect(await gridFolders()).toEqual([])
  })

  it('by stopping the first server', async () => {
    r.answers.two = false
    await r.startFirst()
    const p = r.grids.start(r.req())
    const failed = expect(p).rejects.toThrow(/own ComfyUI server was stopped/)
    await starting()
    await r.first.stop()
    await failed
    await idle()
    expect(r.proc2()?.exited).toBe(true)
  })

  /** Runs `then` when grid.json of the new sweep is written, before the start goes on. */
  const whenSaved = (then: () => Promise<void> | void): void => {
    const g = r.grids as unknown as { persist: (...a: unknown[]) => Promise<void> }
    const real = g.persist.bind(r.grids)
    vi.spyOn(g, 'persist').mockImplementationOnce(async (...a) => {
      await real(...a)
      await then()
    })
  }

  it('by Cancel in the last moment, while the new sweep is saved: no sweep, no folder, no prompt', async () => {
    await r.startFirst()
    whenSaved(async () => {
      expect(await gridFolders()).toEqual(['g1'])
      // Its record would read as a sweep that was cut off.
      expect(await r.grids.list()).toEqual([])
      expect(r.grids.cancelStart()).toBe(true)
    })
    await expect(r.grids.start(r.req())).rejects.toThrow(GRID_START_CANCELLED)
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(await gridFolders()).toEqual([])
    expect(r.jobs).toEqual([])
    expect([r.comfy1.seen, r.comfy2.seen]).toEqual([[], []])
    expect((await r.ended((await r.grids.start(r.req())).id)).status).toBe('done')
  })

  it('by stopping the first server in that moment', async () => {
    await r.startFirst()
    whenSaved(async () => {
      await r.first.stop()
    })
    await expect(r.grids.start(r.req())).rejects.toBeInstanceOf(TargetError)
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(await gridFolders()).toEqual([])
    expect(r.jobs).toEqual([])
  })
})

describe('Cancel while both cards render', () => {
  const running = async (): Promise<string> => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 2
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1, 'both cards to render')
    return id
  }
  const states = (job: GridJob, pages: number[]): string[] => job.cells.filter((c) => pages.includes(gridRowParts(job.request, c.row).page)).map((c) => c.status)

  it('stops only the prompts of this sweep, each on its own server', async () => {
    const id = await running()
    const job = await r.grids.cancel(id)
    expect(job.status).toBe('cancelled')
    expect(job.lanes?.map((l) => l.status)).toEqual(['cancelled', 'cancelled'])
    expect(r.comfy1.interrupted).toEqual(['card1-p2'])
    expect(r.comfy2.interrupted).toEqual(['card2-p2'])
    expect(job.cells.filter((c) => c.status === 'done')).toHaveLength(2)
    expect((await record(id)).job.status).toBe('cancelled')
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect([r.comfy1.seen.length, r.comfy2.seen.length]).toEqual([2, 2])
  })

  it('when the second server does not answer the cancel, that server is stopped', async () => {
    const id = await running()
    r.comfy2.stopFails = true
    const job = await r.grids.cancel(id)
    expect(job.status).toBe('cancelled')
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    // Nothing of the second card's part goes on in the app either.
    const { lanes } = (r.grids as unknown as { jobs: Array<{ lanes: Array<{ cancelled: boolean }> }> }).jobs[0]
    expect(lanes.map((l) => l.cancelled)).toEqual([true, true])
  })

  it('when neither answers: the second server is stopped, the first card goes on and the error says so', async () => {
    const id = await running()
    r.comfy1.stopFails = r.comfy2.stopFails = true
    await expect(r.grids.cancel(id)).rejects.toThrow(/RTX 5060 Ti was stopped\. Cancel again/)
    await until(() => r.proc2()?.exited === true, 'the second server to stop')
    expect(((await r.grids.list()).find((j) => j.id === id) as GridJob).lanes?.map((l) => l.status)).toEqual(['running', 'cancelled'])
    r.comfy1.stopFails = false
    expect((await r.grids.cancel(id)).status).toBe('cancelled')
  })

  it('when the first server does not answer: it goes on, the second card stays cancelled, and a second Cancel ends it', async () => {
    const id = await running()
    r.comfy1.stopFails = true
    await expect(r.grids.cancel(id)).rejects.toThrow(/did not reach the server on NVIDIA GeForce RTX 4060 Ti.*RTX 5060 Ti was stopped\. Cancel again/)
    const now = (await r.grids.list()).find((j) => j.id === id) as GridJob
    expect(now.status).toBe('running')
    expect(now.lanes?.map((l) => l.status)).toEqual(['running', 'cancelled'])
    expect(states(now, [2, 3]).sort()).toEqual(['cancelled', 'cancelled', 'cancelled', 'done'])
    await until(() => r.proc2()?.exited === true, 'the second server to stop')
    r.comfy1.stopFails = false
    expect((await r.grids.cancel(id)).status).toBe('cancelled')
    await idle()
  })

  it('and without a second Cancel the first card renders its pages to the end; the sweep is still cancelled', async () => {
    const id = await running()
    r.comfy1.stopFails = true
    await expect(r.grids.cancel(id)).rejects.toThrow(/that card goes on/)
    r.comfy1.release()
    const job = await r.ended(id)
    expect(job.status).toBe('cancelled')
    expect(states(job, [0, 1])).toEqual(['done', 'done', 'done', 'done'])
    expect(job.lanes?.map((l) => l.status)).toEqual(['done', 'cancelled'])
  })
})

describe('a server is lost', () => {
  it('the second: its unfinished cells say why, the first card finishes', async () => {
    r.comfy2.holdFrom = 2
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    await until(() => r.comfy2.holding === 1)
    r.proc2()?.sayErr('torch.OutOfMemoryError\n')
    r.proc2()?.exit(1)
    r.comfy2.die()
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.lanes?.map((l) => l.status)).toEqual(['done', 'error'])
    const second = job.cells.filter((c) => gridRowParts(job.request, c.row).page >= 2)
    expect(second.map((c) => c.status).sort()).toEqual(['done', 'error', 'error', 'error'])
    expect(second.find((c) => c.status === 'error')?.error).toMatch(/The second server \(NVIDIA GeForce RTX 5060 Ti\) was lost: The ComfyUI server stopped unexpectedly/)
    expect(job.cells.filter((c) => gridRowParts(job.request, c.row).page < 2).every((c) => c.status === 'done')).toBe(true)
    expect(job.referencesError).toMatch(/second server was lost/)
    await idle()
  })

  it('the first, stopped by the user: the sweep ends in error and the second server is stopped', async () => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 2
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1)
    await r.first.stop()
    const job = await r.ended(id)
    expect(job.status).toBe('error')
    expect(job.error).toMatch(/own ComfyUI server was stopped/)
    await idle()
    expect(r.proc2()?.exited).toBe(true)
    expect(r.comfy2.seen).toHaveLength(2)
  })

  it('the first, by a crash or a lost connection', async () => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 1
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1)
    r.comfy1.die()
    const job = await r.ended(id)
    expect(job.status).toBe('error')
    expect(job.error).toMatch(/Lost the connection to ComfyUI/)
    await idle()
    expect(r.proc2()?.exited).toBe(true)
  })
})

describe('a prompt the server may still render when its part ends without a cancel', () => {
  const both = async (): Promise<string> => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 1
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1)
    return id
  }

  it('is taken back on both cards when the first server is lost', async () => {
    const id = await both()
    r.comfy1.lost = true
    expect((await r.ended(id)).status).toBe('error')
    await until(() => r.comfy1.interrupted.length === 1 && r.comfy2.interrupted.length === 1, 'both prompts to be taken back')
    expect([r.comfy1.interrupted, r.comfy2.interrupted]).toEqual([['card1-p1'], ['card2-p1']])
  })

  it('is taken back on both cards when the first server is stopped', async () => {
    const id = await both()
    await r.first.stop()
    expect((await r.ended(id)).status).toBe('error')
    await until(() => r.comfy1.interrupted.length === 1 && r.comfy2.interrupted.length === 1, 'both prompts to be taken back')
  })

  it('is taken back on the second card when only that one is lost', async () => {
    const id = await both()
    r.comfy2.lost = true
    await until(() => r.comfy2.interrupted.length === 1, 'its prompt to be taken back')
    expect(r.comfy1.interrupted).toEqual([])
    r.comfy1.release()
    expect((await r.ended(id)).status).toBe('done')
  })

  it('is taken back on one card too, and the sweep does not wait for the answer', async () => {
    r.comfy1.holdFrom = 1
    await r.startFirst()
    const { id } = await r.grids.start(r.oneCard())
    await until(() => r.comfy1.holding === 1)
    const asked: string[][] = []
    r.comfy1.client.deletePending = (ids) => {
      asked.push(ids)
      return new Promise(() => undefined)
    }
    r.comfy1.lost = true
    const job = await r.ended(id)
    expect(job.status).toBe('error')
    expect(job.error).toMatch(/Lost the connection/)
    expect(asked).toEqual([['card1-p1']])
  })

  it('is only taken from the queue, never interrupted, on a server the app did not start', async () => {
    r.live.mode = 'url'
    r.comfy2.holdFrom = 1
    const { id } = await r.grids.start(r.oneCard())
    await until(() => r.comfy2.holding === 1)
    r.comfy2.lost = true
    expect((await r.ended(id)).status).toBe('error')
    await until(() => r.comfy2.deleted.length === 1, 'its prompt to be taken back')
    await new Promise((done) => setTimeout(done, 20))
    expect([r.comfy2.deleted, r.comfy2.interrupted]).toEqual([[['card2-p1']], []])
  })
})

describe('Model A alone of a sweep on two cards', () => {
  const store = async (id: string): Promise<{ pureARender?: Record<string, unknown> }> => JSON.parse(await readFile(join(r.gridsDir, id, 'scores.json'), 'utf8'))

  it('is rendered on the card of each page and recorded with it', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.referencesError).toBeNull()
    expect(r.comfy1.seen.slice(4)).toEqual(['A|one|5', 'A|two|5'])
    expect(r.comfy2.seen.slice(4)).toEqual(['A|three|5', 'A|four|5'])
    const render = (await store(id)).pureARender
    expect(render).toMatchObject({ files: [0, 1, 2, 3].map((p) => `ref-a-p${p}.png`), cards: [CARD1, CARD1, CARD2, CARD2] })
    expect(await imageOf(id, 'ref-a-p1.png')).toBe('card1:A|two|5')
    expect(await imageOf(id, 'ref-a-p2.png')).toBe('card2:A|three|5')
    expect((await readdir(join(r.gridsDir, id))).filter((n) => n.startsWith('ref-a-new'))).toEqual([])
  })

  it('that fails never fails the sweep and leaves no half set', async () => {
    r.comfy2.failWhen = (what) => what === 'A|four|5'
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.cells.every((c) => c.status === 'done')).toBe(true)
    expect(job.referencesError).toMatch(/could not be rendered on NVIDIA GeForce RTX 5060 Ti: could not render A\|four\|5/)
    expect((await readdir(join(r.gridsDir, id))).filter((n) => n.startsWith('ref-'))).toEqual([])
  })

  it('is lost, not the sweep, when the first server is stopped while only that is left', async () => {
    r.comfy1.holdFrom = 5
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    await until(() => r.comfy1.holding === 1 && r.comfy2.seen.length === 6, 'only the references of card 1 to be left')
    await r.first.stop()
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.referencesError).toMatch(/was stopped/)
    await until(() => r.comfy1.interrupted.includes('card1-p5'), 'the prompt of the first card to be taken back')
  })

  it('leaves no image behind when the app was closed or crashed meanwhile: they go when the sweep is next read', async () => {
    r.comfy1.holdFrom = 6
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    const temps = async (folder: string): Promise<string[]> => (await readdir(join(r.gridsDir, folder))).filter((n) => n.startsWith('ref-a-new')).sort()
    await until(async () => (await temps(id)).length === 3, 'the references but one')
    // What a crash leaves: the same folder, with a record that says "running", unknown to this session.
    const cut = await record(id)
    cut.job.id = 'cut'
    expect(cut.job.status).toBe('running')
    const dir = join(r.gridsDir, 'cut')
    await mkdir(dir)
    await writeFile(join(dir, 'grid.json'), JSON.stringify(cut))
    for (const n of ['ref-a-new-p0.png', 'ref-a-new-p2.png', 'ref-a-p0.png', 'c0-r0.png', 'ref-a-new-p0.txt']) await writeFile(join(dir, n), 'x')

    // The score renderer uses the same names: a folder it works in is left alone.
    const d = (r.grids as unknown as { d: { deleteBlocked?: (id: string) => string | null } }).d
    d.deleteBlocked = (x) => (x === 'cut' ? 'It is being scored.' : null)
    expect((await r.grids.list()).find((j) => j.id === 'cut')?.status).toBe('cancelled')
    expect(await temps('cut')).toHaveLength(3)
    d.deleteBlocked = undefined
    await r.grids.list()
    expect((await readdir(dir)).sort()).toEqual(['c0-r0.png', 'grid.json', 'ref-a-new-p0.txt', 'ref-a-p0.png'])

    // The running sweep keeps its own, also when its folder is read as if it were an earlier one.
    const read = await (r.grids as unknown as { readRecord(id: string): Promise<GridJob | null> }).readRecord(id)
    expect(read?.status).toBe('running')
    expect(await temps(id)).toHaveLength(3)
    r.comfy1.release()
    expect((await r.ended(id)).referencesError).toBeNull()
  })

  it('is not rendered when it was not asked for', async () => {
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    const job = await r.ended(id)
    expect(job.referencesError).toBeNull()
    expect(existsSync(join(r.gridsDir, id, 'scores.json'))).toBe(false)
  })
})

describe('the fixes of 0.31.0 on two cards', () => {
  const silent = (): never => {
    throw new ComfyError('ComfyUI did not answer in time')
  }

  it('load a model file in a sub-folder by the name each server uses', async () => {
    const models = ['sub\\x.safetensors', 'sub\\y.safetensors']
    r.comfy1.info = r.comfy2.info = objectInfo(models)
    const sent: Record<string, string[]> = { card1: [], card2: [] }
    for (const c of [r.comfy1, r.comfy2]) {
      const queue = c.client.queuePrompt
      c.client.queuePrompt = (prompt, ...rest) => {
        const loader = Object.values(prompt as Record<string, { class_type: string; inputs: Record<string, unknown> }>).find((n) => n.class_type === 'UNETLoader')
        sent[c.tag].push(String(loader?.inputs.unet_name))
        return queue(prompt, ...rest)
      }
    }
    await r.startFirst()
    const over = { axis: { kind: 'modelFile' as const, loraIndex: null, values: [0, 1], models: ['sub/x.safetensors', 'sub/y.safetensors'] }, prompts: ['one', 'two'] }
    const { id } = await r.grids.start(r.req(over))
    expect((await r.ended(id)).status).toBe('done')
    expect(sent).toEqual({ card1: models, card2: models })
  })

  it('keep a card whose server is only slow to answer', async () => {
    r.comfy2.holdFrom = 1
    await r.startFirst()
    let looks = 0
    const history = r.comfy2.client.history
    r.comfy2.client.history = async (id) => (++looks <= 8 ? silent() : history(id))
    const { id } = await r.grids.start(r.req())
    await until(() => looks >= 6, 'more unanswered looks than a lost server gets')
    r.comfy2.release()
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.cells.every((c) => c.status === 'done')).toBe(true)
  })

  it('end the sweep soon when a cancel did not reach the first card and it stays silent', async () => {
    r.comfy1.holdFrom = r.comfy2.holdFrom = 1
    await r.startFirst()
    const { id } = await r.grids.start(r.req())
    await until(() => r.comfy1.holding === 1 && r.comfy2.holding === 1)
    r.comfy1.client.history = async () => silent()
    r.comfy1.stopFails = true
    await expect(r.grids.cancel(id)).rejects.toThrow(/did not reach the server/)
    const job = await r.ended(id)
    expect(job.status).toBe('error')
    expect(job.error).toMatch(/Lost the connection/)
    await idle()
  })

  it('take back the prompt of Model A alone when the first card is lost while it renders', async () => {
    r.comfy1.holdFrom = 5
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    await until(() => r.comfy1.holding === 1)
    r.comfy1.lost = true
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.referencesError).toMatch(/Lost the connection/)
    await until(() => r.comfy1.interrupted.includes('card1-p5'), 'the prompt to be taken back')
  })
})

describe('input files of a sweep on two cards', () => {
  const copy = `rulz_${createHash('sha256').update('picture').digest('hex').slice(0, 16)}_start.png`
  let folders: OwnFolders
  let sent: unknown[]

  beforeEach(async () => {
    folders = { base: join(r.root, 'base'), comfy: join(r.root, 'ComfyUI'), models: join(r.root, 'models'), path: nativePath }
    await mkdir(join(folders.comfy, 'input'), { recursive: true })
    // The sampler starts from a picture; the second loader feeds nothing, so its missing file does not count.
    await writeFile(
      r.oneCard().templatePath,
      JSON.stringify({
        ...WORKFLOW,
        '6': { ...WORKFLOW['6'], inputs: { ...WORKFLOW['6'].inputs, latent_image: ['11', 0] } },
        '10': { class_type: 'LoadImage', inputs: { image: 'start.png [temp]' } },
        '11': { class_type: 'VAEEncode', inputs: { pixels: ['10', 0], vae: ['7', 0] } },
        '12': { class_type: 'LoadImage', inputs: { image: 'unused.png' } }
      })
    )
    ;(r.grids as unknown as { d: { ownFolders?: () => OwnFolders } }).d.ownFolders = () => folders
    sent = []
    for (const comfy of [r.comfy1, r.comfy2]) {
      comfy.info = { ...objectInfo(), LoadImage: { input: { required: { image: [['other.png'], {}] } } }, VAEEncode: { input: { required: {} } } }
      const queue = comfy.client.queuePrompt
      comfy.client.queuePrompt = (p, ...rest) => {
        sent.push((p['10'] as { inputs: { image: string } } | undefined)?.inputs.image)
        return queue(p, ...rest)
      }
    }
  })

  it('both cards and both reference renders read the copy in the first server\'s input folder', async () => {
    await mkdir(join(folders.base, 'temp'), { recursive: true })
    await writeFile(join(folders.base, 'temp', 'start.png'), 'picture')
    await r.startFirst()
    const { id } = await r.grids.start(r.req({}, { references: true }))
    const job = await r.ended(id)
    expect(job.status).toBe('done')
    expect(job.referencesError).toBeNull()
    expect(sent).toEqual(Array(12).fill(copy))
    expect(await readFile(join(folders.base, 'input', copy), 'utf8')).toBe('picture')
    expect(job.files).toMatchObject([{ kind: 'input', name: 'start.png [temp]' }])
  })

  it('refuses a missing file before a second server is started', async () => {
    await r.startFirst()
    await expect(r.grids.start(r.req())).rejects.toThrow('"start.png" (looked in')
    await idle()
    expect(r.proc2()).toBeUndefined()
    expect(await gridFolders()).toEqual([])
    expect(sent).toEqual([])
  })
})
