// The small parts of a sweep on two cards: how pages are split, which records are sound, what each server is started with, and
// who may use which card.
import { readFileSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { gridRecordVersion, splitPages, type GridJob, type GridRequest } from '@shared/grid'
import { referenceRenderProblem } from '@shared/scores'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '@shared/types'
import { ScoreService } from '../src/main/grid/scores'
import { ScoreStore } from '../src/main/grid/scoreStore'
import { filesOf, serverDifference, twoCardRecordReadable, twoGpuProblems } from '../src/main/grid/twoGpu'
import { deviceIssues } from '../src/main/quant/measure'
import { buildServerArgs } from '../src/main/server/launch'
import { scanForFreePort } from '../src/main/server/ports'
import { runPreflight } from '../src/main/server/preflight'
import { FakeHostFactory } from './fixtures/fakeHosted'
import { CARD1, CARD2, makeRig, objectInfo, recipe, until, WORKFLOW, type Rig } from './fixtures/twoGpu'
import { makeGrid } from './scores-helpers'

// Waits here end on an event, so a slow PC only needs more time.
vi.setConfig({ testTimeout: 30_000, hookTimeout: 30_000 })

const req = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe,
  axis: { kind: 'ratio', loraIndex: null, values: [0.2, 0.8] },
  prompts: ['one', 'two', 'three'],
  seed: 5,
  templatePath: 'C:\\t\\w.json',
  twoGpus: { first: CARD1, second: CARD2, confirmed: [], references: true },
  ...over
})

describe('splitting pages', () => {
  it('halves them in order; the extra page goes to the faster card, else to the first', () => {
    expect(splitPages(2)).toEqual([[0], [1]])
    expect(splitPages(4, 8.9, 12)).toEqual([[0, 1], [2, 3]])
    expect(splitPages(3)).toEqual([[0, 1], [2]])
    expect(splitPages(3, 12, 8.9)).toEqual([[0, 1], [2]])
    expect(splitPages(3, 8.9, 12)).toEqual([[0], [1, 2]])
    expect(splitPages(3, 12, 12)).toEqual([[0, 1], [2]])
    // One capability alone says nothing about which card is faster.
    expect(splitPages(3, undefined, 12)).toEqual([[0, 1], [2]])
  })

  it('every page is on exactly one card, for every page count', () => {
    for (let n = 2; n <= 12; n++) {
      const [a, b] = splitPages(n, 1, 2)
      expect([...a, ...b].sort((x, y) => x - y)).toEqual([...Array(n).keys()])
      expect(Math.abs(a.length - b.length)).toBeLessThanOrEqual(1)
    }
  })
})

describe('requests and records', () => {
  it('a request must name two different cards and have two pages', () => {
    expect(twoGpuProblems(req())).toEqual([])
    expect(twoGpuProblems(req({ prompts: ['one'] }))[0]).toMatch(/at least 2 prompts/)
    expect(twoGpuProblems(req({ prompts: ['one'], rowKind: 'seeds', seeds: [1, 2] }))).toEqual([])
    expect(twoGpuProblems(req({ twoGpus: { first: CARD1, second: { ...CARD2, index: 0 }, confirmed: [], references: true } }))[0]).toMatch(/different/)
    expect(twoGpuProblems(req({ twoGpus: { first: CARD1 } as never }))[0]).toMatch(/not valid/)
  })

  it('only a sweep on two cards gets record version 3', () => {
    expect(gridRecordVersion(req())).toBe(3)
    expect(gridRecordVersion(req({ twoGpus: undefined })) ?? 0).toBeLessThan(3)
  })

  it('a record is only read when its two cards share out every page once', () => {
    const lane = (card: typeof CARD1, pages: number[]): unknown => ({ card, pages, status: 'done', phase: 'cells', progress: null, error: null })
    const ok = (lanes: unknown): boolean => twoCardRecordReadable(req() as never, { lanes } as GridJob)
    expect(ok([lane(CARD1, [0, 1]), lane(CARD2, [2])])).toBe(true)
    expect(ok([lane(CARD1, [0, 1]), lane(CARD2, [1, 2])])).toBe(false)
    expect(ok([lane(CARD1, [0]), lane(CARD2, [2])])).toBe(false)
    expect(ok([lane(CARD1, [0, 1, 2]), lane(CARD2, [])])).toBe(false)
    expect(ok([lane(CARD2, [0, 1]), lane(CARD1, [2])])).toBe(false)
    expect(ok([lane(CARD1, [0, 1]), lane(CARD2, [3])])).toBe(false)
    expect(ok([lane(CARD1, [0, 1])])).toBe(false)
    expect(ok(undefined)).toBe(false)
  })
})

describe('what the second server must have', () => {
  it('the files that count for memory are the ones the merge loads', () => {
    const loras = [{ name: 'l.safetensors', strength: 1, clipStrength: 1 }]
    const names = (r: unknown): string[] => filesOf(r).models.map((m) => m.name)
    expect(filesOf(req({ recipe: { ...recipe, loras } }))).toEqual({
      models: [
        { kind: 'diffusion', name: 'a.safetensors' },
        { kind: 'diffusion', name: 'b.safetensors' }
      ],
      loras: ['l.safetensors']
    })
    expect(names(req({ recipe: { ...recipe, mode: 'bake', c: 'c.safetensors' } }))).toEqual(['a.safetensors'])
    expect(names(req({ recipe: { ...recipe, mode: 'addDifference', c: 'c.safetensors' } }))).toEqual(['a.safetensors', 'b.safetensors', 'c.safetensors'])
    expect(filesOf(req({ axis: { kind: 'modelFile', loraIndex: null, values: [0, 1], models: ['x.safetensors', 'y.safetensors'] }, recipe: { ...recipe, loras } }))).toEqual({
      models: [
        { kind: 'diffusion', name: 'x.safetensors' },
        { kind: 'diffusion', name: 'y.safetensors' }
      ],
      loras: []
    })
    expect(filesOf({})).toEqual({ models: [], loras: [] })
  })

  it('names a node or a file only the first server has', () => {
    const prompt = { ...WORKFLOW, '1': { class_type: 'UNETLoader', inputs: { unet_name: 'sub/a.safetensors', weight_dtype: 'default' } } }
    const first = objectInfo(['sub\\a.safetensors'])
    expect(serverDifference(first, objectInfo(['sub/a.safetensors']), WORKFLOW, [prompt])).toBeNull()
    expect(serverDifference(first, objectInfo(['b.safetensors']), WORKFLOW, [prompt])).toMatch(/lists "sub\/a\.safetensors", but the second server does not/)
    const noVae = objectInfo(['sub\\a.safetensors'])
    delete noVae.VAELoader
    expect(serverDifference(first, noVae, WORKFLOW, [prompt])).toMatch(/has no VAELoader node/)
    // A node of the workflow that neither has is no difference: the sweep may leave it out.
    const extra = { ...WORKFLOW, '99': { class_type: 'Unknown', inputs: {} } }
    expect(serverDifference(first, first, extra, [prompt])).toBeNull()
  })
})

describe('server start', () => {
  const s: OwnServerSettings = { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\ai\\ComfyUI', baseDir: 'C:\\b\\comfy', device: { kind: 'gpu', ...CARD1 } }

  it('--input-directory is only there when the app asks for it', () => {
    expect(buildServerArgs(s, 8288).args).not.toContain('--input-directory')
    const args = buildServerArgs(s, 8289, 'C:\\b\\comfy\\input').args
    expect(args[args.indexOf('--input-directory') + 1]).toBe('C:\\b\\comfy\\input')
  })

  it('a reserved port is skipped even while nothing listens on it, by the scan and by the start checks', async () => {
    expect((await scanForFreePort(8300, 5, async () => true, [8300, 8301])).port).toBe(8302)
    expect((await scanForFreePort(8300, 5, async () => true)).port).toBe(8300)
    const start = 21_000 + (process.pid % 20_000)
    const base = { settings: { ...s, portStart: start }, listGpus: async () => [], probe: async () => null, ownRunning: false, ownPort: null, isFile: async () => true }
    const free = (await runPreflight(base)).port as number
    expect((await runPreflight({ ...base, reservedPorts: [free] })).port).not.toBe(free)
  })
})

describe('who uses a card', () => {
  const gpus = [CARD1, CARD2].map((c) => ({ index: c.index, name: c.name, memoryTotalMiB: 16380, memoryUsedMiB: 0 })) as never
  const codes = (index: number, secondServerGpu: number | null): string[] =>
    deviceIssues({ device: { kind: 'gpu', index, name: '' }, memCapGb: null, benchmark: false } as never, { gpus, computeCaps: {}, ownServerGpu: 0, secondServerGpu, lpips: 'x' })
      .filter((i) => i.code.startsWith('gpu-second'))
      .map((i) => `${i.level} ${i.code}`)

  it('Quantize refuses the card a sweep\'s second server holds', () => {
    expect(codes(1, 1)).toEqual(['block gpu-second-server'])
    expect(codes(1, null)).toEqual([])
    expect(codes(0, 1)).toEqual([])
  })

  it('the app closes, checks and shares both servers (index.ts)', () => {
    const src = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    expect(src).toMatch(/Promise\.all\(\[ownServer\.dispose\(\), secondServer\.dispose\(\)/)
    expect(src).toContain('reservedPorts: secondServer.reservedPorts()')
    expect(src).toContain('secondServerGpu: () => secondServer.gpu()')
    expect(src).toContain('second: secondServer')
    expect(src).toContain('void secondServer.cleanStale(settings.get().ownServer)')
    for (const c of ['grid:checkTwoGpus', 'grid:cancelStart', 'grid:twoGpuState', 'server2:state', 'server2:log']) expect(src).toContain(`handle('${c}'`)
    for (const c of ['grid:twoGpuState', 'server2:state', 'server2:log']) expect(src).toContain(`broadcast('${c}'`)
  })
})

describe('scores of a sweep on two cards', () => {
  let r: Rig | null = null
  afterEach(async () => {
    await r?.cleanUp()
    r = null
  })

  it('a later render of Model A alone is refused; one-card sweeps are not', async () => {
    expect(referenceRenderProblem(req())).toMatch(/two cards/)
    expect(referenceRenderProblem(req({ twoGpus: undefined }))).toBeNull()
    r = await makeRig()
    const rig = r
    await rig.startFirst()
    const { id } = await rig.grids.start(rig.req({}, { references: true }))
    await rig.ended(id)
    const idle = (): Promise<void> => until(() => !rig.grids.isBusy(), 'the second server to be gone')
    await idle()
    const plain = await rig.grids.start(rig.req())
    await rig.ended(plain.id)
    await idle()
    const seen = rig.comfy1.seen.length
    const host = new FakeHostFactory()
    const svc = new ScoreService({
      settings: () => rig.live.own,
      appVersion: '1',
      gridsDir: rig.gridsDir,
      grids: rig.grids,
      client: () => rig.comfy1.client,
      getConnection: async () => ({ url: rig.first.state().url, reachable: true, own: true, sharedQueueAccepted: true, version: '0.49.0' }),
      engineDir: () => 'C:\\e',
      helpersDir: 'C:\\h',
      lpipsDir: 'C:\\l',
      start: host.start,
      pythonExists: () => true
    } as never)
    try {
      // The images the sweep made itself are there to compare with, and are the only ones there will be.
      expect((await svc.scores(id)).pureA).toMatchObject({ cards: [CARD1, CARD1, CARD2, CARD2] })
      await expect(svc.start(id, { kind: 'pureA' } as never, true)).rejects.toThrow(/two cards/)
      await expect(svc.start(plain.id, { kind: 'pureA' } as never, false)).rejects.toThrow(/two cards/)
      expect(rig.comfy1.seen).toHaveLength(seen)

      // A set whose cards do not match the pages is not used: it would compare images of different cards.
      const file = join(rig.gridsDir, id, 'scores.json')
      const saved = JSON.parse(await readFile(file, 'utf8'))
      saved.pureARender.cards = [CARD1, CARD1, CARD1, CARD2]
      await writeFile(file, JSON.stringify(saved))
      expect((await svc.scores(id)).pureA).toBeNull()
    } finally {
      await svc.dispose()
    }
  })

  it('the cards of the references survive the scores file; a list that does not fit drops the render', async () => {
    r = await makeRig()
    const { job } = await makeGrid(r.gridsDir, 'x')
    const store = new ScoreStore(r.gridsDir, '1')
    const render = { files: ['ref-a-p0.png', 'ref-a-p1.png'], serverUrl: 'http://127.0.0.1:8288', serverVersion: null, renderedAt: 1 }
    const read = async (cards: unknown): Promise<unknown> => {
      await store.update(job, (f) => {
        f.pureARender = { ...render, cards } as never
      })
      return (await store.read(job)).file?.pureARender?.cards
    }
    expect(await read([CARD1, CARD2])).toEqual([CARD1, CARD2])
    expect(await read([CARD1])).toBeUndefined()
    expect(await read([CARD1, 'x'])).toBeUndefined()
  })
})
