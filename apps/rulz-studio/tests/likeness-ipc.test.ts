import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { LoraInfo, TestSpec, TestStatus } from '../src/shared/types'
import type { LikenessApi } from '../src/shared/likeness'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'
import { createHandlers, registerIpc, type IpcDeps } from '../src/main/ipc'
import { createLikenessHandlers } from '../src/main/likeness/handlers'
import { createTestService } from '../src/main/tests'
import { makeGridPng, waitFor } from './helpers/fakeClient'
import { createHarness, makeSettings, seededRandom, type Harness } from './helpers/fakeRecipes'

const settings = makeSettings({ values: { prompt: 'a cat', seed: 11, steps: 4 }, loras: [{ file: 'a.safetensors', strength: 1, triggers: [] }] })
const spec: TestSpec = { name: 'strength', base: settings, x: { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }, seeds: [11], gpu: 'both' }

function makeDeps() {
  const order: string[] = []
  const gate = {
    hasPerson: vi.fn((id: string) => id === 'p1'),
    attach: vi.fn((testId: string, personId: string) => {
      order.push(`attach ${testId} ${personId}`)
      return true
    }),
    gridSaved: vi.fn()
  }
  const tests = {
    run: vi.fn(async () => {
      order.push('run')
      return { run: { id: 't1' }, cells: [], needsGrid: false }
    }),
    list: vi.fn(() => []),
    saveGrid: vi.fn(async () => 't1-1')
  }
  const h = createHandlers({ tests, likeness: gate } as unknown as IpcDeps)
  return { h, gate, tests, order }
}

describe('tests.run with a person', () => {
  it('checks the person before anything is queued, and attaches the record after the run', async () => {
    const { h, gate, tests, order } = makeDeps()
    expect(() => h['tests.run'](spec, 'nobody')).toThrow(/not in the list/)
    expect(tests.run).not.toHaveBeenCalled()
    const st = (await h['tests.run'](spec, 'p1')) as TestStatus
    expect(st.run.id).toBe('t1')
    expect(order).toEqual(['run', 'attach t1 p1'])
    expect(gate.hasPerson).toHaveBeenCalledWith('nobody')
  })

  it('runs as before without a person', async () => {
    const { h, gate, tests } = makeDeps()
    await h['tests.run'](spec)
    await h['tests.run'](spec, null)
    expect(tests.run).toHaveBeenCalledTimes(2)
    expect(gate.attach).not.toHaveBeenCalled()
  })

  it('refuses a person id that is not an id, and a spec that is not valid', () => {
    const { h, tests } = makeDeps()
    for (const bad of ['', '../x', 'a b', 5, {}]) expect(() => h['tests.run'](spec, bad), String(bad)).toThrow()
    expect(() => h['tests.run']({ ...spec, name: '' }, 'p1')).toThrow()
    expect(tests.run).not.toHaveBeenCalled()
  })

  it('a person that is gone by the time the run is over leaves a test without scores, not an error', async () => {
    const { h, gate } = makeDeps()
    gate.attach.mockReturnValueOnce(false)
    await expect(h['tests.run'](spec, 'p1')).resolves.toBeDefined()
  })
})

describe('tests.saveGrid with scoresAt', () => {
  const png = makeGridPng(10, 10)
  it('tells the likeness service which scores the grid shows, after the save worked', async () => {
    const { h, gate, tests } = makeDeps()
    await expect(h['tests.saveGrid']('t1', png, 1234)).resolves.toBe('t1-1')
    expect(gate.gridSaved).toHaveBeenCalledWith('t1', 1234)
    await h['tests.saveGrid']('t1', png)
    expect(gate.gridSaved).toHaveBeenCalledTimes(1)
    tests.saveGrid.mockRejectedValueOnce(new Error('already'))
    await expect(h['tests.saveGrid']('t1', png, 5)).rejects.toThrow('already')
    expect(gate.gridSaved).toHaveBeenCalledTimes(1)
  })
  it('refuses a scoresAt that is not a number', () => {
    const { h, tests } = makeDeps()
    for (const bad of ['5', NaN, Infinity, -1, {}]) expect(() => h['tests.saveGrid']('t1', png, bad), String(bad)).toThrow()
    expect(tests.saveGrid).not.toHaveBeenCalled()
  })
})

describe('likeness handlers', () => {
  function fake(): { api: LikenessApi; calls: Record<string, unknown[]> } {
    const calls: Record<string, unknown[]> = {}
    const spy = (name: string) => async (...a: unknown[]) => {
      calls[name] = a
      return undefined as never
    }
    const api = {
      state: spy('state'),
      downloadModels: spy('downloadModels'),
      people: { list: spy('list'), save: spy('save'), remove: spy('remove'), pick: spy('pick') },
      list: spy('l'),
      get: spy('get'),
      score: spy('score'),
      cancel: spy('cancel'),
      redrawGrid: spy('redraw')
    } as unknown as LikenessApi
    return { api, calls }
  }

  it('check their arguments', async () => {
    const { api, calls } = fake()
    const h = createLikenessHandlers(api)
    expect(Object.keys(h).sort()).toEqual(
      ['likeness.state', 'likeness.downloadModels', 'likeness.people.list', 'likeness.people.save', 'likeness.people.remove', 'likeness.people.pick', 'likeness.list', 'likeness.get', 'likeness.score', 'likeness.cancel', 'likeness.redrawGrid'].sort()
    )
    await h['likeness.people.pick']('folder')
    expect(calls.pick).toEqual(['folder'])
    expect(() => h['likeness.people.pick']('anything')).toThrow()
    await h['likeness.score']('t1', 'p1')
    expect(calls.score).toEqual(['t1', 'p1'])
    for (const bad of [undefined, '', '../x', 5]) {
      expect(() => h['likeness.score'](bad, 'p1')).toThrow()
      expect(() => h['likeness.score']('t1', bad)).toThrow()
      expect(() => h['likeness.cancel'](bad)).toThrow()
      expect(() => h['likeness.redrawGrid'](bad)).toThrow()
      expect(() => h['likeness.get'](bad)).toThrow()
    }
  })

  it('takes a person with a name and path lists, and nothing else shaped otherwise', async () => {
    const { api, calls } = fake()
    const h = createLikenessHandlers(api)
    await h['likeness.people.save']({ name: 'Ann', photos: ['C:\\a.png'], bodyPhotos: [] })
    expect(calls.save).toEqual([{ name: 'Ann', photos: ['C:\\a.png'], bodyPhotos: [] }])
    await h['likeness.people.save']({ id: 'p1', name: 'Ann', photos: ['C:\\a.png'] })
    expect(calls.save).toEqual([{ id: 'p1', name: 'Ann', photos: ['C:\\a.png'], bodyPhotos: [] }])
    for (const bad of [null, 'x', {}, { name: '', photos: ['C:\\a'] }, { name: 'A', photos: [] }, { name: 'A', photos: 'C:\\a' }, { name: 'A', photos: [5] }, { name: 'A', photos: ['a'], bodyPhotos: 'x' }, { name: 'x'.repeat(61), photos: ['C:\\a'] }, { id: '../x', name: 'A', photos: ['C:\\a'] }]) {
      expect(() => h['likeness.people.save'](bad), JSON.stringify(bad)).toThrow()
    }
  })

  it('are only registered when the call comes from the app window', () => {
    const { api } = fake()
    const registered: Record<string, (e: unknown, ...a: unknown[]) => unknown> = {}
    registerIpc({ handle: (c, l) => void (registered[c] = l) }, createLikenessHandlers(api), (e) => e === 'window')
    expect(Object.keys(registered).every((c) => c.startsWith('studio:likeness.'))).toBe(true)
    expect(() => registered['studio:likeness.state']('phone')).toThrow(/app window/)
    expect(() => registered['studio:likeness.state']('window')).not.toThrow()
  })
})

describe('the phone cannot reach it', () => {
  it('no likeness call, and neither tests.run nor tests.saveGrid, is open to a phone; no likeness event goes out', () => {
    for (const ch of PHONE_INVOKE) {
      expect(ch.startsWith('likeness.'), ch).toBe(false)
      expect(ch).not.toBe('tests.run')
      expect(ch).not.toBe('tests.saveGrid')
    }
    expect(PHONE_EVENTS.has('likeness')).toBe(false)
  })
  it('the handlers the phone host is given do not hold them', () => {
    const h = createHandlers({} as unknown as IpcDeps)
    expect(Object.keys(h).filter((k) => k.startsWith('likeness.'))).toEqual([])
    for (const ch of PHONE_INVOKE) if (!ch.startsWith('phone.')) expect(h[ch], ch).toBeDefined()
  })
  it('the main process hands them to registerIpc only', () => {
    const index = readFileSync(resolve(__dirname, '../src/main/index.ts'), 'utf8')
    const uses = index.split(/\r?\n/).filter((l) => l.includes('likenessHandlers'))
    expect(uses).toHaveLength(2) // the declaration, and the spread into registerIpc
    expect(uses.some((l) => l.includes('registerIpc'))).toBe(true)
    expect(index).not.toMatch(/createStudioPhoneHost\(\{[^}]*likeness/s)
  })
})

// ---- the grid waits for the scores ----------------------------------------------------------------------------------------------
let h: Harness | undefined
afterEach(() => {
  h?.close()
  h = undefined
})

describe('the test service and holdGrid', () => {
  const lora = (file: string): LoraInfo => ({ file, familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none' })

  it('needsGrid stays false while the scores are made, becomes true when they are done, and saving the grid works', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    for (const f of h.fakes) f.online = true
    await h.scheduler.start()
    let hold = true
    const emitted: TestStatus[][] = []
    const svc = createTestService({
      appDataDir: h.appData,
      recipes: h.recipes,
      scheduler: h.scheduler,
      library: h.library,
      loras: async () => [lora('a.safetensors')],
      holdGrid: () => hold,
      onTests: (t) => emitted.push(t),
      random: seededRandom(5)
    })
    const st = await svc.run(spec)
    await waitFor(() => svc.list()[0]?.cells.every((c) => c.state === 'done') === true, 8000, 'test done')
    expect(svc.list()[0].needsGrid).toBe(false) // all done, but held
    hold = false
    svc.refresh()
    expect(emitted[emitted.length - 1][0].needsGrid).toBe(true)
    expect(await svc.saveGrid(st.run.id, makeGridPng(100, 50))).toBe(`${st.run.id}-1`)
    expect(svc.list()[0].needsGrid).toBe(false)
  })

  it('without holdGrid nothing changes', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    for (const f of h.fakes) f.online = true
    await h.scheduler.start()
    const svc = createTestService({
      appDataDir: h.appData,
      recipes: h.recipes,
      scheduler: h.scheduler,
      library: h.library,
      loras: async () => [lora('a.safetensors')],
      onTests: () => undefined,
      random: seededRandom(5)
    })
    await svc.run(spec)
    await waitFor(() => svc.list()[0]?.needsGrid === true, 8000, 'needs a grid')
  })

  it('saveGrid is refused while the scores are made, also when they are asked for just before the picture is filed', async () => {
    h = createHarness({ servers: [{ name: 'fast', autoMs: 5 }] })
    for (const f of h.fakes) f.online = true
    await h.scheduler.start()
    let hold = false
    let calls = 0
    let trueAt = -1
    const svc = createTestService({
      appDataDir: h.appData,
      recipes: h.recipes,
      scheduler: h.scheduler,
      library: h.library,
      loras: async () => [lora('a.safetensors')],
      holdGrid: () => {
        calls++
        return hold || calls === trueAt
      },
      onTests: () => undefined,
      random: seededRandom(5)
    })
    const a = await svc.run(spec)
    const b = await svc.run({ ...spec, name: 'second' })
    await waitFor(() => svc.list().every((t) => t.cells.every((c) => c.state === 'done')), 8000, 'both done')

    hold = true
    await expect(svc.saveGrid(a.run.id, makeGridPng(100, 50))).rejects.toThrow(/still being made/)
    expect(h.library.get(`${a.run.id}-1`)).toBeNull()

    // how many times saveGrid asks when nothing holds it: the last ask is the one right before the picture is filed
    hold = false
    calls = 0
    let asks = 0
    const addGrid = h.library.addGrid.bind(h.library)
    h.library.addGrid = async (r) => {
      asks = calls // the asks made before the picture is filed
      return addGrid(r)
    }
    await svc.saveGrid(a.run.id, makeGridPng(100, 50))
    expect(asks).toBeGreaterThanOrEqual(2)

    calls = 0
    trueAt = asks // the last ask says yes
    await expect(svc.saveGrid(b.run.id, makeGridPng(100, 50))).rejects.toThrow(/still being made/)
    expect(h.library.get(`${b.run.id}-1`)).toBeNull()
    trueAt = -1
    await expect(svc.saveGrid(b.run.id, makeGridPng(100, 50))).resolves.toBe(`${b.run.id}-1`)
  })
})
