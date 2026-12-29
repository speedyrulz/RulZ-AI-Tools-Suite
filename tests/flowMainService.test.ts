import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Obj } from '@shared/flow/contract'
import type { FlowRequest, Workflow } from '@shared/flow/run'
import { FLOW_CHANNELS, type Options, type Result } from '@shared/flow/window'
import { runIdOf } from '../src/main/flowFiles'
import { flowHandlers, FlowService, looksLikePath, UNKNOWN_RUN, type FlowPort, type FlowServiceDeps } from '../src/main/flowService'
import { FlowSettingsStore } from '../src/main/flowSettings'
import { CAPTION_RENTAL, EIGHT, rentsTwice } from './flow/world'
import { makeRun, picture, tempDir, type TestRun } from './flowMainRun'

// Everything behind window.flow (src/main/flowService.ts): who may ask, what is checked, and how folders chosen in the
// window reach a workflow without the window ever naming a path.

let dir = ''
let run: TestRun
let runs: string[]
let created: { parent: string; workflow: Workflow }[]
let sent: { folder: string; request: FlowRequest }[]
let opened: string[]
let launched: string[]
let picks: (string | null)[]
let optionCalls: string[]
let optionAnswer: Result<Options>
let installed: Set<string>
let marked: string[]
let withAppRefuses: string | null
let clock: number

function service(over: Partial<FlowServiceDeps> = {}): FlowService {
  const flow: FlowPort = {
    runs: async () => [...runs],
    alive: async () => null,
    create: async (parent, workflow) => {
      created.push({ parent, workflow: workflow as Workflow })
      const folder = join(parent, workflow.name)
      runs.push(folder)
      return folder
    },
    send: async (folder, request) => {
      sent.push({ folder, request })
      return null
    },
    jobApp: async (id): Promise<Obj> =>
      id === 'trainer'
        ? { dir: 'D:\\apps\\trainer', program: 'D:\\apps\\trainer\\python.exe', args: ['-m', 'jobs'], kinds: ['dataset-check', 'train', 'lora-test'], version: '3.1.0' }
        : { problem: 'Install it first.' },
    withApp: async (appId, work) => {
      if (withAppRefuses) return { error: withAppRefuses }
      marked.push(appId)
      try {
        return { ok: await work() }
      } finally {
        marked.splice(marked.indexOf(appId), 1)
      }
    }
  }
  return new FlowService({
    flow,
    settings: new FlowSettingsStore({ userData: join(dir, 'userData'), documents: join(dir, 'Documents') }),
    token: 'a'.repeat(32),
    gpus: async () => [{ index: 0, uuid: 'GPU-1', name: 'RTX', totalMb: 32000, freeMb: 30000 }],
    freeMb: async () => 1234,
    jobApps: () => [
      { id: 'trainer', name: 'RulZ AI Trainer', kinds: ['dataset-check', 'train', 'lora-test'] },
      { id: 'crawler', name: 'RulZ Image Crawler', kinds: ['crawl'] }
    ],
    installed: (id) => (installed.has(id) ? ({ version: '3.1.0' } as never) : null),
    isBusy: () => false,
    options: async (app, kind) => {
      optionCalls.push(`${app.name} ${kind} ${marked.join()}`)
      return optionAnswer
    },
    pickFolder: async () => picks.shift() ?? null,
    openPath: async (p) => {
      opened.push(p)
      return ''
    },
    launch: async (id) => void launched.push(id),
    log: () => undefined,
    now: () => clock,
    ...over
  })
}

beforeEach(() => {
  dir = tempDir()
  run = makeRun(join(dir, 'runs'))
  runs = [run.folder]
  created = []
  sent = []
  opened = []
  launched = []
  picks = []
  optionCalls = []
  optionAnswer = { ok: { configs: [{ name: 'Fast', value: { model: 'D:\\models\\base.safetensors', steps: 10 } }] } }
  installed = new Set(['trainer'])
  marked = []
  withAppRefuses = null
  clock = 1_000_000
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const id = (): string => runIdOf(run.folder)

/** The eight steps of the pilot, with a folder to collect from and reference photos chosen in the window. */
function draft(source: unknown, references: unknown[]): { workflow: object } {
  const steps = EIGHT.steps.map((s) => ({ ...s, settings: { ...s.settings } })) as { id: string; settings: Record<string, unknown> }[]
  steps[0].settings.source = { folder: source }
  steps[7].settings.references = references
  return { workflow: { version: 1, name: 'anna', steps } }
}

describe('the graphics cards of a run', () => {
  it('are given by their UUID, as the window looks them up', async () => {
    const file = join(run.folder, 'workflow.json')
    const w = JSON.parse(readFileSync(file, 'utf8')) as { steps: { type: string; where: object }[] }
    w.steps.find((x) => x.type === 'job')!.where = { place: 'this-pc', gpu: 'GPU-1' }
    writeFileSync(file, JSON.stringify(w))
    const r = await service().run(id())
    expect('ok' in r ? r.ok.gpus['GPU-1'] : r).toMatchObject({ index: 0, name: 'RTX' })
  })
})

describe('the IPC of the Workflows window', () => {
  it('answers every channel, and only the Workflows window', async () => {
    const s = service()
    const own = { id: 'flow' }
    const handlers = flowHandlers(s, (e) => e.sender === own && e.senderFrame === own)
    const channels = Object.entries(FLOW_CHANNELS).filter(([k]) => k !== 'changed').map(([, c]) => c)
    expect([...handlers.keys()].sort()).toEqual(channels.sort())
    const overview = vi.spyOn(s, 'overview')
    for (const [, handler] of handlers) {
      await expect(handler({ sender: { id: 'launcher' } }, id())).rejects.toThrow('Only the Workflows window')
      // (a frame inside the window is not the window)
      await expect(handler({ sender: own, senderFrame: { id: 'inner' } }, id())).rejects.toThrow('Only the Workflows window')
    }
    expect(overview).not.toHaveBeenCalled()
    expect(sent).toEqual([])
    const answer = (await handlers.get(FLOW_CHANNELS.overview)!({ sender: own, senderFrame: own })) as { runs: { id: string }[] }
    expect(answer.runs.map((r) => r.id)).toEqual([id()])
  })
})

describe('the Rentals page', () => {
  it('is shown by the launcher, asked for by the Workflows window only, with nothing the window can choose', async () => {
    const openRentals = vi.fn()
    const own = { id: 'flow' }
    const handler = flowHandlers(service({ openRentals }), (e) => e.sender === own && e.senderFrame === own).get(FLOW_CHANNELS.openRentals)!
    await expect(handler({ sender: { id: 'launcher' } })).rejects.toThrow('Only the Workflows window')
    expect(openRentals).not.toHaveBeenCalled()
    expect(await handler({ sender: own, senderFrame: own }, 'https://example.com/')).toBeNull()
    expect(openRentals.mock.calls).toEqual([[]])
    expect(await service().openRentals()).toMatch(/Rentals page/)
  })
})

describe('the report of a step', () => {
  it('refuses bad ids, a review step and a step never begun', async () => {
    const s = service({ home: 'C:\\Users\\Jeff' })
    for (const bad of ['0'.repeat(16), run.folder, '../x', 7, null]) expect(await s.stepReport(bad, '4-caption')).toEqual({ error: UNKNOWN_RUN })
    for (const bad of ['9-none', '../4-caption', '4-caption/..', 3, null]) expect(await s.stepReport(id(), bad)).toHaveProperty('error')
    expect(await s.stepReport(id(), '2-review')).toHaveProperty('error')
    run.state.steps['4-caption'].attempt = 0
    run.save()
    expect(await s.stepReport(id(), '4-caption')).toHaveProperty('error')
  })

  it('lets nothing raw through', async () => {
    const key = 'hf_' + 'a1B2c3D4e5F6g7H8i9J0'
    mkdirSync(join(run.folder, 'logs'))
    writeFileSync(join(run.folder, 'logs', '4-caption.log'), `C:\\Users\\Jeff\\a ${key}\n`)
    writeFileSync(join(run.folder, 'runner.log'), `${new Date(1500).toISOString()} C:/Users/Jeff ${key}\n`)
    run.state.steps['4-caption'].error = { code: 'failed', message: `C:\\Users\\Jeff refused ${key}` }
    run.save()
    const r = await service({ home: 'C:\\Users\\Jeff' }).stepReport(id(), '4-caption')
    expect(r).toMatchObject({ ok: { log: ['%USERPROFILE%\\a (hidden)'], error: '%USERPROFILE% refused (hidden)' } })
    expect(JSON.stringify(r)).not.toContain('Jeff')
    expect(JSON.stringify(r)).not.toContain(key)
  })
})

describe('checks of what the window sends', () => {
  it('a run id must be one of the launcher\'s runs', async () => {
    const s = service()
    expect(await s.run(id())).toHaveProperty('ok')
    for (const bad of ['0'.repeat(16), run.folder, '../x', 7, null, { id: id() }]) {
      expect(await s.run(bad)).toEqual({ error: UNKNOWN_RUN })
      expect(await s.items(bad, '4-caption')).toEqual({ error: UNKNOWN_RUN })
      expect(await s.send(bad, { request: 'stop' })).toBe(UNKNOWN_RUN)
      expect(await s.openFolder(bad, null)).toBe(UNKNOWN_RUN)
      expect(await s.draftFrom(bad)).toEqual({ error: UNKNOWN_RUN })
    }
    expect(sent).toEqual([])
  })

  it('a step must be one of the workflow\'s', async () => {
    const s = service()
    run.result([picture(run, 'a1')])
    expect(await s.items(id(), '4-caption')).toHaveProperty('ok')
    for (const bad of ['9-none', '../4-caption', '4-caption/..', 3, null]) expect(await s.items(id(), bad)).toHaveProperty('error')
    expect(await s.openFolder(id(), '..\\..')).toMatch(/no such step/)
    expect(await s.openInApp(id(), '9-none')).toMatch(/no such step/)
  })

  it('a request must be one that fits a workflow', async () => {
    const s = service()
    for (const bad of [{ request: 'format' }, { request: 'continue', step: '2-review' }, 'stop', null]) {
      expect(await s.send(id(), bad)).toBe('This request does not fit a workflow.')
    }
    expect(await s.send(id(), { request: 'stop', extra: 'C:\\x' })).toBeNull()
    expect(sent).toEqual([{ folder: run.folder, request: { request: 'stop' } }])
  })

  it('settings only with known keys and values of their kind', async () => {
    const s = service()
    expect(await s.settings()).toEqual({ keepAwake: true, theme: 'dark' })
    for (const bad of [{ keepAwake: 'yes' }, { theme: 'blue' }, { runsFolder: 'C:\\x' }, { keepAwake: false, other: 1 }, null, 'light']) {
      await expect(s.setSettings(bad)).rejects.toThrow('That setting cannot be changed.')
    }
    expect(await s.setSettings({ keepAwake: false, theme: 'light' })).toEqual({ keepAwake: false, theme: 'light' })
    const file = JSON.parse(readFileSync(join(dir, 'userData', 'flow', 'settings.json'), 'utf8')) as object
    expect(file).toEqual({ version: 1, keepAwake: false, theme: 'light', runsFolder: null })
  })

  it('a folder purpose must be a known one', async () => {
    const s = service()
    await expect(s.chooseFolder('C:\\')).rejects.toThrow()
    expect(await s.chooseFolder('source')).toBeNull()
  })

  it('options only of an app and kind that the catalog has', async () => {
    const s = service()
    expect(await s.options('trainer', 'caption')).toEqual({ error: 'That app has no such step.' })
    expect(await s.options('../trainer', 'train')).toEqual({ error: 'That app has no such step.' })
    expect(await s.options('crawler', 'crawl')).toEqual({ error: 'Install it first.' })
    expect(optionCalls).toEqual([])
  })
})

describe('options', () => {
  it('are kept for a minute at most', async () => {
    const s = service()
    await s.options('trainer', 'train')
    clock += 59_000
    await s.options('trainer', 'train')
    expect(optionCalls).toHaveLength(1)
    clock += 2_000
    await s.options('trainer', 'train')
    expect(optionCalls).toHaveLength(2)
  })

  it('are not asked when Flow refuses to mark the app', async () => {
    withAppRefuses = 'Wait until the launcher has finished cleaning up, restoring settings or stopping the app, then try again.'
    expect(await service().options('trainer', 'train')).toEqual({ error: withAppRefuses })
    expect(optionCalls).toEqual([])
  })

  it('are asked once per app version and kind; a failure is asked again', async () => {
    const s = service()
    expect(await s.options('trainer', 'train')).toEqual(optionAnswer)
    await s.options('trainer', 'train')
    // (asked while the app is marked in Flow, so that nothing changes it meanwhile)
    expect(optionCalls).toEqual(['RulZ AI Trainer train trainer'])
    await s.options('trainer', 'lora-test')
    expect(optionCalls).toHaveLength(2)
    optionAnswer = { error: 'It broke.' }
    expect(await s.options('trainer', 'dataset-check')).toEqual({ error: 'It broke.' })
    await new Promise((r) => setImmediate(r))
    await s.options('trainer', 'dataset-check')
    expect(optionCalls).toHaveLength(4)
  })

  it('are not asked while the app is being installed, updated or removed', async () => {
    const s = service({ isBusy: () => true })
    expect(await s.options('trainer', 'train')).toEqual({ error: 'Wait until RulZ AI Trainer is installed, updated or removed, then try again.' })
  })
})

describe('making a workflow', () => {
  const source = join('C:', 'pictures', 'anna')
  const refs = join('C:', 'photos', 'anna refs')

  it('swaps the chosen folders for their tokens, and saves it in the runs folder', async () => {
    const s = service()
    picks = [source, refs]
    const a = (await s.chooseFolder('source'))!
    const b = (await s.chooseFolder('references'))!
    expect(a.token).toMatch(/^[0-9a-f]{32}$/)
    expect(a.label).toBe(source)
    const r = await s.create(draft({ folderToken: a.token }, [{ folderToken: b.token }]))
    expect(r).toEqual({ ok: runIdOf(join(dir, 'Documents', 'RulZ Workflows', 'anna')) })
    expect(created).toHaveLength(1)
    expect(created[0].parent).toBe(join(dir, 'Documents', 'RulZ Workflows'))
    const steps = created[0].workflow.steps as { settings: Record<string, unknown> }[]
    expect(steps[0].settings.source).toEqual({ folder: source })
    expect(steps[7].settings.references).toEqual([refs])
    // nothing starts
    expect(sent).toEqual([])
  })

  it('refuses a token it does not know, or one where no folder can be chosen', async () => {
    const s = service()
    picks = [source]
    const a = (await s.chooseFolder('source'))!
    expect(await s.create(draft({ folderToken: 'b'.repeat(32) }, []))).toEqual({ error: 'A folder you chose is not known any more. Choose it again.' })
    const d = draft({ folderToken: a.token }, []) as { workflow: { steps: { settings: Record<string, unknown> }[] } }
    d.workflow.steps[3].settings.trigger = { folderToken: a.token }
    expect(await s.create(d)).toEqual({ error: 'A folder cannot be chosen for that setting.' })
    expect(created).toEqual([])
  })

  it('refuses any other setting that names a folder or file of this PC', async () => {
    const s = service()
    for (const path of [source, 'c:relative', '\\\\server\\share\\x', '\\x', '/etc/x']) {
      expect(looksLikePath(path)).toBe(true)
      expect(await s.create(draft(path, []))).toEqual({ error: 'A setting names a folder or file of this PC. Choose folders with Browse.' })
      const d = draft('x', []) as { workflow: { steps: { settings: Record<string, unknown> }[] } }
      d.workflow.steps[3].settings.prompt = { name: 'mine', value: { deep: [path] } }
      expect((await s.create(d)) as object).toHaveProperty('error')
    }
    expect(looksLikePath('mira, smiling')).toBe(false)
    expect(created).toEqual([])
  })

  it('keeps a saved choice as the app listed it, paths in it and all', async () => {
    const s = service()
    const listed = await s.options('trainer', 'train')
    const config = (listed as { ok: Options }).ok.configs[0]
    picks = [source]
    const a = (await s.chooseFolder('source'))!
    const d = draft({ folderToken: a.token }, []) as { workflow: { steps: { settings: Record<string, unknown> }[] } }
    d.workflow.steps[6].settings.config = config
    expect(await s.create(d)).toHaveProperty('ok')
    expect((created[0].workflow.steps[6] as { settings: Obj }).settings.config).toEqual(config)
    // but not one the app never gave
    const e = draft({ folderToken: a.token }, []) as { workflow: { steps: { settings: Record<string, unknown> }[] } }
    e.workflow.steps[6].settings.config = { name: 'Fast', value: { model: 'D:\\other.safetensors', steps: 10 } }
    expect(await s.create(e)).toHaveProperty('error')
  })

  it('takes the model of a rented machine as the app listed it, and none that names a file of this PC', async () => {
    const s = service()
    const make = async (model: unknown): Promise<object> => {
      const w = rentsTwice()
      const steps = w.steps.map((x) => (x.id === '4-caption' ? { ...x, where: { place: 'vast', rental: { ...CAPTION_RENTAL, model } } } : x))
      return s.create({ workflow: { ...w, steps }, limit: 9 })
    }
    // (the value is the Captioner's own: a name with slashes in it is no path)
    const good = { name: 'A 9B model', value: { repo: 'someone/a-9b-model', file: 'a-9b-Q8_0.gguf' } }
    expect(await make(good)).toHaveProperty('ok')
    expect(created[0].workflow.steps.find((x) => x.id === '4-caption')).toMatchObject({ where: { rental: { model: good } } })
    const own = { name: 'Mine', value: 'D:\\models\\mine.gguf' }
    expect(await make(own)).toEqual({ error: 'A setting names a folder or file of this PC. Choose folders with Browse.' })
    expect(await make({ name: 'Mine', value: { folderToken: 'a'.repeat(32) } })).toEqual({ error: 'A folder cannot be chosen for that setting.' })
    expect(created).toHaveLength(1)
    // unless it is what the app gave
    optionAnswer = { ok: { model: [own] } }
    await s.options('trainer', 'train')
    expect(await make(own)).toHaveProperty('ok')
  })

  it('refuses a workflow that does not fit', async () => {
    const s = service()
    expect(await s.create({ workflow: { version: 1, name: '..', steps: [] } })).toHaveProperty('error')
    expect(await s.create(null)).toHaveProperty('error')
  })

  it('makes a draft of an earlier run, its folders as new tokens that lead to the same folders', async () => {
    const s = service()
    picks = [source, refs]
    const a = (await s.chooseFolder('source'))!
    const b = (await s.chooseFolder('references'))!
    await s.create(draft({ folderToken: a.token }, [{ folderToken: b.token }]))
    const again = await s.draftFrom(runIdOf(created[0].parent + '\\anna'))
    // (the fake Flow makes no folder: the workflow is written for the draft by hand)
    expect(again).toEqual({ error: 'The files of this workflow cannot be read.' })
    const r2 = makeRun(join(dir, 'runs'), 'second')
    runs.push(r2.folder)
    rmSync(join(r2.folder, 'state.json'))
    writeFileSync(join(r2.folder, 'workflow.json'), JSON.stringify({ ...created[0].workflow, name: 'second' }))
    const d = await s.draftFrom(runIdOf(r2.folder))
    expect(d).toHaveProperty('ok')
    const steps = (d as { ok: { workflow: Workflow } }).ok.workflow.steps as { id: string; settings: Record<string, unknown> }[]
    const tokenOf = (v: unknown): string => (v as { folderToken: string }).folderToken
    expect(tokenOf((steps[0].settings.source as Obj).folder)).toMatch(/^[0-9a-f]{32}$/)
    const test = steps.find((x) => x.id === '8-test')!
    expect(tokenOf((test.settings.references as unknown[])[0])).toMatch(/^[0-9a-f]{32}$/)
    expect(JSON.stringify(d)).not.toContain('pictures')
    // made again: the same folders
    created = []
    const made = await s.create({ workflow: { ...(d as { ok: { workflow: Workflow } }).ok.workflow, name: 'anna-2' } })
    expect(made).toHaveProperty('ok')
    expect((created[0].workflow.steps[0] as { settings: Obj }).settings.source).toEqual({ folder: source })
  })

  it('lets a rerun send back what the step has now, after a restart too, and nothing else that names a path', async () => {
    const w = JSON.parse(readFileSync(join(run.folder, 'workflow.json'), 'utf8')) as { steps: { id: string; settings: Record<string, unknown> }[] }
    w.steps[0].settings.source = { folder: source }
    w.steps[3].settings.prompt = { name: 'mine', value: { file: 'D:\\prompts\\mine.txt' } }
    writeFileSync(join(run.folder, 'workflow.json'), JSON.stringify(w))
    // (a launcher started anew: no options were asked, no draft made)
    const s = service()
    expect(await s.send(id(), { request: 'rerun', step: '4-caption', settings: { ...w.steps[3].settings, trigger: 'anna' } })).toBeNull()
    expect(await s.send(id(), { request: 'rerun', step: '1-collect', settings: { ...w.steps[0].settings, most: 20 } })).toBeNull()
    expect(sent.map((x) => x.request)).toMatchObject([{ settings: { prompt: w.steps[3].settings.prompt } }, { settings: { source: { folder: source } } }])
    const other = { name: 'mine', value: { file: 'D:\\elsewhere\\x.txt' } }
    expect(await s.send(id(), { request: 'rerun', step: '4-caption', settings: { ...w.steps[3].settings, prompt: other } })).toMatch(/folder or file of this PC/)
    expect(await s.send(id(), { request: 'rerun', step: '1-collect', settings: { ...w.steps[0].settings, source: { folder: refs } } })).toMatch(/folder or file of this PC/)
    // the step's folder only where the contract has a folder
    expect(await s.send(id(), { request: 'rerun', step: '1-collect', settings: { ...w.steps[0].settings, keep: source } })).toMatch(/folder or file of this PC/)
    expect(sent).toHaveLength(2)
  })

  it('swaps tokens in the new settings of a rerun too', async () => {
    const s = service()
    expect(await s.send(id(), { request: 'rerun', step: '3-prepare', settings: { cropAround: 'C:\\x' } })).toMatch(/folder or file of this PC/)
    expect(await s.send(id(), { request: 'rerun', step: '2-review', settings: {} })).toBe('The new settings do not fit that step.')
    expect(await s.send(id(), { request: 'rerun', step: '3-prepare', settings: { cropAround: 'face' } })).toBeNull()
    expect(sent).toHaveLength(1)
  })
})

describe('the runs folder', () => {
  it('is Documents\\RulZ Workflows until one is chosen with the folder dialog', async () => {
    const s = service()
    expect((await s.facts()).runsFolder).toBe(join(dir, 'Documents', 'RulZ Workflows'))
    expect(await s.setRunsFolder({ token: 'c'.repeat(32), label: 'x' })).toBe('Choose the folder again.')
    expect(await s.setRunsFolder('D:\\x')).toBe('Choose the folder again.')
    picks = [join(dir, 'mine')]
    const p = (await s.chooseFolder('runs'))!
    expect(await s.setRunsFolder(p)).toBeNull()
    expect((await s.facts()).runsFolder).toBe(join(dir, 'mine'))
  })
})

describe('facts', () => {
  it('name the installed apps with their kinds, the cards and the free space', async () => {
    const f = await service().facts()
    expect(f.apps.trainer).toEqual({ installed: true, version: '3.1.0', kinds: ['dataset-check', 'train', 'lora-test'] })
    expect(f.apps.crawler).toEqual({ installed: false, version: null, kinds: [] })
    expect(f.gpus).toHaveLength(1)
    expect(f.diskFreeMb).toBe(1234)
  })
})

describe('opening', () => {
  it('opens the run folder, or a step\'s result folder inside it', async () => {
    const s = service()
    expect(await s.openFolder(id(), null)).toBeNull()
    expect(await s.openFolder(id(), '4-caption')).toBeNull()
    expect(await s.openFolder(id(), '1-collect')).toBe('This step has no result folder yet.')
    expect(opened).toEqual([run.folder, run.out])
  })

  it('says how many LoRA files a training that did not finish left in its folder', async () => {
    const w = JSON.parse(readFileSync(join(run.folder, 'workflow.json'), 'utf8')) as { steps: unknown[] }
    w.steps.push(EIGHT.steps[5], EIGHT.steps[6])
    writeFileSync(join(run.folder, 'workflow.json'), JSON.stringify(w))
    const steps = run.state.steps as Record<string, (typeof run.state.steps)[string]>
    steps['6-check'] = { ...steps['1-collect'], state: 'done' }
    steps['7-train'] = { ...steps['4-caption'], state: 'stopped', out: 'steps/7-train' }
    run.state.step = '7-train'
    run.state.status = 'stopped'
    run.save()
    const seen = async (): Promise<unknown> => {
      const r = await service().run(id())
      if (!('ok' in r)) throw new Error(r.error)
      expect(r.ok.state.steps['7-train'].state).toBe('stopped')
      return r.ok.savedSoFar
    }
    expect(await seen()).toBeUndefined() // (its folder is not there)
    const out = join(run.folder, 'steps', '7-train', 'saved-so-far')
    mkdirSync(join(out, 'x.safetensors'), { recursive: true })
    writeFileSync(join(out, 'a.safetensors.part'), 'x')
    expect(await seen()).toBeUndefined()
    writeFileSync(join(out, 'a.safetensors'), 'x')
    writeFileSync(join(out, 'b.safetensors'), 'x')
    expect(await seen()).toEqual({ step: '7-train', files: 2 })
    expect(await service().openFolder(id(), '7-train')).toBeNull()
    steps['7-train'].state = 'running' // (the runner is gone, the training may still go on)
    run.save()
    const r = await service().run(id())
    expect('ok' in r && r.ok.savedSoFar).toBeUndefined()
  })

  it('opens the trainer for training and its test only, and only when it is installed', async () => {
    const s = service()
    expect(await s.openInApp(id(), '4-caption')).toBe('Only the training and its test open in an app.')
    const w = JSON.parse(readFileSync(join(run.folder, 'workflow.json'), 'utf8')) as { steps: unknown[] }
    w.steps.push(EIGHT.steps[5], EIGHT.steps[6])
    writeFileSync(join(run.folder, 'workflow.json'), JSON.stringify(w))
    // (captions on a rented machine too: neither the Trainer nor the Captioner has a page for that machine)
    const caption = w.steps.find((x) => (x as { id: string }).id === '4-caption') as { where: object }
    caption.where = { place: 'vast', rental: CAPTION_RENTAL }
    writeFileSync(join(run.folder, 'workflow.json'), JSON.stringify(w))
    expect(await s.openInApp(id(), '4-caption')).toBe('Only the training and its test open in an app.')
    expect(launched).toEqual([])
    installed.clear()
    expect(await s.openInApp(id(), '7-train')).toBe('Install RulZ AI Trainer first.')
    installed.add('trainer')
    expect(await s.openInApp(id(), '7-train')).toBeNull()
    expect(launched).toEqual(['trainer'])
  })
})

describe('the checks of settings, tightened after review', () => {
  const source = join('C:', 'pictures', 'anna')
  type Steps = { workflow: { steps: { settings: Record<string, unknown> }[] } }

  it('take these for a path: spaces around, ~, .\\ ..\\ ./ ../, file: and %...%; not a web address', () => {
    for (const p of ['  C:\\x', '~\\x', '~', '.\\x', '..\\x', './x', '../x', 'file:///C:/x', 'FILE:x', '%USERPROFILE%\\x', 'a %TEMP% b', ' /x']) {
      expect(looksLikePath(p), p).toBe(true)
    }
    for (const p of ['mira, smiling', 'https://example.com/a%20b%20c', 'http://example.com/', '100%', 'a.b', '']) expect(looksLikePath(p), p).toBe(false)
    // (a variable of Windows is a name between two %: text with percents in it is none)
    expect(looksLikePath('50% red, 50% blue')).toBe(false)
    expect(looksLikePath('%ProgramFiles(x86)%\\x')).toBe(true)
    // (a web address with %-escapes in it is none)
    expect(looksLikePath('https://example.com/%USERPROFILE%')).toBe(false)
  })

  it('refuse a path in an object key too', async () => {
    const s = service()
    picks = [source, source]
    const d = (t: string, key: string): Steps => {
      const x = draft({ folderToken: t }, []) as Steps
      x.workflow.steps[3].settings.prompt = { [key]: 1 }
      return x
    }
    const a = (await s.chooseFolder('source'))!
    expect(await s.create(d(a.token, 'C:\\x'))).toEqual({ error: 'A setting names a folder or file of this PC. Choose folders with Browse.' })
    expect(created).toEqual([])
    expect(await s.create(d(a.token, 'mine'))).toHaveProperty('ok')
  })

  it('take a saved choice as it is only as a whole setting, never deeper down', async () => {
    const s = service()
    const listed = await s.options('trainer', 'train')
    const config = (listed as { ok: Options }).ok.configs[0]
    picks = [source]
    const a = (await s.chooseFolder('source'))!
    const d = draft({ folderToken: a.token }, []) as Steps
    d.workflow.steps[6].settings.config = { deeper: config }
    expect(await s.create(d)).toEqual({ error: 'A setting names a folder or file of this PC. Choose folders with Browse.' })
  })

  it('take a folder only for what it was chosen for', async () => {
    const s = service()
    picks = [source, source, source]
    const forSource = (await s.chooseFolder('source'))!
    const forRefs = (await s.chooseFolder('references'))!
    const forRuns = (await s.chooseFolder('runs'))!
    const wrong = 'That folder was chosen for something else. Choose it again.'
    expect(await s.create(draft({ folderToken: forRefs.token }, []))).toEqual({ error: wrong })
    expect(await s.create(draft({ folderToken: forSource.token }, [{ folderToken: forSource.token }]))).toEqual({ error: wrong })
    expect(await s.create(draft({ folderToken: forRuns.token }, []))).toEqual({ error: wrong })
    expect(await s.setRunsFolder(forSource)).toBe('Choose the folder again.')
    expect(await s.setRunsFolder(forRefs)).toBe('Choose the folder again.')
    expect(created).toEqual([])
    expect(await s.create(draft({ folderToken: forSource.token }, [{ folderToken: forRefs.token }]))).toHaveProperty('ok')
  })

  it('refuse a plain string in a folder slot', async () => {
    const s = service()
    expect(await s.create(draft('pictures', []))).toEqual({ error: 'A setting names a folder or file of this PC. Choose folders with Browse.' })
  })

  it('open only a folder that is there', async () => {
    const s = service()
    rmSync(run.out, { recursive: true })
    writeFileSync(run.out, 'a file where the folder was')
    expect(await s.openFolder(id(), '4-caption')).toBe('This folder is not there any more.')
    expect(opened).toEqual([])
  })
})
