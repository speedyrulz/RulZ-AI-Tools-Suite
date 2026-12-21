import { readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Obj } from '@shared/flow/contract'
import type { FlowRequest, Workflow } from '@shared/flow/run'
import { FLOW_CHANNELS, type Options, type Result } from '@shared/flow/window'
import { runIdOf } from '../src/main/flowFiles'
import { flowHandlers, FlowService, looksLikePath, UNKNOWN_RUN, type FlowPort, type FlowServiceDeps } from '../src/main/flowService'
import { FlowSettingsStore } from '../src/main/flowSettings'
import { EIGHT } from './flow/world'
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
        : { problem: 'Install it first.' }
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
      optionCalls.push(`${app.name} ${kind}`)
      return optionAnswer
    },
    pickFolder: async () => picks.shift() ?? null,
    openPath: async (p) => {
      opened.push(p)
      return ''
    },
    launch: async (id) => void launched.push(id),
    log: () => undefined,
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

describe('the IPC of the Workflows window', () => {
  it('answers every channel, and only the Workflows window', async () => {
    const s = service()
    const own = { id: 'flow' }
    const handlers = flowHandlers(s, (sender) => sender === own)
    const channels = Object.entries(FLOW_CHANNELS).filter(([k]) => k !== 'changed').map(([, c]) => c)
    expect([...handlers.keys()].sort()).toEqual(channels.sort())
    const overview = vi.spyOn(s, 'overview')
    for (const [, handler] of handlers) await expect(handler({ sender: { id: 'launcher' } }, id())).rejects.toThrow('Only the Workflows window')
    expect(overview).not.toHaveBeenCalled()
    expect(sent).toEqual([])
    const answer = (await handlers.get(FLOW_CHANNELS.overview)!({ sender: own })) as { runs: { id: string }[] }
    expect(answer.runs.map((r) => r.id)).toEqual([id()])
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
  it('are asked once per app version and kind; a failure is asked again', async () => {
    const s = service()
    expect(await s.options('trainer', 'train')).toEqual(optionAnswer)
    await s.options('trainer', 'train')
    expect(optionCalls).toEqual(['RulZ AI Trainer train'])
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

  it('opens the trainer for training and its test only, and only when it is installed', async () => {
    const s = service()
    expect(await s.openInApp(id(), '4-caption')).toBe('Only the training and its test open in an app.')
    const w = JSON.parse(readFileSync(join(run.folder, 'workflow.json'), 'utf8')) as { steps: unknown[] }
    w.steps.push(EIGHT.steps[5], EIGHT.steps[6])
    writeFileSync(join(run.folder, 'workflow.json'), JSON.stringify(w))
    installed.clear()
    expect(await s.openInApp(id(), '7-train')).toBe('Install RulZ AI Trainer first.')
    installed.add('trainer')
    expect(await s.openInApp(id(), '7-train')).toBeNull()
    expect(launched).toEqual(['trainer'])
  })
})
