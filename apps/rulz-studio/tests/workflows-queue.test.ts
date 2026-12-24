// Jobs of workflow forms in the queue: the memory rule (alone on the machine, RAM kept to the end, nothing reused),
// restarts, cancelling, filing several outputs, and what the phone gets of them.
import { mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { ApiGraph, Job, JobSettings, JobState, LibraryItem, ServerConfig, StudioSettings } from '../src/shared/types'
import type { WorkflowField } from '../src/shared/workflows'
import { createComfyClient } from '../src/main/comfy/client'
import { ComfyHttpError, type ComfyClient, type Library, type ServerHandle } from '../src/main/contracts'
import { createLibrary } from '../src/main/library'
import { createStudioPhoneHost, phoneJob } from '../src/main/phone/host'
import { validateRecipe } from '../src/main/recipes/load'
import { createScheduler, type QueueDone, type StudioScheduler } from '../src/main/scheduler'
import { parseBatchRequest, parseJobSettings } from '../src/main/validate'
import { createFormStore } from '../src/main/workflows/forms'
import { createServerFacts } from '../src/main/workflows/needs'
import { createWorkflowRunner } from '../src/main/workflows/runner'
import type { Saver } from '../src/main/workflows/savers'
import { createWorkflowService } from '../src/main/workflows/service'
import { createSnapshotStore, type Snapshot, type SnapshotStore } from '../src/main/workflows/store'
import { startFakeComfy, type FakeComfy as HttpComfy } from './fake-comfy'
import { FakeComfy, makeMp4, makePng, makeTempDir, removeDir, waitFor } from './helpers/fakeClient'
import { GraphBuilder, output, socket } from './helpers/workflowGraphs'
import { GIB, createFakeInputs, createFakeRecipes, makeSettings, seededRandom } from './helpers/fakeRecipes'

const def = (required: Record<string, unknown[]>, output: string[], output_node = false): Record<string, unknown> => ({ input: { required }, output, output_node })
const INFO: Record<string, unknown> = {
  UNETLoader: def({ unet_name: [['base.safetensors']] }, ['MODEL']),
  LoadImage: def({ image: [[], { image_upload: true }] }, ['IMAGE']),
  KSampler: def({ model: ['MODEL'], seed: ['INT', {}], text: ['STRING', { multiline: true, dynamicPrompts: true }] }, ['IMAGE']),
  SelfLoader: def({ repo_id: [['org/model']] }, ['IMAGE']),
  SaveImage: def({ images: ['IMAGE'], filename_prefix: ['STRING', {}] }, [], true),
  SaveVideo: def({ images: ['IMAGE'], filename_prefix: ['STRING', {}] }, [], true),
  VHS_VideoCombine: def({ images: ['IMAGE'], filename_prefix: ['STRING', {}], format: [['video/h264-mp4']], save_output: ['BOOLEAN', {}] }, [], true)
}

const field = (id: string, kind: WorkflowField['kind'], role: WorkflowField['role'], value: string | number, node: string, input: string): WorkflowField => ({
  id,
  label: input,
  group: 'Node',
  kind,
  role,
  value,
  targets: [{ node, input }]
})

/** Loader 1, sampler 3, Save Image 9; `alone` adds a node that loads a model of its own. */
function snapshot(o: { alone?: boolean; more?: ApiGraph; outputs?: Saver[]; picture?: boolean } = {}): Snapshot {
  return {
    version: 1,
    name: 'My flow',
    path: 'My flow.json',
    origin: 'here',
    comfyVersion: '1',
    graph: {
      '1': { class_type: 'UNETLoader', inputs: { unet_name: 'base.safetensors' } },
      '3': { class_type: 'KSampler', inputs: { model: ['1', 0], seed: 1, text: 'a {red|blue|green} boat' } },
      '9': { class_type: 'SaveImage', inputs: { images: ['3', 0], filename_prefix: '' }, _meta: { title: 'Keep' } },
      ...(o.alone ? { '20': { class_type: 'SelfLoader', inputs: { repo_id: 'org/model' }, _meta: { title: 'Own' } }, '21': { class_type: 'SaveImage', inputs: { images: ['20', 0], filename_prefix: 'own' } } } : {}),
      ...(o.picture ? { '30': { class_type: 'LoadImage', inputs: { image: 'a.png' } }, '31': { class_type: 'SaveImage', inputs: { images: ['30', 0], filename_prefix: 'copy' } } } : {}),
      ...o.more
    },
    fields: [
      field('p', 'multiline', 'prompt', 'a {red|blue|green} boat', '3', 'text'),
      { ...field('s', 'int', 'seed', 1, '3', 'seed'), seedMode: 'random' },
      field('m', 'choice', 'model', 'base.safetensors', '1', 'unet_name'),
      ...(o.picture ? [field('i', 'image', 'picture', 'a.png', '30', 'image')] : [])
    ],
    dynamic: [{ node: '3', input: 'text' }],
    outputs: o.outputs ?? [{ node: '9', kind: 'image', title: 'Keep' }],
    notes: []
  }
}

// ---- a scheduler with the workflow runner ---------------------------------------------------------------------------------

/** The in-memory server of the scheduler tests, with object info and model lists. */
class FlowComfy extends FakeComfy {
  info: Record<string, unknown> = { ...INFO }
  override async objectInfo(): Promise<Record<string, unknown>> {
    if (!this.online) throw new Error('fetch failed')
    return this.info
  }
  async modelFolders(): Promise<string[]> {
    return ['diffusion_models']
  }
  override async listModels(): Promise<string[]> {
    return ['base.safetensors']
  }
}

interface Rig {
  root: string
  appData: string
  settings: StudioSettings
  store: SnapshotStore
  library: Library
  scheduler: StudioScheduler
  handles: ServerHandle[]
  inputs: ReturnType<typeof createFakeInputs>
  added: LibraryItem[]
  done: QueueDone[]
  /** GiB of base.safetensors. */
  size: { gib: number | undefined }
  run(s: Snapshot | string, o?: { count?: number; gpu?: string; values?: Record<string, string | number> }): string[]
  job(id: string): Job
  jobsFile(): Record<string, unknown> & { jobs: Job[] }
  close(): Promise<void>
}

const rigs: Rig[] = []
const https: HttpComfy[] = []
const dirs = new Set<string>()

function rig(clients: ComfyClient[], o: { root?: string; urls?: string[]; gib?: number; pollMs?: number; postTimeoutMs?: number; now?: () => number } = {}): Rig {
  const root = o.root ?? makeTempDir()
  dirs.add(root)
  const appData = join(root, 'appdata')
  mkdirSync(appData, { recursive: true })
  const settings: StudioSettings = {
    theme: 'dark',
    libraryDir: join(root, 'studio'),
    clientId: 'client-test',
    manualServers: [],
    disabledServerIds: [],
    ramMarginGiB: 12,
    defaultGpu: 'both',
    promptHelper: { url: 'http://127.0.0.1:1234', model: '' }
  }
  const handles = clients.map((client, i): ServerHandle => {
    const config: ServerConfig = { id: `manual:${i}`, name: `gpu${i}`, url: o.urls?.[i] ?? `http://127.0.0.1:${8188 + i}`, source: 'manual', enabled: true }
    return { config, client }
  })
  const library = createLibrary({ appDataDir: appData, getSettings: () => settings, trash: async () => undefined, makeThumbnail: async () => undefined })
  const store = createSnapshotStore({ libraryDir: () => settings.libraryDir })
  const size: Rig['size'] = { gib: o.gib ?? 10 }
  const inputs = createFakeInputs()
  const added: LibraryItem[] = []
  const done: QueueDone[] = []
  const scheduler = createScheduler({
    appDataDir: appData,
    servers: () => handles,
    recipes: createFakeRecipes(),
    library,
    loraInfo: () => undefined,
    getSettings: () => settings,
    fileSize: async (_s, _folder, file) => (file === 'base.safetensors' ? (size.gib === undefined ? undefined : size.gib * GIB) : 8 * GIB),
    onJobs: () => undefined,
    onPreview: () => undefined,
    onServers: () => undefined,
    onLibraryAdded: (i) => added.push(...i),
    onQueueDone: (r) => done.push(r),
    random: seededRandom(5 + rigs.length),
    pollMs: o.pollMs ?? 600_000,
    ...(o.now ? { now: o.now } : {}),
    ...(o.postTimeoutMs !== undefined ? { postTimeoutMs: o.postTimeoutMs } : {}),
    collectAttempts: 2,
    collectRetryMs: 10,
    inputs,
    workflows: createWorkflowRunner(store, createServerFacts())
  })
  const r: Rig = {
    root,
    appData,
    settings,
    store,
    library,
    scheduler,
    handles,
    inputs,
    added,
    done,
    size,
    run(s, q = {}) {
      const id = typeof s === 'string' ? s : store.write(s)
      const snap = store.read(id)
      const base = Object.fromEntries(snap.fields.map((f) => [f.id, f.value as string | number]))
      const jobs = Array.from({ length: q.count ?? 1 }, (_x, i): JobSettings => {
        const values: Record<string, string | number> = { ...base, s: 100 + i, ...q.values }
        return { recipeId: 'workflow', recipeVersion: 1, variantId: 'workflow', values: { prompt: String(values.p), seed: Number(values.s) }, models: { diffusion: 'base.safetensors' }, loras: [], workflow: { snapshot: id, name: snap.name, values } }
      })
      return scheduler.submitWorkflow({ jobs, gpu: q.gpu ?? 'both' }).jobIds
    },
    job(id) {
      const j = scheduler.list().find((x) => x.id === id)
      if (!j) throw new Error(`No job ${id}`)
      return j
    },
    jobsFile: () => JSON.parse(readFileSync(join(appData, 'jobs.json'), 'utf8')),
    async close() {
      await scheduler.stop()
      library.close()
    }
  }
  rigs.push(r)
  return r
}

afterEach(async () => {
  for (const r of rigs.splice(0)) await r.close()
  for (const f of https.splice(0)) await f.stop()
  for (const d of dirs) removeDir(d)
  dirs.clear()
})

const state = (r: Rig, id: string, s: JobState): Promise<void> =>
  waitFor(() => r.job(id).state === s, 4000, `job ${id} to be ${s}`).catch(() => {
    throw new Error(`job is ${r.job(id).state} (${r.job(id).error ?? r.job(id).waitReason ?? ''}), not ${s}`)
  })
const recipe = (r: Rig, gpu = 'both'): string => r.scheduler.submit({ settings: makeSettings(), count: 1, seedMode: 'fixed', gpu }).jobIds[0]
const promptOf = (r: Rig, id: string): string => r.job(id).promptId as string

describe('a workflow job in the queue', () => {
  it('is sent as it was built, filed with its name, and keeps its workflow through a rebuild', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const [id] = r.run(snapshot())
    await state(r, id, 'queued')
    expect(fake.log.extras[0].previewMethod).toBe('auto')
    const graph = fake.pending[0].graph as ApiGraph
    expect(graph['9'].inputs.filename_prefix).toBe(`RulZ Studio/${id}`)
    expect(graph['3'].inputs.seed).toBe(100)
    expect(graph['3'].inputs.text).toMatch(/^a (red|blue|green) boat$/)
    fake.startNext()
    fake.finishRunning()
    await state(r, id, 'done')
    const item = r.library.get(`${id}-1`) as LibraryItem
    expect(item).toMatchObject({ kind: 'image', family: 'workflow', recipeLabel: 'My flow', tags: ['workflow'], sentPrompt: graph['3'].inputs.text, width: 64, height: 48 })
    expect(item.settings).toMatchObject({ recipeId: 'workflow', workflow: { name: 'My flow', values: { s: 100 } } })
    expect(item.file).toMatch(/_workflow_100\.png$/)
    expect(r.done).toMatchObject([{ done: 1, failed: 0, firstId: id }])

    // the snapshots lie beside the library folder, where no scan looks
    expect(readdirSync(join(r.settings.libraryDir, 'Workflows'))).toHaveLength(1)
    const again = await r.library.rebuild()
    expect(again).toEqual({ items: 1, skipped: [] })
    expect(r.library.get(`${id}-1`)?.settings.workflow).toEqual(item.settings.workflow)
    expect(r.library.query({ text: 'boat' }).total).toBe(1)
    expect(r.library.query({ family: 'workflow' }).total).toBe(1)
  })

  it('uploads its pictures before it is sent', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const { ref } = await r.inputs.add(makePng(), 'image')
    const [id] = r.run(snapshot({ picture: true }), { values: { i: ref } })
    await state(r, id, 'queued')
    await waitFor(() => fake.log.queued.length === 1)
    expect(fake.log.uploads).toMatchObject([{ name: `${ref.slice(6)}.png`, subfolder: 'rulz-studio' }])
    expect((fake.pending[0].graph as ApiGraph)['30'].inputs.image).toBe(`rulz-studio/${ref.slice(6)}.png`)
    r.inputs.drop(ref)
    expect(() => r.run(snapshot({ picture: true }), { values: { i: ref } })).toThrow('is gone from')
  })

  it('only its own entry takes one, and its id is no recipe\'s', async () => {
    const r = rig([new FlowComfy()])
    const id = r.store.write(snapshot())
    const settings: JobSettings = { ...makeSettings(), recipeId: 'workflow', variantId: 'workflow', workflow: { snapshot: id, name: 'x', values: {} } }
    const bare: JobSettings = { ...settings, workflow: undefined }
    const smuggled: JobSettings = { ...makeSettings(), workflow: settings.workflow }
    for (const s of [settings, bare, smuggled]) {
      expect(() => r.scheduler.submit({ settings: s, count: 1, seedMode: 'fixed', gpu: 'both' })).toThrow('only be run from its own form')
      expect(() => r.scheduler.submitJobs({ jobs: [{ settings: s }], gpu: 'both' })).toThrow('only be run from its own form')
    }
    expect(() => r.scheduler.submitWorkflow({ jobs: [makeSettings()], gpu: 'both' })).toThrow('not a run of a workflow form')
    expect(() => r.scheduler.submitWorkflow({ jobs: [bare], gpu: 'both' })).toThrow('not a run of a workflow form')
    expect(() => r.scheduler.submitWorkflow({ jobs: [], gpu: 'both' })).toThrow('between 1 and 64')
    expect(() => parseJobSettings(settings)).toThrow('made with a workflow')
    expect(() => parseJobSettings({ ...bare, workflow: undefined })).toThrow('made with a workflow')
    expect(() => parseBatchRequest({ settings: smuggled, count: 1, seedMode: 'fixed', gpu: 'both' })).toThrow('made with a workflow')
    expect(r.scheduler.list()).toEqual([])
    expect(validateRecipe({ id: 'workflow' }, 'workflow').join()).toMatch(/kept for workflow forms/)
  })

  it('a job whose workflow block or snapshot is gone fails in one sentence', async () => {
    const fake = new FlowComfy({ ramFreeGiB: 1 })
    const r = rig([fake])
    await r.scheduler.start()
    const [a] = r.run(snapshot())
    await waitFor(() => !!r.job(a).waitReason)
    await r.close()
    const saved = r.jobsFile()
    const b = structuredClone(saved.jobs[0])
    b.id = '20260101-101010-aaaa'
    delete b.settings.workflow
    writeFileSync(join(r.appData, 'jobs.json'), JSON.stringify({ ...saved, jobs: [...saved.jobs, b] }))
    rmSync(join(r.settings.libraryDir, 'Workflows'), { recursive: true })
    const s = rig([fake], { root: r.root })
    await s.scheduler.start()
    await state(s, a, 'failed')
    expect(s.job(a).error).toMatch(/form of this workflow is gone/)
    await state(s, b.id, 'failed')
    expect(s.job(b.id).error).toBe('This job has lost its workflow. Run it again from the Workflows page.')
  })
})

describe('memory', () => {
  it('keeps the RAM of a workflow set aside to its end, past the first sampler', async () => {
    const [a, b] = [new FlowComfy({ ramFreeGiB: 40 }), new FlowComfy({ ramFreeGiB: 40 })]
    const r = rig([a, b], { gib: 20 })
    await r.scheduler.start()
    const [id] = r.run(snapshot(), { gpu: 'manual:0' })
    await state(r, id, 'queued')
    a.startNext()
    a.progress(promptOf(r, id), 8, 8)
    await state(r, id, 'running')
    expect(r.job(id).sampling?.doneAt).toBeUndefined()
    await r.scheduler.refresh()
    await r.scheduler.refresh()
    const next = recipe(r, 'manual:1') // 16 GiB + 12 of 40 - 20
    await waitFor(() => !!r.job(next).waitReason)
    expect(r.job(next).waitReason).toMatch(/needs 28\.0 GiB free RAM, has 20\.0/)
    a.finishRunning()
    await state(r, id, 'done')
    await state(r, next, 'queued')
  })

  it('never reuses models in either direction', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const through = async (id: string): Promise<void> => {
      await state(r, id, 'queued')
      fake.startNext()
      fake.finishRunning()
      await state(r, id, 'done')
    }
    await through(recipe(r))
    expect(r.scheduler.status()[0].heldModelKey).toBeDefined()
    const [w1] = r.run(snapshot())
    await state(r, w1, 'queued')
    expect(r.scheduler.status()[0].heldModelKey).toBeUndefined()
    fake.startNext()
    fake.finishRunning()
    await state(r, w1, 'done')
    expect(r.scheduler.status()[0].heldModelKey).toBeUndefined()
    // the same workflow again, and a recipe after it, both need the full figure
    fake.stats.ramFreeGiB = 15
    const [w2] = r.run(snapshot())
    const after = recipe(r)
    await waitFor(() => !!r.job(w2).waitReason && !!r.job(after).waitReason)
    expect(r.job(w2).waitReason).toMatch(/needs 22\.0 GiB/)
    expect(r.job(after).waitReason).toMatch(/needs 28\.0 GiB/)
  })

  it('a job that must be alone waits for the machine, keeps later jobs off it, and is alone while it runs', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    const r = rig([a, b])
    await r.scheduler.start()
    const first = recipe(r, 'manual:0')
    await state(r, first, 'queued')
    a.startNext()
    const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:1' })
    await waitFor(() => /must run alone/.test(r.job(own).waitReason ?? ''))
    expect(r.job(own).waitReason).toMatch(/other RulZ Render jobs are on this machine.*"Own" loads a model of its own/)
    // these could start at once, but then its turn would never come
    const late = [recipe(r, 'manual:0'), recipe(r, 'manual:1')]
    await waitFor(() => late.every((id) => /kept free for a workflow/.test(r.job(id).waitReason ?? '')))
    expect(a.pending.length + b.pending.length).toBe(0)

    a.finishRunning()
    await state(r, first, 'done')
    await state(r, own, 'queued')
    expect(r.jobsFile().exclusive).toEqual([own])
    b.startNext()
    b.progress(promptOf(r, own), 1, 4)
    await r.scheduler.refresh()
    expect(late.map((id) => r.job(id).state)).toEqual(['waiting', 'waiting'])
    expect(r.job(late[0]).waitReason).toMatch(/a workflow that must run alone is on this machine/)
    b.finishRunning()
    await state(r, own, 'done')
    await Promise.all(late.map((id) => state(r, id, 'queued')))
  })

  it('a machine of its own is not held by another machine\'s jobs', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    const r = rig([a, b], { urls: ['http://127.0.0.1:8188', 'http://10.0.0.5:8188'] })
    await r.scheduler.start()
    const first = recipe(r, 'manual:0')
    await state(r, first, 'queued')
    const [own] = r.run(snapshot({ alone: true }))
    await state(r, own, 'queued')
    expect(r.job(own).serverId).toBe('manual:1')
    const next = recipe(r)
    await waitFor(() => !!r.job(next).waitReason)
    expect(r.job(next).waitReason).toMatch(/gpu0 busy.*gpu1: a workflow that must run alone/)
  })

  it('short of RAM only, such a job does not hold the machine', async () => {
    const fake = new FlowComfy({ ramFreeGiB: 30 })
    const r = rig([fake], { gib: 25 })
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }))
    await waitFor(() => /GiB free RAM/.test(r.job(own).waitReason ?? ''))
    const next = recipe(r) // 28 of 30
    await state(r, next, 'queued')
  })

  it('models larger than the machine\'s memory: alone, and the largest file must fit', async () => {
    const fake = new FlowComfy({ ramFreeGiB: 70 })
    fake.stats.ramTotalGiB = 80
    fake.listModels = async () => ['base.safetensors', 'second.safetensors']
    const two: ApiGraph = { '2': { class_type: 'UNETLoader', inputs: { unet_name: 'second.safetensors' } }, '4': { class_type: 'KSampler', inputs: { model: ['2', 0], seed: 1, text: '' } }, '5': { class_type: 'SaveImage', inputs: { images: ['4', 0], filename_prefix: 'n' } } }
    const r = rig([fake], { gib: 65 }) // 65 + 8 + 12 > 80
    await r.scheduler.start()
    const [id] = r.run(snapshot({ more: two }))
    await waitFor(() => !!r.job(id).waitReason)
    expect(r.job(id).waitReason).toMatch(/needs 77\.0 GiB free RAM, has 70\.0/)
    fake.stats.ramFreeGiB = 78
    await r.scheduler.refresh()
    await state(r, id, 'queued')
    expect(r.jobsFile().exclusive).toEqual([id])
    // a single file that can never fit is said at once
    r.size.gib = 75
    const t = rig([new FlowComfy()], { gib: 90 })
    await t.scheduler.start()
    const [never] = t.run(snapshot())
    await state(t, never, 'failed')
    expect(t.job(never).error).toMatch(/more than the server's machine has in all/)
  })

  it('an unknown size makes it alone', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    r.size.gib = undefined
    await r.scheduler.start()
    const [id] = r.run(snapshot())
    await state(r, id, 'queued')
    expect(r.jobsFile().exclusive).toEqual([id])
  })
})

describe('nodes a server lacks', () => {
  it('sends the job where all nodes are; with none anywhere it fails and names them; an offline server is waited for', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    delete a.info.KSampler
    const r = rig([a, b])
    await r.scheduler.start()
    const [id] = r.run(snapshot())
    await state(r, id, 'queued')
    expect(r.job(id).serverId).toBe('manual:1')

    b.online = false
    await r.scheduler.refresh()
    const [wait] = r.run(snapshot())
    await waitFor(() => /lacks nodes/.test(r.job(wait).waitReason ?? ''))
    expect(r.job(wait).waitReason).toMatch(/gpu0 lacks nodes this workflow uses \(KSampler\).*gpu1 is offline/)

    const [only] = r.run(snapshot(), { gpu: 'manual:0' })
    await state(r, only, 'failed')
    expect(r.job(only).error).toBe('No server has every node this workflow uses. Missing on gpu0: KSampler')
  })
})

/** Polls until the first server counts as offline. */
async function goneOffline(r: Rig): Promise<void> {
  for (let i = 0; i < 10 && r.scheduler.status()[0].online; i++) await r.scheduler.refresh()
  expect(r.scheduler.status()[0].online).toBe(false)
}

describe('restarts and cancelling', () => {
  for (const old of [false, true]) {
    it(`a running job that must be alone still is after a restart${old ? ', also from a file that does not say so' : ''}`, async () => {
      const fake = new FlowComfy()
      const r = rig([fake, new FlowComfy()])
      await r.scheduler.start()
      const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
      await state(r, own, 'queued')
      const sent = structuredClone(fake.pending[0].graph)
      fake.startNext()
      fake.progress(promptOf(r, own), 2, 4)
      await state(r, own, 'running')
      const next = recipe(r, 'manual:1')
      await waitFor(() => !!r.job(next).waitReason)
      await r.close()
      const saved = r.jobsFile()
      expect(saved.exclusive).toEqual([own])
      if (old) {
        delete saved.exclusive
        writeFileSync(join(r.appData, 'jobs.json'), JSON.stringify(saved))
      }

      const s = rig([fake, r.handles[1].client], { root: r.root })
      await s.scheduler.start()
      expect(s.job(own).state).toBe('running')
      await waitFor(() => /must run alone/.test(s.job(next).waitReason ?? ''))
      fake.finishRunning()
      await state(s, own, 'done')
      await state(s, next, 'queued')
      expect(s.library.get(`${own}-1`)?.apiPrompt).toEqual(sent)
    })
  }

  it('a waiting job is built to the very same graph after a restart', async () => {
    const fake = new FlowComfy({ ramFreeGiB: 5 })
    const r = rig([fake])
    await r.scheduler.start()
    const ids = r.run(snapshot(), { count: 3 })
    await waitFor(() => ids.every((id) => !!r.job(id).waitReason))
    const said = ids.map((id) => r.job(id).sentPrompt)
    await r.close()
    const s = rig([fake], { root: r.root })
    fake.stats.ramFreeGiB = 70
    await s.scheduler.start()
    await state(s, ids[0], 'queued')
    expect((fake.pending[0].graph as ApiGraph)['3'].inputs.text).toBe(said[0])
    expect(ids.map((id) => s.job(id).sentPrompt)).toEqual(said)
  })

  it('a cancelled job on a server that is gone does not hold the queue for ever', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    let clock = Date.now()
    const r = rig([a, b], { now: () => clock })
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
    await state(r, own, 'queued')
    a.startNext()
    a.online = false
    r.handles.splice(0, 1) // its server was taken out of the list
    await r.scheduler.refresh()
    const next = recipe(r, 'manual:1')
    await waitFor(() => /does not answer: cancel that job/.test(r.job(next).waitReason ?? ''))
    await r.scheduler.cancel(own)
    await r.scheduler.refresh()
    clock += 290_000
    await r.scheduler.refresh()
    expect(r.job(next).state).toBe('waiting') // it may only be slow to answer
    clock += 11_000
    await r.scheduler.refresh()
    await state(r, next, 'queued')
    // and not again after a restart
    await r.scheduler.cancel(next)
    await r.scheduler.refresh()
    await r.scheduler.refresh()
    await r.close()
    rigs.splice(rigs.indexOf(r), 1)
    const again = rig([b], { root: r.root, now: () => clock })
    again.handles[0].config.id = 'manual:1'
    await again.scheduler.start()
    const [third] = again.run(snapshot({ alone: true }), { gpu: 'manual:1' })
    await state(again, third, 'queued')
  })

  it('a cancelled job counts again when its silent server answers, and the silence is counted from its start', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    let clock = Date.now()
    const r = rig([a, b], { now: () => clock })
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
    await state(r, own, 'queued')
    a.startNext()
    a.failStops = true
    const next = recipe(r, 'manual:1')
    await r.scheduler.cancel(own)
    clock += 3_600_000 // an hour in which the server answers and is still at it
    await r.scheduler.refresh()
    expect(r.job(next).state).toBe('waiting')
    a.online = false
    await goneOffline(r)
    clock += 200_000
    await r.scheduler.refresh()
    expect(r.job(next).state).toBe('waiting')
    a.online = true // back in time: the five minutes start over at the next silence
    await r.scheduler.refresh()
    a.online = false
    await goneOffline(r)
    clock += 200_000
    await r.scheduler.refresh()
    expect(r.job(next).state).toBe('waiting')
    a.online = true
    a.failStops = false
    await r.scheduler.refresh()
    await r.scheduler.refresh()
    await state(r, next, 'queued')
  })

  it('a server switched off in Studio is still told to stop, and holds the machine as long as it is at work', async () => {
    const [a, b] = [new FlowComfy(), new FlowComfy()]
    let clock = Date.now()
    const r = rig([a, b], { now: () => clock })
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
    await state(r, own, 'queued')
    a.startNext()
    a.failStops = true
    r.handles.splice(0, 1)
    await r.scheduler.refresh()
    const next = recipe(r, 'manual:1')
    await r.scheduler.cancel(own)
    clock += 3_600_000
    await r.scheduler.refresh()
    await r.scheduler.refresh()
    expect(r.job(next).state).toBe('waiting')
    a.failStops = false
    await r.scheduler.refresh()
    expect(a.running).toEqual([])
    await r.scheduler.refresh()
    await state(r, next, 'queued')
  })

  it('a cancelled job keeps its machine until the server has really let it go', async () => {
    const fake = new FlowComfy()
    const r = rig([fake, new FlowComfy()])
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
    await state(r, own, 'queued')
    fake.startNext()
    await state(r, own, 'running')
    fake.failStops = true
    await r.scheduler.cancel(own)
    expect(r.job(own).state).toBe('cancelled')
    const next = recipe(r, 'manual:1')
    await waitFor(() => /must run alone is on this machine/.test(r.job(next).waitReason ?? ''))
    expect(r.jobsFile().stops).toMatchObject([{ jobId: own, exclusive: true }])
    // also when Studio is restarted meanwhile
    await r.close()
    const s = rig([fake, r.handles[1].client], { root: r.root })
    await s.scheduler.start()
    await s.scheduler.refresh()
    expect(s.job(next).state).toBe('waiting')
    expect(s.job(next).waitReason).toMatch(/must run alone is on this machine/)
    fake.failStops = false
    await s.scheduler.refresh()
    await s.scheduler.refresh()
    await state(s, next, 'queued')
  })

  it('a job sent again after a lost request keeps the machine free while the first request may still land, then runs', async () => {
    const lost = async (o: Parameters<typeof rig>[1]): Promise<{ r: Rig; own: string; fake: FlowComfy }> => {
      const fake = new FlowComfy()
      const r = rig([fake, new FlowComfy()], o)
      await r.scheduler.start()
      fake.rejectNext = new ComfyHttpError('No answer from http://fake/prompt after 10 s.', 0, null)
      const [own] = r.run(snapshot({ alone: true }), { gpu: 'manual:0' })
      return { r, own, fake }
    }
    const slow = await lost({}) // the grace time is two polls, so it does not end here
    const stops = (): unknown[] => slow.r.jobsFile().stops as unknown[]
    for (let i = 0; i < 6 && stops().length === 0; i++) await slow.r.scheduler.refresh()
    expect(stops()).toMatchObject([{ jobId: slow.own, exclusive: true }])
    expect(slow.r.job(slow.own).state).toBe('waiting')
    const next = recipe(slow.r, 'manual:1')
    await waitFor(() => !!slow.r.job(next).waitReason)
    expect(slow.r.job(next).waitReason).toMatch(/must run alone/)

    const quick = await lost({ pollMs: 20, postTimeoutMs: 50 })
    await waitFor(() => quick.fake.log.queued.length === 1, 4000, 'sent again')
  })

  it('a failed run says why and frees the machine', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const [own] = r.run(snapshot({ alone: true }))
    await state(r, own, 'queued')
    const next = recipe(r)
    fake.startNext()
    fake.failRunning('out of memory')
    await state(r, own, 'failed')
    expect(r.job(own).error).toMatch(/out of memory/)
    await state(r, next, 'queued')
  })
})

// ---- filing, over HTTP with the real client --------------------------------------------------------------------------------

/** An .mp4 with an index: 832 x 480, 48 frames in two seconds. */
function realMp4(): Uint8Array {
  const u32 = (...n: number[]): Buffer => {
    const b = Buffer.alloc(n.length * 4)
    n.forEach((x, i) => b.writeUInt32BE(x, i * 4))
    return b
  }
  const box = (type: string, ...parts: Uint8Array[]): Buffer => {
    const body = Buffer.concat(parts)
    return Buffer.concat([u32(body.length + 8), Buffer.from(type, 'latin1'), body])
  }
  const track = box(
    'trak',
    box('tkhd', u32(0, 0, 0, 1, 0, 0), Buffer.alloc(52), u32(832 * 65536, 480 * 65536)),
    box('mdia', box('mdhd', u32(0, 0, 0, 24, 48, 0)), box('hdlr', u32(0, 0), Buffer.from('vide'), Buffer.alloc(12)), box('minf', box('stbl', box('stsz', u32(0, 0, 48)))))
  )
  return Uint8Array.from(Buffer.concat([box('ftyp', Buffer.from('isomxxxx')), box('mdat', Buffer.alloc(64)), box('moov', track)]))
}

const THREE: { more: ApiGraph; outputs: Saver[] } = {
  more: {
    '10': { class_type: 'VHS_VideoCombine', inputs: { images: ['3', 0], filename_prefix: '', format: 'video/h264-mp4', save_output: true } },
    '11': { class_type: 'SaveImage', inputs: { images: ['3', 0], filename_prefix: '' } },
    '12': { class_type: 'SaveImage', inputs: { images: ['3', 0], filename_prefix: 'not ours' } }
  },
  // not the order the server lists them in
  outputs: [
    { node: '11', kind: 'image', title: 'B' },
    { node: '10', kind: 'video', title: 'Clip' },
    { node: '9', kind: 'image', title: 'Keep' }
  ]
}

async function httpRig(videoBytes = realMp4()): Promise<{ r: Rig; fake: HttpComfy }> {
  const fake = await startFakeComfy({ objectInfo: INFO, models: { diffusion_models: ['base.safetensors'] }, monitorEveryMs: 0, videoBytes })
  https.push(fake)
  const r = rig([createComfyClient(fake.url, { clientId: 'client-test' })], { urls: [fake.url] })
  return { r, fake }
}

describe('retry of a workflow run', () => {
  it('keeps the choices the first job made in {a|b} texts, also when it is retried again', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const flow = snapshot({ alone: true })
    const [first] = r.run(flow, { values: { p: `{${Array.from({ length: 200 }, (_, i) => `w${i}`).join('|')}}` } })
    let id = first
    await state(r, id, 'queued')
    const said = fake.pending[0].graph?.['3'].inputs.text
    expect(said).toMatch(/^w\d+$/)
    for (let n = 0; n < 2; n++) {
      fake.startNext()
      fake.failRunning('boom')
      await state(r, id, 'failed')
      id = r.scheduler.retry({ jobIds: [id], gpu: 'both' }).jobIds[0]
      await state(r, id, 'queued')
      expect(fake.pending[0].graph?.['3'].inputs.text).toBe(said)
    }
    // kept with the queue, so also after a restart
    expect(r.jobsFile().jobs).toMatchObject([{ id, pickId: first }])
  })

  it('runs the same snapshot with the same values, on own cards only, and not when the snapshot is gone', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const [id] = r.run(snapshot({ alone: true }))
    await state(r, id, 'queued')
    const sent = structuredClone(fake.pending[0].graph)
    fake.startNext()
    fake.failRunning('boom')
    await state(r, id, 'failed')
    const old = structuredClone(r.job(id).settings)
    expect(() => r.scheduler.retry({ jobIds: [id], gpu: 'rental:rulz-studio-0a1b2c3d' })).toThrow()

    // cancelled while it runs, and the server cannot be told yet: the retry waits for the machine
    const [second] = r.scheduler.retry({ jobIds: [id], gpu: 'both' }).jobIds
    expect(r.job(second).settings).toEqual(old)
    await state(r, second, 'queued')
    expect(fake.pending[0].graph?.['3'].inputs.seed).toBe(sent?.['3'].inputs.seed)
    fake.startNext()
    await state(r, second, 'running')
    fake.failStops = true
    await r.scheduler.cancel(second)
    const [third] = r.scheduler.retry({ jobIds: [second], gpu: 'both' }).jobIds
    await waitFor(() => !!r.job(third).waitReason)
    expect(fake.pending).toHaveLength(0)
    expect(r.jobsFile().stops).toMatchObject([{ jobId: second, exclusive: true }])
    fake.failStops = false
    await r.scheduler.refresh()
    await r.scheduler.refresh()
    await state(r, third, 'queued')
    expect(r.jobsFile().exclusive).toEqual([third])
    fake.startNext()
    fake.failRunning('boom')
    await state(r, third, 'failed')

    rmSync(join(r.settings.libraryDir, 'Workflows'), { recursive: true })
    const s = rig([fake], { root: await r.close().then(() => r.root) })
    await s.scheduler.start()
    expect(() => s.scheduler.retry({ jobIds: [third], gpu: 'both' })).toThrow()
    expect(s.job(third).state).toBe('failed')
  })
})

describe('filing what a workflow made', () => {
  it('brings every output in the form\'s order, a video with its facts, and nothing that is not its own', async () => {
    const { r } = await httpRig()
    await r.scheduler.start()
    const [id] = r.run(snapshot(THREE))
    await state(r, id, 'done')
    expect(r.job(id).resultIds).toEqual([`${id}-1`, `${id}-2`, `${id}-3`])
    const items = [1, 2, 3].map((n) => r.library.get(`${id}-${n}`) as LibraryItem)
    expect(items.map((i) => i.kind)).toEqual(['image', 'video', 'image'])
    expect(items[1]).toMatchObject({ width: 832, height: 480, video: { fps: 24, frames: 48, durationS: 2 } })
    expect(r.added).toHaveLength(3)
    await r.library.rebuild()
    expect(r.library.get(`${id}-2`)).toMatchObject({ kind: 'video', video: { fps: 24, frames: 48, durationS: 2 } })
  })

  it('makes nothing up about a video that does not tell', async () => {
    const { r } = await httpRig(makeMp4(1))
    await r.scheduler.start()
    const [id] = r.run(snapshot(THREE))
    await state(r, id, 'done')
    const item = r.library.get(`${id}-2`) as LibraryItem
    expect(item.kind).toBe('video')
    expect(item.video).toBeUndefined()
    await r.library.rebuild()
    expect(r.library.get(`${id}-2`)?.video).toBeUndefined()

    // nor about a settings file that has only a part of it
    const sidecar = item.file.replace(/\.mp4$/, '.json')
    writeFileSync(sidecar, JSON.stringify({ ...JSON.parse(readFileSync(sidecar, 'utf8')), video: { fps: 24 } }))
    await r.library.rebuild()
    expect(r.library.get(`${id}-2`)).toMatchObject({ kind: 'video' })
    expect(r.library.get(`${id}-2`)?.video).toBeUndefined()
  })

  it('leaves the previews and other kinds of files of its own save nodes', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const [id] = r.run(snapshot())
    await state(r, id, 'queued')
    const real = fake.history.bind(fake)
    fake.history = async (p) => {
      const entry = await real(p)
      if (!entry) return entry
      const own = entry.outputs['9']
      const also = { ...own[0], filename: 'preview.png', type: 'temp' as const }
      fake.files.set(`${own[0].subfolder}/preview.png`, makePng(5, 5))
      return { ...entry, outputs: { '9': [also, ...own, { ...own[0], filename: 'clip.mp4', kind: 'video' as const }], '99': own } }
    }
    fake.startNext()
    fake.finishRunning()
    await state(r, id, 'done')
    expect(r.job(id).resultIds).toEqual([`${id}-1`])
    expect(r.library.get(`${id}-1`)?.width).toBe(64)
  })

  it('a run whose save nodes wrote nothing fails in one sentence', async () => {
    const fake = new FlowComfy({ outputs: 0 })
    const r = rig([fake])
    await r.scheduler.start()
    const [id] = r.run(snapshot())
    await state(r, id, 'queued')
    fake.startNext()
    fake.finishRunning()
    await state(r, id, 'failed')
    expect(r.job(id).error).toBe('The workflow ran through, but its save nodes wrote no picture or video.')
  })

  it('finds the files by name when the server was restarted, the clip with sound first', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const [id] = r.run(snapshot(THREE))
    await state(r, id, 'queued')
    fake.startNext()
    await state(r, id, 'running')
    const put = (name: string, bytes: Uint8Array): void => void fake.files.set(`RulZ Studio/${name}`, bytes)
    put(`${id}_00001_.png`, makePng(10, 10))
    put(`${id}_00002_.png`, makePng(11, 10))
    put(`${id}-o2_00001.mp4`, makeMp4(1))
    put(`${id}-o2_00001-audio.mp4`, realMp4())
    put(`${id}-o3_00001_.png`, makePng(12, 10))
    fake.running = []
    for (let i = 0; i < 4; i++) await r.scheduler.refresh()
    await state(r, id, 'done')
    const items = r.job(id).resultIds.map((x) => r.library.get(x) as LibraryItem)
    expect(items.map((i) => [i.kind, i.width])).toEqual([['image', 10], ['image', 11], ['video', 832], ['image', 12]])
  })
})

describe('from a saved workflow to the gallery', () => {
  it('opens, runs and files with the real service, queue and client, and a refused key is in no file', async () => {
    const g = new GraphBuilder()
    g.node(1, 'UNETLoader', { outputs: [output('MODEL', 'MODEL')], widgets: { unet_name: 'base.safetensors' } })
    g.node(3, 'KSampler', { inputs: [socket('model', 'MODEL', 1)], outputs: [output('IMAGE', 'IMAGE')], widgets: { seed: 5, control_after_generate: 'increment', text: 'a {red|blue} boat' } })
    g.node(9, 'SaveImage', { inputs: [socket('images', 'IMAGE', 2)], widgets: { filename_prefix: 'mine' } })
    g.link(1, 1, 0, 3, 0, 'MODEL')
    g.link(2, 3, 0, 9, 0, 'IMAGE')
    const info = structuredClone(INFO) as Record<string, { input: { required: Record<string, unknown[]> } }>
    info.KSampler.input.required.seed = ['INT', { min: 0, max: 1000, control_after_generate: true }]
    const fake = await startFakeComfy({ objectInfo: info, models: { diffusion_models: ['base.safetensors'] }, monitorEveryMs: 0, workflows: { 'Boat.json': g.json() } })
    https.push(fake)
    const r = rig([createComfyClient(fake.url, { clientId: 'client-test' })], { urls: [fake.url] })
    await r.scheduler.start()
    const service = createWorkflowService({
      servers: () => r.handles,
      isOnline: (id) => r.scheduler.status().some((s) => s.id === id && s.online),
      store: r.store,
      forms: createFormStore(r.appData),
      inputs: r.inputs,
      submit: (req) => r.scheduler.submitWorkflow(req)
    })
    const opened = await service.open('manual:0', 'Boat.json')
    if (!opened.ok) throw new Error(opened.problems.join())
    const { form } = opened
    const prompt = form.fields.find((f) => f.role === 'prompt') as WorkflowField
    const seed = form.fields.find((f) => f.role === 'seed') as WorkflowField

    const key = `sk-or-v1-${'0123456789abcdef'.repeat(4)}` // made up
    await expect(service.run({ snapshot: form.id, values: { [prompt.id]: `x ${key}` }, seedModes: {}, count: 1, gpu: 'both' })).rejects.toThrow(/key/)
    expect(r.scheduler.list()).toEqual([])

    const { jobIds, batchId } = await service.run({ snapshot: form.id, values: { [prompt.id]: 'a tower' }, seedModes: {}, count: 2, gpu: 'both' })
    for (const id of jobIds) await state(r, id, 'done')
    const items = jobIds.map((id) => r.library.get(`${id}-1`) as LibraryItem)
    expect(items.map((i) => [i.batchId, i.sentPrompt, i.settings.values.seed])).toEqual([
      [batchId, 'a tower', 5],
      [batchId, 'a tower', 6]
    ])
    expect(items[0].settings.workflow?.values[seed.id]).toBe(5)
    expect((await service.openSnapshot(items[0].settings.workflow?.snapshot as string)).form.name).toBe('Boat')
    const text = (dir: string): string =>
      readdirSync(dir, { withFileTypes: true })
        .map((e) => (e.isDirectory() ? text(join(dir, e.name)) : readFileSync(join(dir, e.name), 'latin1')))
        .join()
    expect(text(r.root)).not.toContain(key.slice(0, 20))
  })

  it('a batch and the whole queue are cancelled like any other', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const first = r.run(snapshot(), { count: 3 })
    await state(r, first[0], 'queued')
    await r.scheduler.cancelBatch(r.job(first[0]).batchId)
    expect(first.map((id) => r.job(id).state)).toEqual(['cancelled', 'cancelled', 'cancelled'])
    expect(fake.pending).toEqual([])
    const second = r.run(snapshot({ alone: true }), { count: 2 })
    await r.scheduler.refresh()
    await r.scheduler.cancelAll()
    expect(second.map((id) => r.job(id).state)).toEqual(['cancelled', 'cancelled'])
  })
})

describe('what the phone gets', () => {
  it('why a workflow waits can quote the server too, so the phone is only told where to look', () => {
    const job = { id: 'a', batchId: 'b', index: 0, state: 'waiting', createdAt: 1, resultIds: [], waitReason: 'Could not fetch secret_00001_.png' } as unknown as Job
    const of = (settings: unknown): string | undefined => phoneJob({ ...job, settings } as Job).waitReason
    expect(of({ recipeId: 'workflow', values: {}, workflow: { snapshot: 'x', name: 'n', values: {} } })).not.toContain('secret')
    expect(of({ recipeId: 'krea2-txt2img', values: {} })).toContain('secret')
  })

  it('no prompt, seed, model, LoRA or value of a workflow, in no list, event or search; and no way to run one', async () => {
    const fake = new FlowComfy()
    const r = rig([fake])
    await r.scheduler.start()
    const secret = 'lighthouse'
    const [id] = r.run(snapshot(), { values: { p: `a ${secret}`, s: 8675309 } })
    const plain = recipe(r)
    await state(r, id, 'queued')
    for (const x of [id, plain]) {
      await state(r, x, 'queued')
      fake.startNext()
      fake.finishRunning()
      await state(r, x, 'done')
    }
    const [bad] = r.run(snapshot(), { values: { p: `b ${secret}`, s: 8675309 } })
    await state(r, bad, 'queued')
    fake.startNext()
    fake.failRunning(`Value not in list: '${secret}.safetensors'`)
    await state(r, bad, 'failed')

    const submitted: unknown[] = []
    const host = createStudioPhoneHost({
      handlers: { 'queue.submit': (req) => submitted.push(parseBatchRequest(req)), 'library.setRating': (x, n) => r.library.setRating(x as string, n as number), 'workflows.run': () => 'ran' },
      library: r.library,
      scheduler: r.scheduler,
      servers: { list: () => r.handles.map((h) => h.config) },
      settings: { get: () => r.settings },
      inputs: r.inputs,
      makeThumbnail: async () => undefined,
      dataDir: join(r.root, 'phone'),
      version: '1',
      jobsEventMs: 0
    })
    const events: unknown[] = []
    host.subscribe((_c, p) => events.push(p))
    host.jobsChanged(r.scheduler.list())
    host.libraryAdded(r.added)
    await waitFor(() => events.length === 2)

    const ask = (channel: string, ...args: unknown[]): Promise<unknown> => host.invoke('phone', channel, args)
    const item = (await ask('phone.item', `${id}-1`)) as { settings: JobSettings; sentPrompt: string }
    expect(item).toMatchObject({ sentPrompt: '', recipeLabel: 'My flow', family: 'workflow', tags: ['workflow'] })
    expect(item.settings).toEqual({ recipeId: 'workflow', recipeVersion: 1, variantId: 'workflow', values: {}, models: {}, loras: [] })
    const jobs = (await ask('phone.jobs')) as { id: string; prompt: string; seed?: number; error?: string }[]
    const mine = jobs.find((j) => j.id === bad)
    expect(mine).toMatchObject({ prompt: '', error: 'The workflow failed. The reason is in the queue on the computer.' })
    expect(mine && 'seed' in mine).toBe(false)
    expect(jobs.find((j) => j.id === plain)).toMatchObject({ prompt: 'a cat on a roof', seed: 100 })

    const all = [item, jobs, events, await ask('phone.query', {}), await ask('library.setRating', `${id}-1`, 4)]
    expect(JSON.stringify(all)).not.toMatch(new RegExp(`${secret}|8675309|base\\.safetensors|"workflow":\\{`))

    // the search neither finds it nor counts it; without a text it is there
    expect(await ask('phone.query', { text: secret })).toEqual({ items: [], total: 0 })
    expect(await ask('phone.query', { text: 'cat' })).toMatchObject({ total: 1 })
    expect(await ask('phone.query', {})).toMatchObject({ total: 2 })
    expect(r.library.query({ text: secret }).total).toBe(1)
    // the phone has no other filter that could be used to guess: these are dropped, not answered
    expect(await ask('phone.query', { model: 'nothing-like-it', lora: 'nothing-like-it', tag: 'none', recipeId: 'none' })).toMatchObject({ total: 2 })

    await expect(ask('queue.submit', { settings: item.settings, count: 1, seedMode: 'random', gpu: 'both' })).rejects.toThrow('Run it again from the Workflows page on the computer.')
    for (const c of ['workflows.run', 'workflows.open', 'workflows.list', 'workflows.openSnapshot', 'workflows.saveLayout']) await expect(ask(c, {})).rejects.toThrow('The phone may not do that.')
    expect(submitted).toEqual([])
    await host.dispose()
  })
})
