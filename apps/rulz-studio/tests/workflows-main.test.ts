// Workflow forms in the main process, without the queue: reading saved workflows, the key check, targets, roles,
// snapshots, the forms file, a run's values, the job build and the memory rule. Every key here is made up.
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { MAX_SEED, type ApiGraph, type JobSettings, type ServerConfig } from '../src/shared/types'
import { WORKFLOW_LABEL_MAX, WORKFLOW_TEXT_MAX, type WorkflowField, type WorkflowsApi } from '../src/shared/workflows'
import { createComfyClient } from '../src/main/comfy/client'
import { isWorkflowPath, parseHistoryEntry, parseWorkflowList } from '../src/main/comfy/parse'
import type { ServerHandle } from '../src/main/contracts'
import { buildWorkflow } from '../src/main/workflows/build'
import { parseDefinitions } from '../src/main/workflows/convert'
import { choicesOf } from '../src/main/workflows/fields'
import { cleanLayout, createFormStore, mergeLayout, workflowsFolderOf } from '../src/main/workflows/forms'
import { findKeys, holdsKey, isKeyName, looksLikeKey } from '../src/main/workflows/keys'
import { readMp4Facts } from '../src/main/workflows/mp4'
import { createServerFacts, indexModels, missingNodes, workflowNeed } from '../src/main/workflows/needs'
import { openWorkflow } from '../src/main/workflows/open'
import { createWorkflowService } from '../src/main/workflows/service'
import { canonicalJson, compareKey, createSnapshotStore, type Snapshot } from '../src/main/workflows/store'
import { seedOf } from '../src/main/workflows/values'
import { startFakeComfy, type FakeComfy, type FakeComfyOptions } from './fake-comfy'
import { makeTempDir, removeDir } from './helpers/fakeClient'
import { createFakeInputs, seededRandom } from './helpers/fakeRecipes'
import { GraphBuilder, output, socket, widgetSocket } from './helpers/workflowGraphs'

const GIB = 1024 ** 3
/** Made up, in the shape of a real one. Never written out in a test's name. */
const FAKE_KEY = `sk-or-v1-${'0123456789abcdef'.repeat(4)}`

// ---- a small server ------------------------------------------------------------------------------------------------------

type Inputs = Record<string, unknown[]>
const node = (name: string, required: Inputs, outputs: string[], extra: Record<string, unknown> = {}): Record<string, unknown> => ({
  name,
  display_name: name,
  input: { required },
  input_order: { required: Object.keys(required) },
  output: outputs,
  output_node: false,
  category: '',
  ...extra
})
const STRING = ['STRING', { multiline: true, dynamicPrompts: true }]
const SEED = ['INT', { default: 0, min: 0, max: 18446744073709552000, control_after_generate: true }]
const SAVER = { output_node: true }

function objectInfo(): Record<string, unknown> {
  return {
    UNETLoader: node('UNETLoader', { unet_name: [['base.safetensors', 'sub/other.safetensors']], weight_dtype: [['default', 'fp8']] }, ['MODEL']),
    CLIPLoader: node('CLIPLoader', { clip_name: [['te.safetensors']] }, ['CLIP']),
    VAELoader: node('VAELoader', { vae_name: [['vae.safetensors']] }, ['VAE']),
    LoraLoaderModelOnly: node('LoraLoaderModelOnly', { model: ['MODEL'], lora_name: [['style.safetensors', 'face.safetensors']], strength_model: ['FLOAT', { min: -20, max: 20, step: 0.01 }] }, ['MODEL']),
    CLIPTextEncode: node('CLIPTextEncode', { text: STRING, clip: ['CLIP'] }, ['CONDITIONING']),
    EmptyLatentImage: node('EmptyLatentImage', { width: ['INT', { min: 16, max: 4096, step: 8 }], height: ['INT', { min: 16, max: 4096, step: 8 }], batch_size: ['INT', { min: 1, max: 64 }] }, ['LATENT']),
    KSampler: node(
      'KSampler',
      { model: ['MODEL'], seed: SEED, steps: ['INT', { min: 1, max: 100 }], cfg: ['FLOAT', { min: 0, max: 100, step: 0.1 }], sampler_name: [['euler', 'dpmpp_2m']], positive: ['CONDITIONING'], negative: ['CONDITIONING'], latent_image: ['LATENT'] },
      ['LATENT']
    ),
    VAEDecode: node('VAEDecode', { samples: ['LATENT'], vae: ['VAE'] }, ['IMAGE']),
    LoadImage: node('LoadImage', { image: [['a.png', 'b.png'], { image_upload: true }] }, ['IMAGE', 'MASK']),
    ImageSwitch: node('ImageSwitch', { image: ['IMAGE'], flip: ['BOOLEAN', {}] }, ['IMAGE']),
    SaveImage: node('SaveImage', { images: ['IMAGE'], filename_prefix: ['STRING', { default: 'ComfyUI' }] }, [], SAVER),
    PreviewImage: node('PreviewImage', { images: ['IMAGE'] }, [], SAVER),
    SaveAudio: node('SaveAudio', { audio: ['AUDIO'], filename_prefix: ['STRING', {}] }, [], SAVER),
    SaveVideo: node('SaveVideo', { images: ['IMAGE'], filename_prefix: ['STRING', {}] }, [], SAVER),
    VHS_VideoCombine: node(
      'VHS_VideoCombine',
      { images: ['IMAGE'], frame_rate: ['FLOAT', { min: 1 }], filename_prefix: ['STRING', {}], format: [['image/gif', 'video/h264-mp4', 'video/webm', 'video/ProRes']], save_output: ['BOOLEAN', { default: true }] },
      ['VHS_FILENAMES'],
      SAVER
    ),
    RulZOpenRouterVision: node('RulZOpenRouterVision', { image: ['IMAGE'], model: [['some/model']], api_key: ['STRING', { default: '' }], max_tokens: ['INT', { min: 1, max: 4096 }] }, ['STRING']),
    SelfLoader: node('SelfLoader', { repo_id: [['org/model']], image: ['IMAGE'] }, ['IMAGE']),
    BigSampler: node('BigSampler', { steps: ['INT', { min: 1, max: 50 }] }, ['IMAGE']),
    LoadImageBatchHEIC: node('LoadImageBatchHEIC', { image_list: ['STRING', {}], mode: [['a', 'b']] }, ['IMAGE']),
    DistributedStart: node('DistributedStart', { image: ['IMAGE'] }, ['IMAGE'])
  }
}

interface Flow {
  prompt?: string
  negative?: string
  seed?: number
  control?: string
  width?: number
  /** Adds nodes behind the decoded picture (node 8, slot 0). Links from 100 on are free. */
  more?: (g: GraphBuilder) => void
  /** Leaves out the Save Image node (9). */
  noSave?: boolean
}

/** Text to image with a LoRA: loaders 1-3 and 10, texts 4 and 5, latent 6, sampler 7, decode 8, save 9. */
function flow(o: Flow = {}): Record<string, unknown> {
  const g = new GraphBuilder()
  g.node(1, 'UNETLoader', { outputs: [output('MODEL', 'MODEL')], widgets: { unet_name: 'base.safetensors', weight_dtype: 'default' } })
  g.node(2, 'CLIPLoader', { outputs: [output('CLIP', 'CLIP')], widgets: { clip_name: 'te.safetensors' } })
  g.node(3, 'VAELoader', { outputs: [output('VAE', 'VAE')], widgets: { vae_name: 'vae.safetensors' } })
  g.node(10, 'LoraLoaderModelOnly', { inputs: [socket('model', 'MODEL', 1)], outputs: [output('MODEL', 'MODEL')], widgets: { lora_name: 'style.safetensors', strength_model: 0.8 } })
  g.node(4, 'CLIPTextEncode', { title: 'What to see', inputs: [socket('clip', 'CLIP', 2)], outputs: [output('CONDITIONING', 'CONDITIONING')], widgets: { text: o.prompt ?? 'a {red|blue} boat' } })
  g.node(5, 'CLIPTextEncode', { title: 'Not this', inputs: [socket('clip', 'CLIP', 3)], outputs: [output('CONDITIONING', 'CONDITIONING')], widgets: { text: o.negative ?? 'blurry, and a much longer text than the prompt has' } })
  g.node(6, 'EmptyLatentImage', { outputs: [output('LATENT', 'LATENT')], widgets: { width: o.width ?? 512, height: 768, batch_size: 1 } })
  g.node(7, 'KSampler', {
    inputs: [socket('model', 'MODEL', 4), socket('positive', 'CONDITIONING', 5), socket('negative', 'CONDITIONING', 6), socket('latent_image', 'LATENT', 7)],
    outputs: [output('LATENT', 'LATENT')],
    widgets: { seed: o.seed ?? 42, control_after_generate: o.control ?? 'randomize', steps: 8, cfg: 1, sampler_name: 'euler' }
  })
  g.node(8, 'VAEDecode', { inputs: [socket('samples', 'LATENT', 8), socket('vae', 'VAE', 9)], outputs: [output('IMAGE', 'IMAGE')] })
  g.link(1, 1, 0, 10, 0, 'MODEL')
  g.link(2, 2, 0, 4, 0, 'CLIP')
  g.link(3, 2, 0, 5, 0, 'CLIP')
  g.link(4, 10, 0, 7, 0, 'MODEL')
  g.link(5, 4, 0, 7, 1, 'CONDITIONING')
  g.link(6, 5, 0, 7, 2, 'CONDITIONING')
  g.link(7, 6, 0, 7, 3, 'LATENT')
  g.link(8, 7, 0, 8, 0, 'LATENT')
  g.link(9, 3, 0, 8, 1, 'VAE')
  if (!o.noSave) {
    g.node(9, 'SaveImage', { title: 'Keep', inputs: [socket('images', 'IMAGE', 10)], widgets: { filename_prefix: 'mine/%date:yyyy%_%KSampler.seed%' } })
    g.link(10, 8, 0, 9, 0, 'IMAGE')
  }
  o.more?.(g)
  return g.json()
}

const INFO = { name: 'My flow', path: 'My flow.json', origin: 'here', comfyVersion: '1' }
const DEFS = parseDefinitions(objectInfo())

function opened(json: unknown, defs = DEFS): Snapshot {
  const r = openWorkflow(json, defs, INFO)
  if (!r.ok) throw new Error(`refused (${r.reason}): ${r.problems.join(' / ')}`)
  return r.snapshot
}
function refused(json: unknown): { reason: string; problems: string[] } {
  const r = openWorkflow(json, DEFS, INFO)
  if (r.ok) throw new Error('was not refused')
  return r
}
const fieldOf = (s: { fields: WorkflowField[] }, label: string, group?: string): WorkflowField => {
  const f = s.fields.find((x) => x.label === label && (group === undefined || x.group === group))
  if (!f) throw new Error(`no field ${label}`)
  return f
}
const savedValues = (s: Snapshot): Record<string, string | number | boolean> =>
  Object.fromEntries(s.fields.filter((f) => f.kind !== 'readonly' && f.value !== null).map((f) => [f.id, f.value as string]))

const dirs: string[] = []
const fakes: FakeComfy[] = []
function tempDir(): string {
  const d = makeTempDir()
  dirs.push(d)
  return d
}
afterEach(async () => {
  for (const f of fakes.splice(0)) await f.stop()
  for (const d of dirs.splice(0)) removeDir(d)
  vi.restoreAllMocks()
})

// ---- the service on a fake server ----------------------------------------------------------------------------------------

interface Kit {
  root: string
  appData: string
  libraryDir: string
  service: WorkflowsApi
  handle: ServerHandle
  fake: FakeComfy
  workflows: Record<string, unknown>
  info: Record<string, unknown>
  submitted: { jobs: JobSettings[]; gpu: string }[]
  inputs: ReturnType<typeof createFakeInputs>
  online: { value: boolean }
}

async function kit(workflows: Record<string, unknown>, o: FakeComfyOptions = {}, root = tempDir()): Promise<Kit> {
  const info = objectInfo()
  const fake = await startFakeComfy({ objectInfo: info, workflows, monitorEveryMs: 0, ...o })
  fakes.push(fake)
  const config: ServerConfig = { id: 'manual:one', name: 'One', url: fake.url, source: 'manual', enabled: true }
  const handle: ServerHandle = { config, client: createComfyClient(fake.url, { clientId: 'client-test' }) }
  const appData = join(root, 'appdata')
  const libraryDir = join(root, 'studio')
  mkdirSync(appData, { recursive: true })
  const submitted: Kit['submitted'] = []
  const inputs = createFakeInputs()
  const online = { value: true }
  const service = createWorkflowService({
    servers: () => [handle],
    isOnline: () => online.value,
    store: createSnapshotStore({ libraryDir: () => libraryDir }),
    forms: createFormStore(appData),
    inputs,
    submit: (req) => {
      submitted.push(req)
      return { batchId: 'b', jobIds: req.jobs.map((_j, i) => `j${i}`) }
    },
    random: seededRandom(3)
  })
  return { root, appData, libraryDir, service, handle, fake, workflows, info, submitted, inputs, online }
}

async function openForm(k: Kit, path = 'My flow.json', update = false): Promise<Extract<Awaited<ReturnType<WorkflowsApi['open']>>, { ok: true }>> {
  const r = await k.service.open('manual:one', path, update)
  if (!r.ok) throw new Error(`refused: ${r.problems.join(' / ')}`)
  return r
}

/** Every file below `dir`, as text. */
function allText(dir: string): string {
  if (!existsSync(dir)) return ''
  return readdirSync(dir)
    .map((n) => join(dir, n))
    .map((p) => (statSync(p).isDirectory() ? allText(p) : readFileSync(p, 'latin1')))
    .join('\n')
}

// ---------------------------------------------------------------------------------------------------------------------------

describe('reading saved workflows', () => {
  it('takes only paths inside the workflows folder', () => {
    for (const ok of ['a.json', 'sub/a b.json', 'My flow (2).json', '..a/b.json']) expect(isWorkflowPath(ok)).toBe(true)
    for (const bad of ['', '/a.json', '../a.json', 'a/../b.json', 'a\\b.json', 'a//b.json', './a.json', 'a/..', 'a\nb.json', 5, null]) expect(isWorkflowPath(bad)).toBe(false)
  })

  it('keeps the .json files of the list, and the times it knows', () => {
    expect(parseWorkflowList([{ path: 'a.json', size: 1, modified: 5 }, { path: 'x.txt' }, { path: '../b.json' }, 'old.json', { path: 'sub\\c.JSON' }, null])).toEqual([
      { path: 'a.json', modified: 5 },
      { path: 'old.json' },
      { path: 'sub/c.JSON' }
    ])
    expect(parseWorkflowList({ error: 'x' })).toEqual([])
  })

  it('lists by name and reads a file in a folder, with a space and a plus in its name', async () => {
    const k = await kit({ 'b.json': flow(), 'sub/a + b.json': flow(), 'A.json': flow(), 'notes.txt': 'x' })
    expect((await k.service.list('manual:one')).map((e) => [e.path, e.name, typeof e.modified])).toEqual([
      ['A.json', 'A', 'number'],
      ['b.json', 'b', 'number'],
      ['sub/a + b.json', 'a + b', 'number']
    ])
    expect((await openForm(k, 'sub/a + b.json')).form).toMatchObject({ name: 'a + b', path: 'sub/a + b.json' })
  })

  it('a server without a workflows folder has none; an unknown server, path or file is one plain sentence', async () => {
    const k = await kit({}, { workflows: undefined })
    expect(await k.service.list('manual:one')).toEqual([])
    await expect(k.service.list('manual:two')).rejects.toThrow('That server is not in the list')
    await expect(k.service.open('manual:one', '../x.json')).rejects.toThrow('not a file in the workflows folder')
    await expect(k.service.open('manual:one', 'gone.json')).rejects.toThrow('no longer on the server')
    expect(k.fake.state.received.requests.some((r) => r.includes('..'))).toBe(false)
  })

  it('a file that is not JSON is said without quoting it', async () => {
    const k = await kit({ 'bad.json': `{"api_key": "${FAKE_KEY}", ` })
    const e = await k.service.open('manual:one', 'bad.json').catch((x: unknown) => x as Error)
    expect(e).toBeInstanceOf(Error)
    expect((e as Error).message).toBe('That workflow file is not readable JSON.')
  })
})

describe('keys', () => {
  it('tells key names from names that only look alike', () => {
    for (const n of ['api_key', 'openrouter_api_key', 'apiKey', 'API key', 'secret', 'password', 'hf_token', 'access_token', 'auth-token', 'Authorization', 'credentials', 'client_secret']) expect(isKeyName(n), n).toBe(true)
    for (const n of ['max_tokens', 'token_normalization', 'weight_interpretation', 'keyframe', 'key_frames', 'secretary', 'tokens', 'keep', 'monkey', 'negative_prompt', 'author']) expect(isKeyName(n), n).toBe(false)
  })

  it('tells key texts from plain text', () => {
    for (const t of [FAKE_KEY, `hf_${'aB3'.repeat(10)}`, `AIza${'x1Y'.repeat(11)}`, `ghp_${'a1'.repeat(15)}`, `xai-${'a1'.repeat(15)}`, `Authorization: Bearer ${'a1'.repeat(12)}`]) expect(looksLikeKey(`text ${t} text`)).toBe(true)
    for (const t of ['task-oriented-lighting-with-many-words', 'a risk-averse-but-brave-looking-person', 'mask-0123456789abcdefgh', 'the bearer responsibilities of office', 'sk-8', 'hf_model', 'OPENROUTER_API_KEY', 'https://example.com/a?b=1']) {
      expect(looksLikeKey(t), t).toBe(false)
    }
  })

  it('refuses a job that would send one, and names the node, the field and the way out, never the value', () => {
    const json = flow({
      more: (g) => {
        g.node(20, 'RulZOpenRouterVision', { title: 'Describe', inputs: [socket('image', 'IMAGE', 100)], outputs: [output('STRING', 'STRING')], widgets: { model: 'some/model', api_key: FAKE_KEY, max_tokens: 500 } })
        g.link(100, 8, 0, 20, 0, 'IMAGE')
      }
    })
    const r = refused(json)
    expect(r.reason).toBe('key')
    expect(r.problems).toHaveLength(1)
    expect(r.problems[0]).toMatch(/"Describe" \(node 20\).*"api_key".*openrouter_api_key\.txt.*OPENROUTER_API_KEY/)
    expect(JSON.stringify(r)).not.toContain(FAKE_KEY.slice(0, 20))
  })

  it('any text in a key field is one; an empty field, or the name of an environment variable, is none', () => {
    const graph = (v: ApiGraph[string]['inputs'][string]): ApiGraph => ({ '1': { class_type: 'X', inputs: { api_key: v, max_tokens: 400, token_normalization: 'none', weight_interpretation: 'comfy' } } })
    expect(findKeys(graph('hunter2'))).toMatchObject([{ node: '1', input: 'api_key' }])
    expect(findKeys(graph(''))).toEqual([])
    // capitals are no excuse in a plain key field; only an input that asks for a variable's name may hold one
    expect(findKeys(graph('MY_PASSWORD_2026'))).toHaveLength(1)
    expect(findKeys({ '1': { class_type: 'X', inputs: { api_key_env: 'OPENROUTER_API_KEY' } } })).toEqual([])
    expect(findKeys({ '1': { class_type: 'X', inputs: { api_key_env: 'hunter2' } } })).toHaveLength(1)
    // through a wire from a text node
    expect(findKeys({ ...graph(['2', 0]), '2': { class_type: 'PrimitiveString', inputs: { value: 'hunter2' } } })).toMatchObject([{ node: '2', input: 'value' }])
  })

  it('a key in a switched-off node does not block, and goes nowhere', async () => {
    const json = flow({ more: (g) => g.node(20, 'RulZOpenRouterVision', { mode: 2, widgets: { model: 'some/model', api_key: FAKE_KEY, max_tokens: 500 } }) })
    const k = await kit({ 'My flow.json': json })
    await openForm(k)
    expect(allText(k.root)).not.toContain(FAKE_KEY)
  })

  it('a refused workflow, and a refused run, leave the key in no file and in no log', async () => {
    const logs: unknown[] = []
    for (const m of ['log', 'warn', 'error', 'info', 'debug'] as const) vi.spyOn(console, m).mockImplementation((...a) => void logs.push(...a))
    const withKey = flow({
      more: (g) => {
        g.node(20, 'RulZOpenRouterVision', { inputs: [socket('image', 'IMAGE', 100)], outputs: [output('STRING', 'STRING')], widgets: { model: 'some/model', api_key: FAKE_KEY, max_tokens: 500 } })
        g.link(100, 8, 0, 20, 0, 'IMAGE')
      }
    })
    const inTitle = flow({ more: (g) => g.node(20, 'CLIPLoader', { title: `my ${FAKE_KEY}`, widgets: { clip_name: 'te.safetensors' } }) })
    const inPrompt = flow({ prompt: `a boat ${FAKE_KEY}` })
    const k = await kit({ 'key.json': withKey, 'title.json': inTitle, 'prompt.json': inPrompt, 'My flow.json': flow() })
    const said: string[] = []
    for (const p of ['key.json', 'title.json', 'prompt.json']) {
      const r = await k.service.open('manual:one', p)
      expect(r).toMatchObject({ ok: false, reason: 'key' })
      said.push(JSON.stringify(r))
    }
    expect(existsSync(join(k.libraryDir, 'Workflows'))).toBe(false)

    const { form } = await openForm(k)
    const prompt = form.fields.find((f) => f.role === 'prompt') as WorkflowField
    for (const values of [{ [prompt.id]: `x ${FAKE_KEY}` }, { [fieldOf(form, 'sampler_name').id]: FAKE_KEY }, { [FAKE_KEY]: 'x' }]) {
      const e = await k.service.run({ snapshot: form.id, values, seedModes: {}, count: 1, gpu: 'both' }).catch((x: unknown) => x as Error)
      expect(e).toBeInstanceOf(Error)
      said.push((e as Error).message)
    }
    await expect(k.service.saveLayout(form.id, { labels: { [prompt.id]: FAKE_KEY }, hidden: [], place: {}, order: [] })).rejects.toThrow('looks like an API key')
    expect(k.submitted).toEqual([])
    expect(said.join('\n') + logs.map(String).join('\n') + allText(k.root)).not.toContain(FAKE_KEY.slice(0, 16))
  })
})

describe('the fields of a form', () => {
  it('finds each value\'s place in the job, its kind, limits and role', () => {
    const s = opened(flow())
    const seen = s.fields.map((f) => [f.label, f.kind, f.role, f.value, f.targets.map((t) => `${t.node}.${t.input}`).join()])
    expect(seen).toEqual(
      expect.arrayContaining([
        ['unet_name', 'choice', 'model', 'base.safetensors', '1.unet_name'],
        ['weight_dtype', 'choice', 'other', 'default', '1.weight_dtype'],
        ['clip_name', 'choice', 'model', 'te.safetensors', '2.clip_name'],
        ['vae_name', 'choice', 'model', 'vae.safetensors', '3.vae_name'],
        ['lora_name', 'choice', 'lora', 'style.safetensors', '10.lora_name'],
        ['strength_model', 'float', 'loraStrength', 0.8, '10.strength_model'],
        ['text', 'multiline', 'prompt', 'a {red|blue} boat', '4.text'],
        ['text', 'multiline', 'negative', 'blurry, and a much longer text than the prompt has', '5.text'],
        ['width', 'int', 'size', 512, '6.width'],
        ['height', 'int', 'size', 768, '6.height'],
        ['batch_size', 'int', 'other', 1, '6.batch_size'],
        ['seed', 'int', 'seed', 42, '7.seed'],
        ['steps', 'int', 'other', 8, '7.steps'],
        ['cfg', 'float', 'other', 1, '7.cfg'],
        ['sampler_name', 'choice', 'other', 'euler', '7.sampler_name']
      ])
    )
    expect(seen).toHaveLength(15) // and no file name: that one is Studio's
    expect(fieldOf(s, 'seed')).toMatchObject({ seedMode: 'random', min: 0, max: MAX_SEED })
    expect(fieldOf(s, 'width')).toMatchObject({ min: 16, max: 4096, step: 8 })
    expect(s.outputs).toEqual([{ node: '9', kind: 'image', title: 'Keep' }])
    expect(s.graph['9'].inputs.filename_prefix).toBe('')
    expect(s.dynamic).toEqual(expect.arrayContaining([{ node: '4', input: 'text' }]))
    expect(s.notes).toEqual([])
  })

  it('one value on a subgraph reaches every place inside, and other seed modes come through', () => {
    const json = flow({
      control: 'increment',
      more: (g) => {
        g.subgraph('00000000-0000-4000-8000-000000000001', [['image', 'IMAGE'], ['how many', 'INT']], [['IMAGE', 'IMAGE']], (i) => {
          i.node(30, 'BigSampler', { inputs: [widgetSocket('steps', 'INT', 1)], outputs: [output('IMAGE', 'IMAGE')], widgets: { steps: 4 } })
          i.node(31, 'BigSampler', { inputs: [widgetSocket('steps', 'INT', 2)], outputs: [output('IMAGE', 'IMAGE')], widgets: { steps: 4 } })
          i.node(32, 'SaveImage', { inputs: [socket('images', 'IMAGE', 3)], widgets: { filename_prefix: 'x' } })
          i.link(1, -10, 1, 30, 0, 'INT')
          i.link(2, -10, 1, 31, 0, 'INT')
          i.link(3, 30, 0, 32, 0, 'IMAGE')
          i.link(4, 31, 0, -20, 0, 'IMAGE')
        })
        g.node(40, '00000000-0000-4000-8000-000000000001', {
          title: 'Twice',
          inputs: [socket('image', 'IMAGE', 100), widgetSocket('how many', 'INT')],
          outputs: [output('IMAGE', 'IMAGE')],
          widgets: { 'how many': 7 }
        })
        g.node(41, 'SaveImage', { inputs: [socket('images', 'IMAGE', 101)], widgets: { filename_prefix: 'y' } })
        g.link(100, 8, 0, 40, 0, 'IMAGE')
        g.link(101, 40, 0, 41, 0, 'IMAGE')
      }
    })
    const s = opened(json)
    const many = fieldOf(s, 'how many')
    expect(many).toMatchObject({ kind: 'int', value: 7, group: 'Twice' })
    expect(many.targets.map((t) => t.node).sort()).toEqual(['40:30', '40:31'])
    expect(fieldOf(s, 'seed').seedMode).toBe('increment')
    expect(s.outputs.map((o) => o.node).sort()).toEqual(['40:32', '41', '9'])
  })

  it('pictures, switches and video nodes: what is Studio\'s is no field, what the gallery cannot show is a note', () => {
    const s = opened(
      flow({
        more: (g) => {
          g.node(20, 'LoadImage', { title: 'Face', outputs: [output('IMAGE', 'IMAGE'), output('MASK', 'MASK')], widgets: { image: 'a.png' } })
          g.node(21, 'ImageSwitch', { inputs: [socket('image', 'IMAGE', 100)], outputs: [output('IMAGE', 'IMAGE')], widgets: { flip: false } })
          g.node(22, 'VHS_VideoCombine', { title: 'Clip', inputs: [socket('images', 'IMAGE', 101)], widgets: { frame_rate: 24, filename_prefix: 'v', format: 'video/h264-mp4', save_output: true } })
          g.node(23, 'VHS_VideoCombine', { title: 'Look', inputs: [socket('images', 'IMAGE', 102)], widgets: { frame_rate: 24, filename_prefix: 'v', format: 'video/h264-mp4', save_output: false } })
          g.node(24, 'VHS_VideoCombine', { title: 'Gif', inputs: [socket('images', 'IMAGE', 103)], widgets: { frame_rate: 24, filename_prefix: 'v', format: 'image/gif', save_output: true } })
          g.node(25, 'PreviewImage', { title: 'Peek', inputs: [socket('images', 'IMAGE', 104)] })
          g.link(100, 20, 0, 21, 0, 'IMAGE')
          for (const [i, to] of [22, 23, 24, 25].entries()) g.link(101 + i, 21, 0, to, 0, 'IMAGE')
        }
      })
    )
    expect(fieldOf(s, 'image')).toMatchObject({ kind: 'image', role: 'picture', value: 'a.png' })
    expect(fieldOf(s, 'flip')).toMatchObject({ kind: 'boolean', value: false, targets: [{ node: '21', input: 'flip' }] })
    expect(s.outputs.map((o) => [o.kind, o.title])).toEqual(expect.arrayContaining([['image', 'Keep'], ['video', 'Clip']]))
    expect(s.outputs).toHaveLength(2)
    // save_output of the counted one is Studio's; the others may be switched
    expect(s.fields.filter((f) => f.label === 'save_output').map((f) => f.group).sort()).toEqual(['Gif', 'Look'])
    expect(choicesOf(fieldOf(s, 'format', 'Clip'), s.graph, DEFS)).toEqual(['video/h264-mp4', 'video/webm'])
    expect(s.notes).toHaveLength(2)
    expect(s.notes.join()).toMatch(/"Look" does not save/)
    expect(s.notes.join()).toMatch(/"Gif" makes a format/)
  })

  it('a widget fed by an old primitive node has no field, and the page says so', () => {
    const json = flow({
      more: (g) => {
        g.node(20, 'PrimitiveNode', { outputs: [output('INT', 'INT')], widgets: { value: 5 } })
        g.node(21, 'BigSampler', { title: 'Second', inputs: [widgetSocket('steps', 'INT', 100)], outputs: [output('IMAGE', 'IMAGE')], widgets: { steps: 5 } })
        g.node(22, 'SaveImage', { inputs: [socket('images', 'IMAGE', 101)], widgets: { filename_prefix: 'z' } })
        g.link(100, 20, 0, 21, 0, 'INT')
        g.link(101, 21, 0, 22, 0, 'IMAGE')
      }
    })
    const s = opened(json)
    expect(s.fields.some((f) => f.group === 'Second')).toBe(false)
    expect(s.notes.join()).toMatch(/"steps" of "Second" comes from a primitive node/)
    expect(s.graph['21'].inputs.steps).toBe(5)
  })

  it('says that a node with its own list of pictures uses the saved one', () => {
    const json = flow({
      more: (g) => {
        g.node(20, 'LoadImageBatchHEIC', { title: 'Album', outputs: [output('IMAGE', 'IMAGE')], widgets: { image_list: '["x.png"]', mode: 'a' } })
        g.node(21, 'SaveImage', { inputs: [socket('images', 'IMAGE', 100)], widgets: { filename_prefix: 'z' } })
        g.link(100, 20, 0, 21, 0, 'IMAGE')
      }
    })
    expect(opened(json).notes.join()).toMatch(/"Album" keeps its own list of pictures/)
  })

  it('a workflow with previews only is refused, and so is one that is none', () => {
    const r = refused(
      flow({
        noSave: true,
        more: (g) => {
          g.node(9, 'PreviewImage', { inputs: [socket('images', 'IMAGE', 100)] })
          g.link(100, 8, 0, 9, 0, 'IMAGE')
        }
      })
    )
    expect(r.reason).toBe('no-output')
    expect(r.problems[0]).toMatch(/no node whose picture or video/)
    expect(refused({ hello: 1 }).reason).toBe('convert')
    expect(refused(null).reason).toBe('convert')
  })

  it('opens a form of 150 nodes fast', () => {
    const json = flow({
      more: (g) => {
        for (let i = 0; i < 140; i++) {
          g.node(200 + i * 2, 'BigSampler', { outputs: [output('IMAGE', 'IMAGE')], widgets: { steps: 3 } })
          g.node(201 + i * 2, 'SaveImage', { inputs: [socket('images', 'IMAGE', 1000 + i)], widgets: { filename_prefix: 'q' } })
          g.link(1000 + i, 200 + i * 2, 0, 201 + i * 2, 0, 'IMAGE')
        }
      }
    })
    const t0 = performance.now()
    const s = opened(json)
    const ms = performance.now() - t0
    expect(s.fields.length).toBeGreaterThan(150)
    expect(ms).toBeLessThan(5000) // some 100 ms on an idle machine
  })
})

describe('snapshots', () => {
  it('are named by their own text, written once and read back', () => {
    const dir = tempDir()
    const store = createSnapshotStore({ libraryDir: () => dir })
    const s = opened(flow())
    const id = store.write(s)
    const file = join(dir, 'Workflows', `${id}.json`)
    expect(createHash('sha256').update(readFileSync(file)).digest('hex')).toBe(id)
    const before = statSync(file).mtimeMs
    expect(store.write(structuredClone(s))).toBe(id)
    expect(statSync(file).mtimeMs).toBe(before)
    expect(readdirSync(join(dir, 'Workflows'))).toEqual([`${id}.json`])
    expect(createSnapshotStore({ libraryDir: () => dir }).read(id)).toEqual(JSON.parse(JSON.stringify(s)))
    expect(canonicalJson({ b: 1, a: [2, { d: undefined, c: 3 }] })).toBe('{"a":[2,{"c":3}],"b":1}')
  })

  it('a changed, missing or badly named one is refused in one sentence; another library folder has its own', () => {
    let dir = tempDir()
    const first = dir
    const store = (): ReturnType<typeof createSnapshotStore> => createSnapshotStore({ libraryDir: () => dir })
    const id = store().write(opened(flow()))
    const file = join(dir, 'Workflows', `${id}.json`)
    const s = store()
    dir = tempDir()
    expect(() => s.read(id)).toThrow('is gone from')
    expect(s.has(id)).toBe(false)
    dir = first
    expect(s.has(id)).toBe(true)
    writeFileSync(file, readFileSync(file, 'utf8').replace('base.safetensors', 'evil.safetensors'))
    expect(() => store().read(id)).toThrow('is damaged')
    expect(() => s.read('../../x')).toThrow('not the id')
    // the same form opened again puts the right content back and keeps the damaged file
    expect(store().write(opened(flow()))).toBe(id)
    expect(store().has(id)).toBe(true)
    expect(readdirSync(join(dir, 'Workflows')).length).toBe(2)
  })

  it('"changed" looks past seeds, titles, places and dates, and sees everything else', () => {
    const base = compareKey(opened(flow()))
    const other = (json: unknown, now = new Date()): string => {
      const r = openWorkflow(json, DEFS, { name: 'renamed', path: 'x/y.json', origin: 'there', comfyVersion: '2', now: () => now })
      if (!r.ok) throw new Error('refused')
      return compareKey(r.snapshot)
    }
    expect(other(flow({ seed: 7 }), new Date(2031, 1, 1))).toBe(base)
    expect(other(flow({ width: 520 }))).not.toBe(base)
    expect(other(flow({ prompt: 'x' }))).not.toBe(base)
    expect(other(flow({ seed: 7, control: 'fixed' }))).toBe(base)
  })
})

describe('building a job', () => {
  it('gives the same job for the same id, and only Studio\'s prefixes and picks differ for another', () => {
    const s = opened(flow({ prompt: 'a {red|blue|green|pink|grey|black} boat with {one|two|three|four} sails' }))
    const values = savedValues(s)
    const a = buildWorkflow(s, values, '20261216-101010-aaaa')
    expect(buildWorkflow(structuredClone(s), { ...values }, '20261216-101010-aaaa')).toEqual(a)
    expect(a.graph['9'].inputs.filename_prefix).toBe('RulZ Studio/20261216-101010-aaaa')
    expect(a.sentPrompt).toMatch(/^a (red|blue|green|pink|grey|black) boat with (one|two|three|four) sails$/)
    expect(a.graph['4'].inputs.text).toBe(a.sentPrompt)
    const picks = new Set(Array.from({ length: 40 }, (_x, i) => buildWorkflow(s, values, `20261216-101010-a${100 + i}`).sentPrompt))
    expect(picks.size).toBeGreaterThan(5)
    expect(s.graph['9'].inputs.filename_prefix).toBe('') // the snapshot is never touched
  })

  it('writes every value to every place, uploads pictures by their stored name, and numbers the outputs', () => {
    const s = opened(
      flow({
        more: (g) => {
          g.node(20, 'LoadImage', { outputs: [output('IMAGE', 'IMAGE')], widgets: { image: 'a.png' } })
          g.node(21, 'SaveVideo', { inputs: [socket('images', 'IMAGE', 100)], widgets: { filename_prefix: 'v' } })
          g.link(100, 20, 0, 21, 0, 'IMAGE')
        }
      })
    )
    const sha = 'ab'.repeat(32)
    const picture = fieldOf(s, 'image')
    const b = buildWorkflow(s, { ...savedValues(s), [picture.id]: `input:${sha}`, [fieldOf(s, 'cfg').id]: 3.5 }, 'J')
    expect(b.inputs).toEqual([`input:${sha}`])
    expect(b.graph['20'].inputs.image).toBe(`rulz-studio/${sha}.png`)
    expect(b.graph['7'].inputs.cfg).toBe(3.5)
    expect(s.outputs.map((o) => b.graph[o.node].inputs.filename_prefix)).toEqual(['RulZ Studio/J', 'RulZ Studio/J-o2'])
    expect(buildWorkflow(s, { ...savedValues(s), [picture.id]: 'b.png' }, 'J')).toMatchObject({ inputs: [], graph: { '20': { inputs: { image: 'b.png' } } } })
  })

  it('a value whose place is gone is one plain sentence', () => {
    const s = opened(flow())
    delete s.graph['6'].inputs.width
    expect(() => buildWorkflow(s, savedValues(s), 'J')).toThrow('"width" of "EmptyLatentImage" has no place')
  })
})

describe('opening a form again', () => {
  it('keeps the first form and says that the workflow changed; updating carries the last values over', async () => {
    const workflows: Record<string, unknown> = { 'My flow.json': flow() }
    const k = await kit(workflows)
    const first = await openForm(k)
    expect(first.changed).toBe(false)
    expect(first.last).toBeUndefined()
    const prompt = fieldOf(first.form, 'text', 'What to see')
    const lora = fieldOf(first.form, 'lora_name')
    await k.service.run({ snapshot: first.form.id, values: { [prompt.id]: 'a tower', [lora.id]: 'face.safetensors' }, seedModes: {}, count: 3, gpu: 'manual:one' })

    // only the seed moved: nothing to update
    workflows['My flow.json'] = flow({ seed: 43 })
    const same = await openForm(k)
    expect(same).toMatchObject({ changed: false, form: { id: first.form.id }, last: { count: 3, values: { [prompt.id]: 'a tower' } } })

    workflows['My flow.json'] = flow({ width: 1024, more: (g) => g.node(50, 'CLIPLoader', { mode: 4, widgets: { clip_name: 'te.safetensors' } }) })
    const changed = await openForm(k)
    expect(changed).toMatchObject({ changed: true, form: { id: first.form.id } })
    const updated = await openForm(k, 'My flow.json', true)
    expect(updated.changed).toBe(false)
    expect(updated.form.id).not.toBe(first.form.id)
    expect(fieldOf(updated.form, 'width').value).toBe(1024)
    expect(updated.last?.values[lora.id]).toBe('face.safetensors')
    expect((await openForm(k)).form.id).toBe(updated.form.id)

    // the old one still opens for a picture made with it
    const old = await k.service.openSnapshot(first.form.id)
    expect(fieldOf(old.form, 'width').value).toBe(512)
    await expect(k.service.openSnapshot('0'.repeat(64))).rejects.toThrow('is gone from')
  })

  it('a form whose file is gone is made anew', async () => {
    const k = await kit({ 'My flow.json': flow() })
    const { form } = await openForm(k)
    removeDir(join(k.libraryDir, 'Workflows'))
    k.workflows['My flow.json'] = flow({ width: 640 })
    const again = await openForm(k)
    expect(again.changed).toBe(false)
    expect(again.form.id).not.toBe(form.id)
  })

  it('gives live choices, new files included, and says what a server lacks', async () => {
    const k = await kit({ 'My flow.json': flow() })
    const { form } = await openForm(k)
    const unet = fieldOf(form, 'unet_name')
    expect(form.choices[unet.id]).toEqual(['base.safetensors', 'sub/other.safetensors'])
    expect(form.servers).toEqual([{ id: 'manual:one', ok: true, missingNodes: [] }])
    k.info.UNETLoader = node('UNETLoader', { unet_name: [['base.safetensors', 'new.safetensors']], weight_dtype: [['default']] }, ['MODEL'])
    expect((await openForm(k)).form.choices[unet.id]).toEqual(['base.safetensors', 'new.safetensors'])
    delete k.info.LoraLoaderModelOnly
    const r = await k.service.openSnapshot(form.id)
    expect(r.form.servers).toEqual([{ id: 'manual:one', ok: false, missingNodes: ['LoraLoaderModelOnly'] }])
    // without a server the form still opens
    k.online.value = false
    expect((await k.service.openSnapshot(form.id)).form).toMatchObject({ choices: {}, servers: [] })
  })
})

describe('the layout and the forms file', () => {
  it('cleans what the page sends and keeps it per workflow', async () => {
    const k = await kit({ 'My flow.json': flow() })
    const { form, layout } = await openForm(k)
    expect(layout).toEqual({ labels: {}, hidden: [], place: {}, order: [] })
    const [a, b] = form.fields
    const clean = await k.service.saveLayout(form.id, {
      labels: { [a.id]: `  My   ${'x'.repeat(200)} `, [b.id]: '   ', nope: 'x' },
      hidden: [b.id, b.id, 'nope'],
      place: { [a.id]: 'more', [b.id]: 'elsewhere' as 'main', nope: 'main' },
      order: [b.id, 'nope', a.id]
    })
    expect(clean.labels[a.id]).toHaveLength(WORKFLOW_LABEL_MAX)
    expect(clean).toMatchObject({ hidden: [b.id], place: { [a.id]: 'more' }, order: [b.id, a.id] })
    expect(Object.keys(clean.labels)).toEqual([a.id])
    expect((await openForm(k)).layout).toEqual(clean)
    expect(cleanLayout('x', form.fields)).toEqual({ labels: {}, hidden: [], place: {}, order: [] })
    expect(cleanLayout(JSON.parse(`{"labels":{"__proto__":"x"},"place":{"__proto__":"main"}}`), form.fields).labels).toEqual({})
  })

  it('an arrangement of an older form leaves the fields it does not have alone', () => {
    const fields = [{ id: 'a' }, { id: 'b' }] as WorkflowField[]
    const stored = { labels: { a: 'A', new: 'N' }, hidden: ['new'], place: { new: 'more' as const }, order: ['new', 'a'] }
    expect(mergeLayout(stored, { labels: {}, hidden: ['a'], place: {}, order: ['b', 'a'] }, fields)).toEqual({
      labels: { new: 'N' },
      hidden: ['a', 'new'],
      place: { new: 'more' },
      order: ['b', 'a', 'new']
    })
    // "put everything back" does that for all of them
    expect(mergeLayout(stored, { labels: {}, hidden: [], place: {}, order: [] }, fields)).toEqual({ labels: {}, hidden: [], place: {}, order: [] })
  })

  it('a changed library folder gets the forms of the old one', () => {
    const [from, to] = [tempDir(), tempDir()]
    let dir = from
    const store = createSnapshotStore({ libraryDir: () => dir })
    const id = store.write(opened(flow()))
    dir = to
    expect(store.has(id)).toBe(false)
    store.bringFrom(from)
    store.bringFrom(from)
    expect(store.read(id).name).toBe(opened(flow()).name)
    store.bringFrom(join(from, 'nowhere'))
  })

  it('nodes of one title carry their number, others do not', () => {
    const json = flow()
    const plain = opened(json).fields.map((f) => f.group)
    expect(plain).toContain('What to see')
    expect(plain.join()).not.toContain('#')
    const same = JSON.parse(JSON.stringify(json).split('"Not this"').join('"What to see"'))
    const groups = new Set(opened(same).fields.map((f) => f.group))
    expect([...groups]).toEqual(expect.arrayContaining(['What to see #4', 'What to see #5']))
    expect(groups.has('What to see')).toBe(false)
  })

  it('a damaged file is kept aside, and a good entry survives a bad one beside it', () => {
    const dir = tempDir()
    const file = join(dir, 'workflow-forms.json')
    writeFileSync(file, '{ nope')
    const store = createFormStore(dir)
    store.update('k', (r) => ({ ...r, snapshot: 'a'.repeat(64) }))
    expect(readdirSync(dir).length).toBe(2)
    const raw = JSON.parse(readFileSync(file, 'utf8')) as { forms: Record<string, unknown> }
    raw.forms.bad = 7
    writeFileSync(file, JSON.stringify(raw))
    const again = createFormStore(dir)
    expect(again.get('k').snapshot).toBe('a'.repeat(64))
    expect(again.get('bad')).toEqual({ layout: { labels: {}, hidden: [], place: {}, order: [] } })
    expect(readdirSync(dir).length).toBe(3)
  })

  it('two servers of one install share their forms', () => {
    const at = (port: number, root?: string): string => workflowsFolderOf({ url: `http://127.0.0.1:${port}`, ...(root ? { wslComfyRoot: root, wslDistro: 'Ubuntu' } : {}) })
    expect(at(8188, '/home/me/ComfyUI')).toBe(at(8189, '/home/me/ComfyUI/'))
    expect(at(8188, '/home/me/ComfyUI')).not.toBe(at(8188, '/home/me/Other'))
    expect(at(8188)).not.toBe(at(8189))
    expect(at(8188)).toMatch(/^[0-9a-f]{16}$/)
  })
})

describe('running a form', () => {
  it('makes one job per run with its final values, and mirrors them for the gallery', async () => {
    const k = await kit({ 'My flow.json': flow() })
    const { form } = await openForm(k)
    const seed = fieldOf(form, 'seed')
    await k.service.run({ snapshot: form.id, values: { [seed.id]: 5 }, seedModes: { [seed.id]: 'increment' }, count: 3, gpu: 'manual:one' })
    const { jobs, gpu } = k.submitted[0]
    expect(gpu).toBe('manual:one')
    expect(jobs.map((j) => j.workflow?.values[seed.id])).toEqual([5, 6, 7])
    expect(jobs[1]).toMatchObject({
      recipeId: 'workflow',
      recipeVersion: 1,
      variantId: 'workflow',
      values: { prompt: 'a {red|blue} boat', seed: 6 },
      models: { diffusion: 'base.safetensors', textEncoder: 'te.safetensors', vae: 'vae.safetensors' },
      loras: [{ file: 'style.safetensors', strength: 0.8, triggers: [] }],
      workflow: { snapshot: form.id, name: 'My flow' }
    })
    // every field that can be set has its value in the job
    expect(Object.keys(jobs[0].workflow?.values ?? {}).sort()).toEqual(form.fields.map((f) => f.id).sort())

    await k.service.run({ snapshot: form.id, values: {}, seedModes: {}, count: 4, gpu: 'both' })
    const seeds = k.submitted[1].jobs.map((j) => j.workflow?.values[seed.id] as number)
    expect(new Set(seeds).size).toBe(4)
    expect(seeds.every((n) => Number.isSafeInteger(n) && n >= 0)).toBe(true)
  })

  it('checks every value against its field and the server\'s choices', async () => {
    const k = await kit({
      'My flow.json': flow({
        more: (g) => {
          g.node(20, 'LoadImage', { outputs: [output('IMAGE', 'IMAGE')], widgets: { image: 'gone-since.png' } })
          g.node(21, 'ImageSwitch', { inputs: [socket('image', 'IMAGE', 100)], outputs: [output('IMAGE', 'IMAGE')], widgets: { flip: true } })
          g.node(22, 'SaveImage', { inputs: [socket('images', 'IMAGE', 101)], widgets: { filename_prefix: 'z' } })
          g.link(100, 20, 0, 21, 0, 'IMAGE')
          g.link(101, 21, 0, 22, 0, 'IMAGE')
        }
      })
    })
    const { form } = await openForm(k)
    const id = (label: string): string => fieldOf(form, label).id
    const go = (values: Record<string, unknown>, o: Record<string, unknown> = {}): Promise<unknown> =>
      k.service.run({ snapshot: form.id, values: values as Record<string, string>, seedModes: {}, count: 1, gpu: 'both', ...o } as Parameters<WorkflowsApi['run']>[0])
    const bad: [Record<string, unknown>, RegExp][] = [
      [{ [id('steps')]: 1.5 }, /whole number/],
      [{ [id('steps')]: 0 }, /at least 1/],
      [{ [id('steps')]: 101 }, /at most 100/],
      [{ [id('steps')]: '8' }, /must be a number/],
      [{ [id('cfg')]: Infinity }, /must be a number/],
      [{ [id('flip')]: 'yes' }, /on or off/],
      [{ [id('text')]: 5 }, /must be text/],
      [{ [id('text')]: 'x'.repeat(WORKFLOW_TEXT_MAX + 1) }, /too long/],
      [{ [id('sampler_name')]: 'not-there' }, /no longer offers/],
      [{ [id('image')]: 'not-there.png' }, /no longer offers/],
      [{ [id('image')]: `input:${'c'.repeat(64)}` }, /gone from RulZ Render's input folder/],
      [{ 'x|y|z|WIDGET': 1 }, /form has changed/]
    ]
    for (const [values, says] of bad) await expect(go(values)).rejects.toThrow(says)
    await expect(go({}, { count: 0 })).rejects.toThrow('between 1 and 64')
    await expect(go({}, { count: 65 })).rejects.toThrow('between 1 and 64')
    await expect(go({}, { gpu: 'manual:two' })).rejects.toThrow('not in the list')
    await expect(go({}, { seedModes: { [id('seed')]: 'decrement' } })).rejects.toThrow('no such seed mode')
    await expect(go({}, { snapshot: 'x' })).rejects.toThrow('not the id')
    await expect(go({}, { snapshot: 'f'.repeat(64) })).rejects.toThrow('is gone from')
    await expect(k.service.run(undefined as unknown as Parameters<WorkflowsApi['run']>[0])).rejects.toThrow('not a run')
    expect(k.submitted).toEqual([])

    // what it was saved with goes through even when the server no longer lists it: the server decides
    await go({ [id('image')]: 'gone-since.png' })
    const { ref } = await k.inputs.add(new Uint8Array([1, 2, 3]), 'image')
    await go({ [id('image')]: ref, [id('flip')]: false })
    expect(k.submitted).toHaveLength(2)
    expect(k.submitted[1].jobs[0].workflow?.values).toMatchObject({ [id('image')]: ref, [id('flip')]: false })
  })

  it('steps and draws seeds inside the field\'s own limits', () => {
    const f = { min: 0, max: 10 } as WorkflowField
    expect([0, 1, 2, 3].map((i) => seedOf(f, 'increment', 9, i, Math.random))).toEqual([9, 10, 0, 1])
    expect([0, 1, 2].map((i) => seedOf(f, 'fixed', 4, i, Math.random))).toEqual([4, 4, 4])
    const top = { min: 0, max: MAX_SEED } as WorkflowField
    expect([0, 1].map((i) => seedOf(top, 'increment', MAX_SEED, i, Math.random))).toEqual([MAX_SEED, 0])
    for (const r of [0, 0.5, 1 - Number.EPSILON]) {
      const n = seedOf({ min: -5 } as WorkflowField, 'random', 1, 0, () => r)
      expect(Number.isSafeInteger(n) && n >= 0).toBe(true)
    }
    expect(seedOf({ min: 3, max: 5 } as WorkflowField, 'random', 1, 0, () => 0.999999)).toBe(5)
  })
})

describe('the memory a job needs', () => {
  const index = indexModels({ diffusion_models: ['base.safetensors', 'sub\\other.safetensors'], text_encoders: ['te.safetensors'], vae: ['vae.safetensors'], loras: ['style.safetensors'] })
  const sizes: Record<string, number> = { 'base.safetensors': 10, 'sub\\other.safetensors': 20, 'te.safetensors': 5, 'vae.safetensors': 1, 'style.safetensors': 1 }
  const need = (json: unknown, o: { idx?: typeof index; size?: (f: string) => number | undefined; values?: Record<string, string> } = {}) => {
    const s = opened(json)
    const graph = buildWorkflow(s, { ...savedValues(s), ...Object.fromEntries(Object.entries(o.values ?? {}).map(([label, v]) => [fieldOf(s, label).id, v])) }, 'J').graph
    return workflowNeed(graph, objectInfo(), 'idx' in o ? o.idx : index, async (_folder, file) => (o.size ? o.size(file) : sizes[file]) as number | undefined)
  }
  const behind = (id: number, type: string, widgets: Record<string, unknown>, inputs = true): ((g: GraphBuilder) => void) => (g) => {
    g.node(id, type, { title: 'Extra', inputs: inputs ? [socket('image', 'IMAGE', 100)] : [], outputs: [output('IMAGE', 'IMAGE')], widgets })
    g.node(id + 1, 'SaveImage', { inputs: [socket('images', 'IMAGE', 101)], widgets: { filename_prefix: 'z' } })
    if (inputs) g.link(100, 8, 0, id, 0, 'IMAGE')
    g.link(101, id, 0, id + 1, 0, 'IMAGE')
  }

  it('adds up the files named in the job, whatever the slashes', async () => {
    expect(await need(flow())).toEqual({ bytes: 17, largest: 10 })
    expect(await need(flow(), { values: { unet_name: 'sub/other.safetensors' } })).toEqual({ bytes: 27, largest: 20 })
  })

  it('counts two files of one name for two kinds of loader, and one for one kind', async () => {
    const both = indexModels({ diffusion_models: ['model.safetensors'], text_encoders: ['model.safetensors'] })
    const size = async (folder: string): Promise<number> => (folder === 'diffusion_models' ? 10 : 5)
    const unet = { class_type: 'UNETLoader', inputs: { unet_name: 'model.safetensors' } }
    const clip = { class_type: 'CLIPLoader', inputs: { clip_name: 'model.safetensors' } }
    expect(await workflowNeed({ '1': unet, '2': clip }, objectInfo(), both, size)).toMatchObject({ bytes: 15, largest: 10 })
    expect(await workflowNeed({ '1': unet, '2': unet }, objectInfo(), both, size)).toMatchObject({ bytes: 10, largest: 10 })
  })

  it('is unknown for a file it cannot measure and for nodes that load models themselves', async () => {
    expect((await need(flow(), { size: (f) => (f === 'te.safetensors' ? undefined : 1) })).exclusive).toMatch(/size of a model file/)
    expect((await need(flow(), { idx: undefined })).exclusive).toMatch(/does not list/)
    expect((await need(flow({ more: behind(20, 'SelfLoader', { repo_id: 'org/model' }) }))).exclusive).toMatch(/"Extra" loads a model of its own/)
    expect((await need(flow({ more: behind(20, 'BigSampler', { steps: 4 }, false) }))).exclusive).toMatch(/"Extra" loads a model of its own/)
    expect((await need(flow({ more: behind(20, 'DistributedStart', {}) }))).exclusive).toMatch(/spreads the work/)
  })

  it('a node that asks a service elsewhere loads nothing here', async () => {
    const json = flow({
      more: (g) => {
        g.node(20, 'RulZOpenRouterVision', { inputs: [socket('image', 'IMAGE', 100)], outputs: [output('STRING', 'STRING')], widgets: { model: 'some/model', api_key: '', max_tokens: 5 } })
        g.node(21, 'CLIPTextEncode', { inputs: [widgetSocket('text', 'STRING', 101), socket('clip', 'CLIP', 102)], outputs: [output('CONDITIONING', 'CONDITIONING')], widgets: { text: '' } })
        g.link(100, 8, 0, 20, 0, 'IMAGE')
        g.link(101, 20, 0, 21, 0, 'STRING')
        g.link(102, 2, 0, 21, 1, 'CLIP')
      }
    })
    expect((await need(json)).exclusive).toBeUndefined()
  })

  it('reads the lists from the server, and asks for the nodes again before it says one is missing', async () => {
    const k = await kit({}, { models: { diffusion_models: ['base.safetensors'], loras: ['style.safetensors'] } })
    const facts = createServerFacts()
    expect([...((await facts.models(k.handle)) ?? new Map()).keys()].sort()).toEqual(['base.safetensors', 'style.safetensors'])
    const graph: ApiGraph = { '1': { class_type: 'LateNode', inputs: {} } }
    expect(await facts.missing(k.handle, graph)).toEqual(['LateNode'])
    k.info.LateNode = node('LateNode', {}, [])
    const later = createServerFacts()
    expect(await later.missing(k.handle, graph)).toEqual([])
    expect(missingNodes(graph, { toString: 1 })).toEqual(['LateNode'])
  })
})

describe('the facts of an mp4', () => {
  const u32 = (...n: number[]): Buffer => {
    const b = Buffer.alloc(n.length * 4)
    n.forEach((x, i) => b.writeUInt32BE(x, i * 4))
    return b
  }
  const box = (type: string, ...parts: Uint8Array[]): Buffer => {
    const body = Buffer.concat(parts)
    return Buffer.concat([u32(body.length + 8), Buffer.from(type, 'latin1'), body])
  }
  const track = (kind: string, w: number, h: number, scale: number, length: number, frames: number): Buffer =>
    box(
      'trak',
      box('tkhd', u32(0, 0, 0, 1, 0, 0), Buffer.alloc(52), u32(w * 65536, h * 65536)),
      box('mdia', box('mdhd', u32(0, 0, 0, scale, length, 0)), box('hdlr', u32(0, 0), Buffer.from(kind, 'latin1'), Buffer.alloc(12)), box('minf', box('stbl', box('stsz', u32(0, 0, frames)))))
    )
  const mp4 = (...traks: Buffer[]): Buffer =>
    Buffer.concat([box('ftyp', Buffer.from('isomxxxx')), box('mdat', Buffer.alloc(200, 7)), box('moov', box('mvhd', u32(0, 0, 0, 1000, 5000, 0)), ...traks)])

  it('reads the video track, not the sound, also with the index at the end of the file', () => {
    expect(readMp4Facts(mp4(track('soun', 0, 0, 48000, 240000, 999), track('vide', 832, 480, 24000, 121000, 121)))).toEqual({
      width: 832,
      height: 480,
      durationS: 121000 / 24000,
      frames: 121,
      fps: 24
    })
  })

  it('says less, never something wrong, for a file that is cut off or damaged', () => {
    const good = mp4(track('vide', 832, 480, 24, 48, 48))
    expect(readMp4Facts(new Uint8Array())).toEqual({})
    expect(readMp4Facts(Uint8Array.from([0, 0, 0, 1, 1, 1, 1, 1]))).toEqual({})
    expect(readMp4Facts(mp4())).toEqual({ durationS: 5 })
    const whole = readMp4Facts(good)
    for (let cut = 0; cut < good.length; cut++) {
      const facts = readMp4Facts(good.subarray(0, cut))
      for (const [k, v] of Object.entries(facts)) expect(v).toBe(whole[k as keyof typeof whole])
    }
    const random = seededRandom(11)
    for (let i = 0; i < 2000; i++) {
      const b = Buffer.from(good)
      for (let n = 0; n < 4; n++) b[Math.floor(random() * b.length)] = Math.floor(random() * 256)
      for (const v of Object.values(readMp4Facts(b))) expect(Number.isFinite(v) && (v as number) > 0).toBe(true)
    }
  })
})

describe('the server\'s list of Video Combine\'s files', () => {
  it('counts an .mp4 under "gifs" as a video', () => {
    const entry = parseHistoryEntry('p', {
      outputs: { '5': { gifs: [{ filename: 'J_00001-audio.mp4', subfolder: 'RulZ Studio', type: 'output', format: 'video/h264-mp4', frame_rate: 24 }] } },
      status: { status_str: 'success', completed: true, messages: [] }
    })
    expect(entry?.outputs['5']).toMatchObject([{ filename: 'J_00001-audio.mp4', kind: 'video', type: 'output' }])
  })
  it('holdsKey looks everywhere in a value', () => {
    expect(holdsKey({ a: [{ b: FAKE_KEY }] })).toBe(true)
    expect(holdsKey({ a: [{ b: 'x', max_tokens: 5 }], [GIB]: 1 })).toBe(false)
  })
})
