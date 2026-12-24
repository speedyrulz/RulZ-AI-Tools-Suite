// The likeness service: finding RulZ AI Trainer, its command (a fake process host, no Python), the busy rules, the saved
// scores and the photos.
import { mkdir, mkdtemp, readFile, readdir, rm, stat, utimes, writeFile } from 'node:fs/promises'
import { readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridAxis, GridJob } from '@shared/grid'
import type { LikenessJobState } from '@shared/likeness'
import { DEFAULT_SETTINGS } from '@shared/types'
import { GridService, type GridClient } from '../src/main/grid/service'
import { ScoreService, type ScoreGrids } from '../src/main/grid/scores'
import { PhotoList } from '../src/main/likeness/photos'
import { LINE_PREFIX, NO_RESULT, NOT_STARTED, OUT_OF_MEMORY, LOST } from '../src/main/likeness/run'
import { BAD_RESULT, DOES_NOT_START, LikenessService, WRONG_CONTRACT, type LikenessDeps } from '../src/main/likeness/service'
import { LIKENESS_FILE, NEWER_TEXT, parseLikeness } from '../src/main/likeness/store'
import { findTrainer, NOT_INSTALLED, VENV_MISSING, versionAtLeast } from '../src/main/likeness/trainer'
import { answerText, OUTDATED_ANSWER } from '../src/renderer/src/lib/likeness'
import { heavyBusyWhat } from '../src/main/queue/busy-what'
import type { HostedSpec } from '../src/main/win/processHost'
import { FakeHostFactory, type FakeHosted } from './fixtures/fakeHosted'
import { makeGrid } from './scores-helpers'

// ---- a fake RulZ AI Trainer ----

const TRAINER = join('C:', 'apps', 'rulz-trainer')
const APPDATA = join('C:', 'Users', 'u', 'AppData', 'Roaming')

function trainerFs(over: { installed?: string | null; version?: string; python?: boolean } = {}) {
  return {
    readText: (p: string): string => {
      if (p === join(APPDATA, 'RulZ AI Tools Suite', 'installed.json')) {
        if (over.installed === null) throw new Error('ENOENT')
        return over.installed ?? JSON.stringify({ 'rulz-trainer': { dir: TRAINER, version: 'abc123' } })
      }
      if (p === join(TRAINER, 'rulztrainer', '__init__.py')) return `__version__ = "${over.version ?? '4.117.0'}"\n`
      throw new Error('ENOENT')
    },
    exists: (p: string): boolean => p === TRAINER || (over.python !== false && p === join(TRAINER, 'venv', 'Scripts', 'python.exe'))
  }
}

const say = (h: FakeHosted, event: Record<string, unknown>): void => h.say(`${LINE_PREFIX}${JSON.stringify(event)}\n`)

interface Script {
  contract: number
  models: Record<string, { present: boolean; mb: number }>
  /** What `score` does; default: writes a good result and ends. */
  score: ((h: FakeHosted, req: Request, out: string) => void) | null
  download: (h: FakeHosted) => void
}

interface Request {
  contract: number
  faceReferences: string[]
  bodyReferences: string[]
  maxReferences: number
  secondFace: boolean
  images: Array<{ id: string; path: string; group: string; baseline: boolean }>
}

/** A result that fits the request: column c has face 50 + 10c, body 40. */
function resultFor(req: Request): Record<string, unknown> {
  const score = (group: string) => {
    const col = Number(group.split('/')[0])
    return { face: 50 + 10 * col, secondFace: null, body: 40, overall: 47 + 7 * col, overallSecond: null }
  }
  const groups = [...new Set(req.images.map((i) => i.group))]
  return {
    contract: 1,
    version: '4.117.0',
    secondFace: false,
    zeroPoint: 'default',
    references: { faceFound: 1, faceGiven: 1, faceUsed: 1, bodyFound: 1, bodyGiven: 1, bodyUsed: 1 },
    weights: { face: 0.7, body: 0.3 },
    scale: { face: [0, 1], secondFace: null, body: [0, 1] },
    signature: 'sig',
    notes: ['A note.'],
    images: req.images.map((i) => ({ id: i.id, ...score(i.group), faces: 1, faceNote: '' })),
    groups: groups.map((group) => {
      const pictures = req.images.filter((i) => i.group === group).length
      const s = score(group)
      return { group, pictures, withFace: pictures, ...s, min: s.overall, max: s.overall }
    })
  }
}

interface Fx {
  root: string
  gridsDir: string
  userData: string
  host: FakeHostFactory
  script: Script
  svc: LikenessService
  states: LikenessJobState[]
  jobs: Map<string, GridJob>
  sweep: boolean
  scoring: boolean
  picked: string[] | null
  photos: string[]
  requests: Request[]
}

let fx: Fx

const argAfter = (spec: HostedSpec, name: string): string => spec.target[spec.target.indexOf(name) + 1]

function makeService(over: Partial<LikenessDeps> = {}): LikenessService {
  const svc = new LikenessService({
    userDataDir: fx.userData,
    appData: APPDATA,
    gridsDir: fx.gridsDir,
    appVersion: '1.0.0',
    helpersDir: 'C:\\app\\engine\\win',
    grids: { getJob: async (id) => fx.jobs.get(id) ?? null, isBusy: () => fx.sweep },
    scores: { isBusy: () => fx.scoring },
    pickPhotos: async () => fx.picked,
    ...trainerFs(),
    killMs: 5,
    start: (spec) => {
      const h = fx.host.start(spec)
      const fake = fx.host.last
      setTimeout(() => {
        const command = spec.target[3]
        if (command === 'check') {
          say(fake, { event: 'check', contract: fx.script.contract, version: '4.117.0', models: fx.script.models })
          say(fake, { event: 'done' })
          fake.exit(0)
        } else if (command === 'download') fx.script.download(fake)
        else {
          const req = JSON.parse(readFileSync(argAfter(spec, '--request'), 'utf8')) as Request
          fx.requests.push(req)
          const out = argAfter(spec, '--out')
          if (fx.script.score) return fx.script.score(fake, req, out)
          say(fake, { event: 'progress', step: 'Scoring the pictures', done: 1, total: req.images.length })
          writeFileSync(out, JSON.stringify(resultFor(req)))
          say(fake, { event: 'done' })
          fake.exit(0)
        }
      }, 0)
      return h
    },
    ...over
  })
  svc.on('state', (s: LikenessJobState) => fx.states.push(s))
  return svc
}

async function addGrid(id: string, over: Parameters<typeof makeGrid>[2] = {}): Promise<GridJob> {
  const { job } = await makeGrid(fx.gridsDir, id, over)
  fx.jobs.set(id, job)
  return job
}

type Nodes = Record<string, { class_type: string; inputs: Record<string, unknown> }>

/** A workflow the grid can use; `extra` adds nodes, and `model` is what the sampler reads. */
const workflow = (extra: Nodes = {}, model: [string, number] = ['1', 0]): Nodes => ({
  '1': { class_type: 'UNETLoader', inputs: { unet_name: 'x.safetensors', weight_dtype: 'default' } },
  '4': { class_type: 'CLIPLoader', inputs: { clip_name: 'te.safetensors', type: 'lumina2' } },
  '5': { class_type: 'CLIPTextEncode', inputs: { text: 'a red fox', clip: ['4', 0] } },
  '6': { class_type: 'CLIPTextEncode', inputs: { text: 'blurry', clip: ['4', 0] } },
  '7': { class_type: 'EmptyLatentImage', inputs: { width: 512, height: 512, batch_size: 1 } },
  '8': { class_type: 'KSampler', inputs: { model, positive: ['5', 0], negative: ['6', 0], latent_image: ['7', 0], seed: 42, steps: 20, cfg: 4 } },
  '9': { class_type: 'VAELoader', inputs: { vae_name: 'ae.safetensors' } },
  '10': { class_type: 'VAEDecode', inputs: { samples: ['8', 0], vae: ['9', 0] } },
  '11': { class_type: 'SaveImage', inputs: { images: ['10', 0], filename_prefix: 'out' } },
  ...extra
})
const templateFile = (id: string): string => join(fx.gridsDir, id, 'template.json')

/** A sweep of the strength of one LoRA from 0, two prompts, with `template` as its workflow. */
async function addLoraGrid(id: string, template: unknown = workflow(), over: Parameters<typeof makeGrid>[2] = {}): Promise<GridJob> {
  const job = await addGrid(id, { axis: { kind: 'loraStrength', loraIndex: 0, values: [0, 0.5, 1] }, ...over })
  job.request.recipe.loras = [{ name: 'anna.safetensors', strength: 1, clipStrength: 1 }]
  await writeFile(templateFile(id), typeof template === 'string' ? template : JSON.stringify(template))
  return job
}

const until = async (cond: () => boolean): Promise<void> => {
  for (let i = 0; i < 600; i++) {
    if (cond()) return
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('timed out')
}
const ended = async (): Promise<LikenessJobState> => {
  await until(() => !fx.svc.isActive())
  return fx.svc.jobState()!
}
const run = async (id = 'g1'): Promise<LikenessJobState> => {
  await fx.svc.start(id)
  return ended()
}
const commands = (): string[] => fx.host.runs.map((h) => h.spec.target[3])
const scoreHost = async (): Promise<FakeHosted> => {
  await until(() => commands().includes('score') && fx.requests.length > 0)
  return fx.host.runs[commands().indexOf('score')]
}
const resultFile = (id = 'g1'): string => join(fx.gridsDir, id, LIKENESS_FILE)
const exists = (p: string): Promise<boolean> =>
  stat(p).then(
    () => true,
    () => false
  )

beforeEach(async () => {
  const root = await mkdtemp(join(tmpdir(), 'likeness-'))
  const photos = [join(root, 'photos', 'anna one.jpg'), join(root, 'photos', 'anna two.png')]
  await mkdir(join(root, 'photos'), { recursive: true })
  for (const p of photos) await writeFile(p, 'photo')
  fx = {
    root,
    gridsDir: join(root, 'grids'),
    userData: join(root, 'userData'),
    host: new FakeHostFactory(),
    script: {
      contract: 1,
      models: { face: { present: true, mb: 300 }, secondFace: { present: true, mb: 260 }, body: { present: true, mb: 380 } },
      score: null,
      download: (h) => {
        say(h, { event: 'progress', step: 'Downloading the face model', done: 10, total: 100 })
        say(h, { event: 'done' })
        h.exit(0)
      }
    },
    svc: null as unknown as LikenessService,
    states: [],
    jobs: new Map(),
    sweep: false,
    scoring: false,
    picked: photos,
    photos,
    requests: []
  }
  fx.svc = makeService()
  await addGrid('g1')
  await fx.svc.pickPhotos()
})

afterEach(async () => {
  await fx.svc.dispose()
  await rm(fx.root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 })
})

describe('finding RulZ AI Trainer', () => {
  const look = (over: Parameters<typeof trainerFs>[0] = {}) => findTrainer({ appData: APPDATA, ...trainerFs(over) })

  it('reads installed.json of the launcher, the version and the venv Python', () => {
    expect(look()).toEqual({ ok: true, trainer: { dir: TRAINER, python: join(TRAINER, 'venv', 'Scripts', 'python.exe'), version: '4.117.0' } })
  })

  it('says why it cannot be used', () => {
    expect(look({ installed: null })).toEqual({ ok: false, reason: NOT_INSTALLED })
    expect(look({ installed: 'not json' })).toEqual({ ok: false, reason: NOT_INSTALLED })
    expect(look({ installed: '[]' })).toEqual({ ok: false, reason: NOT_INSTALLED })
    expect(look({ installed: '{"rulz-trainer":{"dir":"C:/gone"}}' })).toEqual({ ok: false, reason: NOT_INSTALLED })
    expect(look({ python: false })).toEqual({ ok: false, reason: VENV_MISSING })
    const old = look({ version: '4.116.9' })
    expect(old.ok).toBe(false)
    expect(!old.ok && old.reason).toContain('version 4.116.9, and scoring likeness needs version 4.117.0')
  })

  it('compares versions by their numbers', () => {
    for (const v of ['4.117.0', '4.117', '4.117.1', '4.200.0', '5.0.0', 'v4.117.0rc1']) expect(versionAtLeast(v, '4.117.0')).toBe(true)
    for (const v of ['4.116.99', '4.9.0', '3.200.0', '', 'abc']) expect(versionAtLeast(v, '4.117.0')).toBe(false)
  })

  it('the card gets the reason, and nothing is started', async () => {
    const svc = makeService(trainerFs({ version: '4.0.0' }))
    const s = await svc.status()
    expect(s.scorer.state).toBe('unavailable')
    await expect(svc.start('g1')).rejects.toThrow(/version 4\.0\.0/)
    expect(() => svc.download()).toThrow(/version 4\.0\.0/)
    expect(fx.host.runs).toHaveLength(0)
  })
})

describe('check', () => {
  it('runs the command through the process host, CPU only, without --watch-stdin', async () => {
    const s = await fx.svc.status()
    expect(s.scorer).toEqual({ state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 })
    const spec = fx.host.runs[0].spec
    expect(spec.target).toEqual([join(TRAINER, 'venv', 'Scripts', 'python.exe'), '-m', 'rulztrainer.scorecli', 'check'])
    expect(spec.cwd).toBe(TRAINER)
    expect(spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(spec.env?.PYTHONUTF8).toBe('1')
  })

  it('tells missing models with their size', async () => {
    fx.script.models = { face: { present: false, mb: 300 }, secondFace: { present: false, mb: 260 }, body: { present: true, mb: 380 } }
    expect((await fx.svc.status()).scorer).toMatchObject({ state: 'needs-models', missingMB: 560, secondFace: false })
    expect((await run()).error).toContain('Download them first')
    expect(commands()).not.toContain('download')
  })

  it('refuses another contract, in the card and before a scoring', async () => {
    fx.script.contract = 2
    expect((await fx.svc.status()).scorer).toEqual({ state: 'unavailable', reason: WRONG_CONTRACT })
    expect(await run()).toMatchObject({ status: 'error', error: WRONG_CONTRACT })
    expect(commands()).not.toContain('score')
  })

  it('says that the command does not start', async () => {
    fx.host.throwOnStart = new Error('spawn failed')
    expect((await fx.svc.status()).scorer).toEqual({ state: 'unavailable', reason: DOES_NOT_START })
    expect(await run()).toMatchObject({ status: 'error', error: NOT_STARTED })
  })
})

describe('a scoring', () => {
  it('sends the images and photos, saves likeness.json and removes the request', async () => {
    expect(await run()).toMatchObject({ kind: 'score', gridId: 'g1', status: 'done', error: null })
    const req = fx.requests[0]
    expect(req).toMatchObject({ contract: 1, maxReferences: 24, secondFace: true, faceReferences: fx.photos, bodyReferences: fx.photos })
    expect(req.images).toHaveLength(6)
    expect(req.images[1]).toEqual({ id: '1', path: join(fx.gridsDir, 'g1', 'c1-r0.png'), group: '1', baseline: false })
    expect(await exists(join(fx.userData, 'likeness', 'run'))).toBe(false)
    expect((await readdir(join(fx.gridsDir, 'g1'))).filter((n) => n.endsWith('.tmp'))).toEqual([])
    const view = await fx.svc.view('g1')
    expect(view).toMatchObject({ outdated: 0, blocked: null, meta: { trainerVersion: '4.117.0', faceUsed: 1, notes: ['A note.'] } })
    expect(view.cells[2]).toEqual({ face: 70, secondFace: null, body: 40, overall: 61, overallSecond: null })
    expect(view.groups.map((g) => [g.key, g.pictures, g.overall])).toEqual([['0', 2, 47], ['1', 2, 54], ['2', 2, 61]])
    expect(fx.states.some((s) => s.step === 'Scoring the pictures' && s.done === 1 && s.total === 6)).toBe(true)
  })

  it('groups by column plus second value and marks a LoRA at 0 as baseline', async () => {
    const axis: GridAxis = { kind: 'loraStrength', loraIndex: 0, values: [0, 1] }
    await addLoraGrid('g2', workflow(), { axis, axisY: { kind: 'multiplier', loraIndex: null, values: [0.5, 1] } })
    await run('g2')
    const req = fx.requests[0]
    expect(req.images.map((i) => `${i.group}${i.baseline ? ' b' : ''}`)).toEqual(['0/0 b', '1/0', '0/1 b', '1/1', '0/0 b', '1/0', '0/1 b', '1/1'])
    const view = await fx.svc.view('g2')
    expect(view.groups.map((g) => [g.col, g.yi, g.baseline])).toEqual([[0, 0, true], [1, 0, false], [0, 1, true], [1, 1, false]])
  })

  const loader = (strength: unknown, inputs: Record<string, unknown> = {}): Nodes => ({
    '2': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['1', 0], lora_name: 'l.safetensors', strength_model: strength, ...inputs } }
  })
  const templates: Array<[string, unknown, boolean]> = [
    ['no LoRA', workflow(), true],
    ['a LoRA', workflow(loader(0.8), ['2', 0]), false],
    ['a LoRA at 0', workflow(loader(0), ['2', 0]), true],
    ['a LoRA at 0 that still works on the text encoder', workflow(loader(0, { strength_clip: 1 }), ['2', 0]), false],
    ['a LoRA with a linked strength', workflow({ ...loader(['3', 0]), '3': { class_type: 'PrimitiveFloat', inputs: { value: 0 } } }, ['2', 0]), false],
    ['a LoRA loader that nothing reads', workflow(loader(1)), true],
    ['a LoRA node that keeps its strengths another way', workflow({ '2': { class_type: 'Power Lora Loader (rgthree)', inputs: { model: ['1', 0], lora_1: { on: true, lora: 'l.safetensors', strength: 1 } } } }, ['2', 0]), false],
    ['a color node, which is no LoRA', workflow({ '2': { class_type: 'ImageColorAdjustment', inputs: { model: ['1', 0], strength: 1 } } }, ['2', 0]), true],
    ['another node that takes a LoRA', workflow({ '2': { class_type: 'Some Patcher', inputs: { model: ['1', 0], lora_name: 'l.safetensors' } } }, ['2', 0]), false],
    ['a file that is not JSON', '{', false],
    ['a workflow that cannot be used', { '1': { class_type: 'UNETLoader', inputs: {} } }, false]
  ]
  it.each(templates)('a template with %s: baseline or not, in the request and in the view', async (_name, template, baseline) => {
    await addLoraGrid('g2', template)
    await run('g2')
    expect(fx.requests[0].images.map((i) => i.baseline)).toEqual([baseline, false, false, baseline, false, false])
    expect((await fx.svc.view('g2')).groups.map((g) => g.baseline)).toEqual([baseline, false, false])
  })

  it('a template that is gone gives no baseline, and the scores keep the one they were made with', async () => {
    await addLoraGrid('g2')
    await run('g2')
    await rm(templateFile('g2'))
    expect((await fx.svc.view('g2')).groups.map((g) => g.baseline)).toEqual([true, false, false])
    await run('g2')
    expect(fx.requests[1].images.some((i) => i.baseline)).toBe(false)
    expect((await fx.svc.view('g2')).groups.some((g) => g.baseline)).toBe(false)
  })

  it('a cancelled sweep and one with most images of a setting gone are ranked by the images they have', async () => {
    const prompts = ['one', 'two', 'three', 'four']
    const rest = [2, 3].flatMap((row) => [0, 1, 2].map((col): [number, number] => [col, row]))
    const cancelled = await addGrid('g3', { prompts, skip: rest })
    cancelled.status = 'cancelled'
    for (const c of cancelled.cells) if (c.status === 'error') Object.assign(c, { status: 'cancelled', error: null })
    await run('g3')
    expect(answerText(cancelled, await fx.svc.view('g3'))).toMatchObject({ line: 'Best: Ratio 0.8, by 7.0 points on the same prompts or seeds', left: null })

    const job = await addGrid('g4', { prompts })
    for (const row of [1, 2, 3]) await rm(join(fx.gridsDir, 'g4', `c0-r${row}.png`))
    await run('g4')
    expect(answerText(job, await fx.svc.view('g4'))).toMatchObject({ line: 'No clear winner between Ratio 0.8 and Ratio 0.2', left: null })
  })

  it('sends only finished images that are there', async () => {
    await addGrid('g3', { skip: [[0, 0]] })
    await rm(join(fx.gridsDir, 'g3', 'c1-r0.png'))
    await run('g3')
    expect(fx.requests[0].images.map((i) => i.id)).toEqual(['2', '3', '4', '5'])
  })

  it('an image made again or added later does not get an old score', async () => {
    await run()
    const file = join(fx.gridsDir, 'g1', 'c1-r0.png')
    const old = await stat(file)
    await writeFile(file, 'another image, longer')
    let view = await fx.svc.view('g1')
    expect(view.cells[1]).toBeNull()
    expect(view.outdated).toBe(1)
    expect(view.groups.map((g) => g.key)).toEqual(['0', '2'])
    // the same size, another time
    const same = join(fx.gridsDir, 'g1', 'c2-r0.png')
    await utimes(same, old.atime, new Date(old.mtimeMs - 100_000))
    view = await fx.svc.view('g1')
    expect(view.cells[2]).toBeNull()
    expect(view.outdated).toBe(2)
    // an image that was added: no score for it, and no score for its group
    const job = fx.jobs.get('g1')!
    await writeFile(join(fx.gridsDir, 'g1', 'c0-r2.png'), 'new')
    job.cells.push({ col: 0, row: 2, status: 'done', file: 'c0-r2.png', error: null, seconds: 1 })
    view = await fx.svc.view('g1')
    expect(view.cells[6]).toBeNull()
    expect(view.outdated).toBe(3)
    expect(view.groups.map((g) => g.key)).toEqual([])
  })

  it('a group with an image gone is not shown, so nothing is called the best without it', async () => {
    await run()
    await rm(join(fx.gridsDir, 'g1', 'c1-r0.png'))
    const view = await fx.svc.view('g1')
    expect(view.groups.map((g) => g.key)).toEqual(['0', '2'])
    expect(view.outdated).toBeGreaterThan(0)
  })

  it('a group with all its images gone leaves no runner-up to be called the best', async () => {
    await run()
    const job = fx.jobs.get('g1')!
    expect(answerText(job, await fx.svc.view('g1')).line).toContain('Best: ')
    await rm(join(fx.gridsDir, 'g1', 'c2-r0.png'))
    await rm(join(fx.gridsDir, 'g1', 'c2-r1.png'))
    const view = await fx.svc.view('g1')
    expect(view.groups.map((g) => g.key)).toEqual(['0', '1'])
    expect(view.outdated).toBeGreaterThan(0)
    expect(answerText(job, view).line).toBe(OUTDATED_ANSWER)
    // every image that is left has its score
    expect(OUTDATED_ANSWER).toBe('No clear winner yet: some settings have no current score. Score again.')
  })

  it('says when the scores were made with other photos', async () => {
    await run()
    const saved = JSON.parse(await readFile(resultFile(), 'utf8')) as { photos?: Array<{ name: string; size: number }> }
    // names, never folders
    expect(saved.photos!.map((p) => p.name)).toEqual(['anna one.jpg', 'anna two.png'])
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()

    fx.picked = [fx.photos[1]]
    await fx.svc.pickPhotos()
    expect((await fx.svc.view('g1')).otherPhotos).toEqual(['anna one.jpg', 'anna two.png'])
    fx.picked = [fx.photos[1], fx.photos[0]]
    await fx.svc.pickPhotos()
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()
    // the same name with another content
    await writeFile(fx.photos[0], 'another photo')
    expect((await fx.svc.view('g1')).otherPhotos).toHaveLength(2)
    await run()
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()

    // a chosen photo that is not there now is still the choice that was made, whatever is left of it
    await rm(fx.photos[0])
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()
    await rm(fx.photos[1])
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()
    // but other photos are other photos, also when one of them is gone
    const bob = [join(fx.root, 'photos', 'bob one.jpg'), join(fx.root, 'photos', 'bob two.jpg')]
    for (const p of bob) await writeFile(p, 'bob')
    fx.picked = bob
    await fx.svc.pickPhotos()
    await rm(bob[0])
    expect((await fx.svc.view('g1')).otherPhotos).toEqual(['anna two.png', 'anna one.jpg'])
    // none is there: nothing to score again with
    await rm(bob[1])
    expect((await fx.svc.view('g1')).otherPhotos).toBeNull()

    // a file that does not say which photos is read without a complaint
    delete saved.photos
    await writeFile(resultFile(), JSON.stringify(saved))
    expect(await fx.svc.view('g1')).toMatchObject({ otherPhotos: null, blocked: null, meta: { faceUsed: 1 } })
  })

  it('removes the request a crash left, with its photo paths, when the service starts', async () => {
    const dir = join(fx.userData, 'likeness', 'run')
    await mkdir(dir, { recursive: true })
    await writeFile(join(dir, 'request.json'), JSON.stringify({ faceReferences: fx.photos }))
    makeService()
    expect(await exists(dir)).toBe(false)
    expect(await exists(join(fx.userData, 'likeness', 'photos.json'))).toBe(true)
  })

  it('refuses a grid it cannot score', async () => {
    await expect(fx.svc.start('nope')).rejects.toThrow('That grid is not known.')
    await expect(fx.svc.start(5)).rejects.toThrow('That grid is not known.')
    fx.jobs.get('g1')!.status = 'running'
    await expect(fx.svc.start('g1')).rejects.toThrow('still running')
    fx.jobs.get('g1')!.status = 'done'
    for (const p of fx.photos) await rm(p)
    await expect(fx.svc.start('g1')).rejects.toThrow('None of the chosen photos is there anymore')
    expect(fx.svc.isActive()).toBe(false)
    expect(fx.host.runs).toHaveLength(0)
  })

  it.each(['bad-request', 'missing-models', 'no-references', 'download', 'failed'])('shows the sentence of an error event (%s)', async (code) => {
    fx.script.score = (h) => {
      say(h, { event: 'error', code, message: `The sentence for ${code}.` })
      h.exit(2)
    }
    expect(await run()).toMatchObject({ status: 'error', error: `The sentence for ${code}.` })
    expect(await exists(resultFile())).toBe(false)
  })

  it('takes only its own lines and ignores what is not an event', async () => {
    fx.script.score = (h, req, out) => {
      h.say('loading torch\n')
      h.say(`{"event":"error","message":"no prefix"}\n`)
      h.say(`${LINE_PREFIX}not json\n${LINE_PREFIX}[1]\n${LINE_PREFIX}{"event":5}\n${LINE_PREFIX}null\n`)
      h.say(`${LINE_PREFIX}{"event":"progress","step":"Half`)
      h.say(` a line","done":"x","total":0}\n${LINE_PREFIX}{"event":"something new"}\n`)
      h.err('a warning on stderr\n')
      writeFileSync(out, JSON.stringify(resultFor(req)))
      h.exit(0)
    }
    expect(await run()).toMatchObject({ status: 'done' })
    expect(fx.states.some((s) => s.step === 'Half a line' && s.total === null)).toBe(true)
  })

  it('a program that ends without a result, or out of memory, is said plainly', async () => {
    fx.script.score = (h) => h.exit(1)
    expect((await run()).error).toBe(NO_RESULT)
    fx.script.score = (h) => h.exit(3221225495)
    expect((await run()).error).toBe(OUT_OF_MEMORY)
  })

  const broken: Array<[string, (r: ReturnType<typeof resultFor>) => unknown]> = [
    ['not an object', () => [1]],
    ['another contract', (r) => ({ ...r, contract: 2 })],
    ['a missing image', (r) => ({ ...r, images: (r.images as unknown[]).slice(1) })],
    ['an image twice', (r) => ({ ...r, images: (r.images as unknown[]).map(() => (r.images as unknown[])[0]) })],
    ['an unknown image', (r) => ({ ...r, images: (r.images as object[]).map((i, n) => (n ? i : { ...i, id: '99' })) })],
    ['a score out of range', (r) => ({ ...r, images: (r.images as object[]).map((i) => ({ ...i, face: 101 })) })],
    ['a score as text', (r) => ({ ...r, images: (r.images as object[]).map((i) => ({ ...i, body: '40' })) })],
    ['an overall without a face', (r) => ({ ...r, images: (r.images as object[]).map((i) => ({ ...i, face: null })) })],
    ['a second face without its model', (r) => ({ ...r, images: (r.images as object[]).map((i) => ({ ...i, secondFace: 5 })) })],
    ['a missing group', (r) => ({ ...r, groups: (r.groups as unknown[]).slice(1) })],
    ['a wrong count', (r) => ({ ...r, groups: (r.groups as object[]).map((g) => ({ ...g, pictures: 9 })) })],
    ['no references', (r) => ({ ...r, references: null })],
    ['no signature', (r) => ({ ...r, signature: '' })]
  ]
  it.each(broken)('refuses a result with %s', async (_name, change) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    fx.script.score = (h, req, out) => {
      writeFileSync(out, JSON.stringify(change(resultFor(req))))
      h.exit(0)
    }
    expect(await run()).toMatchObject({ status: 'error', error: BAD_RESULT })
    expect(await exists(resultFile())).toBe(false)
    warn.mockRestore()
  })

  it('refuses a result that is missing or not JSON', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    fx.script.score = (h) => h.exit(0)
    expect((await run()).error).toBe(BAD_RESULT)
    fx.script.score = (h, _req, out) => {
      writeFileSync(out, '{"contract":')
      h.exit(0)
    }
    expect((await run()).error).toBe(BAD_RESULT)
    warn.mockRestore()
  })

  it('logs nothing about the photos', async () => {
    const spies = (['log', 'warn', 'error', 'info'] as const).map((n) => vi.spyOn(console, n).mockImplementation(() => undefined))
    fx.script.score = (h) => {
      h.err(`could not open ${fx.photos[0]}\n`)
      h.exit(1)
    }
    await run()
    // a result that is only a photo's name: the message of JSON.parse would quote it
    fx.script.score = (h, _req, out) => {
      writeFileSync(out, 'anna one.jpg')
      h.exit(0)
    }
    expect((await run()).error).toBe(BAD_RESULT)
    expect(spies[1]).toHaveBeenCalled()
    for (const s of spies) {
      expect(JSON.stringify(s.mock.calls)).not.toContain('anna')
      s.mockRestore()
    }
  })
})

describe('stopping', () => {
  const hang = (): void => {
    fx.script.score = () => undefined
  }

  it('cancel stops the program through the host, keeps the old scores and removes the request', async () => {
    await run()
    const before = await readFile(resultFile(), 'utf8')
    fx.requests = []
    fx.host = new FakeHostFactory()
    hang()
    await fx.svc.start('g1')
    const h = await scoreHost()
    const state = await fx.svc.cancel()
    expect(state).toMatchObject({ status: 'cancelled', error: null })
    expect(h.stops).toHaveLength(1)
    expect(h.hasExited()).toBe(true)
    expect(await readFile(resultFile(), 'utf8')).toBe(before)
    expect(await exists(join(fx.userData, 'likeness', 'run'))).toBe(false)
  })

  it('cancel before anything was started starts nothing', async () => {
    await fx.svc.start('g1')
    await fx.svc.cancel()
    expect((await ended()).status).toBe('cancelled')
    expect(commands()).not.toContain('score')
    expect(fx.host.runs.every((h) => h.hasExited())).toBe(true)
  })

  it('a process that does not end is said', async () => {
    hang()
    fx.host.onStop = () => ({ exited: false, step: 'taskkill' })
    await fx.svc.start('g1')
    await scoreHost()
    expect(await fx.svc.cancel()).toMatchObject({ status: 'error', error: LOST })
    expect(fx.host.last.stdinClosed).toBe(1)
  })

  it('quit stops a scoring and leaves nothing running', async () => {
    hang()
    await fx.svc.start('g1')
    const h = await scoreHost()
    await fx.svc.dispose()
    expect(h.hasExited()).toBe(true)
    expect(fx.svc.isActive()).toBe(false)
    await expect(fx.svc.start('g1')).rejects.toThrow('closing')
    expect((await fx.svc.status()).scorer.state).toBe('unavailable')
  })

  it('quit stops a check and a download on their way', async () => {
    fx.script.download = () => undefined
    fx.svc.download()
    const svc = fx.svc
    const checking = svc.status()
    await until(() => fx.host.runs.length === 2)
    await svc.dispose()
    expect(fx.host.runs.every((h) => h.hasExited())).toBe(true)
    await checking
  })

  it('a program that says nothing is stopped after the idle time', async () => {
    fx.svc = makeService({ idleMs: 50 })
    hang()
    expect((await run()).error).toContain('did not answer')
    expect(fx.host.runs[commands().indexOf('score')].hasExited()).toBe(true)
  })

  it('a program stuck at the same step is stopped, although it goes on talking', async () => {
    fx.svc = makeService({ idleMs: 60_000, stallMs: 500 })
    let timer: ReturnType<typeof setInterval> | undefined
    fx.script.score = (h) => {
      timer = setInterval(() => say(h, { event: 'progress', step: 'Loading' }), 20)
    }
    const state = await run()
    clearInterval(timer)
    expect(state.error).toContain('stuck at the same step')
  })
})

describe('download', () => {
  it('runs only when asked, and reports its steps', async () => {
    expect(fx.svc.download()).toMatchObject({ kind: 'download', gridId: null, status: 'running' })
    expect(fx.svc.isBusy()).toBe(false)
    expect(fx.svc.isActive()).toBe(true)
    await expect(fx.svc.start('g1')).rejects.toThrow('being downloaded')
    expect(() => fx.svc.download()).toThrow('being downloaded')
    expect((await ended()).status).toBe('done')
    expect(commands()).toEqual(['download'])
    expect(fx.states.some((s) => s.step === 'Downloading the face model' && s.total === 100)).toBe(true)
  })

  it('shows a failed download and can be cancelled', async () => {
    fx.script.download = (h) => {
      say(h, { event: 'error', code: 'download', message: 'A model could not be downloaded.' })
      h.exit(2)
    }
    fx.svc.download()
    expect((await ended()).error).toBe('A model could not be downloaded.')
    fx.script.download = () => undefined
    fx.svc.download()
    await until(() => fx.host.runs.length === 2)
    expect((await fx.svc.cancel())!.status).toBe('cancelled')
  })
})

describe('busy rules', () => {
  const hanging = async (): Promise<void> => {
    fx.script.score = () => undefined
    await fx.svc.start('g1')
  }
  const client = (): GridClient => ({}) as GridClient

  it('not while a sweep runs or SSIM and LPIPS scores are made', async () => {
    fx.sweep = true
    await expect(fx.svc.start('g1')).rejects.toThrow('A sweep is running')
    fx.sweep = false
    fx.scoring = true
    await expect(fx.svc.start('g1')).rejects.toThrow('SSIM and LPIPS')
    expect(fx.svc.isBusy()).toBe(false)
  })

  it('one run at a time, busy from the first moment, and the queue waits', async () => {
    fx.script.score = () => undefined
    const starting = fx.svc.start('g1')
    expect(fx.svc.isBusy()).toBe(true)
    await expect(fx.svc.start('g1')).rejects.toThrow('being scored')
    expect(() => fx.svc.download()).toThrow('being scored')
    await starting
    expect(fx.svc.busyMessage()).toContain('being scored')
    const idle = { isBusy: () => false }
    const rest = { merge: idle, lora: { ...idle, isTableRunning: () => false }, extract: { isBusy: false }, combine: { isBusy: false }, diff: { isBusy: false }, quant: idle, grids: idle, scores: idle }
    expect(heavyBusyWhat({ ...rest, likeness: fx.svc })).toBe('the likeness scores')
  })

  it('that grid is not deleted while it is scored; deleting it takes likeness.json with it', async () => {
    const grids = new GridService({
      client,
      getConnection: async () => ({ url: null }) as never,
      appVersion: '1.0.0',
      gridsDir: fx.gridsDir,
      pickFile: async () => null,
      pickSavePath: async () => null,
      trashItem: (p) => rm(p, { recursive: true }),
      openPath: async () => undefined,
      externalBusy: () => fx.svc.busyMessage(),
      deleteBlocked: (id) => fx.svc.deleteMessage(id)
    })
    await run()
    expect(await exists(resultFile())).toBe(true)
    await hanging()
    await expect(grids.delete('g1')).rejects.toThrow('likeness of this grid')
    await expect(grids.start({} as never)).rejects.toThrow('likeness of a grid')
    await fx.svc.cancel()
    await grids.delete('g1')
    expect(await exists(resultFile())).toBe(false)
  })

  it('SSIM and LPIPS scoring is refused while it runs', async () => {
    const scores = new ScoreService({
      settings: () => DEFAULT_SETTINGS.ownServer,
      appVersion: '1.0.0',
      gridsDir: fx.gridsDir,
      grids: {} as ScoreGrids,
      client,
      getConnection: async () => ({}) as never,
      engineDir: () => '',
      helpersDir: '',
      lpipsDir: '',
      blocked: () => fx.svc.busyMessage()
    })
    await hanging()
    await expect(scores.start('g1', { kind: 'column', col: 0 }, false)).rejects.toThrow('likeness of a grid')
    expect(scores.isBusy()).toBe(false)
  })

  it('index.ts wires it in: busy rules, queue, keeping awake and quit', () => {
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index).toContain('externalBusy: () => scores.renderingMessage() ?? likeness.busyMessage()')
    expect(index).toContain('deleteBlocked: (id) => scores.deleteMessage(id) ?? likeness.deleteMessage(id)')
    expect(index).toContain('blocked: () => likeness.busyMessage()')
    expect(index).toContain('grids, scores, likeness })')
    expect(index).toContain("awake.set('likeness', likeness.isActive())")
    expect(index).toContain('likeness.dispose()]')
  })
})

describe('the saved scores', () => {
  it('a damaged file reads as not scored and is replaced', async () => {
    for (const text of ['', '{', '[]', '{"version":"1"}', '{"version":1,"images":{}}', '{"version":0,"images":[],"groups":[]}']) {
      await writeFile(resultFile(), text)
      expect((await fx.svc.view('g1')).meta, text).toBeNull()
    }
    expect((await run()).status).toBe('done')
    expect((await fx.svc.view('g1')).meta).not.toBeNull()
  })

  it('a wrong image or group is dropped, the rest is kept', async () => {
    await run()
    const file = JSON.parse(await readFile(resultFile(), 'utf8')) as { images: Array<Record<string, unknown>>; groups: Array<Record<string, unknown>> }
    file.images[0].face = 400
    file.groups[1].files = [5]
    await writeFile(resultFile(), `﻿${JSON.stringify(file)}`)
    const view = await fx.svc.view('g1')
    expect(view.cells[0]).toBeNull()
    expect(view.outdated).toBe(1)
    expect(view.groups.map((g) => g.key)).toEqual(['2'])
    delete file.groups[2].baseline
    await writeFile(resultFile(), JSON.stringify(file))
    expect((await fx.svc.view('g1')).groups).toEqual([])
    expect(parseLikeness('null')).toEqual({ file: null, newer: false })
  })

  it('a newer file is never overwritten', async () => {
    const text = '{"version":2,"something":"new"}'
    await writeFile(resultFile(), text)
    expect((await fx.svc.view('g1')).blocked).toBe(NEWER_TEXT)
    await expect(fx.svc.start('g1')).rejects.toThrow(NEWER_TEXT)
    expect(await readFile(resultFile(), 'utf8')).toBe(text)
  })
})

describe('the reference photos', () => {
  const list = (): string => join(fx.userData, 'likeness', 'photos.json')

  it('are remembered, and missing ones are named', async () => {
    await rm(fx.photos[0])
    const again = await makeService().status()
    expect(again.photos).toEqual([
      { path: fx.photos[0], name: 'anna one.jpg', missing: true },
      { path: fx.photos[1], name: 'anna two.png', missing: false }
    ])
    await run()
    expect(fx.requests[0].faceReferences).toEqual([fx.photos[1]])
  })

  it('a cancelled dialog keeps the last list', async () => {
    fx.picked = null
    expect(await fx.svc.pickPhotos()).toHaveLength(2)
    fx.picked = [join(fx.root, 'notes.txt')]
    await expect(fx.svc.pickPhotos()).rejects.toThrow('image files')
    expect(await new PhotoList(join(fx.userData, 'likeness')).get()).toEqual(fx.photos)
  })

  it('a saved list is checked when it is read', async () => {
    const read = async (text: string): Promise<string[]> => {
      await writeFile(list(), text)
      return new PhotoList(join(fx.userData, 'likeness')).get()
    }
    expect(await read('{')).toEqual([])
    expect(await read('null')).toEqual([])
    expect(await read('{"version":1,"photos":"a.png"}')).toEqual([])
    expect(await read(JSON.stringify({ version: 1, photos: [5, 'relative.png', `${fx.photos[0]}\0.png`, join(fx.root, 'x.exe'), fx.photos[1], fx.photos[1]] }))).toEqual([fx.photos[1]])
  })

  it('a newer list is left as it is', async () => {
    const text = '{"version":2,"photos":[]}'
    await writeFile(list(), text)
    const photos = new PhotoList(join(fx.userData, 'likeness'))
    expect(await photos.get()).toEqual([])
    await photos.set(fx.photos)
    expect(await photos.get()).toEqual(fx.photos)
    expect(await readFile(list(), 'utf8')).toBe(text)
  })
})
