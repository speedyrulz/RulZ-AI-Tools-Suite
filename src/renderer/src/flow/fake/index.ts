// A stand-in for `window.flow` with made-up runs for every screen, so the window can be built, looked at and tested in a plain
// browser, with no launcher behind it. main.tsx installs it only when `window.flow` is missing. Names, pictures, prices and
// scores are made up. It answers requests with the real rules (`answerRequest`), so the buttons it takes are the ones the
// runner would take.
import { approveRent } from '@shared/flow/approval'
import { answerRequest, newState, nextStep, readWorkflow, shownStatus, type FlowRequest, type RunState, type Workflow } from '@shared/flow/run'
import type {
  Draft, Facts, FlowApi, FlowSettings, FolderPick, GpuFact, ItemView, LogLine, Options, Overview, Result, RunId, RunRow, RunView, StepReport, StepResult, StepStateV
} from '@shared/flow/window'
import { currentStep } from '../model'
import { buildWorkflow, defaultAnswers, type Answers } from '../workflow'
import { art } from './art'
import { captionRun, carryOut, fakeMachine, fakeMoney, earlier, finishedOn, liveRun, oddRuns, restingRuns, twiceRuns, type LivePhase } from './rented'

const DAY = 86_400_000
const GPU: GpuFact = { uuid: 'GPU-0a1b2c3d-0001-0002-0003-000000000001', index: 0, name: 'Made-up RTX 4090', totalMb: 24_576, freeMb: 12_900 }
const GPU2: GpuFact = { uuid: 'GPU-0a1b2c3d-0001-0002-0003-000000000002', index: 1, name: 'Made-up RTX 3090', totalMb: 24_576, freeMb: 23_400 }

const PROMPTS = ['A portrait, soft light', 'On a beach', 'In a city street', 'Sitting at a table', 'Full body, standing']

const saved = (name: string, value: unknown): { name: string; value: unknown } => ({ name, value })

const OPTIONS: Record<string, Options> = {
  caption: {
    prompt: [saved('Character, short', { user: 'Describe the person in one sentence. Start with {trigger}.' }), saved('Style, long', { user: 'Describe the picture in detail.' })],
    model: [saved('Made-up 9B, Q8 (16 GB card, about 31 GB disk)', 'made-up-9b'), saved('Made-up 27B, Q4 (24 GB card, about 38 GB disk)', 'made-up-27b'), saved('Made-up 122B, Q4 (96 GB card, about 107 GB disk)', 'made-up-122b')]
  },
  train: { config: [saved('Character, 2,000 steps', { steps: 2000 }), saved('Character, 3,000 steps', { steps: 3000 }), saved('Style, 1,500 steps', { steps: 1500 })] },
  'lora-test': { prompts: [saved('Character set, 5 prompts', { prompts: PROMPTS.map((text) => ({ text, kind: 'scene' })), seeds: [1, 2] }), saved('Quick check, 2 prompts', { prompts: PROMPTS.slice(0, 2).map((text) => ({ text, kind: 'scene' })), seeds: [1] })] }
}

/** What the training of the failed run printed, already as main would clean it. */
const TRAIN_LOG = [
  'Loading the model from %USERPROFILE%\\models\\sd_xl_base_1.0.safetensors (6.46 GB)',
  '240 pictures, 240 captions, resolution 1024',
  'Caching latents: 100%|██████████| 240/240 [01:48<00:00,  2.21it/s]',
  'Training to 2000 steps, saving every 500',
  ...Array.from({ length: 24 }, (_, i) => `step ${(i + 1) * 50}/2000  loss ${(0.19 - i * 0.003).toFixed(4)}  1.42 it/s`),
  'Saved D:\\workflows\\kai_v1\\steps\\train\\kai_v1-000500.safetensors',
  'Traceback (most recent call last):',
  '  File "%USERPROFILE%\\RulZ\\trainer\\train.py", line 412, in train',
  '    loss.backward()',
  '  File "%USERPROFILE%\\RulZ\\trainer\\venv\\Lib\\site-packages\\torch\\_tensor.py", line 581, in backward',
  '    torch.autograd.backward(self, gradient, retain_graph, create_graph, inputs=inputs)',
  'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB. GPU 0 has a total capacity of 23.99 GiB of which 212.00 MiB is free.'
]

interface Fake {
  view: RunView
  items: Record<string, ItemView[]>
  started: number | null
  /** What was approved to be spent, for a run with a step on vast.ai. */
  limit: number
}

const pid = (n: number): RunId => `a1b2c3d4e5f6${String(n).padStart(4, '0')}`
const ids = (prefix: string, n: number): string[] => Array.from({ length: n }, (_, i) => `${prefix}${String(i + 1).padStart(3, '0')}`)

function pictures(prefix: string, n: number, from = 0): ItemView[] {
  return ids(prefix, n).map((id, i) => {
    const url = art(from + i + 1, (from + i) % 11 === 3)
    return { id, state: 'done', reason: null, from: null, caption: null, captionCut: false, problems: [], thumb: url, more: { match: ((from + i) % 11 === 3 ? 0.52 : 0.7 + ((i * 7) % 28) / 100) } }
  })
}

const CAPTIONS = [
  'mira_v1, a woman with short blue hair standing in front of a',
  'A woman in a green coat looks to the left, soft daylight, plain wall.',
  'mira_v1, a woman sitting at a table, a woman sitting at a table',
  'Here is a caption for your image: mira_v1 smiling, pink jacket.',
  'mira_v1, a woman in a red scarf, grey sky behind her.',
  'mira_v1, close portrait, short dark hair, warm light.'
]
const PROBLEMS: Record<number, string> = { 0: 'Cut off', 1: 'Trigger word missing', 2: 'Repeats itself', 3: 'Extra words' }

function captioned(prefix: string, n: number, flagged: number): ItemView[] {
  return pictures(prefix, n).map((p, i) => ({
    ...p, caption: CAPTIONS[i % CAPTIONS.length], problems: i < flagged ? [PROBLEMS[i % 4]] : [], more: {}
  }))
}

const blank = (w: Workflow): RunState => newState(w)

function begin(s: RunState, id: string, at: number, end?: number): void {
  const st = s.steps[id]
  st.attempt = 1
  st.out = `steps/${id}`
  st.startedAt = at
  if (end !== undefined) {
    st.endedAt = end
    st.state = 'done'
  } else st.state = 'running'
}

const result = (done: number, leftOut = 0, summary: Record<string, unknown> = {}): StepResult => ({ done, leftOut, summary })

function line(at: number, text: string, step: string | null = null, level: LogLine['level'] = 'info'): LogLine {
  return { at, level, text, step }
}

function answers(name: string, trigger: string, both = true, trainOn: Answers['trainOn'] = 'this-pc', captionOn: Answers['captionOn'] = 'this-pc'): Answers {
  return {
    ...defaultAnswers(), trainOn, captionOn, captionModel: OPTIONS.caption.model[0], name, trigger, website: 'https://example.com/gallery', keep: 'clear photos of the person, alone', gpu: GPU.uuid,
    lookAfterCollect: both, lookAfterCaption: both, prompt: OPTIONS.caption.prompt[0], config: OPTIONS.train.config[0], prompts: OPTIONS['lora-test'].prompts[0]
  }
}

function testItems(scored: boolean): ItemView[] {
  const saves = ['step-000500', 'step-001000', 'step-001500', 'step-002000']
  const strengths = [0, 0.6, 0.8, 1.0]
  const out: ItemView[] = []
  saves.forEach((save, si) => {
    strengths.forEach((strength) => {
      PROMPTS.forEach((prompt, pi) => {
        const url = art(strength === 0 ? pi + 2 : pi + 20 + si * 3)
        const more: Record<string, unknown> = { save, strength, prompt: { text: prompt, kind: 'scene' } }
        if (scored && strength > 0) {
          const q = 40 + si * 11 + strength * 12 - Math.abs(strength - 0.8) * 20 + (pi % 2)
          more.face = Math.round((q + 4) * 10) / 10
          more.body = Math.round((q - 5) * 10) / 10
          more.combined = Math.round((0.7 * (q + 4) + 0.3 * (q - 5)) * 10) / 10
        }
        out.push({ id: `${save}-${strength}-${pi}`, state: 'done', reason: null, from: null, caption: null, captionCut: false, problems: [], thumb: url, more })
      })
    })
  })
  return out
}

function world(now: number, phase: LivePhase, odd: boolean, captions: boolean): Record<RunId, Fake> {
  const runs: Record<RunId, Fake> = {}
  const gpus = { [GPU.uuid]: GPU }
  const make = (n: number, w: Workflow, s: RunState, o: { alive?: boolean; results?: Record<string, StepResult | null>; log?: LogLine[]; items?: Record<string, ItemView[]>; limit?: number; lost?: true }): Fake => {
    const id = pid(n)
    const results: Record<string, StepResult | null> = Object.fromEntries(w.steps.map((x) => [x.id, null]))
    Object.assign(results, o.results ?? {})
    const alive = o.alive ?? false
    const starts = Object.values(s.steps).map((x) => x.startedAt).filter((x): x is number => x !== null)
    const view: RunView = { id, name: w.name, label: `D:\\workflows\\${w.name}`, workflow: w, state: s as RunView['state'], shown: shownStatus(s, alive), alive, log: o.log ?? [], results, gpus, ...(o.lost ? { lost: true as const } : {}) }
    return (runs[id] = { view, items: o.items ?? {}, limit: o.limit ?? 8, started: starts.length ? Math.min(...starts) : null })
  }

  // 1. working: captioning, or something with its rented machine
  if (captions && phase !== 'held') {
    const { n, w, s, ...o } = captionRun(phase, buildWorkflow(answers('mira_v1', 'mira_v1', true, 'vast', 'vast')), now)
    make(n, w, s, o)
  } else if (phase !== 'before') {
    const { n, w, s, ...o } = liveRun(phase, buildWorkflow(answers('mira_v1', 'mira_v1', true, 'vast')), now)
    if (odd) s.rentals = [earlier(12, now), ...(s.rentals ?? [])]
    make(n, w, s, o)
  } else {
    const w = buildWorkflow(answers('mira_v1', 'mira_v1', true, 'vast'))
    const s = blank(w)
    const t = now - 72 * 60_000
    begin(s, 'collect', t, t + 38 * 60_000)
    begin(s, 'look-pictures', t + 38 * 60_000, t + 47 * 60_000)
    s.corrections.collect = { leaveOut: ids('p', 38), captions: {} }
    begin(s, 'prepare', t + 47 * 60_000, t + 62 * 60_000)
    begin(s, 'caption', t + 63 * 60_000)
    s.steps.caption.progress = { text: 'Captioning 132 of 240', done: 132, total: 240, secondsLeft: 360 }
    s.status = 'working'
    s.step = 'caption'
    make(1, w, s, {
      alive: true, results: { collect: result(286), prepare: result(240, 8) },
      log: [line(now - 2 * 60_000, '3 captions had a problem and were written again.', 'caption'), line(now - 10 * 60_000, 'Captioning started on GPU 0.', 'caption'), line(now - 12 * 60_000, 'GPU 0 was in use by another program (9.2 GB). Waited 2 min.', 'caption', 'warning'), line(now - 25 * 60_000, 'You kept 248 of 286 pictures.', 'look-pictures')]
    })
  }
  // 2. waiting at the picture review
  {
    const w = buildWorkflow(answers('harbor_style', 'harbor_style'))
    const s = blank(w)
    const t = now - DAY - 3 * 3_600_000
    begin(s, 'collect', t, t + 40 * 60_000)
    begin(s, 'look-pictures', t + 41 * 60_000)
    s.steps['look-pictures'].state = 'waiting-for-you'
    s.status = 'waiting-for-you'
    s.step = 'look-pictures'
    make(2, w, s, { results: { collect: result(60) }, items: { collect: pictures('p', 60) }, log: [line(t + 41 * 60_000, 'Collecting is done. Waiting for you to look at the pictures.', 'look-pictures')] })
  }
  // 3. waiting at the caption review
  {
    const w = buildWorkflow(answers('juno_v1', 'juno_v1'))
    const s = blank(w)
    const t = now - 5 * 3_600_000
    begin(s, 'collect', t, t + 30 * 60_000)
    begin(s, 'look-pictures', t + 30 * 60_000, t + 36 * 60_000)
    begin(s, 'prepare', t + 36 * 60_000, t + 50 * 60_000)
    begin(s, 'caption', t + 50 * 60_000, t + 70 * 60_000)
    begin(s, 'look-captions', t + 70 * 60_000)
    s.steps['look-captions'].state = 'waiting-for-you'
    s.status = 'waiting-for-you'
    s.step = 'look-captions'
    make(3, w, s, { results: { collect: result(120), prepare: result(24, 3), caption: result(24) }, items: { caption: captioned('c', 24, 4) }, log: [line(t + 70 * 60_000, 'Captioning is done. 4 captions have a problem.', 'look-captions', 'warning')] })
  }
  // 4. finished, scored; vast.ai did not answer after its machine was deleted
  {
    const w = buildWorkflow(answers('tomas_v2', 'tomas_v2', true, 'vast'))
    const s = blank(w)
    const t = now - 3 * DAY
    let at = t
    for (const x of w.steps) {
      const minutes = x.id === 'train' ? 270 : 25
      begin(s, x.id, at, at + minutes * 60_000)
      at += (minutes + 1) * 60_000
    }
    s.status = 'done'
    s.step = 'test'
    finishedOn(s, 5, false)
    make(4, w, s, {
      results: { collect: result(260), prepare: result(230, 30), caption: result(230), check: result(212, 18, { verdict: 'ok', reasons: [] }), train: result(4), test: result(80, 0, { best: { save: 'step-001500', strength: 0.8, score: 78.4 } }) },
      items: { test: testItems(true) }, log: [line(at, 'The test is done. The best save is step 1,500 at strength 0.8.', 'test')]
    })
  }
  // 5. finished, no reference photos
  {
    const a = answers('tomas_v1', 'tomas_v1', false, 'vast')
    const w = buildWorkflow(a)
    const s = blank(w)
    let at = now - 4 * DAY
    for (const x of w.steps) {
      begin(s, x.id, at, at + 20 * 60_000)
      at += 21 * 60_000
    }
    s.status = 'done'
    s.step = 'test'
    finishedOn(s, 6, true)
    make(5, w, s, {
      results: { collect: result(180), prepare: result(170, 10), caption: result(170), check: result(170), train: result(3), test: result(60, 0, { best: null }) },
      items: { test: testItems(false) }, log: [line(at, 'No reference photos were given, so the pictures are not scored and there is no best save.', 'test')]
    })
  }
  // 6. interrupted
  {
    const w = buildWorkflow(answers('river_set', 'river_set'))
    const s = blank(w)
    const t = now - 6 * 3_600_000
    begin(s, 'collect', t, t + 30 * 60_000)
    begin(s, 'look-pictures', t + 30 * 60_000, t + 33 * 60_000)
    begin(s, 'prepare', t + 33 * 60_000)
    s.steps.prepare.progress = { text: 'Preparing 40 of 100', done: 40, total: 100 }
    s.status = 'working'
    s.step = 'prepare'
    make(6, w, s, { results: { collect: result(110) }, log: [line(t + 34 * 60_000, 'Preparing started.', 'prepare')] })
  }
  // 7. failed after a close that did not end everything
  {
    const w = buildWorkflow(answers('kai_v1', 'kai_v1'))
    const s = blank(w)
    const t = now - 3 * 3_600_000
    for (const [i, x] of w.steps.slice(0, 6).entries()) begin(s, x.id, t + i * 20 * 60_000, t + i * 20 * 60_000 + 15 * 60_000)
    begin(s, 'train', t + 125 * 60_000)
    const closedAt = now - 40 * 60_000
    ;(s.steps.train as StepStateV).state = 'failed'
    s.steps.train.error = { code: 'job-lost', message: 'The training did not answer when it was asked to end.' }
    ;(s.steps.train as StepStateV).unsure = {
      after: 'close', at: closedAt,
      programs: [{ pid: 18244, program: 'python.exe', startedAt: t + 125 * 60_000, longJob: true }, { pid: 18310, program: 'python.exe', startedAt: t + 126 * 60_000, longJob: false }]
    }
    s.status = 'failed'
    s.step = 'train'
    make(7, w, s, {
      results: { collect: result(286), prepare: result(240, 8), caption: result(240), check: result(240) },
      log: [line(now - 30 * 60_000, 'Step 7 was started once more to end its training. It did not answer within 10 minutes. 2 programs may still be running.', 'train', 'warning'), line(now - 35 * 60_000, 'Step 7 did not end within 10 minutes. Its helper programs were ended.', 'train', 'warning'), line(closedAt, 'You closed the run.', null), line(t + 125 * 60_000, 'Training started on GPU 0.', 'train')]
    })
  }
  // 8. the check said stop
  {
    const w = buildWorkflow(answers('old_town', 'old_town', false))
    const s = blank(w)
    const t = now - 6 * DAY
    for (const [i, x] of w.steps.slice(0, 3).entries()) begin(s, x.id, t + i * 20 * 60_000, t + i * 20 * 60_000 + 15 * 60_000)
    begin(s, 'check', t + 70 * 60_000)
    s.steps.check.state = 'failed'
    s.steps.check.verdict = { verdict: 'stop', reasons: ['Only 9 pictures are left, and 15 are needed.', '2 pictures are the same picture twice.'] }
    s.status = 'failed'
    s.step = 'check'
    make(8, w, s, { results: { collect: result(30), prepare: result(12, 18), caption: result(12) }, items: { check: captioned('k', 9, 2) }, log: [line(t + 71 * 60_000, 'The check says to stop: only 9 pictures are left.', 'check', 'error')] })
  }
  // 9. the check said look
  {
    const w = buildWorkflow(answers('dune_v1', 'dune_v1', false))
    const s = blank(w)
    const t = now - 7 * 3_600_000
    for (const [i, x] of w.steps.slice(0, 3).entries()) begin(s, x.id, t + i * 20 * 60_000, t + i * 20 * 60_000 + 15 * 60_000)
    begin(s, 'check', t + 70 * 60_000)
    s.steps.check.state = 'waiting-for-you'
    s.steps.check.verdict = { verdict: 'look', reasons: ['4 of 24 captions have a problem, more than the 5% you allowed.'] }
    s.status = 'waiting-for-you'
    s.step = 'check'
    make(9, w, s, { results: { collect: result(40), prepare: result(24, 16), caption: result(24) }, items: { check: captioned('k', 24, 4) }, log: [line(t + 71 * 60_000, 'The check wants you to look: 4 of 24 captions have a problem.', 'check', 'warning')] })
  }
  // 10. stopped
  {
    const w = buildWorkflow(answers('test_run', 'test_run'))
    const s = blank(w)
    begin(s, 'collect', now - 8 * DAY)
    s.steps.collect.state = 'stopped'
    s.steps.collect.endedAt = now - 8 * DAY + 600_000
    s.status = 'stopped'
    make(10, w, s, { log: [line(now - 8 * DAY + 600_000, 'You stopped the run.', null)] })
  }
  // 11 and on: a rented machine is left, or may be
  const vast = (name: string): Workflow => buildWorkflow(answers(name, name, true, 'vast'))
  const twice = (name: string): Workflow => buildWorkflow(answers(name, name, true, 'vast', 'vast'))
  for (const { n, w, s, tested, captioned: look, ...o } of [...restingRuns(vast, now), ...(odd ? [...oddRuns(vast, now), ...twiceRuns(twice, now)] : [])]) {
    make(n, w, s, { ...o, ...(tested ? { items: { test: testItems(false) } } : look ? { items: { caption: captioned('c', 24, 4) } } : {}) })
  }
  return runs
}

export interface FakeOptions {
  /** Milliseconds each answer takes; 0 for tests. */
  delay?: number
  /** Two graphics cards instead of one. */
  twoGpus?: boolean
  /** `options` fails for the training configs. */
  optionsError?: boolean
  /** The theme the window starts in. */
  theme?: 'dark' | 'light'
  now?: number
  /** What the run that works is doing with its rented machine. */
  machine?: LivePhase
  /** Also what happens seldom: see `oddRuns`. The run that works has a stopped machine of an earlier try then. */
  odd?: boolean
  /** The run that works writes its captions on a rented machine, and `machine` is about that one (but for `held`). */
  captions?: boolean
  /** This launcher may not rent, or the Trainer or the Captioner that is installed is too old to. */
  noRent?: 'launcher' | 'trainer' | 'captioner'
}

/** The fake `window.flow`. */
export function makeFakeFlow(opt: FakeOptions = {}): FlowApi {
  const now = opt.now ?? Date.now()
  const delay = opt.delay ?? 0
  const runs = world(now, opt.machine ?? 'before', opt.odd ?? false, opt.captions ?? false)
  const listeners = new Set<(c: { overview: boolean; run: RunId | null }) => void>()
  const settings: FlowSettings = { keepAwake: true, theme: opt.theme ?? 'dark' }
  let runsFolder = 'D:\\workflows'
  let picked = 0
  let made = 100
  const cards = opt.twoGpus ? [GPU, GPU2] : [GPU]

  const wait = <T>(v: T): Promise<T> => (delay > 0 ? new Promise((r) => setTimeout(() => r(v), delay)) : Promise.resolve(v))
  const emit = (run: RunId | null): void => listeners.forEach((l) => l({ overview: true, run }))

  const rowOf = (f: Fake): RunRow => {
    const v = f.view
    const here = currentStep(v)
    const st = v.state.steps[here.id]
    const index = v.workflow.steps.findIndex((s) => s.id === here.id)
    const ends = Object.values(v.state.steps).map((s) => s.endedAt).filter((x): x is number => x !== null)
    const over = v.shown === 'done' || v.shown === 'closed' || v.shown === 'stopped' || v.shown === 'failed'
    return { id: v.id, name: v.name, shown: v.shown, step: here.id, stepNumber: index + 1, steps: v.workflow.steps.length, ...(nextStep(v.workflow, v.state) === null ? { allDone: true as const } : {}), progress: st.progress, startedAt: f.started, endedAt: over && ends.length ? Math.max(...ends) : null, label: v.label, ...(v.money && fakeMachine(v) ? { machine: fakeMachine(v) } : {}) }
  }

  const refresh = (f: Fake): void => {
    f.view.shown = shownStatus(f.view.state, f.view.alive)
    const gpuId = (f.view.workflow.steps.find((s) => s.type === 'job' && typeof s.where.gpu === 'string') as { where: { gpu: string } } | undefined)?.where.gpu
    f.view.money = fakeMoney(f.view.workflow, f.view.state, f.view.alive, f.limit, now, f.view.lost)
    f.view.gpus = gpuId ? { [gpuId]: cards.find((c) => c.uuid === gpuId) ?? null } : {}
  }
  Object.values(runs).forEach(refresh)

  const api: FlowApi = {
    overview: () => {
      const rows = Object.values(runs).map(rowOf).sort((a, b) => (b.startedAt ?? now + 1) - (a.startedAt ?? now + 1))
      const live = Object.values(runs).find((f) => f.view.alive)?.view.id ?? null
      const o: Overview = { runs: rows, live, unknownRunner: false }
      return wait(o)
    },
    run: (id) => {
      const f = runs[id]
      return wait<Result<RunView>>(f ? { ok: structuredClone(f.view) } : { error: 'That run is not in the list any more.' })
    },
    items: (id, step) => {
      const f = runs[id]
      const list = f?.items[step]
      return wait<Result<ItemView[]>>(list ? { ok: list } : { error: 'There is nothing to show for that step yet.' })
    },
    stepReport: (id, step) => {
      const f = runs[id]
      const st = f?.view.state.steps[step]
      const def = f?.view.workflow.steps.find((s) => s.id === step)
      if (!f || !st || def?.type !== 'job' || st.attempt < 1) return wait<Result<StepReport>>({ error: f ? 'This step has nothing to report.' : 'That run is not in the list any more.' })
      // (only the training of run 7 left a log)
      const logged = id === pid(7) && step === 'train'
      const at = new Date(st.startedAt ?? now).toISOString()
      return wait<Result<StepReport>>({
        ok: {
          step, attempt: st.attempt, error: st.error?.message ?? st.verdict?.reasons.join(' ') ?? null,
          log: logged ? TRAIN_LOG : [], logCut: logged, logState: logged ? 'ok' : 'none',
          runner: logged ? [`${at} The command of step train did not answer when it was asked to end.`] : []
        }
      })
    },
    facts: () => {
      const apps: Facts['apps'] = {}
      for (const [app, kinds] of Object.entries({ 'rulz-image-crawler': ['crawl'], 'image-preparer': ['prepare'], 'training-captioner': ['caption', ...(opt.noRent === 'captioner' ? [] : ['rental-end'])], 'rulz-trainer': ['dataset-check', 'train', 'lora-test', ...(opt.noRent === 'trainer' ? [] : ['rental-end'])] })) {
        apps[app] = { installed: true, version: '1.0.0', kinds }
      }
      return wait<Facts>({ apps, gpus: cards, diskFreeMb: 412_000, runsFolder, noRent: opt.noRent === 'launcher' ? 'Only the installed launcher may use vast.ai, so a step on a rented machine cannot be done here.' : null })
    },
    options: (app, kind) => {
      void app
      if (opt.optionsError && kind === 'train') return wait<Result<Options>>({ error: 'RulZ AI Trainer did not answer. Open it once, then try again.' })
      // (an older Captioner knows nothing of models)
      const o = opt.noRent === 'captioner' && kind === 'caption' ? { prompt: OPTIONS.caption.prompt } : OPTIONS[kind]
      return wait<Result<Options>>(o ? { ok: o } : { error: 'That app has no lists for this step.' })
    },
    chooseFolder: (purpose) => {
      picked++
      const p: FolderPick = { token: `folder-${picked}`, label: purpose === 'runs' ? 'D:\\workflows-new' : purpose === 'references' ? `D:\\references\\person-${picked}` : `D:\\pictures\\person-${picked}` }
      return wait<FolderPick | null>(p)
    },
    create: (draft: Draft) => {
      const w = readWorkflow(draft.workflow)
      if (!w) return wait<Result<RunId>>({ error: 'That workflow is not valid.' })
      const rent = approveRent(w, draft.limit)
      if (typeof rent === 'string') return wait<Result<RunId>>({ error: rent })
      const id = pid(++made)
      const state = newState(w)
      const f: Fake = { view: { id, name: w.name, label: `${runsFolder}\\${w.name}`, workflow: w, state: state as RunView['state'], shown: 'interrupted', alive: false, log: [], results: Object.fromEntries(w.steps.map((s) => [s.id, null])), gpus: {} }, items: {}, started: null, limit: rent?.limit ?? 0 }
      runs[id] = f
      refresh(f)
      emit(id)
      return wait<Result<RunId>>({ ok: id })
    },
    draftFrom: (id) => {
      const f = runs[id]
      return wait<Result<Draft>>(f ? { ok: { workflow: structuredClone(f.view.workflow) } } : { error: 'That run is not in the list any more.' })
    },
    send: (id, request: FlowRequest) => {
      const f = runs[id]
      if (!f) return wait<string | null>('That run is not in the list any more.')
      const v = f.view
      if (Object.values(runs).some((x) => x !== f && x.view.alive) && ['start', 'resume', 'continue'].includes(request.request)) {
        return wait<string | null>('Another workflow is working. It runs one at a time, so wait until it is done.')
      }
      const a = answerRequest(v.workflow, v.state.steps[v.workflow.steps[0].id].attempt === 0 ? null : v.state, request, {
        live: v.alive, openJob: () => false, settingsOk: () => true,
        items: (step) => new Map((f.items[step] ?? []).map((i) => [i.id, i.from]))
      })
      if ('no' in a) return wait<string | null>(a.no)
      v.state = a.state as RunView['state']
      const s = v.state
      s.handled = [...s.handled, `request-${s.handled.length + 1}`]
      if (request.request === 'rental') carryOut(s, now)
      else if (request.request === 'start' || request.request === 'resume' || request.request === 'continue') {
        const here = currentStep(v)
        const st = s.steps[here.id]
        if (st.state !== 'waiting-for-you' || here.type === 'job') {
          if (st.attempt === 0) st.attempt = 1
          st.state = 'running'
          st.startedAt ??= now
          st.progress ??= { text: 'Working', done: 1, total: 10 }
        }
        s.status = 'working'
        s.wanted = null
        v.alive = a.go
      } else if (s.wanted === 'pause') {
        s.status = 'paused'; s.wanted = null; v.alive = false
      } else if (s.wanted === 'stop') {
        s.status = 'stopped'; s.wanted = null; v.alive = false
      } else if (s.wanted === 'close') {
        const here = Object.values(s.steps).find((x) => (x as StepStateV).unsure) as StepStateV | undefined
        if (here && !s.anyway) here.unsure = { ...here.unsure!, at: now }
        else {
          if (here) delete here.unsure
          s.status = 'closed'
        }
        s.wanted = null; v.alive = false
      }
      refresh(f)
      f.started ??= now
      emit(id)
      return wait<string | null>(null)
    },
    openFolder: () => wait<string | null>(null),
    openInApp: () => wait<string | null>(null),
    openRentals: () => wait<string | null>(null),
    settings: () => wait({ ...settings }),
    setSettings: (change) => {
      Object.assign(settings, change)
      return wait({ ...settings })
    },
    setRunsFolder: (pick) => {
      runsFolder = pick.label
      return wait<string | null>(null)
    },
    onChanged: (listener) => {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    }
  }
  return api
}
