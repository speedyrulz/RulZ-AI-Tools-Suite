// "Get help from another model": what the stuck pause offers, what the main side refuses, and how a task switches models.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { promises as fs } from 'node:fs'
import { afterAll, describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { CLOUD_NEEDS_YES, RENTAL_NEEDS_YES } from '@shared/modes'
import type { AgentEvent, AppSettings, ModelInfo, PendingPrompt, PromptAnswer, ReTaskInfo, StuckRequest, TaskRecord } from '@shared/types'
import { AttachmentStore } from '../src/main/agent/attachments'
import { practiceTask } from '../src/main/agent/reTasks'
import { helperNote, ProjectSession, type SessionDeps } from '../src/main/agent/session'
import { CopySnapshots, type Snapshotter } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient } from '../src/main/rulz/client'
import { startMockRulz, type MockOptions, type MockRequest, type MockTurn } from './helpers/mockRulz'
import { fakeDecoder, fakePng } from './helpers/imageBuilder'
import { InProcessPdfReader } from './helpers/pdfBuilder'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-helper-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0

const MAIN = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const HELP = 'GLM-4.6-Air-Q4_K_M'
const RENT = 'Big-Coder-Q8_0'
const CLOUD = 'openrouter/big-coder'
const AWAY = 'Away-Rental-Q4'

type Spec = NonNullable<MockOptions['models']>[number]
const SPECS: Spec[] = [
  { id: MAIN, state: 'loaded', loaded_context_length: 65536 },
  { id: HELP, state: 'loaded', loaded_context_length: 32768 },
  { id: RENT, state: 'loaded', loaded_context_length: 131072, rental: { label: 'vast 5090', reconnecting: false } },
  { id: CLOUD, state: 'loaded', loaded_context_length: 200000, cloud: { provider: 'openrouter', free: false } },
  { id: AWAY, state: 'loaded', loaded_context_length: 32768, rental: { label: null, reconnecting: true } }
]
const info = (s: Spec): ModelInfo => ({
  id: s.id,
  loaded: s.state === 'loaded',
  ...(s.loaded_context_length ? { loadedContext: s.loaded_context_length } : {}),
  ...(s.rental ? { rental: s.rental } : {}),
  ...(s.cloud ? { cloud: s.cloud as { provider: string; free: boolean } } : {})
})

const call = (name: string, args: unknown) => ({ name, args })
const SAME: MockTurn = { toolCalls: [call('read_file', { path: 'missing.txt' })] }

async function harness(opts: {
  turns: (req: MockRequest) => MockTurn
  answers: (p: PendingPrompt, n: number) => PromptAnswer | null
  specs?: Spec[]
  settings?: Partial<AppSettings>
  propsFor?: MockOptions['propsFor']
  onEvent?: (e: AgentEvent, s: ProjectSession) => void
  /** Pictures can be attached and check_page offered (with its screenshot option for a model that sees). */
  pictures?: boolean
}) {
  const specs = opts.specs ?? SPECS
  const mock = await startMockRulz({ models: specs, turns: (req) => opts.turns(req), propsFor: opts.propsFor })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: MAIN, ...opts.settings }
  const prompts: PendingPrompt[] = []
  const ended: ((t: TaskRecord) => void)[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const reader = new InProcessPdfReader()
  const attachments = new AttachmentStore(dataDir, reader, { images: fakeDecoder() })
  const checkPage: SessionDeps['checkPage'] = async (target) => ({ url: target.url, title: 'App', messages: [], failedRequests: [], text: 'Hello', controls: [], visuals: 0 })
  let session!: ProjectSession
  session = new ProjectSession(emptyProject(root), {
    ...(opts.pictures ? { pdf: { reader, attachments }, checkPage } : {}),
    client: new RulzClient(() => ({ url: mock.url, apiKey: '' })),
    settings: () => settings,
    store,
    emit: (e) => {
      opts.onEvent?.(e, session)
      if (e.type === 'prompt' && e.prompt) {
        const n = prompts.push(e.prompt) - 1
        const ans = opts.answers(e.prompt, n) ?? (e.prompt.kind === 'approval' ? { kind: 'approval', decision: 'allow' } : null)
        if (ans) setTimeout(() => session.answer(e.prompt!.id, ans), 10)
      }
      if (e.type === 'task-end') ended.shift()?.(e.task)
    },
    activity: () => undefined,
    models: () => specs.map(info),
    refreshModels: () => undefined,
    snapshotter: async (): Promise<Snapshotter> => new CopySnapshots(store.backupDir(root), root, trash),
    trash
  })
  return {
    session,
    root,
    mock,
    prompts,
    settings,
    attachPicture: async () => {
      const file = join(base, `pic-${counter}.png`)
      writeFileSync(file, fakePng(40, 30))
      return attachments.attachPath(root, file)
    },
    run: (text: string, startOpts?: { check?: boolean; re?: ReTaskInfo; shown?: string; batch?: boolean; attachments?: Awaited<ReturnType<AttachmentStore['attachPath']>>[] }) =>
      new Promise<TaskRecord>((resolve) => {
        ended.push(resolve)
        session.start(text, startOpts)
      }),
    notices: () => session.data.timeline.flatMap((i) => (i.kind === 'notice' ? [i.text] : [])),
    streamed: () => mock.requests.filter((r) => r.body.stream),
    close: async () => {
      await session.close()
      await mock.close()
    }
  }
}

const stop: PromptAnswer = { kind: 'stuck', decision: 'stop' }
const helper = (model: unknown, offMachineOk?: boolean): PromptAnswer => ({ kind: 'stuck', decision: 'helper', model, ...(offMachineOk !== undefined ? { offMachineOk } : {}) }) as PromptAnswer
/** The main model goes round in circles; any other model finishes. */
const mainStuck = (req: MockRequest): MockTurn => (req.body.model === MAIN ? SAME : { content: `Done by ${req.body.model}.` })

describe('what the stuck pause offers', () => {
  it('offers every other model the picker shows, marked by where it runs, on a repeat', async () => {
    const h = await harness({ turns: mainStuck, answers: () => stop })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      const p = h.prompts[0] as StuckRequest
      expect(p).toMatchObject({ kind: 'stuck', reason: 'repeating' })
      // The model in use is not offered, nor a rental that is reconnecting.
      expect(p.others).toEqual([
        { id: RENT, label: RENT, where: 'rental' },
        { id: HELP, label: HELP, where: 'local' },
        { id: CLOUD, label: 'big-coder', where: 'cloud' }
      ])
    } finally {
      await h.close()
    }
  }, 30_000)

  it('offers it after five errors in a row, and when the checklist is all that changes', async () => {
    let i = 0
    const errors = await harness({ turns: () => ({ toolCalls: [call('read_file', { path: `missing-${i++}.txt` })] }), answers: () => stop })
    try {
      await errors.run('Read them')
      expect(errors.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'errors' })
      expect((errors.prompts[0] as StuckRequest).others?.length).toBe(3)
    } finally {
      await errors.close()
    }
    let j = 0
    const plan = await harness({ turns: () => ({ toolCalls: [call('set_plan', { steps: `[>] Try number ${j++}` })] }), answers: () => stop })
    try {
      await plan.run('Make a page')
      expect((plan.prompts[0] as StuckRequest).message).toContain('updating my checklist')
      expect((plan.prompts[0] as StuckRequest).others?.length).toBe(3)
    } finally {
      await plan.close()
    }
  }, 60_000)

  it('offers nothing at the step limit, and refuses a helper answer there', async () => {
    let i = 0
    const h = await harness({
      turns: () => ({ toolCalls: [call('list_files', { depth: (i++ % 4) + 1 })] }),
      settings: { maxSteps: 2 },
      answers: (_p, n) => (n === 0 ? helper(HELP) : stop)
    })
    try {
      await h.run('Look around')
      expect(h.prompts[0]).toMatchObject({ kind: 'stuck', reason: 'limit' })
      expect((h.prompts[0] as StuckRequest).others).toBeUndefined()
      expect(h.notices()).toContain("Getting help from another model isn't possible in this task.")
      expect(h.prompts).toHaveLength(2)
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('offers nothing in a practice task or a "Check my app" task, and a batch task still just stops', async () => {
    const h = await harness({ turns: mainStuck, answers: (_p, n) => (n % 2 === 0 ? helper(HELP) : stop) })
    try {
      const prep = await h.session['deps'].client.preparePractice('xor-1')
      const t = practiceTask(prep, 'xor-1', false)
      await h.run(t.text, { shown: t.shown, re: t.info })
      expect((h.prompts[0] as StuckRequest).others).toBeUndefined()
      // A client that sends it anyway is refused: a graded task never switches models.
      expect(h.notices()).toContain("Getting help from another model isn't possible in this task.")
      expect(h.prompts).toHaveLength(2)

      await h.run('Check it', { check: true })
      expect((h.prompts[2] as StuckRequest).others).toBeUndefined()
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)

      const batch = await h.run('Read it', { batch: true })
      expect(batch.outcome).toBe('error')
      expect(h.prompts).toHaveLength(4)
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('the main side never trusts the answer', () => {
  it('refuses an unknown model, the model in use, a missing model, and a rental or OpenRouter model without the yes, asking again each time', async () => {
    const wrong = [helper('No-Such-Model'), helper(MAIN), helper(undefined), helper(7), helper(CLOUD), helper(RENT, false), helper(AWAY, true)]
    const h = await harness({ turns: mainStuck, answers: (_p, n) => wrong[n] ?? stop })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(wrong.length + 1)
      expect(h.prompts.every((p) => p.kind === 'stuck' && (p.others?.length ?? 0) === 3)).toBe(true)
      const n = h.notices()
      expect(n).toContain("No-Such-Model isn't in RulZ LLM Suite's model list now. Choose another model.")
      expect(n).toContain(`${MAIN} is already working on this task. Choose another model.`)
      expect(n.filter((t) => t === 'No model was chosen. Choose one of the models in the list.')).toHaveLength(2)
      expect(n).toContain(CLOUD_NEEDS_YES)
      expect(n).toContain(RENTAL_NEEDS_YES)
      // A rental that is reconnecting is not in the list, so even a yes can't pick it.
      expect(n).toContain(`${AWAY} isn't in RulZ LLM Suite's model list now. Choose another model.`)
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)
      expect(n.some((t) => t.startsWith('Switched to'))).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('switching models for the rest of a task', () => {
  it('carries on with the helper, with its context, vision, headers and a fresh token correction; the next task uses the settings model', async () => {
    const seen: Record<string, unknown> = {}
    const h = await harness({
      turns: (req) => {
        const last = JSON.stringify(req.body.messages?.at(-1) ?? '')
        if (req.body.model === MAIN) return last.includes('Second task') ? { content: 'Main again.' } : SAME
        return { content: 'Done by the rental.', cost: 0.25 }
      },
      propsFor: (m) => (m === RENT ? { vision: true, nCtx: 131072 } : m === MAIN ? { vision: false } : undefined),
      answers: () => helper(RENT, true),
      onEvent: (e, s) => {
        const x = s as unknown as Record<string, unknown>
        if (e.type === 'prompt' && e.prompt) x.scale = 2.5
        if (e.type === 'item' && e.item.kind === 'notice' && e.item.text.startsWith('Switched to')) {
          Object.assign(seen, { model: x.taskModel, nCtx: x.nCtx, vision: x.taskVision, scale: x.scale, headers: (x.taskMode as { headers: unknown }).headers })
        }
      }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      expect(h.notices()).toContain(`Switched to ${RENT} for the rest of this task.`)
      expect(seen).toMatchObject({ model: { model: RENT, rental: true, cloud: false }, nCtx: 131072, vision: true, scale: 1 })
      // The rental is allowed for this task's requests now: no refusal header (the mock answers a refused one with a 409).
      expect(Object.values(seen.headers as Record<string, string>)).not.toContain('deny')
      const turns = h.streamed()
      expect(turns.map((r) => r.body.model)).toEqual([MAIN, MAIN, MAIN, RENT])
      expect(turns[3].rental).toBeUndefined()
      expect(turns[0].rental).toBe('deny')
      expect(task.cost).toBe(0.25)
      // The settings are never changed: the next task starts on the settings model again.
      expect(h.settings.model).toBe(MAIN)
      const second = await h.run('Second task')
      expect(second.outcome).toBe('done')
      expect(h.streamed().at(-1)!.body.model).toBe(MAIN)
      expect(h.streamed().at(-1)!.rental).toBe('deny')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('counts OpenRouter cost after switching to an OpenRouter model', async () => {
    const h = await harness({
      turns: (req) => (req.body.model === MAIN ? SAME : { content: 'Done at OpenRouter.', cost: 0.0042 }),
      answers: () => helper(CLOUD, true)
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      expect(h.streamed().at(-1)!.body.model).toBe(CLOUD)
      expect(task.cost).toBe(0.0042)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('tidies the history up before the first turn when the helper has a smaller context', async () => {
    const small = SPECS.map((s) => (s.id === HELP ? { ...s, loaded_context_length: 16384 } : s))
    const big = (req: MockRequest): MockTurn => (req.body.model === MAIN ? { toolCalls: [call('read_file', { path: 'big.txt' })] } : { content: 'Done small.' })
    const h = await harness({ specs: small, turns: big, answers: () => helper(HELP) })
    try {
      writeFileSync(join(h.root, 'big.txt'), Array.from({ length: 900 }, (_, i) => `line ${i}: ${'x'.repeat(40)}`).join('\n'))
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      const turns = h.streamed()
      const size = (r: MockRequest): number => JSON.stringify(r.body.messages).length + JSON.stringify(r.body.tools).length
      const lastMain = turns.filter((r) => r.body.model === MAIN).at(-1)!
      const first = turns.find((r) => r.body.model === HELP)!
      // The main model's last request would not fit the helper's context; the helper's first one does.
      expect(size(lastMain) / 3.2).toBeGreaterThan(16384 * 0.8)
      expect(size(first) / 3.2).toBeLessThan(16384)
    } finally {
      await h.close()
    }
  }, 60_000)

  it('goes back to the first model when the helper fails to load, prepares it again and asks again', async () => {
    const h = await harness({
      turns: mainStuck,
      propsFor: (m) => (m === HELP ? { status: 503, error: 'Loading the model failed: out of memory' } : undefined),
      answers: (_p, n) => (n === 0 ? helper(HELP) : stop)
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(2)
      expect((h.prompts[1] as StuckRequest).others?.length).toBe(3)
      const failed = h.notices().find((t) => t.startsWith(`I couldn't load ${HELP}`))
      expect(failed).toContain('out of memory')
      expect(failed).toContain(`so this task stays with ${MAIN}`)
      const props = h.mock.headerLog.filter((l) => l.path === '/props').map((l) => l.model)
      // The first model is asked for again after the failure, not taken from the cache.
      expect(props.lastIndexOf(MAIN)).toBeGreaterThan(props.indexOf(HELP))
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)
      expect(h.notices().some((t) => t.startsWith('Switched to'))).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('sends pictures as text and drops the screenshot option when the helper cannot see', async () => {
    const h = await harness({
      pictures: true,
      turns: mainStuck,
      propsFor: (m) => ({ vision: m === MAIN }),
      answers: () => helper(HELP)
    })
    try {
      writeFileSync(join(h.root, 'index.html'), '<html></html>')
      const pic = await h.attachPicture()
      const task = await h.run('What is in this picture?', { attachments: [pic] })
      expect(task.outcome).toBe('done')
      const turns = h.streamed()
      const images = (r: MockRequest): number => (JSON.stringify(r.body.messages).match(/"type":"image_url"/g) ?? []).length
      expect(turns[0].body.model).toBe(MAIN)
      expect(images(turns[0])).toBe(1)
      expect(JSON.stringify(turns[0].body.tools)).toContain('"screenshot"')
      const first = turns.find((r) => r.body.model === HELP)!
      expect(images(first)).toBe(0)
      expect(JSON.stringify(first.body.tools)).not.toContain('"screenshot"')
    } finally {
      await h.close()
    }
  }, 30_000)

  it('asks the server again for a helper an earlier task used, so a failed load is still noticed', async () => {
    let failHelp = false
    const h = await harness({
      turns: mainStuck,
      propsFor: (m) => (m === HELP && failHelp ? { status: 503, error: 'Loading the model failed: out of memory' } : undefined),
      answers: (_p, n) => (n === 0 ? helper(HELP) : stop),
      settings: { model: HELP }
    })
    try {
      // An earlier task on the helper leaves its properties cached.
      expect((await h.run('Warm up')).outcome).toBe('done')
      h.settings.model = MAIN
      failHelp = true
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(2)
      expect(h.notices().some((t) => t.startsWith(`I couldn't load ${HELP}`))).toBe(true)
      expect(h.notices().some((t) => t.startsWith('Switched to'))).toBe(false)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('stops recording for training when a recorded task switches models', async () => {
    const h = await harness({
      turns: (req) => (JSON.stringify(req.body.messages?.at(-1) ?? '').includes('Second task') ? { content: 'Fine.' } : mainStuck(req)),
      answers: () => helper(HELP),
      settings: { reRecording: true }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      expect(h.notices()).toContain('Recording for training stopped: this task now uses two models.')
      const turns = h.streamed()
      expect(turns.slice(0, 3).map((r) => r.reSession)).toEqual(Array(3).fill(`agent-${task.id}`))
      expect(turns[3].body.model).toBe(HELP)
      expect(turns[3].reSession).toBeUndefined()
      // The next task is recorded again, on the settings model.
      const second = await h.run('Second task')
      expect(h.streamed().at(-1)!.body.model).toBe(MAIN)
      expect(h.streamed().at(-1)!.reSession).toBe(`agent-${second.id}`)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('ends the task when Stop is pressed while the helper loads', async () => {
    const h = await harness({
      turns: mainStuck,
      propsFor: (m) => (m === HELP ? { status: 503, error: 'Loading the model failed' } : undefined),
      answers: () => helper(HELP),
      onEvent: (e, session) => {
        if (e.type === 'status' && e.status.phase === 'loading' && e.status.text.startsWith(`Loading ${HELP}`)) session.stop()
      }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(1)
    } finally {
      await h.close()
    }
  }, 30_000)
})

describe('review fixes 2026-12-14', () => {
  it('counts any failure to read the helper as a failed load, not just a 503, and restores the old correction', async () => {
    const scales: unknown[] = []
    const h = await harness({
      turns: mainStuck,
      propsFor: (m) => (m === HELP ? { status: 500, error: 'Internal error' } : undefined),
      answers: (_p, n) => (n === 0 ? helper(HELP) : stop),
      onEvent: (e, s) => {
        const x = s as unknown as Record<string, unknown>
        if (e.type === 'prompt' && e.prompt) {
          scales.push(x.scale)
          if (scales.length === 1) x.scale = 2.5
        }
      }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(2)
      expect(h.notices().some((t) => t.startsWith(`I couldn't load ${HELP}`))).toBe(true)
      expect(h.notices().some((t) => t.startsWith('Switched to') || t.startsWith('Recording'))).toBe(false)
      expect(scales[1]).toBe(2.5)
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it("starts the next task with a fresh token correction, not the helper's", async () => {
    const h = await harness({
      turns: (req) => (JSON.stringify(req.body.messages?.at(-1) ?? '').includes('Second task') ? { content: 'Fine.' } : mainStuck(req)),
      answers: () => helper(HELP)
    })
    try {
      await h.run('Read it')
      const x = h.session as unknown as Record<string, unknown>
      expect(x.scaleModel).toBe(HELP)
      // What the helper's counts taught (the mock sends none, so it is set here).
      x.scale = 3
      await h.run('Second task')
      expect(x.scale).toBe(1)
      expect(x.scaleModel).toBe(MAIN)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('unloads extra tools that no longer fit a smaller context after a switch, and says which', async () => {
    const small = SPECS.map((s) => (s.id === HELP ? { ...s, loaded_context_length: 16384 } : s))
    const tool = (i: number) => ({ qualifiedName: `rea__tool_${i}`, server: 'rea', name: `tool_${i}`, description: 'x'.repeat(4000), inputSchema: { type: 'object' }, destructive: false })
    const h = await harness({
      specs: small,
      turns: mainStuck,
      answers: () => helper(HELP),
      onEvent: (e, s) => {
        const x = s as unknown as { loaded: Map<string, unknown> }
        if (e.type === 'prompt' && e.prompt?.kind === 'stuck') for (let i = 0; i < 5; i++) x.loaded.set(`rea__tool_${i}`, tool(i))
      }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('done')
      const loaded = (h.session as unknown as { loaded: Map<string, unknown> }).loaded
      expect([...loaded.keys()]).toEqual(['rea__tool_4'])
      const gone = 'rea__tool_0, rea__tool_1, rea__tool_2, rea__tool_3'
      expect(h.notices()).toContain(`To fit ${HELP}'s smaller working memory, these extra tools were unloaded: ${gone}.`)
      const first = h.streamed().find((r) => r.body.model === HELP)!
      expect(JSON.stringify(first.body.messages)).toContain(gone)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('commits nothing when Stop is pressed while the helper is being prepared', async () => {
    let armed = false
    const h = await harness({
      turns: mainStuck,
      answers: () => {
        armed = true
        return helper(HELP)
      },
      settings: { reRecording: true },
      // The same context as the model list says, so prepareModel asks for nothing more after the list (no request that sees the signal).
      propsFor: (m) => (m === HELP ? { nCtx: 32768 } : undefined)
    })
    const client = h.session['deps'].client
    const list = client.listModels.bind(client)
    // Stop lands while prepareModel reads the model list (a request that takes no signal).
    client.listModels = async () => {
      if (armed) h.session.stop()
      return list()
    }
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.notices().some((t) => t.startsWith('Switched to') || t.startsWith('Recording for training stopped'))).toBe(false)
      expect(h.streamed().every((r) => r.body.model === MAIN)).toBe(true)
    } finally {
      await h.close()
    }
  }, 30_000)

  it('keeps the first model\'s cached properties and vision when asking for it again fails after a failed switch', async () => {
    let armed = false
    const seen: { vision?: unknown; template?: unknown }[] = []
    const h = await harness({
      turns: mainStuck,
      propsFor: (m) => (m === HELP ? { status: 503, error: 'Loading the model failed' } : m === MAIN ? (armed ? { status: 500, error: 'Internal error' } : { vision: true }) : undefined),
      answers: (_p, n) => {
        if (n === 0) {
          armed = true
          return helper(HELP)
        }
        return stop
      },
      onEvent: (e, s) => {
        if (e.type === 'prompt' && e.prompt) {
          const x = s as unknown as { taskVision: boolean; deps: { client: { props: Map<string, { chatTemplate?: string }> } } }
          seen.push({ vision: x.taskVision, template: x.deps.client.props.get(MAIN)?.chatTemplate })
        }
      }
    })
    try {
      const task = await h.run('Read it')
      expect(task.outcome).toBe('stopped')
      expect(h.prompts).toHaveLength(2)
      expect(seen[0].vision).toBe(true)
      // After the failed switch and a failed request for the first model: still seeing, and the template still cached.
      expect(seen[1]).toEqual(seen[0])
      expect(typeof seen[1].template).toBe('string')
      const props = h.mock.headerLog.filter((l) => l.path === '/props').map((l) => l.model)
      expect(props.lastIndexOf(MAIN)).toBeGreaterThan(props.indexOf(HELP))
    } finally {
      await h.close()
    }
  }, 30_000)

  it('tells the new model it takes over, without showing that as a message of the owner', async () => {
    const h = await harness({ turns: mainStuck, answers: () => helper(HELP) })
    try {
      await h.run('Read it')
      const first = h.streamed().find((r) => r.body.model === HELP)!
      expect(JSON.stringify(first.body.messages)).toContain(JSON.stringify(helperNote()).slice(1, -1))
      expect(helperNote()).toBe('[Another model worked on this task before you and got stuck: read the conversation, then try a different approach.]')
      expect(h.session.data.timeline.filter((i) => i.kind === 'user').map((i) => (i as { text: string }).text)).toEqual(['Read it'])
    } finally {
      await h.close()
    }
  }, 30_000)
})
