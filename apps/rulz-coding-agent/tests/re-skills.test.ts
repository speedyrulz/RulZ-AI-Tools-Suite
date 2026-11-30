// Skills in RE tasks (RulZ LLM Suite 0.44.0): reading them, the overview status, which tasks get them, the prompt
// section, and the load_skill tool.
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { cleanBatchOptions, DEFAULT_BATCH_OPTIONS } from '@shared/batch'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import { chooseModel } from '@shared/modes'
import type { AgentEvent, AppSettings, BatchOptions, BatchRun, ModelInfo, ReTaskInfo, TaskRecord } from '@shared/types'
import { BatchRunner, BatchStore } from '../src/main/agent/batch'
import { systemPrompt } from '../src/main/agent/prompt'
import { buildReTask, practiceTask } from '../src/main/agent/reTasks'
import { decideSkills, readSkills, reOverviewWithSkills, skillsPromptSection, skillsStatus, SKILLS_NONE, SKILLS_OLD } from '../src/main/agent/reSkills'
import { ProjectSession } from '../src/main/agent/session'
import { describeStep, SKILL_TOOL, SKILL_TOOL_DEF, TOOL_DEFS } from '../src/main/agent/tools'
import { CopySnapshots } from '../src/main/project/snapshots'
import { emptyProject, ProjectStore } from '../src/main/project/store'
import { RulzClient, ServerError, SKILLS_OLD_SUITE } from '../src/main/rulz/client'
import { MAX_SKILL_BODY_BYTES, MAX_SKILL_DESCRIPTION, MAX_SKILLS, parseReSkill, parseReSkills, SKILL_CUT_NOTE } from '../src/main/rulz/skills'
import { startMockRulz, type MockOptions, type MockTurn } from './helpers/mockRulz'

const base = mkdtempSync(join(tmpdir(), 'rulz-agent-skills-'))
afterAll(() => rmSync(base, { recursive: true, force: true }))
let counter = 0

const LOCAL = 'Qwen3-Coder-30B-A3B-Instruct-Q5_K_M'
const RENTED = 'Big-Rented-Model'
const rental = { label: 'RTX 5090', reconnecting: false }
const call = (name: string, args: unknown) => ({ name, args })
const LIST = [
  { name: 'find-crypto', description: 'Find the cipher and key in a program.', body: 'Step 1: find the constants.' },
  { name: 'trace-network', description: 'Follow what a program sends over the network.' }
]
const OK: MockOptions['skills'] = { offer: true, list: LIST }

async function harness(
  turns: MockTurn[],
  opts: { skills?: MockOptions['skills']; models?: MockOptions['models']; settings?: Partial<AppSettings>; list?: ModelInfo[] } = {}
) {
  const mock = await startMockRulz({
    turns,
    skills: opts.skills,
    models: opts.models ?? [{ id: LOCAL, state: 'loaded', loaded_context_length: 65536 }]
  })
  const root = join(base, `project-${++counter}`)
  mkdirSync(root, { recursive: true })
  const dataDir = join(base, `data-${counter}`)
  const store = new ProjectStore(dataDir)
  // 'careful' would ask before writing a file or running a command: load_skill must still not ask.
  const settings: AppSettings = { ...DEFAULT_SETTINGS, firstRunDone: true, model: LOCAL, approval: 'careful', ...opts.settings }
  const client = new RulzClient(() => ({ url: mock.url, apiKey: '' }))
  const list = opts.list ?? (await client.listModels())
  const events: AgentEvent[] = []
  const trash = async (abs: string): Promise<void> => {
    mkdirSync(join(dataDir, 'trash'), { recursive: true })
    await fs.rename(abs, join(dataDir, 'trash', `${Date.now()}-${basename(abs)}`))
  }
  const ended: ((t: TaskRecord) => void)[] = []
  let runner!: BatchRunner
  const session = new ProjectSession(emptyProject(root), {
    client,
    settings: () => settings,
    store,
    emit: (e) => {
      events.push(e)
      if (e.type === 'task-end') {
        ended.shift()?.(e.task)
        runner?.onAgentEvent(e)
      }
    },
    activity: () => undefined,
    models: () => list,
    refreshModels: () => undefined,
    snapshotter: async () => new CopySnapshots(store.backupDir(root), root, trash),
    trash
  })
  const batchStore = new BatchStore(join(dataDir, 'batch-runs.json'))
  runner = new BatchRunner({
    client,
    store: batchStore,
    session: () => session,
    modelName: () => {
      const c = chooseModel(settings.model, settings.modelRental, list, settings.modelCloud)
      return c.ok ? c.model : settings.model
    },
    model: () => chooseModel(settings.model, settings.modelRental, list, settings.modelCloud),
    broadcast: () => undefined
  })
  const re = (over: Partial<ReTaskInfo> = {}): ReTaskInfo => ({ kind: 'analyse', target: 'C:\\t\\a.exe', goal: 'Find the key', record: false, ...over })
  const toolNames = (i: number): string[] => (mock.requests.filter((r) => r.body.stream)[i].body.tools as { function: { name: string } }[]).map((t) => t.function.name)
  const system = (i: number): string => mock.requests.filter((r) => r.body.stream)[i].body.messages![0].content
  const toolMessages = (): string[] => {
    const last = mock.requests.filter((r) => r.body.stream).at(-1)!
    return last.body.messages!.filter((m) => m.role === 'tool').map((m) => m.content)
  }
  return {
    mock,
    client,
    session,
    settings,
    runner,
    batchStore,
    root,
    events,
    re,
    toolNames,
    system,
    toolMessages,
    prompts: (): unknown[] => events.filter((e) => e.type === 'prompt' && e.prompt),
    options: (o: Partial<BatchOptions> = {}): BatchOptions => ({ ...DEFAULT_BATCH_OPTIONS, ...o }),
    run: (text: string, startOpts?: { re?: ReTaskInfo; batch?: boolean; rentalOk?: boolean }): Promise<TaskRecord> =>
      new Promise((resolve) => {
        ended.push(resolve)
        session.start(text, startOpts)
      }),
    expectEnd: (): Promise<TaskRecord> => new Promise((resolve) => ended.push(resolve)),
    finished: async (): Promise<BatchRun> => {
      await runner.idle()
      await runner.flush()
      return batchStore.list()[0]
    },
    close: async () => {
      session.stop()
      await runner.idle()
      await runner.flush()
      await session.close()
      await mock.close()
    }
  }
}

describe('reading skills from RulZ LLM Suite', () => {
  it('keeps at most 200 skills, cuts descriptions to 300 characters and drops invalid or repeated names', () => {
    const many = Array.from({ length: 250 }, (_, i) => ({ name: `skill-${i}`, description: `Skill ${i}` }))
    const r = parseReSkills({
      offer: true,
      skills: [
        { name: 'Bad Name', description: 'x' },
        { name: '-leading', description: 'x' },
        { name: 'a'.repeat(65), description: 'x' },
        { name: 5, description: 'x' },
        null,
        { name: 'long', description: `${'word '.repeat(100)}\n and more`, source: 'user' },
        { name: 'long', description: 'again' },
        ...many
      ]
    })
    expect(r.offer).toBe(true)
    expect(r.skills).toHaveLength(MAX_SKILLS)
    expect(r.skills.map((s) => s.name).slice(0, 3)).toEqual(['long', 'skill-0', 'skill-1'])
    const long = r.skills[0]
    expect(long.source).toBe('user')
    expect(long.description.length).toBeLessThanOrEqual(MAX_SKILL_DESCRIPTION)
    expect(long.description.endsWith('…')).toBe(true)
    expect(long.description).not.toContain('\n')
    expect(r.skills[1].source).toBe('bundled')
    expect(parseReSkills({ skills: [] }).offer).toBe(false)
    expect(() => parseReSkills({ offer: true })).toThrow('could not read')
  })

  it('cuts a skill text to 64 KB and says so', () => {
    const fits = parseReSkill({ name: 'a', description: 'd', body: 'x'.repeat(MAX_SKILL_BODY_BYTES) }, 'a')
    expect(fits.cut).toBe(false)
    expect(fits.body).toHaveLength(MAX_SKILL_BODY_BYTES)
    // Two-byte characters: the cut is never in the middle of one.
    const big = parseReSkill({ name: 'a', description: 'd', body: 'é'.repeat(MAX_SKILL_BODY_BYTES) }, 'a')
    expect(big.cut).toBe(true)
    expect(Buffer.byteLength(big.body, 'utf8')).toBeLessThanOrEqual(MAX_SKILL_BODY_BYTES)
    expect(big.body.endsWith(SKILL_CUT_NOTE)).toBe(true)
    expect(big.body).not.toContain('\uFFFD')
    expect(() => parseReSkill({ name: 'a', description: 'd' }, 'a')).toThrow('could not read')
    expect(parseReSkill({ description: 'd', body: 'b' }, 'asked').name).toBe('asked')
  })

  it('reads the list and one skill through the client, with an older Suite and unknown names as errors', async () => {
    const mock = await startMockRulz({ skills: OK })
    const old = await startMockRulz()
    try {
      const client = new RulzClient(() => ({ url: mock.url, apiKey: '' }))
      const list = await client.reSkills()
      expect(list).toEqual({ offer: true, skills: LIST.map((s) => ({ name: s.name, description: s.description, source: 'bundled' })) })
      expect(await client.reSkill('find-crypto')).toMatchObject({ name: 'find-crypto', description: LIST[0].description, body: 'Step 1: find the constants.', cut: false })
      expect(mock.skillRequests).toEqual(['/v1/re/skills', '/v1/re/skills/find-crypto'])
      // Unknown: the Suite's 404 says which skills there are.
      const unknown = await client.reSkill('nope').catch((e: unknown) => e)
      expect(unknown).toBeInstanceOf(ServerError)
      expect((unknown as ServerError).status).toBe(404)
      expect((unknown as ServerError).message).toContain('Available skills: find-crypto, trace-network')
      // An invalid name never reaches the Suite.
      mock.skillRequests.length = 0
      await expect(client.reSkill('../etc')).rejects.toMatchObject({ status: 400 })
      expect(mock.skillRequests).toEqual([])
      // An older LLM Suite: 404 on the list.
      const oldClient = new RulzClient(() => ({ url: old.url, apiKey: '' }))
      await expect(oldClient.reSkills()).rejects.toMatchObject({ status: 404, message: SKILLS_OLD_SUITE })
    } finally {
      await mock.close()
      await old.close()
    }
  })
})

describe('the overview and the skills status', () => {
  it('adds the status, and never fails the overview when skills cannot be read', async () => {
    const withSkills = await startMockRulz({ skills: OK })
    const none = await startMockRulz({ skills: { offer: false, list: [] } })
    const old = await startMockRulz()
    const broken = await startMockRulz({ skills: 'error' })
    try {
      const of = (m: { url: string }) => new RulzClient(() => ({ url: m.url, apiKey: '' }))
      const a = await reOverviewWithSkills(of(withSkills))
      expect(a.skills).toEqual({ available: true, count: 2, offer: true })
      expect(a.practice.tasks).toHaveLength(2)
      expect((await reOverviewWithSkills(of(none))).skills).toEqual({ available: false, count: 0, offer: false, reason: SKILLS_NONE })
      const o = await reOverviewWithSkills(of(old))
      expect(o.skills).toEqual({ available: false, count: 0, offer: false, reason: 'Update RulZ LLM Suite to 0.44.0 or later to use skills.' })
      expect(o.practice.tasks).toHaveLength(2)
      const b = await reOverviewWithSkills(of(broken))
      expect(b.skills).toMatchObject({ available: false, count: 0, offer: false })
      expect(b.skills!.reason).toContain('skills broke')
      expect(b.practice.tasks).toHaveLength(2)
      expect(skillsStatus(await readSkills(of(old)))).toMatchObject({ available: false })
    } finally {
      for (const m of [withSkills, none, old, broken]) await m.close()
    }
  })
})

describe('which tasks get skills', () => {
  const clientOf = (m: { url: string }) => new RulzClient(() => ({ url: m.url, apiKey: '' }))
  const spy = (m: { url: string }) => {
    const client = clientOf(m)
    const prepared: string[] = []
    return {
      prepared,
      reSkills: () => client.reSkills(),
      preparePractice: (id: string) => {
        prepared.push(id)
        return client.preparePractice(id)
      }
    }
  }
  const analyse = { kind: 'analyse', target: 'C:\\t\\a.exe', goal: 'Find the key' } as const
  const clone = { kind: 'clone', target: 'C:\\t\\a.exe', scope: 'full', details: '', language: '' } as const

  it('gives analyse and clone tasks skills when the Suite offers them and has some, otherwise quietly none', async () => {
    const offering = await startMockRulz({ skills: OK })
    const notOffering = await startMockRulz({ skills: { offer: false, list: LIST } })
    const empty = await startMockRulz({ skills: { offer: true, list: [] } })
    const old = await startMockRulz()
    const broken = await startMockRulz({ skills: 'error' })
    try {
      for (const req of [analyse, clone]) {
        expect((await buildReTask(req, 'C:\\p', clientOf(offering))).info.skills).toBe(true)
        for (const m of [notOffering, empty, old, broken]) expect((await buildReTask(req, 'C:\\p', clientOf(m))).info.skills).toBeUndefined()
      }
      // The task text is the same with or without.
      expect((await buildReTask(analyse, 'C:\\p', clientOf(offering))).text).toBe((await buildReTask(analyse, 'C:\\p', clientOf(old))).text)
      // Mistakes in the request are still reported first.
      await expect(buildReTask({ ...analyse, target: ' ' }, 'C:\\p', clientOf(old))).rejects.toThrow('Choose the program')
    } finally {
      for (const m of [offering, notOffering, empty, old, broken]) await m.close()
    }
  })

  it('gives a practice task skills only when asked, and refuses one that asks but cannot have them', async () => {
    const ok = await startMockRulz({ skills: OK })
    const empty = await startMockRulz({ skills: { offer: true, list: [] } })
    const old = await startMockRulz()
    const broken = await startMockRulz({ skills: 'error' })
    try {
      // Not asked for: no skills even when the Suite offers them, and the Suite is not even asked about them.
      const plain = spy(ok)
      expect((await buildReTask({ kind: 'practice', taskId: 'xor-1' }, 'C:\\p', plain)).info.skills).toBeUndefined()
      expect((await buildReTask({ kind: 'practice', taskId: 'xor-1', skills: false }, 'C:\\p', plain)).info.skills).toBeUndefined()
      expect(ok.skillRequests).toEqual([])
      // Asked for and there.
      const asked = await buildReTask({ kind: 'practice', taskId: 'xor-1', skills: true }, 'C:\\p', spy(ok))
      expect(asked.info).toMatchObject({ kind: 'practice', skills: true, practice: { taskId: 'xor-1' } })
      // Asked for and not possible: refused before anything is prepared.
      for (const [m, why] of [
        [old, SKILLS_OLD],
        [empty, SKILLS_NONE],
        [broken, 'skills broke']
      ] as const) {
        const s = spy(m)
        await expect(buildReTask({ kind: 'practice', taskId: 'xor-1', skills: true }, 'C:\\p', s)).rejects.toThrow(why)
        expect(s.prepared).toEqual([])
      }
      expect(await decideSkills(clientOf(old), 'practice', false)).toEqual({ skills: false })
    } finally {
      for (const m of [ok, empty, old, broken]) await m.close()
    }
  })

  it('puts skills in a practice task only when a batch run asks, and refuses such a run against an older Suite before any task', async () => {
    const h = await harness([{ content: 'ANSWER: 42' }, { content: 'ANSWER: 42' }], { skills: OK })
    const o = await harness([{ content: 'ANSWER: 42' }], {})
    try {
      // Off (the default): the tasks have no skills although the Suite offers them.
      await h.runner.start(h.root, 'plain', h.options({ maxTasks: 1 }), false)
      const plain = await h.finished()
      expect(plain.options.skills).toBe(false)
      expect(h.session.data.tasks[0].re?.skills).toBeUndefined()
      expect(h.toolNames(0)).not.toContain(SKILL_TOOL)
      expect(h.system(0)).not.toContain('## Skills')
      // On: every task has them.
      await h.runner.start(h.root, 'skills', h.options({ maxTasks: 1, skills: true }), false)
      const withSkills = await h.finished()
      expect(withSkills.options.skills).toBe(true)
      expect(withSkills.items[0].status).toBe('solved')
      expect(h.session.data.tasks.at(-1)!.re?.skills).toBe(true)
      expect(h.toolNames(1)).toContain(SKILL_TOOL)
      expect(h.system(1)).toContain('## Skills')

      // An older Suite: the run does not start, nothing is saved, no task is prepared.
      await expect(o.runner.start(o.root, 'x', o.options({ skills: true }), false)).rejects.toThrow(SKILLS_OLD)
      expect(o.runner.active).toBe(false)
      expect(o.batchStore.list()).toEqual([])
      expect(o.mock.overviewQueries).toEqual([])
      expect(o.mock.requests).toHaveLength(0)
      expect(o.session.data.tasks).toEqual([])
      // Without skills it is fine.
      await o.runner.start(o.root, 'y', o.options({ maxTasks: 1 }), false)
      expect((await o.finished()).status).toBe('done')
    } finally {
      await h.close()
      await o.close()
    }
  }, 60_000)

  it('keeps cleanBatchOptions\' skills flag', () => {
    expect(cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, skills: true }).skills).toBe(true)
    expect(cleanBatchOptions({ ...DEFAULT_BATCH_OPTIONS, skills: false }).skills).toBe(false)
    expect(cleanBatchOptions({ skills: 'yes' } as unknown as BatchOptions).skills).toBe(false)
    expect(cleanBatchOptions(undefined as unknown as BatchOptions).skills).toBe(false)
    expect(practiceTask({ target: 't', prompt: 'p', family: 'f', tier: 't1' }, 'x-1', true, true).info.skills).toBe(true)
    expect(practiceTask({ target: 't', prompt: 'p', family: 'f', tier: 't1' }, 'x-1', true).info.skills).toBeUndefined()
  })
})

describe('the prompt section and the tool', () => {
  const info = { projectPath: 'C:\\p', projectName: 'p', date: 'today' }
  const skills = [
    { name: 'find-crypto', description: 'Find the cipher.', source: 'bundled' as const },
    { name: 'trace-network', description: 'Follow the traffic.', source: 'user' as const }
  ]

  it('adds the section only with skills, and names the tool that is really offered', () => {
    const without = systemPrompt(info)
    expect(systemPrompt({ ...info, skills: [] })).toBe(without)
    expect(without).not.toContain('## Skills')
    const prompt = systemPrompt({ ...info, skills })
    expect(prompt).toContain('## Skills')
    expect(prompt).toContain('- find-crypto — Find the cipher.')
    expect(prompt).toContain('- trace-network — Follow the traffic.')
    // The name in the prompt is the tool's own name.
    expect(SKILL_TOOL_DEF.function.name).toBe(SKILL_TOOL)
    expect(SKILL_TOOL).toBe('load_skill')
    expect(skillsPromptSection(skills)).toContain(`call ${SKILL_TOOL_DEF.function.name} with its name`)
    expect(skillsPromptSection([])).toBe('')
    expect(TOOL_DEFS.map((t) => t.function.name)).not.toContain(SKILL_TOOL)
    expect(describeStep(SKILL_TOOL, { name: 'find-crypto' })).toBe('Loading the skill "find-crypto"')
  })

  it('offers load_skill and lists the skills only in a task that has skills, with the list read once', async () => {
    const h = await harness([{ content: 'No tools needed.' }, { content: 'Nothing.' }, { content: 'Again.' }], { skills: OK })
    try {
      await h.run('Find the key', { re: h.re({ skills: true }) })
      expect(h.toolNames(0)).toContain(SKILL_TOOL)
      expect(h.system(0)).toContain('- find-crypto — Find the cipher and key in a program.')
      expect(h.system(0)).toContain(`call ${SKILL_TOOL} with its name`)
      // An RE task without skills, and a plain task, have neither.
      await h.run('Find the key', { re: h.re() })
      expect(h.toolNames(1)).not.toContain(SKILL_TOOL)
      expect(h.system(1)).not.toContain('## Skills')
      await h.run('Make a page')
      expect(h.toolNames(2)).not.toContain(SKILL_TOOL)
      expect(h.mock.skillRequests).toEqual(['/v1/re/skills'])
    } finally {
      await h.close()
    }
  })

  it('loads a skill without asking, returns its whole text, and answers an unknown name with the list', async () => {
    const big = 'x'.repeat(64 * 1024 - 100)
    const skills = { offer: true, list: [...LIST, { name: 'big-one', description: 'A very long method.', body: big }] }
    const h = await harness(
      [
        {
          content: 'Loading.',
          toolCalls: [call('load_skill', { name: 'find-crypto' }), call('load_skill', { name: 'nope' }), call('load_skill', {}), call('load_skill', { name: 'big-one' })]
        },
        { content: 'Done.' }
      ],
      { skills }
    )
    try {
      const task = await h.run('Find the key', { re: h.re({ skills: true }) })
      expect(task.outcome).toBe('done')
      expect(h.prompts()).toEqual([])
      const [ok, unknown, missing, bigResult] = h.toolMessages()
      expect(ok).toBe('# Skill: find-crypto\nFind the cipher and key in a program.\n\nStep 1: find the constants.')
      expect(unknown).toBe('There is no skill "nope". Available skills: find-crypto, trace-network, big-one.')
      expect(missing).toBe('A skill name is required. Available skills: find-crypto, trace-network, big-one.')
      // Not cut by any result cap: the whole text reaches the model and the step.
      expect(bigResult).toContain(big)
      expect(bigResult.length).toBeGreaterThan(64 * 1024 - 200)
      expect(task.steps.map((s) => [s.tool, s.status, s.title])).toEqual([
        ['load_skill', 'done', 'Loading the skill "find-crypto"'],
        ['load_skill', 'error', 'Loading the skill "nope"'],
        ['load_skill', 'error', 'Loading a skill'],
        ['load_skill', 'done', 'Loading the skill "big-one"']
      ])
      expect(task.steps[3].output).toContain(big)
    } finally {
      await h.close()
    }
  })

  it('refuses load_skill in a task without skills, like read_pdf when it is not offered', async () => {
    const h = await harness([{ content: 'Trying.', toolCalls: [call('load_skill', { name: 'find-crypto' })] }, { content: 'Done.' }], { skills: OK })
    try {
      const task = await h.run('Find the key', { re: h.re() })
      expect(h.toolMessages()).toEqual(['load_skill is not available in this task.'])
      expect(task.steps[0].status).toBe('error')
      expect(h.mock.skillRequests).toEqual([])
    } finally {
      await h.close()
    }
  })

  it('runs without asking in a batch task and with a rental\'s model', async () => {
    const models: MockOptions['models'] = [
      { id: LOCAL, state: 'loaded', loaded_context_length: 65536 },
      { id: RENTED, state: 'loaded', loaded_context_length: 65536, rental }
    ]
    const h = await harness(
      [
        { content: 'Loading.', toolCalls: [call('load_skill', { name: 'find-crypto' })] },
        { content: 'ANSWER: 42' }
      ],
      { skills: OK, models, settings: { model: RENTED, modelRental: true, approval: 'careful' } }
    )
    try {
      await h.runner.start(h.root, 'rental', h.options({ maxTasks: 1, skills: true }), false, true)
      const run = await h.finished()
      expect(run.items[0].status).toBe('solved')
      expect(h.mock.requests[0].body.model).toBe(RENTED)
      expect(h.prompts()).toEqual([])
      expect(h.toolMessages()[0]).toContain('Step 1: find the constants.')
      expect(h.session.data.tasks[0].steps[0]).toMatchObject({ tool: 'load_skill', status: 'done' })
    } finally {
      await h.close()
    }
  }, 60_000)
})

describe('a task that has skills keeps them', () => {
  it('offers the same tools when the task is run again', async () => {
    const h = await harness([{ content: 'First.' }, { content: 'Second.' }], { skills: OK })
    try {
      const first = await h.run('Find the key', { re: h.re({ skills: true }) })
      const done = h.expectEnd()
      await h.session.redo(first.id)
      const again = await done
      expect(again.id).not.toBe(first.id)
      expect(again.re?.skills).toBe(true)
      expect(h.toolNames(1)).toContain(SKILL_TOOL)
      expect(h.system(1)).toContain('## Skills')
      // And one that had none still has none, although the Suite offers skills now.
      const plain = await h.run('Find another key', { re: h.re() })
      const done2 = h.expectEnd()
      await h.session.redo(plain.id)
      const plainAgain = await done2
      expect(plainAgain.re?.skills).toBeUndefined()
      expect(h.toolNames(3)).not.toContain(SKILL_TOOL)
    } finally {
      await h.close()
    }
  })

  it('goes on without skills in an analyse task when the Suite cannot give them any more, but a practice task fails', async () => {
    const h = await harness([{ content: 'Done.' }])
    try {
      const analyse = await h.run('Find the key', { re: h.re({ skills: true }) })
      expect(analyse.outcome).toBe('done')
      expect(h.toolNames(0)).not.toContain(SKILL_TOOL)
      expect(h.system(0)).not.toContain('## Skills')
      const practice = await h.run('Practice', { re: h.re({ kind: 'practice', skills: true, practice: { taskId: 'xor-1', family: 'xor', tier: 't1' } }) })
      expect(practice.outcome).toBe('error')
      const notice = h.session.data.timeline.flatMap((i) => (i.kind === 'notice' && i.taskId === practice.id ? [i.text] : []))
      expect(notice.join(' ')).toContain(SKILLS_OLD)
      // The model was not asked: nothing ran without skills.
      expect(h.mock.requests.filter((r) => r.body.stream)).toHaveLength(1)
    } finally {
      await h.close()
    }
  })
})
