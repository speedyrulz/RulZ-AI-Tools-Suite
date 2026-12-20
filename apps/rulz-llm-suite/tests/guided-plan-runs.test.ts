// The planning jobs (src/main/guided/runs.ts + planRuns.ts, docs/guided-writing-design.md 10.3) with a fake chat and a
// real Writing store and guided store on a temp folder (no model, no GPU): the gate and the project are held for the
// whole job and given back on done, error and stop; a job writes only plan.json; unreadable, refused and cut replies
// store nothing; Plan all remaining stores one list at a time, keeps them on Stop and ends after two failures in a row;
// an S1 guided:job listener never gets a plan job.
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import type { GuidedJob, GuidedPlanJob, GuidedSetup } from '../src/shared/guided'
import { chaptersBudget, scenesBudget } from '../src/shared/guidedPlanPrompts'
import type { ChatRequest, StreamEvent } from '../src/shared/types'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore } from '../src/main/novel/store'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

type Reply = string | { chunks: string[]; hold?: Promise<void>; stopReason?: string; error?: string }

function makeChat(reply: (req: ChatRequest, n: number) => Reply) {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  const aborts = new Map<string, () => void>()
  const chat: WritingChat = {
    countText: async (_m, text) => Math.ceil(text.length / 4),
    countTokens: async (_m, messages) => messages.reduce((n, m) => n + Math.ceil(String(m.content).length / 4) + 4, 0),
    start: async (req) => {
      requests.push(req)
      const send = (e: StreamEvent): void => handlers.get(req.requestId)?.(e)
      const r = reply(req, requests.length - 1)
      const spec: Exclude<Reply, string> = typeof r === 'string' ? { chunks: [r] } : r
      for (const c of spec.chunks) send({ type: 'delta', requestId: req.requestId, content: c })
      let stopped = false
      if (spec.hold) await Promise.race([spec.hold, new Promise<void>((res) => aborts.set(req.requestId, () => ((stopped = true), res())))])
      if (spec.error) return send({ type: 'error', requestId: req.requestId, error: spec.error } as StreamEvent)
      send({ type: 'done', requestId: req.requestId, stats: { stopReason: stopped ? 'stopped' : (spec.stopReason ?? 'stop') } } as StreamEvent)
    },
    abort: (id) => aborts.get(id)?.(),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
  return { chat, requests }
}

const CHAPTERS = (n: number) => JSON.stringify({ chapters: Array.from({ length: n }, (_, i) => ({ title: `Ch ${i + 1}`, act: 'Act I', summary: `Things ${i + 1}.` })) })
const SCENES = JSON.stringify({ scenes: [{ title: 'Boarding', beats: 'Mara boards.', pov: 'Mara', present: ['mara', 'Oskar'] }, { title: 'Squall', beats: 'Waves.', pov: 'Nobody Known', present: [] }] })

async function setup(opts: { reply?: (req: ChatRequest, n: number) => Reply; setup?: Partial<GuidedSetup>; guided?: boolean } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-plan-runs-'))
  dirs.push(base)
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Date.now()}`)),
    emit: () => undefined,
    watch: false
  })
  const st = await novel.createProject('Lantern')
  const folder = st.folder
  writeFileSync(join(folder, 'bible', 'mara.md'), '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n')
  writeFileSync(join(folder, 'bible', 'story-overview.md'), '---\nname: Story overview\nkind: lore\n---\n## Premise\nA keeper guards a lamp.\n\n## Ending\nHow it ends: I know the ending.\nThe lamp goes out.\n')
  const guided = new GuidedStore()
  if (opts.guided !== false) await guided.start(folder, { planning: 'full', length: 'short', ...opts.setup })
  const c = makeChat(opts.reply ?? (() => CHAPTERS(3)))
  const gate = new ModelGate()
  const jobs: GuidedJob[] = []
  const planJobs: GuidedPlanJob[] = []
  let n = 0
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: c.chat,
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 16384 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 16384 }) },
    gate,
    guided,
    emit: (j) => jobs.push(j),
    emitPlan: (j) => planJobs.push(j),
    newId: () => `id${++n}`,
    throttleMs: 0
  })
  const plan = async () => (await guided.readPlan(folder)).plan
  const outlineText = () => readFileSync(join(folder, 'outline.json'), 'utf8')
  return { ...c, novel, folder, guided, runs, gate, jobs, planJobs, plan, outlineText }
}

async function finished(runs: GuidedRuns, folder: string, jobId: string): Promise<GuidedPlanJob> {
  for (let i = 0; i < 3000; i++) {
    const j = runs.planList(folder).find((x) => x.id === jobId)
    if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return j
    await new Promise((r) => setTimeout(r, 2))
  }
  throw new Error('the job did not finish')
}

async function waitFor(cond: () => boolean): Promise<void> {
  for (let i = 0; i < 3000 && !cond(); i++) await new Promise((r) => setTimeout(r, 2))
  if (!cond()) throw new Error('condition not met')
}

/** Three planned chapters (synopses, one blank scene each), as Plan chapters + Accept would leave them. */
async function threeChapters(t: Awaited<ReturnType<typeof setup>>): Promise<string[]> {
  const st = await t.novel.projectState(t.folder)
  const ids = ['c-one0001', 'c-two0002', 'c-thr0003']
  await t.novel.outlinePatch(t.folder, [
    ...ids.flatMap((id, i) => [
      { op: 'addChapter' as const, chapterId: id, sceneId: `s-${id.slice(2)}`, title: `Part ${i + 1}`, index: null },
      { op: 'setChapter' as const, chapterId: id, field: 'summary' as const, value: `What happens in part ${i + 1}.` }
    ]),
    { op: 'removeBlankChapter', chapterId: st.outline.chapters[0].id }
  ])
  return ids
}

describe('Plan chapters', () => {
  it('holds the gate and the project for the whole job, sends one schema request with thinking off, writes only plan.json', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const t = await setup({ reply: () => ({ chunks: [CHAPTERS(3)], hold }) })
    const before = t.outlineText()
    const job = await t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: 'Dark.' })
    expect(job).toMatchObject({ kind: 'planChapters', status: 'queued', chapterId: null })
    expect(t.gate.heldBy()).toBe(`guided:${job.id}`)
    await waitFor(() => t.requests.length === 1)
    expect(t.novel.ownersOf(t.folder)).toContain(`job:${job.id}`)
    const req = t.requests[0]
    expect(req.resumeKey).toMatch(/^writing:./)
    expect(req.sampling.thinking).toBe('off')
    expect(JSON.parse(req.sampling.jsonSchema).required).toEqual(['chapters'])
    // The count comes from the story size (short: 3 chapters).
    expect(req.sampling.maxTokens).toBe(chaptersBudget(3))
    expect(String(req.messages[1].content)).toContain('Outline 3 chapters')
    expect(String(req.messages[1].content)).toContain('Plan the whole story from beginning to end.')
    expect(String(req.messages[1].content)).toContain('The story ends like this: The lamp goes out.')
    expect(String(req.messages[1].content)).toContain('A ferrywoman.')
    release()
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('done')
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder)).not.toContain(`job:${job.id}`)
    const plan = await t.plan()
    expect(plan?.chapters?.chapters.map((c) => c.title)).toEqual(['Ch 1', 'Ch 2', 'Ch 3'])
    expect(plan?.chapters?.chapters[0].key).toMatch(/^c-/)
    expect(plan?.chapters?.chapters[0].sceneKey).toMatch(/^s-/)
    expect(plan?.chapters?.basisChapterIds).toHaveLength(1)
    expect(done.proposalIds).toEqual([plan?.chapters?.id])
    expect(t.outlineText()).toBe(before)
    // An S1 listener never got the plan job.
    expect(t.jobs).toEqual([])
    expect(t.planJobs.some((j) => j.id === job.id && j.status === 'done')).toBe(true)
    expect(t.runs.list(t.folder)).toEqual([])
  })

  it('cuts a reply over count + 2 with a warning; an explicit count is used for that run', async () => {
    const t = await setup({ reply: () => CHAPTERS(9) })
    const job = await t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: 5, note: '' })
    const done = await finished(t.runs, t.folder, job.id)
    expect(t.requests[0].sampling.maxTokens).toBe(chaptersBudget(5))
    expect(done.warnings.join(' ')).toContain('the first 7 were kept')
    expect((await t.plan())?.chapters?.chapters).toHaveLength(7)
  })

  it('an unreadable, refused or cut reply ends in error, keeps the raw text and stores nothing', async () => {
    const cases: [Reply, RegExp][] = [
      ['{"chapters": "nope"}', /wrong shape/],
      ["I'm sorry, but I can't plan this.", /declined to plan this/],
      [{ chunks: ['{"chapters": [{"title": "A"'], stopReason: 'length' }, /cut off at its limit/],
      [{ chunks: [], error: 'The server stopped.' }, /server stopped/]
    ]
    for (const [reply, error] of cases) {
      const t = await setup({ reply: () => reply })
      const job = await t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })
      const done = await finished(t.runs, t.folder, job.id)
      expect(done.status).toBe('error')
      expect(done.error).toMatch(error)
      expect(await t.plan()).toEqual(expect.objectContaining({ chapters: null, rev: 0 }))
      expect(t.gate.heldBy()).toBeNull()
      expect(t.novel.ownersOf(t.folder).some((o) => o.startsWith('job:'))).toBe(false)
    }
  })

  it('Stop ends a single-request job stopped, stores nothing and gives everything back', async () => {
    const t = await setup({ reply: () => ({ chunks: ['{"chap'], hold: new Promise(() => undefined) }) })
    const job = await t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })
    await waitFor(() => t.requests.length === 1)
    t.runs.abort(job.id)
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('stopped')
    expect((await t.plan())?.rev).toBe(0)
    expect(t.gate.heldBy()).toBeNull()
    expect(t.novel.ownersOf(t.folder).some((o) => o.startsWith('job:'))).toBe(false)
  })

  it('is refused before the gate: not a guided story, a damaged plan, a busy model', async () => {
    const t = await setup({ guided: false })
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })).rejects.toThrow('not a guided story')
    await t.guided.start(t.folder, {})
    writeFileSync(join(t.folder, '.rulz', 'guided', 'plan.json'), '{ broken')
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })).rejects.toThrow('The plan file is damaged')
    expect(readFileSync(join(t.folder, '.rulz', 'guided', 'plan.json'), 'utf8')).toBe('{ broken')
    rmSync(join(t.folder, '.rulz', 'guided', 'plan.json'))
    const other = t.gate.take('adventure:x')
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, note: '' })).rejects.toThrow('Try again when it has finished.')
    if (typeof other !== 'string') other()
    await expect(t.runs.planJob({ kind: 'planChapters', folder: t.folder, count: 101, note: '' })).rejects.toThrow('from 1 to 100')
    await expect(t.runs.planJob({ kind: 'redoChapter', folder: t.folder, chapterId: 'c-x', note: '' })).rejects.toThrow('note')
    expect(t.requests).toHaveLength(0)
  })
})

describe('Plan scenes and Redo', () => {
  it('stores a scene list with the basis, the names resolved and the missing ones kept', async () => {
    const t = await setup({ reply: () => SCENES, setup: { wordsPerScene: 900 } })
    const [c1] = await threeChapters(t)
    // A typed scene the list will replace.
    await t.novel.outlinePatch(t.folder, [{ op: 'setScene', sceneId: 's-one0001', field: 'beats', value: 'My own beats.' }])
    const job = await t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: c1, note: '' })
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('done')
    expect(t.requests[0].sampling.maxTokens).toBe(scenesBudget(2))
    expect(String(t.requests[0].messages[1].content)).toContain('Plan only chapter 1: Part 1.')
    const p = (await t.plan())?.scenes[0]
    expect(p).toMatchObject({ chapterId: c1, basis: { sceneIds: ['s-one0001'] }, replace: ['s-one0001'], replaceBasis: [{ id: 's-one0001', title: 'Scene 1', beats: 'My own beats.' }], usedPending: [], staleBasis: null })
    // The whole scene as planned, but its file name.
    const typed = (await t.novel.projectState(t.folder)).outline.chapters[0].scenes[0]
    const { file: _file, ...fields } = typed
    expect(p?.replaceBasis).toEqual([fields])
    expect(p?.scenes[0]).toMatchObject({ title: 'Boarding', pov: 'mara', present: ['mara'], missingPov: null, missingPresent: ['Oskar'], targetWords: 900 })
    expect(p?.scenes[1]).toMatchObject({ pov: null, missingPov: 'Nobody Known' })
  })

  it('a new list for a chapter replaces its pending one; a redo stores one proposal for that chapter', async () => {
    const t = await setup({ reply: (req) => (String(req.messages[1].content).includes('again') ? CHAPTERS(1) : SCENES) })
    const [c1] = await threeChapters(t)
    for (let i = 0; i < 2; i++) await finished(t.runs, t.folder, (await t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: c1, count: 2, note: '' })).id)
    expect((await t.plan())?.scenes).toHaveLength(1)
    const redo = await finished(t.runs, t.folder, (await t.runs.planJob({ kind: 'redoChapter', folder: t.folder, chapterId: c1, note: 'Shorter.' })).id)
    expect(redo.status).toBe('done')
    expect(String(t.requests[2].messages[1].content)).toContain('Chapter 1: Part 1 (write this one again)')
    const plan = await t.plan()
    expect(plan?.redo).toHaveLength(1)
    expect(plan?.redo[0]).toMatchObject({ chapterId: c1, basis: { title: 'Part 1', act: '', summary: 'What happens in part 1.' }, chapter: { title: 'Ch 1' } })
  })

  it('refuses a chapter with written scenes', async () => {
    const t = await setup({ reply: () => SCENES })
    const [c1] = await threeChapters(t)
    const st = await t.novel.projectState(t.folder)
    writeFileSync(join(t.folder, 'manuscript', st.outline.chapters[0].scenes[0].file), 'Some words here.')
    await expect(t.runs.planJob({ kind: 'planScenes', folder: t.folder, chapterId: c1, note: '' })).rejects.toThrow('Chapter 1 already has written scenes; plan the rest in the Editor.')
    await expect(t.runs.planJob({ kind: 'redoChapter', folder: t.folder, chapterId: c1, note: 'x' })).rejects.toThrow('already has written scenes')
  })
})

describe('Plan all remaining', () => {
  it('stores one list per chapter as it goes; a later prompt sees the earlier pending lists', async () => {
    const t = await setup({ reply: () => SCENES })
    const ids = await threeChapters(t)
    const job = await t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })
    expect(job.progress).toEqual({ done: 0, of: 3, chapterId: ids[0] })
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('done')
    expect(done.proposalIds).toHaveLength(3)
    const plan = await t.plan()
    expect(plan?.scenes.map((p) => p.chapterId)).toEqual(ids)
    expect(plan?.rev).toBe(3)
    expect(String(t.requests[2].messages[1].content)).toContain('### Chapter 2: Part 2 - scene list (waiting for approval)\n- Boarding: Mara boards.')
    expect(plan?.scenes[2].usedPending).toEqual([plan?.scenes[0].id, plan?.scenes[1].id])
  })

  it('Stop keeps the lists stored before it; a rerun skips planned and pending chapters', async () => {
    let gate2: () => void = () => undefined
    const t = await setup({ reply: (_req, n) => (n === 1 ? { chunks: ['{"sc'], hold: new Promise<void>((r) => (gate2 = r)) } : SCENES) })
    const ids = await threeChapters(t)
    const job = await t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })
    await waitFor(() => t.requests.length === 2)
    t.runs.abort(job.id)
    gate2()
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('stopped')
    expect((await t.plan())?.scenes.map((p) => p.chapterId)).toEqual([ids[0]])
    expect(t.gate.heldBy()).toBeNull()
    const again = await t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })
    expect(again.progress).toEqual({ done: 0, of: 2, chapterId: ids[1] })
    await finished(t.runs, t.folder, again.id)
    expect((await t.plan())?.scenes.map((p) => p.chapterId)).toEqual(ids)
    await expect(t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })).rejects.toThrow('Every chapter already')
  })

  it('a failed chapter is listed and the run goes on; two failures in a row end it in error, keeping earlier lists', async () => {
    const one = await setup({ reply: (_req, n) => (n === 1 ? 'not json' : SCENES) })
    const ids = await threeChapters(one)
    const r1 = await finished(one.runs, one.folder, (await one.runs.planJob({ kind: 'planAll', folder: one.folder, note: '' })).id)
    expect(r1.status).toBe('done')
    expect(r1.failed).toEqual([{ chapterId: ids[1], error: 'The reply is not valid JSON.', raw: 'not json' }])
    expect((await one.plan())?.scenes.map((p) => p.chapterId)).toEqual([ids[0], ids[2]])

    const two = await setup({ reply: (_req, n) => (n === 0 ? SCENES : 'not json') })
    const ids2 = await threeChapters(two)
    const r2 = await finished(two.runs, two.folder, (await two.runs.planJob({ kind: 'planAll', folder: two.folder, note: '' })).id)
    expect(r2.status).toBe('error')
    expect(r2.error).toContain('Two chapters in a row')
    expect(r2.failed.map((f) => f.chapterId)).toEqual([ids2[1], ids2[2]])
    expect((await two.plan())?.scenes.map((p) => p.chapterId)).toEqual([ids2[0]])
    expect(two.gate.heldBy()).toBeNull()
  })

  it('is only for Everything up front', async () => {
    const t = await setup({ setup: { planning: 'chapters' } })
    await threeChapters(t)
    await expect(t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })).rejects.toThrow('everything up front')
  })
})

describe('Story check', () => {
  it('stores at most 10 findings with their Open targets; unknown places get none', async () => {
    const findings = [
      { kind: 'gap', text: 'Mara has no goal.', where: 'Mara' },
      { kind: 'contradiction', text: 'Part 2 undoes part 1.', where: 'chapter 2' },
      { kind: 'gap', text: 'Where is it?', where: 'the moon' },
      ...Array.from({ length: 10 }, (_, i) => ({ kind: 'gap', text: `More ${i}`, where: 'overview' }))
    ]
    const t = await setup({ reply: () => JSON.stringify({ findings }) })
    const ids = await threeChapters(t)
    const done = await finished(t.runs, t.folder, (await t.runs.planJob({ kind: 'storyCheck', folder: t.folder })).id)
    expect(done.status).toBe('done')
    expect(t.requests[0].sampling.maxTokens).toBe(2048)
    const check = (await t.plan())?.check
    expect(check?.findings).toHaveLength(10)
    expect(check?.findings[0].open).toEqual({ kind: 'wizard', template: 'character', entryId: 'mara', fieldId: null })
    expect(check?.findings[1].open).toEqual({ kind: 'chapter', chapterId: ids[1], action: null })
    expect(check?.findings[2].open).toBeNull()
    expect(done.proposalIds).toEqual([check?.id])
  })
})
