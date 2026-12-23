// Audit: Plan all remaining and the warnings stored with each scene list (src/main/guided/planRuns.ts).
import { mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import type { GuidedJob, GuidedPlanJob, GuidedSetup } from '../src/shared/guided'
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
  const c = makeChat(opts.reply ?? (() => SCENES))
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
  return { ...c, novel, folder, guided, runs, gate, jobs, planJobs, plan }
}

async function finished(runs: GuidedRuns, folder: string, jobId: string): Promise<GuidedPlanJob> {
  for (let i = 0; i < 3000; i++) {
    const j = runs.planList(folder).find((x) => x.id === jobId)
    if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return j
    await new Promise((r) => setTimeout(r, 2))
  }
  throw new Error('the job did not finish')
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

describe('Plan all remaining: the warnings of each list', () => {
  it("a list holds its own chapter's warnings, not those of the chapters planned before it", async () => {
    // The replies of chapters 1 and 3 have a title over the limit (cut, with a warning); chapter 2's is clean.
    const long = JSON.stringify({ scenes: [{ title: 'T'.repeat(2000), beats: 'Mara boards.', pov: 'Mara', present: [] }, { title: 'Squall', beats: 'Waves.', pov: 'Mara', present: [] }] })
    const t = await setup({ reply: (_req, n) => (n !== 1 ? long : SCENES) })
    const ids = await threeChapters(t)
    const job = await t.runs.planJob({ kind: 'planAll', folder: t.folder, note: '' })
    const done = await finished(t.runs, t.folder, job.id)
    expect(done.status).toBe('done')
    const scenes = (await t.plan())?.scenes ?? []
    const cut = (id: string): string[] => (scenes.find((x) => x.chapterId === id)?.warnings ?? []).filter((w) => w.includes('was cut'))
    expect(cut(ids[0])).toHaveLength(1)
    expect(cut(ids[1])).toEqual([])
    expect(cut(ids[2])).toHaveLength(1)
    // The job itself names it once.
    expect(done.warnings.filter((w) => w.includes('was cut'))).toHaveLength(1)
  })
})
