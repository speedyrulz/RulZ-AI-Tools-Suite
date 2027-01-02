// Guided writing: entry files with lists over several lines, planning near the chapter limit, drafts that stop or fail,
// full round and plan lists, Retry continuity, and a story file that cannot be read.
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { formatEntry, parseEntry } from '../src/shared/frontMatter'
import type { GuidedPlanJob, GuidedSceneResult } from '../src/shared/guided'
import { packStoryContext, storyContextParts } from '../src/shared/guidedPrompts'
import { GUIDED_CONTINUITY_TOO_LONG, GUIDED_REPLY_CUT_WARNING, sceneActions, type GuidedContinuityRecord, type GuidedSceneIndex, type GuidedSceneView } from '../src/shared/guidedScene'
import type { BibleEntry } from '../src/shared/novel'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, planReply, qaReply, seedVersion, until, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)
const indexPath = (p: JobsProject, id: string): string => join(p.sceneDir(id), 'index.json')
const indexOf = (p: JobsProject, id: string): GuidedSceneIndex => JSON.parse(readFileSync(indexPath(p, id), 'utf8')) as GuidedSceneIndex
const shown = { beats: '', pov: null, present: [], targetWords: null }
const ANSWERS = [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }]

async function toPlan(p: JobsProject, sceneId: string): Promise<{ roundId: string; planId: string }> {
  const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'questions', mode: 'first' }))
  const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
  const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'plan', mode: 'answers', submit: { roundId, answers: ANSWERS, extra: '' } }))
  const end = await jobEnd(p.w, pl.id)
  return { roundId, planId: (end.result as { planId: string }).planId }
}

describe('bible entry files', () => {
  const entry = (aliases: string): string => `---\nname: Mara\nkind: character\n${aliases}\nmood: calm\n---\nBody\n`
  const rewritten = (file: string) => {
    const text = formatEntry({ ...parseEntry('mara', file), body: 'New body\n' }, file)
    return { text, entry: parseEntry('mara', text) }
  }

  it('a [ list over more than one line keeps every item when the entry is written again', () => {
    for (const list of ['aliases: [Mar,\n  the ferrywoman]', 'aliases: [Mar, # short\n\n  "the ferrywoman" # long\n  ]', 'aliases:\n  [Mar,\n  the ferrywoman]', 'aliases: [\nMar,\nthe ferrywoman\n]', 'aliases: [Mar,\nthe ferrywoman]']) {
      const file = entry(list)
      expect(parseEntry('mara', file).problems, list).toEqual([])
      const r = rewritten(file)
      expect(r.entry.aliases, list).toEqual(['Mar', 'the ferrywoman'])
      expect(r.text).toContain('mood: calm')
    }
  })

  it('a list that is never closed is reported and keeps its items', () => {
    const file = entry('aliases: [Mar,\n  the ferrywoman')
    expect(parseEntry('mara', file).problems).toHaveLength(1)
    expect(rewritten(file).entry.aliases).toEqual(['Mar', 'the ferrywoman'])
  })

  it('other list forms read as before', () => {
    expect(parseEntry('mara', entry('aliases:\n  - Mar\n  - the ferrywoman')).aliases).toEqual(['Mar', 'the ferrywoman'])
    expect(parseEntry('mara', entry('aliases:')).aliases).toEqual([])
    expect(parseEntry('mara', entry('aliases: Mar')).aliases).toEqual(['Mar'])
  })
})

it('a shortened entry never ends in half an emoji', async () => {
  const entry = { id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: 'a'.repeat(1199) + '\u{1F642}' + 'b'.repeat(50), problems: [] } as BibleEntry
  const p = await packStoryContext(storyContextParts({ overview: null, style: '', entries: [entry] }), (t) => t.length / 4, 10_000)
  expect(p.text).toContain('aaa\u2026')
  expect(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(p.text)).toBe(false)
})

describe('drafts', () => {
  it('a server error in the middle of a beat is the only warning', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed out.', { text: 'The lamp', error: 'The server went away.' }])
    const { planId } = await toPlan(p, p.A.id)
    const end = await jobEnd(p.w, jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown })).id)
    expect(end.warnings).toContain('The server went away.')
    expect(end.warnings).not.toContain(GUIDED_REPLY_CUT_WARNING)
    expect(indexOf(p, p.A.id).versions[0].finish).toBe('stopped')
  })

  it('a stopped draft keeps its model and how many beats it has', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed out.', { text: 'Never sent.', hold }])
    const { planId } = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown }))
    await until(() => p.w.script.requests.length === 4)
    await p.w.call('guided:abort', j.id)
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('stopped')
    const v = indexOf(p, p.A.id).versions[0]
    expect({ modelId: v.modelId, beats: v.beats, finish: v.finish }).toEqual({ modelId: 'm1', beats: { done: 1, of: 3 }, finish: 'stopped' })
  })

  it('Write it again with a damaged plan file writes the beats and sends the place and mood as notes', async () => {
    const p = await jobsProject([qaReply(2), planReply({ where: 'The harbour', mood: 'tense', ending: 'The light goes out.' }), 'One.', 'Two.', 'Three.', 'One.', 'Two.', 'Three.', 'Four.', 'Five.', 'Six.', 'Seven.'])
    const { planId } = await toPlan(p, p.A.id)
    await jobEnd(p.w, jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown })).id)
    const before = p.w.script.requests.length
    writeFileSync(join(p.sceneDir(p.A.id), 'plans', `${planId}.json`), '{ broken')
    await jobEnd(p.w, jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'draft', planId, again: { note: '' } })).id)
    const sent = p.w.script.requests.slice(before).map((r) => JSON.stringify(r.messages))
    expect(sent).toHaveLength(3)
    expect(sent[1]).toContain('Where: The harbour')
    expect(sent[2]).toContain('Ending: The light goes out.')
  })
})

describe('full lists are refused before the model is asked', () => {
  const plans = (ix: GuidedSceneIndex, n: number) => Array.from({ length: n }, (_, i) => ({ id: `p-${String(i).padStart(10, '0')}`, at: ix.plans[0]?.at ?? ix.rounds[0].at, from: 'ai' as const }))
  const rounds = (ix: GuidedSceneIndex, n: number) => Array.from({ length: n }, (_, i) => ({ id: `r-${String(i).padStart(10, '0')}`, at: ix.rounds[0].at, submitted: true }))

  it('60 plans: Redo and Change something', async () => {
    const p = await jobsProject([qaReply(2), planReply(), planReply({ mood: 'calm' }), planReply()])
    const { roundId, planId } = await toPlan(p, p.A.id)
    const ix = indexOf(p, p.A.id)
    writeFileSync(indexPath(p, p.A.id), JSON.stringify({ ...ix, plans: [...plans(ix, 59), ...ix.plans] }, null, 2))
    const n = p.w.script.requests.length
    for (const req of [{ mode: 'redo', roundId, basePlanId: planId }, { mode: 'change', basePlanId: planId, note: 'Darker.' }]) {
      const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', ...req })
      if (r.ok && r.job) await jobEnd(p.w, r.job.id)
      expect(r, req.mode).toMatchObject({ ok: false, error: expect.stringContaining('60 plans') })
    }
    expect(p.w.script.requests).toHaveLength(n)
  })

  it('30 rounds: Ask me more leaves the answers unsent, and Show the scene plan still works', async () => {
    const p = await jobsProject([qaReply(2), planReply(), planReply()])
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
    const ix = indexOf(p, p.A.id)
    writeFileSync(indexPath(p, p.A.id), JSON.stringify({ ...ix, rounds: [...rounds(ix, 29), ...ix.rounds] }, null, 2))
    const submit = { roundId, answers: ANSWERS, extra: '' }
    const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'more', submit })
    if (r.ok && r.job) await jobEnd(p.w, r.job.id)
    expect(r).toMatchObject({ ok: false, error: expect.stringContaining('30 rounds') })
    expect(p.w.script.requests).toHaveLength(1)
    expect(indexOf(p, p.A.id).rounds[29].submitted).toBe(false)
    const plan = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit }))
    expect((await jobEnd(p.w, plan.id)).status).toBe('done')
  })
})

it('a version saved from text that starts with a byte order mark can be approved', async () => {
  const p = await jobsProject([])
  const v = await seedVersion(p, p.A.id, 'Mara rowed.')
  expect(await p.w.call<GuidedSceneResult>('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: '\uFEFFMara rowed out at dawn.' })).toMatchObject({ ok: true })
  const id = indexOf(p, p.A.id).activeVersion as string
  const t = await p.w.call<{ textHash: string; text: string }>('guided:versionText', p.folder, p.A.id, id)
  expect(t.text).toBe('Mara rowed out at dawn.')
  const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: id, textHash: t.textHash })
  expect(r).toMatchObject({ ok: true })
  if (r.ok && r.job) await jobEnd(p.w, r.job.id)
})

it('Retry continuity with a longer context saves what was too long before', async () => {
  let contextLength = 8192
  const m = (id?: string | null) => ({ modelId: id ?? 'm1', instanceId: 'i1', contextLength })
  const p = await jobsProject([json({ summary: 'Mara rows out.' }), json({ newEntities: [] }), json({ changes: [] }), json({ summary: 'The chapter.' })], {}, { models: { list: () => [], ready: (id: string | null) => m(id), ensure: async () => m() } as never })
  const v = await seedVersion(p, p.A.id, 'Mara rowed out at dawn. '.repeat(3000))
  await jobEnd(p.w, jobOf(await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })).id)
  const rec = (): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(p.A.id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
  const retry = async (): Promise<void> => {
    expect(sceneActions(await p.w.call<GuidedSceneView>('guided:scene', p.folder, p.A.id), null)).toContain('retryContinuity')
    await jobEnd(p.w, jobOf(await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'continuity', approvalId: rec().approvalId })).id)
  }
  const tooLong = (): string[] => rec().notes.filter((n) => n.startsWith(GUIDED_CONTINUITY_TOO_LONG))
  expect(rec().status).toBe('failed')
  // The same model again: still too long, each note once.
  await retry()
  expect(rec()).toMatchObject({ status: 'failed', steps: { summary: 'notSaved' } })
  expect(tooLong()).toHaveLength(3)
  expect(p.w.script.requests).toHaveLength(0)
  contextLength = 65536
  await retry()
  expect(rec()).toMatchObject({ status: 'saved', steps: { summary: 'done', entries: 'done', state: 'done' } })
  expect(tooLong()).toEqual([])
})

it('Plan chapters keeps every chapter asked for in a story of 99 chapters', async () => {
  const p = await jobsProject([json({ chapters: Array.from({ length: 5 }, (_, i) => ({ title: `Ch ${i + 1}`, act: 'Act I', summary: `Things ${i + 1}.` })) })])
  await p.w.store.start(p.folder, { planning: 'full', length: 'short' })
  await p.w.novel.outlinePatch(
    p.folder,
    Array.from({ length: 99 }, (_, i) => {
      const n = String(i).padStart(5, '0')
      return [
        { op: 'addChapter' as const, chapterId: `c-long${n}`, sceneId: `s-long${n}`, title: `Part ${i + 1}`, index: null },
        { op: 'setChapter' as const, chapterId: `c-long${n}`, field: 'summary' as const, value: 'Something happens.' }
      ]
    }).flat()
  )
  const job = await p.w.call<GuidedPlanJob>('guided:planJob', { kind: 'planChapters', folder: p.folder, count: 5 })
  const now = async (): Promise<GuidedPlanJob> => (await p.w.call<GuidedPlanJob[]>('guided:planJobs', p.folder)).find((j) => j.id === job.id) as GuidedPlanJob
  for (let i = 0; i < 3000 && ['queued', 'waiting', 'writing'].includes((await now()).status); i++) await new Promise((r) => setTimeout(r, 2))
  expect((await now()).warnings).toEqual([])
  expect((await p.w.store.readPlan(p.folder)).plan?.chapters?.chapters).toHaveLength(5)
})

it('a job says so when the story file with the canon rules cannot be read', async () => {
  const p = await jobsProject([qaReply(2)])
  await p.w.store.start(p.folder, {})
  writeFileSync(join(p.folder, '.rulz', 'guided', 'guided.json'), '{ broken')
  const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
  expect((await jobEnd(p.w, q.id)).warnings).toEqual([expect.stringMatching(/story file is damaged.*The canon rules were not used\./)])
  const a = await p.w.call<{ id: string }>('guided:assist', { folder: p.folder, kind: 'sample', template: 'style', values: {}, note: '' })
  const now = async () => (await p.w.call<{ id: string; status: string; warnings: string[] }[]>('guided:jobs', p.folder)).find((j) => j.id === a.id)
  for (let i = 0; i < 3000 && ['queued', 'waiting', 'writing'].includes((await now())?.status ?? ''); i++) await new Promise((r) => setTimeout(r, 2))
  expect((await now())?.warnings).toContainEqual(expect.stringContaining('The canon rules were not used.'))
})
