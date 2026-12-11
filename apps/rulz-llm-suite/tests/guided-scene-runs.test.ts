// S3 engine phase 2: the scene jobs (src/main/guided/sceneRuns.ts; design 11.3, 11.4): events and streaming, Q&A and
// retry, the plan, the draft beat by beat, Stop, refusals and cut replies, load failures, the model lock, catch-up.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_REPLY_CUT_WARNING, type GuidedSceneIndex, type GuidedSceneView } from '../src/shared/guidedScene'
import { GUIDED_CUT_OFF, GUIDED_DECLINED } from '../src/shared/guidedScenePrompts'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, planReply, qaReply, seedVersion, until, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)

const indexOf = (p: JobsProject, id: string): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(id), 'index.json'), 'utf8')) as GuidedSceneIndex
const view = (p: JobsProject, id: string): Promise<GuidedSceneView> => p.w.call<GuidedSceneView>('guided:scene', p.folder, id)

/** Questions, then answers, then the plan: the scene at the plan step. */
async function toPlan(p: JobsProject, sceneId: string): Promise<{ roundId: string; planId: string }> {
  const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'questions', mode: 'first' }))
  const qEnd = await jobEnd(p.w, q.id)
  expect(qEnd.status).toBe('done')
  const roundId = (qEnd.result as { roundId: string }).roundId
  const pl = jobOf(
    await p.w.call('guided:sceneJob', { folder: p.folder, sceneId, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }], extra: '' } })
  )
  const pEnd = await jobEnd(p.w, pl.id)
  expect(pEnd.status, JSON.stringify(pEnd)).toBe('done')
  return { roundId, planId: (pEnd.result as { planId: string }).planId }
}

describe('Questions and the plan (11.4)', () => {
  it('runs questions as a job: events queued to done, the round stored, the 11.4 budget and schema', async () => {
    const p = await jobsProject([qaReply(2)])
    const r = await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' })
    const j = jobOf(r)
    expect(j.kind).toBe('questions')
    const end = await jobEnd(p.w, j.id)
    expect(end.status).toBe('done')
    const statuses = p.w.jobEvents.filter((e) => e.id === j.id).map((e) => e.status)
    expect(statuses[0]).toBe('queued')
    expect(statuses).toContain('writing')
    const req = p.w.script.requests[0] as unknown as { sampling: { maxTokens: number; jsonSchema: string } }
    expect(JSON.stringify(req)).toContain('Ask up to 5 questions')
    expect(req.sampling.maxTokens).toBe(1536)
    expect(JSON.parse(req.sampling.jsonSchema).properties.questions.maxItems).toBe(5)
    const ix = indexOf(p, p.A.id)
    expect(ix.step).toBe('questions')
    expect(ix.rounds).toHaveLength(1)
    // The job is over: the scene is not busy any more, and the gate is free.
    expect(p.w.busy.busy(p.folder, p.A.id)).toBeNull()
    expect(p.w.gate.busyReason()).toBeNull()
  })

  it('makes the plan from the answers; names not in the bible are kept as missing, with a warning', async () => {
    const p = await jobsProject([qaReply(2), planReply()])
    const { planId } = await toPlan(p, p.A.id)
    const v = await view(p, p.A.id)
    expect(v.index?.step).toBe('plan')
    expect(v.plan?.id).toBe(planId)
    expect(v.plan?.plan.pov).toBe(p.mara.id)
    expect(v.plan?.plan.missingPresent).toEqual(['Oskar'])
    expect(v.plan?.warnings).toContain('Not in the story bible: Oskar')
    // The model's length is ignored: no scene target and no guided story, so the plan keeps a valid length.
    expect(v.plan?.plan.targetWords).toBeGreaterThanOrEqual(300)
    expect(v.rounds[0].submittedFor).toBe('plan')
  })

  it('a refusal ends the job with the declined message and the raw reply; nothing is stored', async () => {
    const p = await jobsProject(["I'm sorry, but I can't help with that."])
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const end = await jobEnd(p.w, j.id)
    expect(end.status).toBe('error')
    expect(end.error).toBe(GUIDED_DECLINED.questions)
    expect(end.raw).toContain("can't help")
    expect(indexOf(p, p.A.id).rounds).toHaveLength(0)
  })

  it('a cut structured reply ends the job as cut off', async () => {
    const p = await jobsProject([{ text: '{"recap": "Mara', stopReason: 'length' }])
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const end = await jobEnd(p.w, j.id)
    expect(end.error).toBe(GUIDED_CUT_OFF)
  })

  it('Retry after answers were sent follows what they were sent for (submittedFor)', async () => {
    // The plan reply fails: answers were sent for the plan, so Retry asks for the plan again.
    const p = await jobsProject([qaReply(2), 'not json', planReply()])
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const roundId = ((await jobEnd(p.w, q.id)).result as { roundId: string }).roundId
    const bad = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'blank' }, { kind: 'blank' }], extra: '' } }))
    expect((await jobEnd(p.w, bad.id)).status).toBe('error')
    // The questions screen's retry (kind questions) still retries the plan.
    const retry = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'retry', roundId }))
    expect(retry.kind).toBe('plan')
    expect((await jobEnd(p.w, retry.id)).status).toBe('done')
    expect(indexOf(p, p.A.id).step).toBe('plan')
  })

  it('Ask me more from the plan step with the same answers stores no new round; the step goes back to questions', async () => {
    const p = await jobsProject([qaReply(2), planReply(), qaReply(1)])
    const { roundId } = await toPlan(p, p.A.id)
    const before = indexOf(p, p.A.id).rounds.length
    const more = jobOf(
      await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'more', submit: { roundId, answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }], extra: '', asNewRound: true } })
    )
    expect((await jobEnd(p.w, more.id)).status).toBe('done')
    const ix = indexOf(p, p.A.id)
    expect(ix.rounds).toHaveLength(before + 1) // only the new questions' round
    expect(ix.step).toBe('questions')
    expect(ix.plans).toHaveLength(1)
  })
})

describe('The draft (11.3, 11.4)', () => {
  it('writes beat by beat: draftScene, then continue with the text so far; streams in order; makes the version', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed into the grey.', 'The lamp was dark.', 'Oskar was waiting.'])
    const { planId } = await toPlan(p, p.A.id)
    const r = await p.w.call<GuidedSceneResult>('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } })
    const j = jobOf(r)
    expect(j.kind).toBe('draft')
    const end = await jobEnd(p.w, j.id)
    expect(end.status, JSON.stringify(end)).toBe('done')
    expect(p.w.script.requests).toHaveLength(5)
    const last = JSON.stringify(p.w.script.requests[4].messages)
    expect(last).toContain('The lamp was dark.')
    // The stream parts follow each other with no gap or overlap.
    const parts = p.w.jobEvents.filter((e) => e.id === j.id && e.stream).map((e) => e.stream!)
    let at = 0
    let text = ''
    for (const s of parts) {
      expect(s.from).toBe(at)
      at += s.text.length
      text += s.text
    }
    expect(text).toBe('Mara rowed into the grey.\n\nThe lamp was dark.\n\nOskar was waiting.')
    const ix = indexOf(p, p.A.id)
    expect(ix.step).toBe('review')
    expect(ix.versions[0].beats).toEqual({ done: 3, of: 3 })
    expect(ix.planSaved?.planId).toBe(planId)
    const vt = await p.w.call<{ text: string; live: boolean }>('guided:versionText', p.folder, p.A.id, ix.versions[0].id)
    expect(vt).toMatchObject({ text, live: false })
    expect(readdirSync(join(p.sceneDir(p.A.id), 'versions')).some((f) => f.endsWith('.part'))).toBe(false)
  })

  it('Stop mid-draft keeps what was written as a stopped version; versionText answers live while it streams', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([qaReply(2), planReply(), { text: 'Mara rowed into the grey and kept on rowing.', chunks: 2 }, { text: 'Never sent.', hold }])
    const { planId } = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    await until(() => p.w.script.requests.length === 4)
    const live = await p.w.call<{ text: string; live: boolean }>('guided:versionText', p.folder, p.A.id, j.versionId, 0)
    expect(live.live).toBe(true)
    expect(live.text).toContain('Mara rowed')
    // A changing call on the scene is refused while the job runs.
    const busy = await p.w.call<GuidedSceneResult>('guided:backToPlan', { folder: p.folder, sceneId: p.A.id, versionId: null })
    expect(busy).toMatchObject({ ok: false, reason: 'busy' })
    await p.w.call('guided:abort', j.id)
    release()
    const end = await jobEnd(p.w, j.id)
    expect(end.status).toBe('stopped')
    const ix = indexOf(p, p.A.id)
    expect(ix.step).toBe('review')
    expect(ix.versions[0].finish).toBe('stopped')
    expect(p.w.gate.busyReason()).toBeNull()
  })

  it('a cut prose reply becomes a stopped version with the cut warning', async () => {
    const p = await jobsProject([qaReply(2), planReply(), { text: 'Mara rowed', stopReason: 'length' }])
    const { planId } = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    const end = await jobEnd(p.w, j.id)
    expect(end.warnings).toContain(GUIDED_REPLY_CUT_WARNING)
    expect(indexOf(p, p.A.id).versions[0].finish).toBe('stopped')
  })
})

describe('Models and the lock (11.4)', () => {
  it('a model that fails to load ends the job with the load message and frees the gate', async () => {
    const p = await jobsProject([])
    await p.w.novel.projectPatch(p.folder, { modelId: 'm1' })
    p.w.models.loaded = false
    p.w.models.ensure = async () => {
      throw new Error('Out of memory.')
    }
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const end = await jobEnd(p.w, j.id)
    expect(end.status).toBe('error')
    expect(end.error).toContain('Out of memory')
    expect(p.w.gate.busyReason()).toBeNull()
    expect(p.w.jobEvents.filter((e) => e.id === j.id).map((e) => e.status)).toContain('waiting')
  })

  it('Stop during a load ends the job stopped once the load returns; nothing is asked', async () => {
    const p = await jobsProject([qaReply(2)])
    await p.w.novel.projectPatch(p.folder, { modelId: 'm1' })
    p.w.models.loaded = false
    let done: () => void = () => undefined
    const loaded = new Promise<void>((r) => (done = r))
    p.w.models.ensure = async () => {
      await loaded
      return { modelId: 'm1', instanceId: 'i1', contextLength: 32768 }
    }
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    await until(() => p.w.jobEvents.some((e) => e.id === j.id && e.status === 'waiting'))
    await p.w.call('guided:abort', j.id)
    done()
    expect((await jobEnd(p.w, j.id)).status).toBe('stopped')
    expect(p.w.script.requests).toHaveLength(0)
  })

  it('refuses a job while another holds the model (a chat action in the gap)', async () => {
    const p = await jobsProject([qaReply(2)])
    const release = p.w.gate.take('chat:1')
    expect(typeof release).toBe('function')
    const r = await p.w.call<GuidedSceneResult>('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' })
    expect(r).toMatchObject({ ok: false, reason: 'busy' })
    expect(p.w.busy.busy(p.folder, p.A.id)).toBeNull()
    ;(release as () => void)()
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
  })

  it('a scene with a running job cannot be deleted from the outline', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([{ text: qaReply(1), hold }])
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.B.id, kind: 'questions', mode: 'first' }))
    await expect(p.w.novel.deleteScene(p.folder, p.B.id)).rejects.toThrow()
    release()
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
  })

  it('lists the jobs of a project; dismiss forgets an ended one', async () => {
    const p = await jobsProject([qaReply(1)])
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    await jobEnd(p.w, j.id)
    expect((await p.w.call<unknown[]>('guided:sceneJobs', p.folder)).length).toBe(1)
    await p.w.call('guided:dismiss', j.id)
    expect((await p.w.call<unknown[]>('guided:sceneJobs', p.folder)).length).toBe(0)
  })
})

describe('Tracked changes (11.4)', () => {
  it('stores a whole-scene change, dropping edits that change nothing', async () => {
    const text = 'One.\n\nTwo.\n\nThree.'
    const p = await jobsProject([json({ changes: [{ paragraph: 1, newText: 'One.' }, { paragraph: 2, newText: 'Deux.' }] })])
    const { seedVersion } = await import('./helpers/guidedJobs')
    const v = await seedVersion(p, p.A.id, text)
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'whole', note: 'French' }))
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const vw = await view(p, p.A.id)
    expect(vw.change?.edits).toEqual([{ paragraph: 1, from: 6, to: 10, newText: 'Deux.' }])
  })
})

describe('Retry, Skip and errors (advisor review)', () => {
  it('Ask me more from the plan step marks the answers as sent for questions, so Retry asks for questions', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'not json', qaReply(1)])
    const { roundId } = await toPlan(p, p.A.id)
    const more = jobOf(
      await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'more', submit: { roundId, answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }], extra: '', asNewRound: true } })
    )
    expect((await jobEnd(p.w, more.id)).status).toBe('error')
    expect((await view(p, p.A.id)).rounds.find((r) => r.id === roundId)?.submittedFor).toBe('questions')
    const retry = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'retry', roundId, basePlanId: null }))
    expect(retry.kind).toBe('questions')
    expect((await jobEnd(p.w, retry.id)).status).toBe('done')
  })

  it('a failed Skip leaves the scene fresh (Skip again); Redo of a plan made with no round sends roundId null', async () => {
    const p = await jobsProject(['not json', planReply(), planReply({ mood: 'calm' })])
    const skip = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'skip' }))
    expect((await jobEnd(p.w, skip.id)).status).toBe('error')
    const again = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'skip' }))
    const planId = ((await jobEnd(p.w, again.id)).result as { planId: string }).planId
    const redo = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'redo', roundId: null, basePlanId: planId }))
    expect((await jobEnd(p.w, redo.id)).status).toBe('done')
    const ix = indexOf(p, p.A.id)
    expect(ix.step).toBe('plan')
    expect(ix.plans).toHaveLength(2)
    expect(JSON.stringify(p.w.script.requests[2].messages)).toContain('No questions were asked')
  })

  it('a beat that fails after some text keeps the text as a stopped version', async () => {
    const p = await jobsProject([qaReply(2), planReply(), 'Mara rowed out.', { text: 'The lamp', error: 'The server went away.' }])
    const { planId } = await toPlan(p, p.A.id)
    const j = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    const end = await jobEnd(p.w, j.id)
    expect(end.warnings).toContain('The server went away.')
    const ix = indexOf(p, p.A.id)
    expect(ix.versions[0].finish).toBe('stopped')
    expect(ix.versions[0].beats).toEqual({ done: 2, of: 3 })
  })
})

describe('then: the next scene after continuity (11.4)', () => {
  it('with automatic questions on, continuity starts the next scene\'s questions under the same gate', async () => {
    const p = await jobsProject([json({ summary: 'Sum.' }), json({ newEntities: [] }), json({ changes: [] }), qaReply(1)])
    await p.w.call('guided:start', p.folder, { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, autoQuestions: true })
    const { seedVersion } = await import('./helpers/guidedJobs')
    const v = await seedVersion(p, p.A.id, 'Mara rowed out at dawn.')
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
    const cont = jobOf(r)
    expect(cont.then).toEqual({ kind: 'questions', sceneId: p.B.id })
    await jobEnd(p.w, cont.id)
    await until(() => p.w.jobEvents.some((e) => e.sceneId === p.B.id && e.kind === 'questions' && e.status === 'done'))
    expect(indexOf(p, p.B.id).rounds).toHaveLength(1)
    // Every holder of the gate was a guided job, and it is free at the end.
    expect(p.w.gate.busyReason()).toBeNull()
  })
})

// ---- S4 (docs/guided-writing-design.md 12.1, 12.2): questions per round, skip questions and the plan `then`

const s4Setup = (over: Record<string, unknown> = {}) => ({ planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...over })

describe('S4: questionsPerRound and skipQuestions', () => {
  for (const n of [1, 8]) {
    it(`questionsPerRound ${n}: the task, the schema, the reply budget and the round`, async () => {
      const p = await jobsProject([qaReply(n)])
      await p.w.call('guided:start', p.folder, s4Setup({ questionsPerRound: n }))
      const end = await jobEnd(p.w, jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' })).id)
      expect(end.status, JSON.stringify(end)).toBe('done')
      const req = p.w.script.requests[0] as unknown as { sampling: { maxTokens: number; jsonSchema: string } }
      expect(JSON.stringify(req)).toContain(`Ask up to ${n} questions`)
      expect(req.sampling.maxTokens).toBe(1536 + 256 * Math.max(0, n - 5))
      expect(JSON.parse(req.sampling.jsonSchema).properties.questions.maxItems).toBe(n)
      expect(indexOf(p, p.A.id).rounds).toHaveLength(1)
      const v = await view(p, p.A.id)
      expect(v.rounds[0].questions).toHaveLength(n)
    })
  }

  it('skipQuestions: Start this scene makes the plan straight away, with no questions request', async () => {
    const p = await jobsProject([planReply()])
    await p.w.call('guided:start', p.folder, s4Setup({ skipQuestions: true }))
    const j = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect(j.kind).toBe('plan')
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    const ix = indexOf(p, p.A.id)
    expect(ix).toMatchObject({ step: 'plan' })
    expect(ix.rounds).toHaveLength(0)
    expect(JSON.stringify(p.w.script.requests[0])).not.toContain('Ask up to')
  })

  it('skipQuestions × autoQuestions: the next scene gets the plan as `then`; autoQuestions off gives none', async () => {
    const sum = json({ summary: 'S.' })
    const p = await jobsProject([sum, json({ newEntities: [] }), json({ changes: [] }), planReply()])
    await p.w.call('guided:start', p.folder, s4Setup({ skipQuestions: true }))
    const v = await seedVersion(p, p.A.id, 'Mara rowed out at dawn.')
    const j = jobOf(await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash }))
    expect(j.then).toEqual({ kind: 'plan', sceneId: p.B.id })
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    await until(() => p.w.jobEvents.some((e) => e.sceneId === p.B.id && e.kind === 'plan' && e.status === 'done'))
    expect(indexOf(p, p.B.id)).toMatchObject({ step: 'plan' })
    expect(indexOf(p, p.B.id).rounds).toHaveLength(0)

    const q = await jobsProject([sum, json({ newEntities: [] }), json({ changes: [] })])
    await q.w.call('guided:start', q.folder, s4Setup({ skipQuestions: true, autoQuestions: false }))
    const v2 = await seedVersion(q, q.A.id, 'Mara rowed out at dawn.')
    expect(jobOf(await q.w.call<GuidedSceneResult>('guided:approve', { folder: q.folder, sceneId: q.A.id, versionId: v2.versionId, textHash: v2.textHash })).then).toBeNull()
  })
})
