// S3 engine phase 1: the scene channels (docs/guided-writing-design.md 11.3): phone routing and holds, compare-and-set
// per call, the stale and conflict shapes, S2's guards with drafted and started scenes, and guided events reaching
// only the phones that hold their project.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import { PHONE_GUIDED_CHANNELS, type GuidedApplyResult, type GuidedPlanFile, type GuidedSceneResult, type GuidedScenesProposal } from '../src/shared/guided'
import { chapterKey } from '../src/shared/guidedPlan'
import { GUIDED_SCENE_STALE_MESSAGE, newSceneIndex, planToBeats, type GuidedScenePlan, type GuidedSceneView } from '../src/shared/guidedScene'
import { PHONE_PATH, PHONE_PROTOCOL } from '../src/shared/phone'
import { PhoneHandlers } from '../src/main/phone/registry'
import { PhoneServer, type PhoneHost } from '../src/main/phone/server'
import { cleanDirs, indexOf, project, seedReview, type Project } from './helpers/guidedScene'

afterEach(cleanDirs)

const PLAN: GuidedScenePlan = {
  beats: ['Mara boards', 'The squall', 'Landfall'],
  pov: null,
  present: [],
  missingPov: null,
  missingPresent: [],
  where: 'The ferry',
  mood: 'Tense',
  mustInclude: [],
  avoid: [],
  targetWords: 900,
  ending: 'They land.'
}

/** Scene B at the plan step with one plan (as a plan job stores it). */
async function planned(p: Project): Promise<string> {
  await p.w.store.scene(p.folder, p.B.id, async (tx) => {
    await tx.writePlan({ id: 'p-0000000001', at: tx.now(), from: 'ai', jobId: 'j', modelId: 'm1', roundIds: [], note: '', plan: PLAN, basis: [], warnings: [] })
    await tx.writeIndex({ ...newSceneIndex(p.B.id, 'plan', tx.now()), plans: [{ id: 'p-0000000001', at: tx.now(), from: 'ai' }], activePlan: 'p-0000000001' })
  })
  return 'p-0000000001'
}

const shownOf = (s: { beats: string; pov: string | null; present: string[]; targetWords: number | null }) => ({ beats: s.beats, pov: s.pov, present: s.present, targetWords: s.targetWords })

describe('phone routing and holds', () => {
  it('every scene channel is refused for a phone that does not hold the project, and works once it does', async () => {
    const p = await project()
    const phone = new PhoneHandlers({ projectFolders: async () => [p.folder], ownsProject: (owner, f) => p.w.novel.ownersOf(f).includes(owner) })
    for (const channel of PHONE_GUIDED_CHANNELS) phone.register(channel, ((owner: string, ...args: unknown[]) => p.w.h[channel](owner, ...args)) as never)
    const req = { folder: p.folder, sceneId: p.A.id }
    const calls: [string, unknown[]][] = [
      ['guided:scenes', [p.folder]],
      ['guided:scene', [p.folder, p.A.id]],
      ['guided:versionText', [p.folder, p.A.id, 'v-0000000000']],
      ['guided:sceneJobs', [p.folder]],
      ['guided:sceneJob', [{ ...req, kind: 'questions', mode: 'first' }]],
      ['guided:writeScene', [{ ...req, planId: 'p-0000000000', shown: shownOf(p.A) }]],
      ['guided:savePlan', [{ ...req, basePlanId: 'p-0000000000', plan: PLAN }]],
      ['guided:saveVersion', [{ ...req, baseVersionId: 'v-0000000000', text: 'x' }]],
      ['guided:selectVersion', [{ ...req, versionId: 'v-0000000000' }]],
      ['guided:decideChange', [{ ...req, changeId: 'x-0000000000', accepted: [] }]],
      ['guided:importFile', [{ ...req, fileHash: '' }]],
      ['guided:backToPlan', [{ ...req, versionId: null }]],
      ['guided:approve', [{ ...req, versionId: 'v-0000000000', textHash: 'x' }]],
      ['guided:stopContinuity', [{ ...req, approvalId: 'a-0000000000' }]],
      ['guided:undoItem', [{ ...req, approvalId: 'a-0000000000', itemId: 'k-0000000000', itemRev: 0 }]],
      ['guided:editItem', [{ ...req, approvalId: 'a-0000000000', itemId: 'k-0000000000', itemRev: 0, value: { kind: 'text', text: 'x' } }]]
    ]
    expect(new Set(calls.map((c) => c[0]))).toEqual(new Set(PHONE_GUIDED_CHANNELS.filter((c) => c.startsWith('guided:scene') || /writeScene|savePlan|saveVersion|selectVersion|decideChange|importFile|backToPlan|approve|stopContinuity|undoItem|editItem|versionText/.test(c))))
    for (const [channel, args] of calls) await expect(phone.invoke('phone:a', channel, args)).rejects.toThrow('That project is not open on this phone.')
    await p.w.novel.openProject(p.folder, 'phone:a')
    const view = (await phone.invoke('phone:a', 'guided:scene', [p.folder, p.A.id])) as GuidedSceneView
    expect(view.index).toBeNull()
    const r = (await phone.invoke('phone:a', 'guided:importFile', [{ ...req, fileHash: view.file.hash }])) as GuidedSceneResult
    expect(r.ok).toBe(true)
    // the phase 2 channels are not there yet
    await expect(phone.invoke('phone:a', 'guided:sceneJobs', [p.folder])).rejects.toThrow('That is not available yet.')
  })
})

describe('compare-and-set per call (11.3)', () => {
  it('savePlan: basePlanId must be the active plan; the stale result carries the fresh view', async () => {
    const p = await project()
    const id = await planned(p)
    const stale = await p.w.call('guided:savePlan', { folder: p.folder, sceneId: p.B.id, basePlanId: 'p-9999999999', plan: PLAN })
    expect(stale).toMatchObject({ ok: false, reason: 'stale', message: GUIDED_SCENE_STALE_MESSAGE, view: { sceneId: p.B.id, index: { activePlan: id } } })
    const bad = await p.w.call('guided:savePlan', { folder: p.folder, sceneId: p.B.id, basePlanId: id, plan: { ...PLAN, beats: ['one'] } })
    expect(bad).toMatchObject({ ok: false, reason: 'error' })
    const ok = await p.w.call('guided:savePlan', { folder: p.folder, sceneId: p.B.id, basePlanId: id, plan: { ...PLAN, mood: 'Calm' } })
    expect(ok.ok).toBe(true)
    if (ok.ok) expect(ok.view.plan).toMatchObject({ from: 'edit', plan: { mood: 'Calm' } })
    // the old base is stale now
    expect(await p.w.call('guided:savePlan', { folder: p.folder, sceneId: p.B.id, basePlanId: id, plan: PLAN })).toMatchObject({ reason: 'stale' })
  })

  it('writeScene: planId must be active; the outline must still hold what the screen showed', async () => {
    const p = await project()
    const id = await planned(p)
    expect(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.B.id, planId: 'p-9999999999', shown: shownOf(p.B) })).toMatchObject({ reason: 'stale' })
    const conflict = await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.B.id, planId: id, shown: { ...shownOf(p.B), beats: 'not what the outline holds' } })
    expect(conflict).toMatchObject({ ok: false, reason: 'conflict', cause: 'outline', canForce: false, view: { sceneId: p.B.id } })
    const ok = await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.B.id, planId: id, shown: shownOf(p.B) })
    expect(ok.ok).toBe(true)
    const scene = (await p.w.novel.projectState(p.folder)).outline.chapters[0].scenes[1]
    expect(scene).toMatchObject({ beats: planToBeats(PLAN), targetWords: 900 })
    // phase 1: the scene stays at the plan step; pressing it again passes with the new outline values
    expect(indexOf(p, p.B.id).step).toBe('plan')
    expect((await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.B.id, planId: id, shown: shownOf(scene) })).ok).toBe(true)
  })

  it('saveVersion, selectVersion, backToPlan, approve and stopContinuity name what they were built on', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, 'One.\n', { fileBase: p.hashOf(p.A) })
    const base = { folder: p.folder, sceneId: p.A.id }
    expect(await p.w.call('guided:saveVersion', { ...base, baseVersionId: 'v-9999999999', text: 'x' })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:selectVersion', { ...base, versionId: 'v-9999999999' })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:backToPlan', { ...base, versionId: 'v-9999999999' })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:approve', { ...base, versionId: v.versionId, textHash: 'wrong' })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:stopContinuity', { ...base, approvalId: 'a-9999999999' })).toMatchObject({ reason: 'stale' })
    expect((await p.w.call('guided:approve', { ...base, versionId: v.versionId, textHash: v.textHash })).ok).toBe(true)
    // approved: no more versions
    expect(await p.w.call('guided:saveVersion', { ...base, baseVersionId: v.versionId, text: 'x' })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:importFile', { ...base, fileHash: p.hashOf(p.A) })).toMatchObject({ reason: 'stale' })
    // stopContinuity of a waiting record is not offered (11.2): stale
    expect(await p.w.call('guided:stopContinuity', { ...base, approvalId: indexOf(p, p.A.id).approved!.id })).toMatchObject({ reason: 'stale' })
  })

  it('decideChange: the change must exist and its base must be the active version', async () => {
    const p = await project()
    const text = 'First paragraph.\n\nSecond paragraph.\n'
    const v = await seedReview(p, p.A.id, text, { fileBase: p.hashOf(p.A) })
    const { guidedTextHash } = await import('../src/shared/guidedScene')
    await p.w.store.scene(p.folder, p.A.id, (tx) =>
      tx.writeChange({ id: 'x-0000000001', at: tx.now(), jobId: 'j', modelId: 'm1', kind: 'whole', baseVersionId: v.versionId, baseTextHash: guidedTextHash(text), note: 'tighter', edits: [{ paragraph: 1, from: 18, to: 35, newText: 'Changed.' }], warnings: [] })
    )
    const base = { folder: p.folder, sceneId: p.A.id }
    expect(await p.w.call('guided:decideChange', { ...base, changeId: 'x-9999999999', accepted: [0] })).toMatchObject({ reason: 'stale' })
    expect(await p.w.call('guided:decideChange', { ...base, changeId: 'x-0000000001', accepted: [5] })).toMatchObject({ reason: 'error' })
    const ok = await p.w.call('guided:decideChange', { ...base, changeId: 'x-0000000001', accepted: [0] })
    expect(ok.ok).toBe(true)
    const ix = indexOf(p, p.A.id)
    expect(ix.versions.at(-1)).toMatchObject({ from: 'change', parent: v.versionId, note: 'tighter' })
    expect(ok.ok && ok.view.change).toBeNull()
    // decided once: the second screen is stale
    expect(await p.w.call('guided:decideChange', { ...base, changeId: 'x-0000000001', accepted: [] })).toMatchObject({ reason: 'stale' })
  })
})

describe("S2's guards with drafted and started scenes (11.1)", () => {
  const BASE = { jobId: 'j1', at: '2026-12-10T10:00:00.000Z', modelId: 'm1', note: '', warnings: [] }

  async function withPlan(p: Project, proposal: GuidedScenesProposal) {
    await p.w.store.start(p.folder, { planning: 'full', length: 'short' })
    await p.w.store.updatePlan(p.folder, null, (pl: GuidedPlanFile) => {
      pl.scenes.push(proposal)
      return { plan: pl, result: undefined }
    })
  }

  async function proposalFor(p: Project, chapterIndex: number, over: Partial<GuidedScenesProposal> = {}): Promise<GuidedScenesProposal> {
    const c = (await p.w.novel.projectState(p.folder)).outline.chapters[chapterIndex]
    return {
      ...BASE,
      id: 'g-bbbbbbbbbbbb',
      kind: 'scenes',
      chapterId: c.id,
      basis: { sceneIds: c.scenes.map((s) => s.id), chapterKey: chapterKey(c) },
      replace: [],
      replaceBasis: [],
      scenes: [{ key: 's-n000001', title: 'Boarding', beats: 'Mara boards.', pov: null, present: [], missingPov: null, missingPresent: [], targetWords: 900 }],
      usedPending: [],
      staleBasis: null,
      ...over
    }
  }

  const accept = (p: Project, pr: GuidedScenesProposal, owner = 'window') =>
    p.w.callAs<GuidedApplyResult>(owner, 'guided:applyProposal', { folder: p.folder, proposalId: pr.id, kind: 'scenes', scenes: pr.scenes })

  /** Scene C gets a submitted round (answers only). */
  function answered(p: Project): void {
    const dir = p.sceneDir(p.C.id)
    mkdirSync(join(dir, 'rounds'), { recursive: true })
    writeFileSync(join(dir, 'index.json'), JSON.stringify({ ...newSceneIndex(p.C.id, 'questions', 'now'), rounds: [{ id: 'r-0000000001', at: 'now', submitted: true }] }) + '\n')
  }

  it('a blank-looking placeholder with answers is kept by an Accept, and the new scenes go after it', async () => {
    const p = await project()
    answered(p)
    const pr = await proposalFor(p, 1)
    await withPlan(p, pr)
    const r = await accept(p, pr, 'phone:s2')
    expect(r.ok).toBe(true)
    const c2 = (await p.w.novel.projectState(p.folder)).outline.chapters[1]
    expect(c2.scenes.map((s) => s.id)).toEqual([p.C.id, 's-n000001'])
  })

  it('a replace set holding a scene with answers is refused with the sentence of 11.1', async () => {
    const p = await project()
    answered(p)
    // C is made non-blank (it has beats), so the list would replace it
    await p.w.novel.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.C.id, field: 'beats', value: 'Old plan.' }])
    const pr = await proposalFor(p, 1, { replace: [p.C.id] })
    await withPlan(p, pr)
    const r = await accept(p, pr)
    expect(r).toMatchObject({ ok: false, reason: 'error' })
    expect(JSON.stringify(r)).toMatch(/answered guided questions/)
    expect((await p.w.novel.projectState(p.folder)).outline.chapters[1].scenes.map((s) => s.id)).toEqual([p.C.id])
  })

  it('a drafted scene (a version, no words in the file) locks its chapter for Accept and for redo', async () => {
    const p = await project()
    await seedReview(p, p.B.id, 'A draft.\n')
    const pr = await proposalFor(p, 0)
    await withPlan(p, pr)
    const r = await accept(p, pr)
    expect(r).toMatchObject({ ok: false, reason: 'conflict', message: 'Chapter 1 already has written scenes; plan the rest in the Editor.' })
    await expect(p.w.call('guided:planJob', { kind: 'redoChapter', folder: p.folder, chapterId: p.c1, note: 'More tension.' })).rejects.toThrow(/already has written scenes/)
    // a chapter with answers only is not locked
    answered(p)
    const pr2 = await proposalFor(p, 1, { id: 'g-cccccccccccc' })
    await p.w.store.updatePlan(p.folder, null, (pl: GuidedPlanFile) => {
      pl.scenes.push(pr2)
      return { plan: pl, result: undefined }
    })
    expect((await accept(p, pr2)).ok).toBe(true)
  })
})

// ---------------------------------------------------------------------------------------------
// Guided events go only to the phones that hold their project (11.3)
// ---------------------------------------------------------------------------------------------

type Msg = Record<string, unknown>

class Phone {
  readonly messages: Msg[] = []
  constructor(readonly ws: WebSocket) {
    ws.on('message', (d) => this.messages.push(JSON.parse(d.toString()) as Msg))
  }
  static async connect(port: number, token: string, device = 'Pixel'): Promise<Phone> {
    const ws = new WebSocket(`ws://127.0.0.1:${port}${PHONE_PATH}`)
    const phone = new Phone(ws)
    await new Promise((r, j) => ws.once('open', r).once('error', j))
    ws.send(JSON.stringify({ t: 'hello', token, device, protocol: PHONE_PROTOCOL }))
    await phone.wait((m) => m.t === 'welcome')
    return phone
  }
  async wait(pred: (m: Msg) => boolean): Promise<Msg> {
    for (let i = 0; i < 300; i++) {
      const m = this.messages.find(pred)
      if (m) return m
      await new Promise((r) => setTimeout(r, 10))
    }
    throw new Error('timed out')
  }
  async invoke(channel: string, ...args: unknown[]): Promise<Msg> {
    const id = Math.random().toString(36).slice(2)
    this.ws.send(JSON.stringify({ t: 'invoke', id, channel, args }))
    return this.wait((m) => m.t === 'result' && m.id === id)
  }
  events(): string[] {
    return this.messages.filter((m) => m.t === 'event').map((m) => `${m.channel}:${(m.payload as { folder?: string }).folder ?? ''}`)
  }
}

describe('guided events per connection', () => {
  let server: PhoneServer | null = null
  const phones: Phone[] = []
  afterEach(async () => {
    phones.splice(0).forEach((p) => p.ws.terminate())
    await server?.close()
    server = null
  })

  it('two phones on different projects each get only their own guided events; other events go to both', async () => {
    const listeners = new Set<(c: string, p: unknown, f?: string) => void>()
    const holds = new Map<string, string>()
    const host: PhoneHost = {
      version: '9.9.9',
      name: 'test-pc',
      subscribe: (l) => {
        listeners.add(l)
        return () => listeners.delete(l)
      },
      invoke: async (owner, channel, args) => {
        if (channel === 'novel:openProject') holds.set(owner, String(args[0]))
        return null
      },
      ownsProject: (owner, folder) => holds.get(owner) === folder
    }
    const emit = (c: string, p: unknown, f?: string): void => listeners.forEach((l) => l(c, p, f))
    server = new PhoneServer(host, () => undefined)
    await server.listen(['127.0.0.1'], 0, 'code')
    const one = await Phone.connect(server.port!, 'code')
    const two = await Phone.connect(server.port!, 'code', 'Galaxy')
    phones.push(one, two)
    await one.invoke('novel:openProject', 'C:/p1')
    await two.invoke('novel:openProject', 'C:/p2')
    const guided = ['guided:job', 'guided:changed', 'guided:planJob', 'guided:planChanged', 'guided:sceneChanged', 'guided:sceneJob']
    for (const folder of ['C:/p1', 'C:/p2']) {
      for (const c of guided) emit(c, { folder, id: 'x' })
    }
    // a guided event with no folder anywhere is sent to nobody; an explicit folder wins over the payload's
    emit('guided:changed', { story: null })
    emit('guided:sceneChanged', { folder: 'C:/p2', sceneId: 's' }, 'C:/p1')
    emit('novel:changed', { kind: 'deleted', folder: 'C:/p1', path: 'x' })
    emit('writing:job', { id: 'w', folder: 'C:/p2' })
    await one.wait((m) => m.channel === 'writing:job')
    await two.wait((m) => m.channel === 'writing:job')
    const mine = (f: string) => guided.map((c) => `${c}:${f}`)
    expect(one.events()).toEqual([...mine('C:/p1'), 'guided:sceneChanged:C:/p2', 'novel:changed:C:/p1', 'writing:job:C:/p2'])
    expect(two.events()).toEqual([...mine('C:/p2'), 'novel:changed:C:/p1', 'writing:job:C:/p2'])
    // a phone that closes the project (loses its hold) gets no further guided events
    for (const [owner, folder] of holds) if (folder === 'C:/p1') holds.delete(owner)
    emit('guided:sceneJob', { folder: 'C:/p1', id: 'late' })
    emit('writing:job', { id: 'w2', folder: 'C:/p1' })
    await one.wait((m) => m.channel === 'writing:job' && (m.payload as { id: string }).id === 'w2')
    expect(one.messages.some((m) => m.channel === 'guided:sceneJob' && (m.payload as { id: string }).id === 'late')).toBe(false)
  })

  it('a host without ownsProject sends no guided event at all', async () => {
    const listeners = new Set<(c: string, p: unknown, f?: string) => void>()
    const host: PhoneHost = {
      version: '9.9.9',
      name: 'test-pc',
      subscribe: (l) => {
        listeners.add(l)
        return () => listeners.delete(l)
      },
      invoke: async () => null
    }
    server = new PhoneServer(host, () => undefined)
    await server.listen(['127.0.0.1'], 0, 'code')
    const one = await Phone.connect(server.port!, 'code')
    phones.push(one)
    listeners.forEach((l) => l('guided:job', { folder: 'C:/p1' }))
    listeners.forEach((l) => l('novel:changed', { kind: 'deleted', folder: 'C:/p1', path: 'x' }))
    await one.wait((m) => m.channel === 'novel:changed')
    expect(one.events()).toEqual(['novel:changed:C:/p1'])
  })
})
