// Guided writing with two models (0.61.0; design 11.4 "Models"): a story has a Planning model (setup.planModelId) and a
// Writing model (the project's modelId). The slot choice and the keep-or-unload decision (src/main/guided/twoModels.ts),
// the jobs that use them, the setup key, the last-pair default at guided:start and the capability flag. No model, no GPU.
import { afterEach, describe, expect, it } from 'vitest'
import { applySetupPatch, checkSetupPatch, cleanSetup, GUIDED_OVERVIEW_ID, type GuidedSetup } from '../src/shared/guided'
import { GUIDED_WRITING_MODEL_MISSING_MESSAGE, guidedModelLoadError } from '../src/shared/guidedScene'
import { checkSaveDocRequest } from '../src/main/guided/ipc'
import { LastGuidedModels } from '../src/main/guided/lastModels'
import { hasTwoModels, loadSlotModel, pickSlot, type SlotLoadHooks, type SlotPick } from '../src/main/guided/twoModels'
import { DEFAULT_LOAD_CONFIG } from '../src/shared/defaults'
import type { LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry } from '../src/shared/types'
import { InstanceManager, type InstanceManagerDeps } from '../src/main/engine/instances'
import { modelsAdapter } from '../src/main/writing/adapters'
import type { WritingModel, WritingModels } from '../src/main/writing/runs'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, planReply, qaReply, seedVersion, json } from './helpers/guidedJobs'

afterEach(cleanDirs)

// ---------------------------------------------------------------------------------------------
// A models fake that behaves like the instance manager: "Unload the previous model" unloads every other local model
// except the ones kept; with it off nothing is unloaded.
// ---------------------------------------------------------------------------------------------

interface LibEntry {
  id: string
  name: string
  remote?: boolean
  cloud?: { free: boolean }
}

class FakeModels implements WritingModels {
  insts = new Map<string, WritingModel>()
  users = new Map<string, number>()
  log: string[] = []
  ensureArgs: unknown[][] = []
  fitArgs: unknown[][] = []
  readyArgs: (string | null)[] = []
  unloadFails = false
  constructor(
    public library: LibEntry[],
    public unloadPrevious: boolean,
    public verdict: 'fits' | 'partial' | 'tight' | 'unknown' = 'fits'
  ) {}

  load(id: string, over: Partial<WritingModel> = {}): void {
    this.insts.set(id, { modelId: id, instanceId: `i-${id}`, contextLength: 8192, ...over })
  }
  list(): LibEntry[] {
    return this.library
  }
  ready(id: string | null): WritingModel | undefined {
    this.readyArgs.push(id)
    if (id !== null) return this.insts.get(id)
    return [...this.insts.values()].filter((i) => !i.cloud).at(-1)
  }
  async ensure(...args: unknown[]): Promise<WritingModel> {
    this.ensureArgs.push(args)
    const [id, , opts] = args as [string, unknown, { keep?: string[] } | undefined]
    this.log.push(`ensure:${id}${opts?.keep ? `(keep ${opts.keep.join(',')})` : ''}`)
    if (!this.insts.has(id)) {
      if (this.unloadPrevious) {
        for (const [other, inst] of [...this.insts]) {
          if (other === id || inst.rental || inst.cloud || opts?.keep?.includes(other)) continue
          this.insts.delete(other)
          this.log.push(`auto-unload:${other}`)
        }
      }
      this.load(id)
    }
    return this.insts.get(id)!
  }
  fit = (modelId: string, mode: string, kept: readonly string[]): 'fits' | 'partial' | 'tight' | 'unknown' => {
    this.fitArgs.push([modelId, mode, [...kept]])
    return this.verdict
  }
  usersOf = (instanceId: string): number => this.users.get(instanceId) ?? 0
  unload = async (instanceId: string): Promise<void> => {
    this.log.push(`unload:${instanceId}`)
    if (this.unloadFails) throw new Error('would not stop')
    for (const [id, inst] of [...this.insts]) if (inst.instanceId === instanceId) this.insts.delete(id)
  }
}

const LIB: LibEntry[] = [
  { id: 'plan1', name: 'Plan One' },
  { id: 'write1', name: 'Write One' },
  { id: 'cont1', name: 'Continuity One' },
  { id: 'rent1', name: 'Rental One', remote: true },
  { id: 'cloud1', name: 'Cloud One', cloud: { free: true } }
]
const SETUP: Pick<GuidedSetup, 'planModelId' | 'continuityModelId'> = { planModelId: 'plan1', continuityModelId: null }

function hooks(): SlotLoadHooks & { warnings: string[]; stopChecks: number } {
  const h = {
    warnings: [] as string[],
    stopChecks: 0,
    warn: (t: string) => void h.warnings.push(t),
    checkStop: () => void h.stopChecks++,
    none: () => new Error('none'),
    loadFailed: (reason: string, pick: SlotPick) => new Error(guidedModelLoadError(pick.two ? (pick.slot === 'continuity' ? 'continuity' : pick.slot) : 'project', reason))
  }
  return h
}

// ---------------------------------------------------------------------------------------------

describe('slot choice (pickSlot)', () => {
  it('routes Planning to planModelId and Writing to the project model; continuity to its own model, else the Planning model', () => {
    const project = { modelId: 'write1' }
    expect(pickSlot('planning', SETUP, project)).toMatchObject({ modelId: 'plan1', partnerId: 'write1', two: true, refusal: null })
    expect(pickSlot('writing', SETUP, project)).toMatchObject({ modelId: 'write1', partnerId: 'plan1', two: true, refusal: null })
    expect(pickSlot('continuity', SETUP, project)).toMatchObject({ modelId: 'plan1', partnerId: 'write1' })
    expect(pickSlot('continuity', { ...SETUP, continuityModelId: 'write1' }, project)).toMatchObject({ modelId: 'write1', partnerId: 'plan1' })
    // A third model for continuity is nobody's partner: it is treated as before.
    expect(pickSlot('continuity', { ...SETUP, continuityModelId: 'cont1' }, project)).toMatchObject({ modelId: 'cont1', partnerId: null })
  })

  it('without a Planning model every slot is the project model, as in 0.60.0', () => {
    const project = { modelId: 'write1' }
    for (const setup of [null, undefined, {}, { planModelId: null, continuityModelId: null }]) {
      expect(pickSlot('planning', setup as never, project)).toMatchObject({ modelId: 'write1', partnerId: null, two: false, refusal: null })
      expect(pickSlot('writing', setup as never, project)).toMatchObject({ modelId: 'write1', partnerId: null, two: false, refusal: null })
      expect(pickSlot('continuity', setup as never, project)).toMatchObject({ modelId: 'write1', partnerId: null, two: false })
    }
    // The old continuity rule: continuityModelId ?? project model.
    expect(pickSlot('continuity', { planModelId: null, continuityModelId: 'cont1' }, project).modelId).toBe('cont1')
    // No model at all stays null (the old "newest loaded" behaviour).
    expect(pickSlot('planning', null, { modelId: null })).toMatchObject({ modelId: null, refusal: null })
  })

  it('a Planning model equal to the Writing model is one model', () => {
    const project = { modelId: 'plan1' }
    expect(hasTwoModels(SETUP, project)).toBe(false)
    expect(pickSlot('writing', SETUP, project)).toMatchObject({ modelId: 'plan1', partnerId: null, two: false })
    expect(pickSlot('planning', SETUP, project)).toMatchObject({ modelId: 'plan1', partnerId: null, two: false })
  })

  it('refuses the Writing slot when the project has no model and the Planning model is set (Hole 1)', () => {
    expect(pickSlot('writing', SETUP, { modelId: null })).toMatchObject({ modelId: null, two: true, refusal: GUIDED_WRITING_MODEL_MISSING_MESSAGE })
    // Planning never falls back to "newest loaded": its own model is named.
    expect(pickSlot('planning', SETUP, { modelId: null })).toMatchObject({ modelId: 'plan1', refusal: null })
    expect(pickSlot('continuity', SETUP, { modelId: null })).toMatchObject({ modelId: 'plan1', refusal: null })
  })
})

describe('loading a slot model (loadSlotModel)', () => {
  it('an empty Writing model is refused with the sentence and nothing is asked of the models', async () => {
    const m = new FakeModels(LIB, true)
    m.load('plan1')
    await expect(loadSlotModel(m, pickSlot('writing', SETUP, { modelId: null }), hooks())).rejects.toThrow(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(m.readyArgs).toEqual([])
    expect(m.ensureArgs).toEqual([])
    // A Planning job names its model: it never asks for the newest loaded one.
    const got = await loadSlotModel(m, pickSlot('planning', SETUP, { modelId: null }), hooks())
    expect(got.modelId).toBe('plan1')
    expect(m.readyArgs).not.toContain(null)
  })

  it('with no Planning model it asks the models exactly as before: ready(id), then ensure(id, "writing") with two arguments', async () => {
    const m = new FakeModels(LIB, true)
    m.load('plan1')
    await loadSlotModel(m, pickSlot('writing', { planModelId: null, continuityModelId: null }, { modelId: 'write1' }), hooks())
    expect(m.ensureArgs).toEqual([['write1', 'writing']])
    expect(m.fitArgs).toEqual([])
    expect(m.log).toEqual(['ensure:write1', 'auto-unload:plan1'])
  })

  it('a model that is already ready is used: nothing is estimated, kept or unloaded', async () => {
    const m = new FakeModels(LIB, true, 'tight')
    m.load('plan1')
    m.load('write1')
    const got = await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
    expect(got.modelId).toBe('write1')
    expect(m.log).toEqual([])
    expect(m.fitArgs).toEqual([])
  })

  for (const setting of [true, false]) {
    for (const verdict of ['fits', 'tight', 'partial', 'unknown'] as const) {
      it(`unload the previous model ${setting ? 'ON' : 'OFF'}, verdict ${verdict}: ${verdict === 'fits' ? 'the partner stays' : 'the partner is unloaded first'}`, async () => {
        const m = new FakeModels(LIB, setting, verdict)
        m.load('plan1')
        const got = await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
        expect(got.modelId).toBe('write1')
        // The estimate is asked with the saved Writing settings and the partner counted as staying.
        expect(m.fitArgs).toEqual([['write1', 'writing', ['plan1']]])
        if (verdict === 'fits') {
          expect(m.ensureArgs).toEqual([['write1', 'writing', { keep: ['plan1'] }]])
          expect([...m.insts.keys()].sort()).toEqual(['plan1', 'write1'])
          expect(m.log).toEqual(['ensure:write1(keep plan1)'])
        } else {
          expect(m.log[0]).toBe('unload:i-plan1')
          expect(m.ensureArgs).toEqual([['write1', 'writing']])
          expect([...m.insts.keys()]).toEqual(['write1'])
        }
      })
    }
  }

  it('the Planning slot makes the same decision about the Writing model (the partner)', async () => {
    const fits = new FakeModels(LIB, true, 'fits')
    fits.load('write1')
    await loadSlotModel(fits, pickSlot('planning', SETUP, { modelId: 'write1' }), hooks())
    expect(fits.fitArgs).toEqual([['plan1', 'writing', ['write1']]])
    expect([...fits.insts.keys()].sort()).toEqual(['plan1', 'write1'])
    const tight = new FakeModels(LIB, false, 'tight')
    tight.load('write1')
    await loadSlotModel(tight, pickSlot('planning', SETUP, { modelId: 'write1' }), hooks())
    expect([...tight.insts.keys()]).toEqual(['plan1'])
  })

  it('a partner that is in use and fits beside the new model is kept without a warning', async () => {
    const m = new FakeModels(LIB, true, 'fits')
    m.load('plan1')
    m.users.set('i-plan1', 1)
    const h = hooks()
    await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), h)
    expect(m.log).toEqual(['ensure:write1(keep plan1)'])
    expect(h.warnings).toEqual([])
  })

  it('a partner that is in use is not unloaded when there is no room, it is kept and a warning names it', async () => {
    const m = new FakeModels(LIB, true, 'tight')
    m.load('plan1')
    m.users.set('i-plan1', 1)
    const h = hooks()
    await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), h)
    expect(m.log).toEqual(['ensure:write1(keep plan1)'])
    expect(m.insts.has('plan1')).toBe(true)
    expect(h.warnings).toHaveLength(1)
    expect(h.warnings[0]).toContain('Plan One')
  })

  it('a partner on a rental or at OpenRouter is never unloaded and never counted', async () => {
    for (const over of [{ rental: { label: 'vast', reconnecting: false } }, { cloud: { free: true } }]) {
      const m = new FakeModels(LIB, true, 'tight')
      m.load('plan1', over)
      await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
      expect(m.fitArgs).toEqual([])
      expect(m.log.filter((x) => x.startsWith('unload:'))).toEqual([])
      expect(m.ensureArgs).toEqual([['write1', 'writing']])
      // The rental or cloud model is on another host, so "unload the previous model" leaves it alone too.
      expect(m.insts.has('plan1')).toBe(true)
    }
  })

  it('loading a rental or cloud model starts no partner logic on this PC', async () => {
    const m = new FakeModels(LIB, true, 'tight')
    m.load('write1')
    await loadSlotModel(m, pickSlot('planning', { planModelId: 'cloud1', continuityModelId: null }, { modelId: 'write1' }), hooks())
    expect(m.fitArgs).toEqual([])
    expect(m.log.filter((x) => x.startsWith('unload:'))).toEqual([])
  })

  it('a partner that is not loaded changes nothing: a plain ensure', async () => {
    const m = new FakeModels(LIB, false, 'tight')
    await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
    expect(m.ensureArgs).toEqual([['write1', 'writing']])
    expect(m.fitArgs).toEqual([])
  })

  it('models that are not the partner are left to "unload the previous model" as before', async () => {
    const m = new FakeModels(LIB, true, 'fits')
    m.load('plan1')
    m.load('cont1')
    await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
    expect([...m.insts.keys()].sort()).toEqual(['plan1', 'write1'])
    expect(m.log).toContain('auto-unload:cont1')
  })

  it('a models fake without estimate or unload reads as "unknown" and loads as before', async () => {
    const m = new FakeModels(LIB, true)
    m.load('plan1')
    const bare: WritingModels = { list: () => m.list(), ready: (id: string | null) => m.ready(id), ensure: (...a: unknown[]) => m.ensure(...a) } as unknown as WritingModels
    await loadSlotModel(bare, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())
    expect(m.ensureArgs).toEqual([['write1', 'writing']])
  })

  it('an unload that fails is a warning, and the load goes on', async () => {
    const m = new FakeModels(LIB, false, 'tight')
    m.load('plan1')
    m.unloadFails = true
    const h = hooks()
    const got = await loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), h)
    expect(got.modelId).toBe('write1')
    expect(h.warnings[0]).toContain('Plan One')
    expect(h.warnings[0]).toContain('would not stop')
  })

  it('names the slot when a model cannot be loaded', async () => {
    const m = new FakeModels(LIB, true)
    m.ensure = async () => {
      throw new Error('Out of memory.')
    }
    await expect(loadSlotModel(m, pickSlot('planning', SETUP, { modelId: 'write1' }), hooks())).rejects.toThrow("The story's planning model could not be loaded: Out of memory.")
    await expect(loadSlotModel(m, pickSlot('writing', SETUP, { modelId: 'write1' }), hooks())).rejects.toThrow("The story's writing model could not be loaded: Out of memory.")
    await expect(loadSlotModel(m, pickSlot('planning', null, { modelId: 'write1' }), hooks())).rejects.toThrow("The project's model could not be loaded: Out of memory.")
  })
})

// ---------------------------------------------------------------------------------------------
// The jobs: which model each request goes to, with the real stores and handlers.
// ---------------------------------------------------------------------------------------------

const LORA = [{ id: 'lora-a', scale: 0.7 }]

const summaryReply = (s: string): string => json({ summary: s })

async function twoModelProject(replies: Parameters<typeof jobsProject>[0], opts: { plan?: string | null; write?: string | null; continuityModelId?: string; last?: LastGuidedModels } = {}) {
  const models = new FakeModels(LIB, true, 'fits')
  models.load('plan1')
  models.load('write1')
  const p = await jobsProject(replies, {}, { models, ...(opts.last ? { lastModels: opts.last } : {}) })
  const write = opts.write === undefined ? 'write1' : opts.write
  await p.w.novel.projectPatch(p.folder, { modelId: write, adapters: LORA as never })
  const plan = opts.plan === undefined ? 'plan1' : opts.plan
  await p.w.store.start(p.folder, { ...(plan ? { planModelId: plan } : {}), ...(opts.continuityModelId ? { continuityModelId: opts.continuityModelId } : {}) })
  return { p, models }
}

describe('routing per job kind', () => {
  it('questions and the scene plan go to the Planning model; the draft goes to the Writing model', async () => {
    const { p } = await twoModelProject([qaReply(2), planReply(), 'Mara rowed out.', 'The light was dark.', 'Oskar waited.'])
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const qEnd = await jobEnd(p.w, q.id)
    expect(qEnd.status).toBe('done')
    const roundId = (qEnd.result as { roundId: string }).roundId
    const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'text', text: 'Oskar' }, { kind: 'youDecide' }], extra: '' } }))
    const pEnd = await jobEnd(p.w, pl.id)
    expect(pEnd.status).toBe('done')
    const planId = (pEnd.result as { planId: string }).planId
    const d = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    expect((await jobEnd(p.w, d.id)).status).toBe('done')
    const sent = p.w.script.requests
    expect(sent.map((r) => r.modelId)).toEqual(['plan1', 'plan1', 'write1', 'write1', 'write1'])
    // Hole 4: the project's adapter strengths go to the Writing model's requests only; the llama server ignores ids it did not
    // load, so nothing fails, but the Planning model's own adapters are not changed by the project's strengths.
    expect(sent[0].adapters).toBeNull()
    expect(sent[1].adapters).toBeNull()
    expect(sent[2].adapters).toEqual(LORA)
  })

  it('Check goes to the Planning model; a tracked change that rewrites scene text goes to the Writing model', async () => {
    const { p } = await twoModelProject([json({ findings: [] }), json({ changes: [{ paragraph: 2, newText: 'Deux.' }] })])
    const v = await seedVersion(p, p.A.id, 'One.\n\nTwo.\n\nThree.')
    const chk = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'check', versionId: v.versionId, textHash: v.textHash }))
    await jobEnd(p.w, chk.id)
    const ch = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'whole', note: 'French' }))
    await jobEnd(p.w, ch.id)
    expect(p.w.script.requests.map((r) => r.modelId)).toEqual(['plan1', 'write1'])
  })

  it('bible wizards go to the Planning model, the writing sample to the Writing model', async () => {
    const { p } = await twoModelProject([json({ values: { role: 'Hero' } }), 'The lamp guttered.'])
    const fill = { folder: p.folder, kind: 'fill', template: 'character', values: { summary: 'A smuggler.', role: '' }, before: {}, name: 'Wren' }
    const a = await p.w.call<{ id: string }>('guided:assist', fill)
    await waitJobs(p, a.id)
    const s = await p.w.call<{ id: string }>('guided:assist', { folder: p.folder, kind: 'sample', template: 'style', values: { tone: 'Dry' } })
    await waitJobs(p, s.id)
    expect(p.w.script.requests.map((r) => r.modelId)).toEqual(['plan1', 'write1'])
    expect(p.w.script.requests[0].adapters).toBeNull()
    expect(p.w.script.requests[1].adapters).toEqual(LORA)
  })

  it('plan jobs (chapters, scenes, Story check) go to the Planning model', async () => {
    const { p } = await twoModelProject(['not json'])
    await expect(p.w.call('guided:planJob', { kind: 'planChapters', folder: p.folder, count: 2, note: '' })).resolves.toBeDefined()
    await waitPlan(p)
    expect(p.w.script.requests).toHaveLength(1)
    expect(p.w.script.requests[0].modelId).toBe('plan1')
    expect(p.w.script.requests[0].adapters).toBeNull()
  })

  it('Continuity goes to the Planning model; a continuity model equal to the Writing model keeps the project adapters', async () => {
    const { p } = await twoModelProject([summaryReply('Mara rows.'), json({ newEntities: [] }), json({ changes: [] })])
    const v = await seedVersion(p, p.A.id, 'Mara rowed out at dawn. Oskar waited at the light.')
    const r = await p.w.call<{ ok: boolean; job?: { id: string; kind: string } }>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash })
    const j = jobOf(r as never)
    expect(j.kind).toBe('continuity')
    expect((await jobEnd(p.w, j.id)).status).toBe('done')
    expect(p.w.script.requests.length).toBeGreaterThanOrEqual(3)
    expect(p.w.script.requests.every((q) => q.modelId === 'plan1' && q.adapters === null)).toBe(true)
    const again = await twoModelProject([summaryReply('Mara rows.'), json({ newEntities: [] }), json({ changes: [] })], { continuityModelId: 'write1' })
    const v2 = await seedVersion(again.p, again.p.A.id, 'Mara rowed out at dawn. Oskar waited at the light.')
    const j2 = jobOf((await again.p.w.call('guided:approve', { folder: again.p.folder, sceneId: again.p.A.id, versionId: v2.versionId, textHash: v2.textHash })) as never)
    expect((await jobEnd(again.p.w, j2.id)).status).toBe('done')
    // The story so far is updated in the background afterwards, by the Planning model: another job, which may have begun.
    const own = again.p.w.script.requests.filter((q) => !String(q.messages.at(-1)?.content).startsWith('## Story so far'))
    expect(own).toHaveLength(3)
    expect(own.every((q) => q.modelId === 'write1' && JSON.stringify(q.adapters) === JSON.stringify(LORA))).toBe(true)
  })

  it('with no Planning model every job runs on the project model with its adapters, as in 0.60.0', async () => {
    const { p } = await twoModelProject([qaReply(2)], { plan: null })
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('done')
    expect(p.w.script.requests[0].modelId).toBe('write1')
    expect(p.w.script.requests[0].adapters).toEqual(LORA)
  })

  it('a draft with a Planning model and no Writing model ends with the refusal; the models are never asked for the newest', async () => {
    const { p, models } = await twoModelProject([qaReply(2), planReply()], { write: null })
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    const qEnd = await jobEnd(p.w, q.id)
    expect(qEnd.status, JSON.stringify(qEnd)).toBe('done')
    const roundId = (qEnd.result as { roundId: string }).roundId
    const pl = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'plan', mode: 'answers', submit: { roundId, answers: [{ kind: 'blank' }, { kind: 'blank' }], extra: '' } }))
    const pEnd = await jobEnd(p.w, pl.id)
    const planId = (pEnd.result as { planId: string }).planId
    const d = jobOf(await p.w.call('guided:writeScene', { folder: p.folder, sceneId: p.A.id, planId, shown: { beats: '', pov: null, present: [], targetWords: null } }))
    const end = await jobEnd(p.w, d.id)
    expect(end.status).toBe('error')
    expect(end.error).toContain(GUIDED_WRITING_MODEL_MISSING_MESSAGE)
    expect(models.readyArgs).not.toContain(null)
    expect(p.w.script.requests.map((r) => r.modelId)).toEqual(['plan1', 'plan1'])
  })

  it('both models ready and the second one not loaded: the job loads it with the keep decision', async () => {
    const { p, models } = await twoModelProject([qaReply(2)])
    models.insts.delete('plan1')
    models.verdict = 'tight'
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('done')
    // The Writing model was the partner and did not fit beside the Planning model: it went first.
    expect(models.log).toEqual(['unload:i-write1', 'ensure:plan1'])
    expect(p.w.jobEvents.filter((e) => e.id === q.id).map((e) => e.status)).toContain('waiting')
  })
})

async function waitJobs(p: Awaited<ReturnType<typeof jobsProject>>, jobId: string): Promise<void> {
  for (let i = 0; i < 2000; i++) {
    const list = await p.w.call<{ id: string; status: string }[]>('guided:jobs', p.folder)
    const j = list.find((x) => x.id === jobId)
    if (j && !['queued', 'waiting', 'writing'].includes(j.status)) return
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('the job did not finish')
}

async function waitPlan(p: Awaited<ReturnType<typeof jobsProject>>): Promise<void> {
  for (let i = 0; i < 2000; i++) {
    const list = await p.w.call<{ status: string }[]>('guided:planJobs', p.folder)
    if (list.length > 0 && !['queued', 'waiting', 'writing'].includes(list[0].status)) return
    await new Promise((r) => setTimeout(r, 5))
  }
  throw new Error('the plan job did not finish')
}

// ---------------------------------------------------------------------------------------------
// The setup key.
// ---------------------------------------------------------------------------------------------

describe('setup.planModelId', () => {
  it('checkSetupPatch accepts a model id or null, trims a blank to null and refuses anything else', () => {
    expect(checkSetupPatch({ planModelId: 'plan1' })).toEqual({ planModelId: 'plan1' })
    expect(checkSetupPatch({ planModelId: null })).toEqual({ planModelId: null })
    expect(checkSetupPatch({ planModelId: '   ' })).toEqual({ planModelId: null })
    expect(() => checkSetupPatch({ planModelId: 5 })).toThrow('The planning model must be a model id or none.')
    expect(() => checkSetupPatch({ planModelId: 'x'.repeat(501) })).toThrow('The planning model must be a model id or none.')
    expect(() => checkSetupPatch({ planModelid: 'x' })).toThrow('is not a guided story setting')
  })

  it('a missing key stays missing in a file, a blank one reads as null, a patch of null removes the key', () => {
    expect('planModelId' in cleanSetup({ planning: 'chapters' })).toBe(false)
    expect(cleanSetup({ planModelId: '  ' }).planModelId).toBeNull()
    expect(cleanSetup({ planModelId: 7 }).planModelId).toBeNull()
    expect(cleanSetup({ planModelId: 'plan1' }).planModelId).toBe('plan1')
    const base = cleanSetup({ planModelId: 'plan1' })
    expect(applySetupPatch(base, { planModelId: 'plan2' }).planModelId).toBe('plan2')
    expect('planModelId' in applySetupPatch(base, { planModelId: null })).toBe(false)
  })

  it('the story overview save refuses it; the story settings own it', () => {
    const target = { kind: 'entry', id: GUIDED_OVERVIEW_ID, template: 'overview' }
    const folder = process.platform === 'win32' ? 'C:\\Stories\\Lantern' : '/stories/lantern'
    const req = (setupPatch: unknown): unknown => ({ folder, target, before: {}, values: {}, baseHash: '', rev: 1, setupPatch })
    expect(() => checkSaveDocRequest(req({ planModelId: 'plan1' }))).toThrow('The planning model is set in the story settings, not in the overview.')
    expect(() => checkSaveDocRequest(req({ length: 'short' }))).not.toThrow()
  })

  it('guided:get tells a phone the computer knows two models (twoModels)', async () => {
    const { p } = await twoModelProject([])
    const got = await p.w.call<{ twoModels?: true; actsCanon?: true }>('guided:get', p.folder)
    expect(got.twoModels).toBe(true)
    expect(got.actsCanon).toBe(true)
  })

  it('guided:setSetup writes the key and removes it with null', async () => {
    const { p } = await twoModelProject([], { plan: null })
    const story = (await p.w.store.read(p.folder)).story!
    const a = await p.w.call<{ rev: number; setup: GuidedSetup }>('guided:setSetup', p.folder, story.rev, { planModelId: 'plan1' })
    expect(a.setup.planModelId).toBe('plan1')
    const b = await p.w.call<{ setup: GuidedSetup }>('guided:setSetup', p.folder, a.rev, { planModelId: null })
    expect('planModelId' in b.setup).toBe(false)
  })
})

// ---------------------------------------------------------------------------------------------
// The last pair.
// ---------------------------------------------------------------------------------------------

function lastModels(initial: { planModelId: string; writingModelId: string }, known: string[] = ['plan1', 'write1', 'other']) {
  const state = { ...initial }
  const sets: { planModelId: string; writingModelId: string }[] = []
  const last = new LastGuidedModels(
    {
      get: () => state,
      set: async (next) => {
        sets.push(next)
        Object.assign(state, next)
      }
    },
    (id) => known.includes(id)
  )
  return { last, state, sets }
}

describe('the last Planning and Writing pair (the pair last used)', () => {
  it('writingToFill: the remembered Writing model only for a project that has none', () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    expect(last.writingToFill(last.pair(), null)).toBe('write1')
    expect(last.writingToFill(last.pair(), 'other')).toBeNull()
    expect(lastModels({ planModelId: 'plan1', writingModelId: '' }).last.writingToFill({ planModelId: 'plan1', writingModelId: null }, null)).toBeNull()
    // Gone from the library: not offered.
    expect(((x) => x.last.writingToFill(x.last.pair(), null))(lastModels({ planModelId: 'plan1', writingModelId: 'write1' }, ['plan1']))).toBeNull()
  })

  it('planToFill: decided from the fresh Writing model, only when the request gave no key', () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    expect(last.planToFill(last.pair(), undefined, 'write1')).toBe('plan1')
    expect(last.planToFill(last.pair(), undefined, null)).toBeNull() // no Writing model to go with it
    expect(last.planToFill(last.pair(), undefined, 'plan1')).toBeNull() // same model for both is one model
    expect(last.planToFill(last.pair(), null, 'write1')).toBeNull() // the request's own choice
    expect(last.planToFill(last.pair(), 'other', 'write1')).toBeNull()
    expect(((x) => x.last.planToFill(x.last.pair(), undefined, 'write1'))(lastModels({ planModelId: 'plan1', writingModelId: 'write1' }, ['write1']))).toBeNull()
  })

  it('remember writes the whole pair (null = cleared, stored as empty) and a Planning model equal to the Writing model as none', async () => {
    const { last, state, sets } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    await last.remember({ planModelId: 'plan1', writingModelId: 'other' })
    expect(state).toEqual({ planModelId: 'plan1', writingModelId: 'other' })
    await last.remember({ planModelId: null, writingModelId: 'other' })
    expect(state).toEqual({ planModelId: '', writingModelId: 'other' })
    await last.remember({ planModelId: 'other', writingModelId: 'other' })
    expect(state).toEqual({ planModelId: '', writingModelId: 'other' })
    const n = sets.length
    await last.remember({ planModelId: null, writingModelId: 'other' })
    expect(sets).toHaveLength(n)
    await last.remember({ planModelId: 'plan1', writingModelId: null })
    expect(state).toEqual({ planModelId: 'plan1', writingModelId: '' })
  })

  it('overlapping remember calls take turns: the last one wins whole, none is lost half-way', async () => {
    const state = { planModelId: '', writingModelId: '' }
    const order: string[] = []
    const last = new LastGuidedModels(
      {
        get: () => state,
        set: async (n) => {
          await new Promise((r) => setTimeout(r, order.length === 0 ? 20 : 1))
          order.push(`${n.planModelId}/${n.writingModelId}`)
          Object.assign(state, n)
        }
      },
      () => true
    )
    last.note({ planModelId: 'a', writingModelId: 'b' })
    last.note({ planModelId: 'c', writingModelId: 'd' })
    await last.remember({ planModelId: 'e', writingModelId: 'f' })
    expect(order).toEqual(['a/b', 'c/d', 'e/f'])
    expect(state).toEqual({ planModelId: 'e', writingModelId: 'f' })
  })

  it('a job remembers the pair it runs with; a one-model story stores the Planning half as none', async () => {
    const { last, state } = lastModels({ planModelId: '', writingModelId: '' })
    const { p } = await twoModelProject([qaReply(2)], { last })
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    await jobEnd(p.w, q.id)
    await settle()
    expect(state).toEqual({ planModelId: 'plan1', writingModelId: 'write1' })
    // A story that uses one model (plan equals writing, or none) remembers the Planning half as none.
    const one = lastModels({ planModelId: 'plan1', writingModelId: 'other' })
    const q2 = await twoModelProject([qaReply(2)], { plan: null, last: one.last })
    const j = jobOf(await q2.p.w.call('guided:sceneJob', { folder: q2.p.folder, sceneId: q2.p.A.id, kind: 'questions', mode: 'first' }))
    await jobEnd(q2.p.w, j.id)
    await settle()
    expect(one.state).toEqual({ planModelId: '', writingModelId: 'write1' })
  })

  it('an assist job (bible wizard) remembers its pair too, and a failing save never fails the job', async () => {
    const { last, state } = lastModels({ planModelId: '', writingModelId: '' })
    const { p } = await twoModelProject([json({ values: { role: 'Hero' } })], { last })
    const a = await p.w.call<{ id: string }>('guided:assist', { folder: p.folder, kind: 'fill', template: 'character', values: { summary: 'A smuggler.', role: '' }, before: {}, name: 'Wren' })
    await waitJobs(p, a.id)
    await settle()
    expect(state).toEqual({ planModelId: 'plan1', writingModelId: 'write1' })
    const broken = new LastGuidedModels({ get: () => ({ planModelId: '', writingModelId: '' }), set: async () => { throw new Error('disk full') } }, () => true)
    const q = await twoModelProject([qaReply(2)], { last: broken })
    const j = jobOf(await q.p.w.call('guided:sceneJob', { folder: q.p.folder, sceneId: q.p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(q.p.w, j.id)).status).toBe('done')
  })

  it('guided:setSetup does not remember anything', async () => {
    const { last, sets } = lastModels({ planModelId: '', writingModelId: '' })
    const p = await jobsProject([], {}, { lastModels: last })
    await p.w.novel.projectPatch(p.folder, { modelId: 'write1' })
    const story = await p.w.call<{ rev: number }>('guided:start', p.folder, {})
    await p.w.call('guided:setSetup', p.folder, story.rev, { planModelId: 'plan1' })
    await settle()
    expect(sets).toHaveLength(0)
  })

  it('guided:start fills a new story from the pair but does not change the memory itself', async () => {
    const { last, state, sets } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null })
    await settle()
    expect(story.setup.planModelId).toBe('plan1')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('write1')
    expect(sets).toHaveLength(0)
    expect(state).toEqual({ planModelId: 'plan1', writingModelId: 'write1' })
  })

  it('the Writing fill is a compare-and-set: a model chosen inside the store just before the write is kept', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    const realPatch = p.w.novel.projectPatch.bind(p.w.novel)
    let seen = 0
    p.w.novel.projectPatch = (async (f: string, patch: { modelId?: string | null }, expect?: unknown) => {
      // The user picks a model after the handler decided to fill and before its write lands.
      if (expect && ++seen === 1) await realPatch(f, { modelId: 'other' })
      return realPatch(f, patch as never, expect as never)
    }) as never
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, {})
    expect(seen).toBe(1)
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('other')
    expect(story.setup.planModelId).toBe('plan1') // 'other' differs from the remembered Planning model
  })

  it('the Planning model is decided after the fresh read: a model chosen meanwhile that equals it means no key', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    const realPatch = p.w.novel.projectPatch.bind(p.w.novel)
    let fired = false
    p.w.novel.projectPatch = (async (f: string, patch: never, expect?: never) => {
      if (expect && !fired) {
        fired = true
        await realPatch(f, { modelId: 'plan1' })
      }
      return realPatch(f, patch, expect)
    }) as never
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, {})
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('plan1')
    expect('planModelId' in story.setup).toBe(false)
  })

  it('a failing Writing fill starts without the remembered Planning model', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    const realPatch = p.w.novel.projectPatch.bind(p.w.novel)
    p.w.novel.projectPatch = (async () => {
      throw new Error('disk full')
    }) as never
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, {})
    p.w.novel.projectPatch = realPatch
    expect('planModelId' in story.setup).toBe(false)
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
  })

  it('the store compare-and-set on modelId refuses when the project already has a model', async () => {
    const p = await jobsProject([], {})
    await p.w.novel.projectPatch(p.folder, { modelId: 'other' })
    await expect(p.w.novel.projectPatch(p.folder, { modelId: 'write1' }, { modelId: null })).rejects.toThrow('changed elsewhere')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('other')
  })

  it('guided:start does not touch a project that is already a story', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    await p.w.store.start(p.folder, {})
    await expect(p.w.call('guided:start', p.folder, {})).rejects.toThrow('already a guided story')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
  })

  it('guided:start never overwrites a model the project has or a Planning model the request gives', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    await p.w.novel.projectPatch(p.folder, { modelId: 'other' })
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, { planModelId: 'write1' })
    expect(story.setup.planModelId).toBe('write1')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('other')
  })

  it('guided:start with an empty pair starts a story with one model (no key, project untouched)', async () => {
    const { last } = lastModels({ planModelId: '', writingModelId: '' })
    const p = await jobsProject([], {}, { lastModels: last })
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, {})
    expect('planModelId' in story.setup).toBe(false)
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
  })

  it('an invalid start request changes nothing: no fill, memory untouched', async () => {
    const { last, sets } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    await expect(p.w.call('guided:start', p.folder, { notASetupKey: 1 })).rejects.toThrow()
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
    expect((await p.w.store.read(p.folder)).story).toBeNull()
    expect(sets).toHaveLength(0)
  })

  it('a failed story write after the fill undoes the fill, but never a model chosen meanwhile', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    const realStart = p.w.store.start.bind(p.w.store)
    p.w.store.start = (async () => {
      throw new Error('write failed')
    }) as never
    await expect(p.w.call('guided:start', p.folder, {})).rejects.toThrow('write failed')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBeNull()
    // The user picks another model while the story write fails: the undo finds a different value and leaves it.
    p.w.store.start = (async () => {
      await p.w.novel.projectPatch(p.folder, { modelId: 'other' })
      throw new Error('write failed')
    }) as never
    await p.w.novel.projectPatch(p.folder, { modelId: null })
    await expect(p.w.call('guided:start', p.folder, {})).rejects.toThrow('write failed')
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('other')
    p.w.store.start = realStart
  })

  it('guided:start decides both halves from one snapshot of the pair', async () => {
    const { last } = lastModels({ planModelId: 'plan1', writingModelId: 'write1' })
    const p = await jobsProject([], {}, { lastModels: last })
    const realPatch = p.w.novel.projectPatch.bind(p.w.novel)
    p.w.novel.projectPatch = (async (f: string, patch: never, expect?: never) => {
      const r = await realPatch(f, patch, expect)
      // Another story's job notes a different pair between the Writing fill and the Planning decision.
      if (expect) last.note({ planModelId: 'other', writingModelId: 'other' })
      return r
    }) as never
    const story = await p.w.call<{ setup: GuidedSetup }>('guided:start', p.folder, {})
    expect((await p.w.novel.projectState(p.folder)).project.modelId).toBe('write1')
    expect(story.setup.planModelId).toBe('plan1')
  })

  it('pair() sees a just-noted pair before the disk write finishes', () => {
    const last = new LastGuidedModels({ get: () => ({ planModelId: '', writingModelId: '' }), set: () => new Promise<void>(() => undefined) }, (id) => id !== 'gone')
    last.note({ planModelId: 'plan1', writingModelId: 'write1' })
    expect(last.pair()).toEqual({ planModelId: 'plan1', writingModelId: 'write1' })
    last.note({ planModelId: 'plan1', writingModelId: 'plan1' })
    expect(last.pair()).toEqual({ planModelId: null, writingModelId: 'plan1' })
    last.note({ planModelId: 'gone', writingModelId: 'write1' })
    expect(last.pair()).toEqual({ planModelId: null, writingModelId: 'write1' })
  })

  it('a job whose model cannot be loaded, or that was stopped, notes nothing', async () => {
    const { last, sets } = lastModels({ planModelId: '', writingModelId: '' })
    const { p, models } = await twoModelProject([qaReply(2)], { last })
    models.insts.delete('plan1')
    models.ensure = (async () => {
      throw new Error('Out of memory.')
    }) as never
    const q = jobOf(await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'questions', mode: 'first' }))
    expect((await jobEnd(p.w, q.id)).status).toBe('error')
    await settle()
    expect(sets).toHaveLength(0)
  })
})

const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 30))
// ---------------------------------------------------------------------------------------------
// The real seam: InstanceManager.estimateLoad and modelsAdapter (what main wires in).
// ---------------------------------------------------------------------------------------------

describe('the instance manager and the models adapter', () => {
  const entryOf = (id: string, extra: Partial<ModelEntry> = {}): ModelEntry => ({ id, name: id, folder: '', path: `C:\\LLM\\${id}.gguf`, files: [], sizeBytes: 1e9, info: null, modifiedAt: 0, ...extra })
  const estimateOf = (verdict: MemoryEstimate['verdict']): MemoryEstimate => ({ verdict }) as MemoryEstimate

  function manager(over: Partial<InstanceManagerDeps> = {}) {
    const asked: { getDefaults: [string, string | undefined][]; estimate: [string, LoadConfig, readonly string[] | undefined][] } = { getDefaults: [], estimate: [] }
    const cfg = { ...DEFAULT_LOAD_CONFIG, contextLength: 12345 }
    const mgr = new InstanceManager({
      engine: {} as never,
      getModel: (id) => (id === 'missing' ? undefined : id === 'cloudy' ? entryOf(id, { cloud: {} as never }) : id === 'vast/big' ? entryOf(id, { remote: true }) : entryOf(id)),
      draftFor: () => undefined,
      getDefaults: (id, mode) => {
        asked.getDefaults.push([id, mode])
        return cfg
      },
      unloadPreviousOnLoad: () => true,
      estimate: (model, config, kept) => {
        asked.estimate.push([model.id, config, kept])
        return estimateOf('fits')
      },
      pidFile: 'unused.json',
      onChange: () => undefined,
      onError: () => undefined,
      ...over
    })
    return { mgr, asked, cfg }
  }

  it('estimateLoad uses the model\'s saved settings for the mode and counts the kept models, never the model itself', () => {
    const { mgr, asked, cfg } = manager()
    expect(mgr.estimateLoad('write1', 'writing', ['plan1', 'write1'])).toBe('fits')
    expect(asked.getDefaults).toEqual([['write1', 'writing']])
    expect(asked.estimate).toEqual([['write1', cfg, ['plan1']]])
  })

  it('estimateLoad reads every verdict, and "unknown" for a cloud or rental model, a missing model, no estimate or an error', () => {
    for (const v of ['fits', 'partial', 'tight', 'unknown'] as const) expect(manager({ estimate: () => estimateOf(v) }).mgr.estimateLoad('m', 'writing', [])).toBe(v)
    const { mgr } = manager()
    for (const id of ['cloudy', 'vast/big', 'missing']) expect(mgr.estimateLoad(id, 'writing', [])).toBe('unknown')
    expect(manager({ estimate: () => null }).mgr.estimateLoad('m', 'writing', [])).toBe('unknown')
    expect(
      manager({
        estimate: () => {
          throw new Error('no gpu info')
        }
      }).mgr.estimateLoad('m', 'writing', [])
    ).toBe('unknown')
  })

  it('modelsAdapter forwards keep, the estimate, the users and the unload to the instance manager', async () => {
    const calls: unknown[][] = []
    const inst = { modelId: 'write1', instanceId: 'i1', modelName: 'write1', contextLength: 8192, status: 'ready', startedAt: 1, config: DEFAULT_LOAD_CONFIG } as unknown as LoadedInstance
    const instances = {
      readyFor: () => inst,
      list: () => [inst],
      ensure: async (...a: unknown[]) => {
        calls.push(['ensure', ...a])
        return { instance: inst, started: true }
      },
      estimateLoad: (...a: unknown[]) => (calls.push(['estimateLoad', ...a]), 'tight'),
      usersOf: (...a: unknown[]) => (calls.push(['usersOf', ...a]), 2),
      unload: async (...a: unknown[]) => void calls.push(['unload', ...a])
    }
    const models = modelsAdapter({ list: () => [entryOf('write1')] }, instances as never)
    await models.ensure('write1', 'writing', { keep: ['plan1'] })
    await models.ensure('write1', 'writing')
    expect(models.fit?.('write1', 'writing', ['plan1'])).toBe('tight')
    expect(models.usersOf?.('i1')).toBe(2)
    await models.unload?.('i1')
    expect(calls).toEqual([
      ['ensure', 'write1', 'writing', { keep: ['plan1'] }],
      ['ensure', 'write1', 'writing'],
      ['estimateLoad', 'write1', 'writing', ['plan1']],
      ['usersOf', 'i1'],
      ['unload', 'i1']
    ])
  })
})