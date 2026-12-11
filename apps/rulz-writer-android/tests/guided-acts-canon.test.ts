import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedActGuide, GuidedActProposal, GuidedPlanFile, GuidedPlanJob, GuidedStory } from '../src/shared/guided'
import {
  GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE,
  GUIDED_ACT_CONFLICT_MESSAGE,
  GUIDED_ACT_ORDER_WARNING,
  GUIDED_ACT_OVERFULL_MESSAGE,
  GUIDED_ACT_RENAME_SWAP_MESSAGE,
  GUIDED_ACTS_FULL_MESSAGE,
  GUIDED_CANON_INVALID_MESSAGE,
  GUIDED_OTHER_CHAPTERS_LABEL,
  GUIDED_STALE_CHECK_MESSAGE,
  guidedActSumMessage,
  guidedChecklist
} from '../src/shared/guided'
import { actsCanonHash, matchActCounts } from '../src/shared/guidedPlan'
import type { NovelChapter, NovelProjectState, NovelScene } from '../src/shared/novel'

// The Act guide and Canon rules on the phone (0.59.0): the capability flag, the checklist, the Canon rules form and its
// merge, the act suggestion (edit, Accept, Redo, Discard), the accepted guide (save, remove), the Chapter guide under
// act headings, the Plan chapters sheet's counts, the Story check's stale note, and an older computer that is sent
// nothing new.

vi.mock('../src/lib/native', () => ({ loadPref: async (_k: string, fallback: unknown) => fallback, savePref: async () => undefined }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() } }))

type Handler = (...args: unknown[]) => unknown
const handlers: Record<string, Handler> = {}
const calls: { channel: string; args: unknown[] }[] = []
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const h = handlers[channel]
      if (!h) throw new Error(`no handler for ${channel}`)
      return h(...args)
    },
    on: () => () => undefined
  }
}))

const { useGuided } = await import('../src/stores/guided')
const { useGuidedPlan } = await import('../src/stores/guidedPlan')
const { useProject } = await import('../src/stores/project')
const plan = await import('../src/lib/guidedPlan')
const canon = await import('../src/lib/guidedCanon')
const { toast } = await import('sonner')

const FOLDER = 'C:\\Novels\\Ferry'
const story = (extra: Partial<GuidedStory['setup']> = {}, rev = 1): GuidedStory => ({
  format: 1,
  rev,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...extra }
})
const planFile = (over: Partial<GuidedPlanFile> = {}): GuidedPlanFile => ({ format: 1, rev: 1, chapters: null, redo: [], scenes: [], check: null, ...over })
const sent = (channel: string): { channel: string; args: unknown[] }[] => calls.filter((c) => c.channel === channel)

const scene = (id: string, extra: Partial<NovelScene> = {}): NovelScene => ({
  id,
  title: id,
  file: `${id}.md`,
  beats: 'b',
  summary: '',
  summaryOf: '',
  status: 'beats',
  pov: null,
  present: [],
  sticky: [],
  targetWords: null,
  ...extra
})
const chapter = (id: string, act: string, extra: Partial<NovelChapter> = {}): NovelChapter => ({ id, title: `Title ${id}`, act, summary: 'S', summaryOf: '', scenes: [scene(`${id}s`)], ...extra })
const outline = (chapters: NovelChapter[]) => ({ format: 1, chapters })

const A1 = 'a-aaaaaaaaaa'
const A2 = 'a-bbbbbbbbbb'
const A3 = 'a-cccccccccc'
const guideOf = (split: 'model' | 'author', counts: [number | null, number | null, number | null] = [null, null, null]): GuidedActGuide => ({
  split,
  list: [
    { id: A1, name: 'Act I', summary: 'Setup', chapters: counts[0] },
    { id: A2, name: 'Act II', summary: 'Trouble', chapters: counts[1] },
    { id: A3, name: 'Act III', summary: 'Payoff', chapters: counts[2] }
  ]
})
const proposal = (over: Partial<GuidedActProposal> = {}): GuidedActProposal => ({
  jobId: 'j1',
  at: '2026-12-11T10:00:00.000Z',
  modelId: 'm',
  note: '',
  warnings: [],
  id: 'g-000000000007',
  kind: 'acts',
  basis: { acts: null },
  acts: [
    { id: A1, name: 'Act I', summary: 'Setup' },
    { id: A2, name: 'Act II', summary: 'Trouble' }
  ],
  ...over
})

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  useGuided.getState().reset()
  vi.mocked(toast.error).mockClear()
  vi.mocked(toast.success).mockClear()
  handlers['guided:jobs'] = () => []
  handlers['guided:planJobs'] = () => []
  handlers['novel:openProject'] = () => useProject.getState().state
})

const load = async (actsCanon: boolean, s: GuidedStory = story(), p: GuidedPlanFile = planFile(), chapters: NovelChapter[] = []): Promise<void> => {
  useProject.setState({ state: { folder: FOLDER, project: { title: 'Ferry', povTense: '' }, bible: [], outline: outline(chapters), words: {} } as unknown as NovelProjectState })
  handlers['guided:get'] = () => ({ story: s, damaged: null, docs: [], plan: p, planDamaged: null, ...(actsCanon ? { actsCanon: true } : {}) })
  await useGuided.getState().load(FOLDER)
}

describe('acts and canon: the capability', () => {
  it('guided:get with actsCanon turns the controls on; without it they are off, and a reload follows', async () => {
    await load(true)
    expect(useGuidedPlan.getState().actsCanon).toBe(true)
    await load(false)
    expect(useGuidedPlan.getState().actsCanon).toBe(false)
  })

  it('a switch to another project starts with the flag off', async () => {
    await load(true)
    useGuided.getState().reset()
    expect(useGuidedPlan.getState().actsCanon).toBe(false)
  })
})

describe('acts and canon: the checklist', () => {
  const state = { bible: [], style: { text: 'Plain.' }, outline: outline([]), words: {}, project: { title: 'T', povTense: '' } } as never

  it('both items are in the list, in place, when the computer knows them', () => {
    const ids = guidedChecklist(state, [], story(), planFile(), true).items.map((i) => i.id)
    expect(ids.indexOf('canonRules')).toBe(ids.indexOf('world') + 1)
    expect(ids.indexOf('actGuide')).toBe(ids.indexOf('chapterGuide') - 1)
  })

  it('an older computer gets neither item', () => {
    const ids = guidedChecklist(state, [], story(), planFile(), false).items.map((i) => i.id)
    expect(ids).not.toContain('canonRules')
    expect(ids).not.toContain('actGuide')
  })

  it('captions say rules and acts, singular for one', () => {
    const items = guidedChecklist(state, [], story({ canonRules: ['One rule.'] }), planFile({ actGuide: guideOf('model') }), true).items
    const item = (id: string) => items.find((i) => i.id === id)!
    expect(plan.checklistCaption(item('canonRules'))).toBe('1 rule')
    expect(plan.checklistCaption(item('actGuide'))).toBe('3 acts')
    expect(plan.checklistCaption({ id: 'canonRules', count: 2 })).toBe('2 rules')
    expect(plan.checklistCaption({ id: 'actGuide', count: 1 })).toBe('1 act')
    expect(plan.checklistCaption({ id: 'chapterGuide', count: 1 })).toBe('1 chapter')
    expect(plan.checklistCaption({ id: 'characters', count: 4 })).toBe('4 so far')
    expect(plan.checklistCaption({ id: 'actGuide', count: 0 })).toBeNull()
    expect(plan.checklistCaption({ id: 'overview', count: 1 })).toBeNull()
  })

  it('opening the items shows their screens', async () => {
    await load(true)
    useGuided.getState().showCanon()
    expect(useGuided.getState().screen).toBe('canon')
    expect(useGuided.getState().canon).toEqual({ text: '', before: [] })
    useGuided.getState().showActs()
    expect(useGuided.getState().screen).toBe('acts')
    useGuided.getState().showChecklist()
    expect(useGuided.getState().canon).toBeNull()
  })
})

describe('canon rules: the form', () => {
  it('starts with the saved rules, one per line', () => {
    expect(canon.openCanon(story({ canonRules: ['Magic costs blood.', 'No guns.'] }))).toEqual({ text: 'Magic costs blood.\nNo guns.', before: ['Magic costs blood.', 'No guns.'] })
  })

  it('sends canonRules only when the rules changed, null when they are all gone', () => {
    const f = canon.openCanon(story({ canonRules: ['A.', 'B.'] }))
    expect(canon.canonPatch(f)).toBeNull()
    // Blank lines and spaces are not a change.
    expect(canon.canonPatch({ ...f, text: ' A.\n\n  B. \n' })).toBeNull()
    expect(canon.canonPatch({ ...f, text: 'A.\nB.\nC.' })).toEqual({ canonRules: ['A.', 'B.', 'C.'] })
    expect(canon.canonPatch({ ...f, text: '\n \n' })).toEqual({ canonRules: null })
  })

  it('blocks Save with the sentence while the rules break a limit', () => {
    const f = canon.openCanon(story())
    expect(canon.canonProblem({ ...f, text: 'x'.repeat(501) })).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canon.canonProblem({ ...f, text: Array.from({ length: 51 }, (_, i) => `r${i}`).join('\n') })).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canon.canonProblem({ ...f, text: Array.from({ length: 21 }, () => 'y'.repeat(499)).join('\n') })).toBe(GUIDED_CANON_INVALID_MESSAGE)
    expect(canon.canonProblem({ ...f, text: 'Fine.' })).toBeNull()
  })

  it('a change from another screen follows when untouched and never overwrites what the author typed', () => {
    const before = canon.openCanon(story({ canonRules: ['A.'] }))
    const other = story({ canonRules: ['A.', 'B.'] }, 2)
    expect(canon.rebaseCanon(before, other)).toEqual({ text: 'A.\nB.', before: ['A.', 'B.'] })
    const typed = { ...before, text: 'A.\nMine.' }
    const waiting = canon.rebaseCanon(typed, other)
    // The old base stays and the other screen's rules wait: Save is blocked until one is picked.
    expect(waiting).toEqual({ text: 'A.\nMine.', before: ['A.'], elsewhere: ['A.', 'B.'] })
    expect(canon.canonWaiting(waiting)).toBe(true)
    expect(canon.takeCanonTheirs(waiting)).toEqual({ text: 'A.\nB.', before: ['A.', 'B.'] })
    const mine = canon.keepCanonMine(waiting)
    expect(mine).toEqual({ text: 'A.\nMine.', before: ['A.', 'B.'] })
    expect(canon.canonWaiting(mine)).toBe(false)
    expect(canon.canonPatch(mine)).toEqual({ canonRules: ['A.', 'Mine.'] })
    // The same change on the other screen as typed here is nothing to decide; an unrelated event keeps the base.
    expect(canon.rebaseCanon({ ...before, text: 'A.\nB.' }, other)).toEqual({ text: 'A.\nB.', before: ['A.', 'B.'] })
    expect(canon.rebaseCanon(typed, story({ canonRules: ['A.'] }, 2))).toEqual({ text: 'A.\nMine.', before: ['A.'] })
  })

  it('the store: the story changing elsewhere merges into the open form', async () => {
    await load(true, story({ canonRules: ['A.'] }))
    useGuided.getState().showCanon()
    useGuided.getState().setCanonText('A.\nMine.')
    useGuided.getState().change({ folder: FOLDER, kind: 'setup', story: story({ canonRules: ['Z.'] }, 2) } as never)
    expect(useGuided.getState().canon).toEqual({ text: 'A.\nMine.', before: ['A.'], elsewhere: ['Z.'] })
    // Save is blocked until one is picked, and nothing is sent.
    handlers['guided:setSetup'] = (_f, _rev, patch) => story(patch as never, 3)
    expect(await useGuided.getState().saveCanon()).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(0)
    useGuided.getState().keepCanonMine()
    expect(useGuided.getState().canon).toEqual({ text: 'A.\nMine.', before: ['Z.'] })
    expect(await useGuided.getState().saveCanon()).toBe(true)
    expect(sent('guided:setSetup')[0].args).toEqual([FOLDER, 2, { canonRules: ['A.', 'Mine.'] }])
    useGuided.getState().showCanon()
    useGuided.getState().change({ folder: FOLDER, kind: 'setup', story: story({ canonRules: ['Y.'] }, 4) } as never)
    expect(useGuided.getState().canon).toEqual({ text: 'Y.', before: ['Y.'] })
    useGuided.getState().setCanonText('Mine')
    useGuided.getState().change({ folder: FOLDER, kind: 'setup', story: story({ canonRules: ['Q.'] }, 5) } as never)
    useGuided.getState().useCanonTheirs()
    expect(useGuided.getState().canon).toEqual({ text: 'Q.', before: ['Q.'] })
  })

  it('Save sends the setup patch with canonRules only, on the story rev', async () => {
    await load(true, story({}, 4))
    handlers['guided:setSetup'] = (_f, _rev, patch) => story(patch as never, 5)
    useGuided.getState().showCanon()
    useGuided.getState().setCanonText('Magic always costs blood.\n')
    expect(await useGuided.getState().saveCanon()).toBe(true)
    const [call] = sent('guided:setSetup')
    expect(call.args).toEqual([FOLDER, 4, { canonRules: ['Magic always costs blood.'] }])
    expect(useGuided.getState().canon).toEqual({ text: 'Magic always costs blood.\n', before: ['Magic always costs blood.'] })
    // Nothing changed now: another Save sends nothing.
    expect(await useGuided.getState().saveCanon()).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(1)
  })

  it('an invalid text is not sent', async () => {
    await load(true)
    useGuided.getState().showCanon()
    useGuided.getState().setCanonText('x'.repeat(600))
    expect(await useGuided.getState().saveCanon()).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(0)
  })

  it('an older computer is never sent canonRules, even from a screen opened before the flag changed', async () => {
    await load(true)
    useGuided.getState().showCanon()
    useGuided.getState().setCanonText('A rule.')
    await load(false)
    expect(await useGuided.getState().saveCanon()).toBe(false)
    expect(sent('guided:setSetup')).toHaveLength(0)
    expect(toast.error).toHaveBeenCalledWith(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
  })
})

describe('act guide: requests and job text', () => {
  it('Suggest acts sends planActs with the optional note, and the job has its title', async () => {
    await load(true)
    handlers['guided:planJob'] = (req) => ({ id: 'j9', kind: 'planActs', folder: FOLDER, status: 'queued', warnings: [], failed: [], proposalIds: [], progress: null, error: null, req }) as never
    const job = await useGuidedPlan.getState().start(plan.planActsRequest(FOLDER, ' three acts '))
    expect(job?.id).toBe('j9')
    expect(sent('guided:planJob')[0].args[0]).toEqual({ kind: 'planActs', folder: FOLDER, note: 'three acts' })
    expect(plan.planActsRequest(FOLDER, '')).toEqual({ kind: 'planActs', folder: FOLDER, note: '' })
    expect(plan.planJobTitle({ kind: 'planActs', status: 'writing', progress: null } as unknown as GuidedPlanJob)).toBe('Suggesting acts…')
  })

  it('an older computer is never sent planActs', async () => {
    await load(false)
    handlers['guided:planJob'] = () => ({ id: 'j9' })
    expect(await useGuidedPlan.getState().start(plan.planActsRequest(FOLDER, ''))).toBeNull()
    expect(sent('guided:planJob')).toHaveLength(0)
    expect(toast.error).toHaveBeenCalledWith(GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE)
  })
})

describe('act guide: the suggestion draft', () => {
  it('starts from the proposal with the model deciding the split', () => {
    const d = plan.actDraftOfProposal(proposal())
    expect(d.split).toBe('model')
    expect(d.list.map((a) => [a.id, a.name, a.summary, a.chapters])).toEqual([
      [A1, 'Act I', 'Setup', ''],
      [A2, 'Act II', 'Trouble', '']
    ])
  })

  it('add, remove and move work, new acts have no id, and at most 20 acts', () => {
    let d = plan.actDraftOfProposal(proposal())
    d = plan.addActItem(d)
    expect(d.list[2]).toEqual({ id: '', name: '', summary: '', chapters: '' })
    d = { ...d, list: plan.moveItem(d.list, 2, -1) }
    expect(d.list.map((a) => a.id)).toEqual([A1, '', A2])
    d = { ...d, list: plan.removeItem(d.list, 0) }
    expect(d.list.map((a) => a.id)).toEqual(['', A2])
    let full = plan.actDraftOfProposal(proposal())
    for (let i = 0; i < 30; i++) full = plan.addActItem(full)
    expect(full.list).toHaveLength(20)
  })

  it('turns into a guide, or says why not', () => {
    const ok = plan.actGuideOfDraft(plan.actDraftOfProposal(proposal()))
    expect('guide' in ok && ok.guide).toEqual({
      split: 'model',
      list: [
        { id: A1, name: 'Act I', summary: 'Setup', chapters: null },
        { id: A2, name: 'Act II', summary: 'Trouble', chapters: null }
      ]
    })
    // An act without a name or text, and two acts with one name.
    const added = plan.addActItem(plan.actDraftOfProposal(proposal()))
    expect(plan.actGuideOfDraft(added)).toHaveProperty('problem')
    const same = { ...plan.actDraftOfProposal(proposal()), list: plan.patchItem(plan.actDraftOfProposal(proposal()).list, 1, { name: ' act i ' }) }
    expect(plan.actGuideOfDraft(same)).toEqual({ problem: 'Two acts have the same name: act i.' })
    expect(plan.actGuideOfDraft({ split: 'model', list: [] })).toHaveProperty('problem')
  })

  it('author counts must be whole numbers 1-100 and add up to the story chapters (the sum message)', () => {
    let d = { ...plan.actDraftOfProposal(proposal()), split: 'author' as const }
    expect(plan.actGuideOfDraft(d)).toHaveProperty('problem')
    d = { ...d, list: d.list.map((a, i) => ({ ...a, chapters: ['10', '20'][i] })) }
    const ok = plan.actGuideOfDraft(d)
    expect('guide' in ok && ok.guide.list.map((a) => a.chapters)).toEqual([10, 20])
    expect(plan.actDraftSum(d)).toBe(30)
    expect(plan.actDraftSumNote(d, 30, guidedActSumMessage)).toBeNull()
    expect(plan.actDraftSumNote(d, 24, guidedActSumMessage)).toBe(guidedActSumMessage(24))
    expect(plan.actDraftSumNote({ ...d, split: 'model' }, 24, guidedActSumMessage)).toBeNull()
    expect(plan.actGuideOfDraft({ ...d, list: plan.patchItem(d.list, 0, { chapters: '0' }) })).toHaveProperty('problem')
    expect(plan.actGuideOfDraft({ ...d, list: plan.patchItem(d.list, 0, { chapters: '2.5' }) })).toHaveProperty('problem')
    expect(plan.actGuideOfDraft({ ...d, list: plan.patchItem(d.list, 0, { chapters: '101' }) })).toHaveProperty('problem')
  })
})

describe('act guide: Accept, Redo, Discard', () => {
  const withProposal = async (actsCanon = true): Promise<void> => load(actsCanon, story(), planFile({ actProposal: proposal() }))

  it('sends the edited list with the proposal ids, "" for an added act, and the split and counts', async () => {
    await withProposal()
    const id = proposal().id
    const { editActs } = useGuidedPlan.getState()
    editActs(id, (d) => ({ ...plan.addActItem(d), split: 'author' }))
    editActs(id, (d) => ({ ...d, list: d.list.map((a, i) => (i === 2 ? { ...a, name: 'Act III', summary: 'End' } : a)).map((a, i) => ({ ...a, chapters: ['4', '5', '6'][i] })) }))
    handlers['guided:applyProposal'] = () => ({ ok: true, warnings: ['one'] })
    expect(await useGuidedPlan.getState().acceptActs(id)).toBe(true)
    expect(sent('guided:applyProposal')[0].args[0]).toEqual({
      folder: FOLDER,
      proposalId: id,
      kind: 'acts',
      guide: {
        split: 'author',
        list: [
          { id: A1, name: 'Act I', summary: 'Setup', chapters: 4 },
          { id: A2, name: 'Act II', summary: 'Trouble', chapters: 5 },
          { id: '', name: 'Act III', summary: 'End', chapters: 6 }
        ]
      }
    })
    expect(toast.success).toHaveBeenCalled()
    expect(useGuidedPlan.getState().actDrafts).toEqual({})
  })

  it('refuses to send a list the guide check rejects', async () => {
    await withProposal()
    useGuidedPlan.getState().editActs(proposal().id, (d) => plan.addActItem(d))
    handlers['guided:applyProposal'] = () => ({ ok: true, warnings: [] })
    expect(await useGuidedPlan.getState().acceptActs(proposal().id)).toBe(false)
    expect(sent('guided:applyProposal')).toHaveLength(0)
  })

  it('a conflict answer is kept as a sentence on the card, and "gone" reloads', async () => {
    await withProposal()
    handlers['guided:applyProposal'] = () => ({ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false })
    expect(await useGuidedPlan.getState().acceptActs(proposal().id)).toBe(false)
    expect(useGuidedPlan.getState().conflicts[proposal().id]).toEqual({ message: GUIDED_ACT_CONFLICT_MESSAGE, canForce: false })
    handlers['guided:applyProposal'] = () => ({ ok: false, reason: 'gone' })
    expect(await useGuidedPlan.getState().acceptActs(proposal().id)).toBe(false)
    expect(toast.error).toHaveBeenCalledWith('This was already accepted or rejected on another screen. It has been reloaded.')
  })

  it('Discard sends dropProposal and forgets the edits; an edited draft counts as unsaved text', async () => {
    await withProposal()
    const id = proposal().id
    expect(useGuidedPlan.getState().hasEdits()).toBe(false)
    useGuidedPlan.getState().editActs(id, (d) => ({ ...d, split: 'author' }))
    expect(useGuidedPlan.getState().hasEdits()).toBe(true)
    handlers['guided:dropProposal'] = () => undefined
    await useGuidedPlan.getState().reject(id)
    expect(sent('guided:dropProposal')[0].args).toEqual([FOLDER, id])
    expect(useGuidedPlan.getState().actDrafts).toEqual({})
  })

  it('an older computer is never sent an act Accept', async () => {
    await withProposal(false)
    handlers['guided:applyProposal'] = () => ({ ok: true, warnings: [] })
    expect(await useGuidedPlan.getState().acceptActs(proposal().id)).toBe(false)
    expect(sent('guided:applyProposal')).toHaveLength(0)
  })

  it('Redo with a note repeats planActs with that note', () => {
    expect(plan.planActsRequest(FOLDER, 'make it four acts')).toEqual({ kind: 'planActs', folder: FOLDER, note: 'make it four acts' })
  })
})

describe('act guide: the accepted guide', () => {
  const stored = guideOf('model')
  const withGuide = async (actsCanon = true): Promise<void> => load(actsCanon, story(), planFile({ actGuide: stored }))

  it('saves with the guide it started from as the basis', async () => {
    await withGuide()
    const next: GuidedActGuide = { ...stored, list: stored.list.map((a) => (a.id === A1 ? { ...a, name: 'Beginning' } : a)) }
    handlers['guided:saveActGuide'] = () => ({ ok: true, plan: planFile({ rev: 2, actGuide: next }), relabeled: 2 })
    expect(await useGuidedPlan.getState().saveActGuide(stored, next)).toEqual({ ok: true })
    expect(sent('guided:saveActGuide')[0].args[0]).toEqual({ folder: FOLDER, basis: stored, guide: next })
    expect(useGuidedPlan.getState().plan?.rev).toBe(2)
    expect(toast.success).toHaveBeenCalledWith('Saved. 2 chapters renamed to match.')
  })

  it('Remove the act guide sends guide null', async () => {
    await withGuide()
    handlers['guided:saveActGuide'] = () => ({ ok: true, plan: planFile({ rev: 2 }), relabeled: 0 })
    expect(await useGuidedPlan.getState().saveActGuide(stored, null)).toEqual({ ok: true })
    expect(sent('guided:saveActGuide')[0].args[0]).toEqual({ folder: FOLDER, basis: stored, guide: null })
    expect(useGuidedPlan.getState().plan?.actGuide).toBeUndefined()
  })

  it('a conflict comes back as its sentence, and the plan is read again', async () => {
    await withGuide()
    handlers['guided:saveActGuide'] = () => ({ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE })
    expect(await useGuidedPlan.getState().saveActGuide(stored, stored)).toEqual({ ok: false, message: GUIDED_ACT_CONFLICT_MESSAGE, conflict: true })
    expect(sent('guided:get').length).toBeGreaterThan(1)
  })

  it('a rename that swaps two names is refused here, with the sentence, and nothing is sent', async () => {
    await withGuide()
    const swapped: GuidedActGuide = { ...stored, list: [{ ...stored.list[0], name: 'Act II' }, { ...stored.list[1], name: 'Act I' }, stored.list[2]] }
    expect(plan.actGuideSaveRefusal(stored, swapped)).toBe(GUIDED_ACT_RENAME_SWAP_MESSAGE)
    expect(plan.actGuideSaveRefusal(stored, { ...stored, list: [{ ...stored.list[0], name: 'Beginning' }, ...stored.list.slice(1)] })).toBeNull()
    expect(await useGuidedPlan.getState().saveActGuide(stored, swapped)).toEqual({ ok: false, message: GUIDED_ACT_RENAME_SWAP_MESSAGE })
    expect(sent('guided:saveActGuide')).toHaveLength(0)
  })

  it('an older computer is never sent guided:saveActGuide, also from a sheet opened before the flag changed', async () => {
    await withGuide(true)
    await load(false)
    const res = await useGuidedPlan.getState().saveActGuide(stored, null)
    expect(res.ok).toBe(false)
    expect(sent('guided:saveActGuide')).toHaveLength(0)
  })
})

describe('chapter guide: act headings', () => {
  const chapters = [chapter('c1', 'Act I'), chapter('c2', 'act i '), chapter('c3', 'Act II'), chapter('c4', 'Mystery'), chapter('c5', '')]

  it('groups the chapters under their acts, in guide order, with Other chapters last', () => {
    const { headings, outOfOrder } = plan.chapterGuideActs(guideOf('model'), outline(chapters), {})
    expect(headings.map((h) => [h.name, h.chapterIds])).toEqual([
      ['Act I', ['c1', 'c2']],
      ['Act II', ['c3']],
      ['Act III', []],
      [GUIDED_OTHER_CHAPTERS_LABEL, ['c4', 'c5']]
    ])
    expect(headings[0].summary).toBe('Setup')
    expect(headings[0].caption).toBeNull()
    expect(outOfOrder).toBe(false)
  })

  it('author counts show "{have} of {count} chapters"', () => {
    const { headings } = plan.chapterGuideActs(guideOf('author', [3, 2, 1]), outline(chapters), {})
    expect(headings.map((h) => h.caption)).toEqual(['2 of 3 chapters', '1 of 2 chapters', '0 of 1 chapters', null])
  })

  it('warns when the chapters are out of order', () => {
    const { outOfOrder } = plan.chapterGuideActs(guideOf('model'), outline([chapter('c1', 'Act II'), chapter('c2', 'Act I')]), {})
    expect(outOfOrder).toBe(true)
    expect(GUIDED_ACT_ORDER_WARNING).toMatch(/out of order/)
  })

  it('a placeholder chapter is listed but not counted', () => {
    const blank: NovelChapter = { id: 'cb', title: 'Chapter 5', act: 'Act I', summary: '', summaryOf: '', scenes: [scene('cbs', { beats: '', status: 'idea' })] }
    const { headings } = plan.chapterGuideActs(guideOf('author', [3, 2, 1]), outline([chapter('c1', 'Act I'), blank]), {})
    expect(headings[0].chapterIds).toEqual(['c1', 'cb'])
    expect(headings[0].caption).toBe('1 of 3 chapters')
  })

  it('Act... sets the label through the chapter edit with the old label expected', () => {
    const edit = plan.chapterActEdit('c4', 'Mystery', ' Act II ')
    expect(edit.ops).toEqual([{ op: 'setChapter', chapterId: 'c4', field: 'act', value: 'Act II' }])
    expect(edit.expect).toEqual([{ chapter: 'c4', field: 'act', value: 'Mystery' }])
    expect(plan.chapterActEdit('c4', 'Act II', 'Act II').ops).toEqual([])
  })
})

describe('plan chapters sheet with a guide', () => {
  it('model mode: no per-act numbers, the sheet says how many acts the model splits over', () => {
    expect(plan.chaptersPlanView(guideOf('model'), outline([]), {}, 12)).toEqual({ kind: 'model', acts: 3 })
    expect(plan.planFix({ kind: 'model', acts: 3 })).toBeNull()
  })

  it('author mode: remaining counts per act and the total', () => {
    const v = plan.chaptersPlanView(guideOf('author', [4, 5, 3]), outline([chapter('c1', 'Act I'), chapter('c2', 'Act I'), chapter('c3', 'Act II')]), {}, 12)
    expect(v.kind).toBe('author')
    if (v.kind !== 'author') return
    expect(v.rows.map((r) => [r.name, r.have, r.count, r.remaining])).toEqual([
      ['Act I', 2, 4, 2],
      ['Act II', 1, 5, 4],
      ['Act III', 0, 3, 3]
    ])
    expect(v.total).toBe(9)
    expect(v.problem).toBeNull()
  })

  it('counts that do not add up: the sum sentence and "Use {sum} chapters"', () => {
    const v = plan.chaptersPlanView(guideOf('author', [4, 5, 3]), outline([]), {}, 20)
    expect(v.kind === 'author' && v.problem?.message).toBe(guidedActSumMessage(20))
    expect(plan.planFix(v)).toEqual({ kind: 'sum', label: 'Use 12 chapters', sum: 12 })
  })

  it('an over-full act: the refusal and "Match the counts to the chapters", then the sum', () => {
    const chapters = [chapter('c1', 'Act I'), chapter('c2', 'Act I'), chapter('c3', 'Act I')]
    const g = guideOf('author', [2, 5, 3])
    const v = plan.chaptersPlanView(g, outline(chapters), {}, 10)
    expect(v.kind === 'author' && v.problem?.message).toBe(GUIDED_ACT_OVERFULL_MESSAGE)
    expect(plan.planFix(v)).toEqual({ kind: 'match', label: 'Match the counts to the chapters', sum: 10 })
    const matched = matchActCounts(g, outline(chapters), {})
    expect(matched.list.map((a) => a.chapters)).toEqual([3, 5, 3])
    const after = plan.chaptersPlanView(matched, outline(chapters), {}, 10)
    expect(after.kind === 'author' && after.problem?.problem).toBe('sum')
    expect(plan.planFix(after)?.label).toBe('Use 11 chapters')
  })

  it('every act full and a chapter that matches no act are refused without a fix button', () => {
    const full = plan.chaptersPlanView(guideOf('author', [1, 1, 1]), outline([chapter('c1', 'Act I'), chapter('c2', 'Act II'), chapter('c3', 'Act III')]), {}, 3)
    expect(full.kind === 'author' && full.problem?.message).toBe(GUIDED_ACTS_FULL_MESSAGE)
    expect(plan.planFix(full)).toBeNull()
    const stray = plan.chaptersPlanView(guideOf('author', [1, 1, 1]), outline([chapter('c1', 'Elsewhere')]), {}, 3)
    expect(stray.kind === 'author' && stray.problem?.problem).toBe('unmatched')
    expect(plan.planFix(stray)).toBeNull()
  })
})

describe('story check: stale note', () => {
  const check = (guide: GuidedActGuide | null, rules: string[]) => ({ at: '2026-12-11T10:00:00.000Z', modelId: 'm', findings: [], warnings: [], basis: actsCanonHash(guide, rules) })

  it('says so when the guide or the rules changed since the check', () => {
    const p = planFile({ actGuide: guideOf('model'), check: check(guideOf('model'), ['A.']) as never })
    expect(plan.checkStaleNote(true, p, story({ canonRules: ['A.'] }))).toBeNull()
    expect(plan.checkStaleNote(true, p, story({ canonRules: ['A.', 'B.'] }))).toBe(GUIDED_STALE_CHECK_MESSAGE)
    expect(plan.checkStaleNote(true, { ...p, actGuide: undefined }, story({ canonRules: ['A.'] }))).toBe(GUIDED_STALE_CHECK_MESSAGE)
  })

  it('a check made before 0.59.0 with no guide and no rules is not stale, and an older computer never shows it', () => {
    const old = planFile({ check: { at: 'x', modelId: 'm', findings: [], warnings: [] } as never })
    expect(plan.checkStaleNote(true, old, story())).toBeNull()
    expect(plan.checkStaleNote(false, planFile({ actGuide: guideOf('model'), check: check(null, []) as never }), story())).toBeNull()
    expect(plan.checkStaleNote(true, planFile(), story())).toBeNull()
  })
})

describe('review fixes', () => {
  describe('rebaseActDraft: use my edits on the latest guide', () => {
    const D = 'a-dddddddddd'
    const old = guideOf('model')
    const withList = (g: GuidedActGuide, list: GuidedActGuide['list'], split = g.split): GuidedActGuide => ({ split, list })

    it('an untouched field follows the latest (counts matched elsewhere), an edited one is kept', () => {
      const latest = guideOf('author', [3, 4, 5])
      const mine = plan.actDraftOfGuide(old)
      mine.list[0].name = 'Act One'
      const r = plan.rebaseActDraft(mine, old, latest)
      expect(r.list.map((a) => a.chapters)).toEqual(['3', '4', '5'])
      expect(r.list[0].name).toBe('Act One')
      expect(r.list[1].name).toBe('Act II')
    })

    it('an edited count stays while the untouched summary follows the latest', () => {
      const latest = withList(old, old.list.map((a) => (a.id === A2 ? { ...a, summary: 'Worse trouble', chapters: 9 } : a)))
      const mine = plan.actDraftOfGuide(old)
      mine.list[1].chapters = '2'
      const r = plan.rebaseActDraft(mine, old, latest)
      expect(r.list[1]).toMatchObject({ id: A2, summary: 'Worse trouble', chapters: '2' })
    })

    it('the split follows the latest only when it was not changed here', () => {
      const latest = guideOf('author')
      expect(plan.rebaseActDraft(plan.actDraftOfGuide(old), old, latest).split).toBe('author')
      const mine = { ...plan.actDraftOfGuide(old), split: 'author' as const }
      expect(plan.rebaseActDraft(mine, old, guideOf('model')).split).toBe('author')
      const typed = { ...plan.actDraftOfGuide(guideOf('author')), split: 'model' as const }
      expect(plan.rebaseActDraft(typed, guideOf('author'), guideOf('author')).split).toBe('model')
    })

    it('an untouched act removed elsewhere is dropped', () => {
      const latest = withList(old, old.list.filter((a) => a.id !== A3))
      const r = plan.rebaseActDraft(plan.actDraftOfGuide(old), old, latest)
      expect(r.list.map((a) => a.id)).toEqual([A1, A2])
    })

    it('an edited act removed elsewhere is kept as a new act', () => {
      const latest = withList(old, old.list.filter((a) => a.id !== A3))
      const mine = plan.actDraftOfGuide(old)
      mine.list[2].summary = 'My payoff'
      const r = plan.rebaseActDraft(mine, old, latest)
      expect(r.list.map((a) => a.id)).toEqual([A1, A2, ''])
      expect(r.list[2]).toMatchObject({ name: 'Act III', summary: 'My payoff' })
    })

    it('an act added elsewhere is inserted after the nearest earlier act, or at the start', () => {
      const added = { id: D, name: 'Act IIb', summary: 'Twist', chapters: null }
      const mid = withList(old, [old.list[0], old.list[1], added, old.list[2]])
      expect(plan.rebaseActDraft(plan.actDraftOfGuide(old), old, mid).list.map((a) => a.id)).toEqual([A1, A2, D, A3])
      const first = withList(old, [added, ...old.list])
      expect(plan.rebaseActDraft(plan.actDraftOfGuide(old), old, first).list.map((a) => a.id)).toEqual([D, A1, A2, A3])
      // the nearest earlier act is gone from the draft (deleted here): it falls back to the one before that
      const mine = plan.actDraftOfGuide(old)
      mine.list.splice(1, 1)
      expect(plan.rebaseActDraft(mine, old, mid).list.map((a) => a.id)).toEqual([A1, D, A3])
    })

    it('an act the author deleted stays deleted even if the latest still has it', () => {
      const mine = plan.actDraftOfGuide(old)
      mine.list.splice(1, 1)
      const r = plan.rebaseActDraft(mine, old, guideOf('model', [1, 2, 3]))
      expect(r.list.map((a) => a.id)).toEqual([A1, A3])
      expect(r.list.map((a) => a.chapters)).toEqual(['1', '3'])
    })

    it('new acts typed here are kept, and the result is a valid guide', () => {
      const mine = plan.addActItem(plan.actDraftOfGuide(old))
      mine.list[3].name = 'Act IV'
      mine.list[3].summary = 'Coda'
      const r = plan.rebaseActDraft(mine, old, guideOf('model'))
      expect(r.list.map((a) => a.id)).toEqual([A1, A2, A3, ''])
      expect('guide' in plan.actGuideOfDraft(r)).toBe(true)
    })
  })
  it('a refused guide save by conflict says so, so the sheet offers the two ways out and never resends the old basis', async () => {
    await load(true, story(), planFile({ actGuide: guideOf('model') }))
    handlers['guided:saveActGuide'] = () => ({ ok: false, reason: 'conflict', message: GUIDED_ACT_CONFLICT_MESSAGE })
    const res = await useGuidedPlan.getState().saveActGuide(guideOf('model'), null)
    expect(res).toEqual({ ok: false, message: GUIDED_ACT_CONFLICT_MESSAGE, conflict: true })
  })

  it('an unchanged draft is not an edit', () => {
    const g = guideOf('model')
    expect(plan.isActDraftEdited(plan.actDraftOfGuide(g), plan.actDraftOfGuide(g))).toBe(false)
    expect(plan.isActDraftEdited(plan.addActItem(plan.actDraftOfGuide(g)), plan.actDraftOfGuide(g))).toBe(true)
  })

  it('act counts use started scenes (a version, a submitted round or an approval)', () => {
    const list = { scenes: { a: { sceneId: 's1', started: true, drafted: false }, b: { sceneId: 's2', started: false, drafted: true } } }
    expect([...plan.startedIds(list as never)]).toEqual(['s1'])
    expect([...plan.startedIds(null)]).toEqual([])
  })

  it('the unsupported message waits for the first answer: the plan store is set before the guided store is loaded', async () => {
    let seen: boolean | null = null
    const unsub = useGuided.subscribe((s) => {
      if (s.loaded && seen === null) seen = useGuidedPlan.getState().actsCanon
    })
    await load(true)
    unsub()
    expect(seen).toBe(true)
  })
})