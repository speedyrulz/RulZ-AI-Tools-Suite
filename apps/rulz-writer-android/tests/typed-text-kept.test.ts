import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { newSceneIndex } from '../src/shared/guidedScene'
import { mini, type Shown } from './miniRender'

// Text the author typed and the computer does not have yet: it outlives the app being closed by Android, a computer
// that got another address, a sheet closed by accident, and an answer that comes late.

// (Each start of the app imports its modules anew, which takes a while on a busy machine.)
vi.setConfig({ testTimeout: 30000 })

const store = new Map<string, string>()
let fail: 'read' | 'write' | null = null
vi.stubGlobal('localStorage', {
  getItem: (k: string) => {
    if (fail === 'read') throw new Error('no')
    return store.get(k) ?? null
  },
  setItem: (k: string, v: string) => {
    if (fail === 'write') throw new Error('full')
    store.set(k, v)
  },
  removeItem: (k: string) => void store.delete(k)
})
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }), addEventListener: () => undefined })
vi.stubGlobal('document', { visibilityState: 'visible', addEventListener: () => undefined, documentElement: { classList: { toggle: () => undefined }, style: {} } })
vi.stubGlobal('WebSocket', class {
  readyState = 0
  send(): void {}
  close(): void {}
})
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() } }))

const AT = '2026-12-11T10:00:00.000Z'
const F = 'C:\\Novels\\Ferry'
const view = (over: object = {}) => ({
  folder: F, sceneId: 's1', chapterId: 'c1',
  index: { ...newSceneIndex('s1', 'questions', AT), rev: 3, step: 'review', plans: [{ id: 'p', at: AT, from: 'ai' }], activePlan: 'p', versions: [{ id: 'v1', from: 'draft', parent: null, planId: 'p', note: '', modelId: 'm', at: AT, finish: 'done', words: 3, textHash: 't', beats: null }], activeVersion: 'v1', ...over },
  damaged: null, rounds: [], plan: null, change: null, continuity: null, damagedParts: [], staleBasis: [], file: { hash: 'f', words: 0, journal: false }, job: null
})
const story = { format: 1, id: 's', rev: 1, setup: { length: 'novel', planning: 'planner', canonRules: ['Magic costs blood.'] }, createdAt: AT, updatedAt: AT }
const chapters = { id: 'prop1', kind: 'chapters', basis: '', chapters: [{ title: 'One', act: '', summary: 'AI', cast: [] }], unresolved: [], note: '', modelId: 'm', createdAt: AT }
let answers: Record<string, (...a: unknown[]) => unknown> = {}

/** The app as it starts: every module anew, the phone's storage as it was. */
async function start(computer = 'pc1') {
  vi.resetModules()
  const { link } = await import('../src/lib/remote')
  Object.defineProperty(link, 'computerId', { get: () => computer, configurable: true })
  Object.defineProperty(link, 'connected', { get: () => true, configurable: true })
  ;(link as unknown as { invoke: unknown }).invoke = async (ch: string, ...a: unknown[]) => {
    if (answers[ch]) return answers[ch](...a)
    if (ch === 'guided:scene') return view()
    if (ch === 'guided:scenes') return { scenes: {} }
    if (ch === 'guided:versionText') return { text: 'The ferry left.', from: 0, live: false }
    if (ch === 'guided:get') return { story, damaged: null, docs: [], plan: { format: 1, rev: 1, chapters, redo: [], scenes: [], check: null }, planDamaged: null, actsCanon: true }
    return ch.endsWith('obs') ? [] : null
  }
  const keep = await import('../src/stores/guidedKeep')
  const { useGuidedScene } = await import('../src/stores/guidedScene')
  const { useGuided } = await import('../src/stores/guided')
  const { useGuidedPlan } = await import('../src/stores/guidedPlan')
  await keep.guidedReady()
  return { keep, scene: useGuidedScene, guided: useGuided, plan: useGuidedPlan }
}
const openScene = async (app: Awaited<ReturnType<typeof start>>) => {
  await app.scene.getState().loadList(F)
  await app.scene.getState().open('s1')
}

beforeEach(() => {
  store.clear()
  fail = null
  answers = {}
})
afterEach(() => vi.useRealTimers())

describe('Guided text after Android closed the app', () => {
  it('a scene text edited by hand is there again, on its computer only', async () => {
    let app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Two hours of my own typing.', { label: 'Your edit of the scene text' })
    await app.keep.flushGuided()
    app = await start('pc2')
    await openScene(app)
    expect(app.scene.getState().drafts).toEqual({})
    app = await start()
    await openScene(app)
    expect(Object.values(app.scene.getState().drafts)).toMatchObject([{ text: 'Two hours of my own typing.', ownerId: 'v1', conflict: false }])
    // Sent: it does not come back.
    app.scene.getState().removeDraft('versionEdit')
    await app.keep.flushGuided()
    app = await start()
    await openScene(app)
    expect(app.scene.getState().drafts).toEqual({})
  })

  it('is written by itself a moment after typing', async () => {
    const app = await start()
    await openScene(app)
    vi.useFakeTimers()
    app.scene.getState().setDraft('versionEdit', 0, 'Mine.')
    await vi.advanceTimersByTimeAsync(600)
    expect(store.get('guidedTyped')).toContain('Mine.')
  })

  it('a text whose version is gone is listed as Not sent, over restarts, each with an id of its own', async () => {
    let app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'First.')
    await app.keep.flushGuided()
    answers['guided:scene'] = () => view({ step: 'approved', rev: 4 })
    app = await start()
    await openScene(app)
    expect(app.scene.getState().notSent.map((n) => n.text)).toEqual(['First.'])
    await app.keep.flushGuided()
    delete answers['guided:scene']
    app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Second.')
    await app.keep.flushGuided()
    answers['guided:scene'] = () => view({ step: 'approved', rev: 6 })
    app = await start()
    await openScene(app)
    const both = app.scene.getState().notSent
    expect(both.map((n) => n.text)).toEqual(['First.', 'Second.'])
    app.scene.getState().dismissNotSent(both[1].id)
    expect(app.scene.getState().notSent.map((n) => n.text)).toEqual(['First.'])
  })

  it('stored text that could not be read at first is not written over, and nothing typed since is lost', async () => {
    let app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Before.')
    await app.keep.flushGuided()
    const before = store.get('guidedTyped')
    fail = 'read'
    app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Since.')
    await app.keep.flushGuided()
    expect(store.get('guidedTyped')).toBe(before)
    fail = null
    await app.keep.flushGuided()
    expect(Object.values(app.scene.getState().drafts).map((d) => d.text)).toEqual(['Since.'])
    expect(app.scene.getState().notSent.map((n) => n.text)).toEqual(['Before.'])
    expect(store.get('guidedTyped')).toContain('Since.')
  })

  it('says so when the phone could not write it, and tries again', async () => {
    const app = await start()
    const { toast } = await import('sonner')
    vi.mocked(toast.error).mockClear()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Mine.')
    fail = 'write'
    await app.keep.flushGuided()
    expect(toast.error).toHaveBeenCalledTimes(1)
    fail = null
    await app.keep.flushGuided()
    expect(store.get('guidedTyped')).toContain('Mine.')
  })

  it('a damaged value never breaks the start: the sound texts stay', async () => {
    const app = await start()
    await openScene(app)
    app.scene.getState().setDraft('versionEdit', 0, 'Mine.')
    await app.keep.flushGuided()
    const all = JSON.parse(store.get('guidedTyped')!) as { pc1: { forms: Record<string, unknown>; drafts: Record<string, unknown> } }
    all.pc1.forms.x = { folder: F, form: { key: 'x' }, at: 1 }
    all.pc1.drafts.y = 5
    store.set('guidedTyped', JSON.stringify(all))
    const again = await start()
    await openScene(again)
    expect(Object.values(again.scene.getState().drafts).map((d) => d.text)).toEqual(['Mine.'])
    expect(store.has('guidedTyped.corrupt')).toBe(true)
  })

  it('a wizard form opens again with its text and the request id of its first save; discarded, it does not', async () => {
    let app = await start()
    await app.guided.getState().load(F)
    app.guided.getState().openNew('character', 'Mara')
    app.guided.getState().setValue('summary', 'A pilot who cannot swim.')
    const form = app.guided.getState().form!
    await app.keep.flushGuided()
    app = await start()
    // What App.tsx does as the computer becomes known.
    app.guided.getState().reset(true)
    await app.guided.getState().load(F)
    expect(app.guided.getState().screen).toBe('form')
    expect(app.guided.getState().form).toEqual(form)
    // Leaving the project after "Discard and leave".
    app.guided.getState().reset()
    await app.keep.flushGuided()
    app = await start()
    await app.guided.getState().load(F)
    expect(app.guided.getState()).toMatchObject({ screen: 'checklist', form: null })
  })

  it('typed Canon rules and edited suggestions are there again', async () => {
    let app = await start()
    await app.guided.getState().load(F)
    app.guided.getState().showCanon()
    app.guided.getState().setCanonText('Magic costs blood.\nNobody returns from the sea.')
    app.plan.getState().editChapters('prop1', (list) => list.map((c) => ({ ...c, summary: 'My own summary' })))
    await app.keep.flushGuided()
    app = await start()
    await app.guided.getState().load(F)
    expect(app.guided.getState().screen).toBe('canon')
    expect(app.guided.getState().canon?.text).toBe('Magic costs blood.\nNobody returns from the sea.')
    expect(app.plan.getState().edits.prop1).toMatchObject({ chapters: [{ summary: 'My own summary' }] })
    expect(app.plan.getState().hasEdits()).toBe(true)
    // Closed (the screen asked first): gone.
    app.guided.getState().closeCanon()
    await app.keep.flushGuided()
    app = await start()
    await app.guided.getState().load(F)
    expect(app.guided.getState()).toMatchObject({ screen: 'checklist', canon: null })
  })
})

describe('the same computer paired again', () => {
  const pc = { name: 'desk', host: '100.1.1.1', port: 7421, token: 'tok' }
  const pair = async (list: object[], paired: typeof pc) => {
    store.set('computers', JSON.stringify(list))
    store.set('currentComputer', '"old"')
    vi.resetModules()
    const { useLink } = await import('../src/stores/link')
    const { link } = await import('../src/lib/remote')
    await useLink.getState().load()
    await useLink.getState().add(paired)
    link.disconnect()
    return useLink.getState()
  }
  it('keeps its id, which the unsent texts are kept under, when its port or address changed', async () => {
    for (const change of [{}, { port: 7500 }, { host: '100.9.9.9' }, { token: 'new' }]) {
      const s = await pair([{ id: 'old', ...pc }], { ...pc, ...change })
      expect(s.computers, JSON.stringify(change)).toEqual([{ id: 'old', ...pc, ...change }])
      expect(s.currentId).toBe('old')
    }
  })
  it('does not take another computer at the old address for it', async () => {
    const other = { id: 'other', ...pc, host: '100.2.2.2', token: 'other' }
    const s = await pair([other, { id: 'old', ...pc }], { ...pc, host: '100.2.2.2' })
    expect(s.computers).toEqual([other, { id: 'old', ...pc, host: '100.2.2.2' }])
    const two = await pair([{ id: 'old', ...pc }], { ...pc, port: 7500, token: 'b' })
    expect(two.computers).toHaveLength(2)
  })
})

describe('sheets with typed text', () => {
  const passage = { id: 'n1', parentId: null, input: { kind: 'start' }, text: 'You stand on the quay.', choices: [{ id: 'c', text: 'Go', nodeId: null }], ended: false, edited: false, rev: 1, createdAt: 1, state: { inventory: [], stats: { luck: 2 }, flags: [] } }
  const parts = async () => {
    const { EditSheet } = await import('../src/components/EditSheet')
    const { AskFirst } = await import('../src/components/ResultParts')
    const { Sheet } = await import('../src/components/ui')
    const back = (ui: ReturnType<typeof mini>): void => (ui.find((el) => el.type === Sheet).props.onOpenChange as (o: boolean) => void)(false)
    return { inside: [EditSheet, AskFirst, 'EditFooter'], back }
  }
  const labelled = (label: string) => (el: Shown): boolean => el.props['aria-label'] === label

  it('Edit passage: Back asks before typed text is dropped, and closes at once when there is none', async () => {
    const { inside, back } = await parts()
    const { EditPassageSheet } = await import('../src/components/adventure/EditPassageSheet')
    const onClose = vi.fn()
    const ui = mini(EditPassageSheet, { adventureId: 'a', node: passage, onClose, onSave: async () => 'ok' }, inside)
    back(ui)
    expect(onClose).toHaveBeenCalledTimes(1)
    ui.type(labelled('Passage'), 'A page I wrote myself.')
    back(ui)
    expect(onClose).toHaveBeenCalledTimes(1)
    ui.press('Keep editing')
    expect(ui.find(labelled('Passage')).props.value).toBe('A page I wrote myself.')
    back(ui)
    ui.press('Discard')
    expect(onClose).toHaveBeenCalledTimes(2)
  })

  it('Edit scene and Edit chapter: nothing can be typed or closed while Save is on its way, and Cancel asks', async () => {
    const { inside, back } = await parts()
    const { useProject } = await import('../src/stores/project')
    const { SceneEditSheet, ChapterEditSheet } = await import('../src/components/guided/EditSheets')
    const scene = { id: 's1', title: 'One', file: 's1.md', summary: '', beats: 'old', pov: null, present: [], status: 'draft', targetWords: null, threads: [] }
    const outline = { format: 1, chapters: [{ id: 'c1', title: 'C', act: '', summary: 'old', scenes: [scene] }] }
    for (const [sheet, props] of [[SceneEditSheet, { sceneId: 's1' }], [ChapterEditSheet, { chapterId: 'c1' }]] as const) {
      let answer = (_: 'ok' | 'error'): void => undefined
      useProject.setState({ state: { folder: 'F', project: { id: 'p', title: 'T' }, bible: [], words: {}, outline } as never, patchOutlineChecked: () => new Promise((r) => (answer = r as typeof answer)) })
      const onClose = vi.fn()
      const ui = mini(sheet as never, { ...props, onClose }, inside)
      const box = (el: Shown): boolean => el.props.value === 'old' || el.props.value === 'mine'
      ui.type(box, 'mine')
      ui.press('Cancel')
      expect(onClose).not.toHaveBeenCalled()
      ui.press('Keep editing')
      ui.press('Save')
      expect(ui.find((el) => el.type === 'fieldset').props.disabled).toBe(true)
      back(ui)
      answer('error')
      await new Promise((r) => setTimeout(r, 0))
      expect(onClose).not.toHaveBeenCalled()
      expect(ui.find((el) => el.type === 'fieldset').props.disabled).toBe(false)
      expect(ui.has(box)).toBe(true)
      ui.press('Save')
      answer('ok')
      await new Promise((r) => setTimeout(r, 0))
      expect(onClose).toHaveBeenCalledTimes(1)
    }
  })

  it('the outline asks for typed beats and notes, not for a title', async () => {
    const { holdsText } = await import('../src/components/OutlineSheet')
    const beats = { kind: 'beats' as const, key: 1, id: 's', value: 'x', before: 'x' }
    expect(holdsText(beats)).toBe(false)
    expect(holdsText({ ...beats, value: 'y' })).toBe(true)
    expect(holdsText({ ...beats, kind: 'rename-scene', value: 'y' })).toBe(false)
    expect(holdsText({ kind: 'plan-chapters', count: 3, note: 'End on a cliffhanger' })).toBe(true)
    expect(holdsText({ kind: 'delete-scene', id: 's' })).toBe(false)
    expect(holdsText(null)).toBe(false)
  })

  it('a summary changed by hand is there when the Writing sheet opens again, and Reject asks', async () => {
    const { inside } = await parts()
    const { useProject } = await import('../src/stores/project')
    const { useJobs } = await import('../src/stores/jobs')
    const { JobCard, JobShell } = await import('../src/components/JobCards')
    useProject.setState({ state: { folder: 'F', project: { id: 'p', title: 'T' }, bible: [], words: {}, outline: { format: 1, chapters: [] } } as never })
    const dismiss = vi.fn()
    useJobs.setState({ dismiss })
    const job = { id: 'j1', folder: 'F', request: { folder: 'F', action: 'summarizeChapter', sceneId: null, baseHash: '', cursor: 0, selection: null, note: '' }, label: 'Summarize', status: 'done', alt: 1, of: 1, progress: null, partial: '', result: { kind: 'summary', reply: { summary: 'AI summary.' } }, error: null, warnings: [], startedAt: 1, endedAt: 2 }
    const card = (mini(JobCard, { job }).all()[0].type) as never
    const open = () => mini(card, { job }, inside)
    open().type(labelled('Summary'), 'My own summary.')
    const again = open()
    expect(again.find(labelled('Summary')).props.value).toBe('My own summary.')
    expect(again.all()[0].type).toBe(JobShell)
    again.press('Reject')
    expect(dismiss).not.toHaveBeenCalled()
    again.press('Keep it')
    expect(open().find(labelled('Summary')).props.value).toBe('My own summary.')
  })

  it('an action typed in an adventure is there when it is opened again', async () => {
    const { useAdventure } = await import('../src/stores/adventure')
    const { AdventurePlay } = await import('../src/pages/AdventurePlay')
    const { ActionBox } = await import('../src/components/adventure/Reading')
    const adv = { id: 'a', setup: { title: 'Quay', modelId: null }, rootId: 'n1', currentId: 'n1', nodes: { n1: passage }, rev: 1, createdAt: 1, updatedAt: 1 } as never
    const show = () => {
      useAdventure.setState({ adventure: adv, position: 'n1' })
      return mini(AdventurePlay, {})
    }
    const box = (el: Shown): boolean => el.type === ActionBox
    ;(show().find(box).props.onChange as (t: string) => void)('I climb the mast.')
    useAdventure.getState().close()
    expect(show().find(box).props.action).toBe('I climb the mast.')
  })

  it('a voice note over 500 characters can’t be added: it would be cut in the middle', async () => {
    const { VoiceSheet, voiceNoteLength } = await import('../src/components/InterviewTab')
    const { appendVoiceNote } = await import('../src/shared/novelVoice')
    const add = (text: string): unknown => mini(VoiceSheet, { note: { characterId: 'c', name: 'Mara', text }, setNote: () => undefined }).find((el) => el.props.variant === 'primary').props.disabled
    const long = 'I never learned to swim. '.repeat(40)
    expect(add(long)).toBe(true)
    // At the limit as it is saved: spaces and a heading mark don't count.
    const fits = `# ${'word  '.repeat(99)}abcde`
    expect(voiceNoteLength(fits)).toBe(500)
    expect(add(fits)).toBe(false)
    expect(appendVoiceNote('', fits)).toContain('abcde')
  })
})

describe('a full phone', () => {
  it('a text the phone could not write is not taken for kept', async () => {
    vi.resetModules()
    const set = vi.fn(async (_: unknown) => undefined)
    vi.doMock('@capacitor/core', () => ({ Capacitor: { isNativePlatform: () => true }, registerPlugin: (name: string) => (name === 'SafePrefs' ? { set } : {}) }))
    vi.doMock('@capacitor/app', () => ({ App: {} }))
    vi.doMock('@capacitor/preferences', () => ({ Preferences: { get: async () => ({ value: null }), set: async () => undefined } }))
    const { savePref } = await import('../src/lib/native')
    expect(await savePref('drafts', { a: 1 })).toBe(true)
    expect(set).toHaveBeenCalledWith({ key: 'drafts', value: '{"a":1}' })
    set.mockRejectedValue(new Error('The phone could not write it.'))
    expect(await savePref('drafts', { a: 1 })).toBe(false)
    for (const m of ['@capacitor/core', '@capacitor/app', '@capacitor/preferences']) vi.doUnmock(m)
  })
})
