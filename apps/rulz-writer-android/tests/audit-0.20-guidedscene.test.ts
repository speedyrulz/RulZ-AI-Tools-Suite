import { createElement, type ComponentType, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedBookPreview, GuidedSceneResult, GuidedStory } from '../src/shared/guided'
import {
  GUIDED_SCENE_STALE_MESSAGE,
  newSceneIndex,
  sceneActions,
  type GuidedCheck,
  type GuidedSceneIndex,
  type GuidedSceneJob,
  type GuidedSceneList,
  type GuidedScenePlanFile,
  type GuidedSceneSummary,
  type GuidedSceneView,
  type GuidedVersionMeta
} from '../src/shared/guidedScene'
import type { NovelProjectState } from '../src/shared/novel'

// The scene loop on the phone after the 0.20 audit: the store against a pretend computer, and the real sections drawn
// without a DOM. Their buttons and switches are caught as they are drawn, so a test can press them.

const h = vi.hoisted(() => ({
  /** Selectors that gave another value for the same state: React 19 renders such a component without end. */
  unstable: [] as string[],
  buttons: [] as { text: string; disabled: boolean; press: () => void }[],
  switches: {} as Record<string, (on: boolean) => void>
}))
const toast = vi.hoisted(() => ({ error: vi.fn(), success: vi.fn(), warning: vi.fn(), info: vi.fn() }))
vi.mock('sonner', () => ({ toast }))
vi.mock('../src/lib/native', () => ({ loadPref: async (_k: string, fallback: unknown) => fallback, savePref: async () => undefined }))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))

// Drawn on the server a store hook reads the initial state; here it reads the state now, and checks the selector.
vi.mock('zustand', async (importOriginal) => {
  const real = await importOriginal<typeof import('zustand')>()
  const wrap = (init: unknown): unknown => {
    const api = real.createStore(init as never) as { getState: () => unknown }
    const hook = (select: (s: unknown) => unknown = (s) => s): unknown => {
      const value = select(api.getState())
      if (!Object.is(value, select(api.getState()))) h.unstable.push(String(select))
      return value
    }
    return Object.assign(hook, api)
  }
  return { ...real, create: (init?: unknown) => (init ? wrap(init) : wrap) }
})
vi.mock('../src/components/ui', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/components/ui')>()
  const { createElement: el, Fragment } = await import('react')
  const textOf = (n: ReactNode): string => (Array.isArray(n) ? n.map(textOf).join('') : typeof n === 'string' || typeof n === 'number' ? String(n) : '')
  return {
    ...real,
    Sheet: ({ open, children, footer }: { open: boolean; children?: ReactNode; footer?: ReactNode }) => (open ? el(Fragment, null, children, footer) : null),
    Button: ({ children, disabled, onClick }: { children?: ReactNode; disabled?: boolean; onClick?: () => void }) => {
      h.buttons.push({ text: textOf(children).trim(), disabled: disabled === true, press: () => onClick?.() })
      return el('button', { disabled }, children)
    },
    Switch: ({ label, onCheckedChange }: { label: string; onCheckedChange: (on: boolean) => void }) => {
      h.switches[label] = onCheckedChange
      return null
    }
  }
})

type Handler = (...args: unknown[]) => unknown
const handlers: Record<string, Handler> = {}
const calls: { channel: string; args: unknown[] }[] = []
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const handler = handlers[channel]
      if (!handler) throw new Error(`no handler for ${channel}`)
      return handler(...args)
    },
    on: () => () => undefined
  }
}))

const { useGuidedScene, setStoryAccess } = await import('../src/stores/guidedScene')
const { useGuided } = await import('../src/stores/guided')
const { useProject } = await import('../src/stores/project')
const lib = await import('../src/lib/guidedScene')
const { SceneSheet } = await import('../src/components/guided/SceneSheet')
const { CheckList } = await import('../src/components/guided/CheckList')
const { SettingsSheet } = await import('../src/components/guided/SettingsSheet')
const { StoryFinishedSection } = await import('../src/components/guided/StoryFinishedSection')

const FOLDER = 'C:\\Novels\\Ferry'
const AT = '2026-12-11T10:00:00.000Z'
const P1 = 'p-bbbbbbbbbb'
const P2 = 'p-cccccccccc'
const V1 = 'v-cccccccccc'
const V2 = 'v-dddddddddd'
const TEXT = 'A first paragraph.\n\nA second one.\n\nA third.'

const meta = (id = V1): GuidedVersionMeta => ({ id, from: 'draft', parent: null, planId: P1, note: '', modelId: 'm', at: AT, finish: 'done', words: 100, textHash: `th-${id}`, beats: null })
const idx = (over: Partial<GuidedSceneIndex> = {}): GuidedSceneIndex => ({ ...newSceneIndex('s1', 'review', AT), ...over })
const view = (over: Partial<GuidedSceneView> = {}): GuidedSceneView => ({
  folder: FOLDER,
  sceneId: 's1',
  chapterId: 'c1',
  index: null,
  damaged: null,
  rounds: [],
  plan: null,
  change: null,
  continuity: null,
  damagedParts: [],
  staleBasis: [],
  file: { hash: 'fh', words: 0, journal: false },
  job: null,
  ...over
})
const reviewView = (rev = 3, over: Partial<GuidedSceneIndex> = {}): GuidedSceneView =>
  view({ index: idx({ rev, step: 'review', plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1, versions: [meta(V1), meta(V2)], activeVersion: V1, ...over }) })
const planView = (rev: number, id: string): GuidedSceneView =>
  view({
    index: idx({ rev, step: 'plan', plans: [{ id, at: AT, from: 'ai' }], activePlan: id }),
    plan: { id, at: AT, from: 'ai', jobId: null, modelId: null, roundIds: [], note: '', basis: [], warnings: [], plan: { beats: ['She lands.'], pov: null, present: [], missingPov: null, missingPresent: [], where: '', mood: '', mustInclude: [], avoid: [], targetWords: 900, ending: '' } } as GuidedScenePlanFile
  })
const finding = (key: string, quote: string, suggestion: string): GuidedCheck['findings'][number] => ({ key, type: 'plot', quote, problem: 'p', conflictsWith: '', suggestion }) as unknown as GuidedCheck['findings'][number]
const checkedView = (rev: number, findings: GuidedCheck['findings'], active = V1): GuidedSceneView =>
  reviewView(rev, { activeVersion: active, check: { id: 'c-aaaaaaaaaa', versionId: active, textHash: `th-${active}`, at: AT, modelId: 'm', findings, warnings: [] } })
const summary = (over: Partial<GuidedSceneSummary> = {}): GuidedSceneSummary => ({ sceneId: 's1', step: 'review', damaged: null, started: true, words: 0, approved: null, changedSinceApproval: false, continuity: null, rev: 1, continuityRev: 0, ...over })
const list = (rev: number): GuidedSceneList => ({ scenes: { s1: summary({ rev }) }, next: null, finished: false })
const job = (over: Partial<GuidedSceneJob> = {}): GuidedSceneJob => ({ id: 'sj-1', folder: FOLDER, sceneId: 's1', kind: 'draft', status: 'writing', versionId: V2, progress: { beat: 2, of: 5 }, chars: 0, stream: null, raw: null, error: null, warnings: [], result: null, then: null, startedAt: 1, endedAt: null, ...over })
const ok = (v: GuidedSceneView, j: GuidedSceneJob | null = null): GuidedSceneResult => ({ ok: true, view: v, job: j, warnings: [] })
const story = (rev: number, setup: Record<string, unknown> = {}): GuidedStory => ({ rev, setup }) as unknown as GuidedStory
const book = { title: 'Ferry', chapters: [], problems: [], words: 0, chars: 0 } as unknown as GuidedBookPreview

const S = () => useGuidedScene.getState()
const sentTo = (channel: string): unknown[][] => calls.filter((c) => c.channel === channel).map((c) => c.args)
const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 5))
const fixDraft = (index: number) => S().drafts[lib.draftKey(FOLDER, 's1', 'fixNote', index)]

/** The computer's versionText for a finished version: a slice of the stored file. */
const storedText = (text: string): Handler => (_f, _s, _v, from) => {
  const at = Math.min(from as number, text.length)
  return { text: text.slice(at), from: at, length: text.length, live: false, textHash: 'x' }
}

async function openWith(v: GuidedSceneView): Promise<void> {
  handlers['guided:scenes'] = () => list(v.index?.rev ?? 0)
  handlers['guided:sceneJobs'] = () => []
  handlers['guided:scene'] = () => v
  handlers['guided:versionText'] = storedText(TEXT)
  await S().loadList(FOLDER)
  await S().open('s1')
  await settle()
}

function draw(section: ComponentType): string {
  h.buttons.length = 0
  return renderToStaticMarkup(createElement(section))
}
const button = (text: string) => h.buttons.find((b) => b.text === text)

beforeEach(() => {
  for (const k of Object.keys(handlers)) delete handlers[k]
  calls.length = 0
  h.unstable.length = 0
  h.switches = {}
  toast.error.mockClear()
  setStoryAccess({ get: () => story(5), adopt: () => undefined })
  S().reset()
  useGuidedScene.setState({ drafts: {}, notSent: [] })
  useGuided.setState({ folder: FOLDER, story: story(5), settingsS4: true, settingsSaving: false })
  useProject.setState({
    state: {
      folder: FOLDER,
      outline: { format: 1, chapters: [{ id: 'c1', title: 'One', act: '', summary: '', summaryOf: '', scenes: [{ id: 's1', title: 'Ferry', file: 's1.md', beats: 'old beats', summary: '', summaryOf: '', status: 'idea', pov: 'mara', present: ['mara'], sticky: [], targetWords: null }] }] },
      words: {},
      bible: []
    } as unknown as NovelProjectState
  })
})
afterEach(() => vi.unstubAllGlobals())

// ---------------------------------------------------------------------------------------------
describe('Story finished', () => {
  it('reads the store with selectors that give the same value for the same state, with and without typed fields', () => {
    useGuidedScene.setState({ folder: FOLDER })
    expect(draw(StoryFinishedSection)).toContain('The story is finished')
    S().setBookDraft('bookAuthor', 'Jo Typed')
    expect(draw(StoryFinishedSection)).toContain('Jo Typed')
    expect(h.unstable).toEqual([])
  })
})

// ---------------------------------------------------------------------------------------------
describe('a job that ended while the phone was away', () => {
  const drafting = (): GuidedSceneView => view({ index: idx({ rev: 3, step: 'drafting', plans: [{ id: P1, at: AT, from: 'ai' }], activePlan: P1 }), job: job() })
  /** A draft streams on the phone, then the computer finishes it and forgets the job. */
  async function draftForgotten(): Promise<void> {
    await openWith(drafting())
    useGuidedScene.setState({ live: null, texts: {} })
    S().job(job({ stream: { versionId: V2, from: 0, text: 'First.\n\n\nSec' } }))
    handlers['guided:scenes'] = () => list(4)
    handlers['guided:scene'] = () => reviewView(4, { activeVersion: V2 })
    handlers['guided:versionText'] = storedText('First.\n\nSecond.')
  }
  const shown = () => lib.jobOfScene(S().jobs, S().folder, S().openId, S().view)

  it('is not kept as running when the computer no longer lists it after a reconnect', async () => {
    await draftForgotten()
    await S().catchUp()
    await settle()
    expect(shown()).toBeNull()
    expect(sceneActions(S().view!, shown())).toContain('approve')
    expect(S().live).toBeNull()
    expect(S().texts[V2]).toBe('First.\n\nSecond.')
  })

  it('is taken out by any later read of the list too, and the open scene is read again', async () => {
    await draftForgotten()
    useGuidedScene.setState({ view: reviewView(3), jobs: { 'sj-1': job(), other: job({ id: 'other', sceneId: 's2' }) } })
    // Any job that ends here reads the list again.
    S().job(job({ id: 'sj-2', kind: 'check', versionId: null, status: 'error', startedAt: 0 }))
    await settle()
    expect(S().jobs['sj-1']).toBeUndefined()
    expect(S().jobs.other).toBeUndefined()
    expect(S().view?.index?.activeVersion).toBe(V2)
  })

  it('stays when the jobs could not be read, and a job started during the read stays', async () => {
    await openWith(drafting())
    handlers['guided:sceneJobs'] = () => {
      throw new Error('Connection lost.')
    }
    S().job(job())
    await S().loadList(FOLDER)
    expect(S().jobs['sj-1']?.status).toBe('writing')
    let answer: (v: unknown) => void = () => undefined
    handlers['guided:sceneJobs'] = () => new Promise((r) => (answer = r))
    const reading = S().loadList(FOLDER)
    S().job(job({ id: 'sj-2' }))
    answer([job()])
    await reading
    expect(Object.keys(S().jobs).sort()).toEqual(['sj-1', 'sj-2'])
  })

  it('leaves the stored text as the finished text, never a part of it joined to the stream', async () => {
    await openWith(drafting())
    useGuidedScene.setState({ live: null, texts: {} })
    S().job(job({ stream: { versionId: V2, from: 0, text: 'First.\n\n\nSec' } }))
    handlers['guided:versionText'] = storedText('First.\n\nSecond.')
    await S().loadView()
    await settle()
    expect(S().texts[V2]).toBe('First.\n\nSecond.')
  })

  it('does not add a chunk that waited to the stored text', async () => {
    await openWith(drafting())
    useGuidedScene.setState({ live: null, texts: {} })
    let answer: () => void = () => undefined
    handlers['guided:versionText'] = (...args) => new Promise((r) => (answer = () => r(storedText('One.\n\nTwo.')(...args))))
    const reading = S().loadView()
    await settle()
    S().job(job({ stream: { versionId: V2, from: 7, text: 'Two. And a raw tail' } }))
    answer()
    await reading
    await settle()
    expect(S().texts[V2]).toBe('One.\n\nTwo.')
  })
})

// ---------------------------------------------------------------------------------------------
describe('the note of a Fix', () => {
  const eyes = finding('ka', 'A first paragraph.', 'Fix the eye colour')
  const storm = finding('kb', 'A second one.', 'Move the storm to night')

  it('is the suggestion of the finding it is sent for, also when a new check put that finding in the same place', async () => {
    await openWith(checkedView(3, [eyes]))
    draw(CheckList)
    button('Fix')!.press()
    expect(fixDraft(0)?.text).toBe('Fix the eye colour')
    handlers['guided:scene'] = () => checkedView(4, [storm])
    await S().loadView()
    draw(CheckList)
    button('Fix')!.press()
    expect(fixDraft(0)?.text).toBe('Move the storm to night')
    // The old suggestion was not typed by the author: nothing to list.
    expect(S().notSent).toEqual([])
  })

  it('is the suggestion the finding has now, when the author left the old one as it was', async () => {
    // The key of a finding is its type and quote, so another check can keep the key and suggest something else.
    await openWith(checkedView(3, [eyes]))
    draw(CheckList)
    button('Fix')!.press()
    const other = { ...eyes, suggestion: 'Give her the scar back' }
    handlers['guided:scene'] = () => checkedView(4, [other])
    await S().loadView()
    draw(CheckList)
    button('Fix')!.press()
    expect(fixDraft(0)?.text).toBe('Give her the scar back')
    // Another version: nothing was typed, so there is nothing to ask about.
    handlers['guided:scene'] = () => checkedView(5, [other], V2)
    await S().loadView()
    expect(fixDraft(0)).toBeUndefined()
    expect(S().notSent).toEqual([])
  })

  it('goes to Not sent when the author typed it and the finding is gone', async () => {
    await openWith(checkedView(3, [eyes]))
    S().setDraft('fixNote', 0, 'Fix the eye colour', { label: 'Your note for a fix', suggested: true })
    S().setDraft('fixNote', 0, 'Make them green')
    handlers['guided:scene'] = () => checkedView(4, [storm])
    await S().loadView()
    expect(fixDraft(0)).toBeUndefined()
    expect(S().notSent.map((n) => [n.label, n.text])).toEqual([['Your note for a fix', 'Make them green']])
  })

  it('follows its finding to another place in the list', async () => {
    await openWith(checkedView(3, [eyes]))
    S().setDraft('fixNote', 0, 'Make them green')
    handlers['guided:scene'] = () => checkedView(4, [storm, eyes])
    await S().loadView()
    expect(fixDraft(0)).toBeUndefined()
    expect(fixDraft(1)).toMatchObject({ index: 1, text: 'Make them green', conflict: false })
  })

  it('asks when the version changed, and Keep mine settles it', async () => {
    await openWith(checkedView(3, [eyes]))
    S().setDraft('fixNote', 0, 'Make them green')
    handlers['guided:scene'] = () => checkedView(4, [eyes], V2)
    await S().loadView()
    expect(fixDraft(0)?.conflict).toBe(true)
    S().keepMine('fixNote', 0)
    await S().loadView()
    expect(fixDraft(0)).toMatchObject({ text: 'Make them green', conflict: false })
  })
})

describe('Open on a check finding', () => {
  it('scrolls to the paragraph the first time, once the paragraphs to pick are drawn', async () => {
    await openWith(checkedView(3, [finding('ka', 'A third.', 's')]))
    const scrolled: string[] = []
    let drawn = false
    // The paragraphs get their ids with the render that follows the tap.
    vi.stubGlobal('document', { getElementById: (id: string) => (drawn ? { scrollIntoView: () => scrolled.push(id) } : null) })
    vi.stubGlobal('requestAnimationFrame', (run: () => void) => {
      drawn = S().picking
      run()
      return 1
    })
    draw(CheckList)
    button('Open')!.press()
    expect(S().selection).toEqual({ first: 2, last: 2 })
    expect(scrolled).toEqual(['para-2'])
  })
})

// ---------------------------------------------------------------------------------------------
describe('scene settings', () => {
  it('saves only what the author changed here, not a setting another screen changed meanwhile', async () => {
    useGuidedScene.setState({ folder: FOLDER, settingsOpen: true })
    useGuided.setState({ story: story(5, { autoQuestions: true }) })
    draw(SettingsSheet)
    h.switches['Skip the questions'](true)
    useGuided.setState({ story: story(6, { autoQuestions: false }) })
    draw(SettingsSheet)
    handlers['guided:setSetup'] = () => story(7, { autoQuestions: false, skipQuestions: true })
    button('Save')!.press()
    await settle()
    expect(sentTo('guided:setSetup')).toEqual([[FOLDER, 6, { skipQuestions: true }]])
    // What was sent is no longer unsaved, and the sheet closes.
    expect(S().drafts[lib.settingsDraftKey(FOLDER)]).toBeUndefined()
    expect(S().settingsOpen).toBe(false)
  })

  it('does not hold on to a setting the author switched back', async () => {
    useGuidedScene.setState({ folder: FOLDER, settingsOpen: true })
    useGuided.setState({ story: story(5, { autoQuestions: true }) })
    for (const on of [false, true]) {
      draw(SettingsSheet)
      h.switches['Start the next scene by itself'](on)
    }
    expect(S().drafts[lib.settingsDraftKey(FOLDER)]).toBeUndefined()
    draw(SettingsSheet)
    h.switches['Skip the questions'](true)
    useGuided.setState({ story: story(6, { autoQuestions: false }) })
    draw(SettingsSheet)
    handlers['guided:setSetup'] = () => story(7, { autoQuestions: false, skipQuestions: true })
    button('Save')!.press()
    await settle()
    expect(sentTo('guided:setSetup')).toEqual([[FOLDER, 6, { skipQuestions: true }]])
  })
})

// ---------------------------------------------------------------------------------------------
describe('the author chose what a conflict sheet showed', () => {
  it('Use this version approves nothing when another version became active under the sheet', async () => {
    await openWith(reviewView(3))
    handlers['guided:approve'] = () => ({ ok: false, reason: 'conflict', cause: 'file', message: 'm', canForce: true, view: reviewView(3), disk: { hash: 'd', words: 1, text: 'x' } })
    await S().approve()
    handlers['guided:scene'] = () => reviewView(4, { activeVersion: V2 })
    await S().loadView()
    calls.length = 0
    draw(SceneSheet)
    button('Use this version')!.press()
    await settle()
    expect(sentTo('guided:approve')).toEqual([])
    expect(toast.error).toHaveBeenLastCalledWith(GUIDED_SCENE_STALE_MESSAGE)
  })

  it('Use this version approves the version it showed when that is still the active one', async () => {
    await openWith(reviewView(3))
    useGuidedScene.setState({ approveConflict: { cause: 'file', message: 'm', versionId: V1, textHash: `th-${V1}`, canForce: true, disk: null } })
    handlers['guided:approve'] = () => ok(reviewView(4))
    draw(SceneSheet)
    button('Use this version')!.press()
    await settle()
    expect(sentTo('guided:approve')[0][0]).toMatchObject({ versionId: V1, textHash: `th-${V1}`, force: true })
  })

  it('Use the plan writes only the plan the sheet showed', async () => {
    const theirs = { beats: 'theirs', pov: null, present: [], targetWords: null }
    await openWith(planView(3, P1))
    handlers['guided:writeScene'] = () => ok(planView(5, P2))
    const conflict = { planId: P1, message: 'm', theirs, mine: 'She lands.' }
    useGuidedScene.setState({ outlineConflict: conflict })
    handlers['guided:scene'] = () => planView(4, P2)
    await S().loadView()
    draw(SceneSheet)
    button('Use the plan')!.press()
    await settle()
    expect(sentTo('guided:writeScene')).toEqual([])
    expect(toast.error).toHaveBeenLastCalledWith(GUIDED_SCENE_STALE_MESSAGE)
    useGuidedScene.setState({ outlineConflict: { ...conflict, planId: P2 } })
    draw(SceneSheet)
    button('Use the plan')!.press()
    await settle()
    expect(sentTo('guided:writeScene')[0][0]).toMatchObject({ planId: P2, shown: theirs })
  })
})

// ---------------------------------------------------------------------------------------------
describe('an open scene whose guided files went bad or away', () => {
  it('shows as damaged after a call was refused for it', async () => {
    await openWith(reviewView())
    handlers['guided:approve'] = () => ({ ok: false, reason: 'damaged', message: 'The guided file is damaged.' })
    handlers['guided:scene'] = () => view({ damaged: 'The guided file is damaged.' })
    await S().approve()
    await settle()
    expect(S().view?.damaged).toBe('The guided file is damaged.')
  })

  it('shows as not started when its guided folder was removed', async () => {
    await openWith(reviewView())
    handlers['guided:scene'] = () => view()
    await S().loadView()
    expect(S().view?.index).toBeNull()
  })

  it('shows no continuity record when that file can no longer be read', async () => {
    const approved = { id: 'a-aaaaaaaaaa', versionId: V1, textHash: `th-${V1}`, fileHash: 'fh', at: AT }
    const v = reviewView(4, { step: 'approved', approved })
    await openWith({ ...v, continuity: { rev: 2, approvalId: approved.id, status: 'saved', items: [] } as unknown as GuidedSceneView['continuity'] })
    handlers['guided:scene'] = () => ({ ...v, damagedParts: ['continuity.json'] })
    await S().loadView()
    expect(S().view?.continuity).toBeNull()
    expect(S().view?.damagedParts).toEqual(['continuity.json'])
  })

  it('a slow "not started" answer does not undo a scene that was started meanwhile', async () => {
    await openWith(view())
    let answer: (v: unknown) => void = () => undefined
    handlers['guided:scene'] = () => new Promise((r) => (answer = r))
    const reading = S().loadView()
    handlers['guided:sceneJob'] = () => ok(reviewView(1, { step: 'questions' }))
    await S().startQuestions()
    answer(view())
    await reading
    expect(S().view?.index?.rev).toBe(1)
  })
})

// ---------------------------------------------------------------------------------------------
describe('starting a scene whose file has text', () => {
  it('offers the plan without questions, also when the story skips them', async () => {
    useGuided.setState({ story: story(5, { skipQuestions: true }) })
    await openWith(view({ file: { hash: 'fh', words: 50, journal: false } }))
    handlers['guided:sceneJob'] = () => ok(view())
    draw(SceneSheet)
    expect(button('Start questions anyway')).toBeDefined()
    expect(button('Skip questions')).toMatchObject({ disabled: false })
    button('Skip questions')!.press()
    await settle()
    expect(sentTo('guided:sceneJob')[0][0]).toMatchObject({ kind: 'plan', mode: 'skip' })
  })

  it('has one start button when there is no text and the story skips the questions', async () => {
    useGuided.setState({ story: story(5, { skipQuestions: true }) })
    await openWith(view())
    draw(SceneSheet)
    expect(button('Start this scene')).toBeDefined()
    expect(button('Skip questions')).toBeUndefined()
  })
})

// ---------------------------------------------------------------------------------------------
describe('exporting the book while it is read again', () => {
  const fields = { changed: 'approved' as const, author: '', language: 'en' }

  it('Try again during an export does not leave the export busy or lose its result', async () => {
    await openWith(reviewView())
    useGuidedScene.setState({ bookOpen: true, book })
    let done: (v: unknown) => void = () => undefined
    handlers['guided:exportBook'] = () => new Promise((r) => (done = r))
    handlers['guided:book'] = () => book
    const exporting = S().exportBook(fields)
    await S().loadBook()
    done({ ok: true, files: ['Ferry.md'], warnings: [], saved: null })
    expect(await exporting).toBe(true)
    expect(S().bookBusy).toBe(false)
    expect(S().bookResult?.files).toEqual(['Ferry.md'])
  })

  it('an export during a read does not leave the book loading', async () => {
    await openWith(reviewView())
    useGuidedScene.setState({ bookOpen: true, book })
    let read: (v: unknown) => void = () => undefined
    handlers['guided:book'] = () => new Promise((r) => (read = r))
    handlers['guided:exportBook'] = () => ({ ok: true, files: [], warnings: [], saved: null })
    const reading = S().loadBook()
    await S().exportBook(fields)
    read(book)
    await reading
    expect(S().bookLoading).toBe(false)
  })
})
