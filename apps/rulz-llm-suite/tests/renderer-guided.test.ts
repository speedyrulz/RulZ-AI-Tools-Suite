/// <reference lib="dom" />
// Guided writing, desktop: the form rules (lib/guidedForm.ts) and the store (stores/guided.ts) with a fake window API.
// No component is rendered. Design: docs/guided-writing-design.md, sections 5 to 8.
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_GUIDED_SETUP, GUIDED_STALE_MESSAGE, guidedChecklist, type GuidedDocRef, type GuidedJob, type GuidedSaveDocRequest, type GuidedSaveDocResult, type GuidedStory } from '../src/shared/guided'
import type { NovelProjectState } from '../src/shared/novel'
import { ENDING_CHOICE_LINES } from '../src/shared/guidedTemplates'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const listeners: Record<string, (payload: never) => void> = {}
const toastMock = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
const busy = vi.hoisted(() => ({ reason: null as string | null }))
const novelFake = vi.hoisted(() => ({
  reloadState: vi.fn(async () => undefined),
  createProject: vi.fn(async (_title: string) => undefined),
  flushAll: vi.fn(async () => ({ ok: true, failed: [] as string[] }))
}))

vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../src/renderer/src/lib/aiBusy', () => ({ aiBusyReason: () => busy.reason, aiBusy: () => busy.reason !== null }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: (channel: string, fn: (payload: never) => void) => {
    listeners[channel] = fn
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  const useNovel = create(() => ({
    folder: 'C:/books/ferry' as string | null,
    state: null as unknown,
    reloadState: novelFake.reloadState,
    createProject: novelFake.createProject
  }))
  return { useNovel, flushAll: novelFake.flushAll }
})

import { useNovel } from '../src/renderer/src/stores/novel'
import { dirtyDrafts, keyOfTarget, useGuided } from '../src/renderer/src/stores/guided'
import {
  NEW_PROJECT_CHOICES,
  buildSaveRequest,
  composeValues,
  formFromFile,
  isDirty,
  newRequestId,
  refusedValue,
  suggestionsFrom
} from '../src/renderer/src/lib/guidedForm'

const FOLDER = 'C:/books/ferry'
const STORY: GuidedStory = { format: 1, rev: 3, createdAt: '2026-12-11T10:00:00.000Z', setup: { ...DEFAULT_GUIDED_SETUP } }
const hashOf = (text: string): string => `h${text.length}-${text.split('').reduce((a, c) => (a * 31 + c.charCodeAt(0)) | 0, 7)}`

const OVERVIEW_FILE = [
  '---',
  'name: Story overview',
  'kind: lore',
  'always: true',
  'priority: 100',
  'template: overview',
  '---',
  'A ferry crossing that goes wrong.',
  '',
  '## Premise',
  'Mara must cross the river before dawn.',
  '',
  '## Ending',
  ENDING_CHOICE_LINES.suggest,
  '',
  '## Notes for me',
  'Keep the witch for book two.',
  ''
].join('\n')

const MARA_FILE = ['---', 'name: Mara', 'kind: character', 'template: character', '---', 'A ferry pilot.', '', '## Role', 'Hero', ''].join('\n')

interface Disk {
  [path: string]: string
}
let disk: Disk
let story: GuidedStory | null
let docs: GuidedDocRef[]
let saveAnswers: (GuidedSaveDocResult | Error)[]
let saved: GuidedSaveDocRequest[]

function novelState(over: Record<string, unknown> = {}): NovelProjectState {
  return {
    folder: FOLDER,
    project: { title: 'Ferry', povTense: 'Close third, past tense' },
    bible: [
      { id: 'story-overview', name: 'Story overview', kind: 'lore', aliases: [], triggers: [], priority: 100, always: true, body: 'A ferry crossing that goes wrong.\n\n## Premise\nMara must cross.', problems: [] },
      { id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: 'A ferry pilot.', problems: [] }
    ],
    style: { text: '', hash: '' },
    outline: { format: 1, chapters: [] },
    words: {},
    blocked: null,
    ...over
  } as unknown as NovelProjectState
}

function route(channel: string, args: unknown[]): unknown {
  switch (channel) {
    case 'guided:get':
      return { story, damaged: null, docs }
    case 'guided:jobs':
      return []
    case 'guided:start':
      story = { ...STORY, rev: 0 }
      return story
    case 'novel:readFile': {
      const path = args[1] as string
      const text = disk[path] ?? ''
      return { path, text, hash: disk[path] === undefined ? '' : hashOf(text), meta: {}, readOnly: false, journal: null }
    }
    case 'guided:saveDoc': {
      saved.push(args[0] as GuidedSaveDocRequest)
      const next = saveAnswers.shift()
      if (!next) return { ok: true, hash: 'h-after', entryId: null, rev: null }
      if (next instanceof Error) throw next
      return next
    }
    case 'guided:assist':
      return job('j1', 'queued', 'fill')
    default:
      return undefined
  }
}

function job(id: string, status: GuidedJob['status'], kind: GuidedJob['kind'], extra: Partial<GuidedJob> = {}): GuidedJob {
  return { id, folder: FOLDER, kind, template: 'overview', fieldId: null, status, text: '', result: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...extra }
}

const flush = async (): Promise<void> => {
  for (let i = 0; i < 8; i++) await Promise.resolve()
  await new Promise((r) => setTimeout(r, 0))
}

async function reset(): Promise<void> {
  invokeMock.mockReset()
  invokeMock.mockImplementation(async (channel, ...args) => route(channel, args))
  toastMock.error.mockClear()
  toastMock.message.mockClear()
  novelFake.reloadState.mockClear()
  novelFake.createProject.mockClear()
  busy.reason = null
  disk = { 'bible/story-overview.md': OVERVIEW_FILE, 'bible/mara.md': MARA_FILE, 'style.md': 'Dry and plain.\n\n## Prose\nShort sentences.\n' }
  story = { ...STORY }
  docs = [
    { entryId: 'story-overview', template: 'overview' },
    { entryId: 'mara', template: 'character' }
  ]
  saveAnswers = []
  saved = []
  useNovel.setState({ folder: FOLDER, state: novelState() })
  useGuided.getState().enter(FOLDER)
  await flush()
}

beforeAll(async () => {
  invokeMock.mockImplementation(async (channel, ...args) => route(channel, args))
  disk = {}
  story = null
  docs = []
  await useGuided.getState().init()
})

beforeEach(reset)

const draftOf = (key: string) => useGuided.getState().drafts[key]

// ---------------------------------------------------------------------------------------------
// Form rules
// ---------------------------------------------------------------------------------------------

describe('the form of a file', () => {
  const setup = { ...DEFAULT_GUIDED_SETUP }
  const project = { title: 'Ferry', povTense: 'Close third' }

  it('splits the overview into Summary, fields, the ending choice and the extra sections', () => {
    const { form, extra } = formFromFile({ template: 'overview', id: 'story-overview', fileText: OVERVIEW_FILE, project, setup })
    expect(form.values.summary).toBe('A ferry crossing that goes wrong.')
    expect(form.values.premise).toBe('Mara must cross the river before dawn.')
    expect(form.endingChoice).toBe('suggest')
    expect(form.values.ending).toBe('')
    expect(extra).toEqual([{ heading: 'Notes for me', text: 'Keep the witch for book two.' }])
    expect(form.title).toBe('Ferry')
    expect(form.length).toBe('novel')
    // The values the file would hold are what was read.
    expect(composeValues('overview', form).ending).toBe(ENDING_CHOICE_LINES.suggest)
  })

  it('is not dirty when nothing changed and dirty when a field, the name or a setting changed', () => {
    const { form } = formFromFile({ template: 'character', id: 'mara', fileText: MARA_FILE, project, setup })
    expect(isDirty('character', form, form)).toBe(false)
    expect(isDirty('character', { ...form, values: { ...form.values, role: 'Rival' } }, form)).toBe(true)
    expect(isDirty('character', { ...form, name: 'Mara Voss' }, form)).toBe(true)
    // Trailing blanks are not a change.
    expect(isDirty('character', { ...form, values: { ...form.values, role: 'Hero  ' } }, form)).toBe(false)
    const ov = formFromFile({ template: 'overview', id: 'story-overview', fileText: OVERVIEW_FILE, project, setup }).form
    expect(isDirty('overview', { ...ov, length: 'short' }, ov)).toBe(true)
    expect(isDirty('overview', { ...ov, endingChoice: 'known' }, ov)).toBe(true)
  })

  it('sends only what changed: the name when renamed, project keys and guided keys with the rev', () => {
    const ov = formFromFile({ template: 'overview', id: 'story-overview', fileText: OVERVIEW_FILE, project, setup }).form
    const now = { ...ov, title: 'The Ferry', length: 'short' as const, values: { ...ov.values, genre: 'Thriller' } }
    const req = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview', template: 'overview' }, form: now, saved: ov, baseHash: 'abc', rev: 3 })
    expect(req).toMatchObject({ folder: FOLDER, baseHash: 'abc', rev: 3, projectPatch: { title: 'The Ferry' }, setupPatch: { length: 'short' } })
    expect(req.values.genre).toBe('Thriller')
    expect(req.before.genre).toBe('')
    expect(req.name).toBeUndefined()
    // Nothing outside the file: no patches, no rev.
    const plain = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: { ...ov, values: { ...ov.values, genre: 'x' } }, saved: ov, baseHash: 'abc', rev: 3 })
    expect(plain.projectPatch).toBeUndefined()
    expect(plain.setupPatch).toBeUndefined()
    expect(plain.rev).toBeUndefined()
  })

  it('also sets povTense from the style wizard when the point of view line changed', () => {
    const style = formFromFile({ template: 'style', id: '', fileText: 'Dry and plain.\n', project, setup }).form
    const now = { ...style, values: { ...style.values, pov: 'Close third person, past tense' } }
    const req = buildSaveRequest({ folder: FOLDER, template: 'style', target: { kind: 'style' }, form: now, saved: style, baseHash: 'h', rev: null })
    expect(req.projectPatch).toEqual({ povTense: 'Close third person, past tense' })
  })

  it('sends before.title and before.povTense with the project keys it changes', () => {
    const ov = formFromFile({ template: 'overview', id: 'story-overview', fileText: OVERVIEW_FILE, project, setup }).form
    const t = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: { ...ov, title: 'The Ferry', povTense: 'First person, present' }, saved: ov, baseHash: 'h', rev: 3 })
    expect(t.projectPatch).toEqual({ title: 'The Ferry', povTense: 'First person, present' })
    expect(t.before.title).toBe('Ferry')
    expect(t.before.povTense).toBe('Close third')
    const style = formFromFile({ template: 'style', id: '', fileText: 'Dry.\n', project, setup }).form
    const s = buildSaveRequest({ folder: FOLDER, template: 'style', target: { kind: 'style' }, form: { ...style, values: { ...style.values, pov: 'Second person' } }, saved: style, baseHash: 'h', rev: null })
    expect(s.projectPatch).toEqual({ povTense: 'Second person' })
    expect(s.before.povTense).toBe('Close third')
    // No project key changed: no before keys.
    const none = buildSaveRequest({ folder: FOLDER, template: 'overview', target: { kind: 'entry', id: 'story-overview' }, form: { ...ov, values: { ...ov.values, genre: 'x' } }, saved: ov, baseHash: 'h', rev: 3 })
    expect(none.before.title).toBeUndefined()
    expect(none.before.povTense).toBeUndefined()
  })

  it('refuses a value with a line that starts with ## and says which field', () => {
    const { form } = formFromFile({ template: 'character', id: 'mara', fileText: MARA_FILE, project, setup })
    const bad = { ...form, values: { ...form.values, look: 'Tall.\n## Voice\nLoud.' } }
    expect(refusedValue('character', bad, form)).toBe('Look has a line that starts with "## ". Remove the ## or write ### instead.')
    expect(refusedValue('character', { ...form, values: { ...form.values, look: 'Tall.\n### Hair\nRed.' } }, form)).toBeNull()
  })

  it('offers suggestions only for fields that are empty in the form', () => {
    const { form } = formFromFile({ template: 'character', id: 'mara', fileText: MARA_FILE, project, setup })
    const s = suggestionsFrom('character', form, { role: 'Rival', look: 'Tall, scarred.', voice: '' })
    expect(s).toEqual({ look: 'Tall, scarred.' })
  })

  it('makes request ids the main process accepts', () => {
    expect(newRequestId()).toMatch(/^[A-Za-z0-9_.-]{6,100}$/)
    expect(newRequestId()).not.toBe(newRequestId())
  })

  it('offers Guided story first and recommended, then Blank project', () => {
    expect(NEW_PROJECT_CHOICES.map((c) => c.title)).toEqual(['Guided story', 'Blank project'])
    expect(NEW_PROJECT_CHOICES[0].recommended).toBe(true)
    expect(NEW_PROJECT_CHOICES[1].recommended).toBeUndefined()
  })
})

// ---------------------------------------------------------------------------------------------
// The checklist from guided:get
// ---------------------------------------------------------------------------------------------

describe('the checklist', () => {
  it('shows done, to do, optional and chapter guide items from the project and guided:get', () => {
    const g = useGuided.getState()
    const list = guidedChecklist(novelState(), g.docs, g.story)
    const by = Object.fromEntries(list.items.map((i) => [i.id, i.status]))
    expect(by).toMatchObject({ overview: 'done', style: 'missing', characters: 'done', places: 'missing', world: 'optional', groups: 'optional', items: 'optional', chapterGuide: 'missing', write: 'missing' })
  })

  it('loads the story and the doc list, and opens in the guided view for a guided story', () => {
    const g = useGuided.getState()
    expect(g.story?.rev).toBe(3)
    expect(g.docs.map((d) => d.entryId)).toEqual(['story-overview', 'mara'])
    expect(g.mode).toBe('guided')
    expect(g.loaded).toBe(true)
  })

  it('keeps the Editor view for a project that is not a guided story, and reports a damaged file', async () => {
    story = null
    useGuided.getState().enter(FOLDER)
    await flush()
    expect(useGuided.getState().story).toBeNull()
    expect(useGuided.getState().mode).toBe('editor')
    invokeMock.mockImplementation(async (channel) => (channel === 'guided:get' ? { story: null, damaged: 'The guided story file is damaged: it is not valid JSON.', docs: [] } : undefined))
    await useGuided.getState().refresh()
    expect(useGuided.getState().damaged).toMatch(/damaged/)
  })
})

// ---------------------------------------------------------------------------------------------
// Opening, editing and saving
// ---------------------------------------------------------------------------------------------

describe('a wizard', () => {
  it('opens the overview from its file and saves with before, values and the base hash', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    const d = draftOf('overview')
    expect(d.loading).toBe(false)
    expect(d.baseHash).toBe(hashOf(OVERVIEW_FILE))
    expect(d.extra).toHaveLength(1)
    g.setField('overview', 'genre', 'Thriller')
    saveAnswers.push({ ok: true, hash: 'h2', entryId: 'story-overview', rev: null })
    expect(await g.save('overview')).toBe(true)
    expect(saved).toHaveLength(1)
    const req = saved[0]
    expect(req.target).toEqual({ kind: 'entry', id: 'story-overview', template: 'overview' })
    expect(req.baseHash).toBe(hashOf(OVERVIEW_FILE))
    expect(req.before.genre).toBe('')
    expect(req.values.genre).toBe('Thriller')
    expect(req.before.premise).toBe('Mara must cross the river before dawn.')
    // After the save the form is clean and based on the new hash.
    expect(draftOf('overview').baseHash).toBe('h2')
    expect(isDirty('overview', draftOf('overview').form, draftOf('overview').saved)).toBe(false)
    expect(novelFake.reloadState).toHaveBeenCalled()
  })

  it('does not call the main process when nothing changed', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    expect(await g.save('entry:mara')).toBe(true)
    expect(saved).toHaveLength(0)
  })

  it('refuses a line starting with ## and says so, without saving', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    g.setField('entry:mara', 'look', 'Tall.\n## Voice\nLoud.')
    expect(await g.save('entry:mara')).toBe(false)
    expect(saved).toHaveLength(0)
    expect(draftOf('entry:mara').message).toMatchObject({ tone: 'danger' })
    expect(draftOf('entry:mara').message?.text).toContain('## ')
  })

  it('a new entry keeps its request id across a lost reply and a retry reuses the entry', async () => {
    const g = useGuided.getState()
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    expect(key).toMatch(/^new:/)
    g.setForm(key, { name: 'Oskar' })
    g.setField(key, 'summary', 'The ferryman.')
    saveAnswers.push(new Error('The connection was lost.'))
    expect(await g.save(key)).toBe(false)
    expect(draftOf(key).message?.text).toContain('Not saved')
    saveAnswers.push({ ok: true, hash: 'h-new', entryId: 'oskar', rev: null })
    expect(await g.save(key)).toBe(true)
    expect(saved).toHaveLength(2)
    expect(saved[0].target.kind).toBe('new')
    expect(saved[1].target).toEqual(saved[0].target)
    expect(saved[1].name).toBe('Oskar')
    // The form is now the entry's own, under its id.
    expect(draftOf('entry:oskar')).toBeTruthy()
    expect(draftOf('entry:oskar').target).toEqual({ kind: 'entry', id: 'oskar', template: 'character' })
    expect(useGuided.getState().pane).toEqual({ kind: 'wizard', key: 'entry:oskar' })
  })

  it('does not save a new entry that has no name', async () => {
    const g = useGuided.getState()
    g.openNew('place')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setField(key, 'summary', 'A harbour.')
    expect(await g.save(key)).toBe(false)
    expect(saved).toHaveLength(0)
    expect(draftOf(key).message?.text).toBe('Give it a name first.')
  })

  it('keeps the values after a save that wrote the file but not the project settings, and Save retries the rest', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    g.setField('overview', 'genre', 'Thriller')
    g.setForm('overview', { title: 'The Ferry' })
    saveAnswers.push({ ok: false, reason: 'error', error: 'The file was saved, but the project settings were not: disk full.', hash: 'h-half', entryId: 'story-overview', notSaved: ['project'] })
    expect(await g.save('overview')).toBe(false)
    const d = draftOf('overview')
    expect(d.form.values.genre).toBe('Thriller')
    expect(d.form.title).toBe('The Ferry')
    expect(d.baseHash).toBe('h-half')
    expect(d.message?.text).toContain('Press Save')
    // The file part counts as saved, the title still waits.
    expect(d.saved.values.genre).toBe('Thriller')
    expect(d.saved.title).toBe('Ferry')
    expect(isDirty('overview', d.form, d.saved)).toBe(true)
    saveAnswers.push({ ok: true, hash: 'h-half', entryId: 'story-overview', rev: null })
    expect(await g.save('overview')).toBe(true)
    expect(saved[1].baseHash).toBe('h-half')
    expect(saved[1].before.genre).toBe('Thriller')
    expect(saved[1].projectPatch).toEqual({ title: 'The Ferry' })
    expect(isDirty('overview', draftOf('overview').form, draftOf('overview').saved)).toBe(false)
  })

  it('after a late project conflict (file saved, project not) reloads the project values and the next Save sends them as before', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    g.setField('overview', 'genre', 'Thriller')
    g.setForm('overview', { title: 'The Ferry' })
    novelFake.reloadState.mockImplementationOnce(async () => {
      useNovel.setState({ state: novelState({ project: { title: 'Renamed elsewhere', povTense: 'Close third, past tense' } }) })
    })
    saveAnswers.push({ ok: false, reason: 'error', error: 'The file was saved, but the project settings were not: the title changed. Reload them and save again.', hash: 'h-half', entryId: 'story-overview', notSaved: ['project'] })
    expect(await g.save('overview')).toBe(false)
    const d = draftOf('overview')
    expect(d.saved.title).toBe('Renamed elsewhere')
    expect(d.form.title).toBe('The Ferry')
    expect(d.saved.values.genre).toBe('Thriller')
    saveAnswers.push({ ok: true, hash: 'h-half', entryId: 'story-overview', rev: null })
    expect(await g.save('overview')).toBe(true)
    expect(saved[1].before.title).toBe('Renamed elsewhere')
    expect(saved[1].projectPatch).toEqual({ title: 'The Ferry' })
  })

  it('Keep my changes on a new entry switches to the entry the conflict names, based on the disk version', async () => {
    const g = useGuided.getState()
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setForm(key, { name: 'Mara' })
    g.setField(key, 'look', 'Tall.')
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: 'h-disk', diskText: MARA_FILE })
    expect(await g.save(key)).toBe(false)
    expect(draftOf(key).conflict?.entryId).toBe('mara')
    await g.resolveConflict(key, 'mine')
    expect(draftOf(key)).toBeUndefined()
    const d = draftOf('entry:mara')
    expect(d.target).toEqual({ kind: 'entry', id: 'mara', template: 'character' })
    expect(d.baseHash).toBe('h-disk')
    expect(d.saved.values.role).toBe('Hero')
    expect(d.form.values.look).toBe('Tall.')
    expect(useGuided.getState().pane).toEqual({ kind: 'wizard', key: 'entry:mara' })
  })

  it('Load the new version on a new entry conflict loads the entry the conflict names, not a blank form', async () => {
    const g = useGuided.getState()
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setForm(key, { name: 'Mara' })
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: hashOf(MARA_FILE), diskText: MARA_FILE })
    await g.save(key)
    await g.resolveConflict(key, 'reload')
    await flush()
    expect(draftOf(key)).toBeUndefined()
    const d = draftOf('entry:mara')
    expect(d.target).toEqual({ kind: 'entry', id: 'mara', template: 'character' })
    expect(d.conflict).toBeNull()
    expect(d.form.values.role).toBe('Hero')
    expect(d.form.name).not.toBe('')
    expect(useGuided.getState().pane).toEqual({ kind: 'wizard', key: 'entry:mara' })
  })

  it('does not overwrite an open entry form that has unsaved changes: both stay, the conflict stays open', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    g.setField('entry:mara', 'look', 'Edited meanwhile.')
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setForm(key, { name: 'Mara' })
    g.setField(key, 'look', 'Tall.')
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: 'h-disk', diskText: MARA_FILE })
    await g.save(key)
    for (const how of ['mine', 'reload'] as const) {
      await g.resolveConflict(key, how)
      expect(draftOf(key).conflict).not.toBeNull()
      expect(draftOf(key).target.kind).toBe('new')
      expect(draftOf(key).form.values.look).toBe('Tall.')
      expect(draftOf(key).message?.text).toMatch(/already open/)
      expect(draftOf('entry:mara').form.values.look).toBe('Edited meanwhile.')
    }
    // Once the other form is discarded, Keep goes through.
    useGuided.setState((s) => ({ drafts: { ...s.drafts, 'entry:mara': { ...s.drafts['entry:mara'], form: s.drafts['entry:mara'].saved } } }))
    await g.resolveConflict(key, 'mine')
    expect(draftOf(key)).toBeUndefined()
    expect(draftOf('entry:mara').form.values.look).toBe('Tall.')
  })

  it('a saved new entry whose entry is already open with edits stays under its own key and keeps the other form', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    g.setField('entry:mara', 'look', 'Edited meanwhile.')
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setForm(key, { name: 'Mara' })
    saveAnswers.push({ ok: true, hash: 'h-new', entryId: 'mara', rev: null })
    expect(await g.save(key)).toBe(true)
    expect(draftOf(key)).toBeDefined()
    expect(draftOf(key).message?.text).toMatch(/already open/)
    expect(draftOf('entry:mara').form.values.look).toBe('Edited meanwhile.')
    // The retained form can still be saved again: a new target with the same request id and no base hash.
    expect(draftOf(key).baseHash).toBe('')
    const firstTarget = saved[0].target
    g.setField(key, 'look', 'Tall.')
    saveAnswers.push({ ok: true, hash: 'h-new2', entryId: 'mara', rev: null })
    expect(await g.save(key)).toBe(true)
    expect(saved[1].baseHash).toBe('')
    expect(saved[1].target).toEqual(firstTarget)
  })

  it('treats an entry form that is still loading as taken: nothing is re-keyed over it', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    const maraDraft = draftOf('entry:mara')
    g.openNew('character')
    const key = (useGuided.getState().pane as { key: string }).key
    useGuided.setState((s) => ({ drafts: { ...s.drafts, 'entry:mara': { ...maraDraft, loading: true } } }))
    g.setForm(key, { name: 'Mara' })
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: 'h-disk', diskText: MARA_FILE })
    await g.save(key)
    await g.resolveConflict(key, 'mine')
    expect(draftOf(key).conflict).not.toBeNull()
    expect(draftOf('entry:mara').loading).toBe(true)
  })

  it('a new entry conflict without an entry id cannot be rebased: Keep my changes does nothing', async () => {
    const g = useGuided.getState()
    g.openNew('place')
    const key = (useGuided.getState().pane as { key: string }).key
    g.setForm(key, { name: 'Harbour' })
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: null, diskHash: 'h-disk', diskText: 'x' })
    await g.save(key)
    await g.resolveConflict(key, 'mine')
    expect(draftOf(key).target.kind).toBe('new')
    expect(draftOf(key).conflict).not.toBeNull()
  })

  it('a style save whose project part failed stays dirty and sends the povTense patch again with fresh before values', async () => {
    const g = useGuided.getState()
    g.openWizard('style')
    await flush()
    g.setField('style', 'pov', 'Second person')
    novelFake.reloadState.mockImplementationOnce(async () => {
      useNovel.setState({ state: novelState({ project: { title: 'Ferry', povTense: 'Changed elsewhere' } }) })
    })
    saveAnswers.push({ ok: false, reason: 'error', error: 'The file was saved, but the project settings were not: changed. Reload them and save again.', hash: 'h-half', entryId: null, notSaved: ['project'] })
    expect(await g.save('style')).toBe(false)
    const d = draftOf('style')
    expect(isDirty('style', d.form, d.saved)).toBe(true)
    expect(d.saved.povTense).toBe('Changed elsewhere')
    saveAnswers.push({ ok: true, hash: 'h-half', entryId: null, rev: null })
    expect(await g.save('style')).toBe(true)
    expect(saved[1].projectPatch).toEqual({ povTense: 'Second person' })
    expect(saved[1].before.povTense).toBe('Changed elsewhere')
    expect(isDirty('style', draftOf('style').form, draftOf('style').saved)).toBe(false)
  })

  it('reports unsaved forms so leaving the project can ask first, and discarding clears them', async () => {
    const g = useGuided.getState()
    expect(dirtyDrafts(useGuided.getState().drafts)).toHaveLength(0)
    g.openWizard('style')
    await flush()
    g.setField('style', 'tone', 'Wry')
    expect(dirtyDrafts(useGuided.getState().drafts).map((d) => d.key)).toEqual(['style'])
    g.discardAll()
    expect(dirtyDrafts(useGuided.getState().drafts)).toHaveLength(0)
  })

  it('keeps the unsaved forms until the project really changes (a cancelled Open folder or New project dialog loses nothing)', async () => {
    const g = useGuided.getState()
    g.openWizard('style')
    await flush()
    g.setField('style', 'tone', 'Wry')
    // Nothing discards them by itself: the leave guard only runs the action.
    useNovel.setState({ state: novelState() })
    expect(dirtyDrafts(useGuided.getState().drafts).map((d) => d.key)).toEqual(['style'])
    useNovel.setState({ folder: 'C:/books/other' })
    expect(dirtyDrafts(useGuided.getState().drafts)).toHaveLength(0)
    expect(useGuided.getState().folder).toBe('C:/books/other')
  })

  it('sends the guided rev with a length change and takes the new rev from the answer', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    g.setForm('overview', { length: 'short' })
    // The file on disk moves on with the save, so the refresh after it agrees.
    story = { ...STORY, rev: 4, setup: { ...STORY.setup, length: 'short' } }
    saveAnswers.push({ ok: true, hash: 'h3', entryId: 'story-overview', rev: 4 })
    expect(await g.save('overview')).toBe(true)
    expect(saved[0].rev).toBe(3)
    expect(saved[0].setupPatch).toEqual({ length: 'short' })
    expect(useGuided.getState().story?.rev).toBe(4)
  })

  it('a conflict caused by the project keys reloads them and keeps the form, also for a new overview', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    g.setForm('overview', { title: 'The Ferry' })
    novelFake.reloadState.mockImplementationOnce(async () => {
      useNovel.setState({ state: novelState({ project: { title: 'Renamed elsewhere', povTense: 'Omniscient' } }) })
    })
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'project', entryId: 'story-overview', diskHash: hashOf(OVERVIEW_FILE), diskText: OVERVIEW_FILE })
    expect(await g.save('overview')).toBe(false)
    let d = draftOf('overview')
    expect(d.conflict).toBeNull()
    expect(d.saved.title).toBe('Renamed elsewhere')
    expect(d.saved.povTense).toBe('Omniscient')
    expect(d.form.title).toBe('The Ferry')
    expect(d.message?.text).toMatch(/reloaded/)
    // A new overview: the main process answers with empty hash and text.
    disk = {}
    useGuided.getState().discardAll()
    useNovel.setState({ state: novelState({ bible: [] }) })
    g.openWizard('overview')
    await flush()
    g.setForm('overview', { title: 'Another' })
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'project', entryId: null, diskHash: '', diskText: '' })
    expect(await g.save('overview')).toBe(false)
    d = draftOf('overview')
    expect(d.conflict).toBeNull()
    expect(d.message?.text).toMatch(/reloaded/)
    expect(d.form.title).toBe('Another')
  })

  it('shows the stale message and reloads the story when the rev is old', async () => {
    const g = useGuided.getState()
    g.openWizard('overview')
    await flush()
    g.setForm('overview', { length: 'short' })
    story = { ...STORY, rev: 9, setup: { ...STORY.setup, length: 'novella' } }
    saveAnswers.push({ ok: false, reason: 'stale', message: GUIDED_STALE_MESSAGE })
    expect(await g.save('overview')).toBe(false)
    expect(draftOf('overview').message?.text).toBe(GUIDED_STALE_MESSAGE)
    expect(useGuided.getState().story?.rev).toBe(9)
    // The form follows the reloaded setup as its saved state; the author's pending choice stays.
    expect(draftOf('overview').saved.length).toBe('novella')
    expect(draftOf('overview').form.length).toBe('short')
  })

  it('offers Load the new version or Keep my changes on a conflict, and keep applies only the differing fields', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    g.setField('entry:mara', 'look', 'Tall.')
    const other = MARA_FILE.replace('Hero', 'Rival')
    saveAnswers.push({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: 'h-disk', diskText: other })
    expect(await g.save('entry:mara')).toBe(false)
    expect(draftOf('entry:mara').conflict?.diskHash).toBe('h-disk')
    await g.resolveConflict('entry:mara', 'mine')
    const d = draftOf('entry:mara')
    expect(d.baseHash).toBe('h-disk')
    expect(d.saved.values.role).toBe('Rival')
    expect(d.form.values.look).toBe('Tall.')
    saveAnswers.push({ ok: true, hash: 'h-final', entryId: 'mara', rev: null })
    expect(await g.save('entry:mara')).toBe(true)
    expect(saved[1].baseHash).toBe('h-disk')
    expect(saved[1].before.role).toBe('Rival')
  })

  it('keeps unsaved values when you switch wizards and drops forms with no changes', async () => {
    const g = useGuided.getState()
    g.openWizard('style')
    await flush()
    g.setField('style', 'tone', 'Wry')
    g.openWizard('overview')
    await flush()
    expect(draftOf('style').form.values.tone).toBe('Wry')
    expect(dirtyDrafts(useGuided.getState().drafts).map((d) => d.key)).toEqual(['style'])
    g.openWizard('style')
    expect(draftOf('style').form.values.tone).toBe('Wry')
    // The overview had no changes: it is dropped when you leave it.
    g.openWizard('style')
    g.openList('character')
    expect(draftOf('overview')).toBeUndefined()
    // The style, with changes, stays.
    expect(draftOf('style')).toBeTruthy()
    g.discardAll()
    expect(Object.keys(useGuided.getState().drafts)).toHaveLength(0)
  })

  it('follows a change made elsewhere when the form has no changes, and keeps a form that has', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    g.openWizard('style')
    await flush()
    g.setField('style', 'tone', 'Wry')
    disk['bible/mara.md'] = MARA_FILE.replace('Hero', 'Rival')
    listeners['novel:changed']?.({ kind: 'text', folder: FOLDER, path: 'bible/mara.md', hash: 'x' } as never)
    await new Promise((r) => setTimeout(r, 260))
    await flush()
    expect(draftOf('style').form.values.tone).toBe('Wry')
    // mara was dropped when the pane moved to the style; reopening reads the new text.
    g.openWizard('character', 'mara')
    await flush()
    expect(draftOf('entry:mara').form.values.role).toBe('Rival')
  })
})

// ---------------------------------------------------------------------------------------------
// AI help
// ---------------------------------------------------------------------------------------------

describe('AI help', () => {
  it('turns a fill reply into greyed suggestions; Use puts one in the field and Use all the rest', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    await g.assist('entry:mara', 'fill')
    expect(invokeMock).toHaveBeenCalledWith('guided:assist', expect.objectContaining({ kind: 'fill', template: 'character', entryId: 'mara', folder: FOLDER }))
    expect(draftOf('entry:mara').jobId).toBe('j1')
    listeners['guided:job']?.(job('j1', 'writing', 'fill', { template: 'character' }) as never)
    listeners['guided:job']?.(
      job('j1', 'done', 'fill', { template: 'character', result: { values: { role: 'Rival', look: 'Tall, scarred.', personality: 'Dry.' } }, endedAt: 2 }) as never
    )
    const d = draftOf('entry:mara')
    // Role already has text, so only the empty fields are offered.
    expect(d.aids.suggestions).toEqual({ look: 'Tall, scarred.', personality: 'Dry.' })
    expect(d.form.values.look).toBe('')
    expect(invokeMock).toHaveBeenCalledWith('guided:dismiss', 'j1')
    g.useSuggestion('entry:mara', 'look')
    expect(draftOf('entry:mara').form.values.look).toBe('Tall, scarred.')
    expect(draftOf('entry:mara').aids.suggestions).toEqual({ personality: 'Dry.' })
    g.useAllSuggestions('entry:mara')
    expect(draftOf('entry:mara').form.values.personality).toBe('Dry.')
    expect(draftOf('entry:mara').aids.suggestions).toEqual({})
    // A suggestion is only text in the form: nothing was saved.
    expect(saved).toHaveLength(0)
  })

  it('does not offer Fill when every field has text, and says why when another job holds the model', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    busy.reason = 'A chat reply is running.'
    await g.assist('entry:mara', 'fill')
    expect(invokeMock).not.toHaveBeenCalledWith('guided:assist', expect.anything())
    expect(draftOf('entry:mara').message?.text).toBe('A chat reply is running. Try again when it has finished.')
    busy.reason = null
    for (const f of ['summary', 'role', 'look', 'personality', 'background', 'wantsFears', 'arc', 'relationships', 'voice']) g.setField('entry:mara', f, 'x')
    await g.assist('entry:mara', 'fill')
    expect(invokeMock).not.toHaveBeenCalledWith('guided:assist', expect.anything())
    expect(draftOf('entry:mara').message?.text).toBe('Every field already has text.')
  })

  it('shows a reply that did not parse with its raw text, and Retry runs the same request again', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    await g.assist('entry:mara', 'options', { fieldId: 'look' })
    listeners['guided:job']?.(job('j1', 'error', 'options', { template: 'character', fieldId: 'look', text: 'Sure! Here are some ideas', error: 'The reply was not valid JSON.' }) as never)
    expect(draftOf('entry:mara').jobError).toEqual({ id: 'j1', error: 'The reply was not valid JSON.', text: 'Sure! Here are some ideas' })
    // Nothing changed in the form.
    expect(draftOf('entry:mara').form.values.look).toBe('')
    invokeMock.mockClear()
    await g.retryAssist('entry:mara')
    expect(invokeMock).toHaveBeenCalledWith('guided:dismiss', 'j1')
    expect(invokeMock).toHaveBeenCalledWith('guided:assist', expect.objectContaining({ kind: 'options', fieldId: 'look' }))
    expect(draftOf('entry:mara').jobError).toBeNull()
  })

  it('shows options under the field, and Use puts one in', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    await g.assist('entry:mara', 'options', { fieldId: 'look' })
    listeners['guided:job']?.(job('j1', 'done', 'options', { template: 'character', fieldId: 'look', result: { options: ['Tall.', 'Short.', 'Scarred.'] } }) as never)
    expect(draftOf('entry:mara').aids.options.look).toEqual(['Tall.', 'Short.', 'Scarred.'])
    g.useOption('entry:mara', 'look', 'Short.')
    expect(draftOf('entry:mara').form.values.look).toBe('Short.')
    expect(draftOf('entry:mara').aids.options.look).toBeUndefined()
  })

  it('runs an interview: questions first, then the answers go back as interviewFill', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    await g.assist('entry:mara', 'interview')
    listeners['guided:job']?.(job('j1', 'done', 'interview', { template: 'character', result: { questions: [{ question: 'What does she fear?', suggestion: 'Deep water.' }, { question: 'Who does she trust?', suggestion: '' }] } }) as never)
    expect(draftOf('entry:mara').aids.questions).toHaveLength(2)
    await g.submitInterview('entry:mara')
    expect(draftOf('entry:mara').message?.text).toBe('Answer at least one question first.')
    g.useAnswerSuggestion('entry:mara', 0)
    expect(draftOf('entry:mara').aids.answers[0]).toBe('Deep water.')
    invokeMock.mockClear()
    await g.submitInterview('entry:mara')
    expect(invokeMock).toHaveBeenCalledWith('guided:assist', expect.objectContaining({ kind: 'interviewFill', questions: ['What does she fear?', 'Who does she trust?'], answers: ['Deep water.', ''] }))
  })

  it('keeps the suggested cards until Use opens a new, unsaved entry with the name and line', async () => {
    const g = useGuided.getState()
    await g.suggestCards('character')
    expect(invokeMock).toHaveBeenCalledWith('guided:assist', expect.objectContaining({ kind: 'suggest', template: 'character' }))
    listeners['guided:job']?.(job('j1', 'done', 'suggest', { template: 'character', result: { cards: [{ name: 'Oskar', line: 'The ferryman who knows too much.' }] } }) as never)
    expect(useGuided.getState().cards.character).toEqual([{ name: 'Oskar', line: 'The ferryman who knows too much.' }])
    g.openNew('character', { name: 'Oskar', line: 'The ferryman who knows too much.' })
    const key = (useGuided.getState().pane as { key: string }).key
    expect(draftOf(key).form.name).toBe('Oskar')
    expect(draftOf(key).form.values.summary).toBe('The ferryman who knows too much.')
    expect(saved).toHaveLength(0)
  })

  it('Stop sends guided:abort for the running job', async () => {
    const g = useGuided.getState()
    g.openWizard('character', 'mara')
    await flush()
    await g.assist('entry:mara', 'fill')
    listeners['guided:job']?.(job('j1', 'writing', 'fill', { template: 'character' }) as never)
    g.abort()
    expect(invokeMock).toHaveBeenCalledWith('guided:abort', 'j1')
    listeners['guided:job']?.(job('j1', 'stopped', 'fill', { template: 'character' }) as never)
    expect(draftOf('entry:mara').message?.text).toMatch(/Stopped/)
  })
})

// ---------------------------------------------------------------------------------------------
// New project
// ---------------------------------------------------------------------------------------------

describe('New project', () => {
  it('a guided story creates the project, starts guided.json and opens the Story overview wizard', async () => {
    story = null
    useNovel.setState({ state: novelState({ bible: [] }) })
    invokeMock.mockClear()
    await useGuided.getState().createProject('The Ferry', 'guided')
    expect(novelFake.createProject).toHaveBeenCalledWith('The Ferry')
    expect(invokeMock).toHaveBeenCalledWith('guided:start', FOLDER, DEFAULT_GUIDED_SETUP)
    expect(useGuided.getState().mode).toBe('guided')
    expect(useGuided.getState().pane).toEqual({ kind: 'wizard', key: 'overview' })
    expect(draftOf('overview').target.kind).toBe('new')
    expect(draftOf('overview').form.title).toBe('Ferry')
  })

  it('a blank project only creates the project', async () => {
    story = null
    useGuided.getState().enter(FOLDER)
    await flush()
    invokeMock.mockClear()
    await useGuided.getState().createProject('Blank one', 'blank')
    expect(novelFake.createProject).toHaveBeenCalledWith('Blank one')
    expect(invokeMock).not.toHaveBeenCalledWith('guided:start', expect.anything(), expect.anything())
    expect(useGuided.getState().mode).toBe('editor')
  })

  it('Make this a guided story starts guided.json on an existing project', async () => {
    story = null
    useGuided.getState().enter(FOLDER)
    await flush()
    expect(await useGuided.getState().startGuided()).toBe(true)
    expect(useGuided.getState().story?.rev).toBe(0)
    expect(useGuided.getState().mode).toBe('guided')
  })

  it('saves what was typed in the Editor before the guided forms read the files', async () => {
    useGuided.setState({ mode: 'editor' })
    await useGuided.getState().setMode('guided')
    expect(novelFake.flushAll).toHaveBeenCalled()
    expect(keyOfTarget({ kind: 'style' })).toBe('style')
  })
})
