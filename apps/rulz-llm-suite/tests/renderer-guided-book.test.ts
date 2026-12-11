/// <reference lib="dom" />
// Guided writing S4, desktop: the book rules (lib/guidedBookView.ts), the story store (stores/guidedStory.ts) and the S4 scene
// rules in lib/guidedSceneView.ts (Reopen, Check, Fix, earlier approvals) with a fake window API. No component is rendered.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedBookPreview, GuidedStory } from '../src/shared/guided'

const invokeMock = vi.fn(async (_channel: string, ..._args: unknown[]) => undefined as unknown)
const toastMock = vi.hoisted(() => ({ error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }))
const guidedFake = vi.hoisted(() => ({ refresh: vi.fn(async () => undefined) }))

vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (channel: string, ...args: unknown[]) => invokeMock(channel, ...args),
  on: () => () => undefined,
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
vi.mock('../src/renderer/src/stores/novel', async () => {
  const { create } = await import('zustand')
  const useNovel = create(() => ({ folder: 'C:/books/ferry' as string | null, state: null as unknown }))
  return { useNovel }
})
vi.mock('../src/renderer/src/stores/guided', async () => {
  const { create } = await import('zustand')
  const useGuided = create(() => ({ story: null as unknown, refresh: guidedFake.refresh }))
  return { useGuided }
})

import {
  authorProblem,
  bookRequestOf,
  changedAsk,
  changedScenes,
  exportBlocked,
  fieldsOf,
  languageProblem,
  languageSelectValue,
  settingsOf,
  shownOf,
  writtenPath
} from '../src/renderer/src/lib/guidedBookView'
import { GUIDED_UPDATE_EMPTY_MESSAGE } from '../src/shared/guidedScene'
import { approvedActions, checkModel, earlierRows, fixNoteId, fixPlan, itemRow, parseFixNoteId, reopenedLine, replacedValueText, updateRefusalView, writtenBeforeLines } from '../src/renderer/src/lib/guidedSceneView'
import { useGuidedStory } from '../src/renderer/src/stores/guidedStory'
import { useGuided } from '../src/renderer/src/stores/guided'
import type { GuidedSceneView } from '../src/shared/guidedScene'

const FOLDER = 'C:/books/ferry'

const story = (rev: number, setup: Record<string, unknown> = {}): GuidedStory => ({ rev, setup: { ...setup } }) as unknown as GuidedStory

const preview = (patch: Partial<GuidedBookPreview> = {}): GuidedBookPreview => ({
  folder: FOLDER,
  title: 'Ferry',
  finished: true,
  chapters: [
    {
      chapterId: 'c1',
      heading: 'Chapter 1: Night crossing',
      scenes: [
        { sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'approved', approvalId: 'a1', fileHash: 'h1', words: 100 },
        { sceneId: 's2', label: 'Chapter 1, Scene 2', source: 'changed', approvalId: 'a2', fileHash: 'h2', words: 50 }
      ]
    }
  ],
  words: 150,
  chars: 800,
  problems: [],
  ...patch
})

describe('author and language', () => {
  it('accepts an empty author and refuses a long or multi-line one', () => {
    expect(authorProblem('')).toBeNull()
    expect(authorProblem('Mara Voss')).toBeNull()
    expect(authorProblem('a\nb')).not.toBeNull()
    expect(authorProblem('x'.repeat(201))).not.toBeNull()
  })

  it('checks the language tag and picks the list entry or Other', () => {
    expect(languageProblem('en')).toBeNull()
    expect(languageProblem('pt-BR')).toBeNull()
    expect(languageProblem('english language')).not.toBeNull()
    expect(languageProblem('')).not.toBeNull()
    expect(languageSelectValue('de')).toBe('de')
    expect(languageSelectValue('sw')).toBe('other')
  })

  it('reads the fields from the story setup', () => {
    expect(fieldsOf(story(4, { bookAuthor: ' Mara ', bookLanguage: 'fr' }))).toEqual({ author: 'Mara', language: 'fr', rev: 4 })
    expect(fieldsOf(story(1))).toEqual({ author: '', language: 'en', rev: 1 })
  })
})

describe('book preview rules', () => {
  it('builds the shown map from the preview', () => {
    expect(shownOf(preview())).toEqual({ s1: { approvalId: 'a1', fileHash: 'h1' }, s2: { approvalId: 'a2', fileHash: 'h2' } })
  })

  it('asks which text to use only when a scene changed after approval', () => {
    const a = changedAsk(preview())
    expect(a.ask).toBe(true)
    expect(a.changedLine).toBe('1 scene was changed in the Editor after approval: Chapter 1, Scene 2.')
    const none = changedAsk(preview({ chapters: [{ chapterId: 'c1', heading: 'Chapter 1', scenes: [{ sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'approved', approvalId: 'a1', fileHash: 'h1', words: 1 }] }] }))
    expect(none.ask).toBe(false)
    const lost = changedAsk(preview({ chapters: [{ chapterId: 'c1', heading: 'Chapter 1', scenes: [{ sceneId: 's1', label: 'Chapter 1, Scene 1', source: 'unreadable', approvalId: 'a1', fileHash: 'h1', words: 1 }] }] }))
    expect(lost.ask).toBe(false)
    expect(lost.unreadableLines).toHaveLength(1)
  })

  it('says why Export is off, in order', () => {
    const fields = { author: '', language: 'en', rev: 1 }
    const base = { preview: preview(), formats: ['markdown' as const], folder: 'C:/out', fields, working: false }
    expect(exportBlocked(base)).toBeNull()
    expect(exportBlocked({ ...base, preview: null })).toBe('Reading the book.')
    expect(exportBlocked({ ...base, preview: preview({ problems: ['Chapter 2, Scene 3 is not approved.'] }) })).toBe('Chapter 2, Scene 3 is not approved.')
    expect(exportBlocked({ ...base, formats: [] })).toBe('Choose at least one format.')
    expect(exportBlocked({ ...base, fields: { ...fields, language: 'no good' } })).not.toBeNull()
    expect(exportBlocked({ ...base, folder: null })).toBe('Choose a folder first.')
    expect(exportBlocked({ ...base, working: true })).toBe('Working.')
  })

  it('builds the request with what the screen showed', () => {
    const req = bookRequestOf(FOLDER, preview(), { author: ' Mara ', language: 'de', rev: 7 }, 'file')
    expect(req).toEqual({ folder: FOLDER, changed: 'file', shown: shownOf(preview()), author: 'Mara', language: 'de', rev: 7 })
    expect(bookRequestOf(FOLDER, preview(), { author: '  ', language: 'en', rev: 1 }, 'approved').author).toBeNull()
  })

  it('joins the written path with the folder separator', () => {
    expect(writtenPath('C:\\out\\', 'book.md')).toBe('C:\\out\\book.md')
    expect(writtenPath('/home/me/out', 'book.md')).toBe('/home/me/out/book.md')
  })

  it('lists the changed scenes of an approved story', () => {
    const outline = { chapters: [{ id: 'c1', title: 'One', scenes: [{ id: 's1', title: 'A' }, { id: 's2', title: 'B' }] }] }
    const list = {
      scenes: {
        s1: { step: 'approved', changedSinceApproval: false },
        s2: { step: 'approved', changedSinceApproval: true }
      }
    }
    const rows = changedScenes(list as never, outline as never)
    expect(rows.map((r) => r.sceneId)).toEqual(['s2'])
    expect(changedScenes(null, outline as never)).toEqual([])
  })
})

describe('settings and records export', () => {
  it('reads the four settings with their defaults', () => {
    expect(settingsOf({} as never)).toEqual({ autoQuestions: true, skipQuestions: false, questionsPerRound: 5, draftMethod: 'beats' })
    expect(settingsOf({ autoQuestions: false, skipQuestions: true, questionsPerRound: 8, draftMethod: 'whole' } as never)).toEqual({ autoQuestions: false, skipQuestions: true, questionsPerRound: 8, draftMethod: 'whole' })
  })
})

describe('Fix and earlier approvals (scene rules)', () => {
  it('round-trips the fix note id', () => {
    const id = fixNoteId('v-abcdefghij', 'abc/def')
    expect(parseFixNoteId(id)).toEqual({ versionId: 'v-abcdefghij', key: 'abc/def' })
  })

  it('widens the quote to its paragraph and appends the suggestion after what was typed', () => {
    const text = 'First paragraph.\n\nShe walked to the red door and opened it.\n\nLast one.'
    const plan = fixPlan(text, { quote: 'the red door', suggestion: 'Make the door blue.', problem: 'The door was blue before.' }, '')
    expect(plan.part).not.toBeNull()
    expect(text.slice(plan.part!.from, plan.part!.to)).toBe('She walked to the red door and opened it.')
    expect(plan.note).toBe('Make the door blue.')
    expect(fixPlan(text, { quote: 'the red door', suggestion: 'Make the door blue.', problem: '' }, 'Keep it short.').note).toBe('Keep it short.\n\nMake the door blue.')
    expect(fixPlan(text, { quote: 'the red door', suggestion: 'Make the door blue.', problem: '' }, 'Make the door blue.').note).toBe('Make the door blue.')
    expect(fixPlan(text, { quote: 'not in the text', suggestion: 'x', problem: '' }, '').part).toBeNull()
  })

  it('lists earlier approvals, each replaced by the next newer one', () => {
    const v = { earlier: [{ approvalId: 'a2', at: '2026-12-02T10:00:00.000Z', versionId: 'v1', hasRecord: true }, { approvalId: 'a1', at: '2026-12-01T10:00:00.000Z', versionId: 'v1', hasRecord: false }], index: { approved: { at: '2026-12-03T10:00:00.000Z' } } }
    const rows = earlierRows(v as never)
    expect(rows).toHaveLength(2)
    expect(rows[0].replacedBy).toMatch(/^Replaced by the approval of /)
    expect(rows[1].hasRecord).toBe(false)
    expect(earlierRows(null)).toEqual([])
  })

  it('says a scene was reopened, and shows the written-before lines', () => {
    expect(reopenedLine(null)).toBeNull()
    expect(reopenedLine({ reopened: { approval: { at: '2026-12-03T10:00:00.000Z' } } } as never)).toMatch(/^Reopened from the approval of /)
    expect(writtenBeforeLines({ writtenBefore: [{ sceneId: 's3', label: 'Written before Chapter 1, Scene 1 was approved again.' }] } as never)).toEqual([{ sceneId: 's3', line: 'Written before Chapter 1, Scene 1 was approved again.' }])
    expect(writtenBeforeLines({} as never)).toEqual([])
  })

  it('offers Reopen and Update continuity only when the step rules allow, and marks a changed file', () => {
    const v = { file: { hash: 'new' }, index: { step: 'approved', approved: { fileHash: 'old' } } } as unknown as GuidedSceneView
    expect(approvedActions(v, { reopen: true, updateContinuity: true })).toEqual({ changed: true, reopen: true, updateContinuity: true, openInEditor: true, emptyLine: null })
    expect(approvedActions(v, { reopen: false, updateContinuity: false })).toMatchObject({ reopen: false, updateContinuity: false })
    expect(approvedActions(null, { reopen: false, updateContinuity: false }).changed).toBe(false)
  })

  it('shows the engine sentence in the This scene card when the approved file was emptied', () => {
    const emptied = { file: { hash: 'e3b0', words: 0 }, index: { step: 'approved', approved: { fileHash: 'old' } } } as unknown as GuidedSceneView
    const a = approvedActions(emptied, { reopen: true, updateContinuity: false })
    expect(a.emptyLine).toBe(GUIDED_UPDATE_EMPTY_MESSAGE)
    expect(a).toMatchObject({ updateContinuity: false, reopen: true, openInEditor: true })
    const changed = { file: { hash: 'new', words: 12 }, index: { step: 'approved', approved: { fileHash: 'old' } } } as unknown as GuidedSceneView
    expect(approvedActions(changed, { reopen: true, updateContinuity: true }).emptyLine).toBeNull()
    const same = { file: { hash: 'old', words: 0 }, index: { step: 'approved', approved: { fileHash: 'old' } } } as unknown as GuidedSceneView
    expect(approvedActions(same, { reopen: true, updateContinuity: false }).emptyLine).toBeNull()
  })

  it('shows an Update continuity refusal once: banner with Open in the Editor, the panel only for a hash conflict', () => {
    const journal = updateRefusalView({ ok: false, reason: 'conflict', cause: 'journal', message: 'Unsaved edits.' } as never)
    expect(journal).toEqual({ banner: { tone: 'warn', text: 'Unsaved edits.', action: 'openInEditor' }, panel: false })
    const size = updateRefusalView({ ok: false, reason: 'conflict', cause: 'size', message: 'Too long.' } as never)
    expect(size).toMatchObject({ panel: false, banner: { action: 'openInEditor' } })
    const empty = updateRefusalView({ ok: false, reason: 'stale', message: GUIDED_UPDATE_EMPTY_MESSAGE } as never)
    expect(empty).toEqual({ banner: { tone: 'warn', text: GUIDED_UPDATE_EMPTY_MESSAGE, action: 'openInEditor' }, panel: false })
    const file = updateRefusalView({ ok: false, reason: 'conflict', cause: 'file', message: 'Changed.' } as never)
    expect(file).toEqual({ banner: null, panel: true })
    expect(updateRefusalView({ ok: true } as never)).toBeNull()
  })

  it('names the replaced fact like the main label, not by its lower-case key', () => {
    const old = { id: 'k-1', kind: 'stateAdd', label: 'Adds: Oskar — carries: A brass storm lantern', after: { entity: 'oskar', kind: 'carries', value: 'A brass storm lantern' } }
    expect(replacedValueText(old as never)).toBe('Oskar — carries: A brass storm lantern')
    expect(replacedValueText({ ...old, kind: 'stateEdit', label: 'Changes: Oskar — carries: A lantern' } as never)).toBe('Oskar — carries: A lantern')
    expect(replacedValueText({ kind: 'summary', label: 'Summary of Scene 2', after: { summary: 'Mara arrives.' } } as never)).toBe('Mara arrives.')
    const item = { id: 'k-2', kind: 'stateEdit', label: 'Changes: Oskar — carries: A lamp', status: 'saved', pending: null, before: 1, after: 2, target: { kind: 'fact', factId: 'f' }, replaces: 'k-1', reason: null }
    expect(itemRow(item as never, { undoItem: true, editItem: true }, false, [old, item] as never).replacesLine).toBe('Replaces: Oskar — carries: A brass storm lantern')
  })

  it('lists a check only for the version it was made for, minus dismissed findings', () => {
    const finding = (key: string, quote: string) => ({ type: 'continuity', quote, problem: 'p', conflictsWith: '', suggestion: 's', key })
    const view = {
      dismissed: ['k2'],
      index: {
        activeVersion: 'v-aaaaaaaaaa',
        versions: [{ id: 'v-aaaaaaaaaa', textHash: 'th' }],
        check: { id: 'c-aaaaaaaaaa', versionId: 'v-aaaaaaaaaa', textHash: 'th', at: 't', modelId: 'm', findings: [finding('k1', 'red door'), finding('k2', 'blue door')], warnings: [] }
      }
    } as unknown as GuidedSceneView
    const text = 'The red door and the blue door.'
    const shown = checkModel(view, text, false)
    expect(shown.current).toBe(true)
    expect(shown.rows.map((r) => r.key)).toEqual(['k1'])
    expect(shown.hidden).toBe(1)
    expect(shown.rows[0].range).not.toBeNull()
    expect(checkModel(view, text, true).rows.map((r) => r.key)).toEqual(['k1', 'k2'])
    expect(shown.rows[0].waiting).toBe(false)
    // Fix waiting comes from the change file of the version in use.
    const waiting = { ...view, change: { baseVersionId: 'v-aaaaaaaaaa', findingKey: 'k1' } } as unknown as GuidedSceneView
    expect(checkModel(waiting, text, false).rows[0].waiting).toBe(true)
    const otherBase = { ...view, change: { baseVersionId: 'v-bbbbbbbbbb', findingKey: 'k1' } } as unknown as GuidedSceneView
    expect(checkModel(otherBase, text, false).rows[0].waiting).toBe(false)
    const other = { ...view, index: { ...view.index, versions: [{ id: 'v-aaaaaaaaaa', textHash: 'changed' }] } } as unknown as GuidedSceneView
    const stale = checkModel(other, text, false)
    expect(stale.current).toBe(false)
    expect(stale.rows).toEqual([])
    expect(stale.otherVersion).not.toBeNull()
  })
})

describe('story store', () => {
  beforeEach(() => {
    invokeMock.mockReset()
    toastMock.warning.mockReset()
    guidedFake.refresh.mockClear()
    useGuidedStory.getState().discardFields()
    useGuidedStory.getState().enter('C:/books/none')
    useGuidedStory.getState().discardFields()
    useGuidedStory.getState().enter(FOLDER)
    useGuidedStory.getState().discardFields()
    useGuided.setState({ story: story(3, { bookAuthor: 'Mara', bookLanguage: 'en' }) as never })
  })

  const ready = (): void => {
    useGuidedStory.setState({ open: true, preview: preview() })
    useGuidedStory.getState().startDialog()
  }

  it('sends the preview scenes and the fields rev, and takes the saved story', async () => {
    ready()
    useGuidedStory.getState().setFields({ author: 'Lena', language: 'de' })
    invokeMock.mockResolvedValueOnce({ ok: true, files: ['ferry.md'], warnings: [], saved: story(4, { bookAuthor: 'Lena', bookLanguage: 'de' }) })
    await useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    const [channel, req] = invokeMock.mock.calls[0] as [string, Record<string, unknown>]
    expect(channel).toBe('guided:exportBook')
    expect(req).toMatchObject({ folder: FOLDER, changed: 'approved', author: 'Lena', language: 'de', rev: 3, formats: ['markdown'], to: { kind: 'folder', path: 'C:/out' } })
    expect(req.shown).toEqual(shownOf(preview()))
    expect((useGuided.getState().story as unknown as GuidedStory).rev).toBe(4)
    expect(useGuidedStory.getState().fields?.rev).toBe(4)
    expect(useGuidedStory.getState().written).toEqual({ folder: 'C:/out', files: ['ferry.md'], warnings: [] })
  })

  it('keeps typed fields when another screen saved first, and offers theirs', async () => {
    ready()
    useGuidedStory.getState().setFields({ author: 'Typed' })
    invokeMock.mockResolvedValueOnce({ ok: false, reason: 'settings', message: 'The story changed.', story: story(5, { bookAuthor: 'Other', bookLanguage: 'fr' }), saved: null })
    await useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    const s = useGuidedStory.getState()
    expect(s.fields).toMatchObject({ author: 'Typed', rev: 5 })
    expect(s.theirs).toEqual({ author: 'Other', language: 'fr' })
    expect(s.notice?.text).toBe('The story changed.')
    s.useTheirs()
    expect(useGuidedStory.getState().fields).toMatchObject({ author: 'Other', language: 'fr' })
  })

  it('replaces the preview with the fresh one from a stale answer', async () => {
    ready()
    const fresh = preview({ words: 999 })
    invokeMock.mockResolvedValueOnce({ ok: false, reason: 'stale', message: 'A scene changed.', preview: fresh, saved: null })
    await useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    expect(useGuidedStory.getState().preview?.words).toBe(999)
    expect(useGuidedStory.getState().written).toBeNull()
  })

  it('drops a book result that arrives after Story finished was left, but still takes the saved story', async () => {
    ready()
    let finish: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (finish = r)))
    const p = useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    useGuidedStory.getState().setOpen(false)
    finish({ ok: true, files: ['a.md'], warnings: [], saved: story(9) })
    await p
    expect(useGuidedStory.getState().written).toBeNull()
    expect((useGuided.getState().story as unknown as GuidedStory).rev).toBe(9)
  })

  it('drops a result for another project entirely', async () => {
    ready()
    let finish: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (finish = r)))
    const p = useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    useGuidedStory.getState().enter('C:/books/other')
    finish({ ok: true, files: ['a.md'], warnings: [], saved: story(9) })
    await p
    expect((useGuided.getState().story as unknown as GuidedStory).rev).toBe(3)
    expect(useGuidedStory.getState().written).toBeNull()
  })

  it('saves a setting with the rev the screen showed, and reads the story again when it is stale', async () => {
    invokeMock.mockResolvedValueOnce(story(4, { skipQuestions: true }))
    await useGuidedStory.getState().saveSetting({ skipQuestions: true })
    expect(invokeMock).toHaveBeenCalledWith('guided:setSetup', FOLDER, 3, { skipQuestions: true })
    expect((useGuided.getState().story as unknown as GuidedStory).rev).toBe(4)
    invokeMock.mockRejectedValueOnce(new Error('The story changed in another window.'))
    await useGuidedStory.getState().saveSetting({ questionsPerRound: 8 })
    expect(useGuidedStory.getState().settingsMessage).toBe('The story changed in another window.')
    expect(guidedFake.refresh).toHaveBeenCalled()
  })

  it('keeps typed author and language per project through a switch and back, until saved or discarded', () => {
    ready()
    useGuidedStory.getState().setFields({ author: 'Typed', language: 'de' })
    useGuidedStory.getState().enter('C:/books/other')
    expect(useGuidedStory.getState().fields).toBeNull()
    useGuidedStory.getState().enter('C:\\books\\ferry\\')
    expect(useGuidedStory.getState().fields).toMatchObject({ author: 'Typed', language: 'de' })
    expect(useGuidedStory.getState().base).toEqual({ author: 'Mara', language: 'en' })
    // Untouched fields are not kept: they follow the story next time.
    useGuidedStory.getState().discardFields()
    useGuidedStory.getState().enter('C:/books/other')
    useGuidedStory.getState().enter(FOLDER)
    expect(useGuidedStory.getState().fields).toBeNull()
    ready()
    useGuidedStory.getState().enter('C:/books/other')
    useGuidedStory.getState().enter(FOLDER)
    expect(useGuidedStory.getState().fields).toBeNull()
  })

  it('drops an export started in an earlier visit, but takes its saved story', async () => {
    ready()
    useGuidedStory.getState().setOpen(true)
    let finish: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (finish = r)))
    const p = useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    // Leave and come back before the answer: the new visit must not show the old result.
    useGuidedStory.getState().setOpen(false)
    useGuidedStory.getState().setOpen(true)
    finish({ ok: true, files: ['old.md'], warnings: [], saved: story(8) })
    await p
    expect(useGuidedStory.getState().written).toBeNull()
    expect((useGuided.getState().story as unknown as GuidedStory).rev).toBe(8)
    expect(useGuidedStory.getState().fields?.rev).toBe(8)
  })

  it('an older preview read cannot overwrite a newer one', async () => {
    let first: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (first = r)))
    invokeMock.mockResolvedValueOnce(preview({ words: 222 }))
    const a = useGuidedStory.getState().loadPreview()
    await useGuidedStory.getState().loadPreview()
    expect(useGuidedStory.getState().preview?.words).toBe(222)
    first(preview({ words: 111 }))
    await a
    expect(useGuidedStory.getState().preview?.words).toBe(222)
  })

  it('a fresh preview from a stale answer is not overwritten by an older read', async () => {
    ready()
    useGuidedStory.getState().setOpen(true)
    let older: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (older = r)))
    const read = useGuidedStory.getState().loadPreview()
    invokeMock.mockResolvedValueOnce({ ok: false, reason: 'stale', message: 'A scene changed.', preview: preview({ words: 999 }), saved: null })
    await useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    older(preview({ words: 5 }))
    await read
    expect(useGuidedStory.getState().preview?.words).toBe(999)
  })

  it('treats only the values that were sent as saved; edits made during the export stay unsaved', async () => {
    ready()
    useGuidedStory.getState().setOpen(true)
    useGuidedStory.getState().setFields({ author: 'Sent' })
    let finish: (v: unknown) => void = () => undefined
    invokeMock.mockReturnValueOnce(new Promise((r) => (finish = r)))
    const p = useGuidedStory.getState().exportBook({ formats: ['markdown'], changed: 'approved', to: 'C:/out' })
    useGuidedStory.getState().setFields({ author: 'Edited meanwhile' })
    finish({ ok: true, files: ['a.md'], warnings: [], saved: story(4, { bookAuthor: 'Sent' }) })
    await p
    const s = useGuidedStory.getState()
    expect(s.base).toEqual({ author: 'Sent', language: 'en' })
    expect(s.fields).toMatchObject({ author: 'Edited meanwhile', rev: 4 })
    // Still typed (not saved): kept for the project, and a story change does not replace it.
    s.followStory(story(5, { bookAuthor: 'Else', bookLanguage: 'en' }))
    expect(useGuidedStory.getState().fields?.author).toBe('Edited meanwhile')
    expect(useGuidedStory.getState().theirs).toEqual({ author: 'Else', language: 'en' })
  })

  it('follows a story change only while the fields are untouched', () => {
    ready()
    useGuidedStory.getState().followStory(story(6, { bookAuthor: 'New', bookLanguage: 'es' }))
    expect(useGuidedStory.getState().fields).toMatchObject({ author: 'New', language: 'es', rev: 6 })
    useGuidedStory.getState().setFields({ author: 'Mine' })
    useGuidedStory.getState().followStory(story(7, { bookAuthor: 'Theirs', bookLanguage: 'es' }))
    expect(useGuidedStory.getState().fields).toMatchObject({ author: 'Mine', rev: 7 })
    expect(useGuidedStory.getState().theirs).toEqual({ author: 'Theirs', language: 'es' })
  })
})
