import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedAssistRequest, GuidedJob, GuidedSaveDocRequest, GuidedStory } from '../src/shared/guided'
import type { NovelProjectState } from '../src/shared/novel'

// The guided store and form logic with a pretend computer: each channel answers from a table the test sets.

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

const { suggestionsJob, useGuided } = await import('../src/stores/guided')
const { useProject } = await import('../src/stores/project')
const { buildSaveRequest, openForm } = await import('../src/lib/guidedForm')

const FOLDER = 'C:\\Novels\\Ferry'
const story = (rev = 1): GuidedStory => ({ format: 1, rev, createdAt: '2026-12-11T10:00:00.000Z', setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null } })
const entry = (id: string, name: string, kind: 'character' | 'place' | 'lore' | 'other', body = ''): NovelProjectState['bible'][number] => ({ id, name, kind, aliases: [], triggers: [], priority: 50, always: false, body, problems: [] })
const projectState = (bible: NovelProjectState['bible'], styleText = ''): NovelProjectState =>
  ({
    folder: FOLDER,
    project: { title: 'Ferry', povTense: 'Close third, past' },
    bible,
    style: { path: 'style.md', text: styleText, hash: 'sh', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    words: {},
    outline: { format: 1, chapters: [] }
  }) as unknown as NovelProjectState
const fileOf = (text: string, hash: string) => ({ path: 'x.md', text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
const MARA = '---\nname: Mara\nkind: character\ntemplate: character\n---\nA ferry pilot.\n\n## Role\nPilot\n\n## Look\nTall.\n'

const sent = (channel: string): { channel: string; args: unknown[] }[] => calls.filter((c) => c.channel === channel)
const job = (over: Partial<GuidedJob>): GuidedJob => ({
  id: 'j1',
  folder: FOLDER,
  kind: 'fill',
  template: 'character',
  fieldId: null,
  status: 'done',
  text: '',
  result: null,
  error: null,
  warnings: [],
  startedAt: 1,
  endedAt: 2,
  ...over
})

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  useGuided.getState().reset()
  useProject.setState({ state: projectState([entry('story-overview', 'Story overview', 'lore', 'x'), entry('mara', 'Mara', 'character'), entry('harbour', 'Harbour', 'place'), entry('guild', 'Guild', 'other')], 'Plain prose.') })
  handlers['guided:get'] = () => ({ story: story(), damaged: null, docs: [{ entryId: 'mara', template: 'character' }] })
  handlers['guided:jobs'] = () => []
  handlers['novel:readFile'] = (_folder, path) => fileOf(path === 'bible/mara.md' ? MARA : 'Plain prose.', path === 'bible/mara.md' ? 'h1' : 'sh')
  handlers['novel:openProject'] = () => projectState([entry('mara', 'Mara', 'character')])
})

const STYLE = 'Plain prose.\n\n## Point of view and tense\nClose third, past\n'
describe('style wizard and the point of view chosen in the overview', () => {
  beforeEach(async () => {
    // The author later changed the point of view in the overview; style.md still has the old words.
    const st = useProject.getState().state!
    useProject.setState({ state: { ...st, project: { ...st.project, povTense: 'First person, present' } } as never })
    const { GUIDED_TEMPLATES } = await import('../src/shared/guidedTemplates')
    const pov = GUIDED_TEMPLATES.style.fields.find((f) => f.id === 'pov')!
    handlers['novel:readFile'] = () => fileOf(STYLE.replace('Point of view and tense', pov.label), 'sh')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 's2', entryId: null, rev: null })
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openStyle()
    expect(useGuided.getState().form!.values.pov).toBe('Close third, past')
  })
  it('a style form that was only opened has no changes to discard', async () => {
    const { isFormDirty } = await import('../src/lib/guidedForm')
    expect(isFormDirty(useGuided.getState().form!)).toBe(false)
  })
  it('saving another style field does not put the old point of view back into the project', async () => {
    useGuided.getState().setValue('summary', 'Short sentences.')
    await useGuided.getState().save()
    expect((sent('guided:saveDoc')[0].args[0] as GuidedSaveDocRequest).projectPatch).toBeUndefined()
  })
  it('a point of view over 500 characters in the style is not sent as the project line (the computer refuses the whole save)', async () => {
    useGuided.getState().setValue('pov', 'Close third. '.repeat(50))
    await useGuided.getState().save()
    expect((sent('guided:saveDoc')[0].args[0] as GuidedSaveDocRequest).projectPatch).toBeUndefined()
  })
  const lastSave = (): GuidedSaveDocRequest => sent('guided:saveDoc').at(-1)!.args[0] as GuidedSaveDocRequest
  it('a changed point of view goes to the project, and later saves base on what the project has now', async () => {
    const s = useGuided.getState()
    s.setValue('pov', 'Second person')
    await s.save()
    expect(lastSave().projectPatch).toEqual({ povTense: 'Second person' })
    expect(lastSave().before.povTense).toBe('First person, present')
    s.setValue('summary', 'Short sentences.')
    await s.save()
    expect(lastSave().projectPatch).toBeUndefined()
    s.setValue('pov', 'Third person')
    await s.save()
    expect(lastSave().projectPatch).toEqual({ povTense: 'Third person' })
    expect(lastSave().before.povTense).toBe('Second person')
  })
  it('a point of view the project did not take is sent again by the next Save', async () => {
    const s = useGuided.getState()
    handlers['novel:openProject'] = () => ({ ...useProject.getState().state!, project: { title: 'Ferry', povTense: 'Omniscient' } })
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'error', error: 'The project could not be saved.', hash: 's2', entryId: null, rev: null, notSaved: ['project'] })
    s.setValue('pov', 'Second person')
    expect(await s.save()).toBe(false)
    const { isFormDirty } = await import('../src/lib/guidedForm')
    expect(isFormDirty(useGuided.getState().form!)).toBe(true)
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 's3', entryId: null, rev: null })
    expect(await s.save()).toBe(true)
    expect(lastSave()).toMatchObject({ projectPatch: { povTense: 'Second person' }, before: { povTense: 'Omniscient' }, baseHash: 's2' })
    expect(isFormDirty(useGuided.getState().form!)).toBe(false)
  })
  it('after a half saved point of view, the old one put back is saved in the file too', async () => {
    const s = useGuided.getState()
    const old = useGuided.getState().form!.values.pov
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'error', error: 'No.', hash: 's2', entryId: null, rev: null, notSaved: ['project'] })
    s.setValue('pov', 'Second person')
    await s.save()
    s.setValue('pov', old)
    const { isFormDirty } = await import('../src/lib/guidedForm')
    expect(isFormDirty(useGuided.getState().form!)).toBe(true)
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 's3', entryId: null, rev: null })
    await s.save()
    expect(lastSave()).toMatchObject({ values: { pov: old }, before: { pov: 'Second person' }, baseHash: 's2' })
  })
  it('the overview says why a very long point of view is refused', async () => {
    const { saveRefusal } = await import('../src/lib/guidedForm')
    const form = openForm({ template: 'overview', target: { kind: 'new', template: 'overview', requestId: 'abcdef' }, name: 'Story overview', file: null, project: { title: 'Ferry', povTense: '' }, story: null })
    expect(saveRefusal({ ...form, project: { title: 'Ferry', povTense: 'x'.repeat(501) } })).toMatch(/up to 500 characters/)
    expect(saveRefusal({ ...form, project: { title: 'Ferry', povTense: 'x'.repeat(500) } })).toBeNull()
  })
})

describe('overview: How it ends = Let the AI suggest one', () => {
  it('Fill still works on the ending and sends it as empty', async () => {
    const { ENDING_CHOICE_LINES } = await import('../src/shared/guidedTemplates')
    const { cleanValue, GUIDED_TEMPLATES } = await import('../src/shared/guidedTemplates')
    // Copied from the computer (rulz-llm-suite src/shared/guidedPrompts.ts emptyFieldsOf); runs.ts refuses Fill when it is empty.
    const emptyFieldsOf = (r: GuidedAssistRequest) => GUIDED_TEMPLATES[r.template].fields.filter((f) => !cleanValue(r.values?.[f.id] ?? '') && !cleanValue(r.before?.[f.id] ?? ''))
    const { emptyFieldIds } = await import('../src/lib/guidedForm')
    await useGuided.getState().load(FOLDER)
    useGuided.getState().openNew('overview', 'Story overview')
    for (const id of emptyFieldIds('overview', useGuided.getState().form!.values)) useGuided.getState().setValue(id, 'Text.')
    useGuided.getState().setValue('ending', ENDING_CHOICE_LINES.suggest)
    handlers['guided:assist'] = () => job({ template: 'overview', status: 'queued' })
    await useGuided.getState().assist('fill')
    const req = sent('guided:assist')[0].args[0] as GuidedAssistRequest
    // The computer's own rule: with no empty field it refuses Fill.
    expect({ button: emptyFieldIds('overview', useGuided.getState().form!.values), computer: emptyFieldsOf(req).map((f) => f.id) }).toEqual({ button: ['ending'], computer: ['ending'] })
    // Use all puts the text under the choice, which stays.
    useGuided.getState().job(job({ template: 'overview', result: { values: { ending: 'They sail home.' } } }))
    useGuided.getState().useAll()
    expect(useGuided.getState().form!.values.ending).toBe(`${ENDING_CHOICE_LINES.suggest}\nThey sail home.`)
  })
  it('keeps one choice line when the suggestion brings its own', async () => {
    const { ENDING_CHOICE_LINES } = await import('../src/shared/guidedTemplates')
    const { endingSuggestion } = await import('../src/lib/guidedForm')
    expect(endingSuggestion(ENDING_CHOICE_LINES.suggest, `${ENDING_CHOICE_LINES.known}\nThey sail home.`)).toBe(`${ENDING_CHOICE_LINES.suggest}\nThey sail home.`)
    expect(endingSuggestion('', 'They sail home.')).toBe('They sail home.')
  })
  it('the choice itself is still saved', async () => {
    const { ENDING_CHOICE_LINES } = await import('../src/shared/guidedTemplates')
    const form = openForm({ template: 'overview', target: { kind: 'new', template: 'overview', requestId: 'abcdef' }, name: 'Story overview', file: null, project: { title: 'Ferry', povTense: '' }, story: null })
    form.values.ending = ENDING_CHOICE_LINES.later
    expect(buildSaveRequest(FOLDER, form).values.ending).toBe(ENDING_CHOICE_LINES.later)
  })
})

describe('suggestion cards', () => {
  it('the other cards are still there after one was used', async () => {
    await useGuided.getState().load(FOLDER)
    useGuided.getState().showList('character')
    handlers['guided:dismiss'] = () => undefined
    handlers['guided:assist'] = () => job({ kind: 'suggest', status: 'queued' })
    await useGuided.getState().suggestFor('character')
    useGuided.getState().job(job({ kind: 'suggest', result: { cards: [{ name: 'Oskar', line: 'A smuggler.' }, { name: 'Ines', line: 'The mayor.' }] } }))
    useGuided.getState().useCard('j1', 'Oskar', 'A smuggler.')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'h', entryId: 'oskar', rev: null })
    await useGuided.getState().save()
    useGuided.getState().closeForm()
    expect(useGuided.getState().screen).toBe('list')
    expect(suggestionsJob(useGuided.getState(), 'place')).toBeNull()
    expect(suggestionsJob(useGuided.getState(), 'character')).toBe('j1')
    useGuided.getState().showSuggestions('character')
    expect(useGuided.getState()).toMatchObject({ shownJobId: 'j1', assistOpen: true })
    // The last card: nothing is left to show.
    useGuided.getState().useCard('j1', 'Ines', 'The mayor.')
    useGuided.getState().closeForm()
    expect(suggestionsJob(useGuided.getState(), 'character')).toBeNull()
  })
  it('a job still running, or the last one that failed, can be opened again', async () => {
    await useGuided.getState().load(FOLDER)
    handlers['guided:dismiss'] = () => undefined
    handlers['guided:assist'] = () => job({ kind: 'suggest', status: 'queued' })
    await useGuided.getState().suggestFor('character')
    useGuided.getState().setAssistOpen(false)
    expect(suggestionsJob(useGuided.getState(), 'character')).toBe('j1')
    useGuided.getState().job(job({ kind: 'suggest', status: 'error', error: 'No model.' }))
    expect(suggestionsJob(useGuided.getState(), 'character')).toBe('j1')
    // Retry sends the last request, so an older failure is not offered.
    useGuided.setState((s) => ({ ownJobs: [...s.ownJobs, 'j2'] }))
    expect(suggestionsJob(useGuided.getState(), 'character')).toBeNull()
  })
  it('cards left from an earlier run stay reachable, and a running form job keeps its Stop', async () => {
    await useGuided.getState().load(FOLDER)
    const cards = { cards: [{ name: 'Mara', line: 'A' }, { name: 'Ines', line: 'B' }] }
    useGuided.setState({
      jobs: { j1: job({ kind: 'suggest', status: 'done', result: cards }), j2: job({ id: 'j2', kind: 'suggest', status: 'stopped' }) },
      ownJobs: ['j1', 'j2'], jobForms: { j1: null, j2: null }, used: ['j1:card:Mara'], shownJobId: 'j2'
    } as never)
    expect(suggestionsJob(useGuided.getState(), 'character')).toBe('j1')
    useGuided.setState((s) => ({ jobs: { ...s.jobs, j3: job({ id: 'j3', kind: 'fill', status: 'writing' }) }, ownJobs: [...s.ownJobs, 'j3'], jobForms: { ...s.jobForms, j3: 'form' }, shownJobId: 'j3' }))
    useGuided.getState().showSuggestions('character')
    useGuided.getState().useCard('j1', 'Ines', 'B')
    expect(useGuided.getState().shownJobId).toBe('j3')
  })
})
