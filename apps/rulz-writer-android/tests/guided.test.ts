import { beforeEach, describe, expect, it, vi } from 'vitest'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedChecklist, type GuidedJob, type GuidedStory } from '../src/shared/guided'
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

const { useGuided, guidedError } = await import('../src/stores/guided')
const { useProject } = await import('../src/stores/project')
const { fileBody, headingRefusal, openForm, buildSaveRequest } = await import('../src/lib/guidedForm')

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

const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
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

describe('guided: checklist and loading', () => {
  it('reads guided:get and builds the checklist the desktop shows', async () => {
    await useGuided.getState().load(FOLDER)
    const g = useGuided.getState()
    expect(sent('guided:get')[0].args).toEqual([FOLDER])
    expect(g.story?.rev).toBe(1)
    const list = guidedChecklist(useProject.getState().state!, g.docs, g.story)
    expect(list.items.map((i) => [i.label, i.status])).toEqual([
      ['Story overview', 'done'],
      ['Writing style', 'done'],
      ['Characters', 'done'],
      ['Places', 'done'],
      ['World and rules', 'optional'],
      ['Canon rules', 'optional'],
      ['Groups', 'optional'],
      ['Important items', 'optional'],
      ['Act guide', 'optional'],
      ['Chapter guide', 'missing'],
      ['Write', 'missing']
    ])
    // A computer without actsCanon (0.58.0 and older): the two items are left out.
    expect(guidedChecklist(useProject.getState().state!, g.docs, g.story, null, false).items.map((i) => i.id)).not.toContain('canonRules')
    expect(list.items.find((i) => i.id === 'characters')?.entryIds).toEqual(['mara'])
    expect(list.otherEntries).toEqual(['guild'])
  })

  it('shows a project that is not a guided story, and makes it one', async () => {
    handlers['guided:get'] = () => ({ story: null, damaged: null, docs: [] })
    await useGuided.getState().load(FOLDER)
    expect(useGuided.getState().story).toBeNull()
    handlers['guided:start'] = () => {
      handlers['guided:get'] = () => ({ story: story(0), damaged: null, docs: [] })
      return story(0)
    }
    expect(await useGuided.getState().makeGuided()).toBe(true)
    expect(sent('guided:start')[0].args[0]).toBe(FOLDER)
    expect(useGuided.getState().story?.rev).toBe(0)
  })

  it('keeps the sentence of a damaged file', async () => {
    handlers['guided:get'] = () => ({ story: null, damaged: 'The guided story file is not valid JSON.', docs: [] })
    await useGuided.getState().load(FOLDER)
    expect(useGuided.getState().damaged).toBe('The guided story file is not valid JSON.')
  })

  it('an older computer refuses the channel: the phone shows the update message', async () => {
    handlers['guided:get'] = () => {
      throw new Error('That is not available from the phone.')
    }
    await useGuided.getState().load(FOLDER)
    expect(useGuided.getState().unsupported).toBe(true)
    expect(guidedError(new Error('That is not available yet.'))).toBe(GUIDED_PHONE_UPDATE_MESSAGE)
    expect(guidedError(new Error('Something else.'))).toBe('Something else.')
  })
})

describe('guided: wizard form and Save', () => {
  it('reads an entry file into one field per row and sends Save with before, values and baseHash', async () => {
    await useGuided.getState().load(FOLDER)
    expect(await useGuided.getState().openEntry('mara', 'character')).toBe(true)
    const form = useGuided.getState().form!
    expect(form.values.summary).toBe('A ferry pilot.')
    expect(form.values.role).toBe('Pilot')
    expect(form.baseHash).toBe('h1')
    useGuided.getState().setValue('look', 'Tall, with a scar.')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'h2', entryId: 'mara', rev: null })
    expect(await useGuided.getState().save()).toBe(true)
    const req = sent('guided:saveDoc')[0].args[0] as Record<string, unknown>
    expect(req).toMatchObject({ folder: FOLDER, target: { kind: 'entry', id: 'mara', template: 'character' }, baseHash: 'h1' })
    expect((req.before as Record<string, string>).look).toBe('Tall.')
    expect((req.values as Record<string, string>).look).toBe('Tall, with a scar.')
    expect(req.name).toBeUndefined()
    // Saved: the next save is based on the new file.
    const after = useGuided.getState().form!
    expect(after.baseHash).toBe('h2')
    expect(after.before.look).toBe('Tall, with a scar.')
  })

  it('reuses the request id and the empty base when a new entry is saved again after a lost answer', async () => {
    await useGuided.getState().load(FOLDER)
    useGuided.getState().openNew('character')
    useGuided.getState().setName('Ilse')
    useGuided.getState().setValue('role', 'Rival')
    let attempt = 0
    handlers['guided:saveDoc'] = () => {
      if (++attempt === 1) throw new Error('Lost the connection to the computer.')
      return { ok: true, hash: 'n1', entryId: 'ilse', rev: null }
    }
    expect(await useGuided.getState().save()).toBe(false)
    expect(await useGuided.getState().save()).toBe(true)
    const [a, b] = sent('guided:saveDoc').map((c) => c.args[0] as { target: { kind: string; requestId: string }; baseHash: string; name: string })
    expect(a.target.kind).toBe('new')
    expect(a.target.requestId).toMatch(/^[A-Za-z0-9_.-]{6,100}$/)
    expect(b.target.requestId).toBe(a.target.requestId)
    expect([a.baseHash, b.baseHash, a.name, b.name]).toEqual(['', '', 'Ilse', 'Ilse'])
    // After success the form is an existing entry.
    expect(useGuided.getState().form!.target).toMatchObject({ kind: 'entry', id: 'ilse' })
    expect(useGuided.getState().form!.requestId).toBeNull()
  })

  it('refuses a line that starts with "## " and sends nothing', async () => {
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openEntry('mara', 'character')
    useGuided.getState().setValue('look', 'Tall.\n## Sneaky\nmore')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'h2', entryId: 'mara', rev: null })
    expect(await useGuided.getState().save()).toBe(false)
    expect(sent('guided:saveDoc')).toHaveLength(0)
    expect(useGuided.getState().formError).toMatch(/Look has a line that starts with "## "/)
    expect(headingRefusal(openForm({ template: 'character', target: { kind: 'new', template: 'character', requestId: 'abcdef' }, name: 'x', file: null, project: { title: '', povTense: '' }, story: null }))).toBeNull()
  })

  it('keeps the author’s values when only a later step failed, and retries just the rest', async () => {
    await useGuided.getState().load(FOLDER)
    handlers['novel:readFile'] = () => fileOf('---\nname: Story overview\nkind: lore\ntemplate: overview\n---\nA tale.\n', 'o1')
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().setProject({ title: 'The Ferry' })
    useGuided.getState().setSetup({ length: 'short' })
    useGuided.getState().setValue('genre', 'Mystery')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'error', error: 'The file was saved, but the story length and planning style were not: nope', hash: 'o2', entryId: 'story-overview', notSaved: ['setup'] })
    expect(await useGuided.getState().save()).toBe(false)
    const form = useGuided.getState().form!
    expect(form.values.genre).toBe('Mystery')
    expect(form.baseHash).toBe('o2')
    expect(form.projectBefore.title).toBe('The Ferry')
    expect(form.setupBefore?.length).toBe('novel')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o3', entryId: 'story-overview', rev: 2 })
    expect(await useGuided.getState().save()).toBe(true)
    const [first, second] = sent('guided:saveDoc').map((c) => c.args[0] as Record<string, unknown>)
    expect(first).toMatchObject({ projectPatch: { title: 'The Ferry' }, setupPatch: { length: 'short' }, rev: 1 })
    expect(second).toMatchObject({ baseHash: 'o2', setupPatch: { length: 'short' }, rev: 1 })
    expect(second.projectPatch).toBeUndefined()
    expect((first.before as Record<string, string>).title).toBe('Ferry')
    expect((first.before as Record<string, string>).povTense).toBeUndefined()
    expect((second.before as Record<string, string>).title).toBeUndefined()
    expect(useGuided.getState().form!.rev).toBe(2)
  })

  it('a stale guided rev reloads the story with the sentence and keeps the typed text', async () => {
    await useGuided.getState().load(FOLDER)
    handlers['novel:readFile'] = () => fileOf('---\nname: Story overview\nkind: lore\ntemplate: overview\n---\nA tale.\n', 'o1')
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().setSetup({ planning: 'full' })
    useGuided.getState().setValue('genre', 'Mystery')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'stale', message: 'This guided story was changed on another screen. It has been reloaded.' })
    handlers['guided:get'] = () => ({ story: story(5), damaged: null, docs: [] })
    expect(await useGuided.getState().save()).toBe(false)
    expect(useGuided.getState().formError).toBe('This guided story was changed on another screen. It has been reloaded.')
    expect(useGuided.getState().story?.rev).toBe(5)
    expect(useGuided.getState().form!.rev).toBe(5)
    expect(useGuided.getState().form!.values.genre).toBe('Mystery')
  })

  it('a conflict can keep the author’s changes on the computer’s version', async () => {
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openEntry('mara', 'character')
    useGuided.getState().setValue('look', 'Scarred.')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'file', diskHash: 'h9', diskText: MARA.replace('Pilot', 'Captain') })
    expect(await useGuided.getState().save()).toBe(false)
    expect(useGuided.getState().conflict?.diskHash).toBe('h9')
    useGuided.getState().keepMine()
    expect(useGuided.getState().conflict).toBeNull()
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'h10', entryId: 'mara', rev: null })
    await useGuided.getState().save()
    const second = sent('guided:saveDoc')[1].args[0] as { baseHash: string; before: Record<string, string>; values: Record<string, string> }
    expect(second.baseHash).toBe('h9')
    expect(second.before.look).toBe('Tall.')
    expect(second.values.look).toBe('Scarred.')
  })

  it('splits front matter off a file and mirrors the style’s point of view into the project', () => {
    expect(fileBody('---\nname: A\n---\nBody\n')).toBe('Body\n')
    expect(fileBody('---\r\nname: A\r\n---\r\nBody\r\n')).toBe('Body\n')
    expect(fileBody('No front matter')).toBe('No front matter')
    const form = openForm({ template: 'style', target: { kind: 'style' }, name: '', file: { text: 'Plain.', hash: 'sh', readOnly: false }, project: { title: 'Ferry', povTense: 'Close third, past' }, story: null })
    form.values = { ...form.values, pov: 'First person, present' }
    const req = buildSaveRequest(FOLDER, form)
    expect(req.projectPatch).toEqual({ povTense: 'First person, present' })
    expect(req.before.povTense).toBe('Close third, past')
    expect(req.before.title).toBeUndefined()
  })

  it('a late project conflict after the file was written re-reads the project and keeps the edits', async () => {
    await useGuided.getState().load(FOLDER)
    handlers['novel:readFile'] = () => fileOf('---\nname: Story overview\nkind: lore\ntemplate: overview\n---\nA tale.\n', 'o1')
    await useGuided.getState().openEntry('story-overview', 'overview')
    useGuided.getState().setProject({ title: 'The Ferry' })
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'error', error: 'The file was saved, but the project settings were not: changed. Reload them and save again.', hash: 'o2', entryId: 'story-overview', notSaved: ['project'] })
    handlers['novel:openProject'] = () => ({ ...projectState([]), project: { title: 'Other title', povTense: 'Close third, past' } })
    expect(await useGuided.getState().save()).toBe(false)
    const form = useGuided.getState().form!
    expect(form.baseHash).toBe('o2')
    expect(form.project.title).toBe('The Ferry')
    expect(form.projectBefore.title).toBe('Other title')
    expect(useGuided.getState().formError).toMatch(/Reload them and save again/)
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o3', entryId: 'story-overview', rev: 1 })
    await useGuided.getState().save()
    const second = sent('guided:saveDoc')[1].args[0] as { baseHash: string; projectPatch: { title: string }; before: Record<string, string> }
    expect(second.baseHash).toBe('o2')
    expect(second.projectPatch.title).toBe('The Ferry')
    expect(second.before.title).toBe('Other title')
  })

  it('a project.json conflict re-reads the project instead of treating the answer as file text', async () => {
    await useGuided.getState().load(FOLDER)
    useGuided.getState().openNew('overview', 'Story overview')
    useGuided.getState().setProject({ title: 'The Ferry' })
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'project', diskHash: '', diskText: '' })
    handlers['novel:openProject'] = () => ({ ...projectState([]), project: { title: 'Other title', povTense: 'x' } })
    expect(await useGuided.getState().save()).toBe(false)
    expect(useGuided.getState().conflict).toBeNull()
    expect(sent('novel:openProject')).toHaveLength(1)
    expect(useGuided.getState().form!.projectBefore.title).toBe('Other title')
    expect(useGuided.getState().form!.project.title).toBe('The Ferry')
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o1', entryId: 'story-overview', rev: 1 })
    await useGuided.getState().save()
    expect((sent('guided:saveDoc')[1].args[0] as { before: Record<string, string> }).before.title).toBe('Other title')
  })
})

describe('guided: AI help', () => {
  beforeEach(async () => {
    await useGuided.getState().load(FOLDER)
    await useGuided.getState().openEntry('mara', 'character')
  })

  it('starts a job from the form and Use puts a suggestion into its field', async () => {
    handlers['guided:assist'] = () => job({ status: 'queued' })
    handlers['guided:dismiss'] = () => undefined
    await useGuided.getState().assist('fill')
    const req = sent('guided:assist')[0].args[0] as Record<string, unknown>
    expect(req).toMatchObject({ folder: FOLDER, kind: 'fill', template: 'character', entryId: 'mara', name: 'Mara' })
    expect((req.values as Record<string, string>).role).toBe('Pilot')
    useGuided.getState().job(job({ status: 'writing' }))
    expect(useGuided.getState().assistOpen).toBe(true)
    useGuided.getState().job(job({ status: 'done', result: { values: { personality: 'Dry and kind.', arc: 'Learns to stay.' } } }))
    expect(useGuided.getState().assistOpen).toBe(false)
    useGuided.getState().use('j1', 'personality', 'personality', 'Dry and kind.')
    expect(useGuided.getState().form!.values.personality).toBe('Dry and kind.')
    expect(useGuided.getState().used).toContain('j1:personality')
    // Use all fills what is left and does not touch what the author typed.
    useGuided.getState().setValue('arc', 'Mine.')
    useGuided.getState().useAll()
    expect(useGuided.getState().form!.values.arc).toBe('Mine.')
    await flush()
    expect(sent('guided:dismiss')).toHaveLength(1)
  })

  it('does not start a second job while one runs, and Stop sends guided:abort', async () => {
    handlers['guided:assist'] = () => job({ status: 'queued' })
    handlers['guided:abort'] = () => undefined
    await useGuided.getState().assist('fill')
    expect(await useGuided.getState().assist('interview')).toBeNull()
    expect(sent('guided:assist')).toHaveLength(1)
    await useGuided.getState().abort()
    expect(sent('guided:abort')[0].args).toEqual(['j1'])
  })

  it('shows the update message when the computer refuses the channel', async () => {
    handlers['guided:assist'] = () => {
      throw new Error('That is not available from the phone.')
    }
    expect(await useGuided.getState().assist('fill')).toBeNull()
    expect(useGuided.getState().unsupported).toBe(true)
  })

  it('a suggested card opens a new entry with its name and line', async () => {
    useGuided.getState().closeForm()
    handlers['guided:assist'] = () => job({ kind: 'suggest', status: 'queued' })
    await useGuided.getState().suggestFor('character')
    expect(sent('guided:assist')[0].args[0]).toMatchObject({ kind: 'suggest', template: 'character', values: {} })
    useGuided.getState().job(job({ kind: 'suggest', result: { cards: [{ name: 'Ilse', line: 'A rival pilot.' }] } }))
    useGuided.getState().useCard('j1', 'Ilse', 'A rival pilot.')
    const form = useGuided.getState().form!
    expect(form.name).toBe('Ilse')
    expect(form.values.summary).toBe('A rival pilot.')
    expect(form.target.kind).toBe('new')
  })

  it('interview answers go back as questions and answers', async () => {
    handlers['guided:assist'] = () => job({ kind: 'interview', status: 'queued' })
    await useGuided.getState().assist('interview')
    useGuided.getState().job(job({ kind: 'interview', result: { questions: [{ question: 'What does she fear?', suggestion: 'Open water.' }, { question: 'Who is she close to?', suggestion: '' }] } }))
    expect(useGuided.getState().answers).toEqual(['', ''])
    useGuided.getState().setAnswer(0, 'Open water.')
    useGuided.getState().job(job({ kind: 'interview', status: 'done', result: { questions: [{ question: 'What does she fear?', suggestion: 'Open water.' }, { question: 'Who is she close to?', suggestion: '' }] } }))
    handlers['guided:assist'] = () => job({ id: 'j2', kind: 'interviewFill', status: 'queued' })
    await useGuided.getState().fillFromAnswers()
    expect(sent('guided:assist')[1].args[0]).toMatchObject({ kind: 'interviewFill', questions: ['What does she fear?', 'Who is she close to?'], answers: ['Open water.', ''] })
  })
})

describe('guided: forms keep to themselves', () => {
  beforeEach(async () => {
    await useGuided.getState().load(FOLDER)
  })

  it('asks before leaving the project with unsaved wizard text; cancel keeps the form', async () => {
    await useGuided.getState().openEntry('mara', 'character')
    expect(await useGuided.getState().askLeave()).toBe(true)
    useGuided.getState().setValue('look', 'Changed.')
    const asked = useGuided.getState().askLeave()
    expect(useGuided.getState().leaveAsk).not.toBeNull()
    useGuided.getState().answerLeave(false)
    expect(await asked).toBe(false)
    expect(useGuided.getState().form!.values.look).toBe('Changed.')
    const again = useGuided.getState().askLeave()
    useGuided.getState().answerLeave(true)
    expect(await again).toBe(true)
  })

  it('a save answer lands only in the form it was sent for', async () => {
    await useGuided.getState().openEntry('mara', 'character')
    useGuided.getState().setValue('look', 'Scarred.')
    let answer!: (v: unknown) => void
    handlers['guided:saveDoc'] = () => new Promise((r) => (answer = r))
    const saving = useGuided.getState().save()
    await flush()
    useGuided.getState().closeForm()
    useGuided.getState().openNew('character', 'Ilse')
    const other = useGuided.getState().form!
    answer({ ok: true, hash: 'h2', entryId: 'mara', rev: null })
    expect(await saving).toBe(true)
    const now = useGuided.getState().form!
    expect(now.key).toBe(other.key)
    expect(now.baseHash).toBe('')
    expect(now.target.kind).toBe('new')
    expect(now.before).toEqual(other.before)
    expect(now.name).toBe('Ilse')
  })

  it('a conflict on a new entry keeps the changes on the entry the computer names', async () => {
    useGuided.getState().openNew('overview', 'Story overview')
    useGuided.getState().setValue('genre', 'Mystery')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'file', entryId: 'story-overview', diskHash: 'd1', diskText: 'x' })
    expect(await useGuided.getState().save()).toBe(false)
    expect(useGuided.getState().conflict?.entryId).toBe('story-overview')
    useGuided.getState().keepMine()
    const form = useGuided.getState().form!
    expect(form.target).toMatchObject({ kind: 'entry', id: 'story-overview' })
    expect(form.baseHash).toBe('d1')
    expect(form.requestId).toBeNull()
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'd2', entryId: 'story-overview', rev: 1 })
    await useGuided.getState().save()
    expect(sent('guided:saveDoc')[1].args[0]).toMatchObject({ target: { kind: 'entry', id: 'story-overview' }, baseHash: 'd1' })
  })

  it('the computer’s version reopens that entry; without an entry id there is no Keep', async () => {
    useGuided.getState().openNew('overview', 'Story overview')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'file', entryId: 'story-overview', diskHash: 'd1', diskText: 'x' })
    await useGuided.getState().save()
    useGuided.getState().useDisk()
    await flush()
    expect(sent('novel:readFile').some((c) => c.args[1] === 'bible/story-overview.md')).toBe(true)
    expect(useGuided.getState().form!.target).toMatchObject({ kind: 'entry', id: 'story-overview' })
    useGuided.getState().openNew('character', 'Ilse')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'file', entryId: null, diskHash: '', diskText: '' })
    await useGuided.getState().save()
    useGuided.getState().keepMine()
    expect(useGuided.getState().conflict).not.toBeNull()
    expect(useGuided.getState().form!.target.kind).toBe('new')
  })

  it('suggestions belong to the form that asked for them', async () => {
    await useGuided.getState().openEntry('mara', 'character')
    const a = useGuided.getState().form!
    handlers['guided:assist'] = () => job({ status: 'writing' })
    await useGuided.getState().assist('fill')
    expect(useGuided.getState().jobForms.j1).toBe(a.key)
    useGuided.getState().openNew('character', 'Ilse')
    const b = useGuided.getState().form!
    expect(useGuided.getState().shownJobId).toBe('j1')
    useGuided.getState().job(job({ status: 'done', result: { values: { personality: 'Dry.' } } }))
    useGuided.getState().useAll()
    expect(useGuided.getState().form!.values.personality).toBe('')
    expect(useGuided.getState().jobForms.j1).not.toBe(b.key)
    // A finished job is cleared when another form opens.
    useGuided.getState().openNew('character', 'Third')
    expect(useGuided.getState().shownJobId).toBeNull()
  })
})
