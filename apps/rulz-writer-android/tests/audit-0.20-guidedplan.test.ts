import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { GuidedActGuide, GuidedJob, GuidedPlanJob, GuidedSaveDocRequest, GuidedStory } from '../src/shared/guided'
import type { NovelProjectState } from '../src/shared/novel'

// Regression tests for the 0.20 audit of guided planning: typing in the Ending field, forms that follow another screen,
// and jobs that end while the phone is loading or away. A pretend computer answers each channel from a table.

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
const { planBusy, useGuidedPlan } = await import('../src/stores/guidedPlan')
const { useProject } = await import('../src/stores/project')
const { endingParts, endingValue, openForm, rebaseOnDisk, rebaseSetup, setSizeText } = await import('../src/lib/guidedForm')
const { actDraftOfGuide, actGuideOfDraft, actGuideSaveRefusal, JOB_GONE_MESSAGE, newActDraft } = await import('../src/lib/guidedPlan')
const { emptyPlan } = await import('../src/shared/guidedPlan')
const { ENDING_CHOICE_LINES, formToBody } = await import('../src/shared/guidedTemplates')

const FOLDER = 'C:\\Novels\\Ferry'
const MARA = '---\nname: Mara\nkind: character\ntemplate: character\n---\nA ferry pilot.\n\n## Role\nPilot\n\n## Look\nTall.\n'
const OVERVIEW = '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\nA tale.\n'

const story = (rev = 1, setup: Partial<GuidedStory['setup']> = {}): GuidedStory => ({
  format: 1,
  rev,
  createdAt: '2026-12-11T10:00:00.000Z',
  setup: { planning: 'chapters', length: 'novel', continuityModelId: null, chapters: null, scenesPerChapter: null, wordsPerScene: null, ...setup }
})
const got = (s: GuidedStory) => ({ story: s, damaged: null, docs: [], plan: emptyPlan(), planDamaged: null, sceneRanges: true, actsCanon: true, twoModels: true })
const projectState = (title = 'Ferry', povTense = 'Close third, past'): NovelProjectState =>
  ({
    folder: FOLDER,
    project: { title, povTense },
    bible: [
      { id: 'story-overview', name: 'Story overview', kind: 'lore', aliases: [], triggers: [], priority: 50, always: false, body: 'x', problems: [] },
      { id: 'mara', name: 'Mara', kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: '', problems: [] }
    ],
    style: { path: 'style.md', text: '', hash: 'sh', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null },
    words: {},
    outline: { format: 1, chapters: [] }
  }) as unknown as NovelProjectState
const fileOf = (text: string, hash: string) => ({ path: 'x.md', text, hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
const gjob = (over: Partial<GuidedJob>): GuidedJob => ({ id: 'j1', folder: FOLDER, kind: 'fill', template: 'character', fieldId: null, status: 'writing', text: '', result: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...over })
const pjob = (over: Partial<GuidedPlanJob> = {}): GuidedPlanJob => ({ id: 'p1', folder: FOLDER, kind: 'planChapters', chapterId: null, status: 'writing', text: '', progress: null, proposalIds: [], failed: [], error: null, warnings: [], startedAt: 1, endedAt: null, ...over })
const flush = (): Promise<void> => new Promise((r) => setTimeout(r, 0))
const saves = (): GuidedSaveDocRequest[] => calls.filter((c) => c.channel === 'guided:saveDoc').map((c) => c.args[0] as GuidedSaveDocRequest)
const g = () => useGuided.getState()
const p = () => useGuidedPlan.getState()

beforeEach(() => {
  calls.length = 0
  for (const k of Object.keys(handlers)) delete handlers[k]
  g().reset()
  useProject.setState({ state: projectState() })
  handlers['guided:get'] = () => got(story())
  handlers['guided:jobs'] = () => []
  handlers['guided:planJobs'] = () => []
  handlers['guided:dismiss'] = () => undefined
  handlers['novel:readFile'] = (_f, path) => (path === 'bible/mara.md' ? fileOf(MARA, 'h1') : fileOf(OVERVIEW, 'o1'))
})

describe('the Ending field', () => {
  // The field is redrawn from the stored value after every key, as FieldRow does.
  const type = (start: string, keys: string): string => {
    let value = start
    for (const ch of keys) value = endingValue(endingParts(value).choice, endingParts(value).text + ch)
    return value
  }

  it('keeps the spaces and line breaks typed in it', () => {
    expect(type('', 'She wins.\nThen')).toBe('She wins.\nThen')
  })

  it('keeps them under a How it ends choice too', () => {
    const value = type(endingValue('known', ''), 'She wins.\nThen')
    expect(value).toBe(`${ENDING_CHOICE_LINES.known}\nShe wins.\nThen`)
    expect(endingParts(value)).toEqual({ choice: 'known', text: 'She wins.\nThen' })
  })
})

describe('AI help', () => {
  const interview = (id: string, over: Partial<GuidedJob> = {}): GuidedJob =>
    gjob({ id, kind: 'interview', status: 'done', endedAt: 2, result: { questions: [{ question: `${id} one`, suggestion: '' }, { question: `${id} two`, suggestion: '' }] }, ...over })

  it('starts a new interview with empty answers, also with the same number of questions', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    handlers['guided:assist'] = () => interview('i1')
    await g().assist('interview')
    g().setAnswer(0, 'old answer')
    // The end of the job can come before the answer of the start.
    handlers['guided:assist'] = () => {
      g().job(interview('i2'))
      return interview('i2', { status: 'writing', result: null, endedAt: null })
    }
    await g().assist('interview')
    expect(g().shownJobId).toBe('i2')
    expect(g().answers).toEqual(['', ''])
  })

  it('keeps the answers when the new interview is refused', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    handlers['guided:assist'] = () => interview('i1')
    await g().assist('interview')
    g().setAnswer(0, 'my answer')
    handlers['guided:assist'] = () => {
      throw new Error('Busy. Try again when it has finished.')
    }
    await g().assist('interview')
    expect(g().answers).toEqual(['my answer', ''])
  })

  it('Retry repeats the job shown, not a request the computer refused', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    handlers['guided:assist'] = () => gjob({ status: 'error', error: 'x', endedAt: 2 })
    await g().assist('fill')
    handlers['guided:assist'] = () => {
      throw new Error('Busy. Try again when it has finished.')
    }
    await g().assist('options', { fieldId: 'role' })
    handlers['guided:assist'] = () => gjob({ id: 'j2' })
    await g().retry()
    expect((calls.filter((c) => c.channel === 'guided:assist')[2].args[0] as { kind: string }).kind).toBe('fill')
  })

  it('ends a job the computer no longer lists after a reconnect', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    handlers['guided:assist'] = () => gjob({})
    await g().assist('fill')
    await g().refresh()
    expect(g().jobs.j1).toMatchObject({ status: 'error', error: JOB_GONE_MESSAGE })
    handlers['guided:assist'] = () => gjob({ id: 'j2' })
    expect(await g().assist('fill')).not.toBeNull()
  })

  it('leaves a job alone that is listed, that started after the request, or when the list did not come', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    handlers['guided:assist'] = () => gjob({})
    // Started while the list was on its way.
    let release: (v: unknown) => void = () => undefined
    handlers['guided:get'] = () => new Promise((r) => (release = r))
    const loading = g().refresh()
    await flush()
    await g().assist('fill')
    release(got(story()))
    await loading
    expect(g().jobs.j1.status).toBe('writing')
    handlers['guided:get'] = () => got(story())
    handlers['guided:jobs'] = () => [gjob({})]
    await g().refresh()
    expect(g().jobs.j1.status).toBe('writing')
    handlers['guided:jobs'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    await g().refresh()
    expect(g().jobs.j1.status).toBe('writing')
  })
})

describe('an open form and another screen', () => {
  it('a refused stale save puts back no setting the author did not touch', async () => {
    await g().load(FOLDER)
    await g().openEntry('story-overview', 'overview')
    g().setSetup({ planning: 'full' })
    handlers['guided:get'] = () => got(story(5, { length: 'short', chapters: 5 }))
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'stale', message: 'stale' })
    await g().save()
    expect(g().form!.setup).toMatchObject({ planning: 'full', length: 'short', chapters: 5 })
    handlers['guided:saveDoc'] = () => ({ ok: true, hash: 'o2', entryId: 'story-overview', rev: 6 })
    await g().save()
    expect(saves()[1]).toMatchObject({ rev: 5, setupPatch: { planning: 'full' } })
    expect(Object.keys(saves()[1].setupPatch!)).toEqual(['planning'])
  })

  it('a reconnect moves the form to the newer settings, but never back to older ones', async () => {
    await g().load(FOLDER)
    await g().openEntry('story-overview', 'overview')
    g().setSetup({ planning: 'full' })
    handlers['guided:get'] = () => got(story(5, { length: 'short' }))
    await g().refresh()
    expect(g().form).toMatchObject({ rev: 5, setup: { planning: 'full', length: 'short' } })
    handlers['guided:get'] = () => got(story(4, { length: 'novel' }))
    await g().refresh()
    expect(g().form).toMatchObject({ rev: 5, setup: { length: 'short' } })
  })

  it('keeps size text that is still being typed when the settings move', () => {
    const form = setSizeText(openForm({ template: 'overview', target: { kind: 'entry', id: 'story-overview', template: 'overview' }, name: '', file: fileOf(OVERVIEW, 'o1'), project: { title: 'Ferry', povTense: '' }, story: story() }), 'chapters', '1x')
    expect(rebaseSetup(form, story(2, { length: 'short' }))).toMatchObject({ rev: 2, sizeText: { chapters: '1x' }, setup: { length: 'short' } })
  })

  it.each([
    [{ povTense: 'First, present' }, { title: 'New title', povTense: 'First, present' }],
    [{ title: 'My title' }, { title: 'My title', povTense: 'Other' }]
  ])('after a title or point of view conflict the untouched one follows the computer (%o)', async (mine, shown) => {
    await g().load(FOLDER)
    await g().openEntry('story-overview', 'overview')
    g().setProject(mine)
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'project', entryId: 'story-overview', diskHash: 'o1', diskText: '' })
    handlers['novel:openProject'] = () => projectState('New title', 'Other')
    await g().save()
    expect(g().form!.project).toEqual(shown)
    await g().save()
    expect(saves()[1].projectPatch).toEqual(mine)
  })

  it('Keep my changes shows the text of the computer in the fields the author did not edit', async () => {
    await g().load(FOLDER)
    await g().openEntry('mara', 'character')
    g().setValue('role', 'Captain')
    let disk = MARA.replace('Tall.', 'Tall, with a scar.')
    let n = 9
    handlers['guided:saveDoc'] = (r) => {
      const q = r as GuidedSaveDocRequest
      if (q.baseHash !== `h${n}`) return { ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: `h${n}`, diskText: disk }
      const b = formToBody(disk, 'character', q.before, q.values)
      if ('refused' in b) throw new Error(b.refused)
      disk = b.body
      return { ok: true, hash: `h${++n}`, entryId: 'mara', rev: null }
    }
    await g().save()
    g().keepMine()
    expect(g().form!.values).toMatchObject({ role: 'Captain', look: 'Tall, with a scar.' })
    await g().save()
    g().setValue('look', `${g().form!.values.look} Red hair.`)
    expect(await g().save()).toBe(true)
    expect(disk).toContain('Tall, with a scar. Red hair.')
    expect(disk).toContain('Captain')
  })

  it('Keep my changes in a new entry that exists already takes the text of its empty fields', async () => {
    await g().load(FOLDER)
    g().openNew('character', 'Mara')
    g().setValue('role', 'Captain')
    handlers['guided:saveDoc'] = () => ({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskHash: 'h9', diskText: MARA })
    await g().save()
    g().keepMine()
    expect(g().form).toMatchObject({ target: { kind: 'entry', id: 'mara' }, requestId: null, baseHash: 'h9', values: { role: 'Captain', look: 'Tall.' }, before: { role: 'Pilot', look: 'Tall.' } })
  })

  it('keeps the text of the form when the file is gone', () => {
    const form = openForm({ template: 'character', target: { kind: 'entry', id: 'mara', template: 'character' }, name: 'Mara', file: fileOf(MARA, 'h1'), project: { title: '', povTense: '' }, story: null })
    expect(rebaseOnDisk(form, '', '').values).toEqual(form.values)
  })

  it('a failed reload keeps the loaded screen; a failed first load shows the error', async () => {
    const real = handlers['guided:get']
    handlers['guided:get'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    await g().load(FOLDER)
    expect(g().error).toBe('Lost the connection to PC.')
    await g().refresh()
    expect(g().error).toBe('Lost the connection to PC.')
    handlers['guided:get'] = real
    await g().refresh()
    handlers['guided:get'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    await g().refresh()
    expect(g()).toMatchObject({ error: '', loaded: true, loading: false })
    expect(g().story).not.toBeNull()
  })
})

describe('planning jobs', () => {
  const plan = { kind: 'planChapters', folder: FOLDER, count: 3, note: 'my note' } as const

  it('a job that ended while the tab was loading stays ended', async () => {
    await g().load(FOLDER)
    handlers['guided:planJob'] = () => pjob()
    await p().start(plan)
    let release: (v: unknown) => void = () => undefined
    handlers['guided:get'] = () => new Promise((r) => (release = r))
    handlers['guided:planJobs'] = () => [pjob()]
    const loading = g().load(FOLDER)
    await flush()
    handlers['guided:get'] = () => got(story())
    p().job(pjob({ status: 'done', endedAt: 2 }))
    release(got(story()))
    await loading
    expect(p().jobs.p1.status).toBe('done')
    expect(planBusy(p())).toBe(false)
  })

  it('a job the computer no longer lists after a reconnect ends', async () => {
    await g().load(FOLDER)
    handlers['guided:planJob'] = () => pjob()
    await p().start(plan)
    await g().refresh()
    expect(p().jobs.p1).toMatchObject({ status: 'error', error: JOB_GONE_MESSAGE })
    expect(planBusy(p())).toBe(false)
  })

  it('a job keeps running when the list did not come', async () => {
    await g().load(FOLDER)
    handlers['guided:planJob'] = () => pjob()
    await p().start(plan)
    handlers['guided:planJobs'] = () => {
      throw new Error('Lost the connection to PC.')
    }
    await g().refresh()
    expect(planBusy(p())).toBe(true)
  })

  it('Retry repeats the job shown, not a request the computer refused', async () => {
    await g().load(FOLDER)
    handlers['guided:planJob'] = () => pjob({ status: 'error', error: 'x', endedAt: 2 })
    await p().start(plan)
    handlers['guided:planJob'] = () => {
      throw new Error('Busy. Try again when it has finished.')
    }
    await p().start({ kind: 'storyCheck', folder: FOLDER })
    handlers['guided:planJob'] = () => pjob({ id: 'p2' })
    await p().retry()
    expect(calls.filter((c) => c.channel === 'guided:planJob')[2].args[0]).toEqual(plan)
  })
})

describe('the act guide removed on another screen', () => {
  it('the acts being edited can be saved as a new guide, without the old ids', () => {
    const guide: GuidedActGuide = {
      split: 'author',
      list: [
        { id: 'a-1', name: 'Act I', summary: 'She leaves.', chapters: 3 },
        { id: 'a-2', name: 'Act II', summary: 'She lands.', chapters: 4 }
      ]
    }
    const built = actGuideOfDraft(newActDraft(actDraftOfGuide(guide)))
    expect(built).toEqual({ guide: { split: 'author', list: guide.list.map((a) => ({ ...a, id: '' })) } })
    expect('guide' in built && actGuideSaveRefusal(null, built.guide)).toBeNull()
  })
})
