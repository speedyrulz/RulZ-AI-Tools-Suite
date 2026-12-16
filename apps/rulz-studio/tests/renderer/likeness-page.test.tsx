import type { LikenessRecord, LikenessResult, Person, PictureScore, ScorerState } from '@shared/likeness'
import type { TestStatus } from '@shared/types'
import uiSource from '@renderer/components/ui.tsx?raw'
import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LikenessCard } from '@renderer/components/test/LikenessCard'
import { PeopleBody } from '@renderer/components/test/PeopleDialog'
import { scoreTarget } from '@renderer/components/test/LikenessRow'
import { TestList } from '@renderer/components/test/TestList'
import { TooltipProvider } from '@renderer/components/ui'
import {
  addPaths,
  answerHeaderLine,
  answerText,
  likenessBlocker,
  nameList,
  pathName,
  personProblem,
  scoreLineOptions,
  scorerView
} from '@renderer/lib/likeness'
import { startEvents } from '@renderer/stores/events'
import { chosenPerson, useLikeness } from '@renderer/stores/likeness'
import { useTests } from '@renderer/stores/tests'
import { boot, teardown, type Harness } from './helpers'

// Same trick as test-page.test.tsx: renderToString reads each store's current state.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

/** The opening tag of the Score likeness switch. */
const switchTag = (out: string): string => /<button[^>]*id="score-likeness"[^>]*>/.exec(out)?.[0] ?? ''

const ANNA: Person = { id: 'p1', name: 'Anna', photos: ['C:\\photos\\anna\\one.jpg', 'C:\\photos\\anna'], bodyPhotos: [] }
const BEN: Person = { id: 'p2', name: 'Ben', photos: ['C:\\photos\\ben'], bodyPhotos: [] }

let h: Harness
beforeEach(async () => {
  h = await boot()
  useLikeness.setState({ people: [], records: {}, scorer: null, enabled: false, personId: '', downloading: false, dialogOpen: false })
})
afterEach(teardown)

function setScorer(scorer: ScorerState): void {
  useLikeness.setState({ scorer })
}

describe('the Likeness card', () => {
  it('says what it does and offers the switch, the person and Manage people', () => {
    setScorer({ state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 })
    const out = html(LikenessCard)
    expect(out).toContain('Each picture gets a face and body score against someone&#x27;s photos.')
    expect(out).toContain('RulZ AI Trainer does the scoring on the processor, so your graphics cards stay free.')
    for (const text of ['Score likeness', 'Compare with', 'Choose a person', 'Manage people']) expect(out).toContain(text)
    expect(out).not.toContain('Download (')
    expect(out).not.toContain('not downloaded')
  })

  it('is unavailable with the reason, and the switch cannot be turned on', () => {
    setScorer({ state: 'unavailable', reason: 'RulZ AI Trainer 4.117.0 or newer is needed' })
    const out = html(LikenessCard)
    expect(out).toContain('RulZ AI Trainer 4.117.0 or newer is needed.')
    expect(switchTag(out)).toContain('disabled=""')
    expect(out).toContain('aria-label="Score likeness"')
    expect(out).not.toContain('Download (')
  })

  it('shows what is missing and the size when models are needed, with a Download button', () => {
    setScorer({ state: 'needs-models', trainerVersion: '4.117.0', secondFace: false, missingMB: 412.4 })
    const out = html(LikenessCard)
    expect(out).toContain('The scoring models are not downloaded yet.')
    expect(out).toContain('Download (412 MB)')
    expect(switchTag(out)).toContain('disabled=""')
  })

  it('works with one face scorer, and offers the second one to download', () => {
    setScorer({ state: 'ready', trainerVersion: '4.117.0', secondFace: false, missingMB: 96 })
    const out = html(LikenessCard)
    expect(out).toContain('The second face scorer is not downloaded')
    expect(out).toContain('Scoring still works with one.')
    expect(out).toContain('Download (96 MB)')
    expect(switchTag(out)).not.toContain('disabled=""')
  })

  it('lists the people in the select', () => {
    setScorer({ state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 })
    useLikeness.setState({ people: [ANNA, BEN], enabled: true, personId: 'p2' })
    const out = html(LikenessCard)
    expect(out).toContain('>Anna<')
    expect(out).toContain('>Ben<')
    expect(out).toMatch(/<option value="p2" selected/)
  })

  it('downloads nothing until Download is pressed', async () => {
    useLikeness.setState({ scorer: { state: 'needs-models', trainerVersion: '4.117.0', secondFace: false, missingMB: 100 } })
    await useLikeness.getState().refreshScorer()
    html(LikenessCard)
    expect(h.fake.fake.state.calls).not.toContain('likeness.downloadModels')
    await useLikeness.getState().downloadModels()
    expect(h.fake.fake.state.calls).toContain('likeness.downloadModels')
    expect(useLikeness.getState().scorer).toMatchObject({ state: 'ready' })
    expect(useLikeness.getState().downloading).toBe(false)
  })
})

describe('what the card makes of the scorer', () => {
  it('has a view per state', () => {
    expect(scorerView(null).canScore).toBe(false)
    expect(scorerView({ state: 'unavailable', reason: 'No Trainer found.' })).toMatchObject({ canScore: false, note: 'No Trainer found.', download: null })
    expect(scorerView({ state: 'needs-models', trainerVersion: '4.117.0', secondFace: true, missingMB: 0.2 })).toMatchObject({ canScore: false, download: 'Download (1 MB)' })
    expect(scorerView({ state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 })).toMatchObject({ canScore: true, note: null, download: null })
  })

  it('blocks Run only with the switch on and nobody chosen', () => {
    expect(likenessBlocker({ on: false, person: null })).toBeNull()
    expect(likenessBlocker({ on: true, person: ANNA })).toBeNull()
    expect(likenessBlocker({ on: true, person: null })).toBe('Choose who to compare with, or switch off Score likeness.')
  })

  it('scores a test against the chosen person only when scoring is on and ready', () => {
    const ready: ScorerState = { state: 'ready', trainerVersion: '4.117.0', secondFace: true, missingMB: 0 }
    const s = { enabled: true, personId: 'p1', people: [ANNA, BEN], scorer: ready }
    expect(chosenPerson(s)).toBe(ANNA)
    expect(chosenPerson({ ...s, enabled: false })).toBeNull()
    expect(chosenPerson({ ...s, scorer: { state: 'unavailable', reason: 'x' } })).toBeNull()
    expect(chosenPerson({ ...s, personId: 'gone' })).toBeNull()
  })

  it('asks which person only when there is more than one', () => {
    expect(scoreTarget([])).toBe('none')
    expect(scoreTarget([ANNA])).toBe('one')
    expect(scoreTarget([ANNA, BEN])).toBe('pick')
  })
})

describe('the People window', () => {
  it('shows the list, the form, the two add buttons and the help', () => {
    useLikeness.setState({ people: [ANNA] })
    const out = html(PeopleBody)
    for (const text of ['New person', 'Anna', 'Add pictures', 'Add a folder', 'Add body pictures', 'Add a body folder', 'Save as a new person']) expect(out).toContain(text)
    expect(out).toContain('8 to 20 clear photos work best')
    expect(out).toContain('head to at least mid-thigh')
    expect(out).toContain('more than 24 photos')
    expect(out).toContain('only their paths are remembered')
    expect(out).not.toContain('<img')
  })

  it('checks a person before saving', () => {
    expect(personProblem('', ['a'], [])).toMatch(/name/)
    expect(personProblem('x'.repeat(61), ['a'], [])).toMatch(/60/)
    expect(personProblem('Anna', [], [])).toMatch(/at least one/)
    expect(personProblem('Anna', Array.from({ length: 101 }, (_x, i) => `p${i}`), [])).toMatch(/100/)
    expect(personProblem(' Anna ', ['a'], [])).toBeNull()
  })

  it('shows file names, keeps the path for the title, and adds a path once', () => {
    expect(pathName('C:\\photos\\anna\\one.jpg')).toBe('one.jpg')
    expect(pathName('C:\\photos\\anna\\')).toBe('anna')
    expect(addPaths(['a', 'b'], ['b', 'c'])).toEqual(['a', 'b', 'c'])
  })

  it('adds, edits, removes and remembers who was chosen', async () => {
    const l = useLikeness.getState()
    expect(await l.savePerson({ name: 'Anna', photos: ['C:\\a'], bodyPhotos: [] })).toBe(true)
    // the first person added is the one chosen
    expect(useLikeness.getState().people).toHaveLength(1)
    const id = useLikeness.getState().people[0].id
    expect(useLikeness.getState().personId).toBe(id)
    await useLikeness.getState().savePerson({ id, name: 'Anna K', photos: ['C:\\a', 'C:\\b'], bodyPhotos: [] })
    expect(useLikeness.getState().people[0]).toMatchObject({ name: 'Anna K', photos: ['C:\\a', 'C:\\b'] })
    await useLikeness.getState().removePerson(id)
    expect(useLikeness.getState().people).toHaveLength(0)
    expect(useLikeness.getState().personId).toBe('')
  })

  it('takes the paths a pick returns, and none when it was cancelled', async () => {
    h.fake.fake.state.likeness.nextPick = ['C:\\x\\1.png', 'C:\\x\\2.png']
    expect(await useLikeness.getState().pick('files')).toEqual(['C:\\x\\1.png', 'C:\\x\\2.png'])
    h.fake.fake.state.likeness.nextPick = []
    expect(await useLikeness.getState().pick('folder')).toEqual([])
  })

  it('switching on takes the first person when nobody is chosen', () => {
    useLikeness.setState({ people: [ANNA, BEN], personId: '' })
    useLikeness.getState().setEnabled(true)
    expect(useLikeness.getState()).toMatchObject({ enabled: true, personId: 'p1' })
  })
})

// ---------------------------------------------------------------------------------------------
// The test list row
// ---------------------------------------------------------------------------------------------
/** A finished test of two columns and four rows (seeds). */
async function finishedTest(opts: { cols?: number[] } = {}): Promise<TestStatus> {
  useTests.getState().takeFromCreate()
  const s = useTests.getState()
  await s.run({ name: 'Likeness test', base: s.base!, x: { kind: 'steps', values: opts.cols ?? [4, 8] }, seeds: [1, 2, 3, 4], gpu: 'both' })
  while (h.fake.fake.advanceTests()) await Promise.resolve()
  return structuredClone(h.fake.fake.state.tests[0])
}

function show(status: TestStatus): void {
  // the grid is not what these tests are about: its drawing is held back by a renderer that never finishes
  useTests.setState({ tests: [{ ...status, needsGrid: false }] })
}

function result(status: TestStatus, overall: number[], extra: Partial<LikenessResult> = {}): LikenessResult {
  const run = status.run
  const cells: PictureScore[] = run.cells.map((c) => ({ face: overall[c.col], secondFace: null, body: null, overall: overall[c.col], overallSecond: null }))
  return {
    at: 111,
    trainerVersion: '4.117.0',
    secondFace: false,
    cells,
    columns: run.cols.map((_c, i) => ({
      face: overall[i],
      secondFace: null,
      body: null,
      overall: overall[i],
      overallSecond: null,
      pictures: 4,
      withFace: 4,
      min: overall[i] - 2,
      max: overall[i] + 2,
      baseline: false
    })),
    zeroPoint: 'default',
    references: { faceUsed: 8, faceFound: 12, bodyUsed: 0, bodyFound: 0 },
    scale: { face: [0, 100], secondFace: null, body: null },
    signature: 'sig',
    notes: [],
    ...extra
  }
}

function setRecord(status: TestStatus, rec: Partial<LikenessRecord>): void {
  useLikeness.setState({ records: { [status.run.id]: { testId: status.run.id, person: ANNA, phase: 'done', ...rec } } })
}

describe('a test row and the likeness scores', () => {
  it('offers Score this test on a finished test without a score, and not on a running one', async () => {
    const status = await finishedTest()
    show(status)
    expect(html(TestList)).toContain('Score this test')
    show({ ...status, cells: status.cells.map(() => ({ state: 'running' as const })) })
    expect(html(TestList)).not.toContain('Score this test')
  })

  it('shows the step and progress while it scores, with Stop scoring', async () => {
    const status = await finishedTest()
    show(status)
    setRecord(status, { phase: 'scoring', step: 'Scoring picture 3 of 8', progress: 0.4 })
    const out = html(TestList)
    for (const text of ['Scoring', 'Stop scoring', 'Scoring picture 3 of 8 40%']) expect(out).toContain(text)
    expect(out).toContain('aria-live="polite"')
    expect(out).not.toContain('Score this test')
  })

  it('shows waiting and queued as badges', async () => {
    const status = await finishedTest()
    show(status)
    setRecord(status, { phase: 'waiting' })
    expect(html(TestList)).toContain('Waiting to score')
    setRecord(status, { phase: 'queued' })
    expect(html(TestList)).toContain('Queued for scoring')
  })

  it('shows the error and Score again when it failed', async () => {
    const status = await finishedTest()
    show(status)
    setRecord(status, { phase: 'failed', error: 'The Trainer stopped: out of memory' })
    const out = html(TestList)
    expect(out).toContain('The Trainer stopped: out of memory')
    expect(out).toContain('Score again')
  })

  it('shows the answer, the table, and the small text when done', async () => {
    const status = await finishedTest()
    show(status)
    setRecord(status, { phase: 'done', result: result(status, [60, 66.2]) })
    const out = html(TestList)
    expect(out).toContain('Best: 8 steps, by 6.2 points')
    for (const text of ['Overall', 'Face', 'Body', 'Faces', 'Range', '60.0', '66.2', '4/4', '58.0 to 62.0']) expect(out).toContain(text)
    expect(out).not.toContain('Second face')
    expect(out).toContain('Compared with Anna: 8 of 12 face photos.')
    expect(out).toContain("0 is the Trainer&#x27;s usual stranger")
    expect(out).toContain('A high score can also come from an overcooked LoRA. Your own eye decides.')
    expect(out).toContain('overflow-x-auto')
    expect(out).toContain('tabular-nums')
    expect(out).not.toContain('Weak result')
    expect(out).not.toContain('Score this test')
  })

  it('marks a column without the LoRA, names the zero point, and shows the second face row', async () => {
    const status = await finishedTest()
    show(status)
    const r = result(status, [60, 66.2], { zeroPoint: 'baseline', secondFace: true })
    r.columns[0].baseline = true
    r.columns[0].secondFace = 55
    setRecord(status, { phase: 'done', result: r })
    const out = html(TestList)
    expect(out).toContain('without the LoRA')
    expect(out).toContain("0 is this test&#x27;s own pictures without the LoRA")
    expect(out).toContain('Second face')
    expect(out).toContain('55.0')
  })

  it('writes - for a score that could not be measured', async () => {
    const status = await finishedTest()
    show(status)
    const r = result(status, [60, 66.2])
    r.columns[1].body = null
    r.columns[1].min = null
    r.columns[1].max = null
    setRecord(status, { phase: 'done', result: r })
    expect(html(TestList)).toMatch(/<td[^>]*>-<\/td>/)
  })

  it('says it is a weak result when too few pictures were compared', async () => {
    const status = await finishedTest()
    show(status)
    // two cells only: one pair
    const short = { ...status, run: { ...status.run, cells: status.run.cells.slice(0, 2), rows: status.run.rows.slice(0, 1) }, cells: status.cells.slice(0, 2) }
    const r = result(short, [50, 70])
    r.cells = r.cells.slice(0, 2)
    useTests.setState({ tests: [{ ...short, needsGrid: false }] })
    setRecord(short, { phase: 'done', result: r })
    const out = html(TestList)
    expect(out).toContain('Best: 8 steps')
    expect(out).toContain('Weak result: too few pictures to rely on.')
  })

  it('warns when the second face scorer prefers another column', async () => {
    const status = await finishedTest()
    show(status)
    const r = result(status, [60, 70], { secondFace: true })
    r.cells = r.cells.map((c, i) => ({ ...c!, overallSecond: status.run.cells[i].col === 0 ? 80 : 60 }))
    r.columns[0].overallSecond = 80
    r.columns[1].overallSecond = 60
    setRecord(status, { phase: 'done', result: r })
    const out = html(TestList)
    expect(out).toContain('The second face scorer prefers 4 steps.')
    expect(out).toContain('The LoRA may only please the first one: look at the pictures yourself.')
  })

  it('offers to draw the grid with the scores only when the grid shows other scores', async () => {
    const status = await finishedTest()
    const withGrid = { ...status, run: { ...status.run, gridItemId: `${status.run.id}-1` } }
    show(withGrid)
    setRecord(withGrid, { phase: 'done', result: result(withGrid, [60, 70]) })
    const stale = html(TestList)
    expect(stale).toContain('Draw the grid with the scores')
    expect(stale).toContain('The old grid picture goes to the Recycle Bin.')
    setRecord(withGrid, { phase: 'done', result: result(withGrid, [60, 70]), gridScoresAt: 111 })
    expect(html(TestList)).not.toContain('Draw the grid with the scores')
    show(status)
    setRecord(status, { phase: 'done', result: result(status, [60, 70]) })
    expect(html(TestList)).not.toContain('Draw the grid with the scores')
  })

  it('asks the main process to draw the grid again, and to score and stop', async () => {
    const status = await finishedTest()
    await useLikeness.getState().redrawGrid(status.run.id)
    await useLikeness.getState().score(status.run.id, 'p1')
    await useLikeness.getState().cancel(status.run.id)
    expect(h.fake.fake.state.calls).toEqual(expect.arrayContaining([`likeness.redrawGrid:${status.run.id}`, `likeness.score:${status.run.id}`, `likeness.cancel:${status.run.id}`]))
    expect(h.fake.fake.state.likeness.scoredWith).toEqual([{ testId: status.run.id, personId: 'p1' }])
  })
})

describe('the answer in words', () => {
  it('lists at most three names, then how many more', () => {
    expect(nameList(['a'])).toBe('a')
    expect(nameList(['a', 'b'])).toBe('a and b')
    expect(nameList(['a', 'b', 'c'])).toBe('a, b and c')
    expect(nameList(['a', 'b', 'c', 'd', 'e'])).toBe('a, b, c and 2 more')
  })

  it('says too close to call, only one column, and no picture', async () => {
    const status = await finishedTest({ cols: [4, 8, 12] })
    expect(answerText(status.run, result(status, [60, 61, 62])).line).toBe('Too close to call: 12 steps, 8 steps and 4 steps')
    expect(answerText(status.run, result(status, [60, 61, 62])).why).toBeNull()
    const one = result(status, [60, 0, 0])
    one.columns[1].overall = null
    one.columns[2].overall = null
    expect(answerText(status.run, one).line).toBe('Only one column could be scored')
    const none = result(status, [0, 0, 0])
    none.columns.forEach((c) => (c.overall = null))
    expect(answerText(status.run, none).line).toBe('No picture could be scored')
  })

  it('puts the weak note after the answer on the grid header line', async () => {
    const status = await finishedTest()
    const short = { ...status.run, cells: status.run.cells.slice(0, 2), rows: ['x'] }
    const r = result({ ...status, run: short }, [50, 70])
    r.cells = r.cells.slice(0, 2)
    expect(answerHeaderLine(short, r)).toBe('Best: 8 steps, by 20.0 points. Weak result: too few pictures to rely on.')
  })
})

describe('the text under a picture on the grid', () => {
  const base: PictureScore = { face: 81.2, secondFace: 76.4, body: 72.1, overall: 78.43, overallSecond: 76 }
  it('is short enough to be cut down step by step', () => {
    expect(scoreLineOptions(base, true)).toEqual(['78.4  face 81 / 76  body 72', '78.4  face 81 / 76', '78.4  face 81', '78.4'])
    expect(scoreLineOptions(base, false)[0]).toBe('78.4  face 81  body 72')
  })
  it('says no face instead of a number', () => {
    const none: PictureScore = { face: null, secondFace: null, body: 70, overall: null, overallSecond: null, faceNote: 'no face' }
    expect(scoreLineOptions(none, false)).toEqual(['no face  body 70', 'no face'])
    expect(scoreLineOptions(null, false)).toEqual([])
  })
})

describe('events and loading', () => {
  it('loads people, records and the scorer, and follows on.likeness', async () => {
    h.fake.fake.state.likeness.people = [ANNA]
    h.fake.fake.state.likeness.records = [{ testId: 't9', person: ANNA, phase: 'queued' }]
    await useLikeness.getState().load()
    expect(useLikeness.getState().people).toEqual([ANNA])
    expect(useLikeness.getState().records.t9.phase).toBe('queued')
    expect(useLikeness.getState().scorer).toMatchObject({ state: 'ready' })
    const stop = startEvents()
    h.fake.fake.state.likeness.records = [{ testId: 't9', person: ANNA, phase: 'scoring', progress: 0.5 }]
    h.fake.fake.emitLikeness()
    expect(useLikeness.getState().records.t9).toMatchObject({ phase: 'scoring', progress: 0.5 })
    stop()
  })

  it('keeps the records an event brought when the older list arrives later', async () => {
    h.fake.fake.state.likeness.records = [{ testId: 'old', person: ANNA, phase: 'queued' }]
    const realList = h.fake.likeness.list
    let release: () => void = () => undefined
    h.fake.likeness.list = async () => {
      const snapshot = await realList()
      await new Promise<void>((r) => (release = r))
      return snapshot
    }
    const loading = useLikeness.getState().load()
    await vi.waitFor(() => expect(typeof release).toBe('function'))
    useLikeness.getState().setRecords([{ testId: 'new', person: ANNA, phase: 'scoring' }])
    release()
    await loading
    expect(Object.keys(useLikeness.getState().records)).toEqual(['new'])
  })

  it('applies the people and the records without waiting for the slow scorer check', async () => {
    h.fake.fake.state.likeness.people = [ANNA]
    h.fake.fake.state.likeness.records = [{ testId: 't1', person: ANNA, phase: 'queued' }]
    let release: () => void = () => undefined
    h.fake.likeness.state = () => new Promise((r) => (release = () => r({ state: 'unavailable', reason: 'slow' })))
    const loading = useLikeness.getState().load()
    await vi.waitFor(() => expect(useLikeness.getState().people).toEqual([ANNA]))
    expect(useLikeness.getState().records.t1.phase).toBe('queued')
    expect(useLikeness.getState().scorer).toBeNull()
    release()
    await loading
    expect(useLikeness.getState().scorer).toMatchObject({ state: 'unavailable' })
  })

  it('names the People window once for a screen reader', () => {
    const src = uiSource
    expect(src).not.toContain('DialogPrimitive.Description')
    expect(src).toContain('aria-describedby={undefined}')
  })

  it('forgets a chosen person who is not in the list any more', async () => {
    useLikeness.setState({ personId: 'gone' })
    await useLikeness.getState().load()
    expect(useLikeness.getState().personId).toBe('')
  })
})
