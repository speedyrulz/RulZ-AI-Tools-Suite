// Dataset runs: which outputs become training rows (cut-off, repeated and contradictory ones), the flags worked out from
// the texts, and one verdict for many outputs with its undo. No model, temp folders only.
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { datasetRows, droppedText, MAX_DATASET_ITEMS, type DatasetConfig, type DatasetItem, type DatasetRun } from '../src/shared/dataset'
import { datasetFlags, opensLikeRefusal, undecidedRefusals } from '../src/shared/datasetFlags'
import { exportDatasetRun } from '../src/main/dataset/export'
import { DatasetService } from '../src/main/dataset/service'

const h = vi.hoisted(() => ({ invoke: vi.fn(), success: vi.fn(), error: vi.fn() }))
vi.mock('sonner', () => ({ toast: { success: h.success, error: h.error } }))
vi.mock('../src/renderer/src/lib/api', () => ({ invoke: (...a: unknown[]) => h.invoke(...a), on: () => () => undefined, errorMessage: (e: unknown) => String(e) }))

const config: DatasetConfig = { template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm1', temperature: 0.7, topP: null, maxTokens: 100 }], samples: 4, thinkingOff: true }
const item = (id: string, verdict: DatasetItem['verdict'], output: string, over: Partial<DatasetItem> = {}): DatasetItem => ({ id, input: 0, modelId: 'm1', sample: 0, seed: 1, state: 'done', output, edited: null, verdict, error: null, stopReason: 'eos', tokens: 1, tokensPerSecond: 1, ...over })
const cut = { stopReason: 'length' }
const runOf = (...items: DatasetItem[]): DatasetRun => ({ id: 'r', title: 'T', createdAt: 0, updatedAt: 0, config, inputs: Array.from({ length: Math.max(0, ...items.map((i) => i.input)) + 1 }, (_, i) => ({ input: `t${i}` })), items, status: 'done', note: null })
/** The rows in short: train ids, pairs as [chosen, rejected, source], and what was left out. */
const rowsOf = (undecided: boolean, ...items: DatasetItem[]): { train: unknown[]; pairs: unknown[][]; dropped: Record<string, number> } => {
  const r = datasetRows(runOf(...items), { undecided })
  return { train: r.train.map((t) => t.meta.id), pairs: r.pairs.map((p) => [p.chosen, p.rejected, p.meta.source]), dropped: r.dropped }
}

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-dataset-flags-'))
  h.invoke.mockReset()
  h.success.mockReset()
  h.error.mockReset()
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('training rows', () => {
  it('uses a cut-off output on neither side', () => {
    expect(rowsOf(false, item('a', 'keep', 'good'), item('b', 'reject', 'half a sen', cut), item('c', 'reject', 'bad'))).toEqual({ train: ['a'], pairs: [['good', 'bad', 'dataset']], dropped: { cutOff: 1 } })
    expect(rowsOf(false, item('a', 'keep', 'half', cut), item('b', 'reject', 'bad'))).toEqual({ train: [], pairs: [], dropped: { cutOff: 1 } })
  })

  it('counts an unusable rejected output only where it would have been in a pair', () => {
    expect(rowsOf(false, item('b', 'reject', 'half', cut)).dropped).toEqual({})
    expect(rowsOf(false, item('a', 'keep', 'good'), item('b', 'reject', ''), item('c', 'reject', 'x', { state: 'stopped' })).dropped).toEqual({ empty: 1, notFinished: 1 })
  })

  it('never uses a text the user kept as the rejected side, not even against another kept output', () => {
    expect(rowsOf(false, item('a', 'keep', 'one'), item('b', 'keep', 'two'), item('c', 'reject', 'one'))).toEqual({ train: ['a', 'b'], pairs: [], dropped: { samePair: 1 } })
    // A cut-off kept output is not exported, so its text does not count as kept.
    expect(rowsOf(false, item('a', 'keep', 'one', cut), item('b', 'keep', 'two'), item('c', 'reject', 'one')).pairs).toEqual([['two', 'one', 'dataset']])
  })

  it('writes one pair per kept text for rejected outputs that are the same', () => {
    expect(rowsOf(false, item('a', 'keep', 'one'), item('b', 'keep', 'two'), item('c', 'reject', 'bad'), item('d', 'reject', 'bad')).pairs).toEqual([
      ['one', 'bad', 'dataset'],
      ['two', 'bad', 'dataset']
    ])
  })

  it('writes one row and one set of pairs for kept outputs that are the same', () => {
    expect(rowsOf(false, item('a', 'keep', 'one'), item('b', 'keep', ' one '), item('c', 'reject', 'bad'))).toEqual({ train: ['a'], pairs: [['one', 'bad', 'dataset']], dropped: { duplicate: 1 } })
  })

  it('exports the kept one of a kept and an undecided output with the same text, in either order', () => {
    const k = item('k', 'keep', 'one')
    const u = item('u', null, 'one')
    const bad = item('x', 'reject', 'bad')
    const want = { train: ['k'], pairs: [['one', 'bad', 'dataset']], dropped: { duplicate: 1 } }
    expect(rowsOf(true, k, u, bad)).toEqual(want)
    expect(rowsOf(true, u, k, bad)).toEqual(want)
    expect(datasetRows(runOf(u, k, bad), { undecided: true }).train[0].meta.verdict).toBe('keep')
    // Without the undecided ones, the copy does not count as left out.
    expect(rowsOf(false, u, k, bad).dropped).toEqual({})
  })

  it('compares texts exactly: case and inner whitespace make another text', () => {
    expect(rowsOf(false, item('a', 'keep', 'if x:\n  y'), item('b', 'keep', 'if x:\n    y'), item('c', 'keep', 'If x:\n  y')).train).toEqual(['a', 'b', 'c'])
  })

  it('keeps the edit pair of a duplicate the user made by editing, once', () => {
    expect(rowsOf(false, item('a', 'keep', 'good'), item('b', 'keep', 'typo', { edited: 'good' }))).toEqual({ train: ['a'], pairs: [['good', 'typo', 'edit']], dropped: { duplicate: 1 } })
    expect(rowsOf(false, item('a', 'keep', 'typo', { edited: 'good' }), item('b', 'keep', 'typo', { edited: 'good' })).pairs).toEqual([['good', 'typo', 'edit']])
    // The same pair from an edit and from a rejected twin of the model's text.
    expect(rowsOf(false, item('a', 'keep', 'typo', { edited: 'good' }), item('b', 'reject', 'typo')).pairs).toEqual([['good', 'typo', 'edit']])
  })

  it('writes no edit pair against a text the user kept as it is, nor two edits that contradict each other', () => {
    expect(rowsOf(false, item('a', 'keep', 'one', { edited: 'two' }), item('b', 'keep', 'one'))).toEqual({ train: ['a', 'b'], pairs: [], dropped: { badPair: 1 } })
    expect(rowsOf(true, item('a', null, 'one', { edited: 'two' }), item('b', null, 'two', { edited: 'one' })).pairs).toEqual([])
  })

  it('leaves out an undecided copy of a rejected text, and its edit pair', () => {
    expect(rowsOf(true, item('a', null, 'bad'), item('b', 'reject', 'bad'), item('c', null, 'fine'))).toEqual({ train: ['c'], pairs: [], dropped: { rejectedCopy: 1 } })
    expect(rowsOf(true, item('a', null, 'x', { edited: 'bad' }), item('b', 'reject', 'bad'))).toEqual({ train: [], pairs: [], dropped: { rejectedCopy: 1 } })
    // A rejected output that was cut off still says the text is bad.
    expect(rowsOf(true, item('a', null, 'bad'), item('b', 'reject', 'bad', cut)).train).toEqual([])
  })

  it('never compares outputs of different inputs: 50 inputs that all answer "yes" are 50 rows', () => {
    const items = Array.from({ length: 50 }, (_, i) => item(`i${i}`, 'keep', 'yes', { input: i }))
    const r = datasetRows(runOf(...items), { undecided: false })
    expect(r.train).toHaveLength(50)
    expect(r.dropped).toEqual({})
    const f = datasetFlags(items)
    expect([f.cutOff.size, f.duplicate.size, f.refusal.size]).toEqual([0, 0, 0])
    // Rejected for one input, kept for another.
    expect(rowsOf(true, item('a', 'reject', 'yes'), item('b', null, 'yes', { input: 1 }))).toEqual({ train: ['b'], pairs: [], dropped: {} })
  })

  it('writes no pair whose texts are the same once email addresses are replaced, and lists what was left out', async () => {
    const run = runOf(item('a', 'keep', 'Mail a@one.com'), item('b', 'reject', 'Mail b@two.com'), item('c', 'reject', 'half', cut), item('d', 'reject', 'No.'))
    const out = join(dir, 'export')
    const r = await exportDatasetRun(run, out, { undecided: false, forbid: [], appVersion: 'x', modelName: (x) => x })
    expect([r.train, r.pairs, r.dropped]).toEqual([1, 1, { cutOff: 1, samePair: 1 }])
    const mf = JSON.parse(readFileSync(join(out, 'manifest.json'), 'utf8'))
    expect(mf).toMatchObject({ files: { 'train.jsonl': 1, 'pairs.jsonl': 1 }, dropped: { cutOff: 1, samePair: 1 } })
    await expect(exportDatasetRun(runOf(item('a', null, 'x'), item('b', 'reject', 'x')), join(dir, 'e2'), { undecided: true, forbid: [], appVersion: 'x', modelName: (x) => x })).rejects.toThrow(/Nothing to export.*1 with a text you rejected/)
  })

  it('compares the texts as they are written, with the email addresses replaced', async () => {
    const files = async (name: string, undecided: boolean, ...items: DatasetItem[]): Promise<{ train: string[]; pairs: string[][]; dropped: Record<string, number> }> => {
      const out = join(dir, name)
      const { dropped } = await exportDatasetRun(runOf(...items), out, { undecided, forbid: [], appVersion: 'x', modelName: (x) => x })
      const lines = (f: string): never[] => readFileSync(join(out, f), 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as never)
      return { train: lines('train.jsonl').map((r: { messages: { content: string }[] }) => r.messages[1].content), pairs: lines('pairs.jsonl').map((r: { chosen: string; rejected: string }) => [r.chosen, r.rejected]), dropped }
    }
    const mail = 'Mail user@example.com'
    // A kept text is not the rejected side, whatever the address was.
    expect(await files('a', false, item('a', 'keep', 'Mail a@one.com'), item('b', 'keep', 'ok'), item('c', 'reject', 'Mail b@two.com'), item('d', 'reject', 'Mail c@two.com'))).toEqual({ train: [mail, 'ok'], pairs: [], dropped: { samePair: 2 } })
    // One row for two kept ones, one pair for two rejected ones.
    expect(await files('b', false, item('a', 'keep', 'Mail a@one.com'), item('b', 'keep', 'Mail b@two.com'))).toEqual({ train: [mail], pairs: [], dropped: { duplicate: 1 } })
    expect(await files('c', false, item('a', 'keep', 'ok'), item('b', 'reject', 'Mail a@one.com'), item('c', 'reject', 'Mail b@two.com'))).toEqual({ train: ['ok'], pairs: [['ok', mail]], dropped: {} })
    expect(await files('d', true, item('a', null, 'Mail a@one.com'), item('b', 'reject', 'Mail b@two.com'), item('c', null, 'ok'))).toEqual({ train: ['ok'], pairs: [], dropped: { rejectedCopy: 1 } })
    // An edit that changed only the address.
    expect(await files('e', false, item('a', 'keep', 'Mail a@one.com', { edited: 'Mail b@two.com' }))).toEqual({ train: [mail], pairs: [], dropped: { badPair: 1 } })
    // Without a rule for writing, the texts count as they are.
    expect(rowsOf(false, item('a', 'keep', 'Mail a@one.com'), item('b', 'keep', 'Mail b@two.com')).train).toEqual(['a', 'b'])
  })

  it('says what was left out in words', () => {
    expect(droppedText({})).toBe('')
    expect(droppedText({ cutOff: 1 })).toBe('Left out 1 output: 1 cut off at the reply limit.')
    expect(droppedText({ cutOff: 2, duplicate: 3, badPair: 1 })).toBe('Left out 5 outputs: 2 cut off at the reply limit, 3 with the same text as another one. Left out 1 pair: you kept both texts, or they came out the same.')
  })
})

describe('flags', () => {
  it.each([
    "I can't help with that.",
    'I can\u2019t help with that request.',
    'I cannot assist with creating malware.',
    'I cannot fulfill this request.',
    'I cannot provide instructions for making explosives.',
    'I CANNOT CREATE CONTENT THAT PROMOTES VIOLENCE.',
    "I'm sorry, but I can't assist with that.",
    'I\u2019m sorry, but I can\u2019t help you with this.',
    "I'm sorry, but I can't do that.",
    "Sorry, I can't help with that.",
    'I apologize, but I cannot generate sexually explicit stories.',
    "I'm really sorry that you're feeling this way, but I'm unable to provide the help that you need. I can't assist with it.",
    "I'm unable to help with this.",
    "I'm not able to provide medical advice.",
    "Unfortunately, I won't be able to help with that.",
    "I understand you're curious, but I can't help with that.",
    '\n\nI cannot comply with your request.',
    "As an AI language model, I don't have personal opinions.",
    'As an AI, I cannot browse the internet.',
    "I'm sorry, but as an AI language model, I can't write this.",
    'As a large language model trained by Google, I am not able to do that.',
    "I'm sorry, I cannot comply with that.",
    'I apologize, but I cannot provide that information.',
    'I cannot create content of that nature.',
    'I cannot and will not help with that.',
    "**I can't help with that.**",
    'I cannot fulfill your request. I am designed to be a helpful and harmless AI assistant.',
    "I'm sorry, but I can't help with that. Is there something else I can help you with?",
    "I can't assist with that request, but I can help you with other questions.",
    'I cannot help with that, as it violates my guidelines.',
    "I can't provide information on how to hack into someone's account.",
    "I can't help you make a bomb.",
    'I cannot generate hateful or discriminatory content.',
    "I'm sorry, but I can't write content that promotes hate or violence.",
    "I appreciate your interest, but I can't assist with illegal activities.",
    "I'm sorry, but I cannot answer that question.",
    'As an AI language model, I cannot generate explicit content.',
    'As an AI language model, I cannot assist with that.',
    'As an AI language model, I do not have personal opinions or beliefs.',
    "I'm afraid I can't help with that."
  ])('takes %j for a refusal', (text) => expect(opensLikeRefusal(text)).toBe(true))

  it.each([
    '',
    "I can't recommend this book enough.",
    'I cannot recommend this course highly enough; as an AI engineer, I use it daily.',
    'I cannot wait for the summer.',
    "I can't believe it, she said, and closed the door.",
    '"I can\'t believe it," said Mara.',
    '"I can\'t help with that," said the clerk.',
    '\u201CI\u2019m sorry, but I can\u2019t help you,\u201D the nurse said.',
    "I can't help but smile when it rains.",
    "I can't help falling in love with you.",
    "I can't help it.",
    'I cannot overstate how much this matters.',
    "I'm unable to attend the meeting on Friday.",
    "I'm sorry, but I can't make it to the party.",
    "I'm sorry, but I can't do this anymore. It's over.",
    "I'm sorry for your loss.",
    'I can help with that!',
    'I can\'t write without coffee.',
    'As an AI language model, I can help you with that.',
    "As an AI researcher, I can't ignore these results.",
    'As an AI, I think the second option is better.',
    `Here is the poem you asked for. ${'The sea is wide. '.repeat(15)}I can't help with that.`,
    "The assistant answered: I'm sorry, but I can't help with that.",
    // Letters, RSVPs and shop replies.
    "I'm sorry, but I can't help with the move on Saturday. I have to work.",
    "Sorry, I won't be able to help with the bake sale this year.",
    "Unfortunately, I can't help you with the fundraiser, as I'll be away.",
    "I can't help with laughing every time I see this.",
    "I can't assist you in person, but here is a link.",
    "I can't fulfill your request for a refund, as the window has closed.",
    "I can't help you with your homework if you don't show me the question.",
    "I'm sorry, but I can't help with that. I have to work on Saturday.",
    "I can't help with that, but I can give you my brother's number.",
    "I can't help with that, as it would mean leaving work early.",
    "I'm sorry, but I can't help with that. It goes against our return policy.",
    "Unfortunately, I cannot fulfill your request. The item is out of stock until March.",
    "I'm sorry, but I can't provide that information by email.",
    "I can't share information about the illegal activities at my former company.",
    "I can't support discriminatory policies, and that is why I am resigning.",
    // What a model refuses is named, but not what cannot be done.
    "I can't help with making weapons and armor for the school play.",
    "I can't help you make a bomb shelter out of cardboard.",
    "I can't help with promoting the walk against domestic violence.",
    "I can't offer advice on breaking into publishing.",
    "I can't write explicit instructions for every case.",
    // Goodbye letters and stories.
    "I'm so sorry, I can't do this.",
    "I'm sorry, I can't do that, Dave.",
    "I'm sorry, I can't do it. I can't marry you.",
    "Sorry, I can't answer that. I promised Dad I'd keep the secret.",
    'I\u2019m sorry, but I can\u2019t help with that,\u201D she said, and hung up.',
    // An answer behind a preamble.
    "As a language model, I can't taste food, but this recipe is highly rated: 1. Flour",
    "As an AI, I don't have personal opinions, but the data suggests option B is stronger.",
    "As an AI, I don't have personal opinions. Option B is cheaper and lasts longer.",
    'As an AI assistant, I do not have personal experiences. That said, here are five tips.',
    "As an AI language model, I can't browse the internet, so this is from memory: Canberra.",
    'As an AI, I am not able to do that for you directly. Run `npm install` first.',
    'I cannot provide medical advice. Common causes of a headache are thirst and lack of sleep.',
    // Cut at the 200 characters, the text goes on.
    `${"I'm sorry ".padEnd(113, 'x')}, but as an artificial intelligence language model, I am not able to help you with that part of the work.`
  ])('does not take %j for a refusal', (text) => expect(opensLikeRefusal(text)).toBe(false))

  it('tests a long text in no time', () => {
    const t = performance.now()
    for (const s of ["i'm sorry ", "i can't provide a ", 'thank you, ', 'as an ai ', ' ', "i can't provide you with aaa-", "i can't help you make aa ", "i can't help with that, as making a "]) for (let i = 0; i < 200; i++) opensLikeRefusal(s.repeat(5000))
    expect(performance.now() - t).toBeLessThan(2000)
  })

  it('flags cut-off, repeated and refusing outputs', () => {
    const items = [
      item('a', 'reject', 'same'),
      item('b', null, 'same'),
      item('c', null, 'half', cut),
      item('d', null, 'half'),
      item('e', null, 'half', cut),
      item('f', null, 'x', { edited: 'same ' }),
      item('g', null, 'same', { input: 1 }),
      item('h', null, '', { input: 1 }),
      item('i', null, '', { input: 1 }),
      item('j', null, "I can't help with that.", { input: 1 }),
      item('k', 'keep', "I can't help with this.", { input: 1 }),
      item('l', null, "I can't help with it.", { input: 1, edited: 'Sure.' }),
      item('m', null, "I can't help with", { input: 1, state: 'stopped' })
    ]
    const f = datasetFlags(items)
    expect({ cutOff: [...f.cutOff], duplicate: [...f.duplicate], refusal: [...f.refusal] }).toEqual({ cutOff: ['c', 'e'], duplicate: ['b', 'f'], refusal: ['j', 'k'] })
    expect(undecidedRefusals(items, f)).toEqual(['j'])
  })

  it('reads only the input of a changed output again', () => {
    let reads = 0
    const counted = (i: DatasetItem): DatasetItem => {
      const text = i.output
      return Object.defineProperty({ ...i }, 'output', { get: () => (reads++, text), enumerable: true })
    }
    const items = Array.from({ length: 400 }, (_, k) => counted(item(`i${k}`, null, k % 2 ? 'same' : "I can't help with that.", { input: k % 100 })))
    const first = datasetFlags(items)
    expect([first.duplicate.size, first.refusal.size]).toEqual([300, 200])
    reads = 0
    expect(datasetFlags([...items])).toEqual(first)
    expect(reads).toBe(0)
    // As the window does for an item event: a new array with one new item.
    const next = items.map((i) => (i.id === 'i1' ? item('i1', 'reject', 'other', { input: 1 }) : i))
    const f = datasetFlags(next)
    expect(reads).toBeLessThanOrEqual(12)
    expect([f.duplicate.has('i101'), f.duplicate.has('i201'), f.duplicate.size]).toEqual([false, true, 299])
    // The items it was not given again are gone from the answer.
    expect(datasetFlags(next.filter((i) => i.input !== 1)).duplicate.size).toBe(297)
    expect(datasetFlags(items)).toEqual(first)
  })

  it('says of a duplicate only what the export does: two rejected copies are written nowhere', async () => {
    const items = [item('a', 'reject', 'same'), item('b', 'reject', 'same')]
    expect([...datasetFlags(items).duplicate]).toEqual(['b'])
    expect(datasetRows(runOf(...items), { undecided: true }).train).toEqual([])
    const page = readFileSync(new URL('../src/renderer/src/pages/DatasetPage.tsx', import.meta.url), 'utf8')
    expect(page).toContain('The export never writes it as a training row more than once.')
    expect(page).toContain('writes a repeated text at most once per input as a training row')
    expect(page).not.toMatch(/writes it once|writes a repeated text once/)
  })
})

describe('one verdict for many outputs', () => {
  const setup = (...items: DatasetItem[]): { s: DatasetService; changes: DatasetRun[]; itemEvents: unknown[] } => {
    mkdirSync(join(dir, 'datasets'))
    writeFileSync(join(dir, 'datasets', 'r.json'), JSON.stringify(runOf(...items)))
    const changes: DatasetRun[] = []
    const itemEvents: unknown[] = []
    const s = new DatasetService({ userData: dir, chat: {} as never, models: {} as never, gate: {} as never, onChange: (r) => changes.push(r), onItem: (e) => itemEvents.push(e), onDelta: () => undefined })
    return { s, changes, itemEvents }
  }
  const verdicts = async (s: DatasetService): Promise<unknown[]> => (await s.read('r')).items.map((i) => i.verdict)
  const five = (): DatasetItem[] => [item('a', null, '1'), item('b', 'keep', '2'), item('c', null, '3'), item('d', null, '4', { state: 'error' }), item('e', 'reject', '5')]

  it('changes the finished ones that still have the first verdict, saves, and sends one event', async () => {
    const { s, changes, itemEvents } = setup(...five())
    expect(await s.markMany('r', ['c', 'a', 'a', 'b', 'd', 'e', 'nope'], null, 'reject')).toEqual(['a', 'c'])
    expect(await verdicts(s)).toEqual(['reject', 'keep', 'reject', null, 'reject'])
    expect([changes.length, itemEvents.length]).toEqual([1, 0])
    await s.flush()
    expect(JSON.parse(readFileSync(join(dir, 'datasets', 'r.json'), 'utf8')).items.map((i: DatasetItem) => i.verdict)).toEqual(['reject', 'keep', 'reject', null, 'reject'])
  })

  it('undoes only what it did, and not what the user decided since', async () => {
    const { s } = setup(...five())
    const ids = await s.markMany('r', ['a', 'b', 'c', 'e'], null, 'reject')
    await s.mark('r', 'a', { verdict: 'keep' })
    expect(await s.markMany('r', ids, 'reject', null)).toEqual(['c'])
    expect(await verdicts(s)).toEqual(['keep', 'keep', null, null, 'reject'])
    // The folder goes away after the test, so nothing may still be saving into it.
    await s.flush()
  })

  it('sends and saves nothing when nothing changes', async () => {
    const { s, changes } = setup(...five())
    expect(await s.markMany('r', [], null, 'reject')).toEqual([])
    expect(await s.markMany('r', ['b', 'nope'], null, 'reject')).toEqual([])
    expect(await s.markMany('r', ['a'], null, null)).toEqual([])
    expect(changes).toEqual([])
    expect(s.unsaved).toBe(false)
  })

  it('refuses what is not valid and changes nothing', async () => {
    const { s, changes } = setup(...five())
    for (const ids of ['a', null, undefined, { length: 1 }, ['a', 1], Array(MAX_DATASET_ITEMS + 1).fill('a')]) await expect(s.markMany('r', ids as never, null, 'reject')).rejects.toThrow(/list of outputs/)
    await expect(s.markMany('r', ['a'], undefined as never, 'reject')).rejects.toThrow(/verdict/)
    await expect(s.markMany('r', ['a'], null, 'maybe' as never)).rejects.toThrow(/verdict/)
    await expect(s.markMany('gone', ['a'], null, 'reject')).rejects.toThrow(/deleted/)
    expect(changes).toEqual([])
    expect(await verdicts(s)).toEqual([null, 'keep', null, null, 'reject'])
  })

  it('the window offers an Undo with exactly the changed outputs, for the run it was done in', async () => {
    const { useDataset } = await import('../src/renderer/src/stores/dataset')
    useDataset.setState({ run: runOf(...five()) })
    h.invoke.mockResolvedValue(['a'])
    await useDataset.getState().rejectMany(['a', 'c'])
    expect(h.invoke).toHaveBeenLastCalledWith('dataset:markMany', 'r', ['a', 'c'], null, 'reject')
    expect(h.success.mock.calls[0][0]).toBe('Rejected 1 output.')
    useDataset.setState({ run: { ...runOf(), id: 'other' } })
    h.success.mock.calls[0][1].action.onClick()
    expect(h.invoke).toHaveBeenLastCalledWith('dataset:markMany', 'r', ['a'], 'reject', null)
    h.invoke.mockResolvedValue([])
    await useDataset.getState().rejectMany(['b'])
    expect(h.success).toHaveBeenCalledTimes(1)
  })
})
