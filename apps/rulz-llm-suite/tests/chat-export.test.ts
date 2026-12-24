import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import { REPLACED_REPLIES_MAX, editedReply, replacedRepliesOf, versionOf, withVersion, type ChatMessage, type Conversation } from '@shared/types'

vi.mock('electron', () => ({ shell: { trashItem: () => Promise.reject(new Error('no shell')) } }))
const { chatRows, chatToJsonObject, chatToMarkdown, exportChatDocuments, exportChatTraining, prepareNewFolder, safeFileName, writeUniqueFile } = await import('../src/main/chat/export')
const { ConversationStore } = await import('../src/main/chat/conversations')
const { sampleLine } = await import('../src/main/re/traces')

const root = mkdtempSync(join(tmpdir(), 'rulz-chat-export-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))
let n = 0
const fresh = (): string => join(root, `t${n++}`)

const ANSWER_A = 'The capital of France is Paris, a city on the Seine.'
const ANSWER_B = 'Paris is the capital of France and its largest city.'
const ANSWER_C = 'France has its capital in Paris. It sits on the river Seine.'

let seq = 0
const m = (role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id: `m${++seq}`, role, content, createdAt: 1_700_000_000_000 + seq * 1000, ...extra })

function chat(messages: ChatMessage[], extra: Partial<Conversation> = {}): Conversation {
  return {
    id: 'c1',
    title: 'Capitals',
    folder: null,
    pinned: false,
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_100_000,
    modelId: 'qwen3-8b',
    systemPrompt: '',
    sampling: {} as Conversation['sampling'],
    presetId: null,
    messages,
    ...extra
  }
}

describe('chat to Markdown and JSON', () => {
  const full = chat(
    [
      m('user', 'What is the capital of France?', { attachments: [{ id: 'a1', kind: 'image', name: 'map.png', mime: 'image/png', sizeBytes: 2048, dataUrl: 'data:image/png;base64,AAAA' }] }),
      m('assistant', '', {
        toolCalls: [{ id: 't1', name: 'search__web', arguments: '{"q":"capital of France"}', status: 'done', result: 'Paris is the capital.\nMore text.' }],
        stats: { modelName: 'Qwen3 8B' }
      }),
      m('assistant', ANSWER_A, { reasoning: 'The user asks about France. It is Paris.', rating: 'up', stats: { modelName: 'Qwen3 8B', stopReason: 'stop' } })
    ],
    { systemPrompt: 'You are terse.', folder: 'Geo' }
  )

  it('writes a Markdown document with title, model, thinking in details, attachments named and tools summarised', () => {
    const md = chatToMarkdown(full)
    expect(md.startsWith('# Capitals\n')).toBe(true)
    expect(md).toContain('- Model: Qwen3 8B')
    expect(md).toContain('- Folder: Geo')
    expect(md).toContain('<summary>System prompt</summary>')
    expect(md).toContain('## User')
    expect(md).toContain('Attachments: map.png (image, 2.0 KB)')
    expect(md).not.toContain('base64')
    expect(md).toContain('<details>\n<summary>Thinking</summary>\n\nThe user asks about France. It is Paris.\n\n</details>')
    expect(md).toContain("- `search__web` (done) with `{\"q\":\"capital of France\"}`. Result: Paris is the capital. More text.")
    expect(md).toContain('_Qwen3 8B, rated good_')
    expect(md).toContain(ANSWER_A)
  })

  it('splits an inline think block into the details block', () => {
    const md = chatToMarkdown(chat([m('user', 'hi'), m('assistant', '<think>pondering</think>Hello there.')]))
    expect(md).toContain('<summary>Thinking</summary>\n\npondering\n\n</details>')
    expect(md).toContain('Hello there.')
    expect(md).not.toContain('<think>')
  })

  it('writes JSON from the stored chat without ids or image data', () => {
    const json = chatToJsonObject(full) as { messages: Record<string, unknown>[]; title: string; model: string }
    expect(json.title).toBe('Capitals')
    expect(json.model).toBe('qwen3-8b')
    expect(json.messages).toHaveLength(3)
    const text = JSON.stringify(json)
    expect(text).not.toContain('"id"')
    expect(text).not.toContain('base64')
    expect(json.messages[0].attachments).toEqual([{ name: 'map.png', kind: 'image', mime: 'image/png', sizeBytes: 2048 }])
    expect(json.messages[1].toolCalls).toEqual([{ name: 'search__web', arguments: '{"q":"capital of France"}', status: 'done', result: 'Paris is the capital.\nMore text.' }])
    expect(json.messages[2]).toMatchObject({ role: 'assistant', content: ANSWER_A, reasoning: 'The user asks about France. It is Paris.', rating: 'up' })
  })

  it('keeps the edit and the regenerated replies in the JSON', () => {
    const c = chat([m('user', 'q'), m('assistant', ANSWER_B, { originalContent: ANSWER_A, replacedReplies: [{ id: 'x', content: ANSWER_C, createdAt: 1 }] })])
    const json = chatToJsonObject(c) as { messages: Record<string, unknown>[] }
    expect(json.messages[1].originalContent).toBe(ANSWER_A)
    expect(json.messages[1].replacedReplies).toEqual([{ content: ANSWER_C }])
  })
})

describe('file names and folders', () => {
  it('makes safe Windows file names', () => {
    expect(safeFileName('What is 1/2 of "this"? <a>|b*')).toBe('What is 1_2 of _this__ _a__b_')
    expect(safeFileName('CON')).toBe('_CON')
    expect(safeFileName('nul.txt')).toBe('_nul.txt')
    expect(safeFileName('notes...   ')).toBe('notes')
    expect(safeFileName('   ')).toBe('chat')
    expect(safeFileName('???')).toBe('chat')
    expect(safeFileName('x'.repeat(200)).length).toBe(80)
    expect(safeFileName('tab\tname')).toBe('tab_name')
  })

  it('never overwrites a file: a number is added', async () => {
    const dir = fresh()
    mkdirSync(dir)
    writeFileSync(join(dir, 'Capitals.md'), 'mine')
    const a = await writeUniqueFile(dir, 'Capitals', '.md', 'one')
    const b = await writeUniqueFile(dir, 'Capitals', '.md', 'two')
    expect(a.endsWith('Capitals (2).md')).toBe(true)
    expect(b.endsWith('Capitals (3).md')).toBe(true)
    expect(readFileSync(join(dir, 'Capitals.md'), 'utf8')).toBe('mine')
  })

  it('exports a folder of chats, one file each, with same titles numbered', async () => {
    const dir = fresh()
    const one = chat([m('user', 'a'), m('assistant', 'b')], { id: 'c1', title: 'Same' })
    const two = chat([m('user', 'c'), m('assistant', 'd')], { id: 'c2', title: 'Same' })
    const r = await exportChatDocuments([one, two], dir, 'markdown', { forbid: [] })
    expect(readdirSync(dir).sort()).toEqual(['Same (2).md', 'Same.md'])
    expect(r.files).toHaveLength(2)
    const j = await exportChatDocuments([one], dir, 'json', { forbid: [] })
    expect(j.files[0].endsWith('Same.json')).toBe(true)
    expect(JSON.parse(readFileSync(j.files[0], 'utf8')).format).toBe('rulz-llm-suite-chat')
  })

  it('refuses a destination inside the app data folder', async () => {
    const data = fresh()
    mkdirSync(data)
    await expect(exportChatDocuments([chat([])], join(data, 'out'), 'json', { forbid: [data] })).rejects.toThrow(/outside the app's data folder/)
    await expect(exportChatTraining([chat([])], join(data, 'sub', 'out'), { forbid: [data], appVersion: '1', label: 'x' })).rejects.toThrow(/outside the app's data folder/)
    await expect(prepareNewFolder('relative/dir', [])).rejects.toThrow(/Choose a folder/)
  })

  it('refuses a non-empty existing training folder and leaves it alone; accepts a new or empty one', async () => {
    const dir = fresh()
    mkdirSync(dir)
    writeFileSync(join(dir, 'keep.txt'), 'x')
    await expect(exportChatTraining([chat([])], dir, { forbid: [], appVersion: '1', label: 'x' })).rejects.toThrow(/not empty/)
    expect(readdirSync(dir)).toEqual(['keep.txt'])
    const empty = fresh()
    mkdirSync(empty)
    await expect(prepareNewFolder(empty, [])).resolves.toMatchObject({ created: false })
    const created = await prepareNewFolder(join(empty, 'new'), [])
    expect(created.created).toBe(true)
    const file = join(fresh() + '.txt')
    writeFileSync(file, 'x')
    await expect(prepareNewFolder(file, [])).rejects.toThrow(/is a file/)
  })
})

describe('training rows from ratings, edits and regenerations', () => {
  const sys = 'Be brief.'
  const base = (): ChatMessage[] => [m('user', 'What is the capital of France?')]

  it('makes an SFT row for a reply rated up, with the conversation up to it and thinking in reasoning_content', () => {
    const q2 = m('user', 'And Spain?')
    const up = m('assistant', ANSWER_A, { reasoning: 'Paris.', rating: 'up', stats: { modelName: 'Qwen3 8B', stopReason: 'stop' } })
    const later = m('assistant', 'Madrid is the capital of Spain, in the centre of the country.')
    const c = chat([...base(), up, q2, later], { systemPrompt: sys })
    const r = chatRows(c)
    expect(r.train).toHaveLength(1)
    const row = r.train[0]
    expect(row.messages).toEqual([
      { role: 'system', content: sys },
      { role: 'user', content: 'What is the capital of France?' },
      { role: 'assistant', content: ANSWER_A, reasoning_content: 'Paris.' }
    ])
    expect(row.tools).toEqual([])
    expect(row.meta).toMatchObject({ id: `c1:${up.id}`, chat: 'c1', model: 'Qwen3 8B', rules: ['ratedUp'], rating: 'up' })
    expect(r.pairs).toHaveLength(0)
    expect(r.rules).toEqual({ ratedUp: 1 })
  })

  it('makes pairs from replies regenerated away (kept reply chosen), leaving out incomplete ones and ones rated up', () => {
    const kept = m('assistant', ANSWER_A, {
      replacedReplies: [
        { id: 'r1', content: ANSWER_B, rating: 'down', createdAt: 1 },
        { id: 'r2', content: ANSWER_C, createdAt: 2 },
        { id: 'r3', content: 'cut off mid-sentence and', incomplete: true, createdAt: 3 },
        { id: 'r4', content: 'A good answer that was rated up and then regenerated.', rating: 'up', createdAt: 4 },
        { id: 'r5', content: ANSWER_A, createdAt: 5 },
        { id: 'r6', content: '   ', createdAt: 6 }
      ]
    })
    const r = chatRows(chat([...base(), kept]))
    expect(r.train).toHaveLength(1)
    expect(r.train[0].meta.rules).toEqual(['keptAfterRegenerate'])
    expect(r.pairs.map((p) => p.rejected)).toEqual([ANSWER_B, ANSWER_C])
    const p = r.pairs[0]
    expect(p.chosen).toBe(ANSWER_A)
    expect(p.prompt).toEqual([{ role: 'user', content: 'What is the capital of France?' }])
    expect(p.meta).toEqual({ id: `c1:${kept.id}`, source: 'alts', rejectedId: 'c1:r1' })
    expect(r.train[0].meta.id).toBe(p.meta.id)
    expect(r.dropped).toEqual({ pairAltIncomplete: 1, pairAltRatedUp: 1, pairAltSame: 1, pairAltEmpty: 1 })
  })

  it('uses the edited text for the SFT row and the edit pair (edited over the model\'s own); append-only edits make no pair', () => {
    const edited = m('assistant', ANSWER_B, { originalContent: ANSWER_A })
    const appended = m('assistant', ANSWER_A + ' It has about two million people.', { originalContent: ANSWER_A })
    const r = chatRows(chat([...base(), edited, m('user', 'More?'), appended]))
    expect(r.train.map((t) => t.messages.at(-1)?.content)).toEqual([ANSWER_B, ANSWER_A + ' It has about two million people.'])
    expect(r.train[0].meta.rules).toEqual(['edited'])
    expect(r.pairs).toHaveLength(1)
    expect(r.pairs[0]).toMatchObject({ chosen: ANSWER_B, rejected: ANSWER_A, meta: { source: 'edit' } })
    expect(r.pairs[0].meta.rejectedId).toBeUndefined()
    expect(r.dropped).toEqual({ pairEditAppendOnly: 1 })
  })

  it('leaves out cut-off, stopped, errored, empty and tool-call replies, and replies rated down', () => {
    const msgs = [
      ...base(),
      m('assistant', ANSWER_A, { rating: 'up', stats: { stopReason: 'length' } }),
      m('assistant', ANSWER_A, { rating: 'up', stats: { stopReason: 'stopped' } }),
      m('assistant', ANSWER_A, { rating: 'up', interrupted: true }),
      m('assistant', ANSWER_A, { rating: 'up', error: 'boom' }),
      m('assistant', '   ', { rating: 'up' }),
      m('assistant', ANSWER_A, { rating: 'up', toolCalls: [{ id: 't', name: 'x', arguments: '{}', status: 'done', result: 'ok' }] }),
      m('assistant', ANSWER_A, { rating: 'down', replacedReplies: [{ id: 'z', content: ANSWER_B, createdAt: 1 }] }),
      m('user', 'next?'),
      m('assistant', ANSWER_B) // unrated, untouched: not training data
    ]
    const r = chatRows(chat(msgs))
    expect(r.train).toHaveLength(0)
    expect(r.pairs).toHaveLength(0)
    expect(r.dropped).toEqual({ cutOff: 1, stopped: 2, error: 1, empty: 1, toolCallTurn: 1, ratedDown: 1 })
  })

  it('keeps tool calls and results of the turn in the row, and notes that the tool definitions are not stored', () => {
    const calls = m('assistant', '', { toolCalls: [{ id: 't1', name: 'search__web', arguments: '{"q":"x"}', status: 'done', result: 'found it' }], reasoning: 'Let me search.' })
    const final = m('assistant', ANSWER_A, { rating: 'up' })
    const r = chatRows(chat([...base(), calls, final]))
    const msgs = r.train[0].messages
    expect(msgs.map((x) => x.role)).toEqual(['user', 'assistant', 'tool', 'assistant'])
    expect(msgs[1]).toMatchObject({ tool_calls: [{ id: 't1', type: 'function', function: { name: 'search__web', arguments: '{"q":"x"}' } }], reasoning_content: 'Let me search.' })
    expect(msgs[2]).toMatchObject({ role: 'tool', tool_call_id: 't1', content: 'found it' })
    expect(r.train[0].meta.toolsNotRecorded).toBe(true)
  })

  it('leaves out a reply when an image of the prompt could not go into the row', () => {
    const withImage = m('user', 'What is this?', { attachments: [{ id: 'a', kind: 'image', name: 'x.png', mime: 'image/png', sizeBytes: 1, dataUrl: 'data:image/png;base64,AA' }] })
    const r = chatRows(chat([withImage, m('assistant', ANSWER_A, { rating: 'up' })]))
    expect(r.train).toHaveLength(0)
    expect(r.dropped).toEqual({ hasImage: 1 })
  })

  it('splits an inline think block into reasoning_content and takes the answer as the chosen text', () => {
    const r = chatRows(chat([...base(), m('assistant', `<think>Paris it is.</think>${ANSWER_A}`, { rating: 'up', replacedReplies: [{ id: 'r', content: `<think>hm</think>${ANSWER_B}`, createdAt: 1 }] })]))
    expect(r.train[0].messages.at(-1)).toEqual({ role: 'assistant', content: ANSWER_A, reasoning_content: 'Paris it is.' })
    expect(r.pairs[0]).toMatchObject({ chosen: ANSWER_A, rejected: ANSWER_B })
  })

  it('counts a reply that is rated up, kept and edited once, with all its rules', () => {
    const c = chat([...base(), m('assistant', ANSWER_B, { rating: 'up', originalContent: ANSWER_A, replacedReplies: [{ id: 'r', content: ANSWER_C, createdAt: 1 }] })])
    const r = chatRows(c)
    expect(r.train).toHaveLength(1)
    expect(r.train[0].meta.rules).toEqual(['ratedUp', 'keptAfterRegenerate', 'edited'])
    expect(r.pairs.map((p) => p.meta.source)).toEqual(['alts', 'edit'])
  })
})

describe('writing the training folder', () => {
  const sample = (): Conversation =>
    chat([
      m('user', 'Mail me at jane.doe@example.org please'),
      m('assistant', 'Sure, I will write to jane.doe@example.org and bob@corp.io today.', {
        rating: 'up',
        originalContent: 'I cannot mail anyone, but you can write to bob@corp.io yourself.',
        stats: { modelName: 'Qwen3 8B' }
      })
    ], { title: 'Mail jane@x.com' })

  it('writes train.jsonl, pairs.jsonl and manifest.json with email addresses replaced', async () => {
    const dir = join(fresh(), 'out')
    const r = await exportChatTraining([sample()], dir, { forbid: [], appVersion: '9.9.9', label: 'Mail', now: () => new Date('2026-12-13T10:00:00Z') })
    expect(r).toMatchObject({ train: 1, pairs: 1, chats: 1 })
    expect(readdirSync(dir).sort()).toEqual(['manifest.json', 'pairs.jsonl', 'train.jsonl'])
    const train = readFileSync(join(dir, 'train.jsonl'), 'utf8')
    const pairs = readFileSync(join(dir, 'pairs.jsonl'), 'utf8')
    const manifest = readFileSync(join(dir, 'manifest.json'), 'utf8')
    for (const text of [train, pairs, manifest]) {
      expect(text).not.toMatch(/jane|bob@|corp\.io|x\.com/)
      expect(text).toContain('user@example.com')
    }
    expect(train.endsWith('\n')).toBe(true)
    const row = JSON.parse(train.trim())
    expect(Object.keys(row)).toEqual(['messages', 'tools', 'meta'])
    expect(row.messages.at(-1)).toEqual({ role: 'assistant', content: 'Sure, I will write to user@example.com and user@example.com today.' })
    const pair = JSON.parse(pairs.trim())
    expect(Object.keys(pair)).toEqual(['prompt', 'chosen', 'rejected', 'meta'])
    expect(pair.meta).toEqual({ id: row.meta.id, source: 'edit' })
    const mf = JSON.parse(manifest)
    expect(mf).toMatchObject({ format: 1, kind: 'chat', app: '9.9.9', created: '2026-12-13T10:00:00.000Z', files: { 'train.jsonl': 1, 'pairs.jsonl': 1 }, rules: { ratedUp: 1, edited: 1, pairsFromEdits: 1 } })
    expect(mf.chats).toEqual([{ id: 'c1', title: 'Mail user@example.com', folder: null, train: 1, pairs: 1 }])
  })

  it('matches the row line of the Reverse Engineering export (same writer, same scrubbing)', async () => {
    const dir = join(fresh(), 'out')
    await exportChatTraining([sample()], dir, { forbid: [], appVersion: '1', label: 'x' })
    const row = JSON.parse(readFileSync(join(dir, 'train.jsonl'), 'utf8').trim())
    expect(readFileSync(join(dir, 'train.jsonl'), 'utf8')).toBe(sampleLine(row) + '\n')
  })

  it('writes empty files and a manifest when nothing is marked, and leaves no temporary files', async () => {
    const dir = join(fresh(), 'out')
    const r = await exportChatTraining([chat([m('user', 'hi'), m('assistant', 'Hello, how can I help you today?')])], dir, { forbid: [], appVersion: '1', label: 'x' })
    expect(r).toMatchObject({ train: 0, pairs: 0 })
    expect(readFileSync(join(dir, 'train.jsonl'), 'utf8')).toBe('')
    expect(readdirSync(dir).sort()).toEqual(['manifest.json', 'pairs.jsonl', 'train.jsonl'])
  })
})

describe('chats saved before ratings', () => {
  it('load as unrated and export without rows', async () => {
    const store = new ConversationStore(join(fresh(), 'conversations'))
    const old = {
      id: 'old1',
      title: 'Old chat',
      folder: null,
      pinned: false,
      createdAt: 1,
      updatedAt: 2,
      modelId: 'm',
      systemPrompt: '',
      sampling: {},
      presetId: null,
      messages: [
        { id: 'u', role: 'user', content: 'hello', createdAt: 1 },
        { id: 'a', role: 'assistant', content: 'Hello! How can I help you today?', createdAt: 2 }
      ]
    }
    await store.save(old as unknown as Conversation)
    const loaded = await store.get('old1')
    expect(loaded?.messages.every((x) => x.rating === undefined && x.originalContent === undefined && x.replacedReplies === undefined)).toBe(true)
    const r = chatRows(loaded!)
    expect(r.train).toHaveLength(0)
    expect(r.pairs).toHaveLength(0)
    expect(chatToMarkdown(loaded!)).toContain('Hello! How can I help you today?')
  })

  it('keeps a rating through a save and load', async () => {
    const store = new ConversationStore(join(fresh(), 'conversations'))
    const c = chat([m('user', 'hi'), m('assistant', 'Hello, how can I help you today?', { rating: 'down', originalContent: 'x', replacedReplies: [{ id: 'r', content: 'y', createdAt: 1 }] })], { id: 'rated1' })
    await store.save(c)
    const loaded = await store.get('rated1')
    expect(loaded?.messages[1]).toMatchObject({ rating: 'down', originalContent: 'x', replacedReplies: [{ id: 'r', content: 'y', createdAt: 1 }] })
  })
})

describe('what the window records for training data', () => {
  it('keeps the model\'s own text on the first edit of a reply only', () => {
    const first = editedReply(m('assistant', ANSWER_A), ANSWER_B)
    expect(first).toMatchObject({ content: ANSWER_B, originalContent: ANSWER_A })
    expect(editedReply(first, ANSWER_C)).toMatchObject({ content: ANSWER_C, originalContent: ANSWER_A })
    expect(editedReply(m('assistant', ANSWER_A), ANSWER_A).originalContent).toBeUndefined()
    expect(editedReply(m('user', 'q'), 'q2').originalContent).toBeUndefined()
    expect(editedReply(m('assistant', 'x', { toolCalls: [{ id: 't', name: 'n', arguments: '{}', status: 'done' }] }), 'y').originalContent).toBeUndefined()
  })

  it('keeps a regenerated-away reply (with the ones it had replaced), capped, and only plain text replies', () => {
    const a = m('assistant', ANSWER_A, { rating: 'down' })
    expect(replacedRepliesOf(a)).toEqual([{ id: a.id, content: ANSWER_A, rating: 'down', createdAt: a.createdAt }])
    const b = m('assistant', ANSWER_B, { replacedReplies: replacedRepliesOf(a), stats: { stopReason: 'length' } })
    expect(replacedRepliesOf(b).map((r) => [r.content, r.incomplete])).toEqual([[ANSWER_A, undefined], [ANSWER_B, true]])
    let many = m('assistant', 'x'.repeat(30))
    for (let i = 0; i < REPLACED_REPLIES_MAX + 3; i++) many = m('assistant', `reply ${i} is long enough`, { replacedReplies: replacedRepliesOf(many) })
    expect(replacedRepliesOf(many)).toHaveLength(REPLACED_REPLIES_MAX)
    expect(replacedRepliesOf(undefined)).toEqual([])
    expect(replacedRepliesOf(m('user', 'q'))).toEqual([])
    expect(replacedRepliesOf(m('assistant', '', { toolCalls: [{ id: 't', name: 'n', arguments: '{}', status: 'done' }] }))).toEqual([])
    expect(replacedRepliesOf(m('assistant', '', { error: 'boom' }))).toEqual([])
    // An empty or errored reply has no entry of its own, but what it had replaced is carried on.
    const prior = [{ id: 'p', content: ANSWER_A, createdAt: 1 }]
    expect(replacedRepliesOf(m('assistant', '', { error: 'boom', replacedReplies: prior }))).toEqual(prior)
    expect(replacedRepliesOf(m('assistant', '', { toolCalls: [{ id: 't', name: 'n', arguments: '{}', status: 'done' }], replacedReplies: prior }))).toEqual(prior)
  })
})

describe('review fixes', () => {
  it('leaves out the row of a reply whose earlier assistant turns are bad, but keeps its pairs', () => {
    const base = (earlier: Partial<ChatMessage>): Conversation => chat([m('user', 'one?'), m('assistant', ANSWER_A, earlier), m('user', 'two?'), m('assistant', ANSWER_B, { rating: 'up', replacedReplies: [{ id: 'z', content: ANSWER_C, createdAt: 1 }] })])
    for (const bad of [{ rating: 'down' as const }, { error: 'boom' }, { stats: { stopReason: 'stopped' } }, { stats: { stopReason: 'length' } }, { interrupted: true }]) {
      const r = chatRows(base(bad))
      expect(r.train).toHaveLength(0)
      expect(r.dropped.badEarlierReply).toBe(1)
      expect(r.pairs).toHaveLength(1)
    }
    // Unrated (and rated up) earlier replies stay in the prompt.
    expect(chatRows(base({})).train).toHaveLength(1)
    expect(chatRows(base({ rating: 'up' })).train.map((t) => t.meta.chat)).toEqual(['c1', 'c1'].slice(0, 2))
  })

  it('refuses a folder inside the data folder through a junction, a symlink or another spelling', async () => {
    const data = fresh()
    mkdirSync(join(data, 'inner'), { recursive: true })
    const link = join(fresh() + '-link')
    symlinkSync(data, link, 'junction')
    await expect(prepareNewFolder(join(link, 'out'), [data])).rejects.toThrow(/outside the app's data folder/)
    await expect(exportChatDocuments([chat([])], join(link, 'inner'), 'json', { forbid: [data] })).rejects.toThrow(/outside the app's data folder/)
    if (process.platform === 'win32') await expect(prepareNewFolder(join(data.toUpperCase(), 'x'), [data])).rejects.toThrow(/outside/)
    // A sibling folder with the same start is fine.
    await expect(prepareNewFolder(data + '-other', [data])).resolves.toMatchObject({ created: true })
  })

  it('pairs the final answer with replies regenerated away when the new turn started with a tool call', () => {
    const calls = m('assistant', '', { toolCalls: [{ id: 't', name: 'x', arguments: '{}', status: 'done', result: 'ok' }], replacedReplies: [{ id: 'old', content: ANSWER_C, createdAt: 1 }] })
    const final = m('assistant', ANSWER_A)
    const r = chatRows(chat([m('user', 'q'), calls, final]))
    expect(r.dropped).toEqual({})
    expect(r.train).toHaveLength(1)
    expect(r.train[0].meta.rules).toEqual(['keptAfterRegenerate'])
    expect(r.pairs).toMatchObject([{ chosen: ANSWER_A, rejected: ANSWER_C, meta: { source: 'alts', rejectedId: 'c1:old' } }])
  })

  it('lists unreadable chats in the manifest', async () => {
    const dir = join(fresh(), 'out')
    await exportChatTraining([chat([])], dir, { forbid: [], appVersion: '1', label: 'x', unreadable: [{ id: 'bad', reason: 'locked' }] })
    expect(JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8')).unreadable).toEqual([{ id: 'bad', reason: 'locked' }])
  })
})

describe('a reply swapped for another of its versions', () => {
  it('flips which one is trained on and which one is rejected', () => {
    const first = m('assistant', ANSWER_A, { stats: { modelName: 'Model A', stopReason: 'stop' } })
    const second = m('assistant', ANSWER_B, { stats: { modelName: 'Model B', stopReason: 'stop' }, replacedReplies: replacedRepliesOf(first) })
    const before = chatRows(chat([m('user', 'q'), second]))
    expect(before.train.map((t) => [t.messages.at(-1)?.content, t.meta.model, t.meta.rules])).toEqual([[ANSWER_B, 'Model B', ['keptAfterRegenerate']]])
    expect(before.pairs).toMatchObject([{ chosen: ANSWER_B, rejected: ANSWER_A, meta: { id: `c1:${second.id}`, rejectedId: `c1:${first.id}` } }])
    const after = chatRows(chat([m('user', 'q'), withVersion(second, first.id)]))
    expect(after.train.map((t) => [t.messages.at(-1)?.content, t.meta.model, t.meta.rules])).toEqual([[ANSWER_A, 'Model A', ['keptAfterRegenerate']]])
    expect(after.pairs).toMatchObject([{ chosen: ANSWER_A, rejected: ANSWER_B, meta: { id: `c1:${first.id}`, rejectedId: `c1:${second.id}` } }])
  })

  it('never trains on a restored reply that was cut off, also one saved before versions kept their stats', () => {
    for (const cut of [{ incomplete: true }, { incomplete: true, stats: { stopReason: 'length' } }, { incomplete: true, error: 'boom' }, { incomplete: true, interrupted: true }]) {
      const back = withVersion(m('assistant', ANSWER_B, { replacedReplies: [{ id: 'old', content: ANSWER_A, createdAt: 1, ...cut }] }), 'old')
      const r = chatRows(chat([m('user', 'q'), back, m('user', 'more?'), m('assistant', ANSWER_C, { rating: 'up' })]))
      expect(r.train).toEqual([])
      expect(r.pairs).toEqual([])
      expect(r.dropped.badEarlierReply).toBe(1)
    }
  })

  it('makes no pair with a cut-off reply it replaced, and drops a restored one rated down', () => {
    const cut = m('assistant', ANSWER_B, { stats: { stopReason: 'length' }, replacedReplies: [{ id: 'old', content: ANSWER_A, createdAt: 1 }] })
    const r = chatRows(chat([m('user', 'q'), withVersion(cut, 'old')]))
    expect(r.train).toHaveLength(1)
    expect(r.pairs).toEqual([])
    expect(r.dropped).toEqual({ pairAltIncomplete: 1 })
    const down = m('assistant', ANSWER_B, { replacedReplies: [{ id: 'old', content: ANSWER_A, rating: 'down', createdAt: 1 }] })
    expect(chatRows(chat([m('user', 'q'), withVersion(down, 'old')]))).toMatchObject({ train: [], pairs: [], dropped: { ratedDown: 1 } })
  })

  it('rejects the model\'s own text of a version the user had edited, not the correction', () => {
    const edited = editedReply(m('assistant', ANSWER_A), 'My own correction of the answer.')
    const r = chatRows(chat([m('user', 'q'), m('assistant', ANSWER_B, { replacedReplies: replacedRepliesOf(edited) })]))
    expect(r.pairs.map((p) => [p.chosen, p.rejected])).toEqual([[ANSWER_B, ANSWER_A]])
    // The kept text being the same as the model's own makes no pair.
    expect(chatRows(chat([m('user', 'q'), m('assistant', ANSWER_A, { replacedReplies: replacedRepliesOf(edited) })])).dropped).toEqual({ pairAltSame: 1 })
  })

  it('adds the model, the stop reason and the original text of a version to the JSON export', () => {
    const old = versionOf(m('assistant', ANSWER_A, { originalContent: ANSWER_C, reasoningMs: 5, stats: { modelName: 'Model A', stopReason: 'length', tokensPerSecond: 3 } }))
    const json = chatToJsonObject(chat([m('user', 'q'), m('assistant', ANSWER_B, { replacedReplies: [old] })])) as { messages: Record<string, unknown>[] }
    expect(json.messages[1].replacedReplies).toEqual([{ content: ANSWER_A, originalContent: ANSWER_C, incomplete: true, model: 'Model A', stopReason: 'length' }])
  })
})

describe('a chat without a valid date', () => {
  it.each([undefined, null, 'yesterday', 9e15])('is exported with the others, its date left empty (%j)', async (bad) => {
    const date = bad as number
    const odd = chat([m('user', 'Capital?'), m('assistant', ANSWER_A, { rating: 'up', createdAt: date })], { id: 'odd', createdAt: date, updatedAt: date })
    expect(chatToJsonObject(odd)).toMatchObject({ createdAt: null, updatedAt: null, messages: [{}, { createdAt: null }] })
    expect(chatToMarkdown(odd)).toContain(ANSWER_A)
    const { train } = chatRows(odd)
    expect(train).toHaveLength(1)
    expect(train[0].meta.at).toBeNull()
  })
})
