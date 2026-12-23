// A chat export holds its chats without the image data of their attachments (withoutImageData): the files must be the
// same, byte for byte, as from the full chats.
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterAll, describe, expect, it, vi } from 'vitest'
import type { Attachment, ChatMessage, Conversation } from '@shared/types'

vi.mock('electron', () => ({ shell: { trashItem: () => Promise.reject(new Error('no shell')) } }))
const { exportChatDocuments, exportChatTraining, withoutImageData } = await import('../src/main/chat/export')
const { ConversationStore } = await import('../src/main/chat/conversations')

const root = mkdtempSync(join(tmpdir(), 'rulz-memory-chat-export-'))
afterAll(() => rmSync(root, { recursive: true, force: true }))
let dirs = 0
const fresh = (): string => join(root, `t${dirs++}`)

const PHOTO = `data:image/png;base64,${'iVBORw0KGgo'.repeat(200)}`
const FORMATS = ['markdown', 'json', 'training'] as const

let seq = 0
const m = (role: ChatMessage['role'], content: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({ id: `m${++seq}`, role, content, createdAt: 1_700_000_000_000 + seq * 1000, ...extra })

const image = (name: string, extra: Record<string, unknown> = {}): Attachment => ({ id: `a-${name}`, kind: 'image', name, mime: 'image/png', sizeBytes: 3_000_000, dataUrl: PHOTO, ...extra })
const textFile = (name: string, extra: Record<string, unknown> = {}): Attachment => ({ id: `a-${name}`, kind: 'text', name, mime: 'text/plain', sizeBytes: 12, text: `inside ${name}`, ...extra })

function chat(id: string, title: string, messages: ChatMessage[], extra: Partial<Conversation> = {}): Conversation {
  return {
    id,
    title,
    folder: null,
    pinned: false,
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_100_000,
    modelId: 'qwen3-8b',
    systemPrompt: '',
    sampling: { temperature: 0.7 } as Conversation['sampling'],
    presetId: null,
    messages,
    ...extra
  }
}

function sampleChats(): Conversation[] {
  const noData = image('gone.png')
  delete noData.dataUrl
  const mixed = chat(
    'c-mixed',
    'Capitals',
    [
      m('user', 'Read the notes, then name the capital. Mail me at jane@corp.com', { attachments: [textFile('notes.txt', { dataUrl: PHOTO, lastModified: 7 })] }),
      m('assistant', 'Looking.', { toolCalls: [{ id: 't1', name: 'shot__take', arguments: '{}', status: 'done', result: 'data:image/png;base64,KEPT' }] }),
      m('assistant', 'The capital of France is Paris.', {
        reasoning: 'It is Paris.',
        rating: 'up',
        replacedReplies: [{ id: 'old1', content: 'France has Lyon as capital.', reasoning: 'Guessing.', createdAt: 1 }],
        tokenProbs: [{ t: 'Paris', p: 0.9 }],
        ragSources: [],
        stats: { modelName: 'Qwen3 8B', stopReason: 'stop' }
      }),
      m('user', 'And Spain?'),
      m('assistant', 'The capital of Spain is Madrid.', { originalContent: 'Spain: Barcelona.', stats: { stopReason: 'stop' } }),
      // Images after the rated replies: the rows above stay, the reply below is left out as it saw a picture.
      m('user', 'What is in these?', { attachments: [image('a.png', { width: 640, exif: { make: 'x' } }), noData, image('empty.png', { dataUrl: '' }), textFile('more.txt')] }),
      m('assistant', 'A map and a flag.', { rating: 'up' }),
      // The app attaches files to user messages only; a chat file may have them elsewhere.
      m('assistant', 'Here is a file.', { attachments: [textFile('reply.txt', { dataUrl: PHOTO }), image('reply.png')] })
    ],
    {
      systemPrompt: 'You are terse.',
      folder: 'Geo',
      re: { target: 'C:/x.exe', goal: 'look', collect: true, outcome: 'solved' },
      pendingReplaced: { afterId: 'm1', replies: [{ id: 'p1', content: 'later', createdAt: 2 }] }
    }
  )
  const picturesFirst = chat(
    'c-pictures',
    'Capitals',
    [
      m('user', 'Describe this', { attachments: [image('b.png'), image('c.png')] }),
      m('assistant', '<think>hm</think>A cat.', { rating: 'up' }),
      m('assistant', 'It sits on', { interrupted: true, stats: { stopReason: 'stopped' } }),
      m('user', 'Say the colour too', { attachments: [image('d.png')] }),
      m('assistant', '', { error: 'out of memory' }),
      m('system', 'A note.')
    ],
    { createdAt: 1_700_000_000_500 }
  )
  const empty = chat('c-empty', 'Empty', [m('user', 'hi', { attachments: [] })], { createdAt: 1_699_000_000_000 })
  return [mixed, picturesFirst, empty]
}

function deepFreeze<T>(value: T): T {
  if (value && typeof value === 'object') {
    Object.values(value).forEach(deepFreeze)
    Object.freeze(value)
  }
  return value
}

/** Runs one export with the clock and the random temp name fixed: what it returned or threw, and every file it left. */
async function run(chats: Conversation[], format: (typeof FORMATS)[number]): Promise<{ outcome: unknown; error: string | null; files: Record<string, string> }> {
  const dir = fresh()
  const random = vi.spyOn(Math, 'random').mockReturnValue(0.5)
  let outcome: unknown = null
  let error: string | null = null
  try {
    if (format === 'training') {
      const { outDir: _out, ...rest } = await exportChatTraining(chats, dir, { forbid: [], appVersion: '1.0.0', label: 'All chats', now: () => new Date('2026-01-02T03:04:05Z') })
      outcome = rest
    } else {
      outcome = (await exportChatDocuments(chats, dir, format, { forbid: [] })).files.map((f) => basename(f))
    }
  } catch (err) {
    error = (err as Error).message.split(dir).join('<dir>')
  } finally {
    random.mockRestore()
  }
  let names: string[] = []
  try {
    names = readdirSync(dir).sort()
  } catch {
    // A failed export removes the folder it made.
  }
  return { outcome, error, files: Object.fromEntries(names.map((n) => [n, readFileSync(join(dir, n)).toString('base64')])) }
}

const textOf = (files: Record<string, string>, name: string): string => Buffer.from(files[name] ?? '', 'base64').toString('utf8')

const imageData = (chats: Conversation[]): unknown[] => chats.flatMap((c) => c.messages.flatMap((x) => x.attachments ?? [])).filter((a) => 'dataUrl' in a)

describe('chat export without image data', () => {
  it('writes the same bytes in every format and leaves the chats it was given as they were', async () => {
    const full = deepFreeze(sampleChats())
    const before = structuredClone(full)
    const stripped = full.map(withoutImageData)
    expect(full).toStrictEqual(before)
    expect(imageData(full).length).toBeGreaterThan(0)
    expect(imageData(stripped)).toEqual([])
    // Only dataUrl goes: everything else about an attachment stays.
    expect(stripped[0].messages[0].attachments?.[0]).toStrictEqual({ id: 'a-notes.txt', kind: 'text', name: 'notes.txt', mime: 'text/plain', sizeBytes: 12, text: 'inside notes.txt', lastModified: 7 })

    for (const format of FORMATS) {
      const a = await run(full, format)
      const b = await run(stripped, format)
      expect(a.error).toBeNull()
      expect(b).toStrictEqual(a)
      expect(Object.keys(a.files).length).toBeGreaterThan(0)
      if (format !== 'training') continue
      expect(textOf(a.files, 'train.jsonl')).toContain('The capital of Spain is Madrid.')
      expect(textOf(a.files, 'pairs.jsonl')).toContain('Lyon')
      expect(JSON.parse(textOf(a.files, 'manifest.json')).dropped.hasImage).toBeGreaterThan(0)
    }
  })

  it('never reads the image data in any export', async () => {
    const read = new Set<string>()
    const chats = sampleChats()
    for (const c of chats) {
      for (const x of c.messages) {
        x.attachments = x.attachments?.map(
          (a) =>
            new Proxy(a, {
              get: (target, key, receiver) => {
                read.add(String(key))
                return Reflect.get(target, key, receiver) as unknown
              },
              // A copy or a JSON.stringify of the whole attachment would take the data with it.
              ownKeys: (target) => {
                read.add('(all keys)')
                return Reflect.ownKeys(target)
              }
            })
        )
      }
    }
    for (const format of FORMATS) expect((await run(chats, format)).error).toBeNull()
    expect(read).toContain('kind')
    expect([...read].filter((k) => !['name', 'kind', 'mime', 'sizeBytes', 'text'].includes(k))).toEqual([])
  })

  it('does the same with chats read from disk, each read being a new object', async () => {
    const store = new ConversationStore(join(fresh(), 'conversations'))
    for (const c of sampleChats()) await store.save(c)
    const full: Conversation[] = []
    const stripped: Conversation[] = []
    for (const s of await store.list()) {
      const first = (await store.get(s.id))!
      const second = (await store.get(s.id))!
      expect(second).not.toBe(first)
      expect(second.messages).not.toBe(first.messages)
      full.push(first)
      stripped.push(withoutImageData(second))
    }
    expect(full).toHaveLength(3)
    for (const format of FORMATS) expect(await run(stripped, format)).toStrictEqual(await run(full, format))
  })

  it('passes a damaged chat on, so an export ends the same way as with the full chat', async () => {
    const reply = (attachments: unknown): ChatMessage => m('assistant', 'Fine.', { rating: 'up', attachments: attachments as Attachment[] })
    const ask = (attachments: unknown): ChatMessage => m('user', 'Hello', { attachments: attachments as Attachment[] })
    const damaged: Record<string, unknown>[] = [
      { messages: [ask({}), reply(undefined)] },
      { messages: [ask(undefined), reply(5)] },
      { messages: [ask(undefined), reply([null])] },
      { messages: [ask([null]), reply(undefined)] },
      { messages: [ask([null, image('e.png')]), reply(undefined)] },
      { messages: [null] },
      { messages: undefined },
      { messages: 'gone' }
    ]
    for (const bad of damaged) {
      const good = chat('c-good', 'Good', [m('user', 'hi'), m('assistant', 'Hello.', { rating: 'up' })])
      const full = [good, chat('c-bad', 'Bad', [], bad as Partial<Conversation>)]
      const stripped = full.map(withoutImageData)
      for (const format of FORMATS) expect(await run(stripped, format), `${JSON.stringify(bad).slice(0, 80)} as ${format}`).toStrictEqual(await run(full, format))
    }
  })
})
