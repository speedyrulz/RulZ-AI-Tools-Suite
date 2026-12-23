// RE recordings: info() counts the replies a line at a time and the export writes train.jsonl line by line. Both must
// give what reading and writing the whole file at once gave.
import { promises as fs } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ReExportOptions, ReSession } from '@shared/types'
import { LineSink, MAX_RECORD_BYTES } from '../src/main/novel/records'
import { buildSample, exportDataset, sampleLine, TraceStore, type ExportSession } from '../src/main/re/traces'

let root: string
let data: string

beforeEach(async () => {
  root = await fs.mkdtemp(join(tmpdir(), 'rulz-re-memory-'))
  data = join(root, 'data')
})

afterEach(async () => {
  vi.restoreAllMocks()
  await fs.rm(root, { recursive: true, force: true })
})

async function put(id: string, file: string, content: string | Buffer): Promise<void> {
  await fs.mkdir(join(data, id), { recursive: true })
  await fs.writeFile(join(data, id, file), content)
}

const reply = (at: number, over: object = {}): string => JSON.stringify({ requestId: `r${at}`, at, content: 'ok', reasoning: '', toolCalls: [], ...over })
const call = { id: 'c1', type: 'function', function: { name: 'read', arguments: '{}' } }

/** The three values info() takes from responses.jsonl, worked out from the whole list of replies. */
async function reference(store: TraceStore, id: string): Promise<{ responses: number; toolRounds: number; updatedAt: number }> {
  const lines = (await store.responses(id))!
  return { responses: lines.length, toolRounds: lines.filter((l) => l.toolCalls?.length).length, updatedAt: lines.at(-1)?.at ?? 0 }
}

describe('info() over responses.jsonl', () => {
  const tools = reply(2, { toolCalls: [call] })
  // A file over this size is read a line at a time. Blank lines at the front bring a small case over it.
  const BIG = 1 << 20
  // Longer than the 1 MiB pieces the file is read in, so two-byte characters are cut between pieces.
  const wide = 'é€😀'.repeat(400_000)
  const cases: Record<string, string | Buffer> = {
    empty: '',
    'only blank lines': '\n  \n\t\n\r\n',
    'one reply without a newline': reply(1),
    'several replies': `${reply(1)}\n${tools}\n${reply(3)}\n`,
    'CRLF with blank lines': `${reply(1)}\r\n\r\n${tools}\r\n`,
    'ends in the middle of a line': `${reply(1)}\n${tools}\n${reply(3).slice(0, 20)}`,
    'a damaged line between': `${reply(1)}\n{"at":\nnot json\n${tools}\n`,
    'a byte order mark': `${String.fromCharCode(0xfeff)}${reply(1)}\n${tools}\n`,
    'bytes that are not UTF-8': Buffer.concat([
      Buffer.from('{"at":1,"content":"'),
      Buffer.from([0xff, 0xc3, 0xe2, 0x82]),
      Buffer.from('"}\n'),
      Buffer.from([0xe2, 0x82]),
      Buffer.from(`\n${tools}\n{"at":4}`),
      Buffer.from([0xf0, 0x9f])
    ]),
    'line separators inside strings': `${reply(1, { content: `a${String.fromCharCode(0x2028)}b${String.fromCharCode(0x2029)}c${String.fromCharCode(0x85)}d` })}\n${tools}\n`,
    'a lone carriage return inside a line': `{"at":1,\r"toolCalls":[{}]}\n${reply(2)}\n`,
    'a line longer than a record line may be': `${reply(1)}\n${reply(2, { content: 'x'.repeat(MAX_RECORD_BYTES + 10), toolCalls: [call] })}\n${reply(3)}\n`,
    'characters cut between pieces': `${reply(1, { content: wide })}\n${reply(2, { content: 'x' + wide, toolCalls: [call] })}`,
    'bare numbers and values': `5\ntrue\n"text"\n[1]\n{}\n${tools}\n`,
    'a last reply without a time': `${reply(1)}\n{"content":"no time"}\n`
  }

  for (const [name, content] of Object.entries(cases)) {
    it(name, async () => {
      await put('c', 'responses.jsonl', content)
      await put('big', 'responses.jsonl', Buffer.concat([Buffer.alloc(BIG + 1, '\n'), Buffer.from(content)]))
      const store = new TraceStore(data)
      const expected = await reference(store, 'c')
      expect(await store.info('c')).toMatchObject(expected)
      expect(await store.info('big')).toMatchObject(expected)
    })
  }

  it('reads a big file a line at a time, and one of up to 1 MiB as a whole', async () => {
    const two = `${reply(1)}\n${tools}\n`
    await put('small', 'responses.jsonl', two.padStart(BIG, '\n'))
    await put('big', 'responses.jsonl', two.padStart(BIG + 1, '\n'))
    const read = vi.spyOn(fs, 'readFile')
    const store = new TraceStore(data)
    expect(await store.info('small')).toMatchObject({ responses: 2, toolRounds: 1, updatedAt: 2 })
    expect(await store.info('big')).toMatchObject({ responses: 2, toolRounds: 1, updatedAt: 2 })
    expect(read.mock.calls.map((c) => String(c[0])).filter((p) => p.endsWith('responses.jsonl'))).toEqual([join(data, 'small', 'responses.jsonl')])
  })

  it('takes the time from request.json when there is one', async () => {
    await put('c', 'responses.jsonl', `${reply(1)}\n`)
    await put('c', 'request.json', JSON.stringify({ at: 99, model: 'm' }))
    expect(await new TraceStore(data).info('c')).toMatchObject({ responses: 1, updatedAt: 99, models: ['m'] })
  })

  it('keeps a conversation in the list when a line is null, a bare string or a list, and does not count that line', async () => {
    await put('a-null', 'responses.jsonl', `${reply(1)}\nnull\n`)
    await put('b-string', 'responses.jsonl', `${reply(1)}\n"text"\n`)
    await put('c-list', 'responses.jsonl', `${reply(1)}\n[1]\n`)
    const list = await new TraceStore(data).list()
    expect(list.map((i) => [i.conversationId, i.responses, i.toolRounds, i.updatedAt])).toEqual([
      ['a-null', 1, 0, 1],
      ['b-string', 1, 0, 1],
      ['c-list', 1, 0, 1]
    ])
  })

  it('is null for a missing or unreadable file, also after it was there', async () => {
    const store = new TraceStore(data)
    expect(await store.info('gone')).toBeNull()
    await put('c', 'responses.jsonl', `${reply(1)}\n`)
    expect(await store.info('c')).toMatchObject({ responses: 1 })
    await fs.rm(join(data, 'c', 'responses.jsonl'))
    expect(await store.info('c')).toBeNull()
    await fs.mkdir(join(data, 'c', 'responses.jsonl'))
    expect(await store.info('c')).toBeNull()
    // A big one that can't be read.
    await put('d', 'responses.jsonl', '\n'.repeat(BIG + 1))
    const stat = fs.stat
    vi.spyOn(fs, 'stat').mockImplementation((async (p: string) => {
      const s = await stat(p)
      if (p.endsWith('responses.jsonl')) await fs.rm(p, { recursive: true })
      return s
    }) as never)
    expect(await store.info('d')).toBeNull()
  })
})

describe('writing train.jsonl', () => {
  const re: ReSession = { target: 'x.exe', goal: 'g', collect: true, outcome: 'solved' }
  const session = (id: string): ExportSession => ({ id, re })
  let out: string

  beforeEach(() => {
    out = join(root, 'out')
  })

  const options = (): ReExportOptions => ({ outDir: out, outcomes: ['solved'], skipTrimmed: true, maxPerTask: 0 })

  async function record(id: string, question: string, answer: string): Promise<void> {
    await new TraceStore(data).record(id, {
      requestId: `r-${id}`,
      at: 1,
      model: 'm',
      messages: [{ role: 'user', content: question }],
      tools: [],
      trimmed: false,
      response: { content: answer, reasoning: 'thinking', toolCalls: [] }
    })
  }

  /** train.jsonl as one string, the way it was written before. */
  async function whole(ids: string[]): Promise<string> {
    const store = new TraceStore(data)
    const lines: string[] = []
    for (const id of ids) {
      const d = (await store.load(id))!
      const sample = buildSample(d.request, d.responses, d.tools, { conversation: id, outcome: 'solved', graded: 'user' })
      if (typeof sample === 'string') throw new Error(sample)
      lines.push(sampleLine(sample))
    }
    return lines.join('\n') + (lines.length ? '\n' : '')
  }

  const written = (): Promise<Buffer> => fs.readFile(join(out, 'train.jsonl'))
  const odd = `héllo 中文 😀 ${String.fromCharCode(0x2028, 0x2029, 0xd800)} mail someone@example.org ${String.fromCharCode(0xdc00)}\r\n end`

  for (const [name, ids] of Object.entries({ 'no sample': [], 'one sample': ['a'], 'several samples': ['a', 'b', 'c'] })) {
    it(`writes ${name} as before, over an existing file`, async () => {
      // The first is over 1 MiB, so it reaches the disk before the next is turned into text.
      await record('a', odd + 'word '.repeat(220_000), odd)
      await record('b', 'second', odd)
      await record('c', odd, 'third')
      await fs.mkdir(out)
      await fs.writeFile(join(out, 'train.jsonl'), 'old content, longer than nothing\n'.repeat(100))
      const r = await exportDataset(new TraceStore(data), ids.map(session), options())
      expect((await written()).equals(Buffer.from(await whole(ids), 'utf8'))).toBe(true)
      expect(r.kept).toBe(ids.length)
      expect(JSON.parse(await fs.readFile(join(out, 'manifest.json'), 'utf8'))).toMatchObject({ samples: ids.length })
      expect((await fs.readdir(out)).sort()).toEqual(['manifest.json', 'train.jsonl'])
    })
  }

  it('exports a recording with lines that are not replies as if they were not there', async () => {
    await record('a', 'first', odd)
    await record('b', 'second', 'answer')
    const expected = await whole(['a', 'b'])
    const good = await fs.readFile(join(data, 'a', 'responses.jsonl'), 'utf8')
    await put('a', 'responses.jsonl', `null\n5\n${good}null\n"text"\n[1]\n`)
    expect((await new TraceStore(data).info('a'))?.responses).toBe(1)
    expect((await exportDataset(new TraceStore(data), [session('a'), session('b')], options())).kept).toBe(2)
    expect(await written().then((b) => b.toString('utf8'))).toBe(Buffer.from(expected, 'utf8').toString('utf8'))
  })

  it('writes into the existing file when another program stops it being replaced', async () => {
    await record('a', 'first', odd)
    await fs.mkdir(out)
    await fs.writeFile(join(out, 'train.jsonl'), 'old train')
    vi.spyOn(fs, 'rename').mockRejectedValue(Object.assign(new Error('in use'), { code: 'EPERM', syscall: 'rename' }))
    expect((await exportDataset(new TraceStore(data), [session('a')], options())).kept).toBe(1)
    expect((await written()).equals(Buffer.from(await whole(['a']), 'utf8'))).toBe(true)
    expect((await fs.readdir(out)).sort()).toEqual(['manifest.json', 'train.jsonl'])
  })

  it('writes the file when there is none yet and the temporary file cannot be renamed', async () => {
    await record('a', 'first', odd)
    vi.spyOn(fs, 'rename').mockRejectedValue(Object.assign(new Error('in use'), { code: 'EPERM', syscall: 'rename' }))
    expect((await exportDataset(new TraceStore(data), [session('a')], options())).kept).toBe(1)
    expect((await written()).equals(Buffer.from(await whole(['a']), 'utf8'))).toBe(true)
    expect((await fs.readdir(out)).sort()).toEqual(['manifest.json', 'train.jsonl'])
  })

  // Also when the existing file looks untouched: its size and time do not prove that.
  for (const halfway of [true, false]) it(`keeps the finished export when writing into the existing file ${halfway ? 'stops halfway' : 'fails at once'}`, async () => {
    await record('a', 'first', odd)
    await fs.mkdir(out)
    await fs.writeFile(join(out, 'train.jsonl'), 'old train')
    vi.spyOn(fs, 'rename').mockRejectedValue(Object.assign(new Error('in use'), { code: 'EPERM', syscall: 'rename' }))
    vi.spyOn(fs, 'copyFile').mockImplementation(async (_from, to) => {
      if (halfway) await fs.writeFile(to, '{"half')
      throw new Error('no space left')
    })
    const failed = await exportDataset(new TraceStore(data), [session('a')], options()).then(
      () => '',
      (err: Error) => err.message
    )
    const left = (await fs.readdir(out)).filter((n) => n.endsWith('.tmp'))
    expect(left).toHaveLength(1)
    expect(failed).toContain('no space left')
    expect(await fs.readFile(join(out, 'train.jsonl'), 'utf8')).toBe(halfway ? '{"half' : 'old train')
    expect(failed).toContain(join(out, left[0]))
    expect((await fs.readFile(join(out, left[0]))).equals(Buffer.from(await whole(['a']), 'utf8'))).toBe(true)
  })

  it('does not remove a file that already has the name of its temporary file', async () => {
    await record('a', 'first', odd)
    await fs.mkdir(out)
    vi.spyOn(Math, 'random').mockReturnValue(0.5)
    const taken = join(out, `.train.jsonl.${(0.5).toString(16).slice(2, 10)}.tmp`)
    await fs.writeFile(taken, 'of another export')
    await expect(exportDataset(new TraceStore(data), [session('a')], options())).rejects.toThrow('EEXIST')
    expect(await fs.readFile(taken, 'utf8')).toBe('of another export')
  })

  it('keeps order and content with non-ASCII sessions and a per-task limit, also when the spool is read and written in pieces', async () => {
    // Recorded tool rounds decide the order within the export.
    const rounds: Record<string, number> = { a: 2, b: 0, c: 1, d: 0, e: 1 }
    const task: Record<string, string | undefined> = { a: 't', b: 't', c: 't', d: undefined, e: 'u' }
    for (const [id, n] of Object.entries(rounds)) {
      const store = new TraceStore(data)
      const round = (i: number, over: object) =>
        store.record(id, {
          requestId: `r${i}`,
          at: i,
          model: `modèle-${id < 'c' ? 'é' : '😀'}`,
          messages: [{ role: 'user', content: `${odd} ${id}` }],
          tools: [],
          trimmed: false,
          response: { content: '', reasoning: '', toolCalls: [], ...over }
        })
      for (let i = 0; i < n; i++) await round(i, { toolCalls: [call] })
      await round(n, { content: `${odd} ${id}`, reasoning: '思考' })
    }
    const sessions = Object.keys(rounds).map((id): ExportSession => ({ id, re: { ...re, ...(task[id] ? { practice: { taskId: task[id]!, family: 'f', tier: '1' } } : {}) } }))
    const open = fs.open
    vi.spyOn(fs, 'open').mockImplementation(async (path, flags, mode) => {
      const fh = await open(path, flags, mode)
      if (!String(path).endsWith('.spool')) return fh
      const write = fh.write.bind(fh) as (...a: unknown[]) => unknown
      const read = fh.read.bind(fh) as (...a: unknown[]) => unknown
      Object.assign(fh, {
        write: (b: Buffer, o: number, n: number, p: number) => write(b, o, Math.min(n, 7), p),
        read: (b: Buffer, o: number, n: number, p: number) => read(b, o, Math.min(n, 5), p)
      })
      return fh
    })
    const r = await exportDataset(new TraceStore(data), sessions, { ...options(), maxPerTask: 2 })

    const store = new TraceStore(data)
    const lines: string[] = []
    for (const id of ['b', 'd', 'c', 'e']) {
      const d = (await store.load(id))!
      const practice = task[id] ? { task: task[id], family: 'f', tier: '1' } : {}
      const sample = buildSample(d.request, d.responses, d.tools, { conversation: id, outcome: 'solved', graded: 'user', ...practice })
      if (typeof sample === 'string') throw new Error(sample)
      lines.push(sampleLine(sample))
    }
    expect((await written()).equals(Buffer.from(lines.join('\n') + '\n', 'utf8'))).toBe(true)
    expect(r.dropped).toEqual({ 'more sessions than the per-task limit': 1 })
    const manifest = JSON.parse(await fs.readFile(join(out, 'manifest.json'), 'utf8'))
    expect(Object.entries(manifest.models)).toEqual([['modèle-é', 1], ['modèle-😀', 3]])
    expect((await fs.readdir(out)).sort()).toEqual(['manifest.json', 'train.jsonl'])
  })

  it('leaves no temporary file when the spool cannot be written', async () => {
    await record('a', 'first', odd)
    const open = fs.open
    vi.spyOn(fs, 'open').mockImplementation(async (path, flags, mode) => {
      const fh = await open(path, flags, mode)
      if (String(path).endsWith('.spool')) Object.assign(fh, { write: () => Promise.reject(new Error('disk full')) })
      return fh
    })
    await expect(exportDataset(new TraceStore(data), [session('a')], options())).rejects.toThrow('disk full')
    expect(await fs.readdir(out)).toEqual([])
  })

  it('does not remove a file that already has the name of its spool', async () => {
    await record('a', 'first', odd)
    await fs.mkdir(out)
    vi.spyOn(Math, 'random').mockReturnValue(0.5)
    const taken = join(out, `.samples.${(0.5).toString(16).slice(2, 10)}.spool`)
    await fs.writeFile(taken, 'of another export')
    await expect(exportDataset(new TraceStore(data), [session('a')], options())).rejects.toThrow('EEXIST')
    expect(await fs.readFile(taken, 'utf8')).toBe('of another export')
    expect(await fs.readdir(out)).toEqual([taken.slice(out.length + 1)])
  })

  const failures: Record<string, () => void> = {
    'a sample cannot be written': () => {
      const write = LineSink.prototype.write
      let n = 0
      vi.spyOn(LineSink.prototype, 'write').mockImplementation(async function (this: LineSink, text: string) {
        if (++n === 2) throw new Error('disk full')
        await write.call(this, text)
      })
    },
    'the finished file cannot be renamed': () => {
      vi.spyOn(fs, 'rename').mockRejectedValue(new Error('disk full'))
    },
    'the existing file can be neither replaced nor written': () => {
      vi.spyOn(fs, 'rename').mockRejectedValue(Object.assign(new Error('in use'), { code: 'EPERM', syscall: 'rename' }))
      const open = fs.open
      vi.spyOn(fs, 'open').mockImplementation(async (path, flags, mode) => {
        if (flags === 'r+') throw Object.assign(new Error('disk full'), { code: 'EPERM' })
        return open(path, flags, mode)
      })
    },
    // Windows gives the same code as for a file in use, but the temporary file is not whole: it must not be copied.
    'the temporary file cannot be finished': () => {
      vi.spyOn(LineSink.prototype, 'commit').mockRejectedValue(Object.assign(new Error('disk full'), { code: 'EPERM', syscall: 'fsync' }))
    }
  }

  for (const [name, fail] of Object.entries(failures)) {
    it(`leaves the existing files alone when ${name}`, async () => {
      await record('a', 'word '.repeat(440_000), 'first')
      await record('b', 'second', 'second')
      await fs.mkdir(out)
      await fs.writeFile(join(out, 'train.jsonl'), 'old train')
      await fs.writeFile(join(out, 'manifest.json'), 'old manifest')
      fail()
      await expect(exportDataset(new TraceStore(data), [session('a'), session('b')], options())).rejects.toThrow('disk full')
      expect(await fs.readFile(join(out, 'train.jsonl'), 'utf8')).toBe('old train')
      expect(await fs.readFile(join(out, 'manifest.json'), 'utf8')).toBe('old manifest')
      expect((await fs.readdir(out)).sort()).toEqual(['manifest.json', 'train.jsonl'])
    })
  }
})
