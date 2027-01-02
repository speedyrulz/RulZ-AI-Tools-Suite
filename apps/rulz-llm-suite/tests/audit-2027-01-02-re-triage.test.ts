// Function triage when things take long or go wrong: a failed REA call keeps what is done, a long string list goes on at
// the next call, a stopped call does not wait for its turn, and folders nobody uses any more are deleted.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { TRIAGE_TOOL } from '@shared/re'
import { McpScope } from '../src/main/mcp/scopes'
import type { Embedder } from '../src/main/rag/embedder'
import { cannotResume, FunctionTriage, type ReaRawCall } from '../src/main/re/triage'
import { goalWords, parsePseudocode, rankFunctions } from '../src/main/re/triageRank'

const dirs: string[] = []
const folder = (): string => (dirs.push(mkdtempSync(join(tmpdir(), 'rulz-triage-'))), dirs.at(-1)!)
afterAll(() => dirs.forEach((d) => rmSync(d, { recursive: true, force: true })))

const SHA = 'ab'.repeat(32)
const KEY = SHA.slice(0, 32)
const error = (text: string) => ({ isError: true, content: [{ type: 'text', text }] })
type Row = { address: string; value: string }

/** An REA with a program of `count` functions, each naming a string by its address, that exports at most `most` a call. */
function fakeRea(o: { count?: number; most?: number; strings?: Row[] } = {}) {
  const count = o.count ?? 10
  const strings = o.strings ?? []
  const limits: number[] = []
  const call: ReaRawCall = async (tool, args) => {
    if (tool === 'binary_overview') return { structuredContent: { subject: { identity: { sha256: SHA }, name: 'widget.exe' } } }
    if (tool === 'list_strings') return { structuredContent: { normalized_result: { parent_evidence_id: 'ev', summary: { row_count: strings.length } } } }
    if (tool === 'inspect_analysis_view') {
      const { offset, limit } = args.view as { offset: number; limit: number }
      return { structuredContent: { normalized_result: { rows: strings.slice(offset, offset + limit).map((record) => ({ record })) } } }
    }
    if (tool !== 'decompile_all') return error(`no tool ${tool}`)
    limits.push(args.limit as number)
    const out = args.output_directory as string
    mkdirSync(join(out, 'functions'), { recursive: true })
    const done = Math.min(count, readdirSync(join(out, 'functions')).length + Math.min(args.limit as number, o.most ?? count))
    const functions = Array.from({ length: done }, (_, i) => {
      const address = `0x${(0x1000 + i * 16).toString(16)}`
      const file = `functions/${address}.c`
      if (!existsSync(join(out, file))) writeFileSync(join(out, file), `void FUN_${i}(void)\n{\n  print_it(0x14001${String(i).padStart(4, '0')});\n}`)
      return { address, name: `FUN_${i}`, status: 'written', relative_path: file, sha256: String(i).padStart(64, '0') }
    })
    writeFileSync(join(out, 'decompile-index.json'), JSON.stringify({ version: 1, functions }))
    return { structuredContent: { normalized_result: { counts: { selected: count, remaining: count - done } } } }
  }
  return { call, limits }
}

describe('decompiling in pieces', () => {
  it('keeps and ranks what was decompiled when a later call times out, then goes on with a smaller piece', async () => {
    const dir = folder()
    let clock = 0
    let down = false
    const rea = fakeRea({ most: 4 })
    const asked: number[] = []
    const call: ReaRawCall = async (tool, args) => {
      if (tool === 'decompile_all') {
        clock += 300_000
        asked.push(args.limit as number)
        if (down) return error('Tool call failed: MCP error -32001: Request timed out')
      }
      return rea.call(tool, args)
    }
    const t = new FunctionTriage({ dir: () => dir, now: () => clock, budgetMs: 60_000 })
    await t.run({ goal: 'licence' }, call)
    const functions = join(dir, KEY, 'export', 'functions')
    expect(readdirSync(functions)).toHaveLength(4)
    down = true
    const r = await t.run({ goal: 'licence' }, call)
    expect(readdirSync(functions)).toHaveLength(4)
    expect(r.isError).toBe(false)
    expect(r.text).toContain('Ranked 4 functions')
    expect(r.text).toContain('Request timed out')
    down = false
    await t.run({ goal: 'licence' }, call)
    expect(readdirSync(functions)).toHaveLength(8)
    expect(asked).toEqual([200, 200, 100])
  })

  it('starts again only when REA says it cannot go on with the folder', () => {
    for (const text of [
      'The decompile journal does not match the current provider version.',
      'The decompile journal does not match this target, provider, analysis profile, or layout.',
      'The decompile journal is not a compatible export.',
      'Resume requires decompile-journal.jsonl in the output directory.',
      'The functions directory is not a real directory. Choose a new output_directory to start a fresh export.'
    ]) expect(cannotResume(text), text).toBe(true)
    for (const text of [
      'Tool call failed: MCP error -32001: Request timed out',
      'REA is not connected. Check the MCP page.',
      'MCP error -32000: Connection closed',
      'another decompile_all run (process 42) is using this output directory',
      'The decompile journal could not be opened. Check that this user can write the output directory, then retry; or choose another output_directory.'
    ]) expect(cannotResume(text), text).toBe(false)
  })
})

describe('a stopped call', () => {
  it('does not wait for another session that ranks the same program', async () => {
    const dir = folder()
    const rea = fakeRea()
    let release!: () => void
    const held = new Promise<void>((r) => (release = r))
    let waiting!: () => void
    const reached = new Promise<void>((r) => (waiting = r))
    const t = new FunctionTriage({ dir: () => dir })
    const first = t.run({ goal: 'licence' }, async (tool, args) => {
      if (tool === 'decompile_all') {
        waiting()
        await held
      }
      return rea.call(tool, args)
    })
    await reached
    const stop = new AbortController()
    const second = t.run({ goal: 'licence' }, rea.call, stop.signal)
    await new Promise((r) => setTimeout(r, 20))
    stop.abort()
    const got = await Promise.race([second.then((r) => r.text), new Promise((r) => setTimeout(() => r('still waiting'), 500))])
    release()
    expect(got).toBe('The tool call was stopped.')
    // The first one is not disturbed, and a third still finds the folder free after it.
    expect((await first).isError).toBe(false)
    expect((await t.run({ goal: 'licence' }, rea.call)).isError).toBe(false)
  })
})

describe('the string list', () => {
  const wanted: Row = { address: '0x140010003', value: 'Invalid license key' }

  it('goes on at the next call where the last one ran out of time', async () => {
    const dir = folder()
    let clock = 0
    const many = Array.from({ length: 2000 }, (_, i) => ({ address: `0x${(0x150000000 + i * 16).toString(16)}`, value: `text ${i}` }))
    const rea = fakeRea({ strings: [...many, wanted] })
    const offsets: number[] = []
    const call: ReaRawCall = async (tool, args) => {
      if (tool === 'inspect_analysis_view') {
        clock += 60_000
        offsets.push((args.view as { offset: number }).offset)
      }
      return rea.call(tool, args)
    }
    const t = new FunctionTriage({ dir: () => dir, now: () => clock, budgetMs: 120_000 })
    let text = ''
    for (let i = 0; i < 3; i++) text = (await t.run({ goal: 'find the licence check', limit: 1 }, call)).text
    expect(offsets).toEqual([0, 500, 1000, 1500, 2000])
    expect(text).toContain('"Invalid license key"')
    expect(Object.keys(JSON.parse(readFileSync(join(dir, KEY, 'strings.json'), 'utf8')).items)).toHaveLength(2001)
  })

  it('is whole when its last page came just at the deadline, also with a repeated row', async () => {
    const dir = folder()
    let clock = 0
    const rea = fakeRea({ strings: [wanted, wanted] })
    const call: ReaRawCall = async (tool, args) => {
      if (tool === 'inspect_analysis_view') clock += 60_000
      return rea.call(tool, args)
    }
    const r = await new FunctionTriage({ dir: () => dir, now: () => clock, budgetMs: 60_000 }).run({ goal: 'find the licence check', limit: 1 }, call)
    expect(r.text).toContain('"Invalid license key"')
  })
})

describe('ranking', () => {
  it('looks for whole goal words, never for the one or two letters an ending leaves', () => {
    for (const w of ['ping', 'user', 'ring', 'king']) expect(goalWords(`where is the ${w} handled`), w).toContain(w)
    expect(goalWords('where are the widgets parsed')).toEqual(['widget', 'pars'])
    const f = (name: string, body: string, address: string) => parsePseudocode(`void ${name}(void)\n{\n${body}\n}`, { address, name })
    const ping = f('FUN_1000', '  send_it("ping %d");\n  a = 1;\n  b = 2;', '0x1000')
    const other = f('FUN_2000', '  open_map("top");\n  close_map("up");\n  read_cpu("step");\n  c = 3;', '0x2000')
    expect(rankFunctions([other, ping], { goal: 'where is the ping handled' })[0].fn.name).toBe('FUN_1000')
  })

  it('embeds the best candidates first and each function once', async () => {
    const dir = folder()
    const batches: number[] = []
    const embedder: Embedder = { name: () => 'm', dispose: () => undefined, embed: async (texts) => (batches.push(texts.length), texts.map(() => Float32Array.from([1, 0]))) }
    const t = new FunctionTriage({ dir: () => dir, embedder: () => embedder })
    const rea = fakeRea({ count: 40 })
    await t.run({ goal: 'licence' }, rea.call)
    expect(batches).toEqual([32, 8, 1])
    await t.run({ goal: 'licence' }, rea.call)
    expect(batches).toEqual([32, 8, 1, 1])
  })

  it('cuts a long answer in a batch session as in a chat, and says when it was stopped', async () => {
    const stop = new AbortController()
    const scope = new McpScope({
      scoped: new Set(['rea']),
      locate: () => undefined,
      shared: async () => ({ text: '', isError: false }),
      start: async () => Promise.reject(new Error('no')),
      triage: async (args) => {
        if (args.goal === 'stop') stop.abort()
        return { text: 'x'.repeat(60_000), isError: false }
      },
      onClose: () => undefined
    })
    expect((await scope.callTool({ name: TRIAGE_TOOL, arguments: '{"goal":"x"}' })).text.length).toBeLessThan(25_000)
    expect(await scope.callTool({ name: TRIAGE_TOOL, arguments: '{"goal":"stop"}' }, stop.signal)).toEqual({ text: 'The tool call was stopped.', isError: true })
  })
})

describe('old program folders', () => {
  const old = new Date(Date.now() - 40 * 24 * 60 * 60 * 1000)
  const program = (dir: string, name: string, when = old): string => {
    const path = join(dir, name)
    mkdirSync(join(path, 'export'), { recursive: true })
    writeFileSync(join(path, 'features.json'), '{}')
    for (const p of [join(path, 'features.json'), join(path, 'export'), path]) utimesSync(p, when, when)
    return path
  }

  it('deletes those not used for 30 days and nothing else', async () => {
    const dir = folder()
    const stale = program(dir, '1'.repeat(32))
    const fresh = program(dir, '2'.repeat(32), new Date())
    const foreign = program(dir, 'my notes')
    const leftOver = program(dir, `${'3'.repeat(32)}.removing`)
    await new FunctionTriage({ dir: () => dir }).prune()
    expect([stale, fresh, foreign, leftOver].map((p) => existsSync(p))).toEqual([false, true, true, false])
    expect(readdirSync(dir)).toHaveLength(2)
    await expect(new FunctionTriage({ dir: () => join(dir, 'none') }).prune()).resolves.toBeUndefined()
  })

  it('never deletes a folder that is in use, and a use counts as new', async () => {
    const dir = folder()
    const path = program(dir, KEY)
    const t = new FunctionTriage({ dir: () => dir })
    const rea = fakeRea()
    let during: Promise<void> | undefined
    const r = await t.run({ goal: 'licence' }, async (tool, args) => {
      if (tool === 'decompile_all') {
        for (const n of ['.', ...readdirSync(path)]) utimesSync(join(path, n), old, old)
        during = t.prune()
        await during
      }
      return rea.call(tool, args)
    })
    expect(r.isError).toBe(false)
    expect(existsSync(path)).toBe(true)
    await t.prune()
    expect(existsSync(path)).toBe(true)
  })
})
