import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { LINE_MAX } from '@shared/flow/contract'
import { findJobApp } from '../../src/runner/apps'
import { cappedLines, commandEnv } from '../../src/runner/command'
import { hashFile, logFile, namesIn, readJson, realDisk } from '../../src/runner/files'
import { cardAnswer, parseCards } from '../../src/runner/gpu'
import { checkResult, mayHaveJob, readJob, type ResultQuestion } from '../../src/runner/result'

let dir: string
beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-flow-files-'))))
afterEach(() => rmSync(dir, { recursive: true, force: true }))

const sha = (text: string): string => createHash('sha256').update(text).digest('hex')

describe('files', () => {
  it('writes whole files and leaves nothing beside them', () => {
    const file = join(dir, 'state.json')
    realDisk.writeJson(file, { text: 'é '.repeat(100_000) })
    realDisk.writeJson(file, { a: 1 })
    expect(readJson(file)).toEqual({ a: 1 })
    expect(readdirSync(dir)).toEqual(['state.json'])
  })

  it('tells a missing file from a damaged one', () => {
    expect(readJson(join(dir, 'none.json'))).toBeUndefined()
    writeFileSync(join(dir, 'half.json'), '{"a":')
    expect(() => readJson(join(dir, 'half.json'))).toThrow()
    writeFileSync(join(dir, 'long.json'), '"aaaaaaaaaaaaaaaa"')
    expect(() => readJson(join(dir, 'long.json'), 10)).toThrow(/too large/)
    expect(namesIn(join(dir, 'none'))).toEqual([])
  })

  it('throws when a file cannot be written, and keeps the old one', () => {
    mkdirSync(join(dir, 'state.json.tmp'))
    writeFileSync(join(dir, 'state.json'), '{"old":1}')
    expect(() => realDisk.writeJson(join(dir, 'state.json'), { a: 1 })).toThrow()
    expect(readJson(join(dir, 'state.json'))).toEqual({ old: 1 })
  })

  it('a log that cannot be written stops nothing', () => {
    mkdirSync(join(dir, 'x.log'))
    expect(() => logFile(join(dir, 'x.log'))('line')).not.toThrow()
    expect(() => logFile(join(dir, 'none', 'x.log'))('line')).not.toThrow()
    expect(() => logFile('\0')('line')).not.toThrow()
  })

  it('a log that is full keeps its newest lines', () => {
    const file = join(dir, 'x.log')
    let log = logFile(file, 1000)
    for (let n = 0; n < 60; n++) log(`line ${n} ${'.'.repeat(20)}`)
    // (and goes on where it was after a restart)
    log = logFile(file, 1000)
    for (let n = 60; n < 100; n++) log(`line ${n} ${'.'.repeat(20)}`)
    const lines = readFileSync(file, 'utf8').trim().split('\n')
    expect(statSync(file).size).toBeLessThanOrEqual(1000)
    expect(lines[0]).toBe('(older lines were removed)')
    expect(lines.at(-1)).toMatch(/^line 99 /)
    expect(lines.slice(1).every((l) => /^line \d+ \.{20}$/.test(l))).toBe(true)
  })
})

describe('the result of a step', () => {
  const item = (id: string, more: object = {}): object => ({ id, state: 'done', file: `${id}.png`, sha256: sha(id), from: null, ...more })
  /** A result folder with these items, and a file for each of them. */
  function folder(name: string, kind: string, items: object[], more: object = {}): string {
    const out = join(dir, name)
    mkdirSync(out, { recursive: true })
    for (const i of items as { id: string; file?: string }[]) if (i.file && !/[\\/]/.test(i.file)) writeFileSync(join(out, i.file), i.id)
    writeFileSync(join(out, 'result.json'), JSON.stringify({ contract: 1, kind, version: '1.0.0', items, summary: {}, ...more }))
    return out
  }
  const check = (q: Partial<ResultQuestion> & { out: string }): ReturnType<typeof checkResult> =>
    checkResult({ kind: 'crawl', input: null, leaveOut: [], hash: hashFile, ...q })

  it('is taken when every file is the one that was made', async () => {
    expect(await check({ out: folder('a', 'crawl', [item('1'), item('2')]) })).toMatchObject({ kind: 'crawl' })
  })

  it('is refused with a wrong SHA-256, a missing file, nothing made, another kind or no result', async () => {
    expect(await check({ out: folder('a', 'crawl', [item('1', { sha256: sha('x') })]) })).toMatch(/1\.png is not the one/)
    const out = folder('b', 'crawl', [item('1')])
    rmSync(join(out, '1.png'))
    expect(await check({ out })).toMatch(/1\.png of the result is missing/)
    expect(await check({ out: folder('c', 'crawl', []) })).toMatch(/without making anything/)
    expect(await check({ out: folder('d', 'prepare', [item('1')]) })).toMatch(/cannot be read/)
    expect(await check({ out: join(dir, 'none') })).toMatch(/left no result/)
    writeFileSync(join(dir, 'a', 'result.json'), '{')
    expect(await check({ out: join(dir, 'a') })).toMatch(/cannot be read/)
  })

  it('says what became of every picture it was given', async () => {
    const input = folder('in', 'crawl', [item('1'), item('2'), { id: '3', state: 'left-out', from: null, reason: 'x' }])
    const ask = (items: object[], leaveOut: string[] = []): ReturnType<typeof checkResult> =>
      check({ out: folder('out', 'prepare', items), kind: 'prepare', input, leaveOut })
    expect(await ask([item('1', { from: '1' }), item('2', { from: '2' })])).toMatchObject({ kind: 'prepare' })
    expect(await ask([item('1', { from: '1' })])).toMatch(/says nothing about 1 of the pictures/)
    expect(await ask([item('1', { from: '1' }), item('2', { from: '2' }), item('9', { from: '9' })])).toMatch(/was not given/)
    expect(await ask([item('1', { from: '1' }), item('2', { from: '2' })], ['2'])).toMatch(/you left out/)
    expect(await ask([item('1', { from: '1' }), item('2', { from: '2' }), { id: '3', state: 'left-out', from: '3', reason: 'x' }])).toMatchObject({ kind: 'prepare' })
    expect(await ask([item('1', { from: '1' }), item('2', { from: '2' }), item('3', { from: '3' })])).toMatch(/the step before had left out/)
  })

  it('never reads a file outside the folder: not by its name, and not through a link', async () => {
    writeFileSync(join(dir, 'secret.png'), '1')
    for (const file of ['../secret.png', 'C:/secret.png', 'x/../../secret.png']) {
      expect(await check({ out: folder('a', 'crawl', [item('1', { file })]) }), file).toMatch(/cannot be read/)
    }
    const out = folder('b', 'crawl', [item('1', { file: 'link/secret.png' })])
    // (a junction needs no special rights on Windows)
    symlinkSync(dir, join(out, 'link'), 'junction')
    expect(existsSync(join(out, 'link', 'secret.png'))).toBe(true)
    expect(await check({ out })).toMatch(/is missing/)
  })

  it('a long job that cannot be read counts as one that is open', () => {
    const job = { contract: 1, key: 'rulz-flow-9f3a51c27be04d18', state: 'started', programs: [{ pid: 4, startedAt: 1_797_780_000_000, exe: 'x.exe' }], rentals: [] }
    expect([readJob(dir), mayHaveJob(readJob(dir))]).toEqual(['none', false])
    const states = ['asked', 'started', 'ended'].map((state) => {
      writeFileSync(join(dir, 'job.json'), JSON.stringify({ ...job, state, programs: state === 'asked' ? [] : job.programs }))
      return mayHaveJob(readJob(dir))
    })
    expect(states).toEqual([true, true, false])
    writeFileSync(join(dir, 'job.json'), '{"contract":1')
    expect([readJob(dir), mayHaveJob(readJob(dir))]).toEqual(['damaged', true])
  })
})

describe('what a command prints', () => {
  const split = (chunks: (string | Buffer)[], max?: number): [string, boolean][] => {
    const seen: [string, boolean][] = []
    const lines = cappedLines((line, whole) => void seen.push([line, whole]), max)
    for (const c of chunks) lines.write(Buffer.from(c as string))
    lines.end()
    return seen
  }

  it('comes as lines, however it was cut into pieces', () => {
    const text = Buffer.from('é one\r\ntwo\rthree\n\nend')
    expect(split([...text].map((b) => Buffer.from([b])))).toEqual([['é one', true], ['two', true], ['three', true], ['end', true]])
  })

  it('a long line is cut off and marked, and does not grow in memory', () => {
    expect(split(['abcdefgh', 'ij\nk'], 4)).toEqual([['abcd', false], ['k', true]])
    expect(split(['abcd\n'], 4)).toEqual([['abcd', true]])
    const before = process.memoryUsage().arrayBuffers
    const lines = cappedLines(() => undefined)
    const chunk = Buffer.alloc(1024 * 1024, 120)
    for (let n = 0; n < 200; n++) lines.write(chunk)
    expect(process.memoryUsage().arrayBuffers - before).toBeLessThan(20 * 1024 * 1024 + LINE_MAX)
  })

  it('its environment is for the background, in UTF-8, and not the runner’s Node mode', () => {
    expect(commandEnv({ Path: 'x', Electron_Run_As_Node: '1', RULZ_BACKGROUND: '' })).toEqual({
      Path: 'x', RULZ_BACKGROUND: '1', PYTHONUTF8: '1', PYTHONUNBUFFERED: '1'
    })
  })
})

describe('graphics cards', () => {
  const cards = parseCards('GPU-aa, NVIDIA RTX 5090, 32607, 30000\r\nGPU-bb, NVIDIA X, Y, 8192, 100\r\n')

  it('are read from nvidia-smi', () => {
    expect(cards).toEqual([
      { uuid: 'GPU-aa', name: 'NVIDIA RTX 5090', total: 32607, free: 30000 },
      { uuid: 'GPU-bb', name: 'NVIDIA X, Y', total: 8192, free: 100 }
    ])
    for (const x of [null, '', 'NVIDIA-SMI has failed', 'GPU-aa, x, [N/A], [N/A]']) expect(parseCards(x)).toBeNull()
  })

  it('waiting is only for what can change', () => {
    expect(cardAnswer(cards, 'gpu-AA', 30_000)).toMatchObject({ ok: { uuid: 'GPU-aa' } })
    expect(cardAnswer(cards, 'GPU-bb', 8000)).toEqual({ wait: 'Waits for the NVIDIA X, Y: 7.8 GB are needed and 0.1 GB are free.' })
    expect(cardAnswer(null, 'GPU-aa', 1)).toHaveProperty('wait')
    expect(cardAnswer(cards, 'GPU-bb', 9000)).toHaveProperty('never')
    expect(cardAnswer(cards, 'GPU-cc', 1)).toHaveProperty('never')
  })
})

describe('the apps', () => {
  it('come from the launcher’s own folder, with a sentence when one cannot be used', () => {
    expect(findJobApp(dir, 'a')).toMatch(/does not know the app/)
    const good = { name: 'App A', dir, program: process.execPath, args: ['-m', 'jobs'], kinds: ['crawl'], version: '1.0.0' }
    mkdirSync(join(dir, 'flow'))
    const apps = { a: good, b: { name: 'App B', problem: 'Install App B first.' }, c: { ...good, program: join(dir, 'none.exe') }, d: { ...good, args: null } }
    writeFileSync(join(dir, 'flow', 'apps.json'), JSON.stringify({ version: 1, apps }))
    expect(findJobApp(dir, 'a')).toEqual(good)
    expect(findJobApp(dir, 'b')).toBe('Install App B first.')
    expect(findJobApp(dir, 'c')).toMatch(/Repair it first/)
    expect(findJobApp(dir, 'd')).toMatch(/Update App A first/)
    expect(findJobApp(dir, 'toString')).toMatch(/does not know the app/)
  })
})
