// Files that are locked for a moment, a full disk and files of the wrong kind: dataset runs, saved prompts, the
// description of an API RE session, and practice answers that cannot be a file name. Nothing of the user's may be lost.
import { promises as fsp } from 'node:fs'
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DatasetService, type DatasetDeps } from '../src/main/dataset/service'
import { PromptStore } from '../src/main/prompts/store'
import { checkAnswer, type KitTask } from '../src/main/re/practice'
import { TraceStore } from '../src/main/re/traces'
import type { DatasetConfig, DatasetRun } from '../src/shared/dataset'
import type { StreamEvent } from '../src/shared/types'

vi.setConfig({ testTimeout: 30_000 })

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-locked-'))
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})
afterEach(() => {
  vi.restoreAllMocks()
  rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

/** The next `times` calls of an fs function on a path that `match` accepts fail with `code`. */
function failing(name: 'open' | 'readFile' | 'readdir' | 'rm', match: (path: string) => boolean, code: string, times = 1): { stop: () => void } {
  const real = fsp[name].bind(fsp) as (...a: unknown[]) => Promise<unknown>
  let left = times
  vi.spyOn(fsp, name).mockImplementation((async (...a: unknown[]) => {
    if (match(String(a[0])) && left-- > 0) throw Object.assign(new Error(`${code}: injected`), { code })
    return real(...a)
  }) as never)
  return { stop: () => void (left = 0) }
}

describe('dataset runs', () => {
  const config: DatasetConfig = { template: 'Say {{input}}', systemPrompt: '', models: [{ modelId: 'm1', temperature: 0.7, topP: null, maxTokens: 100 }], samples: 1, thinkingOff: true }
  const req = { title: 'T', config, inputs: [{ input: 'a' }, { input: 'b' }] }
  let changes: DatasetRun[]
  beforeEach(() => (changes = []))

  const service = (): DatasetService => {
    const handlers = new Map<string, (e: StreamEvent) => void>()
    const deps: DatasetDeps = {
      userData: dir,
      chat: {
        start: async (r: { requestId: string }) => {
          setImmediate(() => {
            handlers.get(r.requestId)?.({ type: 'delta', requestId: r.requestId, content: 'ok' } as StreamEvent)
            handlers.get(r.requestId)?.({ type: 'done', requestId: r.requestId, stats: { stopReason: 'eos' } } as StreamEvent)
          })
        },
        abort: () => undefined,
        subscribe: (id: string, fn: (e: StreamEvent) => void) => (handlers.set(id, fn), () => handlers.delete(id))
      } as never,
      models: { list: () => [{ id: 'm1', name: 'One' }], ensure: async () => ({ instanceId: 'i' }) } as never,
      gate: { take: () => () => undefined } as never,
      onChange: (r) => void changes.push(r),
      onDelta: () => undefined
    }
    return new DatasetService(deps)
  }
  const inDatasets = (p: string): boolean => p.startsWith(join(dir, 'datasets'))

  it('a new run that cannot be saved is refused, not kept in memory only', async () => {
    const s = service()
    const disk = failing('open', inDatasets, 'ENOSPC', Infinity)
    await expect(s.create(req)).rejects.toThrow(/could not be saved.*ENOSPC/)
    expect(await s.list()).toEqual([])
    disk.stop()
    await s.create(req)
    expect(await service().list()).toHaveLength(1)
  })

  it('a finished run says that its results are not saved, until a save works again', async () => {
    const s = service()
    const { id } = await s.create(req)
    const disk = failing('open', inDatasets, 'ENOSPC', Infinity)
    await s.start(id)
    await vi.waitFor(async () => {
      expect((await s.read(id)).status).toBe('done')
      expect(changes.at(-1)).toMatchObject({ status: 'done', note: expect.stringMatching(/results could not be saved.*ENOSPC/) })
    })
    expect((await s.read(id)).note).toMatch(/could not be saved/)
    disk.stop()
    await s.mark(id, (await s.read(id)).items[0].id, { verdict: 'keep' })
    await vi.waitFor(() => expect(changes.at(-1)).toMatchObject({ status: 'done', note: null }))
    expect((await service().read(id)).items.map((i) => [i.output, i.verdict])).toEqual([['ok', 'keep'], ['ok', null]])
  })

  it('a failed save is tried once more when the app closes', async () => {
    const s = service()
    const { id } = await s.create(req)
    const disk = failing('open', inDatasets, 'ENOSPC', Infinity)
    await s.start(id)
    await vi.waitFor(() => expect(changes.at(-1)).toMatchObject({ status: 'done', note: expect.stringMatching(/could not be saved/) }))
    await vi.waitFor(() => expect((s as unknown as { saving: Map<string, unknown> }).saving.size).toBe(0))
    disk.stop()
    expect(s.unsaved).toBe(true)
    await s.flush()
    expect((await service().read(id)).items.map((i) => i.output)).toEqual(['ok', 'ok'])
  })

  it('a run file or the folder that is locked for a moment does not hide the runs', async () => {
    const { id } = await service().create(req)
    failing('readFile', inDatasets, 'EBUSY')
    failing('readdir', inDatasets, 'EPERM')
    expect((await service().list()).map((r) => r.id)).toEqual([id])
  })

  it('a folder that stayed locked is read again at the next use', async () => {
    const { id } = await service().create(req)
    const s = service()
    const lock = failing('readdir', inDatasets, 'EPERM', Infinity)
    await expect(s.list()).rejects.toThrow('EPERM')
    lock.stop()
    expect((await s.list()).map((r) => r.id)).toEqual([id])
  })

  it('a delete that failed can be tried again', async () => {
    const s = service()
    const { id } = await s.create(req)
    const file = join(dir, 'datasets', `${id}.json`)
    const lock = failing('rm', (p) => p === file, 'EBUSY', Infinity)
    await expect(s.remove(id)).rejects.toThrow(/could not be deleted.*EBUSY/)
    expect(await s.list()).toHaveLength(1)
    lock.stop()
    await s.remove(id)
    expect(existsSync(file)).toBe(false)
    expect(await s.list()).toEqual([])
  })
})

describe('saved prompts', () => {
  it('a save, a delete or an import that failed leaves the list as it was', async () => {
    const path = join(dir, 'prompts.json')
    const s = new PromptStore(path)
    const [keep] = await s.save({ title: 'keep', text: 'x' })
    const file = join(dir, 'in.json')
    writeFileSync(file, JSON.stringify({ prompts: [{ title: 'B', text: 'two' }] }))
    const titles = async (): Promise<string[]> => (await s.all()).map((p) => p.title)
    const disk = failing('open', (p) => p.startsWith(path), 'ENOSPC', Infinity)
    await expect(s.save({ title: 'A', text: 'one' })).rejects.toThrow('ENOSPC')
    expect(await titles()).toEqual(['keep'])
    await expect(s.save({ id: keep.id, title: 'changed', text: 'x' })).rejects.toThrow('ENOSPC')
    expect(await titles()).toEqual(['keep'])
    await expect(s.remove(keep.id)).rejects.toThrow('ENOSPC')
    expect(await titles()).toEqual(['keep'])
    await expect(s.importFile(file)).rejects.toThrow('ENOSPC')
    expect(await titles()).toEqual(['keep'])
    disk.stop()
    expect((await s.save({ title: 'A', text: 'one' })).map((p) => p.title)).toEqual(['A', 'keep'])
    expect((await new PromptStore(path).all()).map((p) => p.title)).toEqual(['A', 'keep'])
  })

  it('changes made at the same moment are all kept', async () => {
    const path = join(dir, 'prompts.json')
    const s = new PromptStore(path)
    await Promise.all(['A', 'B', 'C'].map((title) => s.save({ title, text: 'x' })))
    expect((await new PromptStore(path).all()).map((p) => p.title)).toEqual(['A', 'B', 'C'])
  })

  it('a file that holds something else is kept aside before the first save', async () => {
    const path = join(dir, 'prompts.json')
    const mine = JSON.stringify([{ title: 'mine', text: 'my prompt' }])
    writeFileSync(path, mine)
    await new PromptStore(path).save({ title: 'new', text: 'x' })
    const aside = readdirSync(dir).filter((n) => n.startsWith('prompts.json.corrupt-'))
    expect(aside).toHaveLength(1)
    expect(readFileSync(join(dir, aside[0]), 'utf8')).toBe(mine)
  })
})

describe('the data of an API RE session', () => {
  const told = { client: 'Tool', title: 'Crackme', target: 'a.exe', goal: 'find the key', notes: 'mine' }
  const isFile = (name: string) => (p: string) => p.endsWith(name)
  const onDisk = (name: string): Record<string, unknown> => JSON.parse(readFileSync(join(dir, 'api-1', name), 'utf8'))

  it('a session.json locked for a moment keeps its details when the session is graded', async () => {
    const t = new TraceStore(dir)
    await t.updateApiSession('api-1', told)
    failing('readFile', isFile('session.json'), 'EBUSY')
    await t.updateApiSession('api-1', { outcome: 'solved' })
    expect(onDisk('session.json')).toMatchObject({ ...told, outcome: 'solved' })
  })

  it('defaults never replace a session.json that stays locked', async () => {
    const t = new TraceStore(dir)
    await t.updateApiSession('api-1', told)
    const lock = failing('readFile', isFile('session.json'), 'EBUSY', Infinity)
    // Does not throw: the round that follows must still be recorded.
    await t.ensureApiSession('api-1', { client: 'Another app' })
    lock.stop()
    expect(onDisk('session.json')).toMatchObject(told)
  })

  it('the tools and models of the rounds before are kept when their files are locked for a moment', async () => {
    const round = (requestId: string, model: string, tool: string) => ({ requestId, at: 1, model, messages: [], tools: [{ type: 'function', function: { name: tool } }], trimmed: true, response: { content: 'ok', reasoning: '', toolCalls: [] } }) as never
    await new TraceStore(dir).record('api-1', round('r1', 'm1', 'read'))
    // The first read of each file fails.
    const seen = new Set<string>()
    failing('readFile', (p) => (isFile('request.json')(p) || isFile('tools.json')(p)) && !seen.has(p) && !!seen.add(p), 'EBUSY', Infinity)
    await new TraceStore(dir).record('api-1', round('r2', 'm2', 'write'))
    expect(onDisk('request.json').models).toEqual(['m1', 'm2'])
    expect(Object.keys(onDisk('tools.json'))).toEqual(['read', 'write'])
  })
})

describe('practice answers that cannot be used', () => {
  const task = (check: object): KitTask => ({ id: 't', name: 't', binary: 'a.exe', answer: 'x', check }) as never
  const config = task({ type: 'config', expect_code: 0, expect_stdout: 'never printed' })

  it.each([
    ['the folder itself', '.;mode=1'],
    ['the folder above', '..;mode=1'],
    ['a name that is too long', `${'a'.repeat(300)};mode=1`],
    ['a name that is too long only in bytes', `${'é'.repeat(200)};mode=1`],
    ['characters Windows refuses', '<config>.ini;mode=1'],
    ['a data stream', 'a.ini:x;mode=1'],
    ['a NUL character', 'a\0b.ini;mode=1']
  ])('%s is a wrong answer', async (_name, answer) => {
    expect(await checkAnswer(config, answer, 'does-not-exist')).toBe(false)
  })

  it('a NUL character is a wrong answer for a run check too', async () => {
    expect(await checkAnswer(task({ type: 'run', args: ['{answer}'], expect_code: 0, expect_stdout: '' }), 'a\0b', process.execPath)).toBe(false)
  })

  it('a NUL character does not spoil an answer that is only compared as text', async () => {
    expect(await checkAnswer(task({ type: 'keyword', accept: 'xor', reject: [] }), 'it is xor\0', 'does-not-exist')).toBe(true)
  })

  it('a full disk is still an error, not a wrong answer', async () => {
    vi.spyOn(fsp, 'writeFile').mockRejectedValue(Object.assign(new Error('ENOSPC: injected'), { code: 'ENOSPC' }))
    await expect(checkAnswer(config, 'a.ini;mode=1', 'does-not-exist')).rejects.toThrow('ENOSPC')
  })
})
