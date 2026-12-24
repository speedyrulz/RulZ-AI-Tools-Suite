// Model rules (src/shared/modelRules.ts): which local model answers a name that is no model's exact name. The HTTP tests
// use the real ApiServer and InstanceManager, with small HTTP servers in place of llama-server.
import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import { mkdtempSync } from 'node:fs'
import http from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG, DEFAULT_SETTINGS } from '@shared/defaults'
import { MAX_MODEL_RULES, MAX_RULE_NAME, MAX_RULE_PATTERN, matchesModelPattern, type ModelNameRule } from '@shared/modelRules'
import type { ApiRequestLog, ApiServerSettings, LoadedInstance, MemoryEstimate, ModelEntry } from '@shared/types'
import type { EngineService } from '../src/main/engine/engine'
import { InstanceManager, type InstanceManagerDeps, type LoadOptions } from '../src/main/engine/instances'
import type { PdfReader } from '../src/main/pdf/reader'
import { ApiServer, type ApiServerDeps } from '../src/main/server/apiServer'
import { pickModel } from '../src/main/server/helpers'
import { parseSettings } from '../src/main/settings/schema'
import { cloudEntry, localEntry } from './helpers/cloudFakes'

const BIG = localEntry('Big/big-70b.gguf', 'big-70b')
const SMALL = localEntry('Small/small-4b.gguf', 'small-4b')
const EMBED = localEntry('Embed/nomic.gguf', 'nomic')
const RENTAL: ModelEntry = { ...localEntry('vast/rented-model', 'rented-model'), path: '', remote: true }
const CLOUD = cloudEntry('anthropic/claude-x', { allowApps: true })
const ALL = [BIG, SMALL, EMBED, RENTAL, CLOUD]
const rule = (pattern: string, model: ModelEntry, more: Partial<ModelNameRule> = {}): ModelNameRule => ({ pattern, modelId: model.id, ...more })

describe('matchesModelPattern', () => {
  it('matches the whole name in any case, with * as any text', () => {
    expect(matchesModelPattern('claude-haiku*', 'Claude-Haiku-5-5')).toBe(true)
    expect(matchesModelPattern('claude-haiku*', 'claude-haiku')).toBe(true)
    expect(matchesModelPattern('claude-haiku*', 'my-claude-haiku')).toBe(false)
    expect(matchesModelPattern('*haiku', 'claude-haiku-5')).toBe(false)
    expect(matchesModelPattern('gpt-4o', 'GPT-4o')).toBe(true)
    expect(matchesModelPattern('gpt-4o', 'gpt-4o-mini')).toBe(false)
    expect(matchesModelPattern('*', 'anything')).toBe(true)
    expect(matchesModelPattern('a*b*c', 'a-b-b-c')).toBe(true)
    expect(matchesModelPattern('a*b*c', 'a-c-b')).toBe(false)
    // The two ends may not share text.
    expect(matchesModelPattern('ab*ba', 'aba')).toBe(false)
    expect(matchesModelPattern('a*bc*c', 'abc')).toBe(false)
  })

  it('takes nothing else as special', () => {
    expect(matchesModelPattern('gpt.4', 'gpt-4')).toBe(false)
    expect(matchesModelPattern('(a+)+$', 'aaaa')).toBe(false)
    expect(matchesModelPattern('(a+)+$', '(a+)+$')).toBe(true)
    expect(matchesModelPattern('gpt-?', 'gpt-4')).toBe(false)
  })

  it('is quick for many stars, and compares no overlong text', () => {
    const at = Date.now()
    for (let i = 0; i < 1000; i++) expect(matchesModelPattern('*a'.repeat(MAX_RULE_PATTERN / 2 - 1) + 'b', 'a'.repeat(MAX_RULE_NAME))).toBe(false)
    expect(Date.now() - at).toBeLessThan(2000)
    expect(matchesModelPattern('*', 'a'.repeat(MAX_RULE_NAME))).toBe(true)
    expect(matchesModelPattern('*', 'a'.repeat(MAX_RULE_NAME + 1))).toBe(false)
    expect(matchesModelPattern('*'.repeat(MAX_RULE_PATTERN + 1), 'a')).toBe(false)
  })
})

describe('pickModel with rules', () => {
  const pick = (name: string | undefined, modelMap: ModelNameRule[] | undefined, o: { ready?: string[]; fallback?: boolean; models?: ModelEntry[]; def?: string } = {}) =>
    pickModel(o.models ?? ALL.filter((m) => !m.remote), name, o.ready ?? [], { defaultModelId: o.def ?? '', unknownModelFallback: o.fallback ?? false, modelMap }, ALL)

  it('an exact id, name or file name beats a matching rule', () => {
    for (const name of [BIG.id, BIG.id.toUpperCase(), 'big-70b', 'BIG-70B', 'big-70b.gguf', ' big-70b ']) expect(pick(name, [rule('*', SMALL)]), name).toEqual({ model: BIG, fallback: false })
  })

  it('a rule beats a partial match and the fallback, and works with the fallback off', () => {
    expect(pick('big', undefined)?.model).toBe(BIG)
    const r = rule('bi*', SMALL)
    expect(pick('big', [r])).toEqual({ model: SMALL, fallback: false, rule: r })
    expect(pick('big', [r], { fallback: true, ready: [BIG.id] })?.model).toBe(SMALL)
  })

  it('the first matching rule wins, and one whose model is gone is skipped', () => {
    expect(pick('claude-haiku-5', [rule('gpt*', EMBED), rule('claude-haiku*', SMALL), rule('claude*', BIG)])?.model).toBe(SMALL)
    expect(pick('claude-opus-5', [rule('claude-haiku*', SMALL), rule('claude*', BIG)])?.model).toBe(BIG)
    expect(pick('claude-x', [{ pattern: '*', modelId: 'gone.gguf' }, rule('claude*', BIG)])?.model).toBe(BIG)
    expect(pick('claude-x', [{ pattern: '*', modelId: 'gone.gguf' }])).toBeUndefined()
  })

  it('never reaches an OpenRouter or rental model, also a rental that is loaded', () => {
    expect(pick('gpt-4o', [rule('*', CLOUD)])).toBeUndefined()
    expect(pick('gpt-4o', [rule('*', RENTAL)], { models: ALL, ready: [RENTAL.id] })).toBeUndefined()
    // Whoever names an OpenRouter id gets that model or none.
    expect(pick('openrouter/anthropic/claude-x', [rule('*', SMALL)])).toEqual({ model: CLOUD, fallback: false })
    expect(pick('openrouter/not/added', [rule('*', SMALL)])).toBeUndefined()
  })

  it('leaves the exact name of any model alone, whether or not it can be used now', () => {
    for (const name of ['rented-model', RENTAL.id, 'anthropic/claude-x']) expect(pick(name, [rule('*', SMALL)]), name).toBeUndefined()
    // Two models with one name: today's answer too.
    const twins = [localEntry('A/same.gguf', 'same'), localEntry('B/same.gguf', 'same'), SMALL]
    expect(pickModel(twins, 'same', [], { defaultModelId: '', unknownModelFallback: false, modelMap: [rule('*', SMALL)] })).toBeUndefined()
  })

  it('a request without a model name never uses a rule', () => {
    for (const name of [undefined, '', '  ']) {
      expect(pick(name, [rule('*', SMALL)])).toBeUndefined()
      expect(pick(name, [rule('*', SMALL)], { ready: [BIG.id], fallback: true })?.model).toBe(BIG)
    }
  })

  it('"Only if already loaded" applies while the model is loaded, and is skipped otherwise', () => {
    const rules = [rule('claude*', SMALL, { onlyIfLoaded: true }), rule('claude*', BIG)]
    expect(pick('claude-x', rules, { ready: [SMALL.id] })?.model).toBe(SMALL)
    expect(pick('claude-x', rules)?.model).toBe(BIG)
    expect(pick('claude-x', rules.slice(0, 1), { ready: [BIG.id], fallback: true })).toEqual({ model: BIG, fallback: true })
  })

  it('a skipped rule leaves the name to the usual answer, which can be a loaded rental but never OpenRouter', () => {
    const o = { models: ALL, fallback: true }
    for (const r of [rule('claude*', SMALL, { onlyIfLoaded: true }), { pattern: 'claude*', modelId: 'gone.gguf' }]) {
      expect(pick('claude-y', [r], { ...o, ready: [RENTAL.id] })).toEqual({ model: RENTAL, fallback: true })
      expect(pick('claude-y', undefined, { ...o, ready: [RENTAL.id] })).toEqual({ model: RENTAL, fallback: true })
      expect(pick('claude-y', [r], { ...o, ready: [CLOUD.id] })).toBeUndefined()
    }
  })

  it('no rules, an empty list and rules that match nothing give the same answers', () => {
    for (const fallback of [true, false])
      for (const ready of [[], [BIG.id], [BIG.id, SMALL.id]])
        for (const name of [undefined, '', 'big', 'BIG-70B', 'claude-x', 'rented-model', 'openrouter/x/y', CLOUD.id, 'b', 'x'.repeat(5000)]) {
          const before = pickModel(ALL.filter((m) => !m.remote), name, ready, { defaultModelId: EMBED.id, unknownModelFallback: fallback })
          for (const rules of [undefined, [], [rule('zzz*', SMALL)]]) expect(pick(name, rules, { ready, fallback, def: EMBED.id })).toEqual(before)
        }
  })
})

describe('the saved rules', () => {
  const api = { ...DEFAULT_SETTINGS.apiServer, port: 4321, apiKey: 'secret', bind: 'lan' as const }
  const read = (modelMap: unknown): ApiServerSettings => parseSettings({ apiServer: { ...api, modelMap } }).apiServer

  it('an older file without rules has none', () => {
    const { modelMap: _none, ...old } = api
    expect(parseSettings({ apiServer: old }).apiServer).toEqual({ ...api, modelMap: [] })
    expect(parseSettings({}).apiServer).toEqual(DEFAULT_SETTINGS.apiServer)
  })

  it('a damaged row is dropped by itself, and costs neither the port nor the key', () => {
    const good = [{ pattern: 'claude-haiku*', modelId: SMALL.id, mode: 'coding', onlyIfLoaded: true }, { pattern: 'x', modelId: BIG.id }]
    const bad = [null, 5, 'x', [], {}, { pattern: 5, modelId: 'a' }, { pattern: ' ', modelId: 'a' }, { pattern: 'x'.repeat(MAX_RULE_PATTERN + 1), modelId: 'a' }, { pattern: 'a', modelId: '' }, { pattern: 'a' }, { pattern: 'a', modelId: 'b', mode: 'chat' }, { pattern: 'a', modelId: 'b', onlyIfLoaded: 'yes' }]
    expect(read([bad[0], good[0], ...bad.slice(1), good[1]])).toEqual({ ...api, modelMap: good })
    for (const list of ['x', 5, null, { 0: good[0] }]) expect(read(list)).toEqual({ ...api, modelMap: [] })
  })

  it('a rule for an OpenRouter or rental model is dropped, patterns are trimmed, and the list has an end', () => {
    expect(read([rule('*', CLOUD), rule('*', RENTAL), { pattern: ' gpt* ', modelId: SMALL.id }]).modelMap).toEqual([{ pattern: 'gpt*', modelId: SMALL.id }])
    expect(read(Array.from({ length: MAX_MODEL_RULES + 5 }, () => rule('a', SMALL))).modelMap).toHaveLength(MAX_MODEL_RULES)
  })
})

// ---------- over HTTP ----------

const cleanups: (() => Promise<unknown> | unknown)[] = []
afterEach(async () => {
  for (const c of cleanups.splice(0).reverse()) await c()
})

class FakeProcess extends EventEmitter {
  stdout = new EventEmitter()
  stderr = new EventEmitter()
  server!: http.Server
  constructor(readonly name: string) {
    super()
  }
}

/** The real server and instance manager. Model servers answer at once, but a body with `hold` only after `finish()`. */
async function setup(o: { rules?: ModelNameRule[]; unloadPrevious?: boolean; settings?: Partial<ApiServerSettings>; deps?: Partial<InstanceManagerDeps>; api?: Partial<ApiServerDeps> } = {}) {
  const events: string[] = []
  const log: ApiRequestLog[] = []
  const ensured: { id: string; mode?: string; opts?: LoadOptions }[] = []
  const held: (() => void)[] = []
  const answered: string[] = []
  const state = { loadingHealth: new Set<string>(), practice: new Set<string>(), now: 1_000_000 }
  let api!: ApiServer
  const mgr = new InstanceManager({
    engine: { resolveExe: async () => 'llama-server' } as unknown as EngineService,
    getModel: (id) => ALL.find((m) => m.id === id),
    draftFor: () => undefined,
    getDefaults: (_id, mode) => ({ ...DEFAULT_LOAD_CONFIG, contextLength: mode === 'coding' ? 65536 : mode === 're' ? 32768 : 4096 }),
    unloadPreviousOnLoad: () => o.unloadPrevious ?? true,
    estimate: () => null,
    pidFile: join(mkdtempSync(join(tmpdir(), 'rulz-rules-')), 'pids.json'),
    onChange: () => undefined,
    onError: () => undefined,
    // As main wires it: a practice run's models and leased ones.
    busy: (i) => state.practice.has(i.modelName) || api.leasedUntil(i.modelId) !== null,
    spawnServer: (_exe, args) => {
      const p = new FakeProcess(args[args.indexOf('--alias') + 1])
      events.push(`spawn ${p.name}`)
      p.server = http.createServer((req, res) => {
        const chunks: Buffer[] = []
        req.on('data', (c: Buffer) => chunks.push(c))
        req.on('end', () => {
          const send = (status: number, body: unknown): void => void res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body))
          if (req.url === '/health') return send(state.loadingHealth.has(p.name) ? 503 : 200, {})
          if (req.url === '/props') return send(200, { default_generation_settings: { n_ctx: 4096 } })
          const go = (): void => {
            answered.push(`${p.name} ${req.url}`)
            send(200, { by: p.name })
          }
          if (Buffer.concat(chunks).toString().includes('"hold":true')) held.push(go)
          else go()
        })
      })
      p.server.listen(Number(args[args.indexOf('--port') + 1]), '127.0.0.1')
      return p as unknown as ChildProcess
    },
    killProcess: (proc) => {
      const p = proc as unknown as FakeProcess
      events.push(`kill ${p.name}`)
      p.server.closeAllConnections()
      p.server.close(() => p.emit('exit', 0))
    },
    ...o.deps
  })
  const ensure = mgr.ensure.bind(mgr)
  mgr.ensure = (id, mode, opts) => {
    ensured.push({ id, mode, opts })
    return ensure(id, mode, opts)
  }
  const settings: ApiServerSettings = { ...DEFAULT_SETTINGS.apiServer, port: 0, cors: false, unknownModelFallback: false, modelMap: o.rules, ...o.settings }
  const modeSaves: string[] = []
  api = new ApiServer({
    instances: mgr,
    getModels: () => ALL,
    cloudAllowed: () => true,
    getSettings: () => settings,
    getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
    setLoadDefaults: async (id) => void modeSaves.push(id),
    estimate: () => null,
    gpus: () => [],
    onStatus: () => undefined,
    onRequest: (e) => log.push(e),
    now: () => state.now,
    modes: { get: () => ({}), setLoad: async (id) => void modeSaves.push(id) },
    ...o.api
  })
  await api.start()
  cleanups.push(async () => {
    for (const go of held.splice(0)) go()
    await api.stop()
    await mgr.unloadAll()
  })
  const port = ((api as unknown as { server: http.Server }).server.address() as { port: number }).port
  const send = async (method: string, path: string, body?: unknown, headers: Record<string, string> = {}): Promise<{ status: number; json: any; model: string | null }> => {
    const res = await fetch(`http://127.0.0.1:${port}${path}`, { method, headers: { 'Content-Type': 'application/json', ...headers }, body: body === undefined ? undefined : JSON.stringify(body) })
    return { status: res.status, json: await res.json().catch(() => null), model: res.headers.get('x-rulz-model') }
  }
  const chat = (model: string, more: Record<string, unknown> = {}, headers?: Record<string, string>) => send('POST', '/v1/chat/completions', { model, messages: [{ role: 'user', content: 'hi' }], ...more }, headers)
  const loaded = (): string[] => mgr.list().filter((i) => i.status === 'ready').map((i) => i.modelName).sort()
  return { api, mgr, events, log, ensured, held, answered, state, settings, modeSaves, send, chat, loaded }
}

describe('a request that a rule answers', () => {
  it('loads the rule\'s model with the rule\'s load settings on every path, and the log says which rule', async () => {
    const t = await setup({ rules: [rule('claude-haiku*', SMALL, { mode: 'coding' }), rule('text-embedding-*', EMBED)] })
    const r = await t.send('POST', '/v1/messages', { model: 'claude-haiku-5-5', messages: [] })
    expect(r).toMatchObject({ status: 200, json: { by: 'small-4b' }, model: 'small-4b' })
    expect(t.ensured).toEqual([{ id: SMALL.id, mode: 'coding', opts: { autoUnload: 'ask', refuseUnloadHeld: expect.any(Function) } }])
    expect(t.mgr.list()[0].config.contextLength).toBe(65536)
    expect(t.log.at(-1)).toMatchObject({ model: 'small-4b', requestedModel: 'claude-haiku-5-5', notes: ['Model rule: claude-haiku*'], status: 200 })
    // No request named a mode in its header, so the model is not leased and idle-unload is free to act.
    expect(t.api.leasedUntil(SMALL.id)).toBeNull()
    expect((await t.send('POST', '/v1/embeddings', { model: 'text-embedding-3-small', input: 'x' })).json).toEqual({ by: 'nomic' })
    // Idle, so with "unload the previous model" on it went.
    expect(t.events).toEqual(['spawn small-4b', 'kill small-4b', 'spawn nomic'])
  })

  it('the X-RulZ-Mode header beats the rule\'s settings where the header counts', async () => {
    const t = await setup({ rules: [rule('claude*', SMALL, { mode: 'coding' })] })
    await t.chat('claude-x', {}, { 'X-RulZ-Mode': 're' })
    expect(t.ensured[0].mode).toBe('re')
  })

  it('an exact name, no rules and an empty list ask for a load exactly as before', async () => {
    for (const rules of [undefined, [], [rule('*', EMBED)]]) {
      const t = await setup({ rules })
      expect((await t.chat('small-4b')).status).toBe(200)
      expect(t.ensured).toEqual([{ id: SMALL.id, mode: undefined, opts: { autoUnload: 'ask' } }])
      expect(t.log.at(-1)!.notes).toBeUndefined()
      expect(t.log.at(-1)!.requestedModel).toBeUndefined()
      if (!rules?.length) expect((await t.chat('claude-x')).status).toBe(404)
    }
  })

  it('"Only if already loaded" uses the model while it is loaded and never loads it', async () => {
    const t = await setup({ rules: [rule('claude*', SMALL, { onlyIfLoaded: true })] })
    expect((await t.chat('claude-x')).status).toBe(404)
    expect(t.ensured).toEqual([])
    await t.mgr.ensure(SMALL.id)
    expect(await t.chat('claude-x')).toMatchObject({ status: 200, json: { by: 'small-4b' } })
    expect(t.events).toEqual(['spawn small-4b'])
  })

  it('never reaches an OpenRouter or rental model, and never hides one', async () => {
    const t = await setup({ rules: [rule('gpt*', CLOUD), rule('gpt*', RENTAL), rule('*', SMALL)], settings: { unknownModelFallback: true } })
    const cloud = await t.chat('openrouter/not/added')
    expect(cloud).toMatchObject({ status: 403, json: { error: { code: 'cloud_not_allowed' } } })
    // A rental that is not loaded, by its exact name: today's 409, not the "*" rule.
    for (const name of ['rented-model', RENTAL.id]) {
      const r = await t.chat(name)
      expect(r.status, name).toBe(409)
      expect(r.json.error.message).toContain('rented vast.ai instance')
    }
    expect(t.ensured).toEqual([])
    expect(await t.chat('gpt-4o')).toMatchObject({ status: 200, json: { by: 'small-4b' } })
    expect(t.ensured.map((e) => e.id)).toEqual([SMALL.id])
  })

  it('counting and reading never load a model through a rule, and are not answered by another model', async () => {
    const t = await setup({ rules: [rule('claude*', SMALL)], settings: { unknownModelFallback: true } })
    await t.mgr.ensure(BIG.id)
    t.ensured.length = 0
    const body = { model: 'claude-x', messages: [], content: 'x' }
    const paths = ['/v1/messages/count_tokens', '/v1/chat/completions/input_tokens', '/v1/responses/input_tokens', '/tokenize', '/detokenize', '/apply-template']
    const reads = ['/props', '/slots', '/metrics', '/lora-adapters']
    for (const p of [...paths, ...reads]) {
      const r = paths.includes(p) ? await t.send('POST', p, body) : await t.send('GET', `${p}?model=claude-x`, undefined, { 'X-RulZ-Mode': 'coding' })
      expect(r.status, p).toBe(409)
      expect(r.json.error, p).toEqual({ message: expect.stringContaining('small-4b, which is not loaded'), type: 'invalid_request_error', code: 'model_not_loaded' })
    }
    expect(t.ensured).toEqual([])
    expect(t.answered).toEqual([])
    expect(t.events).toEqual(['spawn big-70b'])
    // Loaded, it counts; an exact name still loads for a count, as before.
    await t.chat('claude-x')
    expect((await t.send('POST', paths[0], body)).json).toEqual({ by: 'small-4b' })
    expect((await t.send('POST', paths[0], { ...body, model: 'big-70b' })).json).toEqual({ by: 'big-70b' })
  })

  it('routes that change, show or unload one model do not follow rules', async () => {
    const t = await setup({ rules: [rule('*', SMALL)] })
    await t.mgr.ensure(SMALL.id)
    const calls: [string, string, unknown?][] = [
      ['GET', ''],
      ['GET', '/load-config'],
      ['POST', '/load-config', { config: { contextLength: 8192 } }],
      ['POST', '/unload', {}],
      ['GET', '/modes'],
      ['POST', '/reload', { mode: 'coding' }],
      ['POST', '/modes/coding/load-config', { config: { contextLength: 8192 } }]
    ]
    for (const [method, suffix, body] of calls) expect((await t.send(method, `/v1/models/claude-x${suffix}`, body)).status, `${method} ${suffix}`).toBe(404)
    expect((await t.send('POST', '/v1/moe-cache', { action: 'release', model: 'claude-x' })).status).toBeGreaterThanOrEqual(400)
    expect(t.modeSaves).toEqual([])
    expect(t.events).toEqual(['spawn small-4b'])
    expect(t.loaded()).toEqual(['small-4b'])
  })

  it('no API route takes rules', async () => {
    const t = await setup({ rules: [] })
    const patch = { modelMap: [rule('*', SMALL)], apiServer: { modelMap: [rule('*', SMALL)] }, config: { modelMap: [rule('*', SMALL)] } }
    for (const path of ['/settings', '/v1/settings', '/v1/models', '/props', '/v1/models/small-4b/load-config']) expect((await t.send('POST', path, patch)).status, path).toBeGreaterThanOrEqual(400)
    expect(t.settings.modelMap).toEqual([])
    expect((await t.chat('claude-x')).status).toBe(404)
  })
})

describe('a load for a rule unloads nothing that is in use or reserved', () => {
  const rules = [rule('claude-haiku*', SMALL)]
  const refused = (r: { status: number; json: any }, why: string): void => {
    expect(r.status).toBe(503)
    expect(r.json.error.message).toContain(why)
    expect(r.json.error.message).toContain('Nothing was unloaded.')
  }

  it('a running reply goes on, and the request gets 503', async () => {
    const t = await setup({ rules })
    const long = t.chat('big-70b', { hold: true })
    await vi.waitFor(() => expect(t.held).toHaveLength(1))
    refused(await t.chat('claude-haiku-5'), 'big-70b is in use now, so small-4b was not loaded.')
    t.held.shift()!()
    expect(await long).toMatchObject({ status: 200, json: { by: 'big-70b' } })
    expect(t.events).toEqual(['spawn big-70b'])
    // Idle now: it makes room, as the card says.
    expect((await t.chat('claude-haiku-5')).status).toBe(200)
    expect(t.events).toEqual(['spawn big-70b', 'kill big-70b', 'spawn small-4b'])
  })

  it('a model reserved through X-RulZ-Mode stays until the reservation ends', async () => {
    const t = await setup({ rules })
    expect((await t.chat('big-70b', {}, { 'X-RulZ-Mode': 'coding' })).status).toBe(200)
    refused(await t.chat('claude-haiku-5'), 'big-70b is reserved')
    expect(t.events).toEqual(['spawn big-70b'])
    t.state.now += 2 * 60_000
    expect((await t.chat('claude-haiku-5')).status).toBe(200)
    expect(t.events).toEqual(['spawn big-70b', 'kill big-70b', 'spawn small-4b'])
  })

  it('a model held by a practice run stays', async () => {
    const t = await setup({ rules })
    await t.mgr.ensure(BIG.id)
    t.state.practice.add('big-70b')
    refused(await t.chat('claude-haiku-5'), 'big-70b is reserved')
    expect(t.events).toEqual(['spawn big-70b'])
  })

  it('a model that is still loading for someone stays', async () => {
    const t = await setup({ rules })
    t.state.loadingHealth.add('big-70b')
    const first = t.chat('big-70b')
    await vi.waitFor(() => expect(t.events).toEqual(['spawn big-70b']))
    refused(await t.chat('claude-haiku-5'), 'big-70b is still loading')
    t.state.loadingHealth.clear()
    expect((await first).status).toBe(200)
    expect(t.events).toEqual(['spawn big-70b'])
  })

  it('a model whose request is still having its document read stays', async () => {
    let finish!: () => void
    let reading = false
    const documentReader = {
      run: () => {
        reading = true
        return new Promise((_resolve, reject) => (finish = () => reject(new Error('unreadable'))))
      }
    } as unknown as PdfReader
    const t = await setup({ rules, api: { documentReader } })
    await t.mgr.ensure(BIG.id)
    const doc = { type: 'document', source: { type: 'base64', media_type: 'application/pdf', data: Buffer.from('%PDF-1.4 x').toString('base64') } }
    const first = t.send('POST', '/v1/messages', { model: 'big-70b', messages: [{ role: 'user', content: [doc] }] })
    await vi.waitFor(() => expect(reading).toBe(true))
    refused(await t.chat('claude-haiku-5'), 'big-70b is reserved')
    finish()
    expect((await first).status).toBeGreaterThanOrEqual(400)
    // A request that failed leaves nothing behind.
    expect((await t.chat('claude-haiku-5')).status).toBe(200)
  })

  it('a request that names the model itself does not share a rule\'s refusal, and unloads as before', async () => {
    let open!: () => void
    const gate = new Promise<void>((r) => (open = r))
    let first = true
    // Holds the rule's load at the gate until the exact request is waiting too.
    const t = await setup({ rules, api: { loadGate: { guard: async (run) => { if (first) { first = false; await gate } return run() }, busy: () => null } } })
    await t.mgr.ensure(BIG.id)
    t.mgr.acquire(t.mgr.list()[0].instanceId)
    t.ensured.length = 0
    const byRule = t.chat('claude-haiku-5')
    await vi.waitFor(() => expect(first).toBe(false))
    const exact = t.chat('small-4b')
    expect(await exact).toMatchObject({ status: 200, json: { by: 'small-4b' } })
    open()
    expect((await byRule).status).toBe(200)
    expect(t.ensured[0]).toEqual({ id: SMALL.id, mode: undefined, opts: { autoUnload: 'ask' } })
    expect(t.events).toEqual(['spawn big-70b', 'kill big-70b', 'spawn small-4b'])
  })

  it('with "Unload the previous model" off, both stay loaded', async () => {
    const t = await setup({ rules, unloadPrevious: false })
    await t.chat('big-70b')
    await t.chat('claude-haiku-5')
    expect(t.loaded()).toEqual(['big-70b', 'small-4b'])
  })
})

describe('InstanceManager refuseUnloadHeld', () => {
  const G = 1024 ** 3
  const est = (bytes: number, freeBytes: number): MemoryEstimate => ({ verdict: 'fits', perGpu: [{ index: 0, name: 'GPU 0', share: 1, bytes, freeBytes, totalBytes: 24 * G }] }) as unknown as MemoryEstimate

  it('is a separate option: without it, held models are treated as before', async () => {
    const t = await setup()
    await t.mgr.ensure(BIG.id)
    t.state.practice.add('big-70b')
    // Compare's option looks at running requests only.
    await t.mgr.ensure(SMALL.id, undefined, { refuseReloadInUse: true })
    expect(t.events).toEqual(['spawn big-70b', 'kill big-70b', 'spawn small-4b'])
  })

  it('also covers a model that would be unloaded for VRAM', async () => {
    const deps: Partial<InstanceManagerDeps> = { estimate: () => est(20 * G, 22 * G), fitEstimate: (_m, _c, freed) => est(20 * G, freed.length || !t.loaded().includes('big-70b') ? 22 * G : 2 * G) }
    const t: Awaited<ReturnType<typeof setup>> = await setup({ unloadPrevious: false, deps })
    await t.mgr.ensure(BIG.id)
    const asked: LoadedInstance[] = []
    await expect(t.mgr.ensure(SMALL.id, undefined, { autoUnload: 'auto', refuseUnloadHeld: (i) => asked.push(i) > 0 })).rejects.toThrow('big-70b is reserved')
    expect(asked.map((i) => i.modelName)).toEqual(['big-70b'])
    expect(t.events).toEqual(['spawn big-70b'])
    await t.mgr.ensure(SMALL.id, undefined, { autoUnload: 'auto', refuseUnloadHeld: () => false })
    expect(t.events).toEqual(['spawn big-70b', 'kill big-70b', 'spawn small-4b'])
  })

  it('makes room with an idle model that is not held, also when a held one was used longer ago', async () => {
    // Unloading either model is enough.
    const make = async (): Promise<Awaited<ReturnType<typeof setup>>> => {
      const deps: Partial<InstanceManagerDeps> = { estimate: () => est(10 * G, 24 * G), fitEstimate: (_m, _c, freed) => est(10 * G, freed.length || t.loaded().length < 2 ? 14 * G : 4 * G) }
      const t: Awaited<ReturnType<typeof setup>> = await setup({ unloadPrevious: false, deps })
      await t.mgr.ensure(BIG.id)
      await t.mgr.ensure(EMBED.id)
      return t
    }
    const t = await make()
    await t.mgr.ensure(SMALL.id, undefined, { autoUnload: 'auto', refuseUnloadHeld: (i) => i.modelName === 'big-70b' })
    expect(t.events).toEqual(['spawn big-70b', 'spawn nomic', 'kill nomic', 'spawn small-4b'])
    // Nothing held, or no such option: the least recently used one goes, as before.
    for (const refuseUnloadHeld of [() => false, undefined]) {
      const u = await make()
      await u.mgr.ensure(SMALL.id, undefined, { autoUnload: 'auto', refuseUnloadHeld })
      expect(u.events).toEqual(['spawn big-70b', 'spawn nomic', 'kill big-70b', 'spawn small-4b'])
    }
    // Every one held: refused, and nothing is unloaded.
    const v = await make()
    await expect(v.mgr.ensure(SMALL.id, undefined, { autoUnload: 'auto', refuseUnloadHeld: () => true })).rejects.toThrow('Nothing was unloaded')
    expect(v.events).toEqual(['spawn big-70b', 'spawn nomic'])
  })

  it('checks and starts the stops in one step: a model picked up as the first stop begins is already stopping', async () => {
    const t = await setup()
    await t.mgr.ensure(BIG.id)
    let seen: string | undefined
    const p = t.mgr.ensure(SMALL.id, undefined, {
      refuseUnloadHeld: () => {
        queueMicrotask(() => (seen = t.mgr.list().find((i) => i.modelName === 'big-70b')?.status))
        return false
      }
    })
    await p
    expect(seen).toBe('stopping')
  })
})
