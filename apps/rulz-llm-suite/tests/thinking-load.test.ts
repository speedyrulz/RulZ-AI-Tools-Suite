import http from 'node:http'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import { reloadFor, sameLoad } from '@shared/modes'
import type { LoadConfig, LoadedInstance, ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import type { InstanceManager } from '../src/main/engine/instances'
import { buildRequestBody, samplingRequestFields } from '../src/main/chat/service'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'
import { ApiServer } from '../src/main/server/apiServer'
import { parseRemoteLoadPatch, withThinkingOffEffort } from '../src/main/server/helpers'
import { parseLoadConfig } from '../src/main/settings/schema'

const model: ModelEntry = {
  id: 'Qwen/q.gguf',
  name: 'q',
  folder: 'Qwen',
  path: 'C:\\LLM\\Qwen\\q.gguf',
  files: ['C:\\LLM\\Qwen\\q.gguf'],
  sizeBytes: 9e9,
  info: { architecture: 'llama', blockCount: 32, headCountKv: 8, keyLength: 128, valueLength: 128, hasChatTemplate: true },
  modifiedAt: 0
}
const args = (config: Partial<LoadConfig>): string[] => buildServerArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, ...config }, port: 1, alias: 'q' })

describe('thinking load settings: server arguments', () => {
  it('gives no new flags by default', () => {
    const a = args({})
    expect(a).not.toContain('--reasoning')
    expect(a).not.toContain('--reasoning-effort')
    expect(a).not.toContain('--reasoning-budget')
  })

  it('maps each setting to its flag', () => {
    expect(args({ thinking: 'on' })).toEqual(expect.arrayContaining(['--reasoning', 'on']))
    expect(args({ thinking: 'off' }).join(' ')).toContain('--reasoning off')
    expect(args({ reasoningEffort: 'xhigh' }).join(' ')).toContain('--reasoning-effort xhigh')
    expect(args({ thinkingBudget: 2048 }).join(' ')).toContain('--reasoning-budget 2048')
    expect(args({ thinkingBudget: 0 }).join(' ')).toContain('--reasoning-budget 0')
    const all = args({ thinking: 'on', reasoningEffort: 'low', thinkingBudget: 512 }).join(' ')
    expect(all).toContain('--reasoning on --reasoning-effort low --reasoning-budget 512')
  })

  it('sends effort and budget only while thinking is not off', () => {
    const off = args({ thinking: 'off', reasoningEffort: 'xhigh', thinkingBudget: 100 })
    expect(off.join(' ')).toContain('--reasoning off')
    expect(off).not.toContain('--reasoning-effort')
    expect(off).not.toContain('--reasoning-budget')
    const auto = args({ thinking: 'auto', reasoningEffort: 'high' })
    expect(auto).not.toContain('--reasoning')
    expect(auto.join(' ')).toContain('--reasoning-effort high')
  })

  it('puts the flags before the extra arguments so those still win', () => {
    const a = args({ thinking: 'on', reasoningEffort: 'high', thinkingBudget: 9, extraArgs: '--reasoning-effort low' })
    expect(a.indexOf('--reasoning-effort')).toBeLessThan(a.lastIndexOf('--reasoning-effort'))
    expect(a.slice(-2)).toEqual(['--reasoning-effort', 'low'])
    expect(a.indexOf('--reasoning-budget')).toBeLessThan(a.length - 2)
  })

  it('keeps them in a rental’s arguments', () => {
    const a = buildRemoteArgs({
      model,
      config: { ...DEFAULT_LOAD_CONFIG, thinking: 'on', reasoningEffort: 'high', thinkingBudget: 1024 },
      port: 8080,
      alias: 'q',
      paths: { main: '/models/q.gguf', adapters: [] }
    })
    expect(a.join(' ')).toContain('--reasoning on --reasoning-effort high --reasoning-budget 1024')
  })
})

describe('stored load configs without the thinking keys', () => {
  // Fields as a config saved before this change has them, with made-up paths.
  const stored = {
    contextLength: 32768,
    gpuLayers: 'all',
    cpuMoe: 'all',
    overrideTensors: '',
    splitMode: 'custom',
    mainGpu: 0,
    tensorSplit: '60,40',
    flashAttention: 'on',
    cacheTypeK: 'q8_0',
    cacheTypeV: 'q8_0',
    threads: null,
    batchSize: 4096,
    ubatchSize: 1024,
    useMmap: true,
    useMlock: false,
    useMmproj: true,
    mmprojOnCpu: false,
    useDraft: true,
    draftFile: null,
    draftTokens: 2,
    draftMinTokens: null,
    draftPMin: null,
    draftSampling: 'auto',
    draftGpu: 'auto',
    draftCacheTypeK: 'q8_0',
    draftCacheTypeV: 'q8_0',
    seed: null,
    chatTemplateFile: 'C:\\templates\\qwen4.jinja',
    parallel: 1,
    extraArgs: '--no-warmup',
    adapters: [],
    sampling: { ...DEFAULT_LOAD_CONFIG.sampling, temperature: 0.7 }
  }
  const sized: ModelEntry = { ...model, mmproj: { path: 'C:\\LLM\\Qwen\\mmproj-BF16.gguf', sizeBytes: 9e8 }, draft: { path: 'C:\\LLM\\Qwen\\q.gguf', sizeBytes: 0, kind: 'mtp', builtIn: true } }

  it('load with the defaults and give exactly the arguments they gave before', () => {
    const parsed = parseLoadConfig(stored)
    expect(parsed).toMatchObject({ thinking: 'auto', reasoningEffort: 'default', thinkingBudget: null, contextLength: 32768, extraArgs: '--no-warmup' })
    expect(buildServerArgs({ model: sized, config: parsed, port: 5555, alias: 'q' })).toEqual([
      '--model', 'C:\\LLM\\Qwen\\q.gguf',
      '--host', '127.0.0.1',
      '--port', '5555',
      '--alias', 'q',
      '--no-webui',
      '--jinja',
      '--reasoning-format', 'deepseek',
      '--parallel', '1',
      '--cache-reuse', '256',
      '--ctx-size', '32768',
      '--n-gpu-layers', 'all',
      '--cpu-moe',
      '--split-mode', 'layer', '--tensor-split', '60,40',
      '--flash-attn', 'on',
      '--cache-type-k', 'q8_0',
      '--cache-type-v', 'q8_0',
      '--batch-size', '4096',
      '--ubatch-size', '1024',
      '--mmproj', 'C:\\LLM\\Qwen\\mmproj-BF16.gguf',
      '--spec-type', 'draft-mtp',
      '--spec-draft-n-max', '2',
      '--spec-draft-type-k', 'q8_0',
      '--spec-draft-type-v', 'q8_0',
      '--chat-template-file', 'C:\\templates\\qwen4.jinja',
      '--temp', '0.7',
      '--no-warmup'
    ])
  })

  it('keep a bad thinking value from resetting the rest', () => {
    const parsed = parseLoadConfig({ ...stored, thinking: 'maybe', reasoningEffort: 'huge', thinkingBudget: -5 })
    expect(parsed).toMatchObject({ thinking: 'auto', reasoningEffort: 'default', thinkingBudget: null, contextLength: 32768 })
    expect(parseLoadConfig({ ...stored, thinking: 'off', reasoningEffort: 'xhigh', thinkingBudget: 0 })).toMatchObject({ thinking: 'off', reasoningEffort: 'xhigh', thinkingBudget: 0 })
  })

  it('the API accepts the three settings in a load-config patch', () => {
    expect(parseRemoteLoadPatch({ thinking: 'on', reasoningEffort: 'high', thinkingBudget: 256 })).toMatchObject({ ok: true })
    expect(parseRemoteLoadPatch({ thinking: 'sometimes' })).toMatchObject({ ok: false })
    expect(parseRemoteLoadPatch({ thinkingBudget: -1 })).toMatchObject({ ok: false })
  })

  it('the stored settings and the API share the budget cap of 1,000,000', () => {
    expect(parseLoadConfig({ ...stored, thinkingBudget: 1_000_000 })).toMatchObject({ thinkingBudget: 1_000_000 })
    expect(parseLoadConfig({ ...stored, thinkingBudget: 1_000_001 })).toMatchObject({ thinkingBudget: null })
    expect(parseRemoteLoadPatch({ thinkingBudget: 1_000_000 })).toMatchObject({ ok: true })
    expect(parseRemoteLoadPatch({ thinkingBudget: 1_000_001 })).toMatchObject({ ok: false })
  })
})

describe('thinking-off requests', () => {
  it('send reasoning_effort none next to enable_thinking false', () => {
    const off = samplingRequestFields({ ...DEFAULT_SAMPLING, thinking: 'off', reasoningEffort: 'xhigh', thinkingBudget: 5 }).thinking
    expect(off).toEqual({ chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' })
    expect(samplingRequestFields({ ...DEFAULT_SAMPLING, thinking: 'on' }, true).thinking).toEqual(off)
    expect(buildRequestBody('m', [], DEFAULT_SAMPLING, true).reasoning_effort).toBe('none')
  })

  it('leave thinking on and auto as they were', () => {
    expect(samplingRequestFields({ ...DEFAULT_SAMPLING, thinking: 'on', reasoningEffort: 'high', thinkingBudget: 64 }).thinking).toEqual({
      chat_template_kwargs: { enable_thinking: true },
      reasoning_effort: 'high',
      thinking_budget_tokens: 64
    })
    expect(samplingRequestFields({ ...DEFAULT_SAMPLING, thinking: 'on' }).thinking).toEqual({ chat_template_kwargs: { enable_thinking: true } })
    expect(samplingRequestFields(DEFAULT_SAMPLING).thinking).toEqual({})
    expect(samplingRequestFields({ ...DEFAULT_SAMPLING, reasoningEffort: 'low' }).thinking).toEqual({ reasoning_effort: 'low' })
  })
})

describe('API server: thinking off from other programs', () => {
  it('adds effort none only when the body turns thinking off and sets no effort', () => {
    const off = { model: 'x', chat_template_kwargs: { enable_thinking: false } }
    expect(withThinkingOffEffort(off)).toEqual({ ...off, reasoning_effort: 'none' })
    expect(withThinkingOffEffort({ ...off, reasoning_effort: 'low' })).toBeNull()
    expect(withThinkingOffEffort({ ...off, reasoning_effort: undefined })).toBeNull()
    expect(withThinkingOffEffort({ model: 'x', chat_template_kwargs: { enable_thinking: true } })).toBeNull()
    expect(withThinkingOffEffort({ model: 'x', chat_template_kwargs: {} })).toBeNull()
    expect(withThinkingOffEffort({ model: 'x' })).toBeNull()
  })

  it('rewrites a proxied chat request, and only that', async () => {
    const seen: Record<string, unknown>[] = []
    const upstream = http.createServer((req, res) => {
      let raw = ''
      req.on('data', (c: Buffer) => (raw += c.toString('utf8')))
      req.on('end', () => {
        seen.push(JSON.parse(raw) as Record<string, unknown>)
        res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}')
      })
    })
    await new Promise<void>((r) => upstream.listen(0, '127.0.0.1', () => r()))
    const upstreamPort = (upstream.address() as { port: number }).port
    const entry: ModelEntry = { ...model, info: null }
    const instance = { instanceId: 'i1', modelId: entry.id, status: 'ready', port: upstreamPort, config: DEFAULT_LOAD_CONFIG, contextLength: 8192 } as unknown as LoadedInstance
    const instances = { list: () => [instance], readyFor: () => instance, acquire: () => () => undefined } as unknown as InstanceManager
    const probe = http.createServer()
    await new Promise<void>((r) => probe.listen(0, '127.0.0.1', () => r()))
    const port = (probe.address() as { port: number }).port
    await new Promise<void>((r) => probe.close(() => r()))
    const server = new ApiServer({
      instances,
      getModels: () => [entry],
      getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: true }),
      setLoadDefaults: async () => undefined,
      estimate: () => null,
      gpus: () => [],
      onStatus: () => undefined,
      onRequest: () => undefined
    })
    await server.start()
    try {
      const send = (body: unknown): Promise<Response> =>
        fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      const messages = [{ role: 'user', content: 'hi' }]
      expect((await send({ model: entry.id, messages, chat_template_kwargs: { enable_thinking: false } })).status).toBe(200)
      expect(seen[0]).toEqual({ model: entry.id, messages, chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'none' })
      await send({ model: entry.id, messages, chat_template_kwargs: { enable_thinking: false }, reasoning_effort: 'low' })
      expect(seen[1]).toMatchObject({ reasoning_effort: 'low' })
      await send({ model: entry.id, messages })
      expect(seen[2]).toEqual({ model: entry.id, messages })
    } finally {
      await server.stop()
      await new Promise<void>((r) => upstream.close(() => r()))
    }
  })
})

describe('reload detection', () => {
  it('counts a change in thinking, effort or budget alone as a load change', () => {
    expect(sameLoad(DEFAULT_LOAD_CONFIG, { ...DEFAULT_LOAD_CONFIG })).toBe(true)
    expect(sameLoad(DEFAULT_LOAD_CONFIG, { ...DEFAULT_LOAD_CONFIG, thinking: 'off' })).toBe(false)
    expect(sameLoad(DEFAULT_LOAD_CONFIG, { ...DEFAULT_LOAD_CONFIG, reasoningEffort: 'high' })).toBe(false)
    expect(sameLoad(DEFAULT_LOAD_CONFIG, { ...DEFAULT_LOAD_CONFIG, thinkingBudget: 0 })).toBe(false)
  })

  it('offers a reload when a mode wants another thinking setting', () => {
    const own = { ...DEFAULT_LOAD_CONFIG, thinking: 'off' as const }
    const modes = { writing: { sampling: null, systemPrompt: '', load: own } } as unknown as Parameters<typeof reloadFor>[2]
    expect(reloadFor(DEFAULT_LOAD_CONFIG, DEFAULT_LOAD_CONFIG, modes, 'writing')).toMatchObject({ thinking: 'off' })
    expect(reloadFor(own, DEFAULT_LOAD_CONFIG, modes, 'writing')).toBeNull()
  })
})
