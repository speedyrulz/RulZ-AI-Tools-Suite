// GET /v1/models reads the catalog once and names every model by the same rule as a single one.
import http from 'node:http'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import type { InstanceManager } from '../src/main/engine/instances'
import { ApiServer } from '../src/main/server/apiServer'
import { publicModelId, publicModelIds } from '../src/main/server/helpers'

const model = (id: string, name: string, over: Partial<ModelEntry> = {}): ModelEntry => ({ id, name, folder: '', path: id, files: [], sizeBytes: 1, info: null, modifiedAt: 0, ...over })
const cloud = (id: string, name: string): ModelEntry =>
  model(id, name, { cloud: { slug: id.slice(11), contextLimit: 1000, info: { created: 1, contextLength: 1000, free: false } } as unknown as ModelEntry['cloud'] })

const all = [
  model('A/one.gguf', 'one'),
  model('A/same.gguf', 'Same'),
  model('B/same.gguf', 'sAME'),
  model('A/big.gguf', 'big'),
  // Not loaded on a rental, so not listed, but it still makes the name "big" ambiguous.
  model('vast/big', 'Big', { remote: {} as ModelEntry['remote'] }),
  // The name of an OpenRouter model never makes a local one ambiguous.
  cloud('openrouter/x/one', 'one'),
  model('A/constructor.gguf', 'constructor')
]

describe('model names in GET /v1/models', () => {
  it('are the same for the whole list as for one model', () => {
    const ids = publicModelIds(all)
    expect(all.map((m) => ids.get(m))).toEqual(all.map((m) => publicModelId(m, all)))
    expect(all.map((m) => ids.get(m))).toEqual(['one', 'A/same.gguf', 'B/same.gguf', 'A/big.gguf', 'vast/big', 'openrouter/x/one', 'constructor'])
  })

  it('are made from one look at the catalog', async () => {
    const probe = http.createServer()
    await new Promise<void>((r) => probe.listen(0, '127.0.0.1', () => r()))
    const port = (probe.address() as { port: number }).port
    await new Promise<void>((r) => probe.close(() => r()))
    let reads = 0
    const server = new ApiServer({
      instances: { list: () => [], readyFor: () => undefined } as unknown as InstanceManager,
      // The catalog makes its entries again at every look.
      getModels: () => (reads++, all.map((m) => ({ ...m }))),
      cloudAllowed: () => true,
      getSettings: () => ({ autoStart: false, port, bind: 'localhost', apiKey: '', cors: false, idleUnloadMinutes: 0, defaultModelId: '', unknownModelFallback: true }),
      getLoadDefaults: () => ({ config: DEFAULT_LOAD_CONFIG, custom: false }),
      setLoadDefaults: async () => undefined,
      estimate: () => {
        throw new Error('not in this test')
      },
      gpus: () => {
        throw new Error('not in this test')
      },
      onStatus: () => undefined,
      onRequest: () => undefined
    })
    await server.start()
    try {
      reads = 0
      const body = (await (await fetch(`http://127.0.0.1:${port}/v1/models`)).json()) as { data: { id: string }[] }
      expect(body.data.map((m) => m.id)).toEqual(['one', 'A/same.gguf', 'B/same.gguf', 'A/big.gguf', 'openrouter/x/one', 'constructor'])
      expect(reads).toBe(1)
      expect(((await (await fetch(`http://127.0.0.1:${port}/v1/models/A%2Fbig.gguf`)).json()) as { id: string }).id).toBe('A/big.gguf')
    } finally {
      await server.stop()
    }
  })
})
