// Regressions: names of split model files on a rental, and two keys saved at once.
import { describe, expect, it } from 'vitest'
import type { RemoteModelDef } from '@shared/remote'
import type { ModelEntry } from '@shared/types'
import { fileList } from '../src/main/remote/models'
import { SecretStore } from '../src/main/remote/secrets'

describe('fileList', () => {
  it('keeps the parts of a split model with a name in another script loadable', () => {
    const parts = ['C:\\LLM\\模型-00001-of-00002.gguf', 'C:\\LLM\\模型-00002-of-00002.gguf']
    const model: ModelEntry = { id: 'x', name: 'x', folder: '', path: parts[0], files: parts, sizeBytes: 2, info: null, modifiedAt: 1 }
    const def: RemoteModelDef = { id: 'vast/x', name: 'x', source: { kind: 'local', modelId: 'x' }, createdAt: 1 }
    const names = fileList(def, { getModel: () => model, localSize: () => 1 }).map((f) => f.name)
    // llama.cpp finds the other parts as <prefix>-0000N-of-0000M.gguf and refuses a first part without a prefix.
    const m = names.map((n) => /^(.+)-(\d{5})-of-00002\.gguf$/.exec(n))
    expect(m.map((x) => x?.[2])).toEqual(['00001', '00002'])
    expect(m[0]![1]).toBe(m[1]![1])
  })
})

describe('SecretStore', () => {
  it('keeps both the vast.ai key and the Hugging Face token when they are saved at the same time', async () => {
    let file: string | null = null
    const s = new SecretStore({
      available: () => true,
      encrypt: (t) => Buffer.from(t),
      decrypt: (d) => d.toString(),
      readFile: async (p) => (p === 'secrets.json' ? file : null),
      writeFile: async (_p, data) => {
        await Promise.resolve()
        file = JSON.stringify(data)
      },
      env: {},
      homedir: 'home',
      join: (...p) => p.join('/'),
      filePath: 'secrets.json'
    })
    await Promise.all([s.setVastKey('vast-key-123'), s.setHfToken('hf_token-123')])
    expect((await s.vastKey())?.value).toBe('vast-key-123')
    expect((await s.hfToken())?.value).toBe('hf_token-123')
  })
})
