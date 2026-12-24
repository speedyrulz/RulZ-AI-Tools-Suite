// Regressions: names of split model files on a rental, and two keys saved at once.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { RemoteModelDef } from '@shared/remote'
import type { ModelEntry } from '@shared/types'
import { hubGet } from '../src/main/discover/hub'
import { fetchHfConfig } from '../src/main/models/inklingAdapter'
import { readHfArchitecture } from '../src/main/remote/hfArch'
import { fileList } from '../src/main/remote/models'
import { SshRentalOps } from '../src/main/remote/ops'
import { readTextFile, SecretStore } from '../src/main/remote/secrets'
import { VastApi } from '../src/main/remote/vastApi'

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
  /** A store on real files, as service.ts makes it. */
  const onDisk = (dir: string): SecretStore =>
    new SecretStore({
      available: () => true,
      encrypt: (t) => Buffer.from(t),
      decrypt: (d) => d.toString(),
      readFile: readTextFile,
      writeFile: async (p, data) => writeFileSync(p, JSON.stringify(data)),
      env: {},
      homedir: dir,
      join,
      filePath: join(dir, 'secrets.json')
    })

  it('changes nothing when the saved keys cannot be read, and goes on after a short lock', async () => {
    const files: Record<string, string> = {}
    let locked = 0
    const s = new SecretStore({
      available: () => true,
      encrypt: (t) => Buffer.from(t),
      decrypt: (d) => d.toString(),
      readFile: async (p) => {
        if (p === 'secrets.json' && locked-- > 0) throw Object.assign(new Error('EBUSY'), { code: 'EBUSY' })
        return files[p] ?? null
      },
      writeFile: async (p, data) => void (files[p] = JSON.stringify(data)),
      env: {},
      homedir: 'home',
      join: (...p) => p.join('/'),
      filePath: 'secrets.json'
    })
    await s.setVastKey('vast-key-123')
    locked = Infinity
    await expect(s.setHfToken('hf_token-123')).rejects.toThrow(/could not be read, so nothing was changed/)
    locked = 2
    expect((await s.vastKey())?.value).toBe('vast-key-123')
    locked = 2
    await s.setHfToken('hf_token-123')
    expect((await s.vastKey())?.value).toBe('vast-key-123')
    expect((await s.hfToken())?.value).toBe('hf_token-123')
  })

  it('reads a missing file as nothing saved, and reports one that cannot be read', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-secrets-'))
    try {
      const s = onDisk(dir)
      await s.setVastKey('vast-key-123')
      expect((await s.vastKey())?.value).toBe('vast-key-123')
      // A folder: reading it fails on every system.
      await expect(readTextFile(dir)).rejects.toThrow()
      expect(await readTextFile(join(dir, 'none'))).toBeNull()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('refuses a key that cannot be sent', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-secrets-'))
    try {
      const s = onDisk(dir)
      await expect(s.setVastKey('abc\u2026defsecret')).rejects.toThrow(/vast\.ai API key has characters/)
      await expect(s.setHfToken('hf_token-123\nsecond')).rejects.toThrow(/Hugging Face token has characters/)
      expect(await s.vastKey()).toBeNull()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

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

describe('a key with a line break or another odd character', () => {
  const token = 'hf_SECRETTOKEN\nsecondline'
  /** Hugging Face as a gated repository; like Node's fetch it refuses a header that cannot be sent, quoting it. */
  const gated = (async (_u: unknown, init?: RequestInit) => {
    const h = new Headers(init?.headers)
    return new Response(null, { status: h.get('authorization') ? 200 : 401 })
  }) as typeof fetch
  const messageOf = (p: Promise<unknown>): Promise<string> => p.then(() => 'no error', (e: Error) => e.message)

  it('is named as the problem and never quoted, wherever the token is used', async () => {
    const url = 'https://huggingface.co/a/b/resolve/main/m.gguf'
    const ops = new SshRentalOps({ fetch: gated } as unknown as ConstructorParameters<typeof SshRentalOps>[0])
    const texts = await Promise.all([
      messageOf(hubGet({ fetch: gated, token: async () => token }, url)),
      messageOf(readHfArchitecture(url, { token, fetch: gated })),
      messageOf(fetchHfConfig('a/b', gated, token)),
      messageOf(ops.headFile(url, token))
    ])
    for (const t of texts) {
      expect(t).toMatch(/Hugging Face token has characters that are not allowed/)
      expect(t).not.toContain('SECRET')
    }
  })

  it('is not reported as a lost connection to vast.ai', async () => {
    const fetch = vi.fn()
    for (const key of ['abc\ndef-secret-999', 'abc\u2026defsecret']) {
      await expect(new VastApi({ key: async () => key, fetch } as unknown as ConstructorParameters<typeof VastApi>[0]).currentUser()).rejects.toMatchObject({ kind: 'auth', definite: true, message: expect.stringMatching(/API key has characters/) })
    }
    expect(fetch).not.toHaveBeenCalled()
  })
})
