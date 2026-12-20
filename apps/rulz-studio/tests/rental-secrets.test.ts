// src/main/rental/secrets.ts: where the vast.ai key and the Hugging Face token come from, how they are kept and what may
// be seen of them. Adapted from apps/rulz-llm-suite/tests/remote-api.test.ts. All keys in here are made up, and no test
// reads the real environment or home folder.
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { inspect } from 'node:util'
import { describe, expect, it } from 'vitest'
import { SECRETS_FILE_NAME, SecretStore, storedSecrets, type SecretsDeps } from '../src/main/rental/secrets'

describe('SecretStore', () => {
  function store(over: Partial<SecretsDeps> = {}, files: Record<string, string> = {}): { s: SecretStore; written: unknown[]; files: Record<string, string> } {
    const written: unknown[] = []
    const deps: SecretsDeps = {
      available: () => true,
      encrypt: (p) => Buffer.from(`enc:${p}`),
      decrypt: (b) => b.toString().replace(/^enc:/, ''),
      readFile: async (p) => files[p] ?? null,
      writeFile: async (p, data) => {
        written.push(data)
        files[p] = JSON.stringify(data)
      },
      env: {},
      homedir: '/home/u',
      join: (...p) => p.join('/'),
      filePath: '/data/rental-secrets.json',
      ...over
    }
    return { s: new SecretStore(deps), written, files }
  }

  it('prefers a saved key, then the environment, then the CLI files', async () => {
    const t = store({ env: { VAST_API_KEY: 'envkey-1234567' } }, { '/home/u/.vast_api_key': 'filekey-1234567\n' })
    expect(await t.s.vastKey()).toEqual({ value: 'envkey-1234567', source: 'VAST_API_KEY environment variable' })
    await t.s.setVastKey('savedkey-12345')
    expect((await t.s.vastKey())?.source).toBe('saved in this app')
    await t.s.setVastKey('')
    expect((await t.s.vastKey())?.source).toBe('VAST_API_KEY environment variable')
    const f = store({ env: {} }, { '/home/u/.vast_api_key': 'filekey-1234567\n' })
    expect((await f.s.vastKey())?.value).toBe('filekey-1234567')
    const x = store({ env: { XDG_CONFIG_HOME: '/xdg' } }, { '/xdg/vastai/vast_api_key': 'xdgkey-1234567', '/home/u/.config/vastai/vast_api_key': 'other-1234567' })
    expect((await x.s.vastKey())?.value).toBe('xdgkey-1234567')
  })

  it('reads the Hugging Face token from HF_TOKEN, HF_HOME or the default cache', async () => {
    expect((await store({ env: { HF_TOKEN: 'hf_envtoken123' } }).s.hfToken())?.source).toBe('HF_TOKEN environment variable')
    expect((await store({ env: { HF_HOME: '/hf' } }, { '/hf/token': 'hf_homeToken1' }).s.hfToken())?.value).toBe('hf_homeToken1')
    expect((await store({}, { '/home/u/.cache/huggingface/token': 'hf_cacheTok12' }).s.hfToken())?.value).toBe('hf_cacheTok12')
    expect(await store().s.hfToken()).toBeNull()
  })

  it('refuses to save without encryption and never writes plain text', async () => {
    const t = store({ available: () => false })
    await expect(t.s.setVastKey('plainkey-12345')).rejects.toThrow(/encrypt/)
    expect(t.written).toHaveLength(0)
    const ok = store()
    await ok.s.setVastKey('savedkey-12345')
    expect(JSON.stringify(ok.written)).not.toContain('savedkey-12345')
    expect(ok.written[0]).toEqual({ vast: Buffer.from('enc:savedkey-12345').toString('base64') })
  })

  it('keeps the other secret when one is saved or forgotten', async () => {
    const t = store()
    await t.s.setVastKey('vastkey-123456')
    await t.s.setHfToken('hf_token-123456')
    await t.s.setVastKey('')
    expect(Object.keys(t.written.at(-1) as object)).toEqual(['hf'])
    expect((await t.s.hfToken())?.value).toBe('hf_token-123456')
  })

  it('scrubs every secret it has handed out, and other known long ones', async () => {
    const t = store({ env: { VAST_API_KEY: 'envkey-1234567', HF_TOKEN: 'hf_envtoken123' } }, { '/home/u/.vast_api_key': 'filekey-1234567' })
    await t.s.vastKey()
    await t.s.hfToken()
    expect(t.s.scrub('a envkey-1234567 b hf_envtoken123 c filekey-1234567 d short')).toBe('a *** b *** c *** d short')
    await t.s.setVastKey('savedkey-12345')
    expect(t.s.scrub('x savedkey-12345')).toBe('x ***')
  })

  it('tells the window only whether a key is set', async () => {
    const t = store({ env: { VAST_API_KEY: 'envkey-1234567' } })
    expect(await t.s.state()).toEqual({ vastKeySet: true, hfTokenSet: false })
    await t.s.setHfToken('hf_token-123456')
    expect(await t.s.state()).toEqual({ vastKeySet: true, hfTokenSet: true })
  })

  it('shows no key when the store itself is printed or turned into JSON', async () => {
    const t = store({ env: { VAST_API_KEY: 'envkey-1234567', HF_TOKEN: 'hf_envtoken123' } })
    await t.s.setVastKey('savedkey-12345')
    await t.s.state()
    for (const text of [inspect(t.s, { depth: 9 }), JSON.stringify(t.s)]) {
      for (const key of ['savedkey-12345', 'envkey-1234567', 'hf_envtoken123']) expect(text).not.toContain(key)
    }
  })

  it('does not repeat the key when the encryption fails', async () => {
    const t = store({
      encrypt: (p) => {
        throw new Error(`cannot encrypt ${p}`)
      }
    })
    const err = await t.s.setVastKey('savedkey-12345').catch((e: Error) => e)
    expect((err as Error).message).toBe('This PC could not encrypt the key, so it was not saved.')
    expect(t.written).toHaveLength(0)
  })

  it('keeps both when they are saved at the same time', async () => {
    const t = store()
    await Promise.all([t.s.setVastKey('vastkey-123456'), t.s.setHfToken('hf_token-123456')])
    expect(Object.keys(t.written.at(-1) as object).sort()).toEqual(['hf', 'vast'])
  })

  it('a key encrypted under another login counts as not saved', async () => {
    const t = store({
      decrypt: () => {
        throw new Error('no')
      }
    })
    await t.s.setVastKey('savedkey-12345')
    expect(await t.s.vastKey()).toBeNull()
  })
})

describe('storedSecrets', () => {
  it('keeps the encrypted keys in a file of its own in the user data folder and reads them back', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-secrets-'))
    try {
      // Stands in for Electron's safeStorage.
      const flip = (b: Buffer): Buffer => Buffer.from(b.map((x) => x ^ 0x5a))
      const safe = { isEncryptionAvailable: () => true, encryptString: (p: string) => flip(Buffer.from(p)), decryptString: (d: Buffer) => flip(d).toString() }
      const from = { env: {}, homedir: join(dir, 'home') }
      const userData = join(dir, 'RulZ Studio')
      const s = storedSecrets(safe, userData, from)
      expect(await s.state()).toEqual({ vastKeySet: false, hfTokenSet: false })
      await s.setVastKey(' vastkey-123456 \n')
      expect(SECRETS_FILE_NAME).toBe('rental-secrets.json')
      expect(readdirSync(userData)).toEqual(['rental-secrets.json'])
      expect(readFileSync(join(userData, SECRETS_FILE_NAME), 'utf8')).not.toContain('vastkey-123456')
      expect((await storedSecrets(safe, userData, from).vastKey())?.value).toBe('vastkey-123456')
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
