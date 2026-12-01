import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { KeyStore, type KeyEncryption } from '../src/main/keys'

// Made-up values; a reversible fake stands in for Electron safeStorage.
const fakeEncryption = (available = true): KeyEncryption => ({
  isEncryptionAvailable: () => available,
  encryptString: (s) => Buffer.from(`enc:${s.split('').reverse().join('')}`),
  decryptString: (b) => b.toString().slice(4).split('').reverse().join('')
})

function withDir(fn: (dir: string) => void): void {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-keys-'))
  try {
    fn(dir)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

describe('encrypted keys', () => {
  it('round trips and imports only supported names', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption())
      const r = store.importEnv('export VAST_API_KEY="abcdefghijklmnop"\nHF_TOKEN=hf_token_value_ok1\nOTHER=ignored\n# CIVITAI_TOKEN=x')
      expect(r.found.sort()).toEqual(['HF_TOKEN', 'VAST_API_KEY'])
      expect(store.get('VAST_API_KEY')).toBe('abcdefghijklmnop')
      expect(store.get('CIVITAI_TOKEN')).toBeNull()
      expect(store.status().set).toEqual({ VAST_API_KEY: true, HF_TOKEN: true, CIVITAI_TOKEN: false })
      const file = readFileSync(join(dir, 'keys.json'), 'utf8')
      expect(file).not.toContain('abcdefghijklmnop')
      expect(file).not.toContain('hf_token_value_ok1')
      expect(file).not.toContain('OTHER')
      // No temp file is left behind.
      expect(readdirSync(dir)).toEqual(['keys.json'])
    })
  })

  it('an empty value in a .env file never clears a stored key; set("") does', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption())
      store.set('HF_TOKEN', 'hf_stored_token_1')
      const r = store.importEnv('HF_TOKEN=\nVAST_API_KEY=""\n')
      expect(r.found).toEqual([])
      expect(store.get('HF_TOKEN')).toBe('hf_stored_token_1')
      store.set('HF_TOKEN', '')
      expect(store.get('HF_TOKEN')).toBeNull()
    })
  })

  it('the status never holds a value', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption())
      store.set('VAST_API_KEY', 'vastvalue1234567')
      expect(JSON.stringify(store.status())).not.toContain('vastvalue1234567')
    })
  })

  it('refuses values with spaces or line breaks', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption())
      expect(() => store.set('HF_TOKEN', 'two words')).toThrow(/one line/)
      expect(() => store.set('HF_TOKEN', 'a\nb')).toThrow(/one line/)
      expect(() => store.set('NOPE' as never, 'x')).toThrow(/Invalid key/)
    })
  })

  it('refuses a key shorter than 16 characters and still stores one of 16', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption())
      expect(() => store.set('VAST_API_KEY', 'a'.repeat(15))).toThrow(/at least 16 characters/)
      expect(() => store.importEnv('HF_TOKEN=short-key\nVAST_API_KEY=abcdefghijklmnop')).toThrow(/HF_TOKEN must be at least 16/)
      expect(readdirSync(dir)).toEqual([])
      store.set('CIVITAI_TOKEN', 'c'.repeat(16))
      expect(store.get('CIVITAI_TOKEN')).toBe('c'.repeat(16))
      store.set('CIVITAI_TOKEN', '')
      expect(store.get('CIVITAI_TOKEN')).toBeNull()
    })
  })

  it('refuses to write without encryption, and stores nothing', () => {
    withDir((dir) => {
      const store = new KeyStore(dir, fakeEncryption(false))
      expect(() => store.set('HF_TOKEN', 'secret12secret12')).toThrow('Encryption is unavailable')
      expect(() => store.importEnv('HF_TOKEN=secret12secret12')).toThrow('Encryption is unavailable')
      expect(readdirSync(dir)).toEqual([])
      expect(store.status().encryptionAvailable).toBe(false)
    })
  })
})
