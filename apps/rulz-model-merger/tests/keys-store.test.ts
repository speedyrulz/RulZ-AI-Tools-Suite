import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { KeyStore, type KeyEncryption } from '../src/main/keys'

// Made-up values; a reversible fake stands in for Electron safeStorage.
const fakeEncryption = (available = true): KeyEncryption => ({
  isEncryptionAvailable: () => available,
  encryptString: (s) => Buffer.from(`enc:${s.split('').reverse().join('')}`),
  decryptString: (b) => b.toString().slice(4).split('').reverse().join('')
})

// Every store here gets a made-up home and an empty environment, so no test ever reads the real key files of this PC.
const isolatedStore = (dir: string, available = true): KeyStore => new KeyStore(dir, fakeEncryption(available), { home: join(dir, 'no-home'), env: {} })

function withDir(fn: (dir: string) => void): void {
  const dir = mkdtempSync(join(tmpdir(), 'rulz-keys-'))
  try {
    fn(dir)
  } finally {
    rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }
}

describe('encrypted keys', () => {
  it('round trips and imports only supported names', () => {
    withDir((dir) => {
      const store = isolatedStore(dir)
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
      const store = isolatedStore(dir)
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
      const store = isolatedStore(dir)
      store.set('VAST_API_KEY', 'vastvalue1234567')
      expect(JSON.stringify(store.status())).not.toContain('vastvalue1234567')
    })
  })

  it('refuses values with spaces or line breaks', () => {
    withDir((dir) => {
      const store = isolatedStore(dir)
      expect(() => store.set('HF_TOKEN', 'two words')).toThrow(/one line/)
      expect(() => store.set('HF_TOKEN', 'a\nb')).toThrow(/one line/)
      expect(() => store.set('NOPE' as never, 'x')).toThrow(/Invalid key/)
    })
  })

  it('refuses a key shorter than 16 characters and still stores one of 16', () => {
    withDir((dir) => {
      const store = isolatedStore(dir)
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
      const store = isolatedStore(dir, false)
      expect(() => store.set('HF_TOKEN', 'secret12secret12')).toThrow('Encryption is unavailable')
      expect(() => store.importEnv('HF_TOKEN=secret12secret12')).toThrow('Encryption is unavailable')
      expect(readdirSync(dir)).toEqual([])
      expect(store.status().encryptionAvailable).toBe(false)
    })
  })
})

// ---- fallback to the environment and the files on this PC (always a temporary home and a plain env object) ----

describe('keys from the environment or the files on this PC', () => {
  const OWN = 'own-store-key-0123456789'
  const ENV_TOKEN = 'env-token-0123456789ab'
  const ENV_OLD = 'env-old-name-0123456789'
  const FILE_TOKEN = 'file-token-0123456789a'
  const VAST_FILE = 'vast-file-key-0123456789'
  const VAST_OLD = 'vast-old-key-0123456789'
  const CIVITAI_FILE = 'civitai-file-token-0123'

  interface Ctx {
    home: string
    userData: string
    make: (env?: Record<string, string>) => KeyStore
    write: (relative: string, text: string) => string
  }
  function withHome(fn: (c: Ctx) => void): void {
    const root = mkdtempSync(join(tmpdir(), 'rulz-keys-pc-'))
    const home = join(root, 'home')
    const userData = join(root, 'userData')
    mkdirSync(home, { recursive: true })
    try {
      fn({
        home,
        userData,
        make: (env = {}) => new KeyStore(userData, fakeEncryption(), { home, env }),
        write: (relative, text) => {
          const path = join(home, ...relative.split('/'))
          mkdirSync(dirname(path), { recursive: true })
          writeFileSync(path, text)
          return path
        }
      })
    } finally {
      rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  }
  const hfFile = (c: Ctx, text = FILE_TOKEN): string => c.write('.cache/huggingface/token', text)

  it('with nothing set anywhere, nothing is set', () => {
    withHome((c) => {
      const s = c.make().status()
      expect(s.set).toEqual({ VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false })
      expect(s.from).toEqual({ VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null })
      expect(c.make().get('HF_TOKEN')).toBeNull()
    })
  })

  it("the app's own key wins over the environment and the file", () => {
    withHome((c) => {
      hfFile(c)
      const store = c.make({ HF_TOKEN: ENV_TOKEN })
      expect(store.status().from.HF_TOKEN).toBe('env')
      store.set('HF_TOKEN', OWN)
      expect(store.get('HF_TOKEN')).toBe(OWN)
      expect(store.status().from.HF_TOKEN).toBe('app')
      expect(store.status().envVar.HF_TOKEN).toBeNull()
    })
  })

  it('the environment beats the file, and HF_TOKEN beats HUGGING_FACE_HUB_TOKEN', () => {
    withHome((c) => {
      hfFile(c)
      expect(c.make().get('HF_TOKEN')).toBe(FILE_TOKEN)
      expect(c.make().status().from.HF_TOKEN).toBe('pc')
      const old = c.make({ HUGGING_FACE_HUB_TOKEN: ENV_OLD })
      expect(old.get('HF_TOKEN')).toBe(ENV_OLD)
      expect(old.status().envVar.HF_TOKEN).toBe('HUGGING_FACE_HUB_TOKEN')
      const both = c.make({ HF_TOKEN: ENV_TOKEN, HUGGING_FACE_HUB_TOKEN: ENV_OLD })
      expect(both.get('HF_TOKEN')).toBe(ENV_TOKEN)
      expect(both.status().envVar.HF_TOKEN).toBe('HF_TOKEN')
      // A blank variable is not a value; the value is trimmed.
      expect(c.make({ HF_TOKEN: '   ', HUGGING_FACE_HUB_TOKEN: `  ${ENV_OLD}  ` }).get('HF_TOKEN')).toBe(ENV_OLD)
      const vast = c.make({ VAST_API_KEY: VAST_FILE, CIVITAI_TOKEN: CIVITAI_FILE })
      expect(vast.get('VAST_API_KEY')).toBe(VAST_FILE)
      expect(vast.get('CIVITAI_TOKEN')).toBe(CIVITAI_FILE)
      expect(vast.status().from).toEqual({ VAST_API_KEY: 'env', HF_TOKEN: 'pc', CIVITAI_TOKEN: 'env' })
    })
  })

  it('finds the Hugging Face token file by huggingface_hub rules', () => {
    withHome((c) => {
      // default: ~/.cache/huggingface/token, text trimmed, a byte order mark ignored
      hfFile(c, `\uFEFF  ${FILE_TOKEN}\r\n`)
      expect(c.make().get('HF_TOKEN')).toBe(FILE_TOKEN)
      // XDG_CACHE_HOME moves the cache
      const xdg = c.write('xdg/huggingface/token', 'xdg-token-0123456789abc')
      expect(c.make({ XDG_CACHE_HOME: dirname(dirname(xdg)) }).get('HF_TOKEN')).toBe('xdg-token-0123456789abc')
      // HF_HOME is the huggingface folder itself, and beats XDG_CACHE_HOME
      const hfHome = c.write('hfhome/token', 'hfhome-token-0123456789a')
      expect(c.make({ HF_HOME: dirname(hfHome), XDG_CACHE_HOME: dirname(dirname(xdg)) }).get('HF_TOKEN')).toBe('hfhome-token-0123456789a')
      // HF_TOKEN_PATH beats both, and is the only file read when it is set (even a missing one)
      const direct = c.write('elsewhere/my-token.txt', 'direct-token-0123456789ab')
      expect(c.make({ HF_TOKEN_PATH: direct, HF_HOME: dirname(hfHome) }).get('HF_TOKEN')).toBe('direct-token-0123456789ab')
      expect(c.make({ HF_TOKEN_PATH: join(c.home, 'nope', 'token') }).get('HF_TOKEN')).toBeNull()
      // "~" and %VAR% are expanded (against the injected home and environment)
      expect(c.make({ HF_TOKEN_PATH: '~/elsewhere/my-token.txt' }).get('HF_TOKEN')).toBe('direct-token-0123456789ab')
      expect(c.make({ HF_TOKEN_PATH: '%WHERE%/my-token.txt', WHERE: dirname(direct) }).get('HF_TOKEN')).toBe('direct-token-0123456789ab')
      expect(c.make({ HF_HOME: '~/hfhome' }).get('HF_TOKEN')).toBe('hfhome-token-0123456789a')
    })
  })

  it('reads the vastai key file, and the first file that has any text decides', () => {
    withHome((c) => {
      c.write('.vast_api_key', `${VAST_OLD}\n`)
      expect(c.make().get('VAST_API_KEY')).toBe(VAST_OLD)
      c.write('.config/vastai/vast_api_key', `${VAST_FILE}\n`)
      expect(c.make().get('VAST_API_KEY')).toBe(VAST_FILE)
      expect(c.make().status().from.VAST_API_KEY).toBe('pc')
      // an empty (white space only) new file falls through to the old one
      c.write('.config/vastai/vast_api_key', ' \n')
      expect(c.make().get('VAST_API_KEY')).toBe(VAST_OLD)
      // a new file with a malformed text is the answer: not set, the old file is not tried
      c.write('.config/vastai/vast_api_key', 'two words\n')
      expect(c.make().get('VAST_API_KEY')).toBeNull()
      expect(c.make().status().set.VAST_API_KEY).toBe(false)
    })
  })

  it('an oversized first vast file has text, so it decides (not set) and the old file is not tried', () => {
    withHome((c) => {
      c.write('.vast_api_key', `${VAST_OLD}\n`)
      c.write('.config/vastai/vast_api_key', 'x'.repeat(70 * 1024))
      expect(c.make().get('VAST_API_KEY')).toBeNull()
      expect(c.make().status().set.VAST_API_KEY).toBe(false)
      // an oversized Hugging Face token file is not a token either
      hfFile(c, 'y'.repeat(70 * 1024))
      expect(c.make().get('HF_TOKEN')).toBeNull()
    })
  })

  it('reads the Civitai token from the JSON file only when it is a non-blank string', () => {
    withHome((c) => {
      c.write('.rulztrainer/civitai_token.json', JSON.stringify({ token: `  ${CIVITAI_FILE} ` }))
      expect(c.make().get('CIVITAI_TOKEN')).toBe(CIVITAI_FILE)
      expect(c.make().status().from.CIVITAI_TOKEN).toBe('pc')
      for (const bad of ['not json', '[]', '"just a string"', '{"token": 5}', '{"token": "   "}', '{"other": "x"}', '', '{"token": "has space"}']) {
        c.write('.rulztrainer/civitai_token.json', bad)
        expect(c.make().get('CIVITAI_TOKEN')).toBeNull()
        expect(c.make().status().set.CIVITAI_TOKEN).toBe(false)
      }
    })
  })

  it("a fallback value must be trimmed printable ASCII of 4 to 512 characters, else it is not set", () => {
    withHome((c) => {
      const bad = ['two words that are long', `${FILE_TOKEN}\n${FILE_TOKEN}`, 'x'.repeat(513), 'abc', 'tok\u00e9n-0123456789', `tab\there-0123456789`]
      for (const value of bad) {
        hfFile(c, value)
        c.write('.config/vastai/vast_api_key', value)
        c.write('.rulztrainer/civitai_token.json', JSON.stringify({ token: value }))
        const store = c.make({ CIVITAI_TOKEN: value.includes('\n') ? 'multi line' : value })
        for (const name of ['VAST_API_KEY', 'HF_TOKEN', 'CIVITAI_TOKEN'] as const) {
          expect(store.status().set[name]).toBe(false)
          expect(store.get(name)).toBeNull()
        }
      }
      // 4 and 512 characters pass (the app's own 16-character minimum is for saving only); under 4 cannot be masked
      hfFile(c, 'abcd')
      expect(c.make().get('HF_TOKEN')).toBe('abcd')
      hfFile(c, 'b'.repeat(512))
      expect(c.make().get('HF_TOKEN')).toBe('b'.repeat(512))
      expect(c.make({ VAST_API_KEY: 'vvvv' }).get('VAST_API_KEY')).toBe('vvvv')
      expect(c.make({ VAST_API_KEY: 'vvv' }).get('VAST_API_KEY')).toBeNull()
    })
  })

  it('an environment value that is set but malformed means not set: neither the next variable nor the file is tried', () => {
    withHome((c) => {
      hfFile(c)
      const bad = c.make({ HF_TOKEN: 'two words', HUGGING_FACE_HUB_TOKEN: ENV_OLD })
      expect(bad.get('HF_TOKEN')).toBeNull()
      expect(bad.status().set.HF_TOKEN).toBe(false)
      expect(bad.status().from.HF_TOKEN).toBeNull()
      // a blank variable is not set at all, so the next one and the file still count
      expect(c.make({ HF_TOKEN: '  ' }).get('HF_TOKEN')).toBe(FILE_TOKEN)
    })
  })

  it('expands HF_TOKEN_PATH and HF_HOME in one pass, as the launcher does', () => {
    withHome((c) => {
      const real = c.write('rooted-hf/token', 'rooted-token-0123456789')
      const root = dirname(dirname(real))
      // $TEST_ROOT-hf is one name (letters, digits, _ and -), not $TEST_ROOT followed by "-hf"
      expect(c.make({ HF_HOME: join('$TEST_ROOT-hf'), 'TEST_ROOT-hf': dirname(real), TEST_ROOT: join(root, 'wrong') }).get('HF_TOKEN')).toBe('rooted-token-0123456789')
      expect(c.make({ HF_HOME: '${TEST_ROOT}/rooted-hf', TEST_ROOT: root }).get('HF_TOKEN')).toBe('rooted-token-0123456789')
      expect(c.make({ HF_TOKEN_PATH: '%TEST_ROOT%\\rooted-hf\\token', TEST_ROOT: root }).get('HF_TOKEN')).toBe('rooted-token-0123456789')
      // variable names are not case-sensitive
      expect(c.make({ HF_HOME: '%test_root%/rooted-hf', TEST_ROOT: root }).get('HF_TOKEN')).toBe('rooted-token-0123456789')
      // one pass: a value that itself holds %NAME% is not expanded again
      expect(c.make({ HF_HOME: '%A%', A: '%B%', B: dirname(real) }).get('HF_TOKEN')).toBeNull()
      // an unknown variable stays as written
      expect(c.make({ HF_HOME: join(root, '$NOPE_NOT_SET', 'x') }).get('HF_TOKEN')).toBeNull()
      // HF_TOKEN_PATH is used as given (not trimmed), and a set HF_TOKEN_PATH beats HF_HOME
      expect(c.make({ HF_TOKEN_PATH: join(root, 'missing', 'token'), HF_HOME: dirname(real) }).get('HF_TOKEN')).toBeNull()
    })
  })

  it("a saved key that cannot be read is skipped and flagged, and what is used instead is reported the same way by status and get", () => {
    withHome((c) => {
      hfFile(c)
      const store = c.make()
      store.set('HF_TOKEN', OWN)
      store.set('CIVITAI_TOKEN', OWN)
      // no encryption on this PC any more: the saved keys are unreadable; the PC file and the environment take over
      const noEnc = new KeyStore(c.userData, fakeEncryption(false), { home: c.home, env: { CIVITAI_TOKEN: CIVITAI_FILE } })
      const s = noEnc.status()
      expect(s.appUnreadable).toEqual({ VAST_API_KEY: false, HF_TOKEN: true, CIVITAI_TOKEN: true })
      expect(s.from).toEqual({ VAST_API_KEY: null, HF_TOKEN: 'pc', CIVITAI_TOKEN: 'env' })
      expect(noEnc.get('HF_TOKEN')).toBe(FILE_TOKEN)
      expect(noEnc.get('CIVITAI_TOKEN')).toBe(CIVITAI_FILE)
      // a saved key that no longer decrypts, and nothing to use instead: not set, in both
      const broken = new KeyStore(c.userData, { ...fakeEncryption(), decryptString: () => { throw new Error('no') } }, { home: join(c.home, 'none'), env: {} })
      expect(broken.status().set).toEqual({ VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false })
      expect(broken.status().appUnreadable.HF_TOKEN).toBe(true)
      expect(broken.get('HF_TOKEN')).toBeNull()
      expect(broken.read('HF_TOKEN')).toEqual({ value: null, from: null, envVar: null, appUnreadable: true })
    })
  })

  it('read() gives the value and its source from one lookup', () => {
    withHome((c) => {
      hfFile(c)
      const store = c.make({ CIVITAI_TOKEN: CIVITAI_FILE })
      store.set('VAST_API_KEY', OWN)
      expect(store.read('VAST_API_KEY')).toEqual({ value: OWN, from: 'app', envVar: null, appUnreadable: false })
      expect(store.read('HF_TOKEN')).toEqual({ value: FILE_TOKEN, from: 'pc', envVar: null, appUnreadable: false })
      expect(store.read('CIVITAI_TOKEN')).toEqual({ value: CIVITAI_FILE, from: 'env', envVar: 'CIVITAI_TOKEN', appUnreadable: false })
    })
  })

  it('a saved key can be cleared without encryption, but not stored', () => {
    withHome((c) => {
      const store = c.make()
      store.set('HF_TOKEN', OWN)
      const noEnc = new KeyStore(c.userData, fakeEncryption(false), { home: c.home, env: {} })
      expect(() => noEnc.set('HF_TOKEN', OWN)).toThrow('Encryption is unavailable')
      expect(noEnc.status().appUnreadable.HF_TOKEN).toBe(true)
      expect(noEnc.set('HF_TOKEN', '').appUnreadable.HF_TOKEN).toBe(false)
    })
  })

  it('status() and get() agree for every source', () => {
    withHome((c) => {
      const names = ['VAST_API_KEY', 'HF_TOKEN', 'CIVITAI_TOKEN'] as const
      const agree = (store: KeyStore, expected: Array<'app' | 'env' | 'pc' | null>): void => {
        const s = store.status()
        names.forEach((n, i) => {
          const value = store.get(n)
          expect(s.set[n]).toBe(value !== null)
          expect(s.from[n]).toBe(expected[i])
          expect(s.set[n]).toBe(s.from[n] !== null)
        })
      }
      agree(c.make(), [null, null, null])
      agree(c.make({ VAST_API_KEY: VAST_FILE, HF_TOKEN: ENV_TOKEN, CIVITAI_TOKEN: CIVITAI_FILE }), ['env', 'env', 'env'])
      c.write('.config/vastai/vast_api_key', VAST_FILE)
      hfFile(c)
      c.write('.rulztrainer/civitai_token.json', JSON.stringify({ token: CIVITAI_FILE }))
      agree(c.make(), ['pc', 'pc', 'pc'])
      const mixed = c.make({ HF_TOKEN: ENV_TOKEN })
      mixed.set('CIVITAI_TOKEN', OWN)
      agree(mixed, ['pc', 'env', 'app'])
      mixed.set('CIVITAI_TOKEN', '')
      agree(mixed, ['pc', 'env', 'pc'])
    })
  })

  it('saving writes only the own store, and removing leaves the fallback in use', () => {
    withHome((c) => {
      const file = hfFile(c)
      const store = c.make()
      store.set('HF_TOKEN', OWN)
      expect(readFileSync(file, 'utf8')).toBe(FILE_TOKEN)
      expect(readdirSync(c.userData)).toEqual(['keys.json'])
      expect(readFileSync(join(c.userData, 'keys.json'), 'utf8')).not.toContain(FILE_TOKEN)
      store.set('HF_TOKEN', '')
      expect(store.get('HF_TOKEN')).toBe(FILE_TOKEN)
      expect(store.status().from.HF_TOKEN).toBe('pc')
      expect(readFileSync(file, 'utf8')).toBe(FILE_TOKEN)
    })
  })

  it('a fallback key needs no encryption to be read, and the status never holds a value', () => {
    withHome((c) => {
      hfFile(c)
      const store = new KeyStore(c.userData, fakeEncryption(false), { home: c.home, env: { VAST_API_KEY: VAST_FILE } })
      expect(store.get('HF_TOKEN')).toBe(FILE_TOKEN)
      expect(store.get('VAST_API_KEY')).toBe(VAST_FILE)
      const json = JSON.stringify(store.status())
      expect(json).not.toContain(FILE_TOKEN)
      expect(json).not.toContain(VAST_FILE)
    })
  })
})
