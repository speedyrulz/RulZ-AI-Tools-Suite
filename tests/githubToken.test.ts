import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { checkTokenFormat, GitHubTokenStore, type Cipher } from '../src/main/githubToken'

const TOKEN = 'tok_SECRET_123'
const NO_ENCRYPTION = "Windows encryption isn't available, so the token can't be stored safely. It was not saved."
const BAD_FORMAT = "That doesn't look like a GitHub token: it has spaces or unusual characters."

const reverse = (s: string): string => [...s].reverse().join('')

/** Stands in for safeStorage: the bytes of the reversed text (the file then holds its base64). */
function fakeCipher(opts: { available?: boolean; decrypt?: (b: Buffer) => string } = {}): Cipher {
  return {
    isEncryptionAvailable: () => opts.available ?? true,
    encryptString: (s) => Buffer.from(reverse(s), 'utf8'),
    decryptString: opts.decrypt ?? ((b) => reverse(b.toString('utf8')))
  }
}

let dir: string
let file: string

beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-token-'))
  file = join(dir, 'github-token.json')
})

afterEach(async () => {
  await rm(dir, { recursive: true, force: true })
})

describe('GitHubTokenStore', () => {
  it('saves the token encrypted and reads it back', async () => {
    await new GitHubTokenStore(file, fakeCipher()).save(TOKEN)
    expect(await new GitHubTokenStore(file, fakeCipher()).load()).toEqual({ token: TOKEN, unreadable: false })

    const text = await readFile(file, 'utf8')
    expect(JSON.parse(text)).toEqual({ version: 1, encrypted: Buffer.from(reverse(TOKEN), 'utf8').toString('base64') })
    expect(text).not.toContain(TOKEN)
    expect(text).not.toContain(Buffer.from(TOKEN, 'utf8').toString('base64'))
    // Written atomically: no temporary file left behind.
    expect(await readdir(dir)).toEqual(['github-token.json'])
  })

  it('writes nothing when Windows encryption is not available', async () => {
    await expect(new GitHubTokenStore(file, fakeCipher({ available: false })).save(TOKEN)).rejects.toThrow(NO_ENCRYPTION)
    expect(await readdir(dir)).toEqual([])
  })

  it('has no token and nothing unreadable when the file is missing', async () => {
    expect(await new GitHubTokenStore(file, fakeCipher()).load()).toEqual({ token: null, unreadable: false })
  })

  it('calls a damaged or foreign file unreadable, without throwing', async () => {
    const enc = (s: string): string => Buffer.from(reverse(s), 'utf8').toString('base64')
    const bad = [
      'not json {',
      '',
      'null',
      '[]',
      '"text"',
      '{}',
      JSON.stringify({ version: 2, encrypted: enc(TOKEN) }),
      JSON.stringify({ version: 1 }),
      JSON.stringify({ version: 1, encrypted: 5 }),
      JSON.stringify({ version: 1, encrypted: '' }),
      // Decrypts to something that is not a token.
      JSON.stringify({ version: 1, encrypted: enc('two words') }),
      JSON.stringify({ version: 1, encrypted: enc('') })
    ]
    for (const text of bad) {
      await writeFile(file, text, 'utf8')
      expect(await new GitHubTokenStore(file, fakeCipher()).load(), text).toEqual({ token: null, unreadable: true })
    }

    // Saved under another Windows account: decrypting fails.
    await writeFile(file, JSON.stringify({ version: 1, encrypted: enc(TOKEN) }), 'utf8')
    const foreign = fakeCipher({
      decrypt: () => {
        throw new Error('Error while decrypting the ciphertext provided to safeStorage.decryptString.')
      }
    })
    expect(await new GitHubTokenStore(file, foreign).load()).toEqual({ token: null, unreadable: true })
  })

  it('clear removes the file, and is fine when there is none', async () => {
    const store = new GitHubTokenStore(file, fakeCipher())
    await store.save(TOKEN)
    await store.clear()
    expect(await readdir(dir)).toEqual([])
    await expect(store.clear()).resolves.toBeUndefined()
    expect(await store.load()).toEqual({ token: null, unreadable: false })
  })

  it('a save and a removal right after it end with no file', async () => {
    const store = new GitHubTokenStore(file, fakeCipher())
    await Promise.all([store.save(TOKEN), store.clear()])
    expect(await readdir(dir)).toEqual([])
  })
})

describe('checkTokenFormat', () => {
  it('asks for a token when there is none', () => {
    expect(checkTokenFormat('')).toEqual({ error: 'Paste a token first.' })
    expect(checkTokenFormat('   ')).toEqual({ error: 'Paste a token first.' })
  })

  it('refuses spaces, control characters, non-ASCII and anything over 255 characters', () => {
    const tab = String.fromCharCode(9)
    const newline = String.fromCharCode(10)
    const eAcute = String.fromCharCode(0xe9)
    for (const raw of ['ghp_abc def', `ghp_abc${tab}def`, `ghp_abc${newline}def`, `ghp_t${eAcute}st`, `ghp_${String.fromCharCode(0x7f)}`, 'a'.repeat(256)]) {
      expect(checkTokenFormat(raw)).toEqual({ error: BAD_FORMAT })
    }
  })

  it('takes any kind of token, trimmed', () => {
    expect(checkTokenFormat(`  ${TOKEN}  `)).toEqual({ token: TOKEN })
    expect(checkTokenFormat(`${String.fromCharCode(10)}ghp_abc123${String.fromCharCode(13, 10)}`)).toEqual({ token: 'ghp_abc123' })
    for (const t of ['github_pat_11ABCDEFG_xyz', 'ghp_abc', 'gho_abc', 'a'.repeat(255), '!~']) {
      expect(checkTokenFormat(t)).toEqual({ token: t })
    }
  })

  it('never echoes the token in its message', () => {
    const r = checkTokenFormat(`${TOKEN} extra`)
    expect('error' in r && r.error).not.toContain(TOKEN)
  })
})
