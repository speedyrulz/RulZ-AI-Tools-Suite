// The signature check of Basalt's release.json (src/main/basalt/minisign.ts), against the real file of v0.11.0, and what
// the app takes from such a file (src/main/basalt/install.ts).
import { createHash, generateKeyPairSync, sign, type KeyObject } from 'node:crypto'
import { describe, expect, it } from 'vitest'
import { assetUrl, explain, folderOf, isNewer, isVersionFolder, newestRelease, parseRelease } from '../src/main/basalt/install'
import { blake2b512, verifyMinisign } from '../src/main/basalt/minisign'
import { RELEASE_JSON, RELEASE_MINISIG } from './helpers/basaltRelease'

const KEY = 'RWRhA2IaIZdjqpYwsI09d0kn79OedZqql6BE0BIpxuM49IRvLdET+a65'
const file = Buffer.from(RELEASE_JSON)

describe('BLAKE2b-512', () => {
  it('gives the same as Node, also around the block size', () => {
    for (const n of [0, 1, 111, 112, 127, 128, 129, 255, 256, 257, 1098, 4096]) {
      const data = Buffer.from(Array.from({ length: n }, (_, i) => (i * 31 + n) & 0xff))
      expect(Buffer.from(blake2b512(data)).toString('hex'), `${n} bytes`).toBe(createHash('blake2b512').update(data).digest('hex'))
    }
  })
})

describe('minisign', () => {
  it('accepts the real release and gives its trusted comment', () => {
    expect(verifyMinisign(file, RELEASE_MINISIG, KEY)).toBe('basalt v0.11.0')
    expect(verifyMinisign(file, RELEASE_MINISIG.replace(/\n/g, '\r\n'), KEY)).toBe('basalt v0.11.0')
  })

  it('refuses a changed file, comment, signature or key', () => {
    const changed = Buffer.from(file)
    changed[40] ^= 1
    expect(() => verifyMinisign(changed, RELEASE_MINISIG, KEY)).toThrow('does not match the file')
    expect(() => verifyMinisign(file, RELEASE_MINISIG.replace('basalt v0.11.0', 'basalt v0.12.0'), KEY)).toThrow('comment was changed')
    const lines = RELEASE_MINISIG.split('\n')
    const other = Buffer.from(lines[1], 'base64')
    other[20] ^= 1
    expect(() => verifyMinisign(file, [lines[0], other.toString('base64'), ...lines.slice(2)].join('\n'), KEY)).toThrow('does not match the file')
    const otherId = Buffer.from(KEY, 'base64')
    otherId[3] ^= 1
    expect(() => verifyMinisign(file, RELEASE_MINISIG, otherId.toString('base64'))).toThrow('another key')
    expect(() => verifyMinisign(file, '', KEY)).toThrow('format')
    expect(() => verifyMinisign(file, 'Not Found', KEY)).toThrow('format')
    expect(() => verifyMinisign(file, lines.slice(0, 2).join('\n'), KEY)).toThrow('format')
  })

  describe('with a key made here', () => {
    const { publicKey, privateKey } = generateKeyPairSync('ed25519')
    const id = Buffer.from('0102030405060708', 'hex')
    const mine = Buffer.concat([Buffer.from('Ed'), id, publicKey.export({ format: 'der', type: 'spki' }).subarray(-32)]).toString('base64')
    const signed = (algorithm: string, message: Uint8Array, key: KeyObject = privateKey): string => {
      const s = sign(null, message, key)
      const comment = 'timestamp:1'
      return ['untrusted comment: x', Buffer.concat([Buffer.from(algorithm), id, s]).toString('base64'), `trusted comment: ${comment}`, sign(null, Buffer.concat([s, Buffer.from(comment)]), key).toString('base64'), ''].join('\n')
    }

    it('takes signatures of the file itself (the older "Ed") and of its hash ("ED"), and mixes them up for nobody', () => {
      expect(verifyMinisign(file, signed('Ed', file), mine)).toBe('timestamp:1')
      expect(verifyMinisign(file, signed('ED', blake2b512(file)), mine)).toBe('timestamp:1')
      expect(() => verifyMinisign(file, signed('ED', file), mine)).toThrow('does not match')
      expect(() => verifyMinisign(file, signed('XX', file), mine)).toThrow('algorithm')
    })

    it('refuses a signature of someone else that claims the same key id', () => {
      expect(() => verifyMinisign(file, signed('Ed', file, generateKeyPairSync('ed25519').privateKey), mine)).toThrow('does not match')
    })
  })
})

describe('release.json', () => {
  const doc = JSON.parse(RELEASE_JSON) as { assets: Record<string, unknown>[] } & Record<string, unknown>
  const win = doc.assets.find((a) => a.platform === 'windows-x64')!
  const changed = (top: Record<string, unknown>, asset: Record<string, unknown> = {}): string => JSON.stringify({ ...doc, assets: [{ ...win, ...asset }], ...top })

  it('gives the Windows build of the real release', () => {
    const r = parseRelease(RELEASE_JSON)
    expect(r).toEqual({
      version: '0.11.0',
      tag: 'v0.11.0',
      minDriver: '580',
      asset: { name: 'basalt-v0.11.0-windows-x64.zip', size: 106434979, sha256: '9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65' }
    })
    expect(assetUrl('jesdga95/basalt', r)).toBe('https://github.com/jesdga95/basalt/releases/download/v0.11.0/basalt-v0.11.0-windows-x64.zip')
    expect(folderOf(r)).toBe('0.11.0-9858b530')
    expect(isVersionFolder(folderOf(r))).toBe(true)
    expect(isVersionFolder('..\\0.11.0-9858b530')).toBe(false)
  })

  it.each([
    ['a name with a folder in it', changed({}, { name: '..\\..\\evil.zip' })],
    ['a name that goes up', changed({}, { name: 'a/../b.zip' })],
    ['a name with dots that go up', changed({}, { name: 'a..b.zip' })],
    ['another kind of file', changed({}, { name: 'basalt.exe' })],
    ['a tag with a folder in it', changed({ tag: 'v1/../../other' })],
    ['a version that is a path', changed({ version: '1.0.0/..' })],
    ['a version that is no text', changed({ version: 11 })],
    ['no checksum', changed({}, { sha256: '' })],
    ['a size that is no number', changed({}, { size: '5' })],
    ['a size of nothing', changed({}, { size: 0 })],
    ['no list of files', changed({ assets: 'x' })],
    ['no JSON', '<html>'],
    ['JSON that is no object', 'null']
  ])('is refused with %s', (_what, json) => {
    expect(() => parseRelease(json)).toThrow('cannot be read')
  })

  it('says what is wrong with a release for later versions of the app, and one without Windows', () => {
    expect(() => parseRelease(changed({ schema: 2 }))).toThrow('Update LLM Suite')
    expect(() => parseRelease(changed({}, { cuda_version: '14.0.1' }))).toThrow('needs CUDA 14.0.1')
    expect(() => parseRelease(changed({}, { platform: 'linux-x64' }))).toThrow('no build for Windows')
  })
})

describe('versions', () => {
  it('compares them as numbers, with a test version before the version itself', () => {
    expect(isNewer('0.11.0', '0.9.9')).toBe(true)
    expect(isNewer('0.11.1', '0.11.0')).toBe(true)
    expect(isNewer('0.11.0', '0.11.0')).toBe(false)
    expect(isNewer('0.9.0', '0.11.0')).toBe(false)
    expect(isNewer('1.0.0', '1.0.0-rc2')).toBe(true)
    expect(isNewer('1.0.0-rc2', '1.0.0')).toBe(false)
    expect(isNewer('1.0.0-rc10', '1.0.0-rc2')).toBe(true)
  })
})

describe('asking GitHub for the newest release', () => {
  const serve = (files: Record<string, string | number>): { asked: string[]; fetch: typeof fetch } => {
    const asked: string[] = []
    return {
      asked,
      fetch: (async (url: string) => {
        asked.push(url)
        const f = files[url.split('/').pop()!] ?? 404
        return typeof f === 'number' ? new Response('no', { status: f }) : new Response(f)
      }) as unknown as typeof fetch
    }
  }

  it('checks the signature where the key is known, however the name is written', async () => {
    const ok = serve({ 'release.json': RELEASE_JSON, 'release.json.minisig': RELEASE_MINISIG })
    expect((await newestRelease('Jesdga95/Basalt', ok.fetch)).version).toBe('0.11.0')
    expect(ok.asked.every((u) => u.startsWith('https://github.com/Jesdga95/Basalt/releases/latest/download/release.json'))).toBe(true)
    const swapped = serve({ 'release.json': RELEASE_JSON.replace('9858b530', '00000000'), 'release.json.minisig': RELEASE_MINISIG })
    await expect(newestRelease('jesdga95/basalt', swapped.fetch)).rejects.toThrow('not signed with the key')
    await expect(newestRelease('jesdga95/basalt', serve({ 'release.json': RELEASE_JSON }).fetch)).rejects.toThrow('It has no signature')
  })

  it('takes a release of another repository without one', async () => {
    const s = serve({ 'release.json': RELEASE_JSON })
    expect((await newestRelease('someone/basalt', s.fetch)).tag).toBe('v0.11.0')
    expect(s.asked).toHaveLength(1)
    await expect(newestRelease('someone/basalt', serve({}).fetch)).rejects.toThrow('has no release that LLM Suite can install')
    await expect(newestRelease('../evil', s.fetch)).rejects.toThrow('not a GitHub repository')
    expect(s.asked).toHaveLength(1)
  })

  it('says in a sentence that there is no connection', async () => {
    const offline = (async () => {
      throw Object.assign(new TypeError('fetch failed'), { cause: Object.assign(new Error('getaddrinfo ENOTFOUND github.com'), { code: 'ENOTFOUND' }) })
    }) as unknown as typeof fetch
    await expect(newestRelease('jesdga95/basalt', offline)).rejects.toThrow('The list of Basalt releases could not be downloaded: no connection to github.com (ENOTFOUND). Check the internet connection and any proxy or firewall, then try again.')
    await expect(newestRelease('jesdga95/basalt', serve({ 'release.json': 503, 'release.json.minisig': 503 }).fetch)).rejects.toThrow('GitHub answered 503.')
    expect(explain(Object.assign(new Error('write'), { code: 'ENOSPC' }), 'cuBLAS', 'x').message).toContain('disk')
  })
})
