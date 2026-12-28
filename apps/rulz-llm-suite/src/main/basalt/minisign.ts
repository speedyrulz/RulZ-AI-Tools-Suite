// Checks minisign signatures (https://jedisct1.github.io/minisign/), which Basalt's releases carry for release.json.
// Electron's crypto has Ed25519 but not BLAKE2b-512, the hash minisign signs, so that hash is written out here (RFC 7693).
import { createPublicKey, verify } from 'node:crypto'

const IV = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n
]

const SIGMA = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0]
]

/** The columns, then the diagonals, that one round mixes. */
const LANES = [
  [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15],
  [0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]
]

const M64 = 0xffffffffffffffffn
const BLOCK = 128
const rotr = (x: bigint, n: bigint): bigint => ((x >> n) | (x << (64n - n))) & M64

/** BLAKE2b with 64 bytes of output and no key. For small inputs: it works with BigInt, which is slow. */
export function blake2b512(data: Uint8Array): Uint8Array {
  const h = [...IV]
  h[0] ^= 0x01010040n
  // An empty input still has one (zero) block.
  const blocks = Math.max(1, Math.ceil(data.length / BLOCK))
  for (let n = 0; n < blocks; n++) {
    const block = new Uint8Array(BLOCK)
    block.set(data.subarray(n * BLOCK, (n + 1) * BLOCK))
    const view = new DataView(block.buffer)
    const m = Array.from({ length: 16 }, (_, i) => view.getBigUint64(i * 8, true))
    const last = n === blocks - 1
    const v = [...h, ...IV]
    v[12] ^= BigInt(last ? data.length : (n + 1) * BLOCK)
    if (last) v[14] ^= M64
    for (let round = 0; round < 12; round++) {
      const s = SIGMA[round % 10]
      LANES.forEach(([a, b, c, d], i) => {
        v[a] = (v[a] + v[b] + m[s[2 * i]]) & M64
        v[d] = rotr(v[d] ^ v[a], 32n)
        v[c] = (v[c] + v[d]) & M64
        v[b] = rotr(v[b] ^ v[c], 24n)
        v[a] = (v[a] + v[b] + m[s[2 * i + 1]]) & M64
        v[d] = rotr(v[d] ^ v[a], 16n)
        v[c] = (v[c] + v[d]) & M64
        v[b] = rotr(v[b] ^ v[c], 63n)
      })
    }
    for (let i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8]
  }
  const out = new Uint8Array(64)
  const view = new DataView(out.buffer)
  h.forEach((x, i) => view.setBigUint64(i * 8, x, true))
  return out
}

/** The DER header of an Ed25519 public key (RFC 8410); the 32 key bytes follow. */
const SPKI_ED25519 = Buffer.from('302a300506032b6570032100', 'hex')
const TRUSTED = 'trusted comment: '

/** Base64 of exactly `bytes` bytes, or an error (Buffer.from skips what is not base64). */
function fixed(text: string, bytes: number, what: string): Buffer {
  const b = Buffer.from(text.trim(), 'base64')
  if (b.length !== bytes || b.toString('base64') !== text.trim()) throw new Error(`The ${what} is not in minisign's format.`)
  return b
}

/**
 * Checks `file` against the text of its .minisig file and a minisign public key (the one base64 line). Gives the trusted
 * comment, which is signed too. Throws a sentence when anything does not match.
 */
export function verifyMinisign(file: Uint8Array, signature: string, publicKey: string): string {
  const pk = fixed(publicKey, 42, 'public key')
  if (pk.toString('latin1', 0, 2) !== 'Ed') throw new Error("The public key is not in minisign's format.")
  const lines = signature.split(/\r?\n/)
  const comment = lines[2] ?? ''
  if (lines.length < 4 || !comment.startsWith(TRUSTED)) throw new Error("The signature is not in minisign's format.")
  const sig = fixed(lines[1], 74, 'signature')
  const global = fixed(lines[3], 64, 'signature')
  const algorithm = sig.toString('latin1', 0, 2)
  if (algorithm !== 'ED' && algorithm !== 'Ed') throw new Error('The signature uses an algorithm this app does not know.')
  if (!sig.subarray(2, 10).equals(pk.subarray(2, 10))) throw new Error('The signature was made with another key.')
  const key = createPublicKey({ key: Buffer.concat([SPKI_ED25519, pk.subarray(10)]), format: 'der', type: 'spki' })
  const ed = sig.subarray(10)
  // "ED" signs the hash of the file, the older "Ed" the file itself.
  if (!verify(null, algorithm === 'ED' ? blake2b512(file) : file, key, ed)) throw new Error('The signature does not match the file.')
  const trusted = comment.slice(TRUSTED.length)
  if (!verify(null, Buffer.concat([ed, Buffer.from(trusted, 'utf8')]), key, global)) throw new Error("The signature's comment was changed.")
  return trusted
}
