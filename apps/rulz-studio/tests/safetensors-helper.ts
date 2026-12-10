// Test helper: writes a small safetensors file (header only plus padding) and returns the header hash.
import { createHash } from 'node:crypto'
import { writeFileSync } from 'node:fs'

export function writeSafetensors(path: string, header: Record<string, unknown>): string {
  const json = Buffer.from(JSON.stringify(header))
  const len = Buffer.alloc(8)
  len.writeBigUInt64LE(BigInt(json.length), 0)
  writeFileSync(path, Buffer.concat([len, json, Buffer.alloc(16)]))
  return createHash('sha256').update(json).digest('hex')
}

/** A header whose tensors have the given names. */
export function headerOf(keys: string[], metadata?: Record<string, string>): Record<string, unknown> {
  const h: Record<string, unknown> = {}
  if (metadata) h.__metadata__ = metadata
  for (const k of keys) h[k] = { dtype: 'F16', shape: [1], data_offsets: [0, 2] }
  return h
}
