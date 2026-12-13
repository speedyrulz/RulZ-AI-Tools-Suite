// Review fix 5: the input store reads a PNG's claimed size from its IHDR chunk before decoding, so a small file that
// claims a huge picture is refused without the decoder ever allocating for it (phone uploads and the window alike).
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { INPUT_MAX_SIDE, type StudioSettings } from '../src/shared/types'
import { createInputStore, pngHeaderSize } from '../src/main/inputs'

/** Signature + an IHDR chunk claiming width x height (CRC not checked here) + a few bytes. */
function ihdrPng(width: number, height: number): Uint8Array {
  const b = new Uint8Array(40)
  b.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  const dv = new DataView(b.buffer)
  dv.setUint32(8, 13)
  b.set([0x49, 0x48, 0x44, 0x52], 12)
  dv.setUint32(16, width)
  dv.setUint32(20, height)
  return b
}

let root: string
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'studio-phone-inputs-'))
})
afterEach(() => rmSync(root, { recursive: true, force: true }))

describe('PNG size before decode', () => {
  it('reads the IHDR size, and nothing without an IHDR', () => {
    expect(pngHeaderSize(ihdrPng(60000, 70000))).toEqual({ width: 60000, height: 70000 })
    expect(pngHeaderSize(ihdrPng(1, 1).subarray(0, 20))).toBeNull()
    const noIhdr = ihdrPng(5, 5)
    noIhdr[12] = 0x41
    expect(pngHeaderSize(noIhdr)).toBeNull()
  })

  it('refuses a huge or empty claimed size without decoding, and decodes a normal one', async () => {
    const decodeImage = vi.fn((b: Uint8Array) => pngHeaderSize(b))
    const store = createInputStore({ getSettings: () => ({ libraryDir: join(root, 'lib') }) as StudioSettings, decodeImage, toPng: () => null, appDataDir: join(root, 'app') })
    await expect(store.add(ihdrPng(60000, 60000), 'image')).rejects.toThrow(`the longest side may be ${INPUT_MAX_SIDE} px`)
    await expect(store.add(ihdrPng(INPUT_MAX_SIDE + 1, 10), 'image')).rejects.toThrow(/too large/)
    await expect(store.add(ihdrPng(0, 10), 'image')).rejects.toThrow(/could not be read/)
    expect(decodeImage).not.toHaveBeenCalled()
    const ok = await store.add(ihdrPng(100, 50), 'image')
    expect(ok).toMatchObject({ width: 100, height: 50 })
    expect(decodeImage).toHaveBeenCalledTimes(1)
  })
})
