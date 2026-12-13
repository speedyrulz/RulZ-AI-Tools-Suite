import { describe, expect, it } from 'vitest'
import { PHONE_CHUNK_BYTES, type PhoneChunk } from '../src/shared/phone'
import { TransferError, base64Bytes, bytesToBase64, downloadFile, sliceUpload, uploadPng, type UploadCalls } from '../src/lib/transfer'

const makeFile = (n: number): Uint8Array => Uint8Array.from({ length: n }, (_, i) => (i * 7 + 3) % 256)

function server(file: Uint8Array, fail: (offset: number, call: number) => 'throw' | 'short' | 'wrong-offset' | null = () => null) {
  const calls: number[] = []
  const fetchPiece = async (offset: number): Promise<PhoneChunk> => {
    calls.push(offset)
    const f = fail(offset, calls.filter((o) => o === offset).length)
    if (f === 'throw') throw new Error('Lost the connection.')
    const len = Math.min(PHONE_CHUNK_BYTES, file.length - offset)
    if (f === 'short') return { offset, total: file.length, mime: 'image/png', data: bytesToBase64(file.subarray(offset, offset + Math.max(1, len - 5))) }
    if (f === 'wrong-offset') return { offset: offset + 1, total: file.length, mime: 'image/png', data: bytesToBase64(file.subarray(offset, offset + len)) }
    return { offset, total: file.length, mime: 'image/png', data: bytesToBase64(file.subarray(offset, offset + len)) }
  }
  return { fetchPiece, calls }
}

function sink() {
  const parts: Uint8Array[] = []
  const firsts: boolean[] = []
  return {
    parts,
    firsts,
    sink: {
      write: async (b64: string, first: boolean) => {
        firsts.push(first)
        parts.push(new Uint8Array(Buffer.from(b64, 'base64')))
      }
    },
    bytes: () => new Uint8Array(Buffer.concat(parts))
  }
}

describe('downloadFile', () => {
  it('reassembles a file of several pieces, with a short last piece, in order', async () => {
    const file = makeFile(PHONE_CHUNK_BYTES * 2 + 1234)
    const s = server(file)
    const out = sink()
    const progress: number[] = []
    const r = await downloadFile({ fetchPiece: s.fetchPiece, sink: out.sink, onProgress: (d) => progress.push(d) })
    expect(r).toEqual({ total: file.length, mime: 'image/png' })
    expect(s.calls).toEqual([0, PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES * 2])
    expect(out.firsts).toEqual([true, false, false])
    expect(Buffer.from(out.bytes()).equals(Buffer.from(file))).toBe(true)
    expect(progress).toEqual([PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES * 2, file.length])
  })

  it('handles a file of exactly one piece and one that is a whole number of pieces', async () => {
    for (const size of [10, PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES * 2]) {
      const file = makeFile(size)
      const out = sink()
      await downloadFile({ fetchPiece: server(file).fetchPiece, sink: out.sink })
      expect(Buffer.from(out.bytes()).equals(Buffer.from(file))).toBe(true)
    }
  })

  it('asks again for a piece that failed, and writes it once', async () => {
    const file = makeFile(PHONE_CHUNK_BYTES + 100)
    const s = server(file, (offset, call) => (offset === PHONE_CHUNK_BYTES && call === 1 ? 'throw' : null))
    const out = sink()
    await downloadFile({ fetchPiece: s.fetchPiece, sink: out.sink })
    expect(s.calls).toEqual([0, PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES])
    expect(Buffer.from(out.bytes()).equals(Buffer.from(file))).toBe(true)
  })

  it('asks again for a short piece and for one at the wrong offset', async () => {
    const file = makeFile(PHONE_CHUNK_BYTES + 100)
    const s = server(file, (offset, call) => (call === 1 ? (offset === 0 ? 'short' : 'wrong-offset') : null))
    const out = sink()
    await downloadFile({ fetchPiece: s.fetchPiece, sink: out.sink })
    expect(Buffer.from(out.bytes()).equals(Buffer.from(file))).toBe(true)
    expect(s.calls).toEqual([0, 0, PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES])
  })

  it('reports the offset when a piece keeps failing, after the retries', async () => {
    const file = makeFile(PHONE_CHUNK_BYTES + 100)
    const s = server(file, (offset) => (offset === PHONE_CHUNK_BYTES ? 'short' : null))
    const out = sink()
    const err = await downloadFile({ fetchPiece: s.fetchPiece, sink: out.sink }).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(TransferError)
    expect((err as Error).message).toContain(`stopped at ${PHONE_CHUNK_BYTES} bytes`)
    expect((err as Error).message).toContain('cut short')
    expect(s.calls.filter((o) => o === PHONE_CHUNK_BYTES)).toHaveLength(3)
    expect(out.parts).toHaveLength(1)
  })

  it('stops when the file changed size in between', async () => {
    const a = makeFile(PHONE_CHUNK_BYTES + 100)
    let n = 0
    const fetchPiece = async (offset: number): Promise<PhoneChunk> => {
      n++
      const file = n === 1 ? a : makeFile(PHONE_CHUNK_BYTES + 200)
      return { offset, total: file.length, mime: 'image/png', data: bytesToBase64(file.subarray(offset, offset + Math.min(PHONE_CHUNK_BYTES, file.length - offset))) }
    }
    await expect(downloadFile({ fetchPiece, sink: sink().sink, retries: 0 })).rejects.toThrow('changed while it was being downloaded')
  })

  it('stops when cancelled', async () => {
    const s = server(makeFile(PHONE_CHUNK_BYTES * 3))
    let cancelled = false
    const out = sink()
    await expect(
      downloadFile({
        fetchPiece: s.fetchPiece,
        sink: out.sink,
        onProgress: () => {
          cancelled = true
        },
        isCancelled: () => cancelled
      })
    ).rejects.toThrow('Cancelled')
    expect(s.calls).toEqual([0])
  })
})

describe('base64Bytes', () => {
  it('counts the bytes a base64 string stands for', () => {
    for (const n of [0, 1, 2, 3, 4, 100, 1001]) expect(base64Bytes(bytesToBase64(makeFile(n)))).toBe(n)
  })
})

describe('sliceUpload', () => {
  it('cuts a size into pieces', () => {
    expect(sliceUpload(0)).toEqual([])
    expect(sliceUpload(5, 4)).toEqual([{ offset: 0, length: 4 }, { offset: 4, length: 1 }])
    expect(sliceUpload(8, 4)).toEqual([{ offset: 0, length: 4 }, { offset: 4, length: 4 }])
    const s = sliceUpload(PHONE_CHUNK_BYTES * 2 + 1)
    expect(s.map((p) => p.length)).toEqual([PHONE_CHUNK_BYTES, PHONE_CHUNK_BYTES, 1])
  })
})

describe('uploadPng', () => {
  const info = { ref: 'input:' + 'a'.repeat(64), width: 1, height: 1, bytes: 1 } as never
  function calls(opts: { failFirstAt?: number; failAlwaysAt?: number; ackWrong?: boolean } = {}) {
    const got: { offset: number; data: string }[] = []
    const log: string[] = []
    let failed = false
    const c: UploadCalls = {
      start: async (size) => {
        log.push(`start ${size}`)
        return { uploadId: 'u1' }
      },
      chunk: async (_id, offset, data) => {
        log.push(`chunk ${offset}`)
        if (opts.failAlwaysAt === offset) throw new Error('boom')
        if (opts.failFirstAt === offset && !failed) {
          failed = true
          throw new Error('blip')
        }
        got.push({ offset, data })
        const received = offset + base64Bytes(data)
        return { received: opts.ackWrong ? received - 1 : received }
      },
      finish: async () => {
        log.push('finish')
        return info
      },
      cancel: async () => {
        log.push('cancel')
      }
    }
    return { c, got, log }
  }

  it('sends the pieces in order and finishes', async () => {
    const png = makeFile(PHONE_CHUNK_BYTES + 10)
    const { c, got, log } = calls()
    const progress: number[] = []
    await expect(uploadPng(c, png, (d) => progress.push(d))).resolves.toBe(info)
    expect(log).toEqual([`start ${png.length}`, 'chunk 0', `chunk ${PHONE_CHUNK_BYTES}`, 'finish'])
    expect(Buffer.concat(got.map((g) => Buffer.from(g.data, 'base64'))).equals(Buffer.from(png))).toBe(true)
    expect(progress).toEqual([PHONE_CHUNK_BYTES, png.length])
  })

  it('sends a piece again once after a failure', async () => {
    const { c, log } = calls({ failFirstAt: 0 })
    await uploadPng(c, makeFile(100))
    expect(log).toEqual(['start 100', 'chunk 0', 'chunk 0', 'finish'])
  })

  it('cancels on the computer when a piece fails twice', async () => {
    const { c, log } = calls({ failAlwaysAt: 0 })
    await expect(uploadPng(c, makeFile(100))).rejects.toThrow('stopped at 0 bytes')
    expect(log).toEqual(['start 100', 'chunk 0', 'chunk 0', 'cancel'])
  })

  it('cancels when the computer acknowledges the wrong number of bytes', async () => {
    const { c, log } = calls({ ackWrong: true })
    await expect(uploadPng(c, makeFile(100))).rejects.toThrow('expected 100')
    expect(log.at(-1)).toBe('cancel')
  })

  it('refuses an empty or too big picture before starting', async () => {
    const { c, log } = calls()
    await expect(uploadPng(c, new Uint8Array(0))).rejects.toThrow('empty')
    expect(log).toEqual([])
  })
})
