import { PHONE_CHUNK_BYTES, PHONE_UPLOAD_MAX_BYTES, type PhoneChunk } from '@shared/phone'
import type { InputInfo } from '@shared/types'

// Files travel as base64 pieces of at most PHONE_CHUNK_BYTES (see src/shared/phone.ts). These functions take the two
// calls they need as arguments, so the tests can stand in for the computer.

/** How many times a piece is asked for again after a failure or a short answer. */
export const PIECE_RETRIES = 3
/** The wait before each new try of a piece (not back to back: a blip on the connection needs a moment to pass). */
export const PIECE_RETRY_DELAYS_MS = [300, 1000, 2000]

export class TransferError extends Error {}

/** Bytes a base64 string stands for. */
export function base64Bytes(b64: string): number {
  const len = b64.length
  if (len === 0) return 0
  const padding = b64.endsWith('==') ? 2 : b64.endsWith('=') ? 1 : 0
  return Math.floor((len * 3) / 4) - padding
}

export function bytesToBase64(bytes: Uint8Array): string {
  let binary = ''
  const step = 0x8000
  for (let i = 0; i < bytes.length; i += step) binary += String.fromCharCode(...bytes.subarray(i, i + step))
  return btoa(binary)
}

export function base64ToBytes(b64: string): Uint8Array {
  const binary = atob(b64)
  const out = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i)
  return out
}

export interface DownloadSink {
  /** Called with each piece, in order, `first` for the piece at offset 0. */
  write(base64: string, first: boolean): Promise<void>
}

export interface DownloadOptions {
  /** phone.chunk for the file. */
  fetchPiece: (offset: number) => Promise<PhoneChunk>
  sink: DownloadSink
  /** Called after each piece with the bytes written so far and the file's size. */
  onProgress?: (done: number, total: number) => void
  isCancelled?: () => boolean
  retries?: number
  /** The waits before the 1st, 2nd... retry of a piece. */
  retryDelaysMs?: number[]
  /** Waits that long (replaced in tests). */
  sleep?: (ms: number) => Promise<void>
}

const defaultSleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

/** Where a download goes in the cache: a folder of its own, so no other download (an earlier one that is still being
 *  cleaned up, or a clip that is playing) can ever touch this file, while the file keeps its plain name for sharing. */
export function downloadPath(folder: string, unique: string, fileName: string): { dir: string; path: string } {
  const dir = `${folder}/${unique.replace(/[^A-Za-z0-9_-]/g, '')}`
  return { dir, path: `${dir}/${fileName}` }
}

/**
 * Downloads a whole file piece by piece into the sink. A piece that fails, that starts at another offset than the one
 * asked for, that is empty, or that stops short of both PHONE_CHUNK_BYTES and the end of the file is asked for again
 * (up to `retries` more times, after a short wait each); after that the download fails with the offset it stopped at.
 * The sink is written only with good pieces, so a retry never leaves a gap or a repeat. Cancelling is checked before
 * each request, after each wait and after each answer: a cancelled download writes nothing more and does not succeed.
 * Resolves with the file's size and type.
 */
export async function downloadFile(o: DownloadOptions): Promise<{ total: number; mime: string }> {
  const retries = o.retries ?? PIECE_RETRIES
  const delays = o.retryDelaysMs ?? PIECE_RETRY_DELAYS_MS
  const sleep = o.sleep ?? defaultSleep
  const cancelled = (): void => {
    if (o.isCancelled?.()) throw new TransferError('Cancelled.')
  }
  let offset = 0
  let total = -1
  let mime = ''
  for (;;) {
    cancelled()
    let piece: PhoneChunk | null = null
    let lastError = ''
    for (let attempt = 0; attempt <= retries; attempt++) {
      if (attempt > 0) {
        await sleep(delays[Math.min(attempt - 1, delays.length - 1)] ?? 0)
        cancelled()
      }
      try {
        const got = await o.fetchPiece(offset)
        cancelled()
        const problem = pieceProblem(got, offset, total)
        if (!problem) {
          piece = got
          break
        }
        lastError = problem
      } catch (e) {
        if (e instanceof TransferError && e.message === 'Cancelled.') throw e
        lastError = e instanceof Error ? e.message : String(e)
      }
    }
    if (!piece) throw new TransferError(`The download stopped at ${offset} bytes: ${lastError}`)
    total = piece.total
    mime = piece.mime
    await o.sink.write(piece.data, offset === 0)
    offset += base64Bytes(piece.data)
    // Not a success when it was cancelled meanwhile: the caller removes the file.
    cancelled()
    o.onProgress?.(offset, total)
    if (offset >= total) return { total, mime }
  }
}

/** What is wrong with a piece asked for at `offset`, or null. `total` is -1 before the first piece. */
export function pieceProblem(p: PhoneChunk, offset: number, total: number): string | null {
  if (!p || typeof p.data !== 'string') return 'The answer had no data.'
  if (p.offset !== offset) return `Got the piece at ${p.offset}, asked for ${offset}.`
  if (!Number.isInteger(p.total) || p.total <= 0) return 'The file size is missing.'
  if (total >= 0 && p.total !== total) return 'The file changed while it was being downloaded.'
  const n = base64Bytes(p.data)
  if (n <= 0) return 'The piece was empty.'
  if (offset + n > p.total) return 'The piece is longer than the file.'
  const expected = Math.min(PHONE_CHUNK_BYTES, p.total - offset)
  if (n < expected) return `The piece was cut short (${n} of ${expected} bytes).`
  return null
}

// ---------------------------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------------------------
/** The pieces a file of `size` bytes is sent in. */
export function sliceUpload(size: number, chunk = PHONE_CHUNK_BYTES): { offset: number; length: number }[] {
  const out: { offset: number; length: number }[] = []
  for (let offset = 0; offset < size; offset += chunk) out.push({ offset, length: Math.min(chunk, size - offset) })
  return out
}

export interface UploadCalls {
  start: (size: number) => Promise<{ uploadId: string }>
  chunk: (uploadId: string, offset: number, data: string) => Promise<{ received: number }>
  finish: (uploadId: string) => Promise<InputInfo>
  cancel: (uploadId: string) => Promise<void>
}

/**
 * Uploads PNG bytes as a start frame. Each piece must be acknowledged with exactly the bytes sent so far; one that
 * fails is sent again once (the computer refuses a repeat of a piece it already took, so a second failure ends the
 * upload). On any failure the upload is cancelled on the computer, so it does not hold one of the few upload slots.
 */
export async function uploadPng(calls: UploadCalls, png: Uint8Array, onProgress?: (done: number, total: number) => void): Promise<InputInfo> {
  if (png.length < 1) throw new TransferError('The picture is empty.')
  if (png.length > PHONE_UPLOAD_MAX_BYTES) throw new TransferError('The picture is too big to send.')
  const { uploadId } = await calls.start(png.length)
  try {
    for (const { offset, length } of sliceUpload(png.length)) {
      const data = bytesToBase64(png.subarray(offset, offset + length))
      let received = -1
      let lastError = ''
      for (let attempt = 0; attempt < 2 && received < 0; attempt++) {
        try {
          received = (await calls.chunk(uploadId, offset, data)).received
        } catch (e) {
          lastError = e instanceof Error ? e.message : String(e)
        }
      }
      if (received < 0) throw new TransferError(`The upload stopped at ${offset} bytes: ${lastError}`)
      if (received !== offset + length) throw new TransferError(`The computer has ${received} bytes, expected ${offset + length}.`)
      onProgress?.(received, png.length)
    }
    return await calls.finish(uploadId)
  } catch (e) {
    await calls.cancel(uploadId).catch(() => undefined)
    throw e
  }
}
