// Downloads a file to <dest>.part, checks its size and checksum, then renames it into place.
import { createHash } from 'node:crypto'
import { createWriteStream, promises as fs } from 'node:fs'
import { Readable, Transform } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { codeOf, sentence, UserError } from '../errors'
import { move } from '../files'

export interface DownloadOptions {
  url: string
  dest: string
  /** What it is, for messages: "WanGP". */
  what: string
  sha256?: string
  /** The exact size, checked together with sha256; without one only a guess for the progress. */
  bytes: number
  fetch: typeof fetch
  signal: AbortSignal
  onProgress: (done: number, total: number) => void
  /** No byte for this long counts as a broken connection. */
  stallMs?: number
}

export async function download(o: DownloadOptions): Promise<void> {
  const part = `${o.dest}.part`
  const stalled = new AbortController()
  let timer: NodeJS.Timeout | undefined
  const alive = (): void => {
    clearTimeout(timer)
    timer = setTimeout(() => stalled.abort(), o.stallMs ?? 60_000)
  }
  const signal = AbortSignal.any([o.signal, stalled.signal])
  try {
    alive()
    const answer = await o.fetch(o.url, { signal, headers: { 'User-Agent': 'RulZ-Video-Upscaler' } })
    if (!answer.ok || !answer.body) throw new UserError(`${o.what} could not be downloaded: ${new URL(o.url).host} answered ${answer.status}. Try again later.`)
    const total = Number(answer.headers.get('content-length')) || o.bytes
    const hash = createHash('sha256')
    let done = 0
    let told = Number.NEGATIVE_INFINITY
    const count = new Transform({
      transform(chunk: Buffer, _encoding, next) {
        alive()
        hash.update(chunk)
        done += chunk.length
        if (performance.now() - told > 250) {
          told = performance.now()
          o.onProgress(done, Math.max(total, done))
        }
        next(null, chunk)
      }
    })
    await pipeline(Readable.fromWeb(answer.body as import('node:stream/web').ReadableStream), count, createWriteStream(part), { signal })
    if (o.sha256 && (done !== o.bytes || hash.digest('hex') !== o.sha256))
      throw new UserError(`The download of ${o.what} is damaged or not the expected file, so it was deleted. Try again. If it happens again, a virus scanner or a company network may be changing it.`)
    await move(part, o.dest)
    o.onProgress(done, done)
  } catch (e) {
    await fs.rm(part, { force: true }).catch(() => undefined)
    if (e instanceof UserError || o.signal.aborted) throw e
    throw new UserError(explain(e, o.what, new URL(o.url).host, stalled.signal.aborted))
  } finally {
    clearTimeout(timer)
  }
}

function explain(e: unknown, what: string, host: string, stalled: boolean): string {
  const code = codeOf(e) || codeOf((e as { cause?: unknown }).cause)
  if (code === 'ENOSPC') return `${what} could not be saved: the drive is full. Free some space and try again.`
  if (/CERT|SELF_SIGNED|UNABLE_TO/.test(`${code} ${(e as Error).message}`)) return `${what} could not be downloaded: the secure connection to ${host} was refused. A virus scanner or a company network may be opening it.`
  if (stalled || e instanceof TypeError || /^(ECONN|ETIMEDOUT|ENOTFOUND|EAI_|UND_)/.test(code) || /net::ERR_/.test((e as Error).message))
    return `${what} could not be downloaded: the connection to ${host} was lost. Check the internet connection, then try again.`
  return `${what} could not be downloaded. ${sentence(e)}`
}
