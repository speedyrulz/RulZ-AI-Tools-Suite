// Uploads of files of this PC to the rental over ssh: in parallel parts, resumable, checked, abortable.
// Ported from apps/rulz-llm-suite/src/main/remote/transfer.ts and the upload scripts of scripts.ts there (last changed in
// f74a3056). Different from the source:
// - Any absolute path on the rental, not a model folder.
// - Several parts at once, each over its own connection (measured: 2.1 MB/s with one, 4.1 MB/s with four). They go into
//   one data file in a hidden folder next to the target, so a half upload never carries the target's name, and a file
//   already there stays until the new one is complete and checked.
// - The file is read and hashed before and after the upload, never from a cache: this PC has had read errors. The hash of
//   every part is kept from the first read, so a part that reads differently is noticed before it is sent.
import { createHash, type Hash } from 'node:crypto'
import { createReadStream, promises as fs } from 'node:fs'
import { Readable } from 'node:stream'
import { assertSha256, marker, markers, shq, SshError, type ScriptRunner } from './ssh'
import { bash, PRELUDE } from './watchdog'

export interface TransferProgress {
  stage: string
  bytesDone: number
  bytesTotal: number
}

export const UPLOAD_CONNECTIONS = 4
const MIB = 1024 * 1024
const MIN_PART = 4 * MIB
const MAX_PART = 32 * MIB
/** A part that takes longer than this is given up and sent again. */
const PART_TIMEOUT_MS = 20 * 60_000
const CHECK_TIMEOUT_MS = 30 * 60_000

const abortError = (): SshError => new SshError('aborted', 'Cancelled.')

/** Bytes per part: an equal share for every connection, within bounds (a lost part is sent again as a whole). */
export function partSize(total: number, connections: number = UPLOAD_CONNECTIONS): number {
  return Math.min(MAX_PART, Math.max(MIN_PART, Math.ceil(total / Math.max(1, connections) / MIB) * MIB))
}

// ---------- The scripts ----------

export interface UploadTarget {
  /** Absolute path on the rental. */
  remotePath: string
  size: number
  sha256: string
  partBytes: number
}

/** An absolute path of a file: no `.` or `..` steps, no line breaks, not a folder. */
export function assertRemotePath(p: string): string {
  const steps = p.split('/').slice(1)
  if (!p.startsWith('/') || p.length > 1000 || /[\0-\x1f\x7f]/.test(p) || !steps.length || steps.some((s) => s === '' || s === '.' || s === '..')) {
    throw new Error(`Not a valid file path on the rental: ${p.slice(0, 120)}`)
  }
  return p
}

const whole = (n: number, what: string): number => {
  if (!Number.isSafeInteger(n) || n < 0) throw new Error(`${what} is not valid.`)
  return n
}

/**
 * Sets F (the target), P (what the hidden folders of this target start with) and D (the folder of this very upload: its
 * name holds the file's hash, size and part size, so another version of the file or another division never mixes in).
 */
function where(t: UploadTarget): string {
  const path = assertRemotePath(t.remotePath)
  const cut = path.lastIndexOf('/')
  const prefix = `${path.slice(0, cut)}/.rz-up-${createHash('sha256').update(path.slice(cut + 1)).digest('hex').slice(0, 12)}-`
  const own = `${prefix}${assertSha256(t.sha256).slice(0, 32)}-${whole(t.size, 'The file size')}-${whole(t.partBytes, 'The part size')}`
  return bash`
F=${shq(path)}
P=${shq(prefix)}
D=${shq(own)}
`
}

/**
 * What is there: FINAL ok (the whole file, checked), or DONE <offset> for every part that arrived and DISK_FREE. Clears
 * folders that uploads of other versions of this file left behind, and pieces that were cut off.
 */
export function uploadStateScript(t: UploadTarget): string {
  return bash`
${PRELUDE}
${where(t)}
touch "$R/busy"
if [ -d "$F" ]; then emit ERR "There is a folder with the name of this file on the rental."; exit 0; fi
if [ "$(stat -c%s "$F" 2>/dev/null)" = ${t.size} ] && [ "$(sha256sum <"$F" | cut -d' ' -f1)" = ${shq(t.sha256)} ]; then
rm -rf "$P"*
emit FINAL ok; exit 0
fi
for d in "$P"*; do [ "$d" = "$D" ] || rm -rf "$d"; done
mkdir -p "$D" || { emit ERR "The folder for this file could not be made on the rental."; exit 0; }
rm -f "$D"/in-*
for f in "$D"/ok-*; do [ -f "$f" ] && emit DONE "@{f##*/ok-}"; done
emit DISK_FREE "$(df -PB1 "$D" 2>/dev/null | awk 'NR==2{print $4}')"
`
}

/**
 * One part: the bytes after the script on stdin. They go into a file of their own first, and only with the right size and
 * hash into the data file at their place; then the part is marked. Two runs of the same part (a lost connection can leave
 * the first one alive) write the same bytes, so they do not harm each other.
 */
export function uploadPartScript(t: UploadTarget, offset: number, length: number, sha256: string): string {
  return bash`
${PRELUDE}
${where(t)}
touch "$R/busy"
i="$D/in-${whole(offset, 'The offset')}.$$"
trap 'rm -f "$i"' EXIT
cat >"$i" || { emit RESULT write; exit 0; }
[ "$(stat -c%s "$i" 2>/dev/null)" = ${whole(length, 'The length')} ] || { emit RESULT short; exit 0; }
[ "$(sha256sum <"$i" | cut -d' ' -f1)" = ${shq(assertSha256(sha256))} ] || { emit RESULT mismatch; exit 0; }
dd if="$i" of="$D/data" bs=1M oflag=seek_bytes seek=${offset} conv=notrunc 2>/dev/null && touch "$D/ok-${offset}" || { emit RESULT write; exit 0; }
touch "$R/busy"
emit RESULT ok
`
}

/** Checks size and hash of the whole, then moves it to its name. Also ok when an earlier run of it has done that already. */
export function uploadFinishScript(t: UploadTarget): string {
  return bash`
${PRELUDE}
${where(t)}
touch "$R/busy"
s="$D/data"; [ -f "$s" ] || s=$F
[ "$(stat -c%s "$s" 2>/dev/null)" = ${t.size} ] || { emit RESULT short; exit 0; }
[ "$(sha256sum <"$s" | cut -d' ' -f1)" = ${shq(t.sha256)} ] || { emit RESULT mismatch; exit 0; }
[ "$s" = "$F" ] || mv -fT "$s" "$F" || { emit RESULT write; exit 0; }
rm -rf "$D"
emit RESULT ok
`
}

/** Removes everything this upload left on the rental; a finished file of that name stays. */
export function uploadDiscardScript(t: UploadTarget): string {
  return bash`
${PRELUDE}
${where(t)}
rm -rf "$P"*
emit DISCARDED 1
`
}

// ---------- The file on this PC ----------

export interface LocalHash {
  size: number
  sha256: string
  /** sha256 of every part of `partBytes`, in order. */
  parts: string[]
}

/** Reads the whole file, now. */
export async function hashLocalFile(
  path: string,
  partBytes: number,
  opts: { signal?: AbortSignal; onProgress?: (done: number) => void } = {}
): Promise<LocalHash> {
  if (opts.signal?.aborted) throw abortError()
  const all = createHash('sha256')
  const parts: string[] = []
  let part: Hash | null = null
  let inPart = 0
  let size = 0
  const stream = createReadStream(path, { highWaterMark: 4 * MIB })
  const onAbort = (): void => void stream.destroy(abortError())
  opts.signal?.addEventListener('abort', onAbort, { once: true })
  try {
    for await (const chunk of stream as AsyncIterable<Buffer>) {
      all.update(chunk)
      for (let at = 0; at < chunk.length; ) {
        part ??= createHash('sha256')
        const piece = chunk.subarray(at, at + partBytes - inPart)
        part.update(piece)
        at += piece.length
        inPart += piece.length
        if (inPart === partBytes) {
          parts.push(part.digest('hex'))
          part = null
          inPart = 0
        }
      }
      size += chunk.length
      opts.onProgress?.(size)
    }
  } finally {
    opts.signal?.removeEventListener('abort', onAbort)
  }
  if (part) parts.push(part.digest('hex'))
  return { size, sha256: all.digest('hex'), parts }
}

async function readPart(path: string, offset: number, length: number): Promise<Buffer> {
  const h = await fs.open(path, 'r')
  try {
    const buf = Buffer.allocUnsafe(length)
    let got = 0
    while (got < length) {
      const { bytesRead } = await h.read(buf, got, length - got, offset + got)
      if (!bytesRead) break
      got += bytesRead
    }
    return buf.subarray(0, got)
  } finally {
    await h.close()
  }
}

// ---------- The upload ----------

/** Two reads of the local file differ. */
class BadRead extends Error {}

export interface UploadOptions {
  ssh: ScriptRunner
  rentalId: number
  localPath: string
  /** Absolute path on the rental; its folder is made when it is missing. */
  remotePath: string
  /** Bytes of this file. While it uploads they never go down, unless the whole has to be sent again. */
  onProgress?: (p: TransferProgress) => void
  signal?: AbortSignal
  connections?: number
  /** For tests; default: partSize(). */
  partBytes?: number
  /** Tries of one part after a lost connection or damaged bytes. Default 6. */
  tries?: number
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>
}

/** Waits, or returns early when the signal fires (the caller looks at the signal). */
const realSleep = (ms: number, signal: AbortSignal): Promise<void> =>
  new Promise((resolve) => {
    const done = (): void => {
      clearTimeout(t)
      signal.removeEventListener('abort', done)
      resolve()
    }
    const t = setTimeout(done, ms)
    signal.addEventListener('abort', done, { once: true })
    if (signal.aborted) done()
  })

const canRetry = (err: unknown): boolean => err instanceof SshError && (err.kind === 'unreachable' || err.kind === 'transport' || err.kind === 'timeout')

/**
 * Sends one file and returns its size and sha256 once it is complete and checked under its name on the rental. What an
 * earlier try of the same file left there is used. An error leaves the parts for the next try, except when the two reads
 * of the local file differ: then nothing that was sent can be trusted and it is removed.
 */
export async function uploadFile(o: UploadOptions): Promise<{ size: number; sha256: string }> {
  assertRemotePath(o.remotePath)
  const name = o.remotePath.slice(o.remotePath.lastIndexOf('/') + 1)
  const connections = Math.max(1, Math.min(8, Math.round(o.connections ?? UPLOAD_CONNECTIONS)))
  /** Reads of the local file: a failure is said in words (the system's code in brackets). */
  const local = async <T>(read: Promise<T>): Promise<T> => {
    try {
      return await read
    } catch (err) {
      if (err instanceof SshError) throw err
      throw new Error(`${name} could not be read on this PC (${(err as NodeJS.ErrnoException).code ?? 'unknown reason'}).`)
    }
  }
  const total = (await local(fs.stat(o.localPath))).size
  if (!total) throw new Error(`${name} is empty on this PC, so it was not sent.`)
  const partBytes = o.partBytes ?? partSize(total, connections)
  const say = (stage: string, bytesDone: number): void => o.onProgress?.({ stage, bytesDone, bytesTotal: total })
  const badRead = (): BadRead =>
    new BadRead(`${name} reads differently each time on this PC, or it changed during the upload. It was not put in place on the rental. Check the file and its drive, then try again.`)

  // One signal for everything below: the caller's, or the first part that fails for good.
  const ctl = new AbortController()
  const onAbort = (): void => ctl.abort()
  if (o.signal?.aborted) throw abortError()
  o.signal?.addEventListener('abort', onAbort, { once: true })
  const signal = ctl.signal
  const sleep = o.sleep ?? realSleep
  const tries = Math.max(1, o.tries ?? 6)

  /** Runs `fn` again after a lost connection; each try can take the other route. */
  const again = async <T>(fn: () => Promise<T>): Promise<T> => {
    for (let n = 1; ; n++) {
      if (signal.aborted) throw abortError()
      try {
        return await fn()
      } catch (err) {
        if (!canRetry(err) || n >= tries) throw err
      }
      await sleep(Math.min(30_000, 1000 * 2 ** (n - 1)), signal)
    }
  }

  let target: UploadTarget | null = null
  /** Best effort; without the signal, which a failed part has fired by now. */
  const discard = async (t: UploadTarget): Promise<void> => {
    await o.ssh.run(o.rentalId, uploadDiscardScript(t)).catch(() => undefined)
  }

  try {
    const before = await local(hashLocalFile(o.localPath, partBytes, { signal, onProgress: (d) => say(`Reading ${name}`, Math.min(d, total)) }))
    if (before.size !== total) throw badRead()
    target = { remotePath: o.remotePath, size: total, sha256: before.sha256, partBytes }
    const t = target
    /** Runs a script that ends with one of the `answers`. Without one it was cut off: that says nothing about the file. */
    const run = (script: string, answers: string[]): Promise<string> =>
      again(async () => {
        const { stdout } = await o.ssh.run(o.rentalId, script, { timeoutMs: CHECK_TIMEOUT_MS, signal })
        const problem = marker(stdout, 'ERR')
        if (problem) throw new Error(`${name} could not be sent. ${problem}`)
        if (answers.every((a) => marker(stdout, a) === undefined)) throw new SshError('transport', `The rental gave no answer about ${name}. Try again.`)
        return stdout
      })

    for (let round = 0; ; round++) {
      say(`Checking ${name} on the rental`, 0)
      const state = await run(uploadStateScript(t), ['FINAL', 'DISK_FREE'])
      if (marker(state, 'FINAL') === 'ok') {
        say(`${name} is on the rental`, total)
        return { size: total, sha256: before.sha256 }
      }
      const there = new Set(markers(state, 'DONE').map(Number))
      const todo = before.parts.map((sha256, i) => ({ sha256, offset: i * partBytes, length: Math.min(partBytes, total - i * partBytes) })).filter((p) => !there.has(p.offset))
      const missing = todo.reduce((n, p) => n + p.length, 0)
      const free = Number(marker(state, 'DISK_FREE') || Number.NaN)
      // Each part lies there twice for a moment.
      if (Number.isFinite(free) && free < missing + connections * partBytes) {
        throw new Error(`${name} does not fit on the rental: its disk has ${(free / 1e9).toFixed(1)} GB free.`)
      }
      await sendParts(t, todo, total - missing)

      // Only a file that reads the same again may get its name there.
      const after = await local(hashLocalFile(o.localPath, partBytes, { signal, onProgress: (d) => say(`Reading ${name} again`, Math.min(d, total)) }))
      if (after.sha256 !== before.sha256 || after.size !== before.size) throw badRead()
      say(`Checking ${name} on the rental`, total)
      const result = marker(await run(uploadFinishScript(t), ['RESULT']), 'RESULT')
      if (result === 'ok') {
        say(`${name} is on the rental`, total)
        return { size: total, sha256: before.sha256 }
      }
      if (result === 'write') throw new Error(`${name} could not be put in place on the rental.`)
      // Parts that were marked but are not right (the rental was cut off while writing, say): once more from nothing.
      await discard(t)
      if (round > 0) {
        throw new Error(
          result === 'mismatch'
            ? `${name} arrived damaged: the rental has other contents than this PC. Try again.`
            : `${name} did not arrive completely. Try again.`
        )
      }
    }

    async function sendParts(t: UploadTarget, todo: Array<{ offset: number; length: number; sha256: string }>, have: number): Promise<void> {
      let finished = have
      let shown = 0
      const under = new Map<number, number>()
      const report = (): void => {
        let sum = finished
        for (const n of under.values()) sum += n
        // A part that is sent again starts at 0; the number shown waits until it has caught up.
        shown = Math.max(shown, Math.min(sum, total))
        say(`Uploading ${name}`, shown)
      }
      report()
      let next = 0
      let failure: unknown
      const worker = async (): Promise<void> => {
        while (next < todo.length && !signal.aborted) {
          const p = todo[next++]
          await sendPart(t, p, (sent) => {
            under.set(p.offset, sent)
            report()
          })
          under.delete(p.offset)
          finished += p.length
          report()
        }
      }
      await Promise.all(
        Array.from({ length: Math.min(connections, todo.length) }, () =>
          worker().catch((err: unknown) => {
            // The first reason counts; the others only end because of it.
            failure ??= err
            ctl.abort()
          })
        )
      )
      if (failure) throw failure
      if (signal.aborted) throw abortError()
    }

    async function sendPart(t: UploadTarget, p: { offset: number; length: number; sha256: string }, sent: (n: number) => void): Promise<void> {
      const data = await local(readPart(o.localPath, p.offset, p.length))
      if (data.length !== p.length || createHash('sha256').update(data).digest('hex') !== p.sha256) throw badRead()
      let damaged = 0
      await again(async () => {
        let n = 0
        sent(0)
        // In small pieces, so that the progress moves while the part is under way.
        const pieces = function* (): Generator<Buffer> {
          for (let at = 0; at < data.length; at += 64 * 1024) {
            const piece = data.subarray(at, at + 64 * 1024)
            n += piece.length
            sent(n)
            yield piece
          }
        }
        const body = Readable.from(pieces(), { objectMode: false, highWaterMark: 64 * 1024 })
        let out: string
        try {
          out = (await o.ssh.run(o.rentalId, uploadPartScript(t, p.offset, p.length, p.sha256), { stdin: body, timeoutMs: PART_TIMEOUT_MS, signal })).stdout
        } finally {
          body.destroy()
        }
        const result = marker(out, 'RESULT')
        if (result === 'ok') return
        if (result === 'write') throw new Error(`${name} could not be written on the rental. Its disk may be full.`)
        damaged++
        throw new SshError('transport', damaged < 2 ? `A part of ${name} did not arrive.` : `Parts of ${name} do not arrive whole at the rental. Try again later.`)
      })
    }
  } catch (err) {
    if (err instanceof BadRead && target && !o.signal?.aborted) await discard(target)
    throw err
  } finally {
    o.signal?.removeEventListener('abort', onAbort)
  }
}
