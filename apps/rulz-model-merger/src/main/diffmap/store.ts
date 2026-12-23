// Kept results of "Compare models": <dir>/<sha256 of the identity>.json, one file per pair of files as they are now.
// Written with tmp + rename (retried while Windows reports the file as in use). The newest DIFF_KEEP are kept. A damaged file, one of another format version or one whose
// identity differs reads as "no result"; only a missing file (ENOENT) means "not there", and any other read error is
// reported, never treated as empty. The file name comes from the identity, never from the renderer.
import { createHash } from 'node:crypto'
import { mkdir, readdir, readFile, stat, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { DIFF_FORMAT, DIFF_KEEP, type DiffIdentity, type DiffLayer, type DiffRecipe, type DiffResult, type DiffStored } from '@shared/diffmap'
import { renameWithRetry, type RetryOptions } from '../win/retry'
import { parseLayer, parseSummary } from './scripts'

const NAME = /^[0-9a-f]{64}\.json$/

const isObj = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)

export function identityKey(identity: DiffIdentity): string {
  // Fixed key order: the text is the same for the same identity.
  const f = (x: DiffIdentity['a']): unknown[] => [x.name, x.size, x.mtimeMs, x.headerSha256]
  return JSON.stringify([identity.format, identity.appVersion, identity.kind, f(identity.a), f(identity.b)])
}

export function fileNameOf(identity: DiffIdentity): string {
  return `${createHash('sha256').update(identityKey(identity)).digest('hex')}.json`
}

function readResult(v: unknown): DiffResult | null {
  if (!isObj(v) || !Array.isArray(v.layers)) return null
  const summary = parseSummary(JSON.stringify(v.summary ?? null))
  if (!summary || summary.layers !== v.layers.length) return null
  const layers: DiffLayer[] = []
  for (const l of v.layers) {
    const p = parseLayer(JSON.stringify(l))
    if (!p) return null
    layers.push(p)
  }
  return { summary, layers }
}

/** What a file holds for this identity, or null. Never throws. */
export function parseStored(text: string, identity: DiffIdentity): DiffStored | null {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (!isObj(raw) || raw.version !== DIFF_FORMAT || !isObj(raw.identity)) return null
  if (identityKey(raw.identity as unknown as DiffIdentity) !== identityKey(identity)) return null
  const result = readResult(raw.result)
  if (!result || typeof raw.createdAt !== 'number' || !Number.isFinite(raw.createdAt) || typeof raw.appVersion !== 'string') return null
  const recipe: DiffRecipe = { kind: identity.kind, a: identity.a.name, b: identity.b.name }
  return { createdAt: raw.createdAt, appVersion: raw.appVersion, recipe, result }
}

export class DiffStore {
  private seq = 0
  private queue: Promise<void> = Promise.resolve()

  constructor(
    private readonly dir: string,
    private readonly keep: number = DIFF_KEEP,
    private readonly retry?: RetryOptions
  ) {}

  /** The kept result, or null. Rejects when the file exists but could not be read. */
  async read(identity: DiffIdentity): Promise<DiffStored | null> {
    let text: string
    try {
      text = await readFile(join(this.dir, fileNameOf(identity)), 'utf8')
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return null
      throw new Error(`The kept result could not be read: ${(e as Error).message}`)
    }
    return parseStored(text.replace(/^﻿/, ''), identity)
  }

  /** Keeps a result. Writes after earlier writes; never replaces a file of a newer format version. */
  write(identity: DiffIdentity, result: DiffResult, createdAt: number): Promise<void> {
    const run = this.queue.then(async () => {
      await mkdir(this.dir, { recursive: true })
      const target = join(this.dir, fileNameOf(identity))
      try {
        const old: unknown = JSON.parse(await readFile(target, 'utf8'))
        if (isObj(old) && typeof old.version === 'number' && old.version > DIFF_FORMAT) throw new Error('The kept result was saved by a newer version of the app, so it is not replaced.')
      } catch (e) {
        if (e instanceof Error && e.message.startsWith('The kept result was saved')) throw e
        // Missing, damaged or unreadable: written over.
      }
      const body = { version: DIFF_FORMAT, app: 'RulZ Model Merger', appVersion: identity.appVersion, createdAt, identity, result }
      const tmp = `${target}.${process.pid}.${++this.seq}.tmp`
      try {
        await writeFile(tmp, `${JSON.stringify(body)}\n`, 'utf8')
        await renameWithRetry(tmp, target, this.retry)
      } catch (e) {
        await unlink(tmp).catch(() => undefined)
        throw e
      }
      await this.prune(fileNameOf(identity))
    })
    this.queue = run.then(
      () => undefined,
      () => undefined
    )
    return run
  }

  /** Deletes the oldest results beyond the newest `keep`. Only files named like a result. */
  private async prune(justWritten: string): Promise<void> {
    const names = (await readdir(this.dir)).filter((n) => NAME.test(n))
    if (names.length <= this.keep) return
    const dated = await Promise.all(names.map(async (n) => ({ n, t: (await stat(join(this.dir, n)).catch(() => null))?.mtimeMs ?? 0 })))
    // The result just written is never the one to go, whatever its time says.
    dated.sort((x, y) => (y.n === justWritten ? 1 : 0) - (x.n === justWritten ? 1 : 0) || y.t - x.t || (x.n < y.n ? -1 : 1))
    for (const d of dated.slice(this.keep)) await unlink(join(this.dir, d.n)).catch(() => undefined)
  }
}
