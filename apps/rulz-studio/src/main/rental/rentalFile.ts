// rental.json in Studio's user data folder: the one rental, so that it is found again after a crash or a restart. It is
// read strictly. A file that does not read is never taken as "no rental": a rental would go on billing unseen. Nothing
// secret is in it: no key, no token, no signed link, no ssh address.
import { createHash, randomBytes } from 'node:crypto'
import { promises as fs } from 'node:fs'
import { dirname, join } from 'node:path'
import { RENTAL_PHASES, RENTAL_STOP_REASONS, type RentalAsk, type RentalChoice, type RentalLimits, type RentalPhase, type RentalStopReason } from '@shared/rental'
import type { Billing, RentalPrices } from './cost'
import { isRentalLabel } from './watchdog'

export const RENTAL_FILE_NAME = 'rental.json'

/** A LoRA that was sent, and what the file on this PC looked like then. */
export interface SentLora {
  /** Below models/loras on the rental, with `/`. */
  name: string
  size: number
  mtimeMs: number
  sha256: string
}

/** Limits with the time they are counted from and what had been spent by then. */
export interface LimitsSet {
  limits: RentalLimits
  at: number
  spent: number
  /** Epoch ms on this PC's clock. */
  stopsAt: number
}

/** What can be wrong, one sentence each, so that a problem that is solved takes only its own sentence away. */
export const PROBLEM_KINDS = ['file', 'price', 'boot', 'ssh', 'setup', 'comfy', 'arm', 'end', 'stopped', 'gone'] as const
export type ProblemKind = (typeof PROBLEM_KINDS)[number]

/** All times are epoch ms. */
export interface RentalRecord {
  label: string
  /** null until vast.ai gave it a number. */
  instanceId: number | null
  offerId: number
  machineId: number
  hostId: number | null
  gpuName: string
  geolocation: string
  diskGb: number
  prices: RentalPrices
  /** The hourly price the user said yes to, until the contract's own price was compared with it. */
  agreedPrice: number | null
  phase: RentalPhase
  endAction: 'stop' | 'destroy' | null
  endSentAt: number | null
  /** Why it is being stopped, for the sentence once it is. */
  endReason: string
  /** The same as a fixed word, for a notification; null outside `ending`. */
  endCause: RentalStopReason | null
  /** Why it is stopped; null while it is not, and in notes of an older version. */
  stopReason: RentalStopReason | null
  /** vast.ai no longer has it, and nobody here destroyed it. Only shown any more. */
  gone: boolean
  choices: RentalChoice[]
  /** Files a job asked for that belong to none of the choices, as `<folder>/<name>`. */
  extraFiles: string[]
  rentedAt: number
  /** The last rent or start: the boot is waited for since then. */
  bootAt: number
  /** vast.ai said "running" since then. */
  seenRunning: boolean
  /** Cost: what vast.ai said last, when, and what was spent by then. */
  billing: Billing
  billedAt: number
  timeSpent: number
  /** Bytes the rental received, counted as they were seen. */
  downBytes: number
  installCounted: boolean
  seenBytes: Record<string, number>
  /** The limits the rental confirmed, or was started with; null = a found rental whose limit is not read yet. */
  held: LimitsSet | null
  /** New limits it has not confirmed. */
  pending: LimitsSet | null
  armed: boolean
  /** Studio was last connected to it. */
  lastSeenAt: number
  stoppedAt: number | null
  readyAt: number | null
  lastPort: number | null
  failedAt: number | null
  loras: SentLora[]
  ask: RentalAsk | null
  noAskUntil: number
  problems: Partial<Record<ProblemKind, string>>
  hostKeyChanged: boolean
}

// ---------- reading ----------

class Damaged extends Error {}

type Obj = Record<string, unknown>
const obj = (v: unknown, what: string): Obj => {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new Damaged(what)
  return v as Obj
}
const num = (o: Obj, k: string, min = 0): number => {
  const v = o[k]
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min) throw new Damaged(k)
  return v
}
const int = (o: Obj, k: string, min = 0): number => {
  const v = num(o, k, min)
  if (!Number.isSafeInteger(v)) throw new Damaged(k)
  return v
}
const text = (o: Obj, k: string, max = 1000): string => {
  const v = o[k]
  if (typeof v !== 'string' || v.length > max) throw new Damaged(k)
  return v
}
const bool = (o: Obj, k: string): boolean => {
  if (typeof o[k] !== 'boolean') throw new Damaged(k)
  return o[k] as boolean
}
const orNull = <T>(o: Obj, k: string, read: (o: Obj, k: string) => T): T | null => (o[k] === null ? null : read(o, k))
const oneOf = <T extends string>(o: Obj, k: string, all: readonly T[]): T => {
  const v = all.find((x) => x === o[k])
  if (v === undefined) throw new Damaged(k)
  return v
}
/** Only words for a notification: a missing or unknown one never makes the notes damaged (a rental would be unseen). */
const reasonOf = (v: unknown): RentalStopReason | null => RENTAL_STOP_REASONS.find((x) => x === v) ?? null
const list = <T>(o: Obj, k: string, read: (o: Obj) => T): T[] => {
  if (!Array.isArray(o[k])) throw new Damaged(k)
  return (o[k] as unknown[]).map((x) => read(obj(x, k)))
}

const limitsSet = (o: Obj, k: string): LimitsSet => {
  const s = obj(o[k], k)
  const l = obj(s.limits, k)
  return { limits: { hours: num(l, 'hours'), dollars: num(l, 'dollars') }, at: num(s, 'at'), spent: num(s, 'spent'), stopsAt: num(s, 'stopsAt') }
}

function record(raw: unknown): RentalRecord {
  const o = obj(raw, 'rental')
  const label = text(o, 'label', 60)
  if (!isRentalLabel(label)) throw new Damaged('label')
  const p = obj(o.prices, 'prices')
  const phase = oneOf(o, 'phase', RENTAL_PHASES)
  const instanceId = orNull(o, 'instanceId', (x, k) => int(x, k, 1))
  // Without a number there is nothing to stop or destroy, so every phase after the search needs one.
  if (instanceId === null && !['renting', 'settling', 'unresolved'].includes(phase)) throw new Damaged('instanceId')
  const endAction = orNull(o, 'endAction', (x, k) => oneOf(x, k, ['stop', 'destroy'] as const))
  if (phase === 'ending' && endAction === null) throw new Damaged('endAction')
  if (!Array.isArray(o.extraFiles) || o.extraFiles.some((x) => typeof x !== 'string')) throw new Damaged('extraFiles')
  const seen = obj(o.seenBytes, 'seenBytes')
  const problems = obj(o.problems, 'problems')
  return {
    label,
    instanceId,
    offerId: int(o, 'offerId'),
    machineId: int(o, 'machineId'),
    hostId: orNull(o, 'hostId', int),
    gpuName: text(o, 'gpuName', 200),
    geolocation: text(o, 'geolocation', 200),
    diskGb: num(o, 'diskGb'),
    prices: {
      dollarsPerHour: num(p, 'dollarsPerHour'),
      storageDollarsPerHour: orNull(p, 'storageDollarsPerHour', num),
      downloadPerGb: orNull(p, 'downloadPerGb', num),
      uploadPerGb: orNull(p, 'uploadPerGb', num)
    },
    agreedPrice: orNull(o, 'agreedPrice', num),
    phase,
    endAction,
    endSentAt: orNull(o, 'endSentAt', num),
    endReason: text(o, 'endReason'),
    endCause: reasonOf(o.endCause),
    stopReason: reasonOf(o.stopReason),
    gone: bool(o, 'gone'),
    choices: list(o, 'choices', (c) => ({ recipeId: text(c, 'recipeId', 200), variantId: text(c, 'variantId', 200) })),
    extraFiles: [...(o.extraFiles as string[])],
    rentedAt: num(o, 'rentedAt'),
    bootAt: num(o, 'bootAt'),
    seenRunning: bool(o, 'seenRunning'),
    billing: oneOf(o, 'billing', ['running', 'stopped', 'none'] as const),
    billedAt: num(o, 'billedAt'),
    timeSpent: num(o, 'timeSpent'),
    downBytes: num(o, 'downBytes'),
    installCounted: bool(o, 'installCounted'),
    seenBytes: Object.fromEntries(Object.keys(seen).map((k) => [k, num(seen, k)])),
    held: orNull(o, 'held', limitsSet),
    pending: orNull(o, 'pending', limitsSet),
    armed: bool(o, 'armed'),
    lastSeenAt: num(o, 'lastSeenAt'),
    stoppedAt: orNull(o, 'stoppedAt', num),
    readyAt: orNull(o, 'readyAt', num),
    lastPort: orNull(o, 'lastPort', (x, k) => int(x, k, 1)),
    failedAt: orNull(o, 'failedAt', num),
    loras: list(o, 'loras', (l) => ({ name: text(l, 'name'), size: int(l, 'size'), mtimeMs: num(l, 'mtimeMs'), sha256: text(l, 'sha256', 64) })),
    ask: orNull(o, 'ask', (x, k) => {
      const a = obj(x[k], k)
      return { since: num(a, 'since'), actsAt: num(a, 'actsAt'), action: oneOf(a, 'action', ['destroy', 'stop'] as const), missing: int(a, 'missing') }
    }),
    noAskUntil: num(o, 'noAskUntil'),
    problems: Object.fromEntries(Object.keys(problems).map((k) => [oneOf({ k }, 'k', PROBLEM_KINDS), text(problems, k, 2000)])),
    hostKeyChanged: bool(o, 'hostKeyChanged')
  }
}

/** The text of rental.json, checked; null = it says that there is no rental. Throws when anything in it is not right. */
export function parseRentalFile(content: string): RentalRecord | null {
  const o = obj(JSON.parse(content.charCodeAt(0) === 0xfeff ? content.slice(1) : content), 'file')
  if (o.version !== 1) throw new Damaged('version')
  return o.rental === null ? null : record(o.rental)
}

export type LoadedRental = { state: 'ok'; rental: RentalRecord | null } | { state: 'damaged' }

const pause = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))
const codeOf = (e: unknown): string => (e as NodeJS.ErrnoException)?.code ?? ''

export class RentalFile {
  readonly path: string
  private saving: Promise<void> = Promise.resolve()

  constructor(folder: string) {
    this.path = join(folder, RENTAL_FILE_NAME)
  }

  /** Only a file that does not exist means "no rental"; one that cannot be read or is not right is `damaged`. */
  async load(): Promise<LoadedRental> {
    let content: string
    for (let n = 0; ; n++) {
      try {
        content = await fs.readFile(this.path, 'utf8')
        break
      } catch (e) {
        if (codeOf(e) === 'ENOENT') return { state: 'ok', rental: null }
        // A virus scanner or a backup can hold it for a moment.
        if (n >= 3) return { state: 'damaged' }
        await pause(100)
      }
    }
    try {
      return { state: 'ok', rental: parseRentalFile(content) }
    } catch {
      await this.keepCopy(content)
      return { state: 'damaged' }
    }
  }

  /** Named by its contents, so the same damaged file is kept once, however often Studio starts. */
  private async keepCopy(content: string): Promise<void> {
    const id = createHash('sha256').update(content).digest('hex').slice(0, 8)
    await fs.writeFile(join(dirname(this.path), `rental.damaged-${id}.json`), content, { flag: 'wx' }).catch(() => undefined)
  }

  /** Writes what the rental is now; resolves once it is on the disk. One write after the other. */
  save(rental: RentalRecord | null): Promise<void> {
    const content = `${JSON.stringify({ version: 1, rental }, null, 2)}\n`
    const run = this.saving.then(() => this.write(content))
    this.saving = run.catch(() => undefined)
    return run
  }

  private async write(content: string): Promise<void> {
    await fs.mkdir(dirname(this.path), { recursive: true })
    const tmp = `${this.path}.tmp-${process.pid}-${randomBytes(4).toString('hex')}`
    try {
      const h = await fs.open(tmp, 'w', 0o600)
      try {
        await h.writeFile(content, 'utf8')
        // The rent request leaves right after this: a power cut must not lose the note about it.
        await h.sync()
      } finally {
        await h.close()
      }
      for (let n = 0; ; n++) {
        try {
          await fs.rename(tmp, this.path)
          return
        } catch (e) {
          if (n >= 4 || !['EPERM', 'EACCES', 'EBUSY'].includes(codeOf(e))) throw e
          await pause(50 * (n + 1))
        }
      }
    } catch (e) {
      await fs.rm(tmp, { force: true }).catch(() => undefined)
      throw e
    }
  }
}
