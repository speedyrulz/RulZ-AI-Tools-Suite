// The rental ledger: one file per started vast.ai run in <userData>\quant\rentals\<id>.json, written and flushed before
// the engine starts and kept apart from the run folder, so a machine can be found again whatever happened to the app, the
// engine or the run folder. Also here: reading what engine/win/rental_check.py answers, and the one rule that decides
// whether a rental is gone.
//
// Rules:
// - The label is unique per run (mqo-rmm-<run id>-<8 random hex>) and is the exact label the engine gives the machine.
// - "Gone" needs both: every instance id this run is known to have had is gone, and a complete list of the account that
//   rented it without a live machine of that label. Everything short of that is "unknown", never "gone".
// - No file here ever holds a key.
import { randomBytes } from 'node:crypto'
import { mkdir, open, readdir, readFile, rm, stat } from 'node:fs/promises'
import { win32 } from 'node:path'
import type { QuantRentalInstance, QuantRentalStranger } from '@shared/quant'
import { renameWithRetry } from '../win/retry'

/** Every machine this app rents has a label that starts with this; another copy of the app uses it too. */
export const RENTAL_NAMESPACE = 'mqo-rmm-'
/** The script that asks vast.ai, and destroys one machine (engine/win). */
export const RENTAL_CHECK = 'rental_check.py'

export type RentalEntryState = 'open' | 'gone' | 'dismissed'

export interface RentalEntry {
  version: 1
  /** The run's job id; also the file's name. */
  id: string
  /** The exact label of the machine (job vast.label). */
  label: string
  startedAt: number
  runDir: string
  /** The model's name, for the page. */
  name: string
  capUsd: number
  maxHours: number
  offer: { gpuName: string; dph: number } | null
  /** The vast.ai account that rented it (its number, not secret); null when it could not be read. */
  account: string | null
  /** Every instance id this run is known to have had. Ids are only ever added. */
  instances: number[]
  state: RentalEntryState
  closedAt: number | null
  /** The machines vast.ai listed when it last gave a real answer about this rental after its run, and when that was. Kept
   *  until an answer shows the opposite, also over a restart; null = it was not seen alive. */
  seenAlive: { at: number; machines: QuantRentalInstance[] } | null
}

const ID_RULE = /^[A-Za-z0-9-]{1,64}$/
const LABEL_RULE = /^mqo-rmm-[A-Za-z0-9._-]{1,76}$/
const MAX_ENTRY_BYTES = 256 * 1024

const isId = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v > 0
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export function newRentalLabel(id: string, random: () => string = () => randomBytes(4).toString('hex')): string {
  const label = `${RENTAL_NAMESPACE}${id}-${random()}`
  if (!ID_RULE.test(id) || !LABEL_RULE.test(label)) throw new Error('Invalid job id.')
  return label
}

/** The account number as text (vast.ai sends a number); null for anything else. */
export function accountId(v: unknown): string | null {
  if (isId(v)) return String(v)
  return typeof v === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(v) ? v : null
}

/** One ledger file, checked field by field. Throws when it is not one. */
export function parseEntry(text: string, id: string): RentalEntry {
  const o = JSON.parse(text) as Partial<Record<keyof RentalEntry, unknown>> | null
  if (!o || typeof o !== 'object' || o.version !== 1 || o.id !== id) throw new Error('not a rental record')
  if (typeof o.label !== 'string' || !LABEL_RULE.test(o.label)) throw new Error('no label')
  if (o.state !== 'open' && o.state !== 'gone' && o.state !== 'dismissed') throw new Error('no state')
  if (!Array.isArray(o.instances) || !o.instances.every(isId)) throw new Error('bad instance ids')
  const offer = o.offer as { gpuName?: unknown; dph?: unknown } | null | undefined
  return {
    version: 1,
    id,
    label: o.label,
    startedAt: finite(o.startedAt) ? o.startedAt : 0,
    runDir: typeof o.runDir === 'string' ? o.runDir : '',
    name: typeof o.name === 'string' ? o.name : '',
    capUsd: finite(o.capUsd) ? o.capUsd : 0,
    maxHours: finite(o.maxHours) ? o.maxHours : 0,
    offer: offer && typeof offer.gpuName === 'string' && finite(offer.dph) ? { gpuName: offer.gpuName, dph: offer.dph } : null,
    account: accountId(o.account),
    instances: [...new Set(o.instances)],
    state: o.state,
    closedAt: finite(o.closedAt) ? o.closedAt : null,
    seenAlive: parseSeen(o.seenAlive)
  }
}

/** Missing (a record of before this field) or odd: not seen alive; the label and the numbers still find the machine. */
function parseSeen(v: unknown): RentalEntry['seenAlive'] {
  const o = v as { at?: unknown; machines?: unknown } | null | undefined
  if (!o || typeof o !== 'object' || !finite(o.at) || !Array.isArray(o.machines)) return null
  const machines = o.machines.map(instanceOf).filter((m): m is QuantRentalInstance => m !== null)
  return machines.length ? { at: o.at, machines } : null
}

/** Writes a file so that it is on the disk when this resolves: a temp file, flushed, then renamed over the old one. */
export async function writeFlushed(path: string, text: string): Promise<void> {
  await mkdir(win32.dirname(path), { recursive: true })
  const tmp = win32.join(win32.dirname(path), `.${win32.basename(path)}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`)
  try {
    const fh = await open(tmp, 'wx')
    try {
      await fh.writeFile(text, 'utf8')
      await fh.sync()
    } finally {
      await fh.close()
    }
    await renameWithRetry(tmp, path)
  } catch (e) {
    await rm(tmp, { force: true }).catch(() => undefined)
    throw e
  }
}

/** The records on disk and in memory. Writes run one after another; memory changes first, so the page is never behind. */
export class RentalLedger {
  private readonly items = new Map<string, RentalEntry>()
  private loading: Promise<void> | null = null
  private writes: Promise<unknown> = Promise.resolve()
  private bad: string[] = []
  /** Records whose last change is not on the disk. */
  private readonly unsaved = new Set<string>()

  constructor(
    readonly dir: string,
    private readonly write: (path: string, text: string) => Promise<void> = writeFlushed
  ) {}

  /** Reads the folder once. A file that cannot be read is a problem to show, never "no rental". */
  load(): Promise<void> {
    this.loading ??= this.loadNow().catch((e) => {
      this.loading = null // tried again next time
      throw e
    })
    return this.loading
  }

  private async loadNow(): Promise<void> {
    let names: string[]
    try {
      names = await readdir(this.dir)
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return
      this.bad = [`The folder with the records of rented machines could not be read (${this.dir}).`]
      throw new Error(this.bad[0])
    }
    const bad: string[] = []
    for (const name of names) {
      const id = /^([A-Za-z0-9-]{1,64})\.json$/.exec(name)?.[1]
      if (!id || this.items.has(id)) continue
      const path = win32.join(this.dir, name)
      try {
        if ((await stat(path)).size > MAX_ENTRY_BYTES) throw new Error('too large')
        this.items.set(id, parseEntry(await readFile(path, 'utf8'), id))
      } catch {
        bad.push(`The record of a rented machine could not be read (${path}), so the app cannot tell whether that machine is gone.`)
      }
    }
    this.bad = bad
  }

  /** Plain sentences about records that could not be read. */
  problems(): string[] {
    return [...this.bad]
  }

  all(): RentalEntry[] {
    return [...this.items.values()].map((e) => ({ ...e, instances: [...e.instances] }))
  }

  get(id: string): RentalEntry | null {
    return this.all().find((e) => e.id === id) ?? null
  }

  private save(entry: RentalEntry): Promise<void> {
    const text = `${JSON.stringify(entry, null, 2)}\n`
    const p = this.writes.then(() => this.write(win32.join(this.dir, `${entry.id}.json`), text))
    this.writes = p.catch(() => undefined)
    return p
  }

  /** Adds the record of a run that is about to start. Resolves only once it is on the disk; throws otherwise. */
  async create(entry: RentalEntry): Promise<void> {
    if (!ID_RULE.test(entry.id) || !LABEL_RULE.test(entry.label)) throw new Error('Invalid job id.')
    // Also one that could not be read: it may be all that is known about a machine that still runs.
    const there = await stat(win32.join(this.dir, `${entry.id}.json`)).then(() => true, (e: NodeJS.ErrnoException) => e.code !== 'ENOENT')
    if (there || this.items.has(entry.id)) throw new Error('There is a rental record of that run already.')
    await this.save(entry)
    this.items.set(entry.id, { ...entry, instances: [...entry.instances] })
  }

  /** Changes a record. The change counts at once; rejects when it could not be written (memory keeps it). */
  async update(id: string, patch: Partial<Pick<RentalEntry, 'offer' | 'account' | 'state' | 'closedAt' | 'seenAlive'>> & { addInstances?: number[] }): Promise<void> {
    const e = this.items.get(id)
    if (!e) return
    const { addInstances = [], ...rest } = patch
    const next: RentalEntry = { ...e, ...rest, instances: [...new Set([...e.instances, ...addInstances.filter(isId)])] }
    if (JSON.stringify(next) === JSON.stringify(e) && !this.unsaved.has(id)) return
    this.items.set(id, next)
    this.unsaved.add(id)
    await this.save(next)
    // Only when nothing changed it meanwhile: a later change has its own save.
    if (this.items.get(id) === next) this.unsaved.delete(id)
  }

  /** Tries again to save every record whose last change is not on the disk; resolves with the ids that are saved now. */
  async saveAgain(): Promise<string[]> {
    const done: string[] = []
    for (const id of [...this.unsaved]) {
      // Still unsaved: another change came meanwhile and could not be written.
      if ((await this.update(id, {}).then(() => true, () => false)) && !this.unsaved.has(id)) done.push(id)
    }
    return done
  }

  async whenIdle(): Promise<void> {
    await this.writes
  }
}

// ---------------------------------------------------------------------------------------------------------------
// what rental_check.py answers

export interface RentalAnswer {
  account: string | null
  /** The whole list of the account was read (an HTTP 200 of the right shape). */
  complete: boolean
  error: string | null
  entries: Map<string, { listed: QuantRentalInstance[]; known: Map<number, 'gone' | 'alive' | 'unknown'> }>
  strangers: QuantRentalStranger[]
}

const lastLine = (stdout: string, tag: string): Record<string, unknown> | null => {
  const lines = stdout.split(/\r?\n/).filter((l) => l.trim() !== '')
  const last = lines[lines.length - 1] ?? ''
  if (!last.startsWith(`${tag} `)) return null
  try {
    const o = JSON.parse(last.slice(tag.length + 1)) as unknown
    return o && typeof o === 'object' && !Array.isArray(o) ? (o as Record<string, unknown>) : null
  } catch {
    return null
  }
}

const instanceOf = (v: unknown): QuantRentalInstance | null => {
  const o = v as { id?: unknown; status?: unknown; dph?: unknown } | null
  if (!o || typeof o !== 'object' || !isId(o.id)) return null
  return { id: o.id, status: typeof o.status === 'string' && o.status ? o.status.slice(0, 40) : null, dph: finite(o.dph) ? o.dph : null }
}

/**
 * The last line `RULZ_RENTALS {...}`, or null when it is missing or not of the agreed shape. Anything odd inside (a row
 * that cannot be read) makes the whole answer null: a machine must not get lost in a row this app skipped.
 */
export function parseRentals(stdout: string): RentalAnswer | null {
  const o = lastLine(stdout, 'RULZ_RENTALS')
  if (!o || typeof o.complete !== 'boolean' || !Array.isArray(o.entries) || !Array.isArray(o.strangers)) return null
  if (o.error !== null && typeof o.error !== 'string') return null
  const entries: RentalAnswer['entries'] = new Map()
  for (const row of o.entries as unknown[]) {
    const r = row as { id?: unknown; listed?: unknown; known?: unknown } | null
    if (!r || typeof r !== 'object' || typeof r.id !== 'string' || !Array.isArray(r.listed) || !Array.isArray(r.known)) return null
    const listed = r.listed.map(instanceOf)
    if (listed.some((x) => x === null)) return null
    const known = new Map<number, 'gone' | 'alive' | 'unknown'>()
    for (const k of r.known as Array<{ id?: unknown; state?: unknown } | null>) {
      if (!k || typeof k !== 'object' || !isId(k.id) || (k.state !== 'gone' && k.state !== 'alive' && k.state !== 'unknown')) return null
      // Two rows for one id that differ: the worse one counts.
      const before = known.get(k.id)
      known.set(k.id, before === undefined || before === k.state ? k.state : before === 'alive' || k.state === 'alive' ? 'alive' : 'unknown')
    }
    if (entries.has(r.id)) return null
    entries.set(r.id, { listed: listed as QuantRentalInstance[], known })
  }
  const strangers: QuantRentalStranger[] = []
  for (const row of o.strangers as unknown[]) {
    const i = instanceOf(row)
    const label = (row as { label?: unknown } | null)?.label
    if (!i || typeof label !== 'string') return null
    strangers.push({ ...i, label: label.slice(0, 120) })
  }
  return { account: accountId(o.account), complete: o.complete, error: o.error as string | null, entries, strangers }
}

/** The last line `RULZ_DESTROY {...}`; null when it is missing or odd (then nothing is known about the destroy). */
export function parseDestroy(stdout: string): { ok: boolean; error: string | null } | null {
  const o = lastLine(stdout, 'RULZ_DESTROY')
  if (!o || typeof o.ok !== 'boolean' || (o.error !== null && typeof o.error !== 'string')) return null
  return { ok: o.ok, error: o.error as string | null }
}

// ---------------------------------------------------------------------------------------------------------------
// the rule

/** Why it is not known whether a rental is gone. */
export type RentalDoubt =
  /** vast.ai could not be asked, or its answer could not be read. */
  | 'no-answer'
  /** vast.ai did not send the whole list of machines. */
  | 'partial-list'
  /** The vast.ai key belongs to another account than the one that rented. */
  | 'other-account'
  /** It is not known which account rented, or which one was asked. */
  | 'no-account'
  /** The run may have asked for a machine and never learned its number: an empty list proves nothing. */
  | 'no-id'
  /** A machine this run had could not be looked up. */
  | 'id-unknown'

/** `lastSeen`: vast.ai gave no newer answer about these machines than the one of that moment. */
export type RentalVerdict = { state: 'gone' } | { state: 'alive'; machines: QuantRentalInstance[]; lastSeen?: number } | { state: 'unknown'; why: RentalDoubt }

/**
 * Whether the machine of a run is gone. `sameKey`: the question was asked with the very key that rented (right after the
 * run), so it is the same account even when its number could not be read.
 *
 * A machine that is there is always reported, also by a partial answer. "Gone" needs all of: a complete list of the
 * account that rented; no live machine of this label in it; at least one known instance id; and each of those ids gone.
 */
export function rentalVerdict(entry: Pick<RentalEntry, 'id' | 'account' | 'instances'>, answer: RentalAnswer | null, sameKey = false): RentalVerdict {
  const row = answer?.entries.get(entry.id)
  if (!answer || !row) return { state: 'unknown', why: 'no-answer' }
  const machines = new Map(row.listed.map((m) => [m.id, m]))
  for (const [id, state] of row.known) if (state === 'alive' && !machines.has(id)) machines.set(id, { id, status: null, dph: null })
  if (machines.size) return { state: 'alive', machines: [...machines.values()] }
  // `complete` alone says whether the list is whole; with it, `error` can only be about the account (see below).
  if (!answer.complete) return { state: 'unknown', why: answer.error !== null ? 'no-answer' : 'partial-list' }
  if (!sameKey) {
    if (entry.account === null || answer.account === null) return { state: 'unknown', why: 'no-account' }
    if (entry.account !== answer.account) return { state: 'unknown', why: 'other-account' }
  }
  if (!entry.instances.length) return { state: 'unknown', why: 'no-id' }
  if (!entry.instances.every((id) => row.known.get(id) === 'gone')) return { state: 'unknown', why: 'id-unknown' }
  return { state: 'gone' }
}

/**
 * A machine that was seen alive stays alive until an answer shows the opposite: a whole list of the account that rented it,
 * without it, and its own number gone. No answer, a part of the list, or a key of another account says nothing about it.
 */
export function keepAlive(entry: Pick<RentalEntry, 'id' | 'account' | 'seenAlive'>, v: RentalVerdict, answer: RentalAnswer | null, sameKey = false): RentalVerdict {
  if (v.state === 'gone' || !entry.seenAlive) return v
  const row = answer?.entries.get(entry.id)
  const proof = !!answer?.complete && (sameKey || (entry.account !== null && answer.account === entry.account))
  const fresh = v.state === 'alive' ? v.machines : []
  const kept = entry.seenAlive.machines.filter((m) => !fresh.some((x) => x.id === m.id) && !(proof && row?.known.get(m.id) === 'gone'))
  if (!kept.length) return v
  return { state: 'alive', machines: [...fresh, ...kept], ...(fresh.length ? {} : { lastSeen: entry.seenAlive.at }) }
}

export const VAST_CONSOLE = 'https://cloud.vast.ai/instances/'

const moment = (at: number): string => {
  const d = new Date(at)
  const two = (n: number): string => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`
}

/** The verdict as plain sentences for the page, the log and the job's error. `asked` false: not asked in this session yet. */
export function rentalText(v: RentalVerdict, label: string | null, asked = true): string {
  const of = label ? ` (${label})` : ''
  if (v.state === 'gone') return 'The rented machine is destroyed: vast.ai lists no machine of this run any more.'
  if (v.state === 'alive') {
    const one = v.machines.length === 1
    if (v.lastSeen !== undefined) {
      const now = asked ? 'vast.ai could not be asked about it just now' : 'It has not been asked again in this session yet'
      return `vast.ai still listed instance ${v.machines.map((m) => m.id).join(', ')}${of} when it last answered (${moment(v.lastSeen)}). ${now}, so ${one ? 'it may still cost' : 'they may still cost'} money. Destroy ${one ? 'it' : 'them'} here or in the vast.ai console now: ${VAST_CONSOLE}`
    }
    return `vast.ai still lists instance ${v.machines.map((m) => m.id).join(', ')}${of}. ${one ? 'It costs' : 'They cost'} money until ${one ? 'it is' : 'they are'} destroyed. Destroy ${one ? 'it' : 'them'} here or in the vast.ai console now: ${VAST_CONSOLE}`
  }
  const why: Record<RentalDoubt, string> = {
    'no-answer': 'vast.ai could not be asked whether the rented machine is gone',
    'partial-list': 'vast.ai did not send the whole list of machines, so it is not certain that the rented machine is gone',
    'other-account': 'The vast.ai key in use belongs to another account than the one that rented this machine, so it cannot be checked',
    'no-account': 'It is not known whether the vast.ai key in use belongs to the account that rented this machine, so it cannot be checked',
    'no-id': 'This run asked vast.ai for a machine and never learned its number. vast.ai lists none with its label now, but a machine may still exist',
    'id-unknown': 'vast.ai did not say what became of the rented machine'
  }
  return `${why[v.why]}${of}. Check the vast.ai console now: ${VAST_CONSOLE}`
}
