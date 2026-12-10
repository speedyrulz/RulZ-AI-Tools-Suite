// The guided story file, <project>/.rulz/guided/guided.json (docs/guided-writing-design.md, section 4). A project is a
// guided story when this file exists. Every write checks the `rev` the caller based it on, raises it by one, keeps
// unknown keys and goes through writeBytesAtomic into .rulz/tmp (paths checked with assertAppPath); writes to one
// project run one after the other. A file that does not parse is reported as damaged and never written over.
// No Electron imports: tests run it on a temp folder.
import { promises as fs } from 'node:fs'
import { join, resolve } from 'node:path'
import {
  DEFAULT_GUIDED_SETUP,
  GUIDED_FORMAT,
  GUIDED_STALE_MESSAGE,
  parseGuidedStory,
  serializeGuidedStory,
  type GuidedChange,
  type GuidedLength,
  type GuidedPlanning,
  type GuidedSetup,
  type GuidedStory
} from '@shared/guided'
import { decodeBytes, readBytes, realInside, writeBytesAtomic } from '../novel/files'

/** Where the file lives, relative to the project folder. */
export const GUIDED_FILE = ['.rulz', 'guided', 'guided.json'] as const

export const GUIDED_DAMAGED_PREFIX = 'The guided story file is damaged'
export const NOT_GUIDED_MESSAGE = 'This project is not a guided story yet.'

/** A changing call based on an old `rev`: the screen reloads the story. */
export class GuidedStaleError extends Error {
  constructor() {
    super(GUIDED_STALE_MESSAGE)
  }
}

export interface GuidedRead {
  story: GuidedStory | null
  /** Set when guided.json exists but does not parse (or cannot be read). */
  damaged: string | null
}

export interface GuidedStoreDeps {
  /** Called after every write (guided:changed to the window and the phones). A failing listener never fails the write. */
  emit?: (change: GuidedChange) => void
  now?: () => Date
}

const PLANNING: readonly GuidedPlanning[] = ['chapters', 'full']
const LENGTHS: readonly GuidedLength[] = ['short', 'novella', 'novel']

const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/**
 * Checks a setup patch from a client: only the three known keys, each with an allowed value. Throws with a sentence
 * (a wrong value is refused, never quietly replaced by the default).
 */
export function checkSetupPatch(raw: unknown): Partial<GuidedSetup> {
  if (!isRecord(raw)) throw new Error('The guided story settings are missing.')
  const out: Partial<GuidedSetup> = {}
  for (const [key, value] of Object.entries(raw)) {
    if (value === undefined) continue
    if (key === 'planning') {
      if (!PLANNING.includes(value as GuidedPlanning)) throw new Error('The planning style must be "chapters" or "full".')
      out.planning = value as GuidedPlanning
    } else if (key === 'length') {
      if (!LENGTHS.includes(value as GuidedLength)) throw new Error('The story length must be "short", "novella" or "novel".')
      out.length = value as GuidedLength
    } else if (key === 'continuityModelId') {
      if (value !== null && (typeof value !== 'string' || value.length > 500)) throw new Error('The continuity model must be a model id or none.')
      out.continuityModelId = typeof value === 'string' && value.trim() ? value : null
    } else {
      throw new Error(`"${key}" is not a guided story setting.`)
    }
  }
  return out
}

/** The text of each bible file (by entry id), read without touching the Writing store's hashes or snapshots. */
export async function bibleFileTexts(folder: string, ids: string[]): Promise<{ id: string; text: string }[]> {
  const out: { id: string; text: string }[] = []
  for (const id of ids) {
    if (!/^[^/\\]+$/.test(id) || id === '.' || id === '..') continue
    const path = join(folder, 'bible', `${id}.md`)
    if (!(await realInside(folder, path))) continue
    const bytes = await readBytes(folder, path).catch(() => null)
    if (bytes) out.push({ id, text: decodeBytes(bytes).text })
  }
  return out
}

export class GuidedStore {
  /** Per project: reads and writes of guided.json run one after the other. */
  private chains = new Map<string, Promise<unknown>>()
  private readonly now: () => Date

  constructor(private readonly deps: GuidedStoreDeps = {}) {
    this.now = deps.now ?? (() => new Date())
  }

  private path(folder: string): string {
    return join(resolve(folder), ...GUIDED_FILE)
  }

  private serial<T>(folder: string, fn: () => Promise<T>): Promise<T> {
    const key = keyOf(folder)
    const prev = this.chains.get(key) ?? Promise.resolve()
    const next = prev.catch(() => undefined).then(fn)
    this.chains.set(key, next)
    const cleanup = (): void => {
      if (this.chains.get(key) === next) this.chains.delete(key)
    }
    next.then(cleanup, cleanup)
    return next
  }

  private async readNow(folder: string): Promise<GuidedRead> {
    const root = resolve(folder)
    let bytes: Buffer | null
    try {
      bytes = await readBytes(root, this.path(root))
    } catch (e) {
      return { story: null, damaged: `${GUIDED_DAMAGED_PREFIX}: it could not be read (${errText(e)}).` }
    }
    if (!bytes) return { story: null, damaged: null }
    const parsed = parseGuidedStory(bytes.toString('utf8'))
    if ('damaged' in parsed) return { story: null, damaged: `${GUIDED_DAMAGED_PREFIX}: ${parsed.damaged}` }
    return { story: parsed.story, damaged: null }
  }

  private async writeNow(folder: string, story: GuidedStory): Promise<void> {
    const root = resolve(folder)
    const bytes = Buffer.from(serializeGuidedStory(story), 'utf8')
    await writeBytesAtomic(root, this.path(root), join(root, '.rulz', 'tmp'), bytes)
    try {
      this.deps.emit?.({ folder: root, story })
    } catch (e) {
      console.warn('Guided: change listener failed:', e)
    }
  }

  /** The story, or null when the project is not a guided story; `damaged` when the file exists and does not parse. */
  read(folder: string): Promise<GuidedRead> {
    return this.serial(folder, () => this.readNow(folder))
  }

  /** Makes the project a guided story. Refused when guided.json already exists (a damaged one included). */
  async start(folder: string, setup: Partial<GuidedSetup>): Promise<GuidedStory> {
    const clean = checkSetupPatch(setup)
    return this.serial(folder, async () => {
      const now = await this.readNow(folder)
      if (now.damaged) throw new Error(`${now.damaged} It was not changed. Fix or remove it in the project's .rulz\\guided folder.`)
      if (now.story) throw new Error('This project is already a guided story.')
      // A file that appeared under a link or as a folder is not replaced either.
      const st = await fs.lstat(this.path(folder)).catch(() => null)
      if (st) throw new Error('This project is already a guided story.')
      const story: GuidedStory = {
        format: GUIDED_FORMAT,
        rev: 1,
        createdAt: this.now().toISOString(),
        setup: { ...DEFAULT_GUIDED_SETUP, ...clean }
      }
      await this.writeNow(folder, story)
      return story
    })
  }

  /**
   * Changes the setup. `rev` must be the file's rev (else GuidedStaleError); `check` may refuse the change by throwing
   * (it runs inside the project's queue, on the story as it is on disk). A patch that changes nothing is not written.
   */
  async setSetup(folder: string, rev: unknown, patch: unknown, check?: (story: GuidedStory, patch: Partial<GuidedSetup>) => void | Promise<void>): Promise<GuidedStory> {
    if (typeof rev !== 'number' || !Number.isInteger(rev)) throw new Error('The request does not say which version of the guided story it is based on.')
    const clean = checkSetupPatch(patch)
    return this.serial(folder, async () => {
      const now = await this.readNow(folder)
      if (now.damaged) throw new Error(`${now.damaged} It was not changed.`)
      if (!now.story) throw new Error(NOT_GUIDED_MESSAGE)
      if (now.story.rev !== rev) throw new GuidedStaleError()
      await check?.(now.story, clean)
      const setup = { ...now.story.setup, ...clean }
      const same = (Object.keys(clean) as (keyof GuidedSetup)[]).every((k) => now.story!.setup[k] === setup[k])
      if (same) return now.story
      const next: GuidedStory = { ...now.story, rev: now.story.rev + 1, setup }
      await this.writeNow(folder, next)
      return next
    })
  }
}
