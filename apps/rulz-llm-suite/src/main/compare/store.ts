// Saved compare sessions (feature 3): one JSON file per session under <userData>/compare/sessions, like the writing
// benchmark's runs. A file that cannot be read or validated is listed as damaged and never rewritten.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { cleanSession, COMPARE_ID_RE, type CompareEntry, type CompareSession } from '@shared/compare'
import { parseSampling } from '../settings/schema'
import { writeJsonAtomic } from '../util/jsonFile'
import { mapLimit } from '../util/mapLimit'

export class CompareStore {
  private readonly dir: string
  /** Saves and deletes of one session run one after the other, in the order they were asked for. */
  private readonly queues = new Map<string, Promise<unknown>>()
  /** Sessions deleted during this run: a save for one that arrives later (a delayed autosave) writes nothing, so it cannot bring the file back. */
  private readonly deleted = new Set<string>()
  constructor(userData: string) {
    this.dir = join(userData, 'compare', 'sessions')
  }

  private path(id: string): string {
    if (!COMPARE_ID_RE.test(id)) throw new Error('Invalid compare session id.')
    return join(this.dir, `${id}.json`)
  }

  /** The session with each candidate's sampling filled in where an older file lacks a field. */
  private normalized(session: CompareSession): CompareSession {
    return { ...session, a: { ...session.a, sampling: parseSampling(session.a.sampling) }, b: { ...session.b, sampling: parseSampling(session.b.sampling) } }
  }

  async list(): Promise<CompareEntry[]> {
    let files: string[]
    try {
      files = await fs.readdir(this.dir)
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return []
      throw err
    }
    // At most 4 files are read at once, so their raw texts are not all in memory together.
    return mapLimit(
      files
        .filter((file) => file.endsWith('.json'))
        .sort(),
      4,
      async (file): Promise<CompareEntry> => {
          const id = file.slice(0, -5)
          const path = join(this.dir, file)
          try {
            const parsed: unknown = JSON.parse((await fs.readFile(path, 'utf8')).replace(/^﻿/, ''))
            const result = cleanSession(parsed)
            if (!result.ok) return { ok: false, id, file: path, problem: result.problem }
            if (result.session.id !== id) return { ok: false, id, file: path, problem: 'Session id does not match its file name.' }
            return { ok: true, session: this.normalized(result.session) }
          } catch (err) {
            return { ok: false, id, file: path, problem: err instanceof Error ? err.message : 'Could not read session.' }
          }
        }
    )
  }

  private enqueue<T>(id: string, job: () => Promise<T>): Promise<T> {
    const run = (this.queues.get(id) ?? Promise.resolve()).then(job, job)
    const tail = run.catch(() => undefined)
    this.queues.set(id, tail)
    void tail.then(() => {
      if (this.queues.get(id) === tail) this.queues.delete(id)
    })
    return run
  }

  async save(raw: CompareSession): Promise<CompareSession> {
    const result = cleanSession(raw)
    if (!result.ok) throw new Error(result.problem)
    const session = this.normalized(result.session)
    const file = this.path(session.id)
    return this.enqueue(session.id, async () => {
      // Deleted after this save was asked for: the delete wins.
      if (!this.deleted.has(session.id)) await writeJsonAtomic(file, session)
      return session
    })
  }

  async delete(id: string): Promise<void> {
    const file = this.path(id)
    // The id counts as deleted only once the file is gone (fs.rm with force also succeeds when it never existed). A failed delete
    // marks nothing and throws: the session stays usable and saves queued behind it still write.
    await this.enqueue(id, async () => {
      await fs.rm(file, { force: true })
      this.deleted.add(id)
    })
  }
}
