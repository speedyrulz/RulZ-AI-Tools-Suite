// Saved compare sessions (feature 3): one JSON file per session under <userData>/compare/sessions, like the writing
// benchmark's runs. A file that cannot be read or validated is listed as damaged and never rewritten.
import { promises as fs } from 'node:fs'
import { join } from 'node:path'
import { cleanSession, COMPARE_ID_RE, type CompareEntry, type CompareSession } from '@shared/compare'
import { parseSampling } from '../settings/schema'
import { writeJsonAtomic } from '../util/jsonFile'

export class CompareStore {
  private readonly dir: string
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
    return Promise.all(
      files
        .filter((file) => file.endsWith('.json'))
        .sort()
        .map(async (file): Promise<CompareEntry> => {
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
        })
    )
  }

  async save(raw: CompareSession): Promise<CompareSession> {
    const result = cleanSession(raw)
    if (!result.ok) throw new Error(result.problem)
    const session = this.normalized(result.session)
    await writeJsonAtomic(this.path(session.id), session)
    return session
  }

  async delete(id: string): Promise<void> {
    await fs.rm(this.path(id), { force: true })
  }
}
