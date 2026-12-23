// What a llama.cpp build prints for llama-server --help. Asked once per build, for everyone who reads options out of it
// (engineOptions.ts and promptCache.ts), since starting the process can hold up a load.
import { promises as fs } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { runCapture } from './process'

const HELP_TIMEOUT_MS = 15_000
/** How long a build that did not answer is not asked again: each try can hold up a load for the whole timeout. */
const HELP_RETRY_MS = 10 * 60_000
const MAX_CHECKED_ENGINES = 8

export class HelpProbe {
  private readonly cache = new Map<string, { answer: Promise<string | null>; until: number }>()

  /** `capture` runs llama-server --help; injectable for tests. */
  constructor(private readonly capture: typeof runCapture = runCapture) {}

  /**
   * The help text, or null when the build could not be asked. Asked once per build (path, size and modification time), and
   * after a failed try again 10 minutes later. Never rejects.
   */
  async help(exe: string): Promise<string | null> {
    let key: string
    try {
      const s = await fs.stat(exe)
      key = `${resolve(exe)}|${s.size}|${s.mtimeMs}`
    } catch {
      return null
    }
    const known = this.cache.get(key)
    if (known && Date.now() < known.until) return known.answer
    const answer = this.capture(exe, ['--help'], dirname(exe), HELP_TIMEOUT_MS).then(
      (r) => (r.code !== 0 ? null : r.output),
      () => null
    )
    const asked = { answer, until: Infinity }
    this.cache.set(key, asked)
    if (this.cache.size > MAX_CHECKED_ENGINES) this.cache.delete(this.cache.keys().next().value!)
    const result = await answer
    if (result === null) asked.until = Date.now() + HELP_RETRY_MS
    return result
  }
}
