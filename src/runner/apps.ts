import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { obj } from '@shared/flow/contract'
import { readJson } from './files'

/** How an app's job command is started, as the launcher wrote it to `<userData>/flow/apps.json`. */
export interface JobApp {
  name: string
  dir: string
  program: string
  /** What comes before the verb: `-m <module>`. */
  args: string[]
  kinds: string[]
  version: string | null
}

const text = (v: unknown): v is string => typeof v === 'string' && v !== ''
const texts = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === 'string')

/** The app, or a sentence that says why it cannot do a step now. Read again for every command: the launcher renews the file. */
export function findJobApp(userData: string, id: string): JobApp | string {
  let all: unknown
  try {
    all = readJson(join(userData, 'flow', 'apps.json'), 1024 * 1024)
  } catch {
    all = undefined
  }
  const a = obj(all) && all.version === 1 && obj(all.apps) && Object.hasOwn(all.apps, id) ? all.apps[id] : undefined
  if (!obj(a) || !text(a.name)) return 'The launcher does not know the app of this step. Start the workflow from the launcher again.'
  if (text(a.problem)) return a.problem
  if (!text(a.dir) || !text(a.program) || !texts(a.args) || !texts(a.kinds)) return `Update ${a.name} first.`
  if (!existsSync(a.program)) return `A part of ${a.name} is missing. Repair it first.`
  return { name: a.name, dir: a.dir, program: a.program, args: a.args, kinds: a.kinds, version: text(a.version) ? a.version : null }
}
