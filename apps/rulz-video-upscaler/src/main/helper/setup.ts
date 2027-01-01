// Which server and which model the person chose: helper.json in the app's data folder. Every field is checked, also those of the file.
import type { HelperPatch, HelperServer, HelperSetup } from '@shared/helper'
import { fileProblem, UserError } from '../errors'
import { isRecord, JsonFile } from '../files'
import { readAddress, type Address } from './place'

const SERVERS: readonly HelperServer[] = ['ollama', 'lmstudio', 'llmsuite', 'openrouter', 'other']
/** Where each one is when nobody changed it. RulZ LLM Suite took its port over from LM Studio. */
export const USUAL: Record<HelperServer, string> = {
  ollama: 'http://127.0.0.1:11434/v1',
  lmstudio: 'http://127.0.0.1:1234/v1',
  llmsuite: 'http://127.0.0.1:1234/v1',
  openrouter: 'https://openrouter.ai/api/v1',
  other: ''
}
export const NAMES: Record<HelperServer, string> = { ollama: 'Ollama', lmstudio: 'LM Studio', llmsuite: 'RulZ LLM Suite', openrouter: 'OpenRouter', other: 'The server' }

export const NOT_SET: HelperSetup = { server: null, url: '', model: '', sharesCard: false, agreed: null }

const isModel = (v: unknown): v is string => typeof v === 'string' && v.length <= 300 && !/[\p{Cc}]/u.test(v)

/** What was chosen for a server before another one was. */
type Kept = Pick<HelperSetup, 'url' | 'model' | 'sharesCard'>
export type KeptSetups = Partial<Record<HelperServer, Kept>>

/** null when there is none that can be used. */
export function addressOf({ server, url }: Pick<HelperSetup, 'server' | 'url'>): Address | null {
  if (!server || !url) return null
  try {
    return readAddress(url)
  } catch {
    return null
  }
}

/** null when it is no patch at all. */
export function checkPatch(given: unknown): HelperPatch | null {
  if (!isRecord(given)) return null
  const fine: Record<string, (v: unknown) => boolean> = {
    server: (v) => v === null || SERVERS.includes(v as HelperServer),
    url: (v) => typeof v === 'string',
    model: isModel,
    sharesCard: (v) => typeof v === 'boolean'
  }
  return Object.entries(given).every(([key, value]) => Object.hasOwn(fine, key) && fine[key](value)) ? given : null
}

/** As a server is at first. */
const usual = (server: HelperServer | null): Kept => {
  const url = server ? USUAL[server] : ''
  return { url, model: '', sharesCard: addressOf({ server, url })?.place === 'pc' }
}

/** The setup after a change. Throws a sentence when the address cannot be used. `kept`: one wrong click on another server must not cost what
 *  was typed for this one. */
export function change(now: HelperSetup, patch: HelperPatch, kept: KeptSetups = {}): HelperSetup {
  const next = { ...now }
  if (patch.server !== undefined && patch.server !== now.server) Object.assign(next, { server: patch.server }, usual(patch.server), patch.server && kept[patch.server])
  const before = addressOf(next)
  if (patch.url !== undefined) {
    if (!next.server) throw new UserError('Choose a server first.')
    const { url } = readAddress(patch.url)
    if (next.server === 'openrouter' && url !== USUAL.openrouter) throw new UserError('OpenRouter has only this address. For another one choose Another server.')
    next.url = url
  }
  const after = addressOf(next)
  if (before?.origin !== after?.origin) Object.assign(next, { model: '', sharesCard: after?.place === 'pc' })
  if (patch.model !== undefined) next.model = patch.model.trim()
  if (patch.sharesCard !== undefined) next.sharesCard = patch.sharesCard
  return next
}

function read(saved: unknown): HelperSetup {
  if (!isRecord(saved)) return NOT_SET
  const server = SERVERS.find((s) => s === saved.server)
  if (!server) return NOT_SET
  const given = typeof saved.url === 'string' ? addressOf({ server, url: saved.url }) : null
  const url = server === 'openrouter' || !given ? USUAL[server] : given.url
  return {
    server,
    url,
    // A model belongs to its server.
    model: isModel(saved.model) && url === saved.url ? saved.model : '',
    sharesCard: typeof saved.sharesCard === 'boolean' ? saved.sharesCard : addressOf({ server, url })?.place === 'pc',
    agreed: typeof saved.agreed === 'string' && addressOf({ server, url: saved.agreed })?.origin === saved.agreed ? saved.agreed : null
  }
}

function readKept(saved: unknown): KeptSetups {
  const all = isRecord(saved) && isRecord(saved.kept) ? saved.kept : {}
  return Object.fromEntries(SERVERS.filter((server) => isRecord(all[server])).map((server) => {
    const { url, model, sharesCard } = read({ ...(all[server] as object), server })
    return [server, { url, model, sharesCard }]
  }))
}

export class HelperSetupFile {
  private now: HelperSetup
  private others: KeptSetups
  private readonly file: JsonFile

  constructor(path: string) {
    this.file = new JsonFile(path)
    const saved = this.file.read()
    this.now = read(saved)
    this.others = readKept(saved)
  }

  get(): HelperSetup {
    return this.now
  }

  /** What was chosen for each server before. */
  get kept(): KeptSetups {
    return this.others
  }

  /** It counts from now on, also when it could not be written. */
  async set(next: HelperSetup): Promise<void> {
    this.now = next
    const { server, url, model, sharesCard } = next
    if (server) this.others = { ...this.others, [server]: { url, model, sharesCard } }
    await this.file.write({ ...next, kept: this.others }).catch((e: unknown) => {
      throw new UserError(`${fileProblem(e, 'The choice could not be saved')} It counts until the app is closed.`)
    })
  }

  idle(): Promise<void> {
    return this.file.idle()
  }
}
