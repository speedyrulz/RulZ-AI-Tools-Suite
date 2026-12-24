import { join } from 'node:path'
import { z } from 'zod'
import { DEFAULT_SETTINGS, MAX_INSTRUCTION_CHARS, REASONING_EFFORTS } from '@shared/defaults'
import type { AppSettings, ReasoningEffort } from '@shared/types'
import { readJson, writeJsonAtomic } from './util/jsonFile'

const D = DEFAULT_SETTINGS

/**
 * An API key without the characters that can't be in one: an invisible or curly one copied from a web page would make
 * every request fail before it is sent.
 */
export const cleanApiKey = (key: string): string => key.replace(/[^\x21-\x7e]/g, '')

const samplingSchema = z.object({
  temperature: z.number().min(0).max(2).optional().catch(undefined),
  topP: z.number().min(0).max(1).optional().catch(undefined),
  topK: z.number().int().min(0).max(1000).optional().catch(undefined),
  repeatPenalty: z.number().min(0.5).max(2).optional().catch(undefined),
  maxOutputTokens: z.number().int().min(256).max(131072).optional().catch(undefined),
  thinking: z.enum(['on', 'off']).optional().catch(undefined),
  reasoningEffort: z.enum(REASONING_EFFORTS as [ReasoningEffort, ...ReasoningEffort[]]).optional().catch(undefined),
  thinkingBudget: z.number().int().min(0).max(131072).optional().catch(undefined),
  thinkingBudgetMessage: z.string().max(500).optional().catch(undefined)
})

const schema = z.object({
  serverUrl: z.string().catch(D.serverUrl),
  lastServerUrl: z.string().catch(D.lastServerUrl),
  apiKey: z.string().transform(cleanApiKey).catch(D.apiKey),
  model: z.string().catch(D.model),
  modelSampling: z.record(z.string(), samplingSchema).catch(D.modelSampling),
  approval: z.enum(['careful', 'balanced', 'handsoff']).catch(D.approval),
  maxSteps: z.number().int().min(5).max(500).catch(D.maxSteps),
  commandTimeoutMin: z.number().min(1).max(120).catch(D.commandTimeoutMin),
  theme: z.enum(['dark', 'light', 'system']).catch(D.theme),
  projectsDir: z.string().min(1).catch(D.projectsDir),
  instructions: z
    .string()
    .transform((s) => s.trim().slice(0, MAX_INSTRUCTION_CHARS))
    .catch(D.instructions),
  firstRunDone: z.boolean().catch(D.firstRunDone),
  remoteEnabled: z.boolean().catch(D.remoteEnabled),
  remotePort: z.number().int().min(1024).max(65535).catch(D.remotePort),
  remoteToken: z.string().catch(D.remoteToken),
  remoteStayAwake: z.boolean().catch(D.remoteStayAwake),
  keepThinkingOpen: z.boolean().catch(D.keepThinkingOpen),
  notifyWhenNeeded: z.boolean().catch(D.notifyWhenNeeded),
  reRecording: z.boolean().catch(D.reRecording),
  modelRental: z.boolean().catch(D.modelRental),
  modelCloud: z.boolean().catch(D.modelCloud)
})

export function parseSettings(raw: unknown): AppSettings {
  const obj = raw && typeof raw === 'object' ? raw : {}
  return schema.parse({ ...D, ...obj })
}

type Checked = Record<string, { unwrap(): z.ZodType } | undefined>
const fits = (fields: Checked, key: string, value: unknown): boolean => !!fields[key]?.unwrap().safeParse(value).success

/**
 * A change without the values that aren't allowed, so those settings stay as they are. (The defaults in the schema are
 * for reading the file: here they would turn "careful" into "balanced".)
 */
function allowedChanges(current: AppSettings, patch: Partial<AppSettings>): Partial<AppSettings> {
  const out: Record<string, unknown> = {}
  for (const [key, given] of Object.entries(patch)) {
    let value: unknown = given
    if (key === 'modelSampling' && given && typeof given === 'object') {
      value = Object.fromEntries(
        Object.entries(given).map(([model, sampling]) => {
          const before = (current.modelSampling[model] ?? {}) as Record<string, unknown>
          if (!sampling || typeof sampling !== 'object') return [model, before]
          // null, like a value left out, clears the setting.
          return [model, Object.fromEntries(Object.entries(sampling).map(([k, v]) => [k, v === null || fits(samplingSchema.shape as Checked, k, v) ? v : before[k]]))]
        })
      )
    }
    if (fits(schema.shape as Checked, key, value)) out[key] = value
  }
  return out
}

export class SettingsStore {
  private settings: AppSettings = D
  private readonly path: string

  constructor(dir: string) {
    this.path = join(dir, 'settings.json')
  }

  /** The file was there but couldn't be read: it is read again before the next save, so that save can't wipe it. */
  private unread = false

  async init(): Promise<void> {
    try {
      this.settings = parseSettings(await readJson(this.path, {}))
      this.unread = false
    } catch {
      // Start with the defaults rather than not at all.
      this.unread = true
    }
  }

  get(): AppSettings {
    return this.settings
  }

  async update(patch: Partial<AppSettings>): Promise<AppSettings> {
    if (this.unread) await this.init()
    if (this.unread) {
      // Still unreadable: saving now would write the defaults over the file (API key, phone code ...).
      throw new Error('Your settings file could not be read, so nothing was saved. Close other programs that may hold it and try again.')
    }
    this.settings = parseSettings({ ...this.settings, ...allowedChanges(this.settings, patch) })
    await writeJsonAtomic(this.path, this.settings)
    return this.settings
  }
}
