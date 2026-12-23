// A real temp folder for the LoRA merge tests: a models folder (with an empty loras folder), a base folder for the
// staging folders, and the settings that point at them. Paths are real paths (links resolved), as the service sees them.
import { mkdirSync, mkdtempSync, realpathSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '../src/shared/types'

export interface LoraEnv {
  dir: string
  models: string
  loras: string
  base: string
  /** `<base>\lora-merge`, where the service stages its jobs (made by the service itself). */
  staging: string
  settings: () => OwnServerSettings
  cleanup: () => void
}

export function makeLoraEnv(): LoraEnv {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), 'rulz-lora-')))
  const models = join(dir, 'models')
  const loras = join(models, 'loras')
  const base = join(dir, 'base')
  mkdirSync(loras, { recursive: true })
  mkdirSync(base, { recursive: true })
  const settings = { ...DEFAULT_SETTINGS.ownServer, comfyDir: join(dir, 'comfy'), modelsDir: models, baseDir: base }
  return {
    dir,
    models,
    loras,
    base,
    staging: join(base, 'lora-merge'),
    settings: () => settings,
    cleanup: () => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }
}
