// A real temp folder for the Extract and Compare tests: ComfyUI's folder (with the venv python path of the settings), a
// models folder with some empty model files, and a base folder. Paths are real paths (links resolved).
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, win32 } from 'node:path'
import { DEFAULT_SETTINGS, type OwnServerSettings } from '../../src/shared/types'

export interface ModelsTree {
  dir: string
  comfy: string
  models: string
  base: string
  /** `<base>\lora-merge`: where the services stage their jobs. */
  staging: string
  settings: OwnServerSettings
  cleanup: () => void
}

/** `files`: paths below the models folder (`checkpoints/b.safetensors`); each is made as an empty file. */
export function makeModelsTree(files: string[] = []): ModelsTree {
  const dir = realpathSync(mkdtempSync(win32.join(tmpdir(), 'rulz-models-')))
  const comfy = win32.join(dir, 'ComfyUI')
  const models = win32.join(dir, 'models')
  const base = win32.join(dir, 'base')
  mkdirSync(models, { recursive: true })
  mkdirSync(comfy, { recursive: true })
  mkdirSync(base, { recursive: true })
  for (const f of files) {
    const p = win32.join(models, ...f.split('/'))
    mkdirSync(dirname(p), { recursive: true })
    writeFileSync(p, '')
  }
  return {
    dir,
    comfy,
    models,
    base,
    staging: win32.join(base, 'lora-merge'),
    settings: { ...DEFAULT_SETTINGS.ownServer, comfyDir: comfy, modelsDir: models, baseDir: base },
    cleanup: () => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }
}
