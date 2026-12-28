// The load settings a job uses for a model it loads itself (a benchmark or compare candidate).
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { LoadConfig } from '@shared/types'
import { useApp } from '../stores/app'
import { invoke } from './api'

/** The app's default load settings as this model takes them: their extra arguments are llama-server's, and Basalt would refuse to start on them. */
export function appLoadConfig(modelId: string): LoadConfig {
  const app = useApp.getState().settings?.defaultLoadConfig ?? DEFAULT_LOAD_CONFIG
  return /\.basalt$/i.test(modelId) ? { ...app, extraArgs: '' } : app
}

/** The model's own saved load settings, else the app default, else the built-in default. */
export async function savedLoadConfig(modelId: string): Promise<LoadConfig> {
  const fallback = appLoadConfig(modelId)
  try {
    return (await invoke('models:getDefaults', modelId))?.config ?? fallback
  } catch {
    return fallback
  }
}
