// The settings of the Workflows window, in `<userData>/flow/settings.json`. Written by the launcher; the runner reads
// `keepAwake` from it at every change of a workflow's status. Pure: both sides read the file with the same rules.
import { obj } from './contract'
import type { FlowSettings } from './window'

/** Whether the launcher's top bar shows the Workflows button: unless it was turned off in the launcher's Settings. */
export const workflowsOn = (setting: boolean | undefined): boolean => setting !== false

export interface StoredFlowSettings extends FlowSettings {
  /** Where new runs are saved; null: the default (Documents\RulZ Workflows). */
  runsFolder: string | null
}

export const FLOW_SETTINGS_DEFAULTS: StoredFlowSettings = { keepAwake: true, theme: 'dark', runsFolder: null }

/** The settings in a `settings.json`. Each value that is missing or not valid is its default; nothing is refused whole. */
export function readFlowSettings(x: unknown): StoredFlowSettings {
  const s: StoredFlowSettings = { ...FLOW_SETTINGS_DEFAULTS }
  if (!obj(x)) return s
  if (typeof x.keepAwake === 'boolean') s.keepAwake = x.keepAwake
  if (x.theme === 'dark' || x.theme === 'light') s.theme = x.theme
  if (typeof x.runsFolder === 'string' && x.runsFolder.trim() !== '' && x.runsFolder.length <= 1000) s.runsFolder = x.runsFolder
  return s
}
