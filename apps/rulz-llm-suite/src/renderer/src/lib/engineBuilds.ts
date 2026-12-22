// Words for the llama.cpp build picker (0.73.0).
import { shortBuildVersion } from '@shared/benchmark'
import type { EngineBuildChoice } from '@shared/types'

const SOURCE: Record<EngineBuildChoice['source'], string> = { app: "The app's engine (Settings)", updater: 'Built by the updater', previous: 'The build used before the last switch' }

/** "b13411" from llama-server's version line, or the line itself. */
export function shortVersion(v: string | undefined): string {
  return shortBuildVersion(v) || 'version unknown'
}

export function choiceLabel(c: EngineBuildChoice): string {
  if (!c.ok) return `${c.dir || SOURCE.app}: does not work`
  return c.source === 'app' ? `${SOURCE.app} · ${shortVersion(c.version)}` : `${shortVersion(c.version)} · ${c.dir}`
}
