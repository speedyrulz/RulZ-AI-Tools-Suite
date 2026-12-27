// How a llama.cpp build takes "Memory-map the model file" and "Keep model in RAM". Builds since b10105 have --load-mode;
// b10876 dropped --no-mmap and --mlock, and llama-server does not start with an option it does not know.
import type { LoadConfig } from '@shared/types'

/** 'mode' = --load-mode, 'flags' = --no-mmap and --mlock, 'none' = the build lists neither, 'failed' = it could not be asked. */
export type LoadModeSupport = 'mode' | 'flags' | 'none' | 'failed'

/** The first release with --load-mode. */
const LOAD_MODE_BUILD = 10105

/** An option at the start of a help line, after its short names; a mention in another option's text does not count. */
const listed = (help: string, flag: string): boolean => new RegExp(`^\\s{0,8}(?:-{1,2}[\\w-]+,\\s*)*${flag}(?![\\w-])`, 'm').test(help)

/** What a build's --help says; null = the build could not be asked. */
export function loadModeFromHelp(help: string | null): LoadModeSupport {
  if (help === null) return 'failed'
  if (listed(help, '--load-mode')) return 'mode'
  return listed(help, '--mlock') && listed(help, '--no-mmap') ? 'flags' : 'none'
}

/** The same for a rental's official release, by its tag (b12407). */
export function loadModeFromTag(tag: string): LoadModeSupport {
  const n = /^b(\d+)$/.exec(tag)
  return n && Number(n[1]) < LOAD_MODE_BUILD ? 'flags' : 'mode'
}

type MemorySettings = Pick<LoadConfig, 'useMmap' | 'useMlock'>

/** Whether the settings differ from what llama.cpp does by itself, so that a load has to pass something. */
export const wantsLoadMode = (c: MemorySettings): boolean => !c.useMmap || c.useMlock

/** The arguments for the two settings. */
export function loadModeArgs(c: MemorySettings, support: LoadModeSupport): string[] {
  if (!wantsLoadMode(c)) return []
  if (support === 'mode') return ['--load-mode', c.useMlock ? (c.useMmap ? 'mmap+mlock' : 'mlock') : 'none']
  if (support === 'flags') return [...(c.useMmap ? [] : ['--no-mmap']), ...(c.useMlock ? ['--mlock'] : [])]
  return []
}

/** The log line for settings that are left out; null when nothing is. */
export function loadModeNote(c: MemorySettings, support: LoadModeSupport): string | null {
  if (!wantsLoadMode(c) || support === 'mode' || support === 'flags') return null
  const why = support === 'failed' ? 'the options of this llama.cpp build could not be read' : 'this llama.cpp build does not have it'
  return `[option skipped] Memory-map / keep model in RAM: ${why}`
}
