import { toast } from 'sonner'
import type { DamagedFile } from '@shared/ipc'
import { invoke, on } from './api'

/** Files found together (several at start, say) make one message. */
const GATHER_MS = 300
/** Long enough to be read by someone who comes back to the window later. */
const SHOW_MS = 120_000
const SHOWN = 5

const told = new Set<string>()
const key = (f: DamagedFile): string => f.keptAs ?? f.path
const nameOf = (path: string): string => path.split(/[\\/]/).at(-1) ?? path

/** The message for damaged files of the app, or null for none. */
export function damagedMessage(files: DamagedFile[]): { title: string; detail: string } | null {
  if (!files.length) return null
  if (files.length === 1) {
    const [f] = files
    return {
      title: `${nameOf(f.path)} was damaged, so what was in it is not used.`,
      detail: f.keptAs ? `The old file is kept as ${f.keptAs}` : 'No copy of the old file could be kept.'
    }
  }
  const lines = files.slice(0, SHOWN).map((f) => f.keptAs ?? `${f.path} (no copy could be kept)`)
  if (files.length > SHOWN) lines.push(`and ${files.length - SHOWN} more`)
  return { title: `${files.length} files were damaged, so what was in them is not used.`, detail: `The old files are kept as:\n${lines.join('\n')}` }
}

/** Tells the user, once per file, about the app's own files that could not be parsed; also those found before the window was there. */
export function watchDamagedFiles(): () => void {
  let waiting: DamagedFile[] = []
  let timer: ReturnType<typeof setTimeout> | null = null
  const add = (files: DamagedFile[]): void => {
    for (const f of files) {
      if (told.has(key(f))) continue
      told.add(key(f))
      waiting.push(f)
    }
    if (timer || !waiting.length) return
    timer = setTimeout(() => {
      timer = null
      const message = damagedMessage(waiting)
      const kept = waiting.find((f) => f.keptAs)?.keptAs
      waiting = []
      if (!message) return
      toast.warning(message.title, {
        description: message.detail,
        duration: SHOW_MS,
        ...(kept ? { action: { label: 'Show file', onClick: () => void invoke('shell:showItem', kept) } } : {})
      })
    }, GATHER_MS)
  }
  const off = on('app:damagedFile', (f) => add([f]))
  void invoke('app:damagedFiles')
    .then((files) => add(files ?? []))
    .catch(() => undefined)
  return off
}
