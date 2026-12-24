// The small file that says the low-credit warning was given (see rentals.ts), so a restart does not repeat it. It holds
// no key, hash or amount.
import { readFile, unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { renameRetrying } from './archive'

/** null: a run that must write nothing. Any run but the installed launcher has a name of its own. */
export function rentalNotesFile(mode: 'real' | 'preview' | 'off', userData: string): string | null {
  if (mode === 'off') return null
  return join(userData, mode === 'real' ? 'rentals-notes.json' : 'rentals-notes-demo.json')
}

export function rentalNotes(file: string | null): { readNote(): Promise<string | null>; writeNote(text: string | null): Promise<void> } {
  return {
    readNote: async () => (file === null ? null : await readFile(file, 'utf8').catch(() => null)),
    writeNote: async (text) => {
      if (file === null) return
      if (text === null) return unlink(file).catch(() => undefined)
      const tmp = `${file}.tmp`
      try {
        await writeFile(tmp, text, 'utf8')
        await renameRetrying(tmp, file)
      } catch (e) {
        await unlink(tmp).catch(() => undefined)
        throw e
      }
    }
  }
}
