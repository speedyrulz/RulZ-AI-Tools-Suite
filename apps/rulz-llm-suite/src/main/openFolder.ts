import { promises as fs } from 'node:fs'

/**
 * Opens a folder with `open` (Electron's shell.openPath, which answers with an error text or ''). Every caller opens a folder;
 * opening any other path would run or open a file the window names.
 */
export async function openFolderPath(path: unknown, open: (path: string) => Promise<string>): Promise<void> {
  if (typeof path !== 'string' || !path) throw new Error('Only folders can be opened this way.')
  const isDir = await fs.stat(path).then(
    (s) => s.isDirectory(),
    (e: NodeJS.ErrnoException) => {
      if (e.code === 'ENOENT') throw new Error(`This folder does not exist: ${path}. If it is on another drive, check that the drive is connected.`)
      throw new Error(`Windows could not read ${path} (${e.code ?? e.message}).`)
    }
  )
  if (!isDir) throw new Error('Only folders can be opened this way.')
  const problem = await open(path)
  if (problem) throw new Error(problem)
}
