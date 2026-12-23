// The names a copy gets when its own name is taken.
import { win32 } from 'node:path'

/** Gives the name for try 0, 1, 2, … */
export type NameSeries = (attempt: number) => string

function split(name: string, isFolder: boolean): [string, string] {
  if (isFolder) return [name, '']
  const ext = win32.extname(name)
  return [name.slice(0, name.length - ext.length), ext]
}

/** "Name (2).txt", "Name (3).txt", … */
export function keepBothNames(name: string, isFolder: boolean): NameSeries {
  const [base, ext] = split(name, isFolder)
  return (n) => `${base} (${n + 2})${ext}`
}

/** "Name - Copy.txt", "Name - Copy (2).txt", … */
export function copyNames(name: string, isFolder: boolean): NameSeries {
  const [base, ext] = split(name, isFolder)
  return (n) => (n === 0 ? `${base} - Copy${ext}` : `${base} - Copy (${n + 1})${ext}`)
}

/** "New folder", "New folder (2)", … */
export const newFolderNames: NameSeries = (n) => (n === 0 ? 'New folder' : `New folder (${n + 1})`)
