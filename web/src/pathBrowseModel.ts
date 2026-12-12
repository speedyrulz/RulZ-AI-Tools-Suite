// Browse for a file or folder path (docs/new-ui-contract.md, "Parity release 4.105.0, slice J"): the routes' shapes and
// the texts of the in-page browser, which are the classic page's (webui.server_pick, webui.pick_path).
import { ApiError, sendJson } from './api'

export type PathKind = 'file' | 'dir'

export interface BrowseEntry {
  name: string
  path: string
}

export interface BrowseFile extends BrowseEntry {
  size: number
}

/** `POST /api/v1/browse/list`. */
export interface Listing {
  path: string
  /** The folder above, null at the root of a drive. */
  parent: string | null
  folders: BrowseEntry[]
  files: BrowseFile[]
  /** The folder could not be read: the reason. */
  error: string
  limit: number
  limited: boolean
  /** The suffixes the file box takes (".safetensors"), null for a folder pick or any file. */
  types: string[] | null
  all: boolean
  shortcuts: BrowseEntry[]
}

/** The classic tooltip of a Browse button, by whether the native dialog is used. */
export const BROWSE_TIP = { native: 'Browse', page: "Browse the server's files" }

export const titleOf = (kind: PathKind): string => (kind === 'dir' ? 'Choose a folder on the server' : 'Choose a file on the server')

/** The classic file sizes: "812 B", "1.5 KB", "4.2 GB". */
export function humanSize(n: number): string {
  let v = n
  for (const unit of ['B', 'KB', 'MB', 'GB']) {
    if (v < 1024 || unit === 'GB') return unit === 'B' ? `${v.toFixed(0)} B` : `${v.toFixed(1)} ${unit}`
    v /= 1024
  }
  return `${v.toFixed(1)} GB`
}

/** What a folder without entries says (the classic texts). */
export function emptyText(kind: PathKind, all: boolean, types: string[] | null): string {
  return kind === 'dir' || all || !types ? 'Empty folder' : `No ${[...types].sort().join(', ')} files here`
}

/** The line at the foot of the browser: what a click on Select would pick. */
export function chosenText(kind: PathKind, folder: string, file: string | null): string {
  if (kind === 'dir') return folder
  return file ?? 'No file selected'
}

export interface ListRequest {
  kind: PathKind
  /** A folder to go to; none: the start folder of `initial`. */
  path?: string
  /** The box's text: where the browser starts when no `path` is given. */
  initial?: string
  all?: boolean
}

export const listFolder = (req: ListRequest): Promise<Listing> => sendJson<Listing>('POST', '/api/v1/browse/list', req)

export async function chooseValue(kind: PathKind, path: string): Promise<string> {
  return (await sendJson<{ value: string }>('POST', '/api/v1/browse/choose', { kind, path })).value
}

/** How the native dialog ended. `fallback`: this PC has no dialog to give (the page uses its own browser, as the classic page does). */
export type NativeResult = { outcome: 'picked'; value: string } | { outcome: 'cancelled' } | { outcome: 'fallback' } | { outcome: 'error'; text: string }

export async function pickNative(kind: PathKind, initial: string): Promise<NativeResult> {
  try {
    const r = await sendJson<{ picked: boolean; value: string }>('POST', '/api/v1/browse/pick', { kind, initial })
    return r.picked && r.value ? { outcome: 'picked', value: r.value } : { outcome: 'cancelled' }
  } catch (e) {
    if (e instanceof ApiError && e.code === 'no_dialog') return { outcome: 'fallback' }
    return { outcome: 'error', text: e instanceof Error ? e.message : 'The dialog could not be opened.' }
  }
}

export const errorText = (e: unknown): string => (e instanceof Error ? e.message : 'The server could not be reached.')

/** The Browse button's kind for a control kind of the settings model (`file` or `folder`). */
export const pathKindOf = (control: string): PathKind | null => (control === 'file' ? 'file' : control === 'folder' ? 'dir' : null)
