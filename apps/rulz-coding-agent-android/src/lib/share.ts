// Share into the agent: what Android's share sheet hands over (a link or text, or files: PDFs and pictures) and the plain rules for using it.
// The native side is SharePlugin.java; the rules live here as plain code so they can be tested without a phone.
import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import type { PdfSource } from './pdfUpload'

/** A file someone shared: native keeps the content URI under `id` and reads it in pieces. */
export interface SharedPdf {
  id: string
  name: string
  size: number
  /** What the other app or its name says it is: only for the words of a notice. Its first bytes decide. */
  type?: string
  /** The phone could not open it, so its size isn't known: refused with that reason, not as an empty file. */
  unreadable?: boolean
}

/** `pdfs`: files, pictures included (the name is from when only PDFs could be shared). */
export type SharedItem = { kind: 'text'; text: string } | { kind: 'pdfs'; files: SharedPdf[] }

/** A share nothing could be read from: only a sentence to show, nothing to add. */
export interface SharedProblem {
  kind: 'error'
  text: string
}

interface SharePlugin {
  /** The share the app was opened with or received since, once; null when there is none. */
  takePending(): Promise<{ item: unknown }>
  /** `length` bytes of a shared file from `offset`, as base64 (native caps the length at 1 MB). */
  readChunk(o: { id: string; offset: number; length: number }): Promise<{ data: string; bytes: number }>
  /** Native forgets these shared files (the phone's read permission is only needed until they are uploaded). */
  release(o: { ids: string[] }): Promise<void>
  addListener(event: 'shared', listener: () => void): Promise<PluginListenerHandle>
}
const Share = registerPlugin<SharePlugin>('Share')

/** One piece per native call: a big file never goes through the bridge in one message (and only a picture is ever put together whole). */
export const SHARE_CHUNK_BYTES = 512 * 1024

/** Checks what native sent; anything that doesn't look right is dropped. */
export function parseShared(raw: unknown): SharedItem | SharedProblem | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as { kind?: unknown; text?: unknown; files?: unknown }
  if (r.kind === 'text') return typeof r.text === 'string' && r.text.trim() ? { kind: 'text', text: r.text.trim() } : null
  if (r.kind === 'error') return typeof r.text === 'string' && r.text ? { kind: 'error', text: r.text } : null
  if (r.kind === 'pdfs' && Array.isArray(r.files)) {
    const files: SharedPdf[] = []
    for (const f of r.files as Record<string, unknown>[]) {
      if (f && typeof f.id === 'string' && f.id) {
        files.push({
          id: f.id,
          name: typeof f.name === 'string' && f.name ? f.name : typeof f.type === 'string' && f.type.startsWith('image/') ? 'shared picture' : 'shared.pdf',
          size: typeof f.size === 'number' && f.size >= 0 ? f.size : 0,
          type: typeof f.type === 'string' ? f.type : undefined,
          ...(f.unreadable === true ? { unreadable: true } : {})
        })
      }
    }
    return files.length ? { kind: 'pdfs', files } : null
  }
  return null
}

/** The text put in the message box: on its own line after what is already typed; never sent. */
export function mergeSharedText(draft: string, text: string): string {
  const add = text.trim()
  if (!add) return draft
  const have = draft.replace(/\s+$/, '')
  return have ? `${have}\n${add}` : add
}

/** Takes out the shared files the phone could not open, with a sentence for each. Everything else is decided by the upload queue. */
export function readableShared(files: SharedPdf[]): { readable: SharedPdf[]; problems: string[] } {
  return {
    readable: files.filter((f) => !f.unreadable),
    problems: files.filter((f) => f.unreadable).map((f) => `${f.name} could not be read from this phone. Share it again.`)
  }
}

/** Decodes base64 from native. */
export function bytesOfBase64(b64: string): Uint8Array {
  const own = Uint8Array as typeof Uint8Array & { fromBase64?: (s: string) => Uint8Array }
  if (typeof own.fromBase64 === 'function') return own.fromBase64(b64)
  const bin = atob(b64)
  const out = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
  return out
}

/**
 * A PdfSource that reads a range of a shared file in pieces of at most `piece` bytes, one native call each.
 * `read` is the native call: (offset, length) -> base64 and the byte count.
 */
export function sharedSource(file: SharedPdf, read: (offset: number, length: number) => Promise<{ data: string; bytes: number }>, piece = SHARE_CHUNK_BYTES): PdfSource {
  return {
    name: file.name,
    size: file.size,
    type: file.type,
    slice: async (start, end) => {
      const out = new Uint8Array(Math.max(0, end - start))
      let at = 0
      while (start + at < end) {
        const want = Math.min(piece, end - (start + at))
        const r = await read(start + at, want)
        if (!(r.bytes > 0)) throw new Error(`${file.name} could not be read from this phone.`)
        const bytes = bytesOfBase64(r.data)
        // Never more than asked, even if the provider hands back extra.
        const n = Math.min(bytes.length, want)
        if (n === 0) throw new Error(`${file.name} could not be read from this phone.`)
        out.set(n === bytes.length ? bytes : bytes.subarray(0, n), at)
        at += n
      }
      return out
    }
  }
}

/** The shared files as sources for the upload (native reads each piece when the upload asks for it). */
export const sharedSources = (files: SharedPdf[]): PdfSource[] => files.map((f) => ({ ...sharedSource(f, (offset, length) => Share.readChunk({ id: f.id, offset, length })), release: () => releaseShared([f]) }))

export const releaseShared = (files: SharedPdf[]): void => {
  if (files.length) void Share.release({ ids: files.map((f) => f.id) }).catch(() => undefined)
}

/** "PDF", "PDFs", "picture", "pictures", and "file" or "files" for a mix or when it isn't clear. */
function filesWord(files: SharedPdf[]): string {
  const kinds = new Set(files.map((f) => (f.type?.startsWith('image/') ? 'picture' : f.type === 'application/pdf' ? 'PDF' : 'file')))
  return `${kinds.size === 1 ? [...kinds][0] : 'file'}${files.length === 1 ? '' : 's'}`
}

/** Whether everything shared goes by the name of a picture. */
export const onlyPictures = (files: SharedPdf[]): boolean => files.every((f) => f.type?.startsWith('image/'))

/**
 * What the notice says while a shared item waits, in plain words; null when it can be used now. `current` false: the
 * project on screen is from before the connection dropped, and the computer may have another one open by now.
 */
export function waitingFor(item: SharedItem, s: { connected: boolean; hasProject: boolean; busy: boolean; hasComputer?: boolean; current?: boolean }): string | null {
  const what = `the shared ${item.kind === 'text' ? (/^https?:\/\/\S+$/i.test(item.text) ? 'link' : 'text') : filesWord(item.files)}`
  if (s.hasComputer === false) return `Add a computer to use ${what}.`
  if (!s.connected) return `Connect to your computer to add ${what}.`
  if (s.current === false) return `Checking which project is open on your computer before adding ${what}.`
  if (!s.hasProject) return `Open a project to add ${what}.`
  if (item.kind === 'pdfs' && s.busy) return `Waiting for the current task to finish before adding ${what}.`
  return null
}

/**
 * Calls `fn` for each share that arrives (now or later); the share itself is taken with takeShared.
 * `ready` settles once the listener is registered: take only after that, so no share is missed in between.
 */
export function onShared(fn: () => void): { ready: Promise<void>; stop: () => void } {
  let handle: PluginListenerHandle | null = null
  let gone = false
  const ready = Share.addListener('shared', fn).then(
    (h) => {
      if (gone) void h.remove()
      else handle = h
    },
    () => undefined
  )
  return {
    ready,
    stop: () => {
      gone = true
      void handle?.remove()
    }
  }
}

/** The pending share from native, once. */
export async function takeShared(): Promise<SharedItem | SharedProblem | null> {
  try {
    return parseShared((await Share.takePending()).item)
  } catch {
    // A plain browser (no native plugin): nothing is ever shared.
    return null
  }
}
