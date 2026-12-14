// PDFs and pictures the owner is attaching to the next message, kept per project: they stay while the owner moves between screens
// and after a start that failed, and are cleared only once a message carrying them started.
import { create } from 'zustand'
import { toast } from 'sonner'
import { MAX_IMAGE_INPUT_BYTES, MAX_IMAGES_PER_MESSAGE, MAX_PDF_ATTACH_BYTES, MAX_PDFS_PER_MESSAGE, type PdfAttachment } from '@shared/pdf'
import { errorMessage, invoke } from '../lib/api'

export interface Chip {
  /** Local key, there from the moment the owner picks the file. */
  key: string
  name: string
  pages?: number
  /** A picture (PNG, JPEG or WebP) rather than a PDF; `width` and `height` are what it was stored as. */
  image?: boolean
  width?: number
  height?: number
  /** The attachment's id once it is read; a chip without one is still being read. */
  id?: string
  busy: boolean
}

interface AttachmentsState {
  byProject: Record<string, Chip[]>
  /** Attaches files from a drop or a picker (their path when the window has it, otherwise uploaded in chunks). */
  attachFiles: (projectPath: string, files: File[]) => void
  /** Attaches PDFs and pictures by their path on this computer. */
  attachPaths: (projectPath: string, paths: string[]) => void
  remove: (projectPath: string, key: string) => Promise<void>
  /** Drops the chips that were sent (by attachment id). */
  clearSent: (projectPath: string, ids: string[]) => void
}

const isPdfName = (name: string): boolean => /\.pdf$/i.test(name)
const isImageName = (name: string): boolean => /\.(png|jpe?g|jfif|webp)$/i.test(name)
const IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp'])
const isImageFile = (f: File): boolean => isImageName(f.name) || IMAGE_TYPES.has(f.type)
const ONLY = 'Only PDFs and pictures (PNG, JPEG, WebP) can be attached.'
const NONE: Chip[] = []
export const chipsOf = (s: AttachmentsState, projectPath: string | undefined): Chip[] => (projectPath ? (s.byProject[projectPath] ?? NONE) : NONE)

/** One at a time: a phone or window may have only one upload under way. */
let queue: Promise<void> = Promise.resolve()

function toBase64(bytes: Uint8Array): string {
  let text = ''
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(text)
}

async function upload(projectPath: string, file: File): Promise<PdfAttachment> {
  const { uploadId, chunkBytes } = await invoke('pdf:uploadBegin', projectPath, file.name, file.size)
  for (let at = 0, index = 0; at < file.size; at += chunkBytes, index++) {
    const bytes = new Uint8Array(await file.slice(at, at + chunkBytes).arrayBuffer())
    await invoke('pdf:uploadChunk', uploadId, index, toBase64(bytes))
  }
  return invoke('pdf:uploadEnd', uploadId)
}

export const useAttachments = create<AttachmentsState>((set, get) => {
  const update = (project: string, fn: (chips: Chip[]) => Chip[]): void =>
    set((s) => ({ byProject: { ...s.byProject, [project]: fn(s.byProject[project] ?? []) } }))

  /** Adds busy chips for what fits, then reads each one in turn. */
  const enqueue = (project: string, items: { name: string; image: boolean; read: () => Promise<PdfAttachment> }[]): void => {
    // PDFs and pictures have a limit each.
    const have = (get().byProject[project] ?? []).reduce((n, c) => ({ pdfs: n.pdfs + (c.image ? 0 : 1), images: n.images + (c.image ? 1 : 0) }), { pdfs: 0, images: 0 })
    const take: typeof items = []
    for (const item of items) {
      const count = item.image ? have.images + take.filter((t) => t.image).length : have.pdfs + take.filter((t) => !t.image).length
      if (count < (item.image ? MAX_IMAGES_PER_MESSAGE : MAX_PDFS_PER_MESSAGE)) take.push(item)
      else toast.error(item.image ? `At most ${MAX_IMAGES_PER_MESSAGE} pictures can go with one message.` : `At most ${MAX_PDFS_PER_MESSAGE} PDFs can go with one message.`)
    }
    for (const item of take) {
      const key = crypto.randomUUID()
      update(project, (c) => [...c, { key, name: item.name, image: item.image || undefined, busy: true }])
      queue = queue.then(async () => {
        try {
          const a = await item.read()
          update(project, (c) =>
            c.map((x) => (x.key === key ? { key, id: a.id, name: a.name, pages: a.pages, ...(a.kind === 'image' ? { image: true, width: a.width, height: a.height } : {}), busy: false } : x))
          )
        } catch (e) {
          update(project, (c) => c.filter((x) => x.key !== key))
          toast.error(errorMessage(e))
        }
      })
    }
  }

  return {
    byProject: {},
    attachFiles: (project, files) => {
      const usable = files.filter((f) => isPdfName(f.name) || f.type === 'application/pdf' || isImageFile(f))
      if (usable.length < files.length) toast.error(ONLY)
      // A picture is told by its first bytes in the app, so a file called ".png" that is not one is refused there.
      const limit = (f: File): number => (isImageFile(f) && !isPdfName(f.name) ? MAX_IMAGE_INPUT_BYTES : MAX_PDF_ATTACH_BYTES)
      const big = usable.filter((f) => f.size > limit(f))
      if (big.length) toast.error(`${big.length === 1 ? `“${big[0].name}” is` : 'Some files are'} bigger than ${isImageFile(big[0]) && !isPdfName(big[0].name) ? '10' : '50'} MB, so ${big.length === 1 ? 'it' : 'they'} can’t be attached.`)
      enqueue(
        project,
        usable
          .filter((f) => f.size <= limit(f))
          .map((f) => ({
            name: f.name,
            image: isImageFile(f) && !isPdfName(f.name),
            read: async () => {
              // The computer's window knows a dropped file's path; a file without one is sent in chunks.
              const path = window.rulz.pathForFile(f)
              return path ? invoke('pdf:attachPath', project, path) : upload(project, f)
            }
          }))
      )
    },
    attachPaths: (project, paths) => {
      const usable = paths.filter((p) => isPdfName(p) || isImageName(p))
      if (usable.length < paths.length) toast.error(ONLY)
      enqueue(
        project,
        usable.map((p) => ({ name: p.split(/[\\/]/).pop() ?? p, image: isImageName(p), read: () => invoke('pdf:attachPath', project, p) }))
      )
    },
    remove: async (project, key) => {
      const chip = (get().byProject[project] ?? []).find((c) => c.key === key)
      if (!chip || chip.busy) return
      try {
        if (chip.id) await invoke('pdf:remove', project, chip.id)
        update(project, (c) => c.filter((x) => x.key !== key))
      } catch (e) {
        toast.error(errorMessage(e))
      }
    },
    clearSent: (project, ids) => update(project, (c) => c.filter((x) => !x.id || !ids.includes(x.id)))
  }
})
